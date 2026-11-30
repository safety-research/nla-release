# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import os as _os
NLA_REPO = _os.environ.get('NLA_REPO', _os.path.normpath(
    _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', 'nla')))
import argparse
import os
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

sys.path.insert(0, f"{NLA_REPO}")
from nla.datagen.extractors import HFExtractor  # noqa: E402
from nla.arch_adapters import resolve_decoder_layers  # noqa: E402

SLOT_BLOCKS = list(range(8, 36))
GOLD_SLOT = 16                     # layer 24 = block 8+16
K, D = 28, 4096
MARKER = "<INJECT>"


def set_markers(content: str, k: int) -> str:
    n = content.count(MARKER)
    if n == 0 or n == k:
        return content
    run = MARKER * n
    if run in content:
        return content.replace(run, MARKER * k)
    return content.replace(MARKER, MARKER * k, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="manifest parquet from assign_windows.py")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--base-model", default="Qwen/Qwen3-8B")
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--min-cos", type=float, default=0.999,
                    help="drop rows whose fresh raw layer-24 vector deviates from the stored one")
    ap.add_argument("--max-length", type=int, default=4096,
                    help="re-forward truncation in tokens; rows whose capture position lies past it are dropped")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    pf = pq.ParquetFile(args.input)
    assert "msml_w" in pf.schema_arrow.names, "input lacks msml_w; run assign_windows.py first"
    total = pf.metadata.num_rows
    per = (total + args.num_shards - 1) // args.num_shards
    lo, hi = args.shard * per, min((args.shard + 1) * per, total)
    # activation_vector stays out of the Python row dicts (tens of GB as floats)
    slim_cols = [c for c in pf.schema_arrow.names if c != "activation_vector"]
    rows = []
    parent_l24 = []
    seen = 0
    for b in pf.iter_batches(batch_size=2048):
        if seen + len(b) <= lo:
            seen += len(b)
            continue
        d = b.select(slim_cols).to_pydict()
        av = b.column("activation_vector").flatten().to_numpy(zero_copy_only=False)
        av = av.astype(np.float32, copy=False).reshape(len(b), -1)[:, -D:]
        for i in range(len(b)):
            ridx = seen + i
            if lo <= ridx < hi:
                rows.append({k: d[k][i] for k in d})
                parent_l24.append(av[i].copy())
        seen += len(b)
        if seen >= hi:
            break
    print(f"[cap] shard {args.shard}/{args.num_shards}: rows [{lo},{hi}) = {len(rows)}", flush=True)

    ext = HFExtractor(model_name=args.base_model, device_map="cuda:0", max_length=args.max_length)
    assert next(ext.model.parameters()).device.type == "cuda"
    mod_layers = resolve_decoder_layers(ext.model)
    tok = ext.tokenizer
    device = ext.model.get_input_embeddings().weight.device

    out_av = np.empty((len(rows), K * D), dtype=np.float32)
    pooled_tok = []
    drift_cos = np.empty(len(rows), dtype=np.float64)
    w1_cos = []
    bs = args.batch_size
    for s0 in range(0, len(rows), bs):
        sub = rows[s0: s0 + bs]
        enc = tok([r["detokenized_text_truncated"] for r in sub], return_tensors="pt",
                  padding=True, truncation=True, max_length=ext.max_length,
                  add_special_tokens=True)
        ids = enc["input_ids"].to(device)
        attn = enc["attention_mask"].to(device)
        captured, handles = {}, []
        for B in SLOT_BLOCKS:
            def mk(BB):
                def h(_m, _i, o):
                    captured[BB] = (o[0] if isinstance(o, tuple) else o).detach()
                return h
            handles.append(mod_layers[B].register_forward_hook(mk(B)))
        try:
            with torch.no_grad():
                ext.model(input_ids=ids, attention_mask=attn, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        lengths = attn.sum(dim=1).tolist()
        for i, sl in enumerate(lengths):
            sl = int(sl)
            assert sl >= 2, f"prefix too short (sl={sl}) at row {s0 + i}"
            w = int(sub[i]["msml_w"])
            c = min(w, sl - 1)               # position 0 is never inside the window
            sm = torch.stack([
                (lambda x: (x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)).mean(dim=0))(
                    captured[B][i, sl - c: sl].float())
                for B in SLOT_BLOCKS])
            gi = s0 + i
            out_av[gi] = sm.reshape(-1).cpu().numpy().astype(np.float32)
            pooled_tok.append(c)
            raw_l24 = captured[SLOT_BLOCKS[GOLD_SLOT]][i, sl - 1].float().cpu().numpy().astype(np.float32)
            par = parent_l24[gi]
            drift_cos[gi] = float(raw_l24 @ par / (np.linalg.norm(raw_l24) * np.linalg.norm(par) + 1e-9))
            if w == 1 and len(w1_cos) < 200:  # pooling self-check: w=1 slot 16 is a rescaled raw vector
                g = out_av[gi].reshape(K, D)[GOLD_SLOT]
                w1_cos.append(float(g @ par / (np.linalg.norm(g) * np.linalg.norm(par) + 1e-9)))
        if (s0 // bs) % 20 == 0:
            print(f"  [cap {s0 + len(sub)}/{len(rows)}]", flush=True)

    keep = drift_cos >= args.min_cos
    print(f"[cap] fresh raw layer-24 vs stored: median={np.median(drift_cos):.6f} "
          f"min={drift_cos.min():.6f} | dropped {int((~keep).sum())}/{len(rows)} below {args.min_cos}",
          flush=True)
    assert np.median(drift_cos) >= 0.999, "median drift cosine below 0.999 -- capture convention mismatch"
    if w1_cos:
        arr = np.array(w1_cos)
        print(f"[cap] w=1 slot-16 vs stored layer 24: n={len(arr)} median={np.median(arr):.6f} min={arr.min():.6f}")
        assert np.median(arr) >= 0.999, "w=1 gate median below 0.999"

    kidx = [i for i in range(len(rows)) if keep[i]]
    prompts = []
    for i in kidx:
        msgs = []
        for m in rows[i]["prompt"]:
            c_ = set_markers(m["content"], K)
            msgs.append({"role": m["role"], "content": c_})
        assert sum(m["content"].count(MARKER) for m in msgs) == K, f"row {i}: marker count != {K}"
        prompts.append(msgs)
    pt = pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())]))
    t = pa.table({
        "prompt": pa.array(prompts, pt),
        "activation_vector": pa.FixedSizeListArray.from_arrays(
            pa.array(out_av[kidx].reshape(-1)), K * D),
        "n_raw_tokens": pa.array([int(rows[i]["n_raw_tokens"]) for i in kidx], pa.int64()),
        "activation_layer": pa.array([int(rows[i]["activation_layer"]) for i in kidx], pa.int64()),
        "doc_id": pa.array([str(rows[i]["doc_id"]) for i in kidx], pa.string()),
        "detokenized_text_truncated": pa.array([rows[i]["detokenized_text_truncated"] for i in kidx],
                                               pa.string()),
        "msml_w": pa.array([int(rows[i]["msml_w"]) for i in kidx], pa.int64()),
        "msml_pooled_tokens": pa.array([pooled_tok[i] for i in kidx], pa.int64()),
    })
    out = f"{args.out_dir}/capture_shard{args.shard}of{args.num_shards}.parquet"
    pq.write_table(t, out + ".tmp")
    os.replace(out + ".tmp", out)
    print(f"[cap] DONE shard {args.shard}: {len(kidx)} rows -> {out}")


if __name__ == "__main__":
    main()
