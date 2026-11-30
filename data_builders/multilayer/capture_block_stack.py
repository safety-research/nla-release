# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import os as _os
NLA_REPO = _os.environ.get('NLA_REPO', _os.path.normpath(
    _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', 'nla')))
import argparse, sys
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

sys.path.insert(0, f"{NLA_REPO}")
from nla.datagen.extractors import HFExtractor
from nla.arch_adapters import resolve_decoder_layers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-parquet", required=True)
    ap.add_argument("--output-parquet", required=True)
    ap.add_argument("--base-model", default="Qwen/Qwen3-8B")
    ap.add_argument("--n-layers", type=int, default=36,
                    help="number of consecutive blocks to capture, starting at --start-layer")
    ap.add_argument("--validate-block", type=int, default=24, help="which block-slice to cos-check vs stored L24")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--start-row", type=int, default=0)
    ap.add_argument("--num-rows", type=int, default=0)
    ap.add_argument("--min-cos", type=float, default=0.999)
    ap.add_argument("--max-length", type=int, default=4096,
                    help="re-forward truncation in tokens; rows whose capture position lies past it are dropped")
    ap.add_argument("--start-layer", type=int, default=0,
                    help="capture block outputs [start, start+n_layers); default 0 = blocks 0..n_layers-1")
    a = ap.parse_args()

    t = pq.read_table(a.input_parquet)
    if a.start_row or a.num_rows:
        total = t.num_rows
        length = a.num_rows if a.num_rows else (total - a.start_row)
        length = min(length, total - a.start_row)
        t = t.slice(a.start_row, length)
        print(f"[block_stack] shard rows [{a.start_row},{a.start_row+length}) of {total}", flush=True)
    cols = t.column_names
    assert "detokenized_text_truncated" in cols and "activation_vector" in cols, cols
    rows = t.to_pylist()
    n = len(rows)

    ext = HFExtractor(model_name=a.base_model, max_length=a.max_length)
    d = ext.d_model
    N = a.n_layers
    S = a.start_layer
    W = d * N
    mod_layers = resolve_decoder_layers(ext.model)
    assert len(mod_layers) >= S + N, f"model has {len(mod_layers)} blocks < start+n_layers={S+N}"
    assert S <= a.validate_block < S + N, f"validate_block {a.validate_block} not in [{S},{S+N})"
    tok = ext.tokenizer
    device = ext.model.get_input_embeddings().weight.device
    print(f"[block_stack] {n} rows, blocks [{S},{S+N}), d={d}, width={W} (fp16)", flush=True)

    all_texts = [r["detokenized_text_truncated"] for r in rows]
    out_acts = []
    coss = []
    _last_idx = {"v": None}

    captured = {}
    def mk(LL):
        def h(_m, _i, o):
            t_ = (o[0] if isinstance(o, tuple) else o)
            B = t_.shape[0]
            captured[LL] = t_[torch.arange(B, device=t_.device), _last_idx["v"]].float()  # [B, d]
        return h
    handles = [mod_layers[L].register_forward_hook(mk(L)) for L in range(S, S + N)]

    try:
        for start in range(0, n, a.batch_size):
            sub = all_texts[start:start + a.batch_size]
            enc = tok(sub, return_tensors="pt", padding=True, truncation=True,
                      max_length=ext.max_length, add_special_tokens=True)
            input_ids = enc["input_ids"].to(device)
            attn = enc["attention_mask"].to(device)
            _last_idx["v"] = attn.sum(dim=1) - 1  # [B] last real token index
            captured.clear()
            with torch.no_grad():
                ext.model(input_ids=input_ids, attention_mask=attn, use_cache=False)
            B = input_ids.shape[0]
            stack = torch.stack([captured[L] for L in range(S, S + N)], dim=1)  # [B, N, d]
            stack = stack.cpu().numpy()
            for i in range(B):
                vec = stack[i].reshape(-1).astype(np.float16)
                out_acts.append(vec)
                stored = np.asarray(rows[start + i]["activation_vector"], dtype=np.float32)[-d:]
                recomp = stack[i, a.validate_block - S].astype(np.float32)
                coss.append(float(stored @ recomp / (np.linalg.norm(stored) * np.linalg.norm(recomp) + 1e-9)))
            if (start // a.batch_size) % 20 == 0:
                print(f"  {min(start + a.batch_size, n)}/{n} ...", flush=True)
    finally:
        for h in handles:
            h.remove()

    coss = np.array(coss)
    keep = coss >= a.min_cos
    print(f"[block_stack] block-{a.validate_block} vs stored L24: cos mean={coss.mean():.5f} "
          f"min={coss.min():.5f} | dropped {int((coss < a.min_cos).sum())}/{n}", flush=True)

    new_fields, new_arrays = [], []
    for f in t.schema:
        if f.name == "activation_vector":
            new_fields.append(pa.field("activation_vector", pa.list_(pa.float16(), W)))
            kept = [out_acts[i] for i in range(n) if keep[i]]
            flat = np.concatenate(kept) if kept else np.zeros(0, np.float16)
            new_arrays.append(pa.FixedSizeListArray.from_arrays(pa.array(flat, pa.float16()), W))
        elif f.name == "activation_layer":
            new_fields.append(f)
            new_arrays.append(pa.array([S + N - 1] * int(keep.sum()), type=f.type))
        else:
            new_fields.append(f)
            col = t.column(f.name).to_pylist()
            new_arrays.append(pa.array([col[i] for i in range(n) if keep[i]], type=f.type))
    out = pa.Table.from_arrays(new_arrays, schema=pa.schema(new_fields))
    pq.write_table(out, a.output_parquet)
    print(f"[block_stack] wrote {out.num_rows} rows (width {W}) -> {a.output_parquet}", flush=True)


if __name__ == "__main__":
    main()
