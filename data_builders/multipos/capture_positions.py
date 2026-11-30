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
    ap.add_argument("--layer", type=int, default=24, help="decoder block whose output is captured")
    ap.add_argument("--positions", type=int, default=12, help="P: consecutive positions ending at the row's own")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--start-row", type=int, default=0)
    ap.add_argument("--num-rows", type=int, default=0)
    ap.add_argument("--min-cos", type=float, default=0.999)
    ap.add_argument("--max-length", type=int, default=4096,
                    help="re-forward truncation in tokens; rows whose capture position lies past it are dropped")
    a = ap.parse_args()

    t = pq.read_table(a.input_parquet)
    if a.start_row or a.num_rows:
        total = t.num_rows
        length = a.num_rows if a.num_rows else (total - a.start_row)
        length = min(length, total - a.start_row)
        t = t.slice(a.start_row, length)
        print(f"[positions] shard rows [{a.start_row},{a.start_row+length}) of {total}", flush=True)
    assert "detokenized_text_truncated" in t.column_names and "activation_vector" in t.column_names
    texts = t.column("detokenized_text_truncated").to_pylist()
    stored_l24 = t.column("activation_vector")
    n = len(texts)

    ext = HFExtractor(model_name=a.base_model, max_length=a.max_length)
    d, P = ext.d_model, a.positions
    W = d * P
    block = resolve_decoder_layers(ext.model)[a.layer]
    tok = ext.tokenizer
    device = ext.model.get_input_embeddings().weight.device
    print(f"[positions] {n} rows, block {a.layer}, last {P} positions, width={W} (fp16)", flush=True)

    idx = {"v": None}  # [B, P] token indices of the last P real tokens, oldest first
    captured = {}

    def hook(_m, _i, o):
        h = o[0] if isinstance(o, tuple) else o                    # [B, T, d]
        B = h.shape[0]
        captured["x"] = h[torch.arange(B, device=h.device)[:, None], idx["v"]].float()  # [B, P, d]
    handle = block.register_forward_hook(hook)

    out, keep, coss = [], [], []
    try:
        for start in range(0, n, a.batch_size):
            sub = texts[start:start + a.batch_size]
            enc = tok(sub, return_tensors="pt", padding=True, truncation=True,
                      max_length=ext.max_length, add_special_tokens=True)
            assert tok.padding_side == "right", "the last-P index assumes right padding"
            ids = enc["input_ids"].to(device)
            attn = enc["attention_mask"].to(device)
            last = attn.sum(dim=1) - 1                                 # [B] last real token
            idx["v"] = (last[:, None] + torch.arange(-(P - 1), 1, device=device)).clamp(min=0)
            with torch.no_grad():
                ext.model(input_ids=ids, attention_mask=attn, use_cache=False)
            x = captured.pop("x").cpu().numpy()
            for i in range(x.shape[0]):
                ref = np.asarray(stored_l24[start + i].as_py(), dtype=np.float32)[-d:]
                own = x[i, P - 1]
                c = float(ref @ own / (np.linalg.norm(ref) * np.linalg.norm(own) + 1e-9))
                coss.append(c)
                ok = c >= a.min_cos and int(last[i]) >= P - 1
                keep.append(ok)
                if ok:
                    out.append(x[i].reshape(-1).astype(np.float16))
            if (start // a.batch_size) % 50 == 0:
                print(f"  {min(start + a.batch_size, n)}/{n} ...", flush=True)
    finally:
        handle.remove()

    coss, keep = np.array(coss), np.array(keep)
    print(f"[positions] slot {P-1} vs stored L24: cos mean={coss.mean():.5f} min={coss.min():.5f} | "
          f"kept {int(keep.sum())}/{n}", flush=True)
    fields, arrays = [], []
    kept_rows = np.flatnonzero(keep)
    for f in t.schema:
        if f.name == "activation_vector":
            fields.append(pa.field("activation_vector", pa.list_(pa.float16(), W)))
            flat = np.concatenate(out) if out else np.zeros(0, np.float16)
            arrays.append(pa.FixedSizeListArray.from_arrays(pa.array(flat, pa.float16()), W))
        else:
            fields.append(f)
            arrays.append(t.column(f.name).take(pa.array(kept_rows)).combine_chunks())
    res = pa.Table.from_arrays(arrays, schema=pa.schema(fields))
    pq.write_table(res, a.output_parquet)
    print(f"[positions] wrote {res.num_rows} rows (width {W}) -> {a.output_parquet}", flush=True)


if __name__ == "__main__":
    main()
