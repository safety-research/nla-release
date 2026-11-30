# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import os as _os
NLA_EXP = _os.environ.get('NLA_EXP', 'work')
import argparse
import glob
import os
import time
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq
import requests

A = f"{NLA_EXP}/data/attnpool"
SRC = os.environ.get("CONT_SRC", f"{A}/rl_attnpool.parquet")
OUTDIR = os.environ.get("CONT_SHARD_DIR", f"{A}/judge_continuation_shards")
FINAL = os.environ.get("CONT_OUT", f"{A}/judge_continuations.parquet")
K = 4
MAX_NEW = 40
SHARD_ROWS = 8192
CONC = 96


def gen_one(sess, url, text):
    outs = []
    for _ in range(K):
        r = sess.post(url, json=dict(text=text, sampling_params=dict(
            temperature=1.0, top_p=1.0, max_new_tokens=MAX_NEW)), timeout=180)
        r.raise_for_status()
        outs.append(r.json()["text"])
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    args = ap.parse_args()
    url = f"http://127.0.0.1:{args.port}/generate"
    os.makedirs(OUTDIR, exist_ok=True)

    tbl = pq.read_table(SRC, columns=["doc_id", "n_raw_tokens", "detokenized_text_truncated"])
    doc_id = tbl.column("doc_id").to_pylist()
    n_raw = tbl.column("n_raw_tokens").to_pylist()
    text = tbl.column("detokenized_text_truncated").to_pylist()
    total = len(doc_id)
    sess = requests.Session()
    t0, done_rows = time.time(), 0

    with ThreadPoolExecutor(CONC) as ex:
        for start in range(0, total, SHARD_ROWS):
            si = start // SHARD_ROWS
            shard_path = f"{OUTDIR}/shard_{si:05d}.parquet"
            end = min(start + SHARD_ROWS, total)
            if os.path.exists(shard_path):
                done_rows += end - start
                continue
            futs = [ex.submit(gen_one, sess, url, text[i]) for i in range(start, end)]
            outs = [f.result() for f in futs]
            cols = dict(doc_id=doc_id[start:end], n_raw_tokens=n_raw[start:end])
            for k in range(K):
                cols[f"cont_{k}"] = [o[k] for o in outs]
            tmp = shard_path + ".tmp"
            pq.write_table(pa.table(cols), tmp)
            os.rename(tmp, shard_path)
            done_rows += end - start
            rate = done_rows / max(time.time() - t0, 1)
            print(f"[judgegen] {done_rows}/{total} rows ({rate:.1f}/s, "
                  f"ETA {(total - done_rows) / max(rate, 0.1) / 60:.0f}m)", flush=True)

    parts = sorted(glob.glob(f"{OUTDIR}/shard_*.parquet"))
    out = pa.concat_tables([pq.read_table(p) for p in parts])
    assert out.num_rows == total, f"row count {out.num_rows} != {total}"
    pq.write_table(out, FINAL)
    print(f"[judgegen] DONE {FINAL}: {out.num_rows} rows", flush=True)


if __name__ == "__main__":
    main()
