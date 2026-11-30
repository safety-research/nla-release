# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import argparse
import os
import shutil
import time

import pyarrow as pa
import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("--input", required=True, help="28-marker multilayer parquet (SFT or RL)")
ap.add_argument("--output", default=None, help="29-marker output parquet")
a = ap.parse_args()
SRC = a.input
DST = a.output or SRC.replace(".parquet", "_attnpool.parquet")
os.makedirs(os.path.dirname(os.path.abspath(DST)), exist_ok=True)
OLD = "<INJECT>" * 28
NEW = "<INJECT>" * 29

pf = pq.ParquetFile(SRC)
schema = pf.schema_arrow
writer = pq.ParquetWriter(DST + ".tmp", schema)
t0 = time.time()
nrows = nfixed = 0
for gi in range(pf.num_row_groups):
    tbl = pf.read_row_group(gi)
    prompts = tbl.column("prompt").to_pylist()
    for p in prompts:
        hits = 0
        for m in p:
            if OLD in m["content"]:
                assert m["content"].count("<INJECT>") == 28, (
                    f"expected exactly 28 markers, got "
                    f"{m['content'].count('<INJECT>')}")
                m["content"] = m["content"].replace(OLD, NEW)
                hits += 1
        assert hits == 1, f"expected the marker run in exactly 1 message, got {hits}"
        nfixed += 1
    new_prompt = pa.array(prompts, type=schema.field("prompt").type)
    tbl = tbl.set_column(tbl.schema.get_field_index("prompt"), "prompt", new_prompt)
    writer.write_table(tbl)
    nrows += tbl.num_rows
    if gi % 20 == 0:
        print(f"row group {gi + 1}/{pf.num_row_groups} ({nrows} rows, "
              f"{time.time() - t0:.0f}s)", flush=True)
writer.close()
assert nrows == nfixed == pf.metadata.num_rows
os.replace(DST + ".tmp", DST)
if os.path.exists(SRC + ".nla_meta.yaml"):
    shutil.copy(SRC + ".nla_meta.yaml", DST + ".nla_meta.yaml")
    with open(DST + ".nla_meta.yaml", "a") as f:
        f.write("\n# prompts carry 29 <INJECT> markers; slot 29 is the attention-pooled prefix "
                "slot computed at train time; activation_vector unchanged [28*4096].\n")
else:
    print(f"warning: no sidecar at {SRC}.nla_meta.yaml; none written", flush=True)
print(f"done: {nrows} rows -> {DST} in {time.time() - t0:.0f}s", flush=True)
