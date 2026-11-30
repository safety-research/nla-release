# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""Usage: set_marker_count.py <parquet> <K>
Rewrites the parquet in place. K must equal the recipe's NLA_INJECT_TOKENS (28 multilayer, 12 multi-position)."""
import sys, os
import pyarrow as pa
import pyarrow.parquet as pq

if len(sys.argv) != 3 or sys.argv[1] in ('-h', '--help'):
    print(__doc__.strip()); sys.exit(1)
path = sys.argv[1]; K = int(sys.argv[2])
rep = "<INJECT>" * K
pf = pq.ParquetFile(path)
schema = pf.schema_arrow
pi = schema.get_field_index("prompt")
tmp = path + ".mk.tmp"
w = pq.ParquetWriter(tmp, schema)
total = 0; fixed = 0
for batch in pf.iter_batches(batch_size=1024):
    t = pa.Table.from_batches([batch])
    prompts = t.column("prompt").to_pylist()
    for msgs in prompts:
        for m in msgs:
            c = m.get("content", "")
            n = c.count("<INJECT>")
            if n and n != K:
                m["content"] = c.replace("<INJECT>" * n, rep) if ("<INJECT>" * n) in c \
                    else c.replace("<INJECT>", rep, 1)
                fixed += 1
    newcol = pa.array(prompts, type=schema.field("prompt").type)
    t = t.set_column(pi, "prompt", newcol)
    w.write_table(t)
    total += t.num_rows
w.close()
os.replace(tmp, path)
chk = pq.ParquetFile(path).read_row_group(0).slice(0, 1).to_pylist()[0]["prompt"]
cnt = " ".join(m["content"] for m in chk).count("<INJECT>")
print(f"[set_marker_count] rows={total} fixed_msgs={fixed}; sample <INJECT> count now={cnt} (expect {K})")
