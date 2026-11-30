# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""usage: merge_shards.py '<shard glob>' <out.parquet>
Shards are merged in sorted(glob) order, so zero-pad the shard numbers."""
import sys, glob
import pyarrow.parquet as pq
if len(sys.argv) < 3 or sys.argv[1] in ('-h', '--help'):
    print(__doc__.strip()); sys.exit(1)
shards = sorted(glob.glob(sys.argv[1]))
out = sys.argv[2]
assert shards, f"no shards match {sys.argv[1]}"
w = None; total = 0; width = None
for s in shards:
    t = pq.read_table(s)
    if w is None:
        w = pq.ParquetWriter(out, t.schema)
        width = len(t.column('activation_vector')[0].as_py())
    w.write_table(t); total += t.num_rows
w.close()
print(f"merged {len(shards)} shards -> {out}: {total} rows, activation width {width}")
