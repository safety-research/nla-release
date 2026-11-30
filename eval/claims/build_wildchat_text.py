# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import itertools
import os

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

NLA_EXP = os.environ.get("NLA_EXP", "work")
OUT = f"{NLA_EXP}/datagen/wildchat_100k/text.parquet"
REPO_ID = "allenai/WildChat-1M"
REVISION = "7d6490e462285cf85d91eabea0f9a954fbddcd1f"
N = 100_000
# the paper's table was rendered with the Qwen2.5 chat template, which adds this system turn
SYSTEM = "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"


def rows():
    for i in range(14):
        path = hf_hub_download(REPO_ID, f"data/train-{i:05d}-of-00014.parquet", repo_type="dataset",
                               revision=REVISION)
        yield from pq.read_table(path, columns=["conversation", "language", "turn", "redacted"]).to_pylist()


def main():
    kept = (r for r in rows() if r["language"] == "English" and r["turn"] >= 2 and not r["redacted"])
    texts = [SYSTEM + "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in r["conversation"])
             for r in itertools.islice(kept, N)]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    pq.write_table(pa.table({"text": texts}), OUT)
    print(f"{len(texts)} conversations -> {OUT}")


if __name__ == "__main__":
    main()
