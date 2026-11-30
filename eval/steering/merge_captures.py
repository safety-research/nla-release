# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""Usage: python merge_captures.py <tag> <n>   (sens_captures_<tag>{0..n-1}.pt -> sens_captures_<tag>.pt)"""
import os
import sys

import torch

NLA_EXP = os.environ.get("NLA_EXP", "work")

mode = sys.argv[1]
n = int(sys.argv[2])
base = f"{NLA_EXP}/evals/steering"
out = None
for i in range(n):
    c = torch.load(f"{base}/sens_captures_{mode}{i}.pt", weights_only=False)
    if out is None:
        out = c
    else:
        out["bundles"].update(c["bundles"])
        out["carriers"] += c["carriers"]
print(mode, "bundles:", len(out["bundles"]), "carriers:", len(out["carriers"]))
torch.save(out, f"{base}/sens_captures_{mode}.pt")
print("wrote", f"{base}/sens_captures_{mode}.pt")
