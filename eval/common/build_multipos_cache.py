# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import glob
import os
import time

import numpy as np
import torch

NLA_EXP = os.environ.get("NLA_EXP", "work")
D = f"{NLA_EXP}/evals/"
BENCHES = os.environ.get("BENCHES", "natlang blog period hint").split()
P = 12
NAME = f"multipos{P}"
L24_SLOT = 16   # block 24 in the blocks-8..35 stack

for bench in BENCHES:
    t0 = time.time()
    multilayer = torch.load(D + f"results/actcache_{bench}_multilayer.pt", weights_only=False)
    streams = {}
    for p in sorted(glob.glob(D + f"results/actcache_{bench}_l24stream_p*.pt")):
        streams.update(torch.load(p, weights_only=False)["items"])
    assert streams, f"no stream parts for {bench}"
    out_items, n, worst = {}, 0, 1.0
    for iid, e in multilayer["items"].items():
        r = dict(e)
        positions = list(e["positions"])
        if not positions:
            r["ml"] = np.zeros((0, P, 4096), np.float16)
            out_items[iid] = r
            continue
        st = streams.get(str(iid))
        assert st is not None, f"{bench}/{iid}: no stream"
        assert list(st["positions"]) == positions, f"{bench}/{iid}: position mismatch, join broken"
        wins = []
        for j, pos in enumerate(positions):
            assert pos >= P - 1, f"{bench}/{iid}: position {pos} has fewer than {P} positions"
            win = np.asarray(st["l24stream"][pos - P + 1:pos + 1], np.float32)       # [P, d]
            ref = np.asarray(e["ml"][j][L24_SLOT], np.float32)
            c = float(win[-1] @ ref / (np.linalg.norm(win[-1]) * np.linalg.norm(ref) + 1e-9))
            worst = min(worst, c)
            assert c >= 0.999, f"{bench}/{iid} pos {pos}: stream vs multilayer L24 cos {c:.5f}"
            wins.append(win.astype(np.float16))
            n += 1
        r["ml"] = np.stack(wins)                                                    # [n_pos, P, d]
        out_items[iid] = r
    out = D + f"results/actcache_{bench}_{NAME}.pt"
    torch.save({"_meta": dict(bench=f"{bench}_{NAME}", layers=[24] * P, positions_per_read=P),
                "items": out_items}, out)
    print(f"[multipos-cache] {bench}: {n} positions, min read-position cos {worst:.5f}, "
          f"{time.time()-t0:.0f}s -> {out}", flush=True)
print("[multipos-cache] all benches done", flush=True)
