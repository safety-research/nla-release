# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import glob
import os
import sys
import time

import numpy as np
import torch

NLA_EXP = os.environ.get("NLA_EXP", "work")
NLA_REPO = os.environ.get("NLA_REPO", ".")
sys.path.insert(0, f"{NLA_REPO}")
from nla.anchor_prefix_pooler import AnchorPrefixPooler  # noqa: E402

D = f"{NLA_EXP}/evals/"
_USAGE = ("usage: POOLER=<ckpt>/nla_anchor_pooler.pt TAG=<run>_<iter> [BENCHES=...] "
          "python build_attnpool_cache.py")
POOLER = os.environ.get("POOLER") or sys.exit(_USAGE)
TAG = os.environ.get("TAG") or sys.exit(_USAGE)
BENCHES = os.environ.get("BENCHES", "natlang blog period hint").split()
DEV = "cuda" if torch.cuda.is_available() else "cpu"
BS = int(os.environ.get("ATTNPOOL_CACHE_BS", "8"))

pooler = AnchorPrefixPooler.load(POOLER).to(DEV).float().eval()
print(f"[attnpool-cache] pooler={POOLER} tau={float(pooler.tau.detach()):.3f} dev={DEV}",
      flush=True)


def pool_batch(prefixes):
    """prefixes: list of np.float16 [n_i, 4096] (n_i >= 1) -> z [B, 4096] fp32."""
    lens = torch.tensor([p.shape[0] for p in prefixes], dtype=torch.long, device=DEV)
    smax = int(lens.max())
    padded = torch.zeros(len(prefixes), smax, 4096, dtype=torch.float32, device=DEV)
    for i, p in enumerate(prefixes):
        padded[i, : p.shape[0]] = torch.from_numpy(p.astype(np.float32)).to(DEV)
    anchors = padded[torch.arange(len(prefixes), device=DEV), lens - 1]
    with torch.no_grad():
        z = pooler(padded, lens, anchors)
    return z.float().cpu()


gate_done = False
for bench in BENCHES:
    multilayer = torch.load(D + f"results/actcache_{bench}_multilayer.pt", weights_only=False)
    streams = {}
    for p in sorted(glob.glob(D + f"results/actcache_{bench}_l24stream_p*.pt")):
        streams.update(torch.load(p, weights_only=False)["items"])
    assert streams, f"no stream parts for {bench}"
    t0 = time.time()
    todo = []
    for iid, e in multilayer["items"].items():
        if not len(e["positions"]):
            continue
        st = streams.get(str(iid))
        assert st is not None, f"{bench}/{iid}: no stream"
        assert list(st["positions"]) == list(e["positions"]), (
            f"{bench}/{iid}: position mismatch multilayer={list(e['positions'])} "
            f"stream={list(st['positions'])} — join broken, refusing")
        for j, pos in enumerate(e["positions"]):
            todo.append((iid, j, st["l24stream"][: pos + 1]))
    zs = {}
    for i in range(0, len(todo), BS):
        chunk = todo[i:i + BS]
        z = pool_batch([c[2] for c in chunk])
        for (iid, j, _), zr in zip(chunk, z):
            zs[(iid, j)] = zr.numpy().astype(np.float16)
        if not gate_done and len(chunk) > 1:
            z0 = pool_batch([chunk[0][2]])[0]
            cos = float(torch.nn.functional.cosine_similarity(
                z[0].float(), z0.float(), dim=0))
            assert cos >= 0.999, f"batch-invariance gate FAILED: cos={cos:.6f}"
            print(f"[attnpool-cache] batch-invariance gate PASS cos={cos:.6f}", flush=True)
            gate_done = True
    out_items = {}
    for iid, e in multilayer["items"].items():
        npos = len(e["positions"])
        r = dict(e)
        if not npos:
            r["ml"] = np.zeros((0, 29, 4096), np.float16)
            out_items[iid] = r
            continue
        ml28 = np.asarray(e["ml"], np.float16)              # [n_pos, 28, 4096]
        zrow = np.stack([zs[(iid, j)] for j in range(npos)])[:, None, :]  # [n_pos,1,4096]
        r["ml"] = np.concatenate([ml28, zrow], axis=1)      # [n_pos, 29, 4096]
        out_items[iid] = r
    out = D + f"results/actcache_{bench}_{TAG}.pt"
    torch.save({"_meta": dict(bench=f"{bench}_{TAG}", layers=list(range(8, 36)) + ["z"],
                              attnpool=True, pooler=POOLER), "items": out_items}, out)
    print(f"[attnpool-cache] {bench}: {len(todo)} positions pooled in "
          f"{time.time()-t0:.0f}s -> {out}", flush=True)
print("[attnpool-cache] all benches done", flush=True)
