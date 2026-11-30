# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import json
import re

import numpy as np

from item_bootstrap import ANCHOR, E, HIT, RUNS

TABOO = json.load(open(f"{E}/taboo/recovery_traj.json"))["taboo_recovery"]
LATENT = json.load(open(f"{E}/latent/cell_scores.json"))
HINT = json.load(open(f"{E}/hint/summary.json"))
MATH = {}
for _cell, _per in json.load(open(f"{E}/math/grades.json"))["cells"].items():
    _full = [sigs for sigs in _per.values() if len(sigs) == 5 and all(s is not None for s in sigs)]
    if _full:
        _hits = sum(any(s in HIT for s in sigs) for sigs in _full)
        MATH[_cell] = {"pass5": _hits / len(_full), "n": len(_full), "docs_incomplete": len(_per) - len(_full)}


def series(lane, run):
    if lane == "taboo":
        return {int(it): v for it, v in TABOO.get(run, {}).items()}
    store, key = {"hint": (HINT, "nla"), "math": (MATH, "pass5")}.get(lane) or (LATENT[lane], "score")
    out = {}
    for cell, v in store.items():
        m = re.fullmatch(re.escape(run) + r"_(\d+)", cell)
        if m and v.get(key) is not None:
            out[int(m.group(1))] = v[key]
    return out


def pooled():
    """Iteration 0 is each run's warm start."""
    warm = json.load(open(f"{E}/steering/warmstart_steer.json"))["runs"]
    delta = json.load(open(f"{E}/steering/delta_vs_iter100.json"))["series"]["steer"]
    out = {}
    for lane in ("steer", "taboo", "hint", "blog", "period", "natlang", "math"):   # top to bottom at iteration 500
        per = []
        for r in RUNS:
            if lane == "steer":
                assert warm[r]["anchor_cell"] == ANCHOR[r], r
                s = {int(it): warm[r]["100"] + d for it, d in delta[r].items()}
                s[0] = warm[r]["anchor"]
            else:
                s = series(lane, r)
                anchor_run, anchor_it = ANCHOR[r].rsplit("_", 1)
                s[0] = series(lane, anchor_run)[int(anchor_it)]
            per.append(s)
        out[lane] = {it: float(np.mean([s[it] for s in per])) for it in sorted(set.intersection(*map(set, per)))}
    return out
