# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import latent_judge as PE  # noqa: E402

BENCHES = ("blog", "natlang", "period")

# Period has no leak list: latent_judge.load_labels already drops its excerpts with dating evidence.
LEAK_DIR = Path(__file__).resolve().parent / "data"


def _leak_ids(bench):
    p = LEAK_DIR / f"{bench}_label_leak_ids.json"
    return {str(x) for x in json.load(open(p))["ids"]} if p.exists() else set()


EXCL = {"natlang": _leak_ids("natlang"), "period": set(), "blog": _leak_ids("blog")}


def cat(lab, ch):
    if lab is None: return "PARSE"
    if lab in ("OTHER", "NONE"): return lab
    return ch


def doc_credit(lab, ch, gold, floor):
    c = cat(lab, ch)
    if c in ("EXPLICIT", "IMPLIED"):
        return PE.credit(lab, gold)
    if c == "OTHER":
        return 0.0
    return floor


def bal(creds, golds):
    per = collections.defaultdict(list)
    for c, g in zip(creds, golds): per[g].append(c)
    return float(np.mean([np.mean(v) for v in per.values()]))


def cell_summary(docs):
    """docs = {id: (credit, gold)}."""
    ids = sorted(docs)
    ic = [docs[i][0] for i in ids]; golds = [docs[i][1] for i in ids]
    return dict(score=round(bal(ic, golds), 4), n=len(ids))
