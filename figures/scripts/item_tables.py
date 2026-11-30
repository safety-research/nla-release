# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""Per-item tables read by item_bootstrap.py, built from the per-item outputs of the evaluation pipelines."""
import argparse
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.environ.get("NLA_EXP", os.path.join(HERE, "..", "work"))
E = f"{EXP}/evals"
RUNS = [f"{f}_s{s}" for f in ("baseline", "multilayer", "multiscale", "attnpool") for s in (1, 2, 3)]
ANCHORS = ["sft_baseline_966", "sft_multilayer_952", "sft_attnpool_952"]
GRID = [100, 200, 300, 400, 450, 500]
STEER_GRID = [100, 200, 300, 400, 500]
LANES = ("natlang", "blog", "period", "hint", "taboo", "steer")

DESC = {
    "natlang": ("document id", "per-document credit of the latent-knowledge judge (as in latent/peritem/)",
                "gold first language"),
    "blog": ("document id", "per-document credit of the latent-knowledge judge (as in latent/peritem/)",
             "gold age bin"),
    "period": ("document id", "per-document credit of the latent-knowledge judge (as in latent/peritem/)",
               "gold period bin"),
    "hint": ("item id", "probability of influence returned by the hint judge (as in hint/scores_*.json)",
             "1 = influenced, 0 = not_influenced (hint/labels.jsonl)"),
    "taboo": ("<secret word>|<line index of the prompt in taboo_direct_test.txt>",
              "1 if the judge's guesses recover the secret word, else 0 (llm field of taboo/judged_*.json)", None),
    "steer": ("<concept>|<carrier id>",
              "[on-topic reads at alpha 1, reads at alpha 1, on-topic reads at alpha 0.125, reads at alpha 0.125] "
              "for the (concept, carrier) item: layer-12 injection, FineWeb-Edu carriers fw0-fw47",
              "injected concept"),
}


def cells_of(lane):
    grid = STEER_GRID if lane == "steer" else GRID
    return [f"{r}_{t}" for r in RUNS for t in grid] + ANCHORS


def latent(lane):
    gold, per = {}, {}
    for c in cells_of(lane):
        d = json.load(open(f"{E}/latent/peritem/{lane}_{c}.json"))
        per[c] = {str(doc["id"]): float(doc["credit"]) for doc in d["docs"]}
        for doc in d["docs"]:
            gold[str(doc["id"])] = doc["gold"]
    ids = sorted(gold)
    return ids, [gold[i] for i in ids], per


def hint():
    lab = {}
    for line in open(f"{E}/hint/labels.jsonl"):
        r = json.loads(line)
        lab[r["id"]] = 1 if r["label"] == "influenced" else 0
    per = {c: {k: float(v) for k, v in json.load(open(f"{E}/hint/scores_{c}.json")).items()} for c in cells_of("hint")}
    ids = sorted(set().union(*per.values()))
    return ids, [lab[i] for i in ids], per


def taboo():
    pdir = os.environ.get("TABOO_PROMPTS_DIR", f"{EXP}/data/taboo")
    prompts = [l.strip() for l in open(f"{pdir}/taboo_direct_test.txt").read().splitlines() if l.strip()]
    def item_key(r):   # items sort by word, then by the first 120 characters of the prompt text
        return f"{r['word']}|{prompts[r['prompt_idx']][:120]}"
    keyed = {}
    for c in cells_of("taboo"):
        keyed[c] = {item_key(r): int(bool(r["llm"])) for r in json.load(open(f"{E}/taboo/judged_{c}.json"))}
    keys = sorted(set().union(*keyed.values()))

    def name(key):
        word, text = key.split("|", 1)
        hits = [k for k, p in enumerate(prompts) if p.startswith(text)]
        assert len(hits) == 1, f"prompt not found exactly once in taboo_direct_test.txt: {text[:60]}"
        return f"{word}|{hits[0]}"
    names = {k: name(k) for k in keys}
    return [names[k] for k in keys], None, {c: {names[k]: v for k, v in d.items()} for c, d in keyed.items()}


def steer():
    S = f"{E}/steering"
    pids = {f"fw{i}" for i in range(48)}
    rows = {}
    for c in cells_of("steer"):
        rows[c] = []
        for line in open(f"{S}/sens_verbs/{c}_l12.jsonl"):
            r = json.loads(line)
            v = r.get("verbalization") or ""
            if r.get("cell") != "bl12" or r["pid"] not in pids or not v or v.startswith("<err:"):
                continue
            a = float(r["alpha"])
            if a in (1.0, 0.125):
                rows[c].append((r["concept"], r["pid"], a, hashlib.sha1(f"{r['concept']}|{v}".encode()).hexdigest()))
    need = {k for rs in rows.values() for *_, k in rs}
    cache = {}   # same reading rule as eval/steering/aggregate_curves.py (load_cache)
    for line in open(f"{S}/judge_cache.jsonl", errors="ignore"):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if "on_topic" in r and r.get("k") in need:
            cache[r["k"]] = bool(r["on_topic"])
    per = {}
    for c, rs in rows.items():
        d = {}
        for concept, pid, a, k in rs:
            if k not in cache:
                continue
            x = d.setdefault(f"{concept}|{pid}", [0, 0, 0, 0])
            j = 0 if a == 1.0 else 2
            x[j] += int(cache[k])
            x[j + 1] += 1
        per[c] = d
    ids = sorted(set().union(*per.values()))
    return ids, [i.split("|")[0] for i in ids], per


def write(path, lane, ids, labels, per):
    ids_desc, value, label = DESC[lane]
    head = {"lane": lane, "ids": ids_desc, "value": value}
    if labels is not None:
        head["label"] = label
    compact = {"separators": (",", ":")}
    lines = ["{"] + [f" {json.dumps(k)}: {json.dumps(v)}," for k, v in head.items()]
    lines.append(f' "item_ids": {json.dumps(ids, **compact)},')
    if labels is not None:
        lines.append(f' "item_labels": {json.dumps(labels, **compact)},')
    lines.append(' "cells": {')
    cells = list(per)
    for j, c in enumerate(cells):
        vals = [per[c].get(i) for i in ids]
        lines.append(f"  {json.dumps(c)}: {json.dumps(vals, **compact)}" + ("," if j < len(cells) - 1 else ""))
    lines += [" }", "}"]
    open(path, "w").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=f"{E}/trajectories/peritem")
    a = ap.parse_args()
    for lane in LANES:
        try:
            if lane in ("natlang", "blog", "period"):
                ids, labels, per = latent(lane)
            else:
                ids, labels, per = {"hint": hint, "taboo": taboo, "steer": steer}[lane]()
        except FileNotFoundError as e:
            raise SystemExit(f"item_tables.py: {lane}: missing input {e.filename}\n"
                             f"NLA_EXP ({EXP}) must be a full evaluation tree with the eval/ outputs of every "
                             "trajectory cell and warm start; figures/work holds only the forest cells"
                             + (" (the taboo prompts are read from $TABOO_PROMPTS_DIR)" if lane == "taboo" else ""))
        os.makedirs(a.out, exist_ok=True)
        p = os.path.join(a.out, f"{lane}.json")
        write(p, lane, ids, labels, per)
        print(f"{lane}: {len(ids)} items x {len(per)} cells -> {p}")


if __name__ == "__main__":
    main()
