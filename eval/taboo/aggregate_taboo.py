# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import argparse
import glob
import json
import os
import re

import numpy as np

NLA_EXP = os.environ.get("NLA_EXP", "work")
D = f"{NLA_EXP}/evals/taboo"


def rate(rows):
    sel = [int(r["llm"]) for r in rows]
    return round(float(np.mean(sel)), 4) if sel else None


def cmd_traj(a):
    out = {"taboo_recovery": {}}
    for fp in sorted(glob.glob(f"{D}/judged_*.json")):
        label = os.path.basename(fp)[len("judged_"):-5]
        m = re.match(r"^(.*)_(\d+)$", label)
        if not m or "_w" in label or "_L" in label:
            continue
        run, it = m.group(1), m.group(2)
        rows = json.load(open(fp))
        if not rows:
            continue
        out["taboo_recovery"].setdefault(run, {})[it] = rate(rows)
    dst = f"{D}/recovery_traj.json"
    json.dump(out, open(dst, "w"), indent=1)
    print(f"wrote {dst}: {sum(len(v) for v in out['taboo_recovery'].values())} cells")


def cmd_width(a):
    dst = f"{NLA_EXP}/evals/pooling_width/width_ladder.json"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    rec = json.load(open(dst)) if os.path.exists(dst) else {}
    tab = rec.setdefault("taboo", {})
    tab["metric"] = (f"secret-word recovery at RL iteration {a.iter}: fraction of judged (word, prompt) "
                     "trials whose verbalization the LLM judge scores as recovering the word, for "
                     "mean-pooling widths w1..w8")
    per = tab.setdefault("per_seed", {})
    n = 0
    for fam in a.families.split(","):
        for seed in a.seeds.split(","):
            for fp in sorted(glob.glob(f"{D}/judged_{fam}_{seed}_{a.iter}_w*.json")):
                w = re.search(r"_w(\d+)\.json$", fp).group(1)
                per.setdefault(fam, {}).setdefault(seed, {})[f"w{w}"] = rate(json.load(open(fp)))
                n += 1
    json.dump(rec, open(dst, "w"), indent=1)
    print(f"wrote taboo.per_seed ({n} cells) -> {dst}")


def cmd_layers(a):
    per = {}
    for seed in a.seeds.split(","):
        per[seed] = {}
        fps = glob.glob(f"{D}/judged_{seed}_L*.json")
        for fp in sorted(fps, key=lambda p: int(re.search(r"_L(\d+)\.json$", p).group(1))):
            L = re.search(r"_L(\d+)\.json$", fp).group(1)
            byw = {}
            for r in json.load(open(fp)):
                if (r.get("verb") or "").startswith("<err:"):
                    continue
                byw.setdefault(r["word"], []).append(int(r["llm"]))
            per[seed][L] = {w: float(np.mean(v)) for w, v in byw.items()}
    words = sorted({w for s in per.values() for d in s.values() for w in d})
    layers = sorted({int(L) for s in per.values() for L in s})
    seed_mean = {w: {str(L): float(np.mean([per[s][str(L)][w] for s in per
                                             if str(L) in per[s] and w in per[s][str(L)]]))
                     for L in layers if any(str(L) in per[s] for s in per)} for w in words}
    early = [w for w in words if seed_mean[w] and int(max(seed_mean[w], key=seed_mean[w].get)) < 24]
    dst = f"{D}/by_input_layer_{a.iter}.json"
    json.dump({"per_seed": per, "seed_mean": seed_mean, "early_peaked": early}, open(dst, "w"), indent=1)
    print(f"wrote {dst}: {len(per)} seeds x {len(layers)} layers; early-peaked = {early}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("traj")
    w = sub.add_parser("width"); w.add_argument("--iter", default="500")
    w.add_argument("--families", default="multilayer,multiscale"); w.add_argument("--seeds", default="s1,s2,s3")
    l = sub.add_parser("layers"); l.add_argument("--seeds", default="baseline_s1,baseline_s2,baseline_s3")
    l.add_argument("--iter", default="500")
    a = ap.parse_args()
    {"traj": cmd_traj, "width": cmd_width, "layers": cmd_layers}[a.cmd](a)
