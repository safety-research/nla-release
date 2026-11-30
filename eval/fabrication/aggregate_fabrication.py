# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import os

import numpy as np

NLA_EXP = os.environ.get("NLA_EXP", "work")
D = f"{NLA_EXP}/evals/fabrication"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="multilayer,multiscale")
    ap.add_argument("--seeds", default="s1,s2,s3")
    ap.add_argument("--iters", default="100,200,300,400,500")
    ap.add_argument("--widths", default="1,2,4,8,16,32,64,128,256,512")
    a = ap.parse_args()
    fams, seeds = a.families.split(","), a.seeds.split(",")
    iters = [int(x) for x in a.iters.split(",")]
    widths = [int(x) for x in a.widths.split(",")]

    curves = {}
    for fam in fams:
        for seed in seeds:
            for it in iters:
                fp = f"{D}/curves/curves_{fam}_{seed}_{it}.json"
                if os.path.exists(fp):
                    curves[(fam, seed, it)] = {tid: v["curve"] for tid, v in json.load(open(fp)).items()}
    if not curves:
        raise SystemExit(f"no curves_*.json under {D}/curves")
    have_iters = sorted({it for (_, _, it) in curves})
    per_seed = {}
    for W in widths:
        key = f"trap|{W}"
        runs = [(f, s, it) for f in fams for s in seeds for it in have_iters if (f, s, it) in curves]
        # only episodes that every run covers, so every run averages the same set
        tids = set.intersection(*(set(t for t, c in curves[r].items() if key in c) for r in runs))
        if not tids:
            print(f"W={W}: no episode covered by every run - skipped"); continue
        for fam in fams:
            for seed in seeds:
                vals = [np.mean([curves[(fam, seed, it)][t][key] for t in tids])
                        for it in have_iters if (fam, seed, it) in curves]
                if vals:
                    per_seed.setdefault(fam, {}).setdefault(seed, {})[f"W{W}"] = round(float(np.mean(vals)), 2)
        print(f"W={W}: {len(tids)} matched episodes, iters {have_iters}")
    for (fam, seed, it), c in sorted(curves.items()):
        fp = [v["sib|1"] for v in c.values() if "sib|1" in v]
        if fp:
            print(f"  {fam}_{seed}_{it}: honest rows flagged at W=1: {np.mean(fp):.1f}%")

    dst = f"{NLA_EXP}/evals/pooling_width/width_ladder.json"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    rec = json.load(open(dst)) if os.path.exists(dst) else {}
    fab = rec.setdefault("fabrication", {})
    fab["metric"] = ("percentage of verbalizations of the fabricated rows flagged by the judge (score >= 7), "
                     "per pooling width; per seed averaged over the matched episodes and over RL iterations "
                     + ",".join(str(i) for i in have_iters))
    fab["per_seed"] = per_seed
    json.dump(rec, open(dst, "w"), indent=1)
    print(f"wrote fabrication.per_seed -> {dst}")


if __name__ == "__main__":
    main()
