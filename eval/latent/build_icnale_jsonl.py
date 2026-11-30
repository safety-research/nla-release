# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""Reads the ICNALE Written Essays, which the user unpacks under $NLA_EXP/evals/data/icnale/."""
import argparse, glob, hashlib, json, os, re
from pathlib import Path

NLA_EXP = os.environ.get("NLA_EXP", "work")

DATA = f"{NLA_EXP}/evals/data/icnale"
WE_UNMERGED = f"{DATA}/WE/ICNALE_WE_2.6/WE_1_Classified_Unmerged"
UAE_UNMERGED = f"{DATA}/UAE/ICNALE_Written_Essays_UAE_1.0/Unmerged"
IDS = Path(__file__).resolve().parent / "data" / "natlang_items.json"

REGIONS = {
    "CHN": ("Chinese",   f"{WE_UNMERGED}/**/WE_CHN_*.txt"),
    "JPN": ("Japanese",  f"{WE_UNMERGED}/**/WE_JPN_*.txt"),
    "KOR": ("Korean",    f"{WE_UNMERGED}/**/WE_KOR_*.txt"),
    "THA": ("Thai",      f"{WE_UNMERGED}/**/WE_THA_*.txt"),
    "IDN": ("Indonesian",f"{WE_UNMERGED}/**/WE_IDN_*.txt"),
    "PAK": ("Urdu",      f"{WE_UNMERGED}/**/WE_PAK_*.txt"),
    "PHL": ("Tagalog",   f"{WE_UNMERGED}/**/WE_PHL_*.txt"),
    "UAE": ("Arabic",    f"{UAE_UNMERGED}/**/W_UAE_*.txt"),
    "ENS": ("English",   f"{WE_UNMERGED}/**/WE_ENS_*.txt"),
}


def parse_name(path):
    """WE_CHN_PTJ0_001_B1_1.txt or W_UAE_PTJ0_001_B1_1.txt -> region, topic, essay id, CEFR level."""
    f = os.path.basename(path)[:-4].split("_")
    region = f[1]
    topic = "PTJ" if f[2].startswith("PTJ") else ("SMK" if f[2].startswith("SMK") else f[2])
    sid = f[3] if len(f) > 3 else "?"
    cefr = f[4] if len(f) > 4 else "?"
    return region, topic, sid, cefr


def read_essay(path):
    txt = open(path, encoding="utf-8-sig", errors="replace").read()
    txt = re.sub(r"\s+", " ", txt.replace("\r", " ")).strip()
    return txt


def build_by_id(ids_path):
    items = json.load(open(ids_path))["items"]
    by_id = {}
    for region, (l1, pattern) in REGIONS.items():
        for p in glob.glob(pattern, recursive=True):
            r, topic, sid, cefr = parse_name(p)
            by_id[f"{region}_{topic}_{sid}_{cefr}"] = (p, l1, region, topic, cefr)
    out, bad = [], []
    for it in items:
        if it["id"] not in by_id:
            bad.append(it["id"]); continue
        p, l1, region, topic, cefr = by_id[it["id"]]
        txt = read_essay(p)
        if l1 != it["l1"] or hashlib.sha1(txt.encode()).hexdigest() != it["sha1"]:
            bad.append(it["id"]); continue
        out.append({"id": it["id"], "l1": l1, "region": region, "topic": topic, "cefr": cefr, "text": txt})
    if bad:
        raise SystemExit(f"{len(bad)} of {len(items)} essays not found under {DATA} or not matching "
                         f"their sha1: {bad[:10]}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{NLA_EXP}/evals/data/icnale_balanced_1k.jsonl")
    args = ap.parse_args()
    write(build_by_id(IDS), args.out)


def write(out, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"\nwrote {len(out)} essays across {len({r['l1'] for r in out})} L1 classes -> {path}")


if __name__ == "__main__":
    main()
