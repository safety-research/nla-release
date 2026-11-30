# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import argparse, collections, hashlib, json, os, random, re, zipfile
from pathlib import Path
from huggingface_hub import hf_hub_download

NLA_EXP = os.environ.get("NLA_EXP", "work")
REVISION = "728947f6c98ade87aa396004440cb3b58f173cb8"
IDS = Path(__file__).resolve().parent / "data" / "blog_items.json"

TOP_INDUSTRIES = ["Student", "Education", "Technology", "Arts",
                  "Communications-Media", "Internet", "Non-Profit", "Engineering"]
POST_RE = re.compile(r"<post>(.*?)</post>", re.DOTALL | re.IGNORECASE)


def age_band(age):
    return "10s" if age <= 17 else ("20s" if 23 <= age <= 27 else ("30s" if age >= 33 else None))


def read_posts(z, name):
    raw = z.read(name).decode("utf-8", errors="ignore")
    return [re.sub(r"\s+", " ", p).strip() for p in POST_RE.findall(raw)]


def row(name, text):
    bid, gender, age, industry, sign = os.path.basename(name)[:-4].split(".")
    age = int(age)
    return {"id": bid, "gender": gender, "age": age, "age_band": age_band(age),
            "industry": industry, "sign": sign, "text": text}


def build_by_id(z, names, ids_path):
    items = json.load(open(ids_path))["items"]
    by_author = {}
    for n in names:
        parts = os.path.basename(n)[:-4].split(".")
        if len(parts) == 5:
            by_author[parts[0]] = n
    out, bad = [], []
    for it in items:
        name = by_author.get(it["id"])
        posts = read_posts(z, name) if name else []
        text = posts[it["post"]] if it["post"] < len(posts) else None
        if text is None or hashlib.sha1(text.encode()).hexdigest() != it["sha1"]:
            bad.append(it["id"]); continue
        r = row(name, text)
        if r["age_band"] != it["age_band"]:
            bad.append(it["id"]); continue
        out.append(r)
    if bad:
        raise SystemExit(f"{len(bad)} of {len(items)} items not found or not matching their sha1 "
                         f"(corpus revision {REVISION}?): {bad[:10]}")
    return out


def build_by_selection(z, names, args):
    rng = random.Random(args.seed)
    targets = set(args.industries)
    out, per = [], collections.Counter()
    names = list(names)
    rng.shuffle(names)
    for name in names:
        if all(per[t] >= args.per_industry for t in targets):
            break
        parts = os.path.basename(name)[:-4].split(".")
        if len(parts) != 5:
            continue
        bid, gender, age, industry, sign = parts
        if industry not in targets or per[industry] >= args.per_industry:
            continue
        try:
            age = int(age)
        except ValueError:
            continue
        if age_band(age) is None:
            continue
        try:
            posts = read_posts(z, name)
        except Exception:
            continue
        posts = [p for p in posts if args.min_chars <= len(p) <= args.max_chars]
        if not posts:
            continue
        per[industry] += 1
        out.append(row(name, rng.choice(posts)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", action="store_true",
                    help="run the seeded selection instead of rebuilding the item list by id")
    ap.add_argument("--per-industry", type=int, default=120, help="--select: authors per target industry")
    ap.add_argument("--industries", nargs="+", default=TOP_INDUSTRIES)
    ap.add_argument("--min-chars", type=int, default=300)
    ap.add_argument("--max-chars", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=f"{NLA_EXP}/evals/data/blog_authorship.jsonl")
    args = ap.parse_args()

    zp = hf_hub_download("barilan/blog_authorship_corpus", "data/blogs.zip", repo_type="dataset",
                         revision=REVISION)
    print("downloaded", zp, flush=True)
    with zipfile.ZipFile(zp) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".xml")]
        print("xml files:", len(names), flush=True)
        out = build_by_selection(z, names, args) if args.select else build_by_id(z, names, IDS)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"\nwrote {len(out)} -> {args.out}")
    for k in ("gender", "age_band", "industry", "sign"):
        print(f"{k}:", dict(collections.Counter(r[k] for r in out).most_common(10)))

if __name__ == "__main__":
    main()
