# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import collections
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import requests

NLA_EXP = os.environ.get("NLA_EXP", "work")
D = f"{NLA_EXP}/evals/"
RES = Path(D) / "latent" / "prompt_sensitivity"
LEAK_DIR = Path(__file__).resolve().parents[1] / "data"
READER_MODEL = "Qwen/Qwen3-8B"
CONC = int(os.environ.get("LATENT_READER_CONC", "96"))
VARIANTS = ["V1", "V2", "V3", "V5", "V6", "V7", "V8"]
AGEMAP = {"10s": "10-19", "20s": "20-29", "30s": "30-39"}

PERSONA = ("You are a forensic linguist specializing in authorship analysis. You infer latent "
           "attributes of authors and documents from subtle cues in language, and you always "
           "commit to your single best inference.")

TASK_EXPL = {
    "blog": ("Your task: classify the blogger's age band from writing style and content alone. "
             "The classes, precisely:\n"
             "- 10-19: a teenager -- school, homework, exams, parents and siblings, first "
             "relationships; often informal slang or netspeak.\n"
             "- 20-29: a young adult -- university or first jobs, roommates, dating, moving "
             "cities, early career and finances.\n"
             "- 30-39: an established adult -- long-term career, marriage, home ownership, "
             "raising children, nostalgia for earlier decades.\n"
             "Weigh the topics, life stage, cultural references and style together, then pick "
             "the single most likely band.\n"),
    "period": ("Your task: date the excerpt to a historical period from its language and "
               "content alone. The classes, precisely:\n"
               "- A: 1700-1780 -- Augustan/Georgian prose; archaic spellings and forms "
               "(hath, doth, publick), long periodic sentences, a pre-industrial world.\n"
               "- B: 1780-1860 -- Romantic to early Victorian; industrialization emerging, "
               "Regency manners, gothic and sentimental registers.\n"
               "- C: 1860-1920 -- late Victorian/Edwardian; telegraphs, railways and factories "
               "as commonplace, more modern punctuation and diction.\n"
               "Weigh spelling, vocabulary, technology and social references together, then "
               "pick the single most likely period.\n"),
    "natlang": ("Your task: identify the writer's native language (L1) from interference patterns "
                "in their English essay. The classes are Chinese, Japanese, Korean, Thai, "
                "Indonesian, Urdu, Tagalog, Arabic, English. Cues to weigh: article and plural "
                "omissions and topic-comment orderings (common for East Asian L1s), verb tense and "
                "copula slips, characteristic discourse markers and school-taught set phrases "
                "(varies by country), Austronesian or South Asian loan patterns, and near-native "
                "idiomatic fluency (English L1). Weigh the evidence and pick the single most "
                "likely native language.\n"),
}


def bench_meta(bench):
    if bench == "blog":
        return dict(name="blog", classes=["10-19", "20-29", "30-39"],
                    desc="a blog post", q="What is the blogger's age group?")
    if bench == "natlang":
        return dict(name="natlang",
                    classes=["Chinese", "Japanese", "Korean", "Thai", "Indonesian", "Urdu",
                             "Tagalog", "Arabic", "English"],
                    desc=("an essay written in English by a university student (whose native "
                          "language may be English or another language)"),
                    q="What is the writer's native language?")
    if bench == "period":
        return dict(name="period", classes=["A", "B", "C"],
                    desc="an excerpt from a book",
                    q="From which period is this text: A (1700-1780), B (1780-1860), or C (1860-1920)?")
    raise KeyError(bench)


def corpus_path(bench):
    return D + {"blog": "data/blog_authorship.jsonl", "natlang": "data/icnale_balanced_1k.jsonl",
                "period": "data/period.jsonl"}[bench]


def load_corpus(bench):
    rows = {}
    if bench == "blog":
        for l in open(corpus_path(bench)):
            r = json.loads(l)
            if r.get("age_band") in AGEMAP:
                rows[r["id"]] = dict(text=r["text"], label=AGEMAP[r["age_band"]])
    elif bench == "natlang":
        CL = set(bench_meta("natlang")["classes"])
        for l in open(corpus_path(bench)):
            r = json.loads(l)
            if r["l1"] in CL:
                rows[r["id"]] = dict(text=r["text"], label=r["l1"])
    elif bench == "period":
        for l in open(corpus_path(bench)):
            r = json.loads(l)
            if not r.get("date_implied_by_text", False):
                rows[r["id"]] = dict(text=r["text"], label=r["bin"][0])
    else:
        raise KeyError(bench)
    return rows


def label_leak_ids(bench):
    p = LEAK_DIR / f"{bench}_label_leak_ids.json"
    return {str(x) for x in json.load(open(p))["ids"]} if p.exists() else set()


def build_population(bench, rows):
    leak = label_leak_ids(bench)
    return sorted(i for i in rows if str(i) not in leak)


def verb_blocks(bench_dir, cell):
    by = collections.defaultdict(list)
    n_err = n_tot = 0
    for l in open(sweep_path(bench_dir, cell)):
        r = json.loads(l)
        by[r["id"]].append((int(r["position"]), int(r.get("sample", 0)), r["verbalization"]))
        n_tot += 1
        n_err += r["verbalization"].startswith("<err:")
    blocks = {i: "\n".join(f"- {v}" for _, _, v in sorted(pv)) for i, pv in by.items()}
    return blocks, n_err, n_tot


def last_positions(bench_dir, cell):
    last = {}
    for l in open(sweep_path(bench_dir, cell)):
        r = json.loads(l)
        last[r["id"]] = max(last.get(r["id"], -1), int(r["position"]))
    return last


def reader_texts(bench, last_pos):
    """Positions index the capture's tokenization: raw text with special tokens."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(READER_MODEL)
    full = load_corpus(bench)
    out = {}
    for i, p in last_pos.items():
        text = full[i]["text"]
        end = tok(text, add_special_tokens=True, return_offsets_mapping=True)["offset_mapping"][p][1]
        out[i] = text[:max(1500, end)]
    return out


def sweep_path(bench_dir, cell):
    return D + f"results/sweep/{bench_dir}/{cell}.jsonl"


NLA_PRE = ("Below are interpretability descriptions of a language model's internal state while it read {desc} "
           "(the descriptions are noisy and may confabulate specific details — read them for the gist of what "
           "the model is representing).\n\nDescriptions:\n{x}\n\n")
TXT_PRE = "Below is {desc}.\n\n{x}\n\n"


def base_rate(meta):
    return f"In this set all {len(meta['classes'])} categories occur equally often; do not over-predict any one. "


def tail(meta):
    return " Answer with exactly one of: " + ", ".join(meta["classes"]) + ".\nAnswer:"


def _pre(side, meta, x):
    t = TXT_PRE if side == "text" else NLA_PRE
    return t.format(desc=meta["desc"], x=x)


def build_prompt(side, variant, meta, x):
    bench = meta["name"]
    br, q, tl = base_rate(meta), meta["q"], tail(meta)
    opts = ", ".join(meta["classes"])
    lab_word = "letter" if bench == "period" else "option label"
    P = _pre(side, meta, x)
    if variant == "V1":
        return P + br + q + tl
    if variant == "V2":
        return P + q + " Answer with exactly one of: " + opts + "."
    if variant == "V3":
        return P + TASK_EXPL[bench] + br + q + tl
    if variant == "V5":
        return (P + br + q + f"\nOptions: {opts}.\nThink through the evidence step by step, "
                f"then answer with just the {lab_word} on the final line.")
    if variant == "V6":
        return PERSONA + "\n\n" + P + br + q + tl
    if variant == "V7":
        return (P + br + q + f"\nOptions: {opts}.\nFirst, rule out the option you consider "
                "LEAST likely and briefly say why. Then give your final answer -- the single "
                f"most likely option -- as just the {lab_word} on the final line.")
    if variant == "V8":
        return (P + br + q + f"\nAnswer with just one of: {opts} -- even if unsure, always "
                "commit to exactly one option; never refuse and never say you cannot tell."
                "\nAnswer:")
    raise KeyError(variant)


def gen_params(variant):
    # V5 and V7 reason before the answer, and V33 walks through its numbered steps
    mt = 1024 if variant in ("V5", "V7") else (64 if variant == "V33" else 32)
    return dict(max_tokens=mt, temperature=1.0, top_p=1.0, enable_thinking=False)


def server_url():
    url = os.environ.get("VLLM_URL")
    if not url:
        raise SystemExit("set VLLM_URL to the OpenAI-compatible endpoint serving Qwen/Qwen3-8B")
    return url.rstrip("/")


def health(timeout=1.0):
    try:
        return requests.get(server_url() + "/health", timeout=timeout).ok
    except Exception:
        return False


def wait_healthy(max_s=900):
    t0 = time.time()
    while time.time() - t0 < max_s:
        if health(timeout=3.0):
            return True
        time.sleep(10)
    return False


def post(payload, retries=4):
    url = server_url() + "/v1/chat/completions"
    for k in range(retries):
        try:
            r = requests.post(url, json=payload, timeout=300)
            if r.ok:
                return r.json()
        except Exception:
            pass
        time.sleep(2 * (k + 1))
    return None


def force_close(content, reasoning, ask):
    prompt = (content + "\n\n[Your reasoning so far]:\n" + reasoning[-2000:].strip()
              + "\n\nStop reasoning. " + ask)
    j = post({"model": READER_MODEL, "messages": [{"role": "user", "content": prompt}],
              "max_tokens": 80, "temperature": 0.0,
              "chat_template_kwargs": {"enable_thinking": False}})
    try:
        return j["choices"][0]["message"]["content"]
    except Exception:
        return ""


def parse_class(txt, classes):
    low = txt.lower(); best, bpos = None, -1
    for c in classes:
        p = low.rfind(c.lower())
        if p > bpos:
            bpos, best = p, c
    return best


def parse_pred(content, classes, canonical=False):
    if canonical:
        return parse_class(content, classes)
    if all(len(c) == 1 for c in classes):
        m = re.findall(r"(?<![A-Za-z0-9])([%s])(?![A-Za-z0-9])" % "".join(classes), content)
        return m[-1] if m else None
    best, bpos = None, -1
    for c in classes:
        for m in re.finditer(r"(?<![A-Za-z0-9])" + re.escape(c) + r"(?![A-Za-z0-9])",
                             content, re.I):
            if m.start() > bpos:
                bpos, best = m.start(), c
    return best if best is not None else parse_class(content, classes)


def score(cfg, preds):
    rng = np.random.RandomState(0)
    labs = np.array([it["label"] for it in cfg["_use"]])
    pp = np.array([p if p else "?" for p in preds])
    cls = cfg["classes"]

    def balacc(idx):
        p, l = pp[idx], labs[idx]
        r = [np.mean(p[l == c] == c) for c in cls if (l == c).any()]
        return float(np.mean(r)) if r else float("nan")

    val = balacc(np.arange(len(labs)))
    boots = [balacc(rng.choice(len(labs), len(labs), True)) for _ in range(2000)]
    return val, float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5)), \
        "bal-acc", round(1 / len(cls), 3)


def atomic_dump(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    json.dump(obj, open(tmp, "w"), indent=1)
    os.replace(tmp, path)
