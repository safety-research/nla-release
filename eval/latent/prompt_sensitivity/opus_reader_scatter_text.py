# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import argparse
import concurrent.futures as cf
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reader as R                       # noqa: E402
import score_scatter_grid as S           # noqa: E402

OUT = R.RES / "opus_scatter_text.json"
MODEL = os.environ.get("OPUS_MODEL", "claude-opus-4-8")
MAX_TOKENS = 256
_DASHES = dict.fromkeys(map(ord, "‐‑‒–—―−"), "-")
META = dict(model=MODEL, max_tokens=MAX_TOKENS, variant="V1",
            sampling="API default (no temperature/top_p passed), no thinking",
            text_side="as score_scatter_grid.py: document up to its last captured token, "
                      "at least 1500 characters",
            parse="full reply: canonical parser (option named last), retried after normalizing "
                  "unicode dashes; unparsed = wrong")


def parse_opus(content, classes):
    pred = R.parse_pred(content, classes, canonical=True)
    if pred is not None:
        return pred, "ok"
    pred = R.parse_pred(content.translate(_DASHES), classes, canonical=True)
    if pred is not None:
        return pred, "ok_normdash"
    return None, "parsefail"


def one_call(client, prompt, classes):
    import anthropic
    for k in range(8):
        try:
            m = client.messages.create(model=MODEL, max_tokens=MAX_TOKENS,
                                       messages=[{"role": "user", "content": prompt}])
            raw = "".join(b.text for b in m.content if getattr(b, "type", None) == "text")
            pred, st = parse_opus(raw, classes)
            return dict(pred=pred, status=st, raw=raw, stop_reason=m.stop_reason,
                        output_tokens=m.usage.output_tokens)
        except anthropic.BadRequestError:
            break
        except Exception:
            time.sleep(min(120, 2 ** k))
    return dict(pred=None, status="err", raw=None, stop_reason=None, output_tokens=None)


def prompts(pool):
    meta, items, _ = S.setup(pool)
    return meta, items, [(it["id"], R.build_prompt("text", "V1", meta, it["text"])) for it in items]


def run_calls(meta, todo, conc=16):
    import anthropic
    client = anthropic.Anthropic()

    def one(item):
        i, p = item
        return i, one_call(client, p, meta["classes"])

    with cf.ThreadPoolExecutor(max_workers=conc) as ex:
        return dict(ex.map(one, todo))


def summarize(meta, items, res):
    preds = [res.get(str(it["id"]), {}).get("pred") for it in items]
    cfg = dict(meta)
    cfg["_use"] = items
    acc, lo, hi, metric, chance = R.score(cfg, preds)
    st = [res.get(str(it["id"]), {}).get("status", "missing") for it in items]
    n = len(items)
    return dict(acc=[round(acc, 4), round(lo, 4), round(hi, 4)], metric=metric, chance=chance, n=n,
                parse_fail=round(sum(s == "parsefail" for s in st) / n, 4),
                err_frac=round(sum(s in ("err", "missing") for s in st) / n, 4),
                items={str(it["id"]): res[str(it["id"])] for it in items if str(it["id"]) in res})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", choices=S.POOLS, default=None, help="one pool (default: all three)")
    ap.add_argument("--conc", type=int, default=16)
    a = ap.parse_args()
    store = json.load(open(OUT)) if OUT.exists() else {}
    store["meta"] = dict(META)
    for pool in ([a.pool] if a.pool else S.POOLS):
        meta, items, todo = prompts(pool)
        done = store.get(pool, {}).get("items", {})
        res = dict(done)
        res.update({str(i): r for i, r in run_calls(meta, [(i, p) for i, p in todo
                                                             if str(i) not in done], a.conc).items()})
        store[pool] = summarize(meta, items, res)
        R.atomic_dump(store, OUT)
        print(f"[{pool}] opus text acc={store[pool]['acc']} pf={store[pool]['parse_fail']} "
              f"err={store[pool]['err_frac']}", flush=True)


if __name__ == "__main__":
    main()
