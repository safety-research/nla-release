# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reader as R  # noqa: E402

EXTRA_VARIANTS = [f"V{i}" for i in range(9, 34)]

EXTRA_TEMPLATES = {
    "V9": "{P}Study the material above, then classify it. {br}{q}{tl}",
    "V10": ("{P}Please consider the material above carefully before you respond. An "
            "unhurried reading tends to support a more reliable judgment than a quick "
            "glance. {br}{q}{tl}"),
    "V11": ("{P}This is a single-label classification item. The material above is the "
            "input, and exactly one category label is to be assigned. {br}{q}{tl}"),
    "V12": "{P}Have a look at what's above and call it as you see it. {br}{q}{tl}",
    "V13": ("You will be asked the following question about the material below: "
            "\"{q}\"\n\n{P}{br}{q}{tl}"),
    "V14": "Question to keep in mind while reading: {q}\n\n{P}{br}{q}{tl}",
    "V15": "{P}{br}Considering everything shown above, how would you answer this? {q}{tl}",
    "V16": ("{P}{q}\nBefore answering, one note about this collection: {br}Now give "
            "your answer.{tl}"),
    "V17": ("The material presented below is to be assessed, and a question about it "
            "answered afterward. No additional context will be provided beyond what is "
            "shown.\n\n{P}{br}{q}{tl}"),
    "V18": ("{P}Weigh what you have just read as a whole rather than fixating on any "
            "single detail, and take the question below at face value. {br}{q}{tl}"),
    "V19": ("{P}Evaluation protocol: read the input above, then respond to the prompt "
            "that follows with exactly one category. {br}{q}{tl}"),
    "V20": ("{P}Okay, here's the deal: everything you need is already above. Take it "
            "in, mull it over for a second, and answer the question that's coming "
            "next. {br}{q}{tl}"),
    "V21": "{P}One question follows. {br}{q}{tl}",
    "V22": ("{P}{br}{q}\nA considered response is expected, and it should name a "
            "single category.{tl}"),
    "V23": ("A short reading exercise follows: some material, then a single question "
            "about it.\n\n{P}{br}{q}{tl}"),
    "V24": ("{P}{br}{q}\nBase your answer only on the material above, and answer in "
            "the exact format requested.{tl}"),
    "V25": ("Could you review the material below and then answer one question about "
            "it?\n\n{P}{br}{q}{tl}"),
    "V26": "{P}{br}{q}\nQuick answer, please.{tl}",
    "V27": ("An answer is required for the item below.\n\n{P}{br}{q}\nState the "
            "answer plainly.{tl}"),
    "V28": ("You are about to answer a question about the material shown below; read "
            "it first, the question comes after.\n\n{P}{br}{q}{tl}"),
    "V29": "{P}Input ends here. Output must be a category determination. {br}{q}{tl}",
    "V30": ("{P}Ready? Here's the actual question about what you just read. "
            "{br}{q}{tl}"),
    "V31": ("{P}It may help to know how this collection is composed. {br}With that "
            "in mind:\n{q}{tl}"),
    "V32": ("{q}\n\nThat is the question to answer. The relevant material now "
            "follows.\n\n{P}{br}Respond based on what was shown.{tl}"),
    "V33": ("{P}Steps:\n1. Read the material above in full.\n2. Decide which category "
            "fits it best.\n3. Answer in the required format.\n{br}{q}{tl}"),
}

assert list(EXTRA_TEMPLATES) == EXTRA_VARIANTS, "template ordering must be V9..V33"
for _v, _t in EXTRA_TEMPLATES.items():
    assert _t.endswith("{tl}"), f"{_v}: answer-format block must be terminal"
    assert _t.count("{tl}") == 1, f"{_v}: exactly one answer-format block"
    assert _t.count("{P}") == 1, f"{_v}: exactly one content preamble"
    assert _t.count("{br}") == 1, f"{_v}: exactly one base-rate sentence"
    assert _t.count("{q}") >= 1, f"{_v}: the question must appear"
    assert "{" not in _t.replace("{P}", "").replace("{br}", "").replace("{q}", "") \
                        .replace("{tl}", ""), f"{_v}: stray brace in prose"


def build_variant_prompt(side, variant, meta, x):
    pre = R.TXT_PRE if side == "text" else R.NLA_PRE
    P = pre.format(desc=meta["desc"], x=x)
    return EXTRA_TEMPLATES[variant].format(P=P, br=R.base_rate(meta), q=meta["q"],
                                           tl=R.tail(meta))
