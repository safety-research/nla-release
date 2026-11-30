# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

from typing import Any

from nla.schema import NLATokenMeta, compute_canonical_neighbors

# a CJK enclosed letter, virtually absent from English text, and a single token for Qwen3-8B
INJECTION_CHAR = "\u320e"
INJECTION_TOKEN_ID = 149705


def _tokenize_one(tokenizer: Any, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def find_injection_token(tokenizer: Any) -> tuple[str, int]:
    ids = _tokenize_one(tokenizer, INJECTION_CHAR)
    assert ids == [INJECTION_TOKEN_ID], (
        f"the injection character {INJECTION_CHAR!r} tokenizes to {ids} with "
        f"{tokenizer.name_or_path!r}, expected [{INJECTION_TOKEN_ID}] (the Qwen3-8B tokenizer)"
    )
    return INJECTION_CHAR, INJECTION_TOKEN_ID


def compute_critic_suffix_ids(tokenizer: Any, critic_template: str) -> list[int]:
    """Without the first suffix token, which can merge with the end of the explanation (`.` + `</text>` gives `.</`)."""
    assert "{explanation}" in critic_template, (
        f"critic_template must contain '{{explanation}}' placeholder: {critic_template!r}"
    )
    suffix_str = critic_template.split("{explanation}")[-1]
    suffix_ids = _tokenize_one(tokenizer, suffix_str)
    assert len(suffix_ids) >= 2, (
        f"critic template suffix {suffix_str!r} tokenized to {len(suffix_ids)} tokens — "
        f"need at least 2 so we can drop the BPE-boundary token and still have a "
        f"non-empty tail to verify. Lengthen the suffix."
    )
    return suffix_ids[1:]


def build_token_meta(
    tokenizer: Any,
    actor_template: str,
    critic_template: str | None = None,
) -> NLATokenMeta:
    inj_char, inj_id = find_injection_token(tokenizer)
    left_id, right_id = compute_canonical_neighbors(tokenizer, actor_template, inj_char, inj_id)

    suffix_ids = compute_critic_suffix_ids(tokenizer, critic_template) if critic_template else None

    return NLATokenMeta(
        injection_char=inj_char,
        injection_token_id=inj_id,
        injection_left_neighbor_id=left_id,
        injection_right_neighbor_id=right_id,
        critic_suffix_ids=suffix_ids,
    )
