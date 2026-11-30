# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import datetime
from dataclasses import dataclass, replace
from typing import Any

import yaml

from nla.schema import SCALE_SQRT_D, compute_canonical_neighbors, resolve_target_scale, sidecar_path_for


def resolve_sidecar_source(
    *,
    explicit: str | None,
    hf_checkpoint: str | None,
    prompt_data: str | None,
) -> str:
    """A checkpoint's sidecar comes before the dataset's because it has the scales that model was trained with."""
    if explicit is not None:
        return explicit
    if hf_checkpoint and sidecar_path_for(hf_checkpoint).exists():
        return hf_checkpoint
    assert prompt_data is not None, (
        "no sidecar source available — set --nla-sidecar-source, or ensure "
        "hf_checkpoint has nla_meta.yaml, or set --prompt-data"
    )
    return prompt_data


def load_nla_config_from_args(args, tokenizer) -> tuple["NLAConfig", str]:
    """Training and rollout both call this, so that they inject at the same scale."""
    # the warm starts (--debug-train-only) start no SGLang server
    if not getattr(args, "debug_train_only", False):
        assert getattr(args, "sglang_disable_radix_cache", False), (
            "NLA requires --sglang-disable-radix-cache. The radix cache keys on token "
            "IDs; NLA injects raw activations at the marker token, so different "
            "activations with the same template would cache-hit → silent wrong output."
        )
    sidecar_source = resolve_sidecar_source(
        explicit=args.nla_sidecar_source,
        hf_checkpoint=args.hf_checkpoint,
        prompt_data=args.prompt_data,
    )
    cfg = load_nla_config(sidecar_source, tokenizer)
    cli_inj_scale = args.nla_injection_scale
    if cli_inj_scale is not None:
        cfg = replace(cfg, injection_scale=resolve_target_scale(cli_inj_scale, cfg.d_model))
    return cfg, sidecar_source


@dataclass(frozen=True)
class NLAConfig:
    d_model: int
    injection_char: str
    injection_token_id: int
    injection_left_neighbor_id: int
    injection_right_neighbor_id: int
    actor_prompt_template: str
    critic_prompt_template: str | None
    critic_num_layers: int | None  # 0-based index of the last decoder block the critic keeps (depth - 1)

    # last tokens of every critic prompt, without the first suffix token (it can merge with the explanation's end)
    critic_suffix_ids: list[int] | None = None

    # L2 norm an activation is rescaled to before injection. None = unset (actor training requires a value).
    injection_scale: float | None = None
    # L2 norm prediction and gold are both rescaled to before the MSE. None = MSE on raw vectors.
    mse_scale: float | None = None


def load_nla_config(sidecar_source: str, tokenizer) -> NLAConfig:
    meta_path = sidecar_path_for(sidecar_source)
    meta = yaml.safe_load(meta_path.read_text())

    kind = meta["kind"]
    assert kind in ("nla_model", "nla_dataset"), f"unknown sidecar kind: {kind!r}"

    if kind == "nla_dataset":
        extraction = meta["extraction"]
        d_model = extraction["d_model"]
    else:
        d_model = meta["d_model"]
        extraction = meta.get("extraction", {})

    # An absent mse_scale means sqrt(d_model), and only an explicit null gives the raw MSE.
    injection_scale = resolve_target_scale(extraction.get("injection_scale"), d_model)
    mse_scale = resolve_target_scale(extraction.get("mse_scale", SCALE_SQRT_D), d_model)

    t = meta["tokens"]
    templates = meta.get("prompt_templates", {})
    critic_meta = meta.get("critic") or {}
    critic_k = critic_meta.get("extraction_layer_index")

    cfg = NLAConfig(
        d_model=d_model,
        injection_char=t["injection_char"],
        injection_token_id=t["injection_token_id"],
        injection_left_neighbor_id=t["injection_left_neighbor_id"],
        injection_right_neighbor_id=t["injection_right_neighbor_id"],
        actor_prompt_template=templates["actor"],
        critic_prompt_template=templates.get("critic"),
        critic_num_layers=critic_k,
        critic_suffix_ids=t.get("critic_suffix_ids"),
        injection_scale=injection_scale,
        mse_scale=mse_scale,
    )

    # encode(), because convert_tokens_to_ids() returns None for a unicode character in a byte-level BPE vocabulary
    live_inj_ids = tokenizer.encode(cfg.injection_char, add_special_tokens=False)
    assert live_inj_ids == [cfg.injection_token_id], (
        f"tokenizer drift: {cfg.injection_char!r} → {live_inj_ids}, "
        f"sidecar says [{cfg.injection_token_id}]. "
        f"Multi-token means the char split — wrong tokenizer or vocab changed."
    )
    assert live_inj_ids[0] != tokenizer.unk_token_id, (
        f"{cfg.injection_char!r} maps to UNK — pick a different marker"
    )

    live_left, live_right = compute_canonical_neighbors(
        tokenizer, cfg.actor_prompt_template, cfg.injection_char, cfg.injection_token_id
    )
    assert live_left == cfg.injection_left_neighbor_id, (
        f"left neighbor drift: tokenizer gives {live_left}, "
        f"sidecar says {cfg.injection_left_neighbor_id}"
    )
    assert live_right == cfg.injection_right_neighbor_id, (
        f"right neighbor drift: tokenizer gives {live_right}, "
        f"sidecar says {cfg.injection_right_neighbor_id}"
    )

    return cfg


def verify_critic_suffix(tokens: list[int], suffix_ids: list[int], context: str = "") -> None:
    n = len(suffix_ids)
    actual = tokens[-n:]
    assert actual == suffix_ids, (
        f"critic prompt suffix mismatch{' (' + context + ')' if context else ''}: "
        f"expected tokens[-{n}:] == {suffix_ids}, got {actual}. "
        f"Template drift or tokenizer version changed the suffix encoding."
    )


def write_model_sidecar(checkpoint_dir: str, cfg: NLAConfig, *, role: str, stage: str,
                        base_checkpoint: str, trained_on: list[str],
                        parent_checkpoints: list[str], created_by: str,
                        training_args: dict[str, Any] | None = None) -> None:
    meta: dict[str, Any] = {
        "kind": "nla_model",
        "schema_version": 2,
        "role": role,
        "stage": stage,
        "base_checkpoint": base_checkpoint,
        "d_model": cfg.d_model,
        "extraction": {
            "injection_scale": cfg.injection_scale,
            "mse_scale": cfg.mse_scale,
        },
        "tokens": {
            "injection_char": cfg.injection_char,
            "injection_token_id": cfg.injection_token_id,
            "injection_left_neighbor_id": cfg.injection_left_neighbor_id,
            "injection_right_neighbor_id": cfg.injection_right_neighbor_id,
            "critic_suffix_ids": cfg.critic_suffix_ids,
        },
        "prompt_templates": {
            "actor": cfg.actor_prompt_template,
            "critic": cfg.critic_prompt_template,
        },
        "trained_on": trained_on,
        "parent_checkpoints": parent_checkpoints,
        "created_at": datetime.datetime.now(tz=datetime.timezone.utc).isoformat(),
        "created_by": created_by,
    }
    if cfg.critic_num_layers is not None:
        meta["critic"] = {"extraction_layer_index": cfg.critic_num_layers}
    if training_args:
        meta["training"] = training_args
    out_path = sidecar_path_for(checkpoint_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(meta, sort_keys=False))
