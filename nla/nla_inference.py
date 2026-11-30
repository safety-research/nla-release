# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""Standalone inference client for an AV checkpoint, with no dependency on the `nla` package or miles.
Serve the checkpoint with SGLang and --disable-radix-cache (see README.md)."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import orjson
import torch
import yaml
from safetensors import safe_open
from transformers import AutoTokenizer


EXPLANATION_RE = re.compile(r"<explanation>\s*(.*?)\s*</explanation>", re.DOTALL)

INJECT_PLACEHOLDER = "<INJECT>"
# K, the number of injected slots, is read once at import
_NLA_K = int(os.environ.get("NLA_INJECT_TOKENS", "1"))


def _marker_string(cfg):
    return cfg.injection_char * _NLA_K


_EMBED_KEY = "model.embed_tokens.weight"


@dataclass(frozen=True)
class NLAConfig:
    d_model: int
    injection_char: str
    injection_token_id: int
    injection_left_neighbor_id: int
    injection_right_neighbor_id: int
    actor_prompt_template: str
    # L2 norm each injected vector is rescaled to
    injection_scale: float


def load_nla_config(checkpoint_dir: str | Path, tokenizer: Any) -> NLAConfig:
    meta_path = Path(checkpoint_dir) / "nla_meta.yaml"
    assert meta_path.exists(), (
        f"no nla_meta.yaml at {checkpoint_dir!r}. Not an NLA checkpoint — "
        f"the sidecar ships alongside config.json/safetensors. If you "
        f"received a checkpoint without it, ask the provider for the sidecar."
    )
    meta = yaml.safe_load(meta_path.read_text())

    kind = meta["kind"]
    assert kind == "nla_model", f"not a checkpoint sidecar: kind={kind!r}"
    d_model = meta["d_model"]

    inj_scale = meta.get("extraction", {}).get("injection_scale")
    assert inj_scale is not None, (
        f"nla_meta.yaml at {checkpoint_dir!r} has no extraction.injection_scale "
        f"(role={meta.get('role')!r}). Actor checkpoints always have it; point the "
        f"client at the AV checkpoint."
    )

    t = meta["tokens"]
    cfg = NLAConfig(
        d_model=d_model,
        injection_char=t["injection_char"],
        injection_token_id=t["injection_token_id"],
        injection_left_neighbor_id=t["injection_left_neighbor_id"],
        injection_right_neighbor_id=t["injection_right_neighbor_id"],
        actor_prompt_template=meta["prompt_templates"]["actor"],
        injection_scale=float(inj_scale),
    )

    # encode(), not convert_tokens_to_ids(): a byte-level BPE vocabulary is keyed on byte strings
    live_inj = tokenizer.encode(cfg.injection_char, add_special_tokens=False)
    assert live_inj == [cfg.injection_token_id], (
        f"tokenizer drift: {cfg.injection_char!r} → {live_inj}, sidecar says "
        f"[{cfg.injection_token_id}]. Multi-token = char split = wrong "
        f"tokenizer or vocab changed."
    )
    assert live_inj[0] != tokenizer.unk_token_id, (
        f"{cfg.injection_char!r} maps to UNK"
    )

    content = cfg.actor_prompt_template.format(injection_char=_marker_string(cfg))
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True, add_generation_prompt=True,
    )
    matches = [i for i, tok in enumerate(ids) if tok == cfg.injection_token_id]
    assert len(matches) == _NLA_K, (
        f"injection token appears {len(matches)}× in canonical prompt "
        f"(expected NLA_INJECT_TOKENS={_NLA_K}). Template: {content!r}"
    )
    assert matches == list(range(matches[0], matches[0] + _NLA_K)), (
        f"the {_NLA_K} markers must be consecutive (no BPE merge), got {matches}"
    )
    lo, hi = matches[0], matches[-1]
    assert 0 < lo and hi < len(ids) - 1
    assert ids[lo - 1] == cfg.injection_left_neighbor_id, (
        f"left neighbor drift: {ids[lo-1]} vs sidecar "
        f"{cfg.injection_left_neighbor_id}"
    )
    assert ids[hi + 1] == cfg.injection_right_neighbor_id, (
        f"right neighbor drift: {ids[hi+1]} vs sidecar "
        f"{cfg.injection_right_neighbor_id}"
    )

    return cfg


def load_embedding_only(
    checkpoint_dir: str | Path,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.nn.Embedding:
    root = Path(checkpoint_dir)

    index_path = root / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        shard = root / weight_map[_EMBED_KEY]
    else:
        shard = root / "model.safetensors"
        assert shard.exists(), f"no model.safetensors or .index.json at {root!r}"

    with safe_open(str(shard), framework="pt") as f:
        weight = f.get_tensor(_EMBED_KEY).to(dtype)

    vocab, d = weight.shape
    embed = torch.nn.Embedding(vocab, d, _weight=weight)
    embed.requires_grad_(False)
    embed.eval()
    return embed


def normalize_activation(v: torch.Tensor, target_scale: float) -> torch.Tensor:
    norm_fp32 = v.float().norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return v / (norm_fp32 / target_scale).to(v.dtype)


def inject_at_marked_positions(
    input_ids: torch.Tensor,      # [1, T]
    embeddings: torch.Tensor,     # [1, T, d]
    vectors: torch.Tensor,        # [N, d], one row per marker
    inj_id: int, left_id: int, right_id: int,
    skip_neighbor_check: bool = False,
) -> torch.Tensor:
    """A marker counts only when its neighbors match `left_id` and `right_id`, which rejects the character in
    pasted text. For K > 1 the inner neighbors are markers, so pass `skip_neighbor_check=True`."""
    seq_len = input_ids.shape[-1]
    assert input_ids.shape == embeddings.shape[:-1]
    assert vectors.ndim == 2 and vectors.shape[1] == embeddings.shape[-1]
    out = embeddings.clone()
    vectors = vectors.to(out.device, out.dtype)
    vec_idx = 0
    for b, p in (input_ids == inj_id).nonzero().tolist():
        if p == 0 or p == seq_len - 1:
            continue
        if not skip_neighbor_check and (
            input_ids[b, p - 1] != left_id or input_ids[b, p + 1] != right_id
        ):
            continue
        out[b, p] = vectors[vec_idx]
        vec_idx += 1
    assert vec_idx == vectors.shape[0], (
        f"found {vec_idx} injection sites with correct neighbors, expected "
        f"{vectors.shape[0]}. Template drift, tokenizer mismatch, or prompt "
        f"missing the injection marker."
    )
    return out


class NLAClient:
    def __init__(
        self,
        checkpoint_dir: str | Path,
        sglang_url: str = "http://localhost:30000",
    ):
        checkpoint_dir = Path(checkpoint_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(checkpoint_dir), trust_remote_code=True
        )
        self.cfg = load_nla_config(checkpoint_dir, self.tokenizer)

        self.embed = load_embedding_only(checkpoint_dir, dtype=torch.bfloat16)

        assert self.embed.weight.shape[1] == self.cfg.d_model, (
            f"embedding d={self.embed.weight.shape[1]} != sidecar "
            f"d_model={self.cfg.d_model}. Wrong checkpoint for this sidecar."
        )

        self.sglang_url = sglang_url.rstrip("/")
        _to = float(os.environ.get("NLA_EVAL_HTTP_TIMEOUT", "120.0"))  # seconds
        self._http = httpx.Client(timeout=httpx.Timeout(_to))

        print(
            f"[NLAClient] {checkpoint_dir.name}: d_model={self.cfg.d_model} "
            f"inj_scale={self.cfg.injection_scale} "
            f"inj_char={self.cfg.injection_char!r}(id={self.cfg.injection_token_id})"
        )

    def _build_embeds(
        self, v_raw: torch.Tensor, prompt_content: str | None,
    ) -> tuple[np.ndarray, int]:
        """Returns (fp32 embeddings [T, d] with the activation injected, prompt length in tokens)."""
        marker = _marker_string(self.cfg)
        if prompt_content is None:
            content = self.cfg.actor_prompt_template.format(injection_char=marker)
        else:
            assert INJECT_PLACEHOLDER in prompt_content, (
                f"custom prompt must contain {INJECT_PLACEHOLDER!r}"
            )
            content = prompt_content.replace(INJECT_PLACEHOLDER, marker)

        input_ids = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True, add_generation_prompt=True,
        )
        ids_t = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0)

        with torch.no_grad():
            # fp32 for the injection math and because numpy has no bf16
            embeds = self.embed(ids_t).float()

        assert torch.isfinite(v_raw).all(), "activation has NaN/Inf"
        # [K*d] -> [K, d], and each slot is normalized separately
        v_scaled = normalize_activation(
            v_raw.float().view(_NLA_K, -1), self.cfg.injection_scale
        )

        injected = inject_at_marked_positions(
            ids_t, embeds, v_scaled,
            self.cfg.injection_token_id,
            self.cfg.injection_left_neighbor_id,
            self.cfg.injection_right_neighbor_id,
            skip_neighbor_check=_NLA_K > 1,
        )
        # SGLang takes [T, d] without a batch axis, and orjson needs a contiguous array
        return injected[0].contiguous().numpy(), len(input_ids)

    def _sglang_generate(
        self, embeds_np: np.ndarray, **sampling: object
    ) -> dict[str, Any]:
        # Send embeddings only. With input_ids also present, SGLang's logprob bookkeeping misaligns with the forward.
        # The default bf16 body needs the patched SGLang. NLA_EMBEDS_JSON=1 sends the fp32 list stock SGLang accepts.
        sp = {"temperature": 1.0, "max_new_tokens": 200,
              "skip_special_tokens": False}
        sp.update(sampling)
        if os.environ.get("NLA_EMBEDS_JSON") == "1":
            body = orjson.dumps(
                {"input_embeds": embeds_np, "sampling_params": sp},
                option=orjson.OPT_SERIALIZE_NUMPY,
            )
        else:
            import base64
            raw = (torch.from_numpy(np.ascontiguousarray(embeds_np))
                   .to(torch.bfloat16).view(torch.int16).numpy().tobytes())
            body = orjson.dumps(
                {"input_embeds_b64_bf16": base64.b64encode(raw).decode(),
                 "input_embeds_shape": list(embeds_np.shape),
                 "sampling_params": sp},
            )
        resp = self._http.post(
            f"{self.sglang_url}/generate",
            content=body, headers={"Content-Type": "application/json"},
        )
        resp.raise_for_status()
        out = resp.json()
        return out[0] if isinstance(out, list) else out

    def generate(
        self,
        activation: Iterable[float] | np.ndarray | torch.Tensor,
        *,
        prompt: str | None = None,
        extract_explanation: bool = True,
        **sampling: object,
    ) -> str:
        """`activation` is one raw vector of shape [K*d_model], earliest slot first."""
        v = torch.as_tensor(np.asarray(activation, dtype=np.float32))
        if v.numel() != self.cfg.d_model * _NLA_K:
            # exit, not raise: a caller that catches per-request exceptions would record an error for every vector
            import sys
            src_k = (v.numel() // self.cfg.d_model
                     if v.numel() % self.cfg.d_model == 0 else "?")
            print(f"[NLAClient] FATAL: activation has {v.numel()} elements, expected "
                  f"K*d_model = {_NLA_K}*{self.cfg.d_model} = {_NLA_K * self.cfg.d_model} "
                  f"(NLA_INJECT_TOKENS={_NLA_K}); the vector holds K={src_k} slots. Rebuild "
                  f"the activations for K={_NLA_K} or set NLA_INJECT_TOKENS to match the "
                  f"checkpoint.", file=sys.stderr, flush=True)
            os._exit(7)

        embeds_np, _ = self._build_embeds(v, prompt)
        out = self._sglang_generate(embeds_np, **sampling)
        text = out["text"]

        if not extract_explanation:
            return text
        m = EXPLANATION_RE.search(text)
        if m is None:
            print(f"[NLAClient] WARNING: no <explanation> tags. "
                  f"Raw[:200]={text[:200]!r}")
            return text
        return m.group(1).strip()


def _main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", help="HF-format NLA actor dir (with nla_meta.yaml)")
    ap.add_argument("--sglang-url", default="http://localhost:30000")
    ap.add_argument("--parquet", default=None,
                    help="Parquet with activation_vector column. Default: "
                         "smoke-test with one random vector.")
    ap.add_argument("--n", type=int, default=3, help="rows to sample from parquet")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--prompt", default=None,
                    help="Custom user content with <INJECT> marker. Default: "
                         "sidecar's actor template (recommended).")
    ap.add_argument("--raw", action="store_true",
                    help="Print raw output (no tag extraction)")
    args = ap.parse_args()

    client = NLAClient(args.checkpoint, sglang_url=args.sglang_url)

    if args.parquet is None:
        print("[smoke] No parquet — generating for one random vector.")
        v = np.random.randn(client.cfg.d_model * _NLA_K).astype(np.float32)
        out = client.generate(
            v, prompt=args.prompt,
            temperature=args.temperature, max_new_tokens=args.max_new_tokens,
            extract_explanation=not args.raw,
        )
        print(f"\n{out}\n")
        return

    import pyarrow.parquet as pq
    pf = pq.ParquetFile(args.parquet)
    batch = next(pf.iter_batches(batch_size=args.n, columns=["activation_vector"]))
    flat = batch.column("activation_vector").flatten().to_numpy(
        zero_copy_only=False).astype(np.float32)
    vecs = flat.reshape(len(batch), -1)

    for i, v in enumerate(vecs):
        out = client.generate(
            v, prompt=args.prompt,
            temperature=args.temperature, max_new_tokens=args.max_new_tokens,
            extract_explanation=not args.raw,
        )
        print(f"─── [{i}]  ||v||={np.linalg.norm(v):.1f} ─────────────────────")
        print(out)
        print()


if __name__ == "__main__":
    _main()
