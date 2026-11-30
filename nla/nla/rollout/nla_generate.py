# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import asyncio
import base64
import dataclasses
import logging
import os
import threading
import time
from typing import Any

import numpy as np
import torch

from miles.rollout.generate_utils.generate_endpoint_utils import (
    compute_request_payload,
    update_sample_from_response,
)
from miles.rollout.inference_rollout.inference_rollout_train import get_worker_urls
from miles.utils.processing_utils import load_tokenizer
from miles.utils.types import Sample

from nla.config import load_nla_config, load_nla_config_from_args
from nla.injection import inject_at_marked_positions
from nla.models import embed_dump_path, load_embedding_only
from nla.schema import (
    MM_ACTIVATION_KEY, MM_CRITIC_TOKENS_KEY, MM_PREFIX_KEY,
    extract_explanation, normalize_activation, sidecar_path_for,
)

_logger = logging.getLogger(__name__)

_TOKENIZER = None
_CFG = None
_EMBED: torch.nn.Embedding | None = None
_EMBED_MTIME: float = 0.0

# Requests go to the engines directly, since relaying every multi-MB body would make the router the bottleneck.
_ENGINE_URLS: list[str] | None = None
_ENGINE_URLS_LOCK = asyncio.Lock()

_PREFIX_READER = None
_PREFIX_READER_LOCK = threading.Lock()


def _rollout_prefix_reader():
    global _PREFIX_READER
    if _PREFIX_READER is None:
        with _PREFIX_READER_LOCK:
            if _PREFIX_READER is None:
                from nla.prefix_reader import PrefixReader
                _PREFIX_READER = PrefixReader(
                    index_path=os.environ["NLA_PREFIX_INDEX"],
                    shard_dir=os.environ["NLA_PREFIX_SHARD_DIR"],
                )
    return _PREFIX_READER


_ANCHOR_POOLER = None
_ANCHOR_POOLER_MTIME = None
_ANCHOR_POOLER_LAST_STAT = 0.0
_ANCHOR_POOLER_LOCK = threading.Lock()


def _pool_rl_on() -> bool:
    return os.environ.get("NLA_ANCHOR_POOL_RL_TRAIN") == "1"


def _live_anchor_pooler():
    global _ANCHOR_POOLER, _ANCHOR_POOLER_MTIME, _ANCHOR_POOLER_LAST_STAT
    from nla.anchor_prefix_pooler import AnchorPrefixPooler
    live = os.environ["NLA_ANCHOR_POOL_LIVE"]
    _now = time.monotonic()
    if _ANCHOR_POOLER is None or (_now - _ANCHOR_POOLER_LAST_STAT) > 5.0:
        _ANCHOR_POOLER_LAST_STAT = _now
        try:
            _mt = os.stat(live).st_mtime
        except OSError:
            _mt = _ANCHOR_POOLER_MTIME  # mid-replace: keep the current pooler, retry at the next stat
        if _ANCHOR_POOLER is None or _mt != _ANCHOR_POOLER_MTIME:
            with _ANCHOR_POOLER_LOCK:
                try:
                    _mt = os.stat(live).st_mtime
                except OSError:
                    _mt = _ANCHOR_POOLER_MTIME
                if _ANCHOR_POOLER is None or _mt != _ANCHOR_POOLER_MTIME:
                    _p = AnchorPrefixPooler.load(live, map_location="cpu").eval().float()
                    _ANCHOR_POOLER = _p
                    _ANCHOR_POOLER_MTIME = _mt
                    print(f"[NLA-ATTNPOOL] rollout: loaded live pooler (mtime {_mt}, "
                          f"tau={float(_p.tau.detach()):.3f})", flush=True)
    return _ANCHOR_POOLER


_POOL_EXECUTOR = None
_POOL_BATCH = 64
_POOL_READERS = 32
_POOL_CPU_THREADS = 16

_PREFETCH_Z: dict[tuple, torch.Tensor] = {}       # (doc_id, n_raw_tokens) -> pooled z, [d] fp32 CPU


def _pool_executor():
    global _POOL_EXECUTOR
    if _POOL_EXECUTOR is None:
        from concurrent.futures import ThreadPoolExecutor
        _POOL_EXECUTOR = ThreadPoolExecutor(max_workers=_POOL_READERS,
                                            thread_name_prefix="nla-prefix-read")
    return _POOL_EXECUTOR


def _read_prefix_safe(reader, key):
    doc_id, n_raw_tokens = key
    try:
        return reader.get(doc_id, n_raw_tokens).float()  # [n_prefix, d] fp32
    except Exception as e:  # noqa: BLE001 — isolate one bad read from the batch
        _logger.warning(f"[NLA-ATTNPOOL] read failed for {key}: {e!r} — using zeros")
        return torch.zeros(1, reader.d_model, dtype=torch.float32)


_POOL_THREADS_SET = False


def _packed_pool_forward(pooler, prefixes):
    """AnchorPrefixPooler.forward for a packed batch. W_v comes after the attention sum, equal by linearity."""
    import torch.nn.functional as F
    lens = torch.tensor([p.shape[0] for p in prefixes], dtype=torch.long)
    B = lens.numel()
    P = torch.cat([p.to(torch.float32) for p in prefixes], dim=0)          # [N, d]
    N = P.shape[0]
    seg = torch.repeat_interleave(torch.arange(B), lens)                     # [N]
    ends = torch.cumsum(lens, 0) - 1                                         # anchor row per segment
    q = F.normalize(P[ends], dim=-1)                                         # prefix[-1] == anchor
    k = F.normalize(pooler.k_proj(P), dim=-1)                                # [N, d]
    logits = pooler.tau * (k * q.index_select(0, seg)).sum(-1)               # [N]
    excl = torch.zeros(N, dtype=torch.bool)
    excl[ends] = lens > 1                                                    # drop anchor if others exist
    logits = logits.masked_fill(excl, float("-inf"))
    mx = torch.full((B,), float("-inf")).scatter_reduce(0, seg, logits, reduce="amax")
    e = torch.exp(logits - mx.index_select(0, seg))
    den = torch.zeros(B).index_add_(0, seg, e)
    a = e / den.index_select(0, seg)                                         # [N]
    pooled = torch.zeros(B, P.shape[1]).index_add_(0, seg, a.unsqueeze(1) * P)
    return pooler.v_proj(pooled)                                             # [B, d]


def _batched_forward_sync(prefixes):
    global _POOL_THREADS_SET
    # Ray actors get OMP_NUM_THREADS=1. Raised for this forward only, so small per-sample ops stay single-threaded.
    _prev_threads = torch.get_num_threads()
    torch.set_num_threads(_POOL_CPU_THREADS)
    if not _POOL_THREADS_SET:
        _POOL_THREADS_SET = True
        print(f"[NLA-ATTNPOOL] pooler CPU threads={torch.get_num_threads()} (restored to "
              f"{_prev_threads} after each forward)", flush=True)
    try:
        pooler = _live_anchor_pooler()
        with torch.no_grad():
            return _packed_pool_forward(pooler, prefixes).float()
    finally:
        torch.set_num_threads(_prev_threads)


async def maybe_prefetch_prefix_pools(samples):
    """Called by the miles patch once per rollout with all its samples, list[list[Sample]] (GRPO groups)."""
    if not _pool_rl_on():
        return
    if len(_PREFETCH_Z) > 8192:
        _PREFETCH_Z.clear()
    keys, seen = [], set()
    for s in (s for group in samples for s in group):
        md = getattr(s, "metadata", None) or {}
        doc_id = md.get("doc_id")
        nrt = md.get("n_raw_tokens")
        if doc_id is None or nrt is None:
            continue
        key = (doc_id, int(nrt))
        if key in _PREFETCH_Z or key in seen:
            continue
        seen.add(key)
        keys.append(key)
    if not keys:
        return
    reader = _rollout_prefix_reader()
    loop = asyncio.get_running_loop()
    ex = _pool_executor()
    prefixes = await asyncio.gather(
        *[loop.run_in_executor(ex, _read_prefix_safe, reader, k) for k in keys]
    )
    n_batches = 0
    for i in range(0, len(keys), _POOL_BATCH):
        chunk = keys[i:i + _POOL_BATCH]
        zs = await asyncio.to_thread(_batched_forward_sync, prefixes[i:i + _POOL_BATCH])
        for j, k in enumerate(chunk):
            _PREFETCH_Z[k] = zs[j].clone()
        n_batches += 1
    print(f"[NLA-ATTNPOOL] prefetch: {len(keys)} unique keys, {n_batches} batches", flush=True)


def _lazy_init(args):
    global _TOKENIZER, _CFG, _EMBED
    if _TOKENIZER is not None:
        return
    _TOKENIZER = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
    # Same helper as NLAFSDPActor.init, so rollout and training resolve the same injection_scale.
    cfg, sidecar_source = load_nla_config_from_args(args, _TOKENIZER)
    # The critic sidecar's prompt template, as in reward.py, so the critic trains on the tokens the reward reads.
    _critic_sc = getattr(args, "critic_load", None)
    if _critic_sc and sidecar_path_for(_critic_sc).exists():
        _ar_template = load_nla_config(_critic_sc, _TOKENIZER).critic_prompt_template
        if _ar_template is not None:
            cfg = dataclasses.replace(cfg, critic_prompt_template=_ar_template)
            print(f"[NLA] AR prompt template from the critic sidecar {_critic_sc}: "
                  f"...{_ar_template[-28:]!r}", flush=True)
    assert cfg.critic_prompt_template is not None, (
        f"RL rollout needs critic_prompt_template in sidecar ({sidecar_source!r}) "
        f"to build critic tokens for simultaneous AR training."
    )
    _CFG = cfg
    _EMBED = load_embedding_only(args.hf_checkpoint, dtype=torch.bfloat16)


_LAST_EMBED_CHECK: float = 0.0


def _maybe_reload_embed(args):
    """At most one check per second, since stat on network storage blocks the event loop."""
    global _EMBED_MTIME, _LAST_EMBED_CHECK
    now = time.monotonic()
    if now - _LAST_EMBED_CHECK < 1.0:
        return
    _LAST_EMBED_CHECK = now
    dump_path = embed_dump_path(args.save)
    if not dump_path.exists():
        return
    mtime = dump_path.stat().st_mtime
    if mtime == _EMBED_MTIME:
        return
    weight = torch.load(dump_path, map_location="cpu", weights_only=True)
    assert weight.shape == _EMBED.weight.shape, (
        f"dumped embedding shape {tuple(weight.shape)} != cached "
        f"{tuple(_EMBED.weight.shape)} — model vocab/d_model changed mid-run?"
    )
    _EMBED.weight.data = weight
    _EMBED_MTIME = mtime


async def _batched_pool_z_for_sample(sample):
    doc_id = sample.metadata.get("doc_id")
    if _pool_rl_on() and doc_id is not None:
        nrt = sample.metadata.get("n_raw_tokens")
        if nrt is not None:
            z = _PREFETCH_Z.get((doc_id, int(nrt)))
            if z is not None:
                return z
        key = (doc_id, int(nrt))
        print(f"[NLA-ATTNPOOL] prefetch miss for {key}: pooled on demand", flush=True)
        prefix = await asyncio.get_running_loop().run_in_executor(
            _pool_executor(), _read_prefix_safe, _rollout_prefix_reader(), key)
        return (await asyncio.to_thread(_batched_forward_sync, [prefix]))[0]
    return None


# The samples of a GRPO group share prompt, activation and pooled slot, so the embeddings are built once per group.
_PREP_MEMO: dict = {}
_PREP_EXECUTOR = None
_GEN_CLIENTS = None


def _prep_executor():
    global _PREP_EXECUTOR
    if _PREP_EXECUTOR is None:
        from concurrent.futures import ThreadPoolExecutor
        _PREP_EXECUTOR = ThreadPoolExecutor(4, thread_name_prefix="nla-prep")
    return _PREP_EXECUTOR


def _gen_client(args, i):
    global _GEN_CLIENTS
    if _GEN_CLIENTS is None:
        import httpx
        n = 16
        conc = args.sglang_server_concurrency * args.rollout_num_gpus // args.rollout_num_gpus_per_engine
        _GEN_CLIENTS = [httpx.AsyncClient(limits=httpx.Limits(max_connections=conc // n + 1),
                                          timeout=httpx.Timeout(None)) for _ in range(n)]
    return _GEN_CLIENTS[i % len(_GEN_CLIENTS)]


_UPLOAD_SEM = None


async def _post_upload_bounded(client, url, payload, max_retries=60):
    """miles' http_utils._post with a semaphore that bounds the body upload only, not the generation after it."""
    global _UPLOAD_SEM
    import orjson
    if _UPLOAD_SEM is None:
        _UPLOAD_SEM = asyncio.Semaphore(128)
    body = await asyncio.to_thread(orjson.dumps, payload, option=orjson.OPT_SERIALIZE_NUMPY)
    headers = {"Content-Type": "application/json", "Content-Length": str(len(body))}
    for attempt in range(1, max_retries + 1):
        await _UPLOAD_SEM.acquire()
        held = [True]

        def _release():
            if held[0]:
                held[0] = False
                _UPLOAD_SEM.release()

        async def _body():
            try:
                yield body
            finally:
                _release()
        try:
            r = await client.post(url, content=_body(), headers=headers)
            r.raise_for_status()
            return r.json()
        except Exception as e:  # noqa: BLE001 — same policy as miles _post
            _logger.info(f"Error: {e}, retrying... (attempt {attempt}/{max_retries}, url={url})")
            if attempt >= max_retries:
                raise
            await asyncio.sleep(1)
        finally:
            _release()


async def _prep_for_sample(args, messages, sample, sampling_params):
    memo = sample.group_index is not None
    key = (sample.group_index, sample.metadata.get("doc_id"), sample.metadata.get("n_raw_tokens"))
    loop = asyncio.get_running_loop()
    ent = _PREP_MEMO.get(key) if memo else None
    if ent is None:
        fut = loop.create_future()
        if memo:
            if len(_PREP_MEMO) > 4096:
                _PREP_MEMO.clear()
            _PREP_MEMO[key] = ent = [fut, args.n_samples_per_prompt]
        try:
            pooled_z = await _batched_pool_z_for_sample(sample)
            res = await loop.run_in_executor(
                _prep_executor(), _prep_payload_sync, args, messages, sample.metadata["activation_vector"],
                sampling_params, sample.index,
                sample.metadata.get("doc_id"), sample.metadata.get("n_raw_tokens"), pooled_z)
            fut.set_result(res)
        except BaseException as e:
            fut.set_exception(e)
            _PREP_MEMO.pop(key, None)
            raise
        if not memo:
            return res
    res = await ent[0]
    ent[1] -= 1
    if ent[1] <= 0:
        _PREP_MEMO.pop(key, None)
    input_ids, v_raw, embeds_out, _payload, _halt = res
    # per-sample payload: sampling_params differ per sample (deterministic-inference seed)
    payload, halt_status = compute_request_payload(args, input_ids=list(input_ids),
                                                   sampling_params=sampling_params)
    if payload is None:
        embeds_out = None
    return list(input_ids), v_raw.clone(), embeds_out, payload, halt_status


def _critic_prompt(explanation: str) -> str:
    return _CFG.critic_prompt_template.format(explanation=explanation)


def _prep_payload_sync(args, messages, activation_vector, sampling_params, sample_index,
                       doc_id=None, n_raw_tokens=None, pooled_z=None):
    prompt_str = _TOKENIZER.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    # add_special_tokens=False: the chat template already contains any BOS token.
    input_ids = _TOKENIZER.encode(prompt_str, add_special_tokens=False)
    ids_tensor = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0)  # [1, T]

    with torch.no_grad():
        embeds = _EMBED(ids_tensor).float()  # [1, T, d]

    v_np = np.asarray(activation_vector, dtype=np.float32)
    assert np.isfinite(v_np).all(), (
        f"activation_vector has NaN/Inf (sample index={sample_index}). "
        f"Bad activation extraction — check the parquet."
    )
    # activation_vector is [K*d], earliest slot first, injected at K consecutive markers.
    _nla_K = int(os.environ.get("NLA_INJECT_TOKENS", "1"))
    _d_model = embeds.shape[-1]
    # With attention pooling the parquet carries K-1 slots and the pooled z is appended as slot K.
    _pool = _pool_rl_on()
    _exp_slots = (_nla_K - 1 if _pool else _nla_K)
    assert v_np.size == _exp_slots * _d_model, (
        f"activation width {v_np.size} != {_exp_slots} * d_model({_d_model}) "
        f"(K={_nla_K}, attention pooling={_pool}, sample index={sample_index})"
    )
    v_raw = torch.from_numpy(v_np).view(_exp_slots, -1)  # [K or K-1, d]
    if _pool and doc_id is not None:
        assert pooled_z is not None, (
            f"attention pooling: no batched z for (doc_id={doc_id}, nrt={n_raw_tokens})")
        v_raw = torch.cat([v_raw.float(), pooled_z.view(1, -1).float()], dim=0)
        assert v_raw.shape[0] == _nla_K, (
            f"anchor splice produced {v_raw.shape[0]} slots, expected K={_nla_K}")
    v_scaled = normalize_activation(v_raw, _CFG.injection_scale)

    embeds_injected = inject_at_marked_positions(
        ids_tensor, embeds, v_scaled,
        _CFG.injection_token_id, _CFG.injection_left_neighbor_id,
        _CFG.injection_right_neighbor_id,
        skip_neighbor_check=(_nla_K > 1),
    )  # [1, T, d]

    payload, halt_status = compute_request_payload(
        args, input_ids=input_ids, sampling_params=sampling_params
    )
    embeds_out: tuple[str, list[int]] | None = None
    if payload is not None:
        flat = embeds_injected[0].contiguous()
        # bf16 bytes viewed as int16 (numpy has no bf16). The patched SGLang casts the embeddings to bf16 anyway.
        buf = flat.to(torch.bfloat16).view(torch.int16).numpy().tobytes()
        embeds_out = (base64.b64encode(buf).decode("ascii"), list(flat.shape))
    return input_ids, v_raw, embeds_out, payload, halt_status


async def _resolve_url(args, sample_index: int) -> str:
    global _ENGINE_URLS
    if _ENGINE_URLS is None:
        async with _ENGINE_URLS_LOCK:
            if _ENGINE_URLS is None:
                urls = await get_worker_urls(args)
                assert urls, "router /workers returned empty — engines not registered yet"
                _ENGINE_URLS = urls
                _logger.info(f"[NLA] bypassing router, {len(urls)} engines: {urls}")
    return f"{_ENGINE_URLS[sample_index % len(_ENGINE_URLS)]}/generate"


async def generate(args, sample: Sample, sampling_params: dict[str, Any]) -> Sample:
    _lazy_init(args)
    _maybe_reload_embed(args)
    url = await _resolve_url(args, sample.index)

    messages = sample.prompt
    assert isinstance(messages, list), (
        f"nla_generate requires list[dict] prompt (got {type(messages).__name__}). "
        f"NLADataSource keeps list prompts as messages; the injection-character "
        f"substitution happens there."
    )

    input_ids, v_raw, embeds_out, payload, halt_status = await _prep_for_sample(
        args, messages, sample, sampling_params,
    )
    if payload is None:
        sample.status = halt_status
        return sample
    # SGLang must receive only input_embeds. Given input_ids too, it could use them for its log-prob bookkeeping.
    del payload["input_ids"]
    payload["input_embeds_b64_bf16"], payload["input_embeds_shape"] = embeds_out

    output = await _post_upload_bounded(_gen_client(args, sample.index), url, payload)
    assert isinstance(output, dict) and "meta_info" in output, (
        f"SGLang rejected request: {output!r}. If the error mentions 'Either "
        f"text, input_ids or input_embeds should be provided', your SGLang server "
        f"is missing the NLA transport patch — apply "
        f"third_party/sglang/nla_sglang_release.patch to your SGLang checkout "
        f"(see README.md) and restart the server."
    )

    # More output log-probs than max_new_tokens means SGLang retracted and restarted the request.
    _lps = output["meta_info"].get("output_token_logprobs")
    _max = payload["sampling_params"].get("max_new_tokens")
    if _lps and _max is not None and len(_lps) > _max:
        _fin = output["meta_info"].get("finish_reason")
        _logger.warning(
            f"sglang retract-logprob leak: idx={sample.index} "
            f"recv={len(_lps)} > max_new={_max} finish={_fin}. "
            f"Letting through (dropping it would time out NCCL); more --sglang-mem-fraction-static avoids it."
        )
    # miles' response parser turns missing output_token_logprobs into empty lists, which GRPO would train on.
    if output.get("text"):
        assert output["meta_info"].get("output_token_logprobs"), (
            f"SGLang returned no output_token_logprobs (input_embeds path). "
            f"Check --sglang-disable-radix-cache is set and SGLang version "
            f"supports logprob with input_embeds. meta_info keys: "
            f"{list(output['meta_info'].keys())!r}"
        )
    elif not output["meta_info"].get("output_token_logprobs"):
        _logger.warning(f"instant-EOS zero-length generation idx={sample.index}; "
                        "passing through with empty-shaped fields")
    # The prompt ids go here so update_sample_from_response can set sample.tokens.
    await update_sample_from_response(
        args, sample, payload={"input_ids": input_ids}, output=output
    )

    # Stash the raw (unscaled) activation as [1, K*d]. Actor and critic training each rescale it.
    sample.multimodal_train_inputs = {MM_ACTIVATION_KEY: v_raw.reshape(1, -1)}
    # Stash only (row id, n_prefix), [1, 2] int64: training re-reads the prefix (flat store) and pools it in-graph.
    if _pool_rl_on() and sample.metadata.get("doc_id") is not None:
        _pk = (sample.metadata["doc_id"], int(sample.metadata["n_raw_tokens"]))
        reader = _rollout_prefix_reader()
        rid = reader.key_rowid.get(_pk)
        assert rid is not None, f"keys-only stash: {_pk} not in flat index"
        npf = reader.index[_pk][2]
        sample.multimodal_train_inputs[MM_PREFIX_KEY] = torch.tensor(
            [[rid, npf]], dtype=torch.int64)

    explanation = extract_explanation(sample.response)

    # A truncated response fails even when its tag is closed, or the policy would drift toward the length cap.
    if explanation is None or sample.status == Sample.Status.TRUNCATED:
        sample.status = Sample.Status.FAILED
        return sample

    # add_special_tokens=True, as at activation capture: the critic template is a raw string, not a chat template.
    max_ctx = args.rollout_max_context_len
    critic_prompt = _critic_prompt(explanation)
    critic_tokens = _TOKENIZER(critic_prompt, add_special_tokens=True)["input_ids"]
    if len(critic_tokens) > max_ctx:
        sample.status = Sample.Status.FAILED
        return sample
    sample.multimodal_train_inputs[MM_CRITIC_TOKENS_KEY] = torch.tensor(
        critic_tokens, dtype=torch.long
    )

    return sample
