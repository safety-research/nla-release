# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import os
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
from torch.distributed.tensor import DTensor
from tqdm import tqdm

from miles.backends.fsdp_utils.actor import FSDPTrainRayActor, apply_fsdp2
from miles.backends.training_utils.data import get_batch
from miles.backends.training_utils.log_utils import aggregate_forward_results
from miles.backends.training_utils.loss import get_log_probs_and_entropy, loss_function
from miles.utils.timer import timer

from nla.config import NLAConfig, load_nla_config_from_args, write_model_sidecar
from nla.injection import inject_at_marked_positions
from nla.models import NLACriticModel, embed_dump_path
from nla.schema import (
    MM_ACTIVATION_KEY, MM_CRITIC_TOKENS_KEY, MM_PREFIX_KEY,
    load_predict_mean_baselines, load_predict_mean_baselines_perlayer, normalize_activation,
    recon_readout_offsets, select_recon_gold,
)


CRITIC_ONLY_MM_KEYS = {MM_CRITIC_TOKENS_KEY}

# Slot of the blocks 8-35 stack that holds layer 24, the query of the attention pooler.
ANCHOR_SLOT = 16


_TRAIN_PREFIX_READER = None
_TRAIN_PREFIX_POOL = None


def _train_prefix_reader():
    global _TRAIN_PREFIX_READER, _TRAIN_PREFIX_POOL
    if _TRAIN_PREFIX_READER is None:
        from concurrent.futures import ThreadPoolExecutor
        from nla.prefix_reader import PrefixReader
        _TRAIN_PREFIX_READER = PrefixReader(
            os.environ["NLA_PREFIX_INDEX"], os.environ["NLA_PREFIX_SHARD_DIR"])
        assert _TRAIN_PREFIX_READER.flat, "keys-only stash requires the FLAT store"
        _TRAIN_PREFIX_POOL = ThreadPoolExecutor(
            max_workers=16, thread_name_prefix="nla-train-prefix")
    return _TRAIN_PREFIX_READER


def _swap_rollout_to_critic_tokens(rollout_data: dict, device: torch.device) -> dict:
    critic_tokens: list[torch.Tensor] = []
    mm_out: list[dict] = []
    mm_list = rollout_data["multimodal_train_inputs"]
    for mm in mm_list:
        if mm is None or MM_CRITIC_TOKENS_KEY not in mm:
            continue
        critic_tokens.append(mm[MM_CRITIC_TOKENS_KEY])
        mm_out.append({MM_ACTIVATION_KEY: mm[MM_ACTIVATION_KEY]})
    # No per-rank emptiness assert: a rank failing alone would hang the others in the cross-rank all_reduce.
    empty_mask = torch.empty(0, dtype=torch.int, device=device)
    return {
        "tokens": critic_tokens,
        "total_lengths": [t.shape[0] for t in critic_tokens],
        "response_lengths": [0] * len(critic_tokens),
        "loss_masks": [empty_mask] * len(critic_tokens),
        "multimodal_train_inputs": mm_out,
    }


def _assert_reward_train_paths_agree(
    critic_fwd_fn, model: torch.nn.Module, rollout_data: dict, mse_scale: float, tol: float = 0.10
) -> None:
    mm_list = rollout_data["multimodal_train_inputs"]
    toks = [mm[MM_CRITIC_TOKENS_KEY] for mm in mm_list if mm and MM_CRITIC_TOKENS_KEY in mm]
    golds = torch.cat([mm[MM_ACTIVATION_KEY] for mm in mm_list if mm and MM_CRITIC_TOKENS_KEY in mm], dim=0)
    # Same gold slice as training (see _get_model_inputs_args).
    _nla_K_diag = int(os.environ.get("NLA_INJECT_TOKENS", "1"))
    _recon_diag = int(os.environ.get("NLA_RECON_ALL_LAYERS", "0"))
    if _nla_K_diag > 1:
        _dd = golds.shape[-1] // _nla_K_diag
        if _recon_diag > 0:
            golds = select_recon_gold(golds, _dd, _recon_diag)
        else:
            golds = golds[:, -_dd:].contiguous()
    toks, golds = toks[:32], golds[:32].float().cpu()
    n = len(toks)
    if n < 4:
        print(f"[NLA STEP0 CHECK] skipped: n={n} < 4 (batch too small for varied-length padding)", flush=True)
        return

    lens = torch.tensor([t.shape[0] for t in toks])
    T = int(lens.max())
    pad_id = 0  # never attended
    ids = torch.full((n, T), pad_id, dtype=toks[0].dtype)
    mask = torch.zeros((n, T), dtype=torch.long)
    for i, t in enumerate(toks):
        ids[i, : t.shape[0]] = t
        mask[i, : t.shape[0]] = 1
    pred_reward = critic_fwd_fn(ids, mask)  # [n, d] CPU

    packed = torch.cat(toks).unsqueeze(0).cuda()
    offsets = torch.cat([torch.zeros(1, dtype=torch.long), lens[:-1].cumsum(0)])
    pos_ids = torch.cat([torch.arange(int(l)) for l in lens]).unsqueeze(0).cuda()
    with torch.no_grad():
        values = model(input_ids=packed, position_ids=pos_ids, attention_mask=None, use_cache=False).values
        vflat = values[0]  # [T_packed, N*d]
        last = (offsets + lens - 1).cuda()
        off = recon_readout_offsets(last.device)
        pred_train = (vflat[last] if off is None else vflat[last[:, None] + off].reshape(n, -1)).float().cpu()

    def _mse(p: torch.Tensor) -> torch.Tensor:
        pn = normalize_activation(p, mse_scale)
        gn = normalize_activation(golds.float(), mse_scale)
        return ((pn - gn) ** 2).mean(dim=1)

    r = (_mse(pred_reward) / _mse(pred_train)).numpy()
    dev = abs(r - 1.0).max()
    print(f"[NLA STEP0 CHECK] reward/train MSE ratio: mean={r.mean():.4f} max|r-1|={dev:.4f} n={n}", flush=True)
    assert dev < tol, (
        f"step-0 reward-path and training-path MSE diverge by {dev:.1%} (tol {tol:.0%}) on real "
        f"rollout data: a padding / last-index mismatch between the two paths, a DCP overlay "
        f"that corrupted the critic, or a tokenizer edge case. Per-sample ratios: {r}"
    )


def _truncate_to_cross_rank_min(
    rollout_data: dict, dp_group, micro_batch_size: int
) -> dict | None:
    """Ranks with different lengths would take different numbers of steps and hang the FSDP all-reduce."""
    n = torch.tensor([len(rollout_data["tokens"])], device=torch.cuda.current_device())
    dist.all_reduce(n, op=dist.ReduceOp.MIN, group=dp_group)
    n_min = n.item()
    n_min = (n_min // micro_batch_size) * micro_batch_size
    if n_min == 0:
        if dist.get_rank() == 0:
            print(
                "[NLA] WARNING: critic cross-rank min(kept)=0 — skipping rollout's gradient",
                flush=True,
            )
        return None
    out = {k: v[:n_min] for k, v in rollout_data.items()}
    # one optimizer step over everything kept
    out["dynamic_global_batch_size"] = n_min * dist.get_world_size(dp_group)
    return out


class NLAFSDPActor(FSDPTrainRayActor):

    def init(self, args, role, with_ref=False):
        if role == "critic":
            assert args.critic_save is not None, (
                "NLA RL requires --critic-save (reward fn reads from there)"
            )
            args.hf_checkpoint = args.critic_load
            if args.critic_load_dcp:
                tracker = Path(args.critic_load_dcp) / "latest_checkpointed_iteration.txt"
                assert tracker.is_file(), (
                    f"--critic-load-dcp={args.critic_load_dcp!r} has no tracker file. "
                    f"checkpoint.load() would silently return None → critic keeps "
                    f"HF weights from --critic-load, ignoring the DCP overlay you asked for."
                )
            args.load = args.critic_load_dcp or args.critic_load
            args.save = args.critic_save
            args.lr = args.critic_lr or args.lr
            args.loss_type = "custom_loss"
            args.custom_loss_function_path = "nla.loss.nla_critic_loss"
            args.nla_model_is_critic = True
            # --nla-sidecar-source is the actor's override. The critic's sidecar must resolve to critic_load.
            args.nla_sidecar_source = None

        # _is_critic_model picks the model; role == "critic" also swaps the rollout tokens for the critic tokens.
        self._is_critic_model = getattr(args, "nla_model_is_critic", False)

        rollout_id = super().init(args, role, with_ref)

        assert self.parallel_state.cp_size == 1, (
            "NLA requires cp_size=1. With cp>1, slice_with_cp splits each sample "
            "into non-contiguous chunks; injection token + neighbors can land on "
            "different CP ranks, breaking the in-hook scan."
        )

        if role == "critic" and args.force_use_critic:
            actor_dp = args.actor_num_nodes * args.actor_num_gpus_per_node
            critic_dp = args.critic_num_nodes * args.critic_num_gpus_per_node
            assert critic_dp == actor_dp, (
                f"critic_dp={critic_dp} != actor_dp={actor_dp}: the critic trains on the "
                f"rollout data as partitioned for the actor, so both groups need the same "
                f"data-parallel size (CRITIC_NODES x CRITIC_GPUS = ACTOR_NODES x ACTOR_GPUS)."
            )

        cfg, sidecar_source = load_nla_config_from_args(args, self.tokenizer)
        assert cfg.d_model == self.hf_config.hidden_size, (
            f"sidecar d_model={cfg.d_model} != model hidden_size="
            f"{self.hf_config.hidden_size}. Wrong checkpoint for this dataset."
        )
        if self._is_critic_model:
            assert cfg.critic_num_layers is not None, (
                f"critic model loaded from {args.hf_checkpoint!r} but sidecar "
                f"has no critic_num_layers. Did --critic-load default to the "
                f"actor checkpoint? Point it at the prepared K+1-layer critic."
            )
            assert self.hf_config.num_hidden_layers == cfg.critic_num_layers + 1, (
                f"critic checkpoint has {self.hf_config.num_hidden_layers} "
                f"layers, sidecar says critic.extraction_layer_index K="
                f"{cfg.critic_num_layers} → expect K+1="
                f"{cfg.critic_num_layers + 1} layers. Wrong checkpoint."
            )

        injects = not self._is_critic_model and args.loss_type in ("sft_loss", "policy_loss")
        if injects:
            assert cfg.injection_scale is not None, (
                "Actor training requires injection_scale. Set --nla-injection-scale "
                "(e.g. '150' or 'sqrt_d_model'), or point --nla-sidecar-source "
                "at a model sidecar that has it. Dataset sidecars don't carry it — "
                "it's a training hyperparameter, pick explicitly. "
                f"(Resolved sidecar: {sidecar_source!r}, injection_scale: None.)"
            )
        self._nla_cfg: NLAConfig = cfg
        self._nla_vectors: torch.Tensor | None = None
        # K injected slots per example: activation_vector is [K*d_model], for K consecutive markers.
        self._nla_inject_tokens: int = int(os.environ.get("NLA_INJECT_TOKENS", "1"))
        assert self._nla_inject_tokens >= 1, "NLA_INJECT_TOKENS must be >= 1"
        # NLA_ANCHOR_POOL=1: the pooler output is appended as slot K, so the parquet carries K-1 slots.
        self._nla_anchor_pooler = None
        self._nla_anchor_pooler_opt = None
        self._nla_apool_state = {"step": 0, "gate_armed": True, "gate_ok": 0}
        if os.environ.get("NLA_ANCHOR_POOL") == "1" and injects:
            assert (args.loss_type == "sft_loss"
                    or os.environ.get("NLA_ANCHOR_POOL_RL_TRAIN") == "1"), (
                "NLA_ANCHOR_POOL outside SFT requires NLA_ANCHOR_POOL_RL_TRAIN=1 "
                "(the pooler is published to the rollout leg each iteration)")
            assert self._nla_inject_tokens >= 2, (
                "NLA_ANCHOR_POOL appends one slot to a multi-slot stack — "
                "NLA_INJECT_TOKENS must be stack_slots+1 (29 for blocks 8..35)")
            from nla.anchor_prefix_pooler import AnchorPrefixPooler
            _ap_init = os.environ.get("NLA_ANCHOR_POOL_INIT")
            if _ap_init and _ap_init.endswith(".pt"):
                apooler = AnchorPrefixPooler.load(_ap_init)
                assert apooler.d_model == cfg.d_model
                print(f"[NLA-ATTNPOOL] init from {_ap_init}", flush=True)
            else:
                apooler = AnchorPrefixPooler(d_model=cfg.d_model)
            apooler = apooler.cuda().float()
            for _p in apooler.parameters():
                dist.broadcast(_p.data, src=0)  # identical init on every dp rank
            self._nla_anchor_pooler = apooler
            _ap_freeze = os.environ.get("NLA_ANCHOR_POOL_FREEZE") == "1"
            if _ap_freeze:
                for _p in apooler.parameters():
                    _p.requires_grad_(False)
                print("[NLA-ATTNPOOL] FROZEN pooler (NLA_ANCHOR_POOL_FREEZE=1): "
                      "no optimizer, no step hook", flush=True)
            else:
                _ap_lr = float(os.environ.get("NLA_ANCHOR_POOL_LR", "1e-4"))
                self._nla_anchor_pooler_opt = torch.optim.AdamW(
                    apooler.parameters(), lr=_ap_lr, weight_decay=0.0)
                _ap_opt_init = os.environ.get("NLA_ANCHOR_POOL_OPTIM_INIT")
                if _ap_opt_init:
                    self._nla_anchor_pooler_opt.load_state_dict(
                        torch.load(_ap_opt_init, map_location="cuda", weights_only=True))
                    print(f"[NLA-ATTNPOOL] optimizer state from {_ap_opt_init}", flush=True)

                def _ap_step(_opt, _a, _k, _pooler=apooler, _state=self._nla_apool_state):
                    # A separate optimizer keeps these parameters out of miles' lr scheduler and optimizer offload.
                    for _p in _pooler.parameters():
                        if _p.grad is not None:
                            dist.all_reduce(_p.grad, op=dist.ReduceOp.AVG)
                    _gn = torch.nn.utils.clip_grad_norm_(_pooler.parameters(), 1.0)
                    self._nla_anchor_pooler_opt.step()
                    self._nla_anchor_pooler_opt.zero_grad(set_to_none=True)
                    _state["step"] += 1
                    _state["gate_armed"] = False
                    if dist.get_rank() == 0 and _state["step"] % 20 == 1:
                        print(f"[NLA-ATTNPOOL] step {_state['step']}: "
                              f"grad_norm={float(_gn):.4f} "
                              f"tau={float(_pooler.tau.detach()):.3f}", flush=True)

                self.optimizer.register_step_pre_hook(_ap_step)
            if os.environ.get("NLA_ANCHOR_POOL_RL_TRAIN") == "1":
                # Publish the initial pooler so the first rollout pools with the weights the first train step uses.
                _alive = os.environ.get("NLA_ANCHOR_POOL_LIVE")
                assert _alive, "NLA_ANCHOR_POOL_RL_TRAIN=1 requires NLA_ANCHOR_POOL_LIVE=<path>"
                # The last slot is the pooled vector, so the critic must reconstruct selected stack blocks.
                assert int(os.environ.get("NLA_RECON_ALL_LAYERS", "0")) > 0, (
                    "NLA_ANCHOR_POOL_RL_TRAIN=1 requires NLA_RECON_ALL_LAYERS>0")
                if not self._is_critic_model and dist.get_rank() == 0:
                    apooler.save(_alive)
                    print(f"[NLA-ATTNPOOL] published INIT pooler to {_alive}", flush=True)
            _n_par = sum(_p.numel() for _p in apooler.parameters())
            print(f"[NLA-ATTNPOOL] anchor-prefix pooler K={self._nla_inject_tokens} "
                  f"(stack {self._nla_inject_tokens - 1} + z) d={cfg.d_model} "
                  f"params={_n_par/1e6:.1f}M "
                  + ("FROZEN" if _ap_freeze else f"lr={_ap_lr}"), flush=True)
        self.args.nla_mse_scale = cfg.mse_scale

        if self._is_critic_model and os.environ.get("NLA_FVE_PERLAYER"):
            args.nla_baseline_rawvar_perlayer = [
                float(x) for x in os.environ["NLA_FVE_PERLAYER"].split(",")]
            print(f"[NLA] per-layer FVE baselines from NLA_FVE_PERLAYER: "
                  f"{args.nla_baseline_rawvar_perlayer} (init-time parquet scan SKIPPED)", flush=True)
        elif self._is_critic_model and args.prompt_data is not None:
            _recon_all_b = int(os.environ.get("NLA_RECON_ALL_LAYERS", "0"))
            payload = [None, None]   # [scalar rawvar, per-layer list|None]
            if dist.get_rank() == 0:
                t0 = time.perf_counter()
                source = args.prompt_data
                if _recon_all_b > 0:
                    pl = load_predict_mean_baselines_perlayer(source, cfg.mse_scale, _recon_all_b, cfg.d_model)
                    payload[1] = pl
                    print(f"[NLA] per-layer FVE baselines (N={_recon_all_b}): "
                          f"mean={sum(pl)/len(pl):.4f} min={min(pl):.4f} max={max(pl):.4f}")
                else:
                    # the slice the critic reconstructs: the last d for K > 1, else all
                    _bl_last_d = cfg.d_model if self._nla_inject_tokens > 1 else None
                    b_rv = load_predict_mean_baselines(source, cfg.mse_scale, last_d=_bl_last_d)
                    payload[0] = b_rv
                    print(f"[NLA] FVE baseline rawvar={b_rv:.4f} "
                          f"(mse_scale={cfg.mse_scale}, took {time.perf_counter()-t0:.1f}s)")
            dist.broadcast_object_list(payload, src=0)
            self.args.nla_baseline_rawvar = payload[0]
            if payload[1] is not None:
                self.args.nla_baseline_rawvar_perlayer = payload[1]

        if not self._is_critic_model and args.loss_type in ("sft_loss", "policy_loss"):
            self._register_injection_hook(self.model)
            if self.ref_model is not None:
                self._register_injection_hook(self.ref_model)

        return rollout_id

    def get_model_cls(self):
        if self._is_critic_model:
            return NLACriticModel
        return super().get_model_cls()

    def connect_actor_critic(self, critic_group):
        # No-op: the stock method syncs critic values to the actor for GAE. GRPO advantages need none.
        pass

    def update_weights(self):
        super().update_weights()
        if self._is_critic_model or self.args.save is None or self.args.debug_train_only:
            return
        # --offload-train leaves the model on CPU here. full_tensor() runs its all-gather on GPU.
        weight = self.model.get_input_embeddings().weight.detach().cuda()
        if isinstance(weight, DTensor):
            weight = weight.full_tensor()
        if dist.get_rank() == 0:
            out_path = embed_dump_path(self.args.save)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = out_path.with_suffix(".tmp")
            torch.save(weight.detach().cpu(), tmp)
            tmp.rename(out_path)
        dist.barrier()

    def _register_injection_hook(self, model):
        inj = self._nla_cfg.injection_token_id
        left = self._nla_cfg.injection_left_neighbor_id
        right = self._nla_cfg.injection_right_neighbor_id
        embed = model.get_input_embeddings()

        def hook(_module, inputs, output):
            if self._nla_vectors is None:
                return output
            assert len(inputs) == 1 and inputs[0].dtype == torch.long
            _scan = getattr(self, "_nla_scan_ids", None)  # copy with response-region markers masked
            if _scan is None or _scan.shape != inputs[0].shape:
                _scan = inputs[0]
            return inject_at_marked_positions(
                input_ids=_scan,
                embeddings=output,
                vectors=self._nla_vectors,
                inj_id=inj, left_id=left, right_id=right,
                skip_neighbor_check=self._nla_inject_tokens > 1,
            )

        embed.register_forward_hook(hook)

    def _get_model_inputs_args(self, batch):
        mm = batch.get("multimodal_train_inputs")
        if mm is not None and MM_ACTIVATION_KEY in mm:
            popped = mm.pop(MM_ACTIVATION_KEY)  # [B, K*d_model]
            if self._is_critic_model:
                # Critic gold: the R blocks of NLA_RECON_STACK_IDX if NLA_RECON_ALL_LAYERS=R>0, else the last slot.
                _recon_c = int(os.environ.get("NLA_RECON_ALL_LAYERS", "0"))
                if _recon_c > 0:
                    _d = self._nla_cfg.d_model
                    popped = select_recon_gold(popped, _d, _recon_c)
                elif self._nla_inject_tokens > 1:
                    _d = self._nla_cfg.d_model
                    popped = popped[:, -_d:].contiguous()
                batch[MM_ACTIVATION_KEY] = popped
            else:
                if self._nla_anchor_pooler is not None:
                    prefix_flat = mm.pop(MM_PREFIX_KEY)
                    _cnts = batch.get("multimodal_num_items", {}).get(MM_PREFIX_KEY)
                    assert _cnts is not None, (
                        "MM_PREFIX_KEY has no multimodal_num_items entry — the miles "
                        "collator must record per-sample n_prefix counts")
                    _d = self._nla_cfg.d_model
                    _slots = self._nla_inject_tokens - 1
                    if (os.environ.get("NLA_ANCHOR_POOL_RL_TRAIN") == "1"
                            and popped.shape[-1] == self._nla_inject_tokens * _d):
                        # Drop the rollout's z (slot K): it is recomputed in-graph so gradients reach the pooler.
                        popped = popped[:, : _slots * _d].contiguous()
                    assert popped.shape[-1] == _slots * _d, (
                        f"NLA_ANCHOR_POOL expects the parquet stack [B, {_slots}*d], "
                        f"got width {popped.shape[-1]}")
                    _dev = popped.device
                    if prefix_flat.dtype == torch.int64 and prefix_flat.shape[-1] == 2:
                        # RL stash: [B, 2] = (row id in the flat index, n_prefix)
                        _rd = _train_prefix_reader()
                        _rowids = [int(r) for r in prefix_flat[:, 0]]
                        _pieces = [t.to(_dev) for t in _TRAIN_PREFIX_POOL.map(
                            _rd.get_by_rowid, _rowids)]
                        for _p, _n in zip(_pieces, prefix_flat[:, 1]):
                            assert _p.shape[0] == int(_n), (
                                f"keys-only read len {_p.shape[0]} != stashed {int(_n)}")
                    else:
                        _cl = [int(c) for c in _cnts]
                        assert sum(_cl) == prefix_flat.shape[0], (
                            f"prefix counts {sum(_cl)} != stash rows {prefix_flat.shape[0]}")
                        _pieces = torch.split(prefix_flat.to(_dev), _cl, dim=0)
                    _B = len(_pieces)
                    assert _B == popped.shape[0], (
                        f"batch {popped.shape[0]} vs prefix counts {_B}")
                    _lens = torch.tensor([p.shape[0] for p in _pieces],
                                         device=_dev, dtype=torch.long)
                    _smax = int(_lens.max())
                    _padded = torch.zeros(_B, _smax, _d, device=_dev,
                                          dtype=torch.float32)
                    for _i, _p in enumerate(_pieces):
                        _padded[_i, : _p.shape[0]] = _p.to(torch.float32)
                    _slot = ANCHOR_SLOT
                    _anchor = popped[:, _slot * _d:(_slot + 1) * _d].to(
                        _dev, torch.float32)
                    _st = self._nla_apool_state
                    if _st["gate_armed"]:
                        # The last prefix row and stack slot ANCHOR_SLOT must be the same layer-24 activation.
                        with torch.no_grad():
                            _last = _padded[torch.arange(_B, device=_dev),
                                            _lens - 1]
                            _cos = torch.nn.functional.cosine_similarity(
                                _last, _anchor, dim=-1)
                            _wc = float(_cos.min())
                        assert _wc > 0.98, (
                            f"[NLA-ATTNPOOL] STEP-0 JOIN GATE FAILED: worst "
                            f"cos(prefix[-1], stack slot {_slot})={_wc:.6f} "
                            f"(< 0.98). Prefix join or anchor-slot convention "
                            f"is wrong — refusing to train.")
                        _st["gate_ok"] += 1
                        if dist.get_rank() == 0 and _st["gate_ok"] <= 3:
                            print(f"[NLA-ATTNPOOL] step-0 join gate PASS "
                                  f"#{_st['gate_ok']}: worst cos={_wc:.6f} "
                                  f"over B={_B}", flush=True)
                    _apooler = self._nla_anchor_pooler
                    _z = _apooler(_padded, _lens, _anchor)         # [B, d], in-graph
                    popped = torch.cat([popped, _z.to(popped.dtype)], dim=1)  # [B, K*d]
                # [B, K*d] -> [B*K, d] row-major, earliest slot first, the order in which the hook meets markers.
                if self._nla_inject_tokens > 1:
                    d = self._nla_cfg.d_model
                    assert popped.shape[-1] == self._nla_inject_tokens * d, (
                        f"NLA_INJECT_TOKENS={self._nla_inject_tokens} expects activation "
                        f"width {self._nla_inject_tokens * d}, got {popped.shape[-1]}"
                    )
                    popped = popped.reshape(-1, d)
                self._nla_vectors = normalize_activation(popped, self._nla_cfg.injection_scale)
        model_args = super()._get_model_inputs_args(batch)
        self._nla_input_ids = model_args.get("input_ids")
        # A marker generated in a response would shift every later vector, so the hook scans a masked copy.
        self._nla_scan_ids = None
        try:
            ids = self._nla_input_ids
            tl = batch.get("total_lengths"); rl = batch.get("response_lengths")
            if ids is not None and tl is not None and rl is not None and self._nla_vectors is not None:
                inj_tok = self._nla_cfg.injection_token_id
                tl = [int(x) for x in tl]; rl = [int(x) for x in rl]
                scan = ids.clone()
                neutered = 0
                if ids.shape[0] == 1 and len(tl) > 1:          # thd packed: [1, T]
                    off = 0
                    for t, r in zip(tl, rl):
                        seg = scan[0, off + t - r: off + t]
                        neutered += int((seg == inj_tok).sum())
                        seg[seg == inj_tok] = -1
                        off += t
                else:                                           # padded: [B, S]
                    for i, (t, r) in enumerate(zip(tl, rl)):
                        seg = scan[i, t - r: t]
                        neutered += int((seg == inj_tok).sum())
                        seg[seg == inj_tok] = -1
                self._nla_scan_ids = scan
                if neutered:
                    print(f"[NLA scan-mask] neutralized {neutered} stray inj token(s) in "
                          f"response region(s) this microbatch", flush=True)
        except Exception as e:  # never let the guard break training; fall back to raw ids
            print(f"[NLA scan-mask] WARNING: sanitize failed ({type(e).__name__}: {e}) — raw scan", flush=True)
            self._nla_scan_ids = None
        # With a cache, transformers skips its packed-sequence detection and samples attend to earlier ones.
        model_args["use_cache"] = False
        return model_args

    def _create_ref_model(self, ref_load_path):
        if not getattr(self.args, "nla_ref_on_gpu", False):
            return super()._create_ref_model(ref_load_path)
        print(f"[NLA] --nla-ref-on-gpu: ref from {ref_load_path} stays on GPU "
              f"(skips the per-step CPU swap, costs the sharded ref's VRAM)")
        ref = self.get_model_cls().from_pretrained(
            ref_load_path, trust_remote_code=True,
            attn_implementation=self.args.attn_implementation,
            torch_dtype=torch.bfloat16,
        )
        ref = apply_fsdp2(ref, mesh=self.parallel_state.dp_mesh, cpu_offload=False, args=self.args)
        ref.cuda()
        ref.eval()
        return ref

    def _compute_log_prob(self, model_tag, data_iterator, num_microbatches, store_prefix=""):
        # The critic has no logits, sft_loss computes its own log-probs, and the stock _train_core accepts none.
        if self._is_critic_model or self.args.loss_type == "sft_loss":
            return {}
        if (model_tag == "ref" and self.ref_model is not None
                and getattr(self.args, "nla_ref_on_gpu", False)):
            return self._ref_log_probs_no_swap(data_iterator, num_microbatches, store_prefix)
        return super()._compute_log_prob(model_tag, data_iterator, num_microbatches, store_prefix)

    def _ref_log_probs_no_swap(self, data_iterator, num_microbatches, store_prefix):
        # The parent's reference log-prob loop without the CPU/GPU model swap.
        forward_data_store = []
        data_iterator.reset()
        with timer(f"{store_prefix}log_probs"), torch.no_grad():
            for step_id in range(len(num_microbatches)):
                for _ in self.prof.iterate_train_log_probs(
                    tqdm(range(num_microbatches[step_id]),
                         desc=f"{store_prefix}log_probs", disable=dist.get_rank() != 0)
                ):
                    batch = get_batch(
                        data_iterator,
                        ["tokens", "loss_masks", "multimodal_train_inputs",
                         "total_lengths", "response_lengths", "max_seq_lens"],
                        self.parallel_state,
                        self.args.data_pad_size_multiplier,
                        self.args.qkv_format,
                        get_position_ids=True,
                    )
                    model_args = self._get_model_inputs_args(batch)
                    logits = self.ref_model(**model_args).logits.float()
                    result = get_log_probs_and_entropy(
                        logits=logits, args=self.args, parallel_state=self.parallel_state,
                        unconcat_tokens=batch["unconcat_tokens"],
                        total_lengths=batch["total_lengths"],
                        response_lengths=batch["response_lengths"],
                        with_entropy=False,
                        max_seq_lens=batch.get("max_seq_lens", None),
                    )
                    forward_data_store.append({f"{store_prefix}log_probs": result["log_probs"]})
        return aggregate_forward_results(forward_data_store, data_iterator, self.args, store_prefix)

    def _train_step(self, batch, step_id, num_microbatches):
        if self._is_critic_model:
            model_args = self._get_model_inputs_args(batch)
            out = self.model(**model_args)
            values = out.values.float()
            loss, _, log_dict = loss_function(
                self.args, self.parallel_state, batch, num_microbatches, values,
            )
            loss.backward()
            return log_dict
        log_dict = super()._train_step(batch, step_id, num_microbatches)
        # Finish this microbatch's reduce-scatter before the next all-gather. Their overlap can run out of memory.
        torch.cuda.synchronize()
        return log_dict

    def critic_fwd(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """The FSDP forward is collective, so every rank must call this with the same input."""
        assert self._is_critic_model, "critic_fwd called on non-critic actor"
        ids = input_ids.cuda(non_blocking=True)
        mask = attention_mask.cuda(non_blocking=True)
        # Rightmost attended position, correct for left and right padding.
        last_idx = mask.cumsum(dim=1).argmax(dim=1)
        # inference_mode would mark FSDP's gathered parameters as inference tensors, breaking the next train step.
        with torch.no_grad():
            values = self.model(input_ids=ids, attention_mask=mask, use_cache=False).values  # [B, T, N*d]
            ar = torch.arange(ids.shape[0], device=ids.device)
            off = recon_readout_offsets(ids.device)
            if off is None:
                out = values[ar, last_idx]  # [B, d] or [B, N*d]
            else:  # NLA_RECON_READOUT=tokens: block j at token last-(N-1)+j -> [B, N*d]
                out = values[ar[:, None], last_idx[:, None] + off].reshape(ids.shape[0], -1)
        return out.float().cpu()

    def _train_core(self, rollout_id, rollout_data):
        if self._is_critic_model and self.role == "critic":
            if rollout_id == 0:
                # On all ranks: the FSDP forward is collective, and a rank-0-only assert would hang the others.
                _assert_reward_train_paths_agree(
                    self.critic_fwd, self.model, rollout_data, self._nla_cfg.mse_scale
                )
            rollout_data = _swap_rollout_to_critic_tokens(
                rollout_data, torch.cuda.current_device()
            )
            rollout_data = _truncate_to_cross_rank_min(
                rollout_data,
                self.parallel_state.dp_group,
                self.args.micro_batch_size,
            )
            if rollout_data is None:
                return
        elif not self._is_critic_model:
            # Strip the critic tokens, which would otherwise reach model(**kwargs) as an unknown argument.
            for mm in rollout_data.get("multimodal_train_inputs") or []:
                if mm is not None:
                    for k in CRITIC_ONLY_MM_KEYS:
                        mm.pop(k, None)
            # Whole microbatches only: a remainder would leave more rewards than (per-microbatch) log-probs.
            n_local = torch.tensor(
                [len(rollout_data.get("tokens", []))],
                device=torch.cuda.current_device(),
            )
            dist.all_reduce(n_local, op=dist.ReduceOp.MIN, group=self.parallel_state.dp_group)
            micro = self.args.micro_batch_size
            n_aligned = (n_local.item() // micro) * micro
            if n_aligned == 0:
                if dist.get_rank() == 0:
                    print(
                        f"[NLA] WARNING: actor n_local.item()={n_local.item()} < micro={micro} — skipping rollout's gradient",
                        flush=True,
                    )
                return
            n_orig = len(rollout_data.get("tokens", []))
            for k, v in list(rollout_data.items()):
                if isinstance(v, list) and len(v) == n_orig:
                    rollout_data[k] = v[:n_aligned]
            rollout_data["dynamic_global_batch_size"] = (
                n_aligned * dist.get_world_size(self.parallel_state.dp_group)
            )
        super()._train_core(rollout_id=rollout_id, rollout_data=rollout_data)
        # Published after every iteration, so rollout i and train step i use the same pooler (on-policy ratios).
        if (os.environ.get("NLA_ANCHOR_POOL_RL_TRAIN") == "1"
                and self._nla_anchor_pooler is not None
                and not self._is_critic_model and dist.get_rank() == 0):
            _alive = os.environ["NLA_ANCHOR_POOL_LIVE"]
            self._nla_anchor_pooler.save(_alive + ".tmp")
            os.replace(_alive + ".tmp", _alive)
        self._nla_vectors = None
        self._nla_input_ids = None

    def save_model(self, rollout_id, force_sync=False):
        super().save_model(rollout_id, force_sync)
        if self.args.save is None:
            return

        # get_model_state_dict(full_state_dict=True) is collective: every rank must call it or rank 0 deadlocks.
        full_sd = None
        if self._is_critic_model:
            full_sd = get_model_state_dict(
                self.model,
                options=StateDictOptions(full_state_dict=True, cpu_offload=True),
            )
            full_sd = {
                k: (v.to(torch.bfloat16) if isinstance(v, torch.Tensor) else v)
                for k, v in full_sd.items()
            }

        # miles names the checkpoint directory iter_{rollout_id+1}
        iter_dir = f"{self.args.save}/iter_{rollout_id + 1:07d}"

        if dist.get_rank() == 0:
            if self._is_critic_model:
                hf_dir = f"{iter_dir}/hf"
                self.model.save_pretrained(hf_dir, state_dict=full_sd)
                self.tokenizer.save_pretrained(hf_dir)
                # --critic-load reads the sidecar in hf/. The iter_N/ copy covers a path given one level up.
                self._write_sidecar(hf_dir, rollout_id)
                self._write_sidecar(iter_dir, rollout_id)
            else:
                # The actor is saved as DCP only. third_party/miles/convert_fsdp_to_hf.py exports an HF directory.
                self._write_sidecar(iter_dir, rollout_id)
                if self._nla_anchor_pooler is not None:
                    self._nla_anchor_pooler.save(f"{iter_dir}/nla_anchor_pooler.pt")
                    if self._nla_anchor_pooler_opt is not None:
                        torch.save(self._nla_anchor_pooler_opt.state_dict(),
                                   f"{iter_dir}/nla_anchor_pooler_optim.pt")
        dist.barrier()

    def _write_sidecar(self, checkpoint_dir: str, rollout_id: int):
        cfg = self._nla_cfg
        if self._is_critic_model:
            # Stored as critic.extraction_layer_index: the critic's last block (0-based), not the capture layer.
            cfg = replace(cfg, critic_num_layers=self.hf_config.num_hidden_layers - 1)
        write_model_sidecar(
            checkpoint_dir, cfg,
            role="critic" if self._is_critic_model else "actor",
            stage="rl" if self.args.loss_type == "policy_loss" else "sl",
            base_checkpoint=self.args.hf_checkpoint,
            trained_on=[self.args.prompt_data] if self.args.prompt_data else [],
            parent_checkpoints=[self.args.hf_checkpoint],
            created_by="nla.train_actor.NLAFSDPActor",
            training_args={
                "rollout_id": rollout_id,
                "lr": self.args.lr,
                "loss_type": self.args.loss_type,
                "global_batch_size": self.args.global_batch_size,
            },
        )
