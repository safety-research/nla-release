# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import os

import torch
import torch.nn.functional as F

from nla.schema import MM_ACTIVATION_KEY, normalize_activation, recon_readout_offsets


def nla_critic_loss(args, parallel_state, batch, values, sum_of_sample_mean):
    """`values`: [1, T, d] or [T, 1, d] (packed stream), N*d wide for N blocks. Gold: raw, [B, d] or [B, N*d]."""
    unconcat_tokens = batch["unconcat_tokens"]
    gold = batch[MM_ACTIVATION_KEY]
    # L2 norm that prediction and gold are both rescaled to before the MSE (None gives the raw MSE)
    mse_scale = getattr(args, "nla_mse_scale", None)
    B = len(unconcat_tokens)

    if B == 0:
        loss = 0.0 * values.sum()
        return loss, {"loss": loss.detach()}

    assert values.ndim == 3 and 1 in values.shape[:2], (
        f"unexpected values layout {tuple(values.shape)} — expected one of the "
        f"first two dims to be 1 (thd packing with batch=1)"
    )
    values_flat = values.squeeze(0) if values.shape[0] == 1 else values.squeeze(1)
    last_idx = torch.empty(B, dtype=torch.long, device=values_flat.device)
    offset = 0
    for i, tokens in enumerate(unconcat_tokens):
        last_idx[i] = offset + tokens.shape[0] - 1
        offset += tokens.shape[0]
    off = recon_readout_offsets(values_flat.device)
    pred = values_flat[last_idx] if off is None else values_flat[last_idx[:, None] + off].reshape(B, -1)

    gold = gold.to(pred.device)

    # miles expects the loss as a per-rank sum over samples and each metric as a per-microbatch sum, on one device.
    _recon_all = int(os.environ.get("NLA_RECON_ALL_LAYERS", "0"))

    if _recon_all > 0:
        # Each of the N blocks is normalized separately, so a block with a large raw norm cannot dominate.
        _N = _recon_all
        d = gold.shape[-1] // _N
        pn = normalize_activation(pred.reshape(B, _N, d), mse_scale)
        gn = normalize_activation(gold.reshape(B, _N, d), mse_scale)
        mse_bl = ((pn - gn) ** 2).mean(dim=-1)              # [B, N] per-layer MSE
        loss = mse_bl.mean(dim=-1).sum()
        dev = pred.device
        log = {
            "loss": loss.detach(),
        }
        per_layer_mse = mse_bl.mean(dim=0)                  # [N] batch-mean
        b_rv_pl = getattr(args, "nla_baseline_rawvar_perlayer", None)
        if b_rv_pl is not None:
            brv = torch.as_tensor(b_rv_pl, device=dev, dtype=per_layer_mse.dtype)
            fve_pl = 1.0 - per_layer_mse / brv             # [N]
            log["fve_nrm"] = (fve_pl.mean() * B).detach()
            log["fvu_nrm"] = float(B) - log["fve_nrm"]
            for li in range(_N):
                log[f"fve_L{li}"] = (fve_pl[li] * B).detach()
        return loss, log

    loss_per_sample = F.mse_loss(
        normalize_activation(pred, mse_scale),
        normalize_activation(gold, mse_scale),
        reduction="none",
    ).mean(dim=-1)

    loss = loss_per_sample.sum()
    mean_loss = loss_per_sample.mean().detach()

    log = {
        "loss": loss.detach(),
    }
    b_rv = getattr(args, "nla_baseline_rawvar", None)
    if b_rv is not None and b_rv > 0:
        log["fve_nrm"] = (1.0 - mean_loss / b_rv) * B
        log["fvu_nrm"] = float(B) - log["fve_nrm"]
    return loss, log
