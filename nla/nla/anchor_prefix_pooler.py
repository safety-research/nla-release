# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn as nn
import torch.nn.functional as F


class AnchorPrefixPooler(nn.Module):
    def __init__(self, d_model: int = 4096, tau_init: float = 4.0):
        super().__init__()
        self.d_model = d_model
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        with torch.no_grad():
            self.k_proj.weight.copy_(torch.eye(d_model))
            self.v_proj.weight.copy_(torch.eye(d_model))
        # inverse softplus, so that tau starts at tau_init
        self.tau_raw = nn.Parameter(
            torch.log(torch.expm1(torch.tensor(float(tau_init)))))

    @property
    def tau(self) -> torch.Tensor:
        return F.softplus(self.tau_raw)

    def forward(self, prefix: torch.Tensor, lengths: torch.Tensor,
                anchor: torch.Tensor, return_weights: bool = False):
        """prefix [B, S, d] is fp32 and zero-padded. lengths [B] counts the valid rows, the last of which is
        the anchor row. anchor [B, d] is the raw activation at the capture position. Returns z [B, d]."""
        B, S, d = prefix.shape
        assert d == self.d_model and anchor.shape == (B, d)
        # cosine scores, because raw dot products would saturate the softmax at init
        q = F.normalize(anchor.float(), dim=-1)                    # [B, d]
        k = F.normalize(self.k_proj(prefix), dim=-1)               # [B, S, d]
        v = self.v_proj(prefix)                                    # [B, S, d]
        logits = self.tau * torch.einsum("bd,bsd->bs", q, k)       # [B, S]
        ar = torch.arange(S, device=prefix.device).unsqueeze(0)    # [1, S]
        L = lengths.unsqueeze(1)                                   # [B, 1]
        # the anchor row L-1 is left out because its cosine of 1 would dominate, unless it is the only row
        keep = torch.where(L > 1, ar < (L - 1), ar < L)            # [B, S]
        logits = logits.masked_fill(~keep, float("-inf"))
        attn = torch.softmax(logits, dim=-1)                       # [B, S]
        z = torch.einsum("bs,bsd->bd", attn, v)                    # [B, d]
        if return_weights:
            return z, attn
        return z

    def save(self, path: str) -> None:
        torch.save({"state_dict": self.state_dict(),
                    "config": {"d_model": self.d_model}}, path)

    @classmethod
    def load(cls, path: str, map_location="cpu") -> "AnchorPrefixPooler":
        ckpt = torch.load(path, map_location=map_location, weights_only=True)
        m = cls(d_model=ckpt["config"]["d_model"])
        m.load_state_dict(ckpt["state_dict"])
        return m


def _selftest():
    torch.manual_seed(0)
    d, B, S = 64, 3, 7
    m = AnchorPrefixPooler(d_model=d, tau_init=4.0)
    prefix = torch.randn(B, S, d)
    lengths = torch.tensor([7, 4, 1])
    prefix[1, 4:] = 0
    prefix[2, 1:] = 0
    anchor = prefix[torch.arange(B), lengths - 1].clone()
    z, attn = m(prefix, lengths, anchor, return_weights=True)
    assert z.shape == (B, d) and torch.isfinite(z).all()
    assert attn[0, 6] == 0 and attn[1, 3] == 0
    assert attn[1, 4:].sum() == 0 and attn[0].sum().allclose(torch.tensor(1.0))
    assert attn[2, 0] == 1 and torch.allclose(z[2], anchor[2], atol=1e-5)
    # with the identity init, z is a convex combination of the prefix rows
    lo = prefix[0, :6].min(0).values - 1e-4
    hi = prefix[0, :6].max(0).values + 1e-4
    assert ((z[0] >= lo) & (z[0] <= hi)).all()
    z.sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0
               for p in m.parameters())
    print("AnchorPrefixPooler selftest OK; tau =", float(m.tau))


if __name__ == "__main__":
    _selftest()
