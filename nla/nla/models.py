# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import json
import os
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedModel


_EMBED_KEY = "model.embed_tokens.weight"


@dataclass
class NLACriticOutput:
    values: torch.Tensor  # [B, T, d_model], or [B, T, N*d_model] for an N-block head
    backbone_last_hidden: torch.Tensor  # [B, T, d_model], the input of the value head


def _truncate_config_layers(config, num_layers: int) -> None:
    """Also truncates `layer_types`, which transformers validates against num_hidden_layers."""
    config.num_hidden_layers = num_layers
    v = getattr(config, "layer_types", None)
    if isinstance(v, (list, tuple)) and len(v) > num_layers:
        config.layer_types = type(v)(v[:num_layers])


class NLACriticModel(PreTrainedModel):

    def __init__(self, config, backbone: PreTrainedModel):
        super().__init__(config)
        self.backbone = backbone
        # The head is d x d. With NLA_RECON_ALL_LAYERS=N it is N*d x d, unless the readout is "tokens".
        _recon_n = int(os.environ.get("NLA_RECON_ALL_LAYERS", "0"))
        _readout = os.environ.get("NLA_RECON_READOUT", "head")
        assert _readout in ("head", "tokens", "depths"), f"NLA_RECON_READOUT={_readout!r}"
        _per_token = _readout == "tokens"
        _out_d = config.hidden_size * _recon_n if (_recon_n > 0 and not _per_token) else config.hidden_size
        self.value_head = nn.Linear(config.hidden_size, _out_d, bias=False)
        if _per_token and _recon_n > 0:
            print(f"[NLA-AR] readout tokens: {_recon_n} blocks read at the last {_recon_n} prompt "
                  f"tokens through a {config.hidden_size}x{config.hidden_size} head", flush=True)
        # "depths" readout: block j (NLA_RECON_STACK_IDX order) comes from AR block NLA_RECON_DEPTHS[j], 0-based.
        self._recon_depths = None
        if _readout == "depths":
            depths = [int(x) for x in os.environ["NLA_RECON_DEPTHS"].split(",")]
            assert len(depths) == _recon_n > 0, (
                f"NLA_RECON_DEPTHS has {len(depths)} entries, NLA_RECON_ALL_LAYERS={_recon_n}")
            assert all(0 <= b < config.num_hidden_layers for b in depths), (
                f"NLA_RECON_DEPTHS {depths} outside the AR's blocks 0..{config.num_hidden_layers - 1}")
            self._recon_depths = depths
            print(f"[NLA-AR] readout depths: block j read from AR block {depths} at the last prompt "
                  f"token through rows j*d:(j+1)*d of the {_out_d}x{config.hidden_size} head", flush=True)
        # miles' FSDP wrapping (apply_fsdp2) reads this to decide which modules to wrap
        self._no_split_modules = backbone._no_split_modules

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *, nla_num_layers: int | None = None, **kwargs):
        """`nla_num_layers=K` keeps decoder blocks 0..K inclusive. Pass it only to build the initial checkpoint."""
        kwargs.setdefault("trust_remote_code", True)
        config = AutoConfig.from_pretrained(
            pretrained_model_name_or_path, trust_remote_code=kwargs["trust_remote_code"]
        )
        if nla_num_layers is not None:
            needed = nla_num_layers + 1
            assert needed <= config.num_hidden_layers, (
                f"nla_num_layers={nla_num_layers} needs blocks 0..{nla_num_layers} "
                f"inclusive (num_hidden_layers={needed}), but base model has "
                f"only {config.num_hidden_layers}."
            )
            # Truncate in the config, before loading. Slicing the ModuleList afterwards breaks FSDP sharding.
            _truncate_config_layers(config, needed)

        backbone = AutoModelForCausalLM.from_pretrained(
            pretrained_model_name_or_path,
            config=config,
            **kwargs,
        )
        if hasattr(backbone, "lm_head"):
            backbone.lm_head = nn.Identity()

        inner = backbone.model
        inner.norm = nn.Identity()

        model = cls(config, backbone)

        # Ranks that miles builds with empty (meta) weights skip the head. Rank 0 loads it and miles broadcasts it.
        head_path = Path(pretrained_model_name_or_path) / "value_head.safetensors"
        if head_path.exists() and not model.value_head.weight.is_meta:
            model.value_head.load_state_dict(load_file(str(head_path)))

        if not model.value_head.weight.is_meta:
            last = next(inner.layers[-1].parameters())
            model.value_head.to(device=last.device, dtype=last.dtype)

        return model

    def forward(self, input_ids=None, position_ids=None, attention_mask=None, **kwargs):
        depths = self._recon_depths
        out = self.backbone.model(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            output_hidden_states=depths is not None,
            **kwargs,
        )
        h = out.last_hidden_state  # [B, T, d_model], the output of the last kept block (the final norm is Identity)
        if depths is None:
            return NLACriticOutput(values=self.value_head(h), backbone_last_hidden=h)
        # hidden_states[0] is the embeddings, so the output of block b is hidden_states[b + 1]
        hs = out.hidden_states
        assert hs is not None and len(hs) == self.config.num_hidden_layers + 1, (
            f"expected {self.config.num_hidden_layers + 1} hidden states, got "
            f"{None if hs is None else len(hs)}")
        d = h.shape[-1]
        w = self.value_head.weight
        values = torch.cat([nn.functional.linear(hs[b + 1], w[j * d:(j + 1) * d])
                            for j, b in enumerate(depths)], dim=-1)
        return NLACriticOutput(values=values, backbone_last_hidden=h)

    def get_input_embeddings(self):
        return self.backbone.get_input_embeddings()

    def save_pretrained(self, save_directory, state_dict=None, **kwargs):
        if state_dict is None:
            state_dict = self.state_dict()
        backbone_sd = {k.removeprefix("backbone."): v for k, v in state_dict.items() if k.startswith("backbone.")}
        head_sd = {k.removeprefix("value_head."): v for k, v in state_dict.items() if k.startswith("value_head.")}

        self.backbone.save_pretrained(save_directory, state_dict=backbone_sd, **kwargs)
        save_file(head_sd, str(Path(save_directory) / "value_head.safetensors"))


# The actor writes its embedding table to this file after each weight sync, and nla_generate reloads it.
ROLLOUT_EMBED_DUMP = "_nla_rollout_embed.pt"


def embed_dump_path(save_dir: str) -> Path:
    override = os.environ.get("NLA_EMBED_DUMP_DIR")
    return Path(override or save_dir) / ROLLOUT_EMBED_DUMP


def load_embedding_only(hf_checkpoint: str, dtype: torch.dtype = torch.float32) -> nn.Embedding:
    root = Path(hf_checkpoint)
    if not root.exists():
        root = Path(snapshot_download(hf_checkpoint))

    index_path = root / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        shard = root / weight_map[_EMBED_KEY]
    else:
        shard = root / "model.safetensors"
        assert shard.exists(), (
            f"no model.safetensors or .index.json at {root!r}"
        )

    with safe_open(str(shard), framework="pt") as f:
        weight = f.get_tensor(_EMBED_KEY).to(dtype)

    vocab, d_model = weight.shape
    embed = nn.Embedding(vocab, d_model, _weight=weight)
    embed.requires_grad_(False)
    embed.eval()
    return embed
