# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import argparse
from dataclasses import replace

import torch
from transformers import AutoTokenizer

from nla.config import load_nla_config, write_model_sidecar
from nla.models import NLACriticModel


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", required=True,
                   help="HF checkpoint to truncate (local dir or hub name)")
    p.add_argument("--num-layers", type=int, required=True,
                   help="N: keep decoder blocks 0..N (config num_hidden_layers = N+1). "
                        "The paper's AR used N = 27 (recipes/settings/sft_critic.env); "
                        "this is independent of the datagen extraction layer (24).")
    p.add_argument("--dataset-sidecar", required=True,
                   help="Path to the dataset parquet whose sidecar has token IDs + templates "
                        "(reads {path}.nla_meta.yaml)")
    p.add_argument("--output", required=True, help="Output directory for truncated checkpoint")
    args = p.parse_args()

    dtype = torch.bfloat16

    print(f"Loading {args.base_model} (keeping decoder blocks 0..{args.num_layers}, "
          f"{args.num_layers + 1} layers)...")
    model = NLACriticModel.from_pretrained(
        args.base_model,
        nla_num_layers=args.num_layers,
        torch_dtype=dtype,
    )
    # Identity init, so the prediction starts as the hidden state the head reads. An N*d head gets N stacked identities.
    with torch.no_grad():
        d = model.config.hidden_size
        rows = model.value_head.weight.shape[0]
        assert rows % d == 0, (rows, d)
        model.value_head.weight.copy_(torch.eye(d, dtype=dtype).repeat(rows // d, 1))
    print(f"Saving to {args.output}...")
    model.save_pretrained(args.output)

    print(f"Loading dataset sidecar from {args.dataset_sidecar}...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    cfg = load_nla_config(args.dataset_sidecar, tokenizer)
    assert cfg.d_model == model.config.hidden_size, (
        f"dataset d_model={cfg.d_model} != model hidden_size={model.config.hidden_size}"
    )

    cfg_with_k = replace(cfg, critic_num_layers=args.num_layers)

    print("Writing nla_meta.yaml...")
    write_model_sidecar(
        args.output, cfg_with_k,
        role="critic", stage="init",
        base_checkpoint=args.base_model,
        trained_on=[], parent_checkpoints=[args.base_model],
        created_by="nla.scripts.prepare_critic_checkpoint",
    )

    # The reward pads batches of critic prompts and reads each row's last real token, which needs right padding.
    tokenizer.padding_side = "right"
    tokenizer.save_pretrained(args.output)
    print(f"Done. Use --hf-checkpoint {args.output} for the critic warm start.")


if __name__ == "__main__":
    main()
