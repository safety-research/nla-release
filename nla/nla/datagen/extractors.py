# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoModelForCausalLM

from nla.arch_adapters import resolve_decoder_layers
from nla.datagen._common import load_tokenizer


@dataclass
class ExtractionResult:
    hidden_states: torch.Tensor  # [seq_len, d_model], float32, CPU, unpadded
    token_ids: list[int]


class HFExtractor:
    """`layer_index` is 0-based. The capture is the raw block output, HF `hidden_states[layer_index + 1]`,
    except for the last block, where HF returns the final-norm output instead."""

    def __init__(
        self,
        model_name: str,
        device_map: str = "auto",
        torch_dtype: torch.dtype = torch.bfloat16,
        max_length: int = 2048,
        batch_size: int = 16,
    ):
        self.tokenizer = load_tokenizer(model_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # _extract_impl slices [:seq_len] and token 0 must be the document start, so pad and
        # truncate on the right
        self.tokenizer.padding_side = "right"
        self.tokenizer.truncation_side = "right"
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, device_map=device_map, torch_dtype=torch_dtype
        ).eval()
        self.d_model = self.model.config.hidden_size
        self.max_length = max_length
        self.batch_size = batch_size
        self._captured: torch.Tensor | None = None

    def _register_hook(self, layer_index: int) -> torch.utils.hooks.RemovableHandle:
        layers = resolve_decoder_layers(self.model)
        assert 0 <= layer_index < len(layers), (
            f"layer_index={layer_index} out of range for model with {len(layers)} layers"
        )

        def hook(_module: torch.nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
            # clone because detach() shares storage, which the model may reuse before the copy to CPU
            h = output[0] if isinstance(output, tuple) else output
            self._captured = h.detach().clone()

        return layers[layer_index].register_forward_hook(hook)

    @torch.no_grad()
    def extract(self, texts: list[str], layer_index: int) -> list[ExtractionResult]:
        handle = self._register_hook(layer_index)
        try:
            return self._extract_impl(texts, layer_index)
        finally:
            handle.remove()

    def _extract_impl(self, texts: list[str], layer_index: int) -> list[ExtractionResult]:
        results: list[ExtractionResult] = []
        for start in range(0, len(texts), self.batch_size):
            sub = texts[start : start + self.batch_size]
            enc = self.tokenizer(
                sub,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
                add_special_tokens=True,
            )
            device = self.model.get_input_embeddings().weight.device
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)

            self._captured = None
            self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            assert self._captured is not None, (
                f"forward hook on model.model.layers[{layer_index}] did not fire. "
                f"This architecture may use a different module path "
                f"(e.g. .transformer.h, .decoder.layers). Check model.named_modules()."
            )
            assert self._captured.shape[-1] == self.d_model, (
                f"captured tensor width {self._captured.shape[-1]} != "
                f"config.hidden_size {self.d_model}. Model config lies about itself."
            )
            hidden = self._captured.float().cpu()

            lengths = attention_mask.sum(dim=1).cpu()
            for i, seq_len in enumerate(lengths.tolist()):
                results.append(
                    ExtractionResult(
                        hidden_states=hidden[i, :seq_len].clone(),
                        token_ids=input_ids[i, :seq_len].cpu().tolist(),
                    )
                )
        return results
