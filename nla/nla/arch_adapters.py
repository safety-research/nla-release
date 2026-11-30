# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import torch


def resolve_decoder_layers(model) -> torch.nn.ModuleList:
    layers = model.model.layers
    assert isinstance(layers, torch.nn.ModuleList), (
        f"resolved {type(layers).__name__}, expected nn.ModuleList. "
        f"Module path is wrong for {type(model).__name__}."
    )
    return layers
