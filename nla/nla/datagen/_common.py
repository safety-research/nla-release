# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import json
from typing import Any

from transformers import AutoTokenizer


def parse_kwargs(kwargs_json: str | None) -> dict[str, Any]:
    return json.loads(kwargs_json) if kwargs_json else {}


def load_tokenizer(model_name: str) -> Any:
    return AutoTokenizer.from_pretrained(model_name)
