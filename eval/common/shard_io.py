# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import json
import os


def iter_jsonl(path, required=()):
    """Skips lines torn by an interrupted writer and rows that lack a required key."""
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if required and any(k not in r for k in required):
                continue
            yield r
