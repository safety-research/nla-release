# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import anthropic


class BatchAnthropicProvider:
    def __init__(
        self,
        model: str = "claude-sonnet-4-6",
        max_tokens: int = 300,
        temperature: float = 1.0,
        sub_batch_size: int = 20000,
        poll_interval: float = 30.0,
        max_retries: int = 5,
    ):
        self.client = anthropic.Anthropic(max_retries=max_retries)
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.sub_batch_size = sub_batch_size
        self.poll_interval = poll_interval

    def _submit(self, prompts_with_idx: list[tuple[int, str]]) -> str:
        requests = [
            {
                "custom_id": f"req-{gi}",
                "params": {
                    "model": self.model,
                    "max_tokens": self.max_tokens,
                    "temperature": self.temperature,
                    "messages": [{"role": "user", "content": p}],
                },
            }
            for gi, p in prompts_with_idx
        ]
        return self.client.messages.batches.create(requests=requests).id

    def _wait(self, batch_id: str):
        while True:
            b = self.client.messages.batches.retrieve(batch_id)
            if b.processing_status == "ended":
                return b
            time.sleep(self.poll_interval)

    def _fetch(self, batch_id: str) -> dict[int, str | None]:
        out: dict[int, str | None] = {}
        for entry in self.client.messages.batches.results(batch_id):
            idx = int(entry.custom_id.split("-", 1)[1])
            if entry.result.type != "succeeded":
                out[idx] = None
                continue
            msg = entry.result.message
            if msg.stop_reason == "refusal":
                out[idx] = None
                continue
            text = msg.content[0].text.strip() if msg.content else ""
            out[idx] = text if text else None
        return out

    def complete(self, prompts: list[str]) -> list[str | None]:
        if not prompts:
            return []

        sub_batches: list[list[tuple[int, str]]] = []
        for start in range(0, len(prompts), self.sub_batch_size):
            end = min(start + self.sub_batch_size, len(prompts))
            sub_batches.append([(i, prompts[i]) for i in range(start, end)])

        print(
            f"[BatchAnthropicProvider] {len(prompts)} prompts → "
            f"{len(sub_batches)} sub-batches of ≤{self.sub_batch_size}",
            flush=True,
        )

        batch_ids: list[str] = []
        with ThreadPoolExecutor(max_workers=min(len(sub_batches), 16)) as ex:
            futs = [ex.submit(self._submit, sb) for sb in sub_batches]
            for f in as_completed(futs):
                batch_ids.append(f.result())
        print(f"[BatchAnthropicProvider] submitted: {batch_ids}", flush=True)

        t0 = time.time()
        with ThreadPoolExecutor(max_workers=min(len(batch_ids), 16)) as ex:
            futs = {ex.submit(self._wait, bid): bid for bid in batch_ids}
            for f in as_completed(futs):
                bid = futs[f]
                b = f.result()
                rc = b.request_counts
                print(
                    f"  batch {bid} ended in {(time.time()-t0)/60:.1f}min: "
                    f"succeeded={rc.succeeded} errored={rc.errored} "
                    f"canceled={rc.canceled} expired={rc.expired}",
                    flush=True,
                )

        results: list[str | None] = [None] * len(prompts)
        for bid in batch_ids:
            for idx, text in self._fetch(bid).items():
                results[idx] = text

        n_dropped = sum(1 for r in results if r is None)
        print(
            f"[BatchAnthropicProvider] {len(prompts)-n_dropped}/{len(prompts)} "
            f"succeeded, {n_dropped} dropped",
            flush=True,
        )
        return results
