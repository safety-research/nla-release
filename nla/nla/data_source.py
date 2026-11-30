# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import copy
import gc
import os
import random
import time

import numpy as np
import pyarrow.parquet as pq

from miles.rollout.data_source import RolloutDataSource
from miles.utils.processing_utils import load_tokenizer
from miles.utils.types import Sample

from nla.config import load_nla_config, resolve_sidecar_source
from nla.schema import INJECT_PLACEHOLDER


_OPTIONAL_META_COLUMNS = ("n_raw_tokens", "detokenized_text_truncated", "doc_id")


class NLADataSource(RolloutDataSource):
    def __init__(self, args):
        self.args = args
        self.epoch_id = 0
        self.sample_group_index = 0
        self.sample_index = 0
        self.sample_offset = 0
        self.metadata = {}

        assert "@[" not in args.prompt_data, (
            f"NLADataSource does not honor the @[start:end] slice syntax "
            f"({args.prompt_data!r}) — it would silently load the full file. "
            f"Slice the parquet upstream or pass the full path."
        )
        tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
        nla_cfg = load_nla_config(
            resolve_sidecar_source(
                explicit=getattr(args, "nla_sidecar_source", None),
                hf_checkpoint=args.hf_checkpoint,
                prompt_data=args.prompt_data,
            ),
            tokenizer,
        )
        inj_char = nla_cfg.injection_char

        # activation_vector is read as numpy. The stock miles loader would build a Python float per element.
        t0 = time.perf_counter()
        samples = []
        # NLA_STRATIFY_W=1 flags the pooled rows (msml_w > 1) for the stratified shuffle of _ListDataset.
        _strat = os.environ.get("NLA_STRATIFY_W", "0") == "1"
        if _strat:
            assert self.args.rollout_shuffle, (
                "stratified sampling requires --rollout-shuffle (the stratified template is "
                "applied inside dataset.shuffle(); without it the raw file order is used)")
        wflags = [] if _strat else None

        parquet_path = args.prompt_data
        pf = pq.ParquetFile(parquet_path)
        cols = pf.schema_arrow.names
        assert "activation_vector" in cols, f"parquet {parquet_path!r} missing activation_vector column"
        if _strat:
            assert "msml_w" in cols, f"NLA_STRATIFY_W=1 requires msml_w in {parquet_path!r}"
        other_cols = [c for c in cols if c != "activation_vector"]

        # pyarrow indexes a list column with int32 offsets, so one batch must hold fewer than 2**31 floats.
        _av_t = pf.schema_arrow.field("activation_vector").type
        _av_d = getattr(_av_t, "list_size", None)
        if not _av_d:  # variable-length list: take the width from the first row
            _av_d = len(pf.read_row_group(0, columns=["activation_vector"]).column(0)[0].values)
        _read_batch = min(16384, (2**31 - 1) // max(int(_av_d), 1))

        # Our own thread pool, because Ray actors set OMP_NUM_THREADS=1 and that limits pyarrow's pool to one thread.
        _n_rg = pf.metadata.num_row_groups
        _rg_rows = max(pf.metadata.row_group(i).num_rows for i in range(_n_rg))

        def _decode_av(col):
            parts = [c.flatten().to_numpy(zero_copy_only=False) for c in col.chunks]
            flat = parts[0] if len(parts) == 1 else np.concatenate(parts)
            if flat.dtype not in (np.float16, np.float32):
                flat = flat.astype(np.float32)
            return flat.reshape(len(col), -1)

        def _read_rg(i):
            t = pq.ParquetFile(parquet_path).read_row_group(i, use_threads=False)
            return _decode_av(t.column("activation_vector")), t.select(other_cols).to_pylist()

        def _batches():
            if _rg_rows * int(_av_d) < 2**31:
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(16) as ex:
                    yield from ex.map(_read_rg, range(_n_rg))
            else:
                for b in pf.iter_batches(batch_size=_read_batch, use_threads=True):
                    yield _decode_av(b.column("activation_vector")), b.select(other_cols).to_pylist()

        for av, rest in _batches():
            for i, (row, vec) in enumerate(zip(rest, av, strict=True)):
                prompt = row[args.input_key]
                if isinstance(prompt, list):
                    assert any(INJECT_PLACEHOLDER in m.get("content", "") for m in prompt), (
                        f"row {len(samples)+i}: no message contains {INJECT_PLACEHOLDER!r}. "
                        f"List-prompts must have the injection marker in user content."
                    )
                    prompt = [
                        {**msg, "content": msg["content"].replace(INJECT_PLACEHOLDER, inj_char)}
                        for msg in prompt
                    ]
                else:
                    assert isinstance(prompt, str), (
                        f"row {len(samples)+i}: prompt must be list[dict] or str, got {type(prompt).__name__}"
                    )

                sample_meta: dict[str, object] = {"activation_vector": vec}
                if "response" in row:
                    sample_meta["response"] = row["response"]
                for k in _OPTIONAL_META_COLUMNS:
                    if k in row:
                        sample_meta[k] = row[k]

                samples.append(Sample(prompt=prompt, metadata=sample_meta))
                if _strat:
                    wflags.append(int(row["msml_w"]) > 1)

        print(f"[NLA] NLADataSource loaded {len(samples)} samples in {time.perf_counter()-t0:.1f}s")

        self.dataset = _ListDataset(samples, seed=args.rollout_seed, strata_flags=wflags)
        if self.args.rollout_shuffle:
            self.dataset.shuffle(self.epoch_id)

        # On a resume, miles' load() later overwrites sample_offset with the saved value.
        start = int(os.environ.get("NLA_DATA_START_OFFSET", "0"))
        assert 0 <= start <= len(self.dataset), (
            f"NLA_DATA_START_OFFSET={start} outside [0, {len(self.dataset)}]")
        if getattr(args, "num_rollout", None) is not None:
            need = start + args.num_rollout * args.rollout_batch_size
            assert need <= len(self.dataset), (
                f"rows would repeat: offset {start} + {args.num_rollout} rollouts x "
                f"{args.rollout_batch_size} = {need} > {len(self.dataset)} rows in one epoch "
                f"of {args.prompt_data!r}")
        self.sample_offset = start
        print(f"[NLA] NLADataSource start offset {start} of {len(self.dataset)} rows "
              f"(seed {args.rollout_seed}, shuffle={bool(self.args.rollout_shuffle)})", flush=True)
        # later garbage collections then never scan the loaded dataset
        gc.freeze()

    def get_samples(self, num_samples):
        assert self.sample_offset + num_samples <= len(self.dataset), (
            f"drawing {num_samples} rows at offset {self.sample_offset} runs past the "
            f"{len(self.dataset)} rows of {self.args.prompt_data!r}: a run draws from one epoch only")
        prompt_samples = self.dataset.samples[self.sample_offset : self.sample_offset + num_samples]
        self.sample_offset += num_samples

        out = []
        for ps in prompt_samples:
            group = []
            for _ in range(self.args.n_samples_per_prompt):
                s = copy.deepcopy(ps)
                s.group_index = self.sample_group_index
                s.index = self.sample_index
                self.sample_index += 1
                group.append(s)
            self.sample_group_index += 1
            out.append(group)
        return out

    def add_samples(self, samples: list[list[Sample]]):
        # The stock rollout over-samples, aborts the excess and hands those prompts back here.
        # Rolling the offset back draws them again in the next rollout.
        self.sample_offset = max(0, self.sample_offset - len(samples))


class _ListDataset:
    def __init__(self, samples: list[Sample], seed: int, strata_flags: list[bool] | None = None):
        self.origin_samples = samples
        self.samples = samples
        self.seed = seed
        self.epoch_id = -1
        # strata_flags[i] is True for a pooled row (msml_w > 1). With flags, shuffle() lays the rows out
        # in periods of 3 single-position rows and 1 pooled row, so any contiguous draw of 4n rows holds
        # exactly 3n and n of them. No other shuffle may follow.
        self.origin_flags = strata_flags

    def shuffle(self, new_epoch_id: int):
        if self.epoch_id == new_epoch_id:
            return
        r = random.Random(self.seed + new_epoch_id)
        if self.origin_flags is not None:
            w1 = [i for i, f in enumerate(self.origin_flags) if not f]
            pl = [i for i, f in enumerate(self.origin_flags) if f]
            r.shuffle(w1)
            r.shuffle(pl)
            n_period = min(len(w1) // 3, len(pl))
            perm = []
            for k in range(n_period):
                perm.extend((w1[3 * k], w1[3 * k + 1], w1[3 * k + 2], pl[k]))
            self.samples = [self.origin_samples[i] for i in perm]
            self.epoch_id = new_epoch_id
            print(f"[NLA-STRATIFY] epoch {new_epoch_id}: period-4 template (3 w=1 + 1 pooled), "
                  f"{n_period} periods = {len(perm)} rows "
                  f"(dropped {len(self.origin_samples) - len(perm)} stratum-excess rows this epoch); "
                  f"any 256-draw = 192 w=1 + 64 pooled exact", flush=True)
            return
        perm = list(range(len(self.origin_samples)))
        r.shuffle(perm)
        self.samples = [self.origin_samples[i] for i in perm]
        self.epoch_id = new_epoch_id

    def __len__(self):
        return len(self.samples)
