# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import threading
from collections import OrderedDict

import pyarrow.parquet as pq
import torch


class PrefixReader:
    def __init__(self, index_path: str, shard_dir: str):
        self.shard_dir = shard_dir
        self.d_model = 4096
        self.tdtype = torch.bfloat16
        self.rg_cache_size = 8
        self._pf: dict[str, pq.ParquetFile] = {}
        self._rg: "OrderedDict[tuple[str, int], list]" = OrderedDict()
        self._fd: dict[str, int] = {}
        self._fd_lock = threading.Lock()
        _schema_cols = set(pq.read_schema(index_path).names)
        self.flat = {"bin", "offset_bytes"} <= _schema_cols
        self.index: dict[tuple[str, int], tuple] = {}
        self.key_rowid: dict[tuple, int] = {}
        self.rowid_hit: list[tuple] = []
        if self.flat:
            idx = pq.read_table(index_path, columns=["doc_id", "n_raw_tokens", "bin",
                                                     "offset_bytes", "n_prefix"]).to_pydict()
            for doc, nrt, b, off, npf in zip(idx["doc_id"], idx["n_raw_tokens"],
                                             idx["bin"], idx["offset_bytes"], idx["n_prefix"]):
                hit = (b, int(off), int(npf))
                self.index[(doc, int(nrt))] = hit
                # the row id is the row's position in the index file, so the rollout and the trainers agree on it
                self.key_rowid[(doc, int(nrt))] = len(self.rowid_hit)
                self.rowid_hit.append(hit)
        else:
            idx = pq.read_table(index_path,
                                columns=["doc_id", "n_raw_tokens", "part", "row_group",
                                         "row_in_group", "n_prefix"]).to_pydict()
            for doc, nrt, part, rg, rig, npf in zip(
                    idx["doc_id"], idx["n_raw_tokens"], idx["part"],
                    idx["row_group"], idx["row_in_group"], idx["n_prefix"]):
                self.index[(doc, int(nrt))] = (part, int(rg), int(rig), int(npf))
        print(f"[PrefixReader] {len(self.index)} keys from {index_path} "
              f"({'FLAT' if self.flat else 'parquet'} mode)", flush=True)

    def _part(self, part: str) -> pq.ParquetFile:
        pf = self._pf.get(part)
        if pf is None:
            pf = pq.ParquetFile(os.path.join(self.shard_dir, part))
            self._pf[part] = pf
        return pf

    def _row_group_blobs(self, part: str, rg: int) -> list:
        key = (part, rg)
        blobs = self._rg.get(key)
        if blobs is not None:
            self._rg.move_to_end(key)
            return blobs
        tbl = self._part(part).read_row_group(rg, columns=["prefix_acts"])
        blobs = tbl.column("prefix_acts").to_pylist()
        self._rg[key] = blobs
        if len(self._rg) > self.rg_cache_size:
            self._rg.popitem(last=False)
        return blobs

    def get(self, doc_id: str, n_raw_tokens: int) -> torch.Tensor:
        """Returns [n_prefix, d_model] in bf16. The last row is the capture position."""
        key = (doc_id, int(n_raw_tokens))
        hit = self.index.get(key)
        if hit is None:
            raise KeyError(f"no prefix for {key} in the prefix index; the store was not built "
                           f"from this parquet")
        if self.flat:
            return self._read_flat(hit)
        part, rg, rig, n_prefix = hit
        buf = self._row_group_blobs(part, rg)[rig]
        t = torch.frombuffer(bytearray(buf), dtype=self.tdtype).view(n_prefix, self.d_model)
        return t.clone()

    def get_by_rowid(self, rowid: int) -> torch.Tensor:
        assert self.flat, "get_by_rowid requires the FLAT store"
        return self._read_flat(self.rowid_hit[rowid])

    def _read_flat(self, hit) -> torch.Tensor:
        b, off, n_prefix = hit
        fd = self._fd.get(b)
        if fd is None:
            with self._fd_lock:
                fd = self._fd.get(b)
                if fd is None:
                    fd = os.open(os.path.join(self.shard_dir, b), os.O_RDONLY)
                    self._fd[b] = fd
        nbytes = n_prefix * self.d_model * self.tdtype.itemsize
        buf = os.pread(fd, nbytes, off)               # thread-safe, no seek state
        assert len(buf) == nbytes, f"short pread {b}@{off}: {len(buf)} != {nbytes}"
        return torch.frombuffer(bytearray(buf),
                                dtype=self.tdtype).view(n_prefix, self.d_model)
