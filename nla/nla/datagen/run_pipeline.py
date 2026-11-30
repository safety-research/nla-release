# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""Run data-generation stages 0 to 3 from one YAML config. Outputs go under the config's `output_dir`.
Sides whose stage-1 fraction is 0 are skipped in stages 2 and 3."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


_TRAIN_STAGES = ("av_sft", "ar_sft", "rl")


def _paths(output_dir: str) -> dict[str, str]:
    return {
        "base": f"{output_dir}/base.parquet",
        "av_sft_raw": f"{output_dir}/splits/av_sft_raw.parquet",
        "ar_sft_raw": f"{output_dir}/splits/ar_sft_raw.parquet",
        "rl_raw": f"{output_dir}/splits/rl_raw.parquet",
        "av_sft_explained": f"{output_dir}/splits/av_sft_explained.parquet",
        "ar_sft_explained": f"{output_dir}/splits/ar_sft_explained.parquet",
        "av_sft": f"{output_dir}/av_sft.parquet",
        "ar_sft": f"{output_dir}/ar_sft.parquet",
        "rl": f"{output_dir}/rl.parquet",
    }


def _run(cmd: list[str]) -> None:
    print(f"\n$ {' '.join(cmd)}\n")
    subprocess.run(cmd, check=True)


def _active_sides(cfg: dict[str, Any]) -> list[str]:
    return [s for s in _TRAIN_STAGES if float(cfg["stage1"][f"{s}_frac"]) > 0]


def _stage0(cfg: dict[str, Any], p: dict[str, str]) -> None:
    s0 = cfg["stage0"]
    common = [
        "--base-model", cfg["base_model"],
        "--corpus", cfg["corpus"]["name"],
        "--corpus-split", cfg["corpus"]["split"],
        "--corpus-start", str(cfg["corpus"]["start"]),
        "--corpus-length", str(cfg["corpus"]["length"]),
        "--text-column", cfg["corpus"].get("text_column", "text"),
        "--layer-index", str(cfg["layer_index"]),
        "--positions-per-doc", str(s0["positions_per_doc"]),
        "--chunk-size", str(s0["chunk_size"]),
        "--seed", str(s0["seed"]),
        "--output", p["base"],
    ]
    if cfg["corpus"].get("config"):
        common += ["--corpus-config", cfg["corpus"]["config"]]
    if cfg["corpus"].get("revision"):
        common += ["--corpus-revision", cfg["corpus"]["revision"]]
    if cfg["corpus"].get("data_files"):
        common += ["--data-files", os.path.expandvars(cfg["corpus"]["data_files"])]
    if s0.get("extractor_kwargs"):
        common += ["--extractor-kwargs", json.dumps(s0["extractor_kwargs"])]

    if s0.get("multigpu", False):
        _run(["bash", str(Path(__file__).resolve().parent / "stage0_multigpu.sh"), *common])
    else:
        _run([sys.executable, "-m", "nla.datagen.stage0_extract", *common])


def _stage1(cfg: dict[str, Any], p: dict[str, str]) -> None:
    s1 = cfg["stage1"]
    _run([
        sys.executable, "-m", "nla.datagen.stage1_split",
        "--base", p["base"],
        "--av-sft-frac", str(s1["av_sft_frac"]),
        "--ar-sft-frac", str(s1["ar_sft_frac"]),
        "--rl-frac", str(s1["rl_frac"]),
        "--seed", str(s1["seed"]),
        "--output-dir", f"{cfg['output_dir']}/splits",
    ])


def _stage2(cfg: dict[str, Any], p: dict[str, str]) -> None:
    sides = [s for s in ("av_sft", "ar_sft") if s in _active_sides(cfg)]
    if not sides:
        print("  (no SFT sides in this config — stage 2 skipped)")
        return
    s2 = cfg["stage2"]
    args = ["--chunk-size", str(s2["chunk_size"])]
    if s2.get("provider_kwargs"):
        args += ["--provider-kwargs", json.dumps(s2["provider_kwargs"])]
    for side in sides:
        _run([
            sys.executable, "-m", "nla.datagen.stage2_api_explain",
            "--input", p[f"{side}_raw"],
            "--output", p[f"{side}_explained"],
            *args,
        ])


def _stage3(cfg: dict[str, Any], p: dict[str, str]) -> None:
    for side in _active_sides(cfg):
        src = p[f"{side}_explained"] if side != "rl" else p["rl_raw"]
        _run([sys.executable, "-m", "nla.datagen.stage3_build",
              "--input", src, "--stage", side, "--output", p[side]])


_STAGES = {"0": _stage0, "1": _stage1, "2": _stage2, "3": _stage3}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="YAML config path (see recipes/data/*.yaml)")
    ap.add_argument("--stages", default=None,
                    help="comma-separated stages to run, e.g. '2,3' to resume. Default: 0,1,2,3")
    ap.add_argument("--override", nargs="*", default=[],
                    help="dotted-key overrides, e.g. 'corpus.start=25000 output_dir=/path/to/out'")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    for ov in args.override:
        key, _, val = ov.partition("=")
        d = cfg
        *path, leaf = key.split(".")
        for k in path:
            d = d.setdefault(k, {})
        d[leaf] = yaml.safe_load(val)
    cfg["output_dir"] = os.path.expandvars(cfg["output_dir"])
    assert "$" not in cfg["output_dir"], (
        f"output_dir {cfg['output_dir']!r} still contains an unexpanded variable — "
        f"export it (e.g. NLA_EXP) or pass --override output_dir=/abs/path"
    )
    p = _paths(cfg["output_dir"])

    stages = ["0", "1", "2", "3"] if args.stages is None else args.stages.split(",")
    for s in stages:
        assert s in _STAGES, f"unknown stage {s!r}, valid: {sorted(_STAGES)}"

    print(f"=== pipeline: {args.config} → {cfg['output_dir']} ===")
    print(f"    base_model={cfg['base_model']} layer={cfg['layer_index']}")
    print(f"    corpus={cfg['corpus']['name']} docs={cfg['corpus']['length']} positions/doc={cfg['stage0']['positions_per_doc']}")
    print(f"    split={cfg['stage1']['av_sft_frac']}/{cfg['stage1']['ar_sft_frac']}/{cfg['stage1']['rl_frac']}")
    print(f"    stages={stages}")

    for s in stages:
        print(f"\n{'='*20} STAGE {s} {'='*20}")
        _STAGES[s](cfg, p)

    print("\n=== done ===")
    for k in _active_sides(cfg):
        print(f"  {k}: {p[k]}")


if __name__ == "__main__":
    main()
