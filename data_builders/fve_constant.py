# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""Print the NLA_FVE_PERLAYER constant of a wide-input RL parquet. CPU only."""
import argparse
import os
import sys
import time

import yaml

NLA_EXP = os.environ.get("NLA_EXP", "work")
NLA_REPO = os.environ.get("NLA_REPO", os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "nla")))
sys.path.insert(0, NLA_REPO)
from nla.schema import (  # noqa: E402
    SCALE_SQRT_D, load_predict_mean_baselines_perlayer, resolve_target_scale, sidecar_path_for,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("parquet", help="the recipe's RL parquet (RL_PARQUET)")
    ap.add_argument("--critic-sidecar", default=f"{NLA_EXP}/runs/sft_critic/iter_0000965/hf",
                    help="critic checkpoint dir (reads nla_meta.yaml) or sidecar file")
    ap.add_argument("--n-layers", type=int, default=1, help="NLA_RECON_ALL_LAYERS of the recipe")
    ap.add_argument("--stack-idx", default="16", help="NLA_RECON_STACK_IDX of the recipe")
    a = ap.parse_args()

    side = a.critic_sidecar
    meta = yaml.safe_load(open(side if side.endswith(".yaml") else sidecar_path_for(side)).read())
    d_model = meta["extraction"]["d_model"] if meta["kind"] == "nla_dataset" else meta["d_model"]
    mse_scale = resolve_target_scale((meta.get("extraction") or {}).get("mse_scale", SCALE_SQRT_D), d_model)

    # load_predict_mean_baselines_perlayer reads the stack positions from the environment
    os.environ["NLA_RECON_STACK_IDX"] = a.stack_idx
    t0 = time.perf_counter()
    pl = load_predict_mean_baselines_perlayer(a.parquet, mse_scale, a.n_layers, d_model)
    dt = time.perf_counter() - t0
    print(f"[fve_constant] {a.parquet}: d_model={d_model} mse_scale={mse_scale} n_layers={a.n_layers} "
          f"stack_idx={a.stack_idx} full={pl} ({dt:.1f}s)", flush=True)
    print("NLA_FVE_PERLAYER=" + ",".join(f"{x:.4f}" for x in pl))


if __name__ == "__main__":
    main()
