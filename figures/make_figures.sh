#!/bin/bash
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

# Usage: cd figures && PYTHON=<python> ./make_figures.sh
set -euo pipefail
cd "$(dirname "$0")"
export NLA_EXP="$PWD/work"
export NLA_FIG_OUT="$PWD/build"
PY=${PYTHON:-python3}
mkdir -p build
cd scripts

# fig:latent-validation, fig:transfer
$PY fig_latent_scatter.py
$PY fig_latent_transfer.py
# fig:improved-nla
$PY fig_improved_input.py
# fig:forest-baseline, fig:forest-parent
$PY fig_forest.py --compare supervised_vs_baseline --sort-by-gap
$PY fig_forest.py --compare supervised_vs_parent --row-order claims,steer,natlang,taboo,period,hint,blog
# fig:ml-motivation, fig:ml-early
$PY fig_multilayer_motivation.py
$PY fig_multilayer_steering.py
# fig:ml-overall, fig:apml-traj, fig:ms-overall, fig:multipos-traj
for v in multilayer_vs_baseline attnpool_vs_multilayer multiscale_vs_multilayer multipos12_vs_baseline; do
  $PY fig_trajectories.py $v
done
# fig:dilution, fig:width-ladder
$PY fig_dilution.py
$PY fig_width_ladder.py
# Figs. 13 and 14 (learning curves)
$PY fig_score_curves.py
$PY fig_change_curves.py
# fig:multipos-quote
$PY fig_multipos12_quoting.py
cd ..

FIGS="fig_latent_scatter fig_latent_transfer fig_improved_input
      fig_forest_supervised_vs_baseline fig_forest_supervised_vs_parent
      fig_multilayer_motivation fig_multilayer_steering
      fig_traj_multilayer_vs_baseline fig_traj_attnpool_vs_multilayer fig_traj_multiscale_vs_multilayer
      fig_dilution fig_width_ladder fig_score_curves fig_change_curves
      fig_traj_multipos12_vs_baseline fig_multipos12_quoting"
n=0
for f in $FIGS; do
  if [ -f "build/$f.pdf" ]; then n=$((n + 1)); else echo "missing: build/$f.pdf"; fi
done
echo "$n figures in build/ (expected 16)"

ok=0; total=0
for r in receipts/*.json; do
  total=$((total + 1))
  if cmp -s "$r" "build/$(basename "$r")"; then ok=$((ok + 1)); else echo "receipt differs: $(basename "$r")"; fi
done
echo "$ok of $total receipts match receipts/"
