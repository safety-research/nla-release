# Evaluating and Improving Natural Language Autoencoders

> **Research artifact. Not maintained and not accepting contributions.**

Code, training recipes and derived data for the paper *Evaluating and Improving Natural Language Autoencoders*. 
A natural language autoencoder (NLA) explains a language model's activations in text.
An activation verbalizer (AV, the *actor* in the code) writes an explanation of an activation, and an activation
reconstructor (AR, the *critic*) maps the explanation back to the activation. Both are fine-tuned from Qwen3-8B
(`Qwen/Qwen3-8B`, Hub revision `b968826d9c46dd6066d109eabc6255188de91218`), the only supported model.

| path | contents |
|---|---|
| `figures/` | the figure scripts, the data they read (`work/`) and reference outputs (`receipts/`) |
| `nla/` | the training package (`nla/`), the inference client (`nla_inference.py`) and the training entry scripts (`configs/`) |
| `third_party/` | the patches for miles and SGLang and the checkpoint exporter adapted from miles, each with the upstream `LICENSE` and a `NOTICE` |
| `recipes/` | one settings file per training run of the paper, the three data-generation configs and a Slurm wrapper |
| `data_builders/` | scripts that build each recipe's training data |
| `eval/` | one directory per evaluation, and the steps they share in `common/` |

## Figures

`figures/work/` holds the data behind every figure, so no GPU, API key or checkpoint is needed.
`figures/make_figures.sh` runs the `fig_*.py` scripts in `figures/scripts/` and names the paper figure that each
command draws.

```bash
pip install -r figures/requirements.txt
cd figures && ./make_figures.sh
```

The figures go to `figures/build/`. The run ends with `16 figures in build/ (expected 16)` and
`10 of 10 receipts match receipts/`, where a receipt is the set of numbers a figure plots. It exits 0 even when a
receipt differs, so read those two lines.

## Setup

Training runs on [miles](https://github.com/radixark/miles) and [SGLang](https://github.com/sgl-project/sglang) at
pinned commits, with the patches in `third_party/` applied.

```bash
git clone https://github.com/safety-research/nla-release.git
export NLA_REPO=$PWD/nla-release/nla                      # the nla/ directory, not the repository root
python -m venv /path/to/venv && source /path/to/venv/bin/activate
git clone https://github.com/radixark/miles.git && cd miles
git checkout $(cut -d@ -f2 $NLA_REPO/../third_party/miles/UPSTREAM_PIN)
git apply $NLA_REPO/../third_party/miles/0001_nla_release_stack.patch
pip install -e . && pip install flash-attn==2.7.4.post1 --no-build-isolation
export MILES_REPO=$PWD && cd ..
git clone https://github.com/sgl-project/sglang.git && cd sglang
git checkout $(cut -d@ -f2 $NLA_REPO/../third_party/sglang/UPSTREAM_PIN)
git apply $NLA_REPO/../third_party/sglang/nla_sglang_release.patch
pip install -e python && cd ..
cd $NLA_REPO && pip install -r requirements-lock.txt && pip install -e ".[eval]"
```

The pins are miles `051cd15a2ff594759cf6c7a0bc698d1ac0e90b44` and SGLang
`24c91001cf99ba642be791e099d358f4dfe955f5`. The `nla` package and the miles patch depend on each other, so update
them together. `nla/requirements-lock.txt` pins every package these installs require, at the versions of the
environment the paper's runs used (Python 3.12.3). The steering judge sends `temperature` 0 to `claude-sonnet-4-6`
and needs the API version that `anthropic` 0.104.1 sends. Inference and the evaluations also run on stock SGLang
0.5.6 or later with `NLA_EMBEDS_JSON=1`.

## Data

`python -m nla.datagen.run_pipeline --config recipes/data/<config>.yaml` builds the base tables under
`$NLA_EXP/datagen/`. `qwen3_8b_fineweb_100k.yaml` gives the warm-start tables and needs `ANTHROPIC_API_KEY`, and
`qwen3_8b_rl_500k.yaml` gives the RL table. `qwen3_8b_wildchat_500k.yaml` gives the WildChat table that claim
accuracy draws on. It reads the conversations that `eval/claims/build_wildchat_text.py` writes, and only its
stage 0 is needed (`--stages 0`). The scripts in `data_builders/` then build each recipe's tables under
`$NLA_EXP/data/`. They have no run script, and they run in this order.

- shared pool of every RL recipe: `multiscale/assign_windows.py`
- `multilayer`: `multilayer/capture_block_stack.py`, `merge_shards.py`, `set_marker_count.py`
- `multiscale`: `multiscale/assign_windows.py`, `capture_multiscale.py`, `merge_multiscale_shards.py`
- `attnpool`: `attnpool/add_pooler_marker.py`, `capture_prefix_activations.py`, `build_prefix_index.py`, `repack_prefix_flat.py`, `finalize_flat.py`
- `supervised`: `supervision/sample_judge_continuations.py`
- `multipos12`: `multipos/capture_positions.py`, then `merge_shards.py` and `set_marker_count.py`
- five-layer ablations: `multilayer/capture_block_stack.py`, `merge_shards.py`, `readout/add_readout_markers.py`

The paper's tables are not published, and the warm-start targets are sampled, so a rebuild differs from them.

## Training

`sbatch recipes/slurm_example.sbatch <recipe> <seed>` runs the recipe in `recipes/settings/<recipe>.env` and resumes
it when its run directory has a checkpoint. It needs `NLA_EXP`, `NLA_REPO`, `MILES_REPO` and `HF_HOME`. The seeds
1234, 2024 and 42 give the runs `<recipe>_s1`, `_s2` and `_s3` under `$NLA_EXP/runs/`. Run `sft_critic` and the
`sft_actor_*` warm starts first, then the RL recipes `baseline`, `multilayer`, `multiscale` and `attnpool`.
`supervised`, the paper's improved NLA, continues iteration 500 of the `attnpool` run with the same seed, which must
be exported first (see Inference). The appendix ablations are `multipos12`, `multilayer_readout5` and
`multilayer_depth5`. Each settings file names the data and the warm starts it needs.

## Inference

RL saves have no Hugging Face export. Export an iteration, serve it with SGLang, and decode activations with the
client, whose `NLAClient` class is the Python interface. K is the number of activations the checkpoint reads at once:
1 for `baseline`, 12 for `multipos12`, 28 for `multilayer` and `multiscale`, 29 for `attnpool` and `supervised`.

```bash
python third_party/miles/convert_fsdp_to_hf.py --input-dir <iter_dir> --output-dir <iter_dir>/hf --origin-hf-dir <warm start>/hf
cp <iter_dir>/nla_meta.yaml <iter_dir>/hf/
python -m sglang.launch_server --model-path <iter_dir>/hf --port 30000 --dtype bfloat16 --disable-radix-cache --trust-remote-code
NLA_INJECT_TOKENS=<K> python nla/nla_inference.py <iter_dir>/hf --sglang-url http://localhost:30000
```

## Evaluations

Each directory under `eval/` is one evaluation, and `eval/common/` holds the capture and verbalization steps that
several share. An evaluation captures activations of the base model, verbalizes them with an NLA checkpoint, judges
the verbalizations with a Claude model (`ANTHROPIC_API_KEY`) and aggregates. It writes under `$NLA_EXP/evals/` in
the layout of `figures/work/evals/`. There are no run scripts, and the scripts of each evaluation run in this order.

- latent knowledge (`latent/`): `blog_build_jsonl.py`, `build_period_jsonl.py`, `build_icnale_jsonl.py`, `common/capture_baseline.py`, `capture_period.py`, `common/verbalize_sweep.py`, `judge_latent_batch.py`, `aggregate_scores.py`, and for the reader comparison `prompt_sensitivity/score_scatter_grid.py` and `opus_reader_scatter_text.py`
- hint influence (`hint/`): `fetch_dataset.py`, `capture.py`, `common/verbalize_sweep.py`, `build_exemplar_pool.py`, `judge_hint.py`
- taboo (`taboo/`): `capture_taboo.py`, `eval_taboo.py`, `judge_taboo.py`, `aggregate_taboo.py`
- MATH (`math/`): `build_math_jsonl.py`, `capture_math.py`, `verbalize_math.py`, `judge_math.py`, `aggregate_math.py`
- claim accuracy (`claims/`): `build_wildchat_text.py` and the WildChat table (see Data), `build_claim_items.py`, `capture_claims.py`, `common/verbalize_sweep.py`, `claim_eval.py`
- steering (`steering/`): `gen_pairs.py`, `extract_pairs.py`, `gen_fineweb_carriers.py`, `sens_capture.py` or `sens_capture_attnpool.py`, `merge_captures.py`, `sens_verbalize.py`, `judge_sens.py`, `aggregate_curves.py`, `aggregate_delta_vs_iter100.py`, `export_steering_peritem.py`
- fabrication (`fabrication/`): the items are the Hub dataset `marco-bazzani/concealed-fabrication-agentic`, downloaded to `$NLA_EXP/data/fabrication`, then `capture.py`, `verbalize.py`, `judge_fabrication.py`, `aggregate_fabrication.py`
- quoting (`quoting/`): `quote_spans.py`

For checkpoints with K above 1, `common/capture_multilayer.py`, `capture_prefix_stream.py`,
`build_attnpool_cache.py` and `build_multipos_cache.py` build the inputs of `verbalize_sweep.py`.
`eval/checkpoints.json` lists the paper's checkpoints. The judge prompts are string constants in the judge scripts,
and the reward rubric of `supervised` is `RUBRIC` in the miles patch.

The Blog Authorship Corpus, ICNALE and the MATH problems are not redistributed for copyright reasons. The builders
rebuild the item sets from the lists in `eval/latent/data/` and `eval/math/data/` and check every text against its
SHA-1. ICNALE must be requested from its authors. `math/build_math_jsonl.py` downloads MATH from the Hub copy
`EleutherAI/hendrycks_math` and writes the problems, the few-shot prompt and the base model's graded answers to
`$NLA_EXP/evals/data/math/`.

## Licenses and attribution

Copyright 2026 Anthropic PBC. This repository is licensed under the Apache License, Version 2.0 (see `LICENSE`).
`NOTICE` lists the third-party code and data in this repository. Each remains under its own license.

| material | source and license |
|---|---|
| `third_party/miles/0001_nla_release_stack.patch`, `third_party/miles/convert_fsdp_to_hf.py` | modifications of [miles](https://github.com/radixark/miles), Apache License 2.0, Copyright 2025 Zhipu AI |
| `third_party/sglang/nla_sglang_release.patch` | modifications of [SGLang](https://github.com/sgl-project/sglang), Apache License 2.0, Copyright 2023-2024 SGLang Team |
| `figures/work/evals/claims/` | claim labels for documents of FineWeb and WildChat, keyed by document id, without document text. Both datasets are under ODC-By 1.0 |

```bibtex
@misc{bazzani2026nla,
  title  = {Evaluating and Improving Natural Language Autoencoders},
  author = {Bazzani, Marco and Mossing, Dan},
  year   = {2026}
}
```
