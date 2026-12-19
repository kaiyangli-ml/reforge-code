# ReForge

**ReForge: Refining Merged Models with Anchor-Regularized Regression** (ICLR 2027)

Kaiyang Li, Shaobo Han, Qing Su, Shihao Ji

ReForge refines a merged-model anchor through regularized module-wise regression and Bayesian optimization. This repository provides the vision and language experiments corresponding to **Table 1 and Table 2** of the paper.

<p align="center">
  <img src="docs/figure1.png" alt="Overview of ReForge: inner MAP refinement and outer Bayesian optimization" width="560">
</p>

**Figure 1. Inner MAP and outer BO.** ReForge computes closed-form updates from activations or task-vector Gram surrogates. Models assembled with selected scales are evaluated on held-out validation data, guiding joint BO over **h**.

## Experiment coverage

| Table | Models | Task suites | Anchors | ReForge settings |
|---|---|---|---|---|
| 1 | ViT-B/32, ViT-L/14 | 8, 14, 20 tasks | Pretrained, TA, TIES, RegMean, TSV, WUDI, ISO-CTS | DF and DA |
| 2 | Llama-3.2-3B, Llama-3.1-8B | 5 tasks | Pretrained, TA, TIES, RegMean, TSV, WUDI, ISO-CTS | DF and DA |

Table 1 has 84 configurations and five search seeds (0–4): 420 searches. Table 2 has 28 configurations with search seed 0. The experiment matrix also includes all 64 anchor/individual baseline entries. For an individual baseline, each expert is evaluated on its own task and the task scores are averaged.

`free` is the data-free refinement setting; `assisted` uses activation statistics. Anchors and expert checkpoints are experiment inputs. Refinement costs exclude anchor construction. The 14-task vision suite includes FER2013.

## Installation

```bash
conda env create -f vit/environment.yml
conda env create -f llama/environment.yml
conda env create -f llama/environments/lm_eval.yml
conda env create -f llama/environments/safety_code_eval.yml
```

Install the language evaluation tools using `llama/scripts/setup/install_eval_deps.sh`. Configure access to gated model repositories separately. Environment files define the dependency stacks; creating each environment is a separate setup step.

## Assets

Model weights, full datasets, caches, and trial outputs are stored outside Git. The configurations describe the required checkpoint paths and existing Hugging Face repositories. Use the setup scripts in `vit/scripts/setup/` and `llama/scripts/setup/` to stage/download and verify assets before running experiments. Baseline-only evaluation expects the same asset layout as refinement.

Useful environment variables:

```bash
export REFORGE_DATA_ROOT=/path/to/vision/datasets
export REFORGE_ASSET_ROOT=/path/to/vision/assets
export REFORGE_LLAMA_ASSET_ROOT=/path/to/llama/assets
export REFORGE_VIT_PYTHON=/path/to/envs/reforge-vit/bin/python
export REFORGE_LLAMA_PYTHON=/path/to/envs/reforge-llama-merge/bin/python
export REFORGE_LLAMA_EVAL_PYTHON=/path/to/envs/reforge-llama-lm-eval/bin/python
export REFORGE_LLAMA_SAFETY_EVAL_PYTHON=/path/to/envs/reforge-llama-safety-code-eval/bin/python
```

Existing external resource IDs beginning with `bmmv-9x2q7/` retain their spelling to keep downloads working. Project code and entry points use ReForge.

## Run Table 1

```bash
conda activate reforge-vit
bash vit/run.sh --model ViT-B-32 --task-suite 8tasks --anchor iso_cts --method free --seed 0 --dry-run
bash vit/run.sh --model ViT-L-14 --task-suite 20tasks --anchor tsv --method assisted --seed 0
```

Vision uses three consecutive layer blocks, four regularization strengths per block, and one scale per block: 15 search variables. Default ranges are scale [1, 1.3] and log-scale lambda [1e-4, 1], with 200 completed evaluations as the target. DA uses 128 calibration examples per task. The calibration seed remains fixed while the search seed varies.

## Run Table 2

```bash
conda activate reforge-llama-merge
bash llama/run.sh llama32_3b --method tsv --setting reforge_free --seed 0 --dry-run
bash llama/run.sh llama31_8b --method iso_cts --setting reforge_assisted --seed 0
```

Language uses four group regularization strengths and one global scale: five variables. Default ranges are scale [1, 1.3] and log-scale lambda [1e-3, 100], with 100 completed evaluations as the target. DA uses 1,000 calibration examples per task. The launcher supports eight BO workers, a progress watchdog, and final test evaluation. Completed evaluations may differ from the target due to parallel completion or early stopping; preserve the run's actual count.

Coding validation uses the token-weighted cross-entropy (CE) of the reference solutions on the 90-question MBPP validation split with a three-shot prompt. The CE is mapped linearly to a score, `0.5201 - 0.0773 * CE`, for the search objective. Final coding results report Pass@1 on MBPP+ and HumanEval+. IFEval, HarmBench, and XSTest use fixed validation/test splits of 150/391, 80/320, and 225/225 examples.

## Run and collect the full tables

```bash
# List all 512 searches and baseline evaluations. No GPU work is launched.
python experiments/tables.py --list

# Check one seed for all configurations and all baseline commands.
python experiments/tables.py --seeds 0 --dry-run

# Execute a table's jobs sequentially; each job uses the selected GPU set.
python experiments/tables.py --table 1 --execute --gpus 0,1,2,3,4,5,6,7
python experiments/tables.py --table 2 --execute --gpus 0,1,2,3,4,5,6,7

# Select a single job from the printed list.
python experiments/tables.py --job t2_llama31_8b_5_tsv_free_s0 --execute

# Summarize measured test results, sample standard deviations, and relative gains.
python experiments/collect_tables.py --root outputs/tables --output reports/tables
```

`--no-baselines` selects only refinement searches. Baseline entries evaluate supplied anchors or individual experts. The collector records completed-run counts and leaves missing results empty.

## Verification

```bash
python verify_package.py
python -m unittest discover -s tests -v
```

Tests cover merge routines, activation collection, model reuse, sampling, watchdog behavior, evaluation protocols, and Table 1/2 configuration coverage. Check results are recorded in `VERIFICATION.json`.

## Citation

```bibtex
@inproceedings{li2027reforge,
  title     = {{ReForge}: Refining Merged Models with Anchor-Regularized Regression},
  author    = {Li, Kaiyang and Han, Shaobo and Su, Qing and Ji, Shihao},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
