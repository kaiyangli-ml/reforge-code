# Environment Split

Use three environments for the Llama release. This avoids dependency conflicts
between merge/BO, `lm_eval`/vLLM, and safety/code-evaluation harnesses.

```bash
conda env create -f environment.yml
conda env create -f environments/lm_eval.yml
conda env create -f environments/safety_code_eval.yml
```

Roles:

```text
reforge-llama-merge             merge methods, REFORGE BO, asset/data setup
reforge-llama-lm-eval           lm-evaluation-harness tasks and MBPP CE
reforge-llama-safety-code-eval  safety-eval-fork and bigcode/evoeval harnesses
```

The merge environment also generates `reforge_assisted` activation Gram caches via
`python -m reforge_llama.setup.prepare_assisted_grams`; it therefore needs `trl`,
`datasets`, `transformers`, and PyTorch.

`flash-attn` is optional for this release. It is not installed by the default
merge environment because it often requires a CUDA toolkit that exactly matches
the local PyTorch build. If your cluster supports it, install it after the merge
environment is created:

```bash
conda activate reforge-llama-merge
python -m pip install flash-attn==2.5.7 --no-build-isolation
```

`deepspeed` is likewise optional and omitted from the default merge environment.
The experiment entry points do not use it; install it only in clusters
where `CUDA_HOME` and DeepSpeed build prerequisites are already configured.

`scripts/setup/install_eval_deps.sh --role safety_code_eval` clones
`safety-eval-fork` into `artifacts/cache/third_party/` and syncs the
release-local HarmBench/XSTest split files into that checkout. The same sync is
also run automatically before any safety validation/test step.

When running REFORGE from the merge environment, point the eval wrapper at the eval
environment Python binaries:

```bash
export REFORGE_LLAMA_EVAL_PYTHON=/path/to/conda/envs/reforge-llama-lm-eval/bin/python
export REFORGE_LLAMA_CODE_EVAL_PYTHON=/path/to/conda/envs/reforge-llama-lm-eval/bin/python
export REFORGE_LLAMA_SAFETY_EVAL_PYTHON=/path/to/conda/envs/reforge-llama-safety-code-eval/bin/python
export REFORGE_LLAMA_LM_EVAL_BIN=/path/to/conda/envs/reforge-llama-lm-eval/bin/lm_eval
export REFORGE_LLAMA_GPU_LIST=0,1,2,3,4,5,6,7
export REFORGE_LLAMA_VLLM_TENSOR_PARALLEL_SIZE=1
```

If your cluster uses module-managed Conda paths, replace `/path/to/conda/envs`
with the actual env directory.
