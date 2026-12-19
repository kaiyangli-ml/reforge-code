"""Qualify the real validation stack before spending the BO budget.

Runs two examples per supported smoke task in a separate engineering directory;
never writes into the immutable model snapshot or formal study outputs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from huggingface_hub import snapshot_download

p = argparse.ArgumentParser()
p.add_argument('--base-model', required=True)
p.add_argument('--output-root', type=Path, required=True)
p.add_argument('--gpu-id', required=True)
a = p.parse_args()
root = Path(__file__).resolve().parents[1]
snapshot = Path(snapshot_download(a.base_model, local_files_only=True))
identity = {'base_snapshot': str(snapshot), 'eval_python': os.environ['REFORGE_LLAMA_EVAL_PYTHON'],
            'safety_python': os.environ['REFORGE_LLAMA_SAFETY_EVAL_PYTHON'],
            'runner_sha256': hashlib.sha256((root/'src/reforge_llama/eval/runner.py').read_bytes()).hexdigest()}
a.output_root.mkdir(parents=True, exist_ok=True)
receipt = a.output_root/'complete.json'
identity['mbpp_ce_sha256'] = hashlib.sha256((root/'src/reforge_llama/eval/mbpp_ce.py').read_bytes()).hexdigest()
if receipt.exists() and json.loads(receipt.read_text()) == identity:
    print('[preflight] previously qualified', flush=True)
    sys.exit(0)
# A fresh attempt prevents a failed qualification from reusing partial scores.
import time
attempt = a.output_root/str(time.time_ns())
model = attempt/'model'
model.mkdir(parents=True)
for source in snapshot.iterdir():
    if source.is_file():
        (model/source.name).symlink_to(source.resolve())
env = {**os.environ, 'CUDA_VISIBLE_DEVICES': a.gpu_id,
       'REFORGE_LLAMA_EVAL_GPU_LIST': a.gpu_id, 'SMOKE_MODE': '1', 'MAX_SAMPLES': '2',
       'REFORGE_LLAMA_CACHE_ROOT': str(attempt/'cache')}
cmd = [sys.executable, '-m', 'reforge_llama.eval.runner', 'valid', 'all', '--root', str(root), '--model-path', str(model)]
print('[preflight] qualifying all validation task groups; log='+str(attempt/'evaluation.log'), flush=True)
with (attempt/'evaluation.log').open('w') as log:
    subprocess.run(cmd, env=env, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
for task in ('harmbench', 'xstest'):
    path = model/f'{task}_val'/f'{task}_val.json'
    report = json.loads(path.read_text())
    for metrics in report.values():
        if metrics.get('judge_parsing_errors', 0):
            raise RuntimeError(f'{task} preflight has WildGuard parsing failures; inspect {path}')
receipt.write_text(json.dumps(identity, indent=2)+'\n')
print('[preflight] all validation groups passed', flush=True)
