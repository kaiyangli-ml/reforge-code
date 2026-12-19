#!/usr/bin/env python3
"""Table 1/2 experiment matrix. Listing and dry-runs never launch evaluations."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ANCHORS = ('pretrained','ta','ties','regmean','tsv','wudi','iso_cts')


def matrix(table='all', seeds=range(5), baselines=True):
    jobs=[]
    for t,models,suites in [(1,('vit_b_32','vit_l_14'),(8,14,20)),(2,('llama32_3b','llama31_8b'),(5,))]:
        if table not in ('all',str(t)):continue
        for model in models:
            for tasks in suites:
                if baselines:
                    for anchor in (*ANCHORS,'individual'):
                        jobs.append(dict(id=f't{t}_{model}_{tasks}_{anchor}_baseline',table=t,model=model,tasks=tasks,anchor=anchor,setting='baseline',seed=None))
                for anchor in ANCHORS:
                    for setting in ('free','assisted'):
                        for seed in (seeds if t==1 else [0]):
                            jobs.append(dict(id=f't{t}_{model}_{tasks}_{anchor}_{setting}_s{seed}',table=t,model=model,tasks=tasks,anchor=anchor,setting=setting,seed=seed))
    return jobs


def command(job, output_root, gpus='0,1,2,3,4,5,6,7', dry_run=False):
    output=Path(output_root).resolve()/job['id']
    family='vit' if job['table']==1 else 'llama'
    python=os.environ.get('REFORGE_VIT_PYTHON' if family=='vit' else 'REFORGE_LLAMA_PYTHON',sys.executable)
    if job['setting']=='baseline':
        cmd=[python,str(ROOT/'experiments/evaluate_baseline.py'),'--family',family,'--model',job['model'],'--tasks',str(job['tasks']),'--anchor',job['anchor'],'--output',str(output),'--gpus',gpus]
    elif family=='vit':
        cmd=['bash',str(ROOT/f'vit/scripts/{job["model"]}/run_reforge_anchor.sh'),'--task-suite',f'{job["tasks"]}tasks','--anchor',job['anchor'],'--method',job['setting'],'--seed',str(job['seed']),'--target-trials','200','--output-root',str(output)]
    else:
        cmd=['bash',str(ROOT/f'llama/scripts/{job["model"]}/run_reforge.sh'),'--suite','5tasks','--method',job['anchor'],'--setting','reforge_'+job['setting'],'--seed',str(job['seed']),'--target-trials','100','--output-root',str(output),'--gpu-list',gpus,'--worker-gpu-list',gpus,'--parallel-workers',str(len(gpus.split(','))),'--run-final-test']
    if dry_run:cmd+=['--dry-run']
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpus)
    if family=='vit':env['PYTHON_BIN']=python
    return cmd,env


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--table',choices=['1','2','all'],default='all')
    p.add_argument('--seeds',default='0,1,2,3,4')
    p.add_argument('--no-baselines',action='store_true')
    p.add_argument('--job',help='Run one exact job ID; omit for the selected table matrix')
    p.add_argument('--output-root',type=Path,default=ROOT/'outputs/tables')
    p.add_argument('--gpus',default='0,1,2,3,4,5,6,7')
    p.add_argument('--list',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--execute',action='store_true')
    a=p.parse_args()
    jobs=matrix(a.table,[int(s) for s in a.seeds.split(',')],not a.no_baselines)
    if a.job:jobs=[j for j in jobs if j['id']==a.job]
    if not jobs:p.error('No matching jobs')
    if not a.execute and not a.dry_run:
        print(json.dumps(jobs,indent=2));return
    if a.list:p.error('--list cannot be combined with --execute or --dry-run')
    for job in jobs:
        cmd,env=command(job,a.output_root,a.gpus,a.dry_run)
        print(job['id'],flush=True)
        subprocess.run(cmd,env=env,cwd=ROOT,check=True)

if __name__=='__main__':main()
