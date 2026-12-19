#!/usr/bin/env python3
"""Evaluate Table 1/2 pretrained, supplied anchors, and individual experts."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
MODELS={'vit_b_32':'ViT-B-32','vit_l_14':'ViT-L-14',
        'llama32_3b':'Llama-3.2-3B','llama31_8b':'Llama-3.1-8B'}


def evaluate_vit(a):
    import torch
    import yaml
    root=ROOT/'vit';sys.path.insert(0,str(root));os.chdir(root)
    from src.models.modeling import ImageEncoder
    from src.utils.anchor_utils import (build_eval_cfg,run_final_eval,summarize_final_metrics,
                                      extract_state_dict,get_pretrained_checkpoint)
    from src.utils.variables_and_paths import get_finetuned_path
    anchor=a.anchor if a.anchor!='individual' else 'pretrained'
    config=yaml.safe_load((root/f'configs/{a.model}/{a.tasks}tasks/free_{anchor}.yaml').read_text())
    assets=Path(os.environ.get('REFORGE_ASSET_ROOT',root/'assets')).resolve()
    data=Path(os.environ.get('REFORGE_DATA_ROOT',root/'datasets')).resolve()
    checkpoints=assets/'checkpoints';name=MODELS[a.model];datasets=config['tasks']['names']
    metrics={};identities={}
    for suite in ([datasets] if a.anchor!='individual' else [[d] for d in datasets]):
        if a.anchor=='individual':path=Path(get_finetuned_path(str(checkpoints),suite[0],name))
        elif a.anchor=='pretrained':path=Path(get_pretrained_checkpoint(name,str(checkpoints)))
        else:path=assets/config['assets']['anchor']['path']
        encoder=ImageEncoder(name)
        encoder.load_state_dict(extract_state_dict(torch.load(path,map_location='cpu')))
        cfg=build_eval_cfg(model_name=name,datasets=suite,model_location=str(checkpoints),data_location=str(data),batch_size=32,device='cuda:0')
        result=run_final_eval(encoder,suite,cfg,list(range(len(a.gpus.split(',')))),cache_root=str(root/'artifacts/cache'/a.model/'test_tensors'),stage_to_gpu='cpu',eval_batch_size=1024,min_eval_batch_size=32,eval_autocast='auto')
        metrics.update(result)
        identities.update({d:str(path) for d in suite})
        del encoder
    cfg=build_eval_cfg(model_name=name,datasets=datasets,model_location=str(checkpoints),data_location=str(data),batch_size=32,device='cuda:0')
    return dict(test=summarize_final_metrics(metrics,cfg),checkpoint_paths=identities)


def stage_model(source,dest):
    source=Path(source)
    if not source.is_dir():
        if source.is_absolute():raise FileNotFoundError(source)
        from huggingface_hub import snapshot_download
        source=Path(snapshot_download(str(source)))
    dest.mkdir(parents=True,exist_ok=True)
    for p in source.iterdir():
        if p.is_file() and (p.suffix in {'.json','.safetensors','.model','.bin','.py','.txt','.tiktoken'}):
            target=dest/p.name
            if target.is_symlink() and target.resolve()!=p.resolve():raise RuntimeError('Different checkpoint already staged: '+str(dest))
            if not target.exists():target.symlink_to(p.resolve())
    return str(source)


def evaluate_llama(a):
    root=ROOT/'llama';sys.path.insert(0,str(root/'src'))
    from reforge_llama.bo.eval.score_parser import parse_test_score
    assets=Path(os.environ.get('REFORGE_LLAMA_ASSET_ROOT',root/'assets')).resolve()
    base='meta-llama/'+MODELS[a.model]
    groups={'instruction':['ifeval_test'],'math':['gsm8k_test'],
            'coding':['mmlu_mbpp_humaneval_test/code_test'],
            'safety':['harmbench_test','xstest_test'],
            'multilingual':['mmlu_mbpp_humaneval_test/mmlu_test']}
    env=dict(os.environ,REFORGE_LLAMA_ROOT=str(root),
             PYTHONPATH=str(root/'src')+os.pathsep+os.environ.get('PYTHONPATH',''),
             CUDA_VISIBLE_DEVICES=a.gpus,REFORGE_LLAMA_EVAL_GPU_LIST=a.gpus,TEST_PARALLEL_GPU_LIST=a.gpus)
    aggregate=a.output/'evaluation';identities={}
    for task in (groups if a.anchor=='individual' else ['all']):
        source=(f'MergeBench/{MODELS[a.model]}_{task}' if a.anchor=='individual' else
                base if a.anchor=='pretrained' else str(assets/a.model/'5tasks/anchors'/a.anchor))
        destination=a.output/task/'model'
        identities[task]=stage_model(source,destination)
        group='code' if task=='coding' else task
        subprocess.run(['bash',str(root/'scripts/eval/test.sh'),group,'--root',str(root),'--model-path',str(destination)],cwd=root,env=env,check=True)
        if task=='all':aggregate=destination
        else:
            for relative in groups[task]:
                target=aggregate/relative;target.parent.mkdir(parents=True,exist_ok=True)
                if not target.exists():target.symlink_to((destination/relative).resolve(),target_is_directory=True)
    return dict(test=parse_test_score(aggregate),checkpoint_paths=identities)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--family',choices=['vit','llama'],required=True)
    p.add_argument('--model',choices=MODELS,required=True)
    p.add_argument('--tasks',type=int,required=True)
    p.add_argument('--anchor',choices=['pretrained','ta','ties','regmean','tsv','wudi','iso_cts','individual'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpus',default='0,1,2,3,4,5,6,7')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args();a.output=a.output.resolve()
    if (a.family=='vit')!=a.model.startswith('vit_'):p.error('Model/family mismatch')
    if a.tasks not in ((8,14,20) if a.family=='vit' else (5,)):p.error('Invalid task suite')
    if a.dry_run:
        print(json.dumps({**vars(a),'output':str(a.output),'operation':'test-only baseline evaluation'},indent=2));return
    os.environ['CUDA_VISIBLE_DEVICES']=a.gpus
    result=evaluate_vit(a) if a.family=='vit' else evaluate_llama(a)
    result.update(model=a.model,tasks=a.tasks,anchor=a.anchor,setting='baseline')
    a.output.mkdir(parents=True,exist_ok=True)
    target=a.output/'baseline_result.json';tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(target)

if __name__=='__main__':main()
