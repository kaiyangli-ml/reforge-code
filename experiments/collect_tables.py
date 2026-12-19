#!/usr/bin/env python3
"""Collect measured Table 1/2 test scores; never fill missing cells with paper values."""
import argparse
import csv
import json
from pathlib import Path
import statistics
from tables import matrix, ROOT


def read_result(job,root):
    directory=root/job['id']
    name='baseline_result.json' if job['setting']=='baseline' else 'final_result.json' if job['table']==1 else 'best_test_summary.json'
    candidates=list(directory.rglob(name))
    # Llama has one parent final test; worker summaries are not independent runs.
    candidates=[p for p in candidates if 'workers' not in p.relative_to(directory).parts]
    if not candidates:return None
    if len(candidates)!=1:raise ValueError(f'Ambiguous result files for {job["id"]}: {candidates}')
    path=candidates[0];blob=json.loads(path.read_text())
    if job['table']==1:
        score=float(blob['test']['avg_top1'])*100
    else:
        test=blob['test'] if job['setting']=='baseline' else blob['test_summary']
        score=float(test['aggregate_scores']['final_score'])
    return dict(**job,score=score,completed_trials=blob.get('complete_trials',blob.get('completed_trials')),source=str(path))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT/'outputs/tables');p.add_argument('--output',type=Path,default=ROOT/'reports/tables');a=p.parse_args()
    jobs=matrix();results=[x for j in jobs if (x:=read_result(j,a.root)) is not None]
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'raw_results.json').write_text(json.dumps(results,indent=2)+'\n')
    grouped={}
    for j in jobs:grouped.setdefault((j['table'],j['model'],j['tasks'],j['anchor'],j['setting']),[]).append(j)
    rows=[]
    for key,expected in grouped.items():
        ids={j['id'] for j in expected};actual=[r for r in results if r['id'] in ids];values=[r['score'] for r in actual]
        rows.append(dict(table=key[0],model=key[1],tasks=key[2],anchor=key[3],setting=key[4],expected_runs=len(expected),completed_runs=len(actual),mean=statistics.mean(values) if values else None,sample_std=statistics.stdev(values) if len(values)>1 else None))
    baseline={(r['table'],r['model'],r['tasks'],r['anchor']):r['mean'] for r in rows if r['setting']=='baseline'}
    for r in rows:
        b=baseline.get((r['table'],r['model'],r['tasks'],r['anchor']))
        r['relative_improvement_percent']=(100*(r['mean']-b)/b if r['setting']!='baseline' and b and r['mean'] is not None else None)
    with (a.output/'table_scores.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    print(f'{len(results)}/{len(jobs)} run results collected; missing entries remain empty.')

if __name__=='__main__':main()
