"""Frozen main experiment: independent model jobs, validation, test and sensitivity.

Core TradingEnv/PPO/DP code is unchanged. No automatic model or setting selection.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from rl_trading.data import path_bank
from rl_trading.dp import BayesDP
from rl_trading.experiment import load_config, metadata, train, make_env, rollout, run_name, summarize
from run_pilot_parallel import batched_rollouts

FIELDS=['policy','cost','sigma_ratio','seed','delta','episode','path_hash','profit','bayes_profit',
        'regret','trades','volume','bayes_trades','bayes_volume','dp_expected_profit',
        'estimate_bias','estimate_mse','input_out_of_range']


def write_json(path,value):
    path=Path(path)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n')
    tmp.replace(path)


class OracleInput:
    """Overwrite just the reliability feature; do not alter the actual market path."""
    def __init__(self,model,log_sigma):
        self.model=model
        self.log_sigma=np.float32(log_sigma)
    def predict(self,obs,deterministic=True):
        altered=np.array(obs,copy=True)
        altered[...,3]=self.log_sigma
        return self.model.predict(altered,deterministic=deterministic)


def evaluate_phase(c,out,split,sensitivity=False):
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(c.get('torch_threads',1))
    label=split+('_sensitivity' if sensitivity else '')
    target=out/label
    if (target/'complete.json').exists():
        print(f'Skip completed phase {label}',flush=True)
        return
    if target.exists():
        # Preserve an interrupted evaluation; restart it with the exact same frozen paths.
        target.rename(out/f'{label}_interrupted_{time.time_ns()}')
    target.mkdir()
    if json.loads((out/'manifest.json').read_text())!=metadata(c):
        raise ValueError('Configuration/source/runtime mismatch')
    specs={'oracle':c['policies']['oracle']} if sensitivity else c['policies']
    models={(cost,p,seed):PPO.load(out/'models'/run_name(p,cost,seed),device='cpu')
            for cost in c['costs'] for p in specs for seed in c['seeds']}
    banks=[]; rows=[]; max_error=0.; probes=0
    fallback_cells=[]
    with (target/'episodes.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=FIELDS)
        writer.writeheader()
        for si,ratio in enumerate(c['sigma_ratios']):
            bank=path_bank(c,split,si)
            hashes=[p.fingerprint() for p in bank]
            banks.append(dict(sigma_ratio=ratio,episodes=len(bank),sha256=hashlib.sha256(''.join(hashes).encode()).hexdigest()))
            for cost in c['costs']:
                dp=BayesDP(ratio*c['tau'],cost,c['horizon'],c['tau'])
                bayes_env=make_env(c,cost,{'mode':'none'})
                bayes=[rollout(bayes_env,p,dp=dp) for p in bank]
                bayes_env.close()
                for policy,spec in specs.items():
                    for seed in c['seeds']:
                        base_model=models[(cost,policy,seed)]
                        for delta in (c['sensitivity_deltas'] if sensitivity else [0.]):
                            model=(OracleInput(base_model,np.log(bank[0].sigma*(1+delta)/c['tau']))
                                   if sensitivity else base_model)
                            values=batched_rollouts(c,cost,spec,bank,model)
                            ref_env=make_env(c,cost,spec)
                            mismatch=False
                            for j in range(min(3,len(bank))):
                                ref=rollout(ref_env,bank[j],model=model)
                                for x,y in zip(values[j],ref):
                                    if x is None or y is None:
                                        assert x is None and y is None
                                    else:
                                        max_error=max(max_error,abs(x-y))
                                        mismatch |= abs(x-y)>1e-8
                                probes+=1
                            if mismatch:
                                # Floating-point batching may change a near-tied argmax.
                                # Use the original evaluator for that full model/cell.
                                values=[rollout(ref_env,p,model=model) for p in bank]
                                fallback_cells.append(dict(policy=policy,cost=cost,seed=seed,sigma_ratio=ratio,delta=delta))
                            ref_env.close()
                            outside=sensitivity and not min(c['sigma_ratios'])<=ratio*(1+delta)<=max(c['sigma_ratios'])
                            for episode,(path,value) in enumerate(zip(bank,values)):
                                profit,trades,volume,bias,mse=value
                                row=dict(policy=policy,cost=cost,sigma_ratio=ratio,seed=seed,delta=delta,
                                    episode=episode,path_hash=hashes[episode],profit=profit,
                                    bayes_profit=bayes[episode][0],regret=bayes[episode][0]-profit,
                                    trades=trades,volume=volume,bayes_trades=bayes[episode][1],
                                    bayes_volume=bayes[episode][2],dp_expected_profit=dp.expected_profit,
                                    estimate_bias=bias,estimate_mse=mse,input_out_of_range=bool(outside))
                                writer.writerow(row)
                                rows.append(row)
                    print(f'Evaluated {label}: sigma/tau={ratio}, cost={cost}, policy={policy}',flush=True)
                stream.flush()
    summarize(rows,target,specialist=False)
    expected=len(specs)*len(c['costs'])*len(c['seeds'])*len(c['sigma_ratios'])*c['episodes'][split]
    if sensitivity:expected*=len(c['sensitivity_deltas'])
    assert len(rows)==expected
    write_json(target/'path_banks.json',banks)
    write_json(target/'batch_equivalence.json',dict(reference_episodes=probes,
        max_absolute_difference=max_error,sequential_fallback_cells=fallback_cells))
    write_json(target/'complete.json',dict(status='completed',rows=len(rows),split=split,
        sensitivity=sensitivity,finished_unix=time.time(),models=len(models)))


def worker(config_path,out,policy,cost,seed):
    c=load_config(config_path)
    if policy not in c['policies'] or cost not in c['costs'] or seed not in c['seeds']:
        raise ValueError('Job is outside the original configuration')
    c.update(policies={policy:c['policies'][policy]},costs=[cost],seeds=[seed])
    train(c,out,specialist=False)
    write_json(Path(out)/'complete.json',dict(policy=policy,cost=cost,seed=seed))


def run(config_path,out,jobs,smoke=False,resume=False):
    c=load_config(config_path)
    lock=json.loads(Path('configs/main.freeze.json').read_text())
    if not smoke:
        if hashlib.sha256(Path(config_path).read_bytes()).hexdigest()!=lock['main_config_sha256']:
            raise ValueError('Config differs from frozen main settings')
        if metadata(c)['source_sha256']!=lock['source_sha256']:
            raise ValueError('Core scientific code differs from frozen source')
    elif c['total_timesteps']>10000 or c['split_seeds']['test']==32001:
        raise ValueError('Smoke must use a short budget and an independent test seed')
    out=Path(out)
    expected=metadata(c)
    runner_files=[Path(__file__),Path(__file__).with_name('run_pilot_parallel.py')]
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in runner_files}
    if out.exists():
        if not resume:raise FileExistsError(out)
        if json.loads((out/'manifest.json').read_text())!=expected:raise ValueError('Resume manifest differs')
        provenance=json.loads((out/'orchestration.json').read_text())
        if provenance['runner_sha256']!=hashes:raise ValueError('Resume runner code differs')
    else:
        out.mkdir(parents=True)
        write_json(out/'config.json',c)
        write_json(out/'manifest.json',expected)
        write_json(out/'frozen_settings.json',lock)
        (out/'runner_sources').mkdir()
        for p in runner_files:shutil.copyfile(p,out/'runner_sources'/p.name)
        provenance=dict(status='running',phase='training',jobs=jobs,smoke=smoke,
            started_unix=time.time(),runner_sha256=hashes,config_path=str(config_path),
            model_selection='Final checkpoints only; frozen settings; no evaluation-driven retraining')
    write_json(out/'orchestration.json',provenance)
    worker_root=out/'workers';worker_root.mkdir(exist_ok=True)
    tasks=[(p,cost,seed) for cost in c['costs'] for p in c['policies'] for seed in c['seeds']]
    (out/'models').mkdir(exist_ok=True)
    def launch(task):
        policy,cost,seed=task
        name=run_name(policy,cost,seed)
        dest=worker_root/name
        subset=dict(c,policies={policy:c['policies'][policy]},costs=[cost],seeds=[seed])
        if not (dest/'complete.json').exists():
            if dest.exists():dest.rename(worker_root/f'{name}_interrupted_{time.time_ns()}')
            cmd=[sys.executable,str(Path(__file__).resolve()),'--config',str(Path(config_path).resolve()),
                 '--out',str(dest.resolve()),'--worker-policy',policy,'--worker-cost',str(cost),'--worker-seed',str(seed)]
            with (worker_root/f'{name}.log').open('w') as log:
                subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,
                    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
        if json.loads((dest/'manifest.json').read_text())!=metadata(subset):raise ValueError(f'Worker manifest differs: {name}')
        timing=json.loads((dest/'models'/f'{name}.json').read_text())
        if timing['actual_timesteps']!=c['total_timesteps']:raise ValueError('Wrong training budget')
        for ext in ('.zip','.json'):shutil.copyfile(dest/'models'/(name+ext),out/'models'/(name+ext))
        return timing
    done=0
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures=[pool.submit(launch,task) for task in tasks]
        for f in as_completed(futures):
            timing=f.result();done+=1
            write_json(out/'progress.json',dict(phase='training',completed_models=done,total_models=len(tasks),last_run=timing['run']))
            print(json.dumps(dict(completed_models=done,total_models=len(tasks),**timing)),flush=True)
    for phase in ('validation','test','test_sensitivity'):
        if metadata(c)!=expected:raise ValueError('Source/runtime changed')
        if any(hashlib.sha256(p.read_bytes()).hexdigest()!=hashes[p.name] for p in runner_files):raise ValueError('Runner changed')
        provenance.update(phase=phase,completed_models=done)
        write_json(out/'orchestration.json',provenance)
        write_json(out/'progress.json',dict(phase=phase,completed_models=done,total_models=len(tasks)))
        evaluate_phase(c,out,'test' if phase=='test_sensitivity' else phase,sensitivity=phase=='test_sensitivity')
    provenance.update(status='completed',phase='completed',finished_unix=time.time(),
                      wall_minutes=(time.time()-provenance['started_unix'])/60)
    write_json(out/'orchestration.json',provenance)
    write_json(out/'progress.json',dict(phase='completed',completed_models=done,total_models=len(tasks)))
    print(json.dumps(provenance,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/main_frozen.json')
    p.add_argument('--out',default='results/main_v1')
    p.add_argument('--jobs',type=int,default=8)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--worker-policy');p.add_argument('--worker-cost',type=float);p.add_argument('--worker-seed',type=int)
    a=p.parse_args()
    if a.worker_policy is not None:
        worker(a.config,a.out,a.worker_policy,a.worker_cost,a.worker_seed)
    else:
        if not 1<=a.jobs<=8:raise ValueError('Use 1 to 8 local jobs')
        run(a.config,a.out,a.jobs,a.smoke,a.resume)

if __name__=='__main__':main()
