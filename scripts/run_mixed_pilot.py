"""Mixed-sigma pilot: one local worker per policy, validation-only batched evaluation."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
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
from rl_trading.experiment import (load_config, metadata, train, make_env, rollout,
                                   run_name, write_csv, summarize)
from run_pilot_parallel import batched_rollouts


def evaluate_mixed(c, out):
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(c.get('torch_threads', 1))
    if json.loads((out/'manifest.json').read_text()) != metadata(c):
        raise ValueError('Configuration/source/runtime mismatch')
    target=out/'validation'
    if target.exists():
        raise FileExistsError(target)
    target.mkdir()
    rows,banks=[],[]
    max_error=0.
    probes=0
    models={(cost,policy,seed):PPO.load(out/'models'/run_name(policy,cost,seed),device='cpu')
            for cost in c['costs'] for policy in c['policies'] for seed in c['seeds']}
    for si,ratio in enumerate(c['sigma_ratios']):
        bank=path_bank(c,'validation',si)
        banks.append(dict(sigma_ratio=ratio,episodes=len(bank),sha256=hashlib.sha256(
            ''.join(p.fingerprint() for p in bank).encode()).hexdigest()))
        for cost in c['costs']:
            dp=BayesDP(ratio*c['tau'],cost,c['horizon'],c['tau'])
            bayes_env=make_env(c,cost,{'mode':'none'})
            bayes=[rollout(bayes_env,p,dp=dp) for p in bank]
            bayes_env.close()
            for policy,spec in c['policies'].items():
                for seed in c['seeds']:
                    model=models[(cost,policy,seed)]
                    results=batched_rollouts(c,cost,spec,bank,model)
                    # Validate batched actions, rewards and estimation statistics against
                    # the original evaluator in every model/sigma cell.
                    ref_env=make_env(c,cost,spec)
                    for j in range(min(10,len(bank))):
                        ref=rollout(ref_env,bank[j],model=model)
                        for x,y in zip(results[j],ref):
                            if x is None or y is None:
                                assert x is None and y is None
                            else:
                                max_error=max(max_error,abs(x-y))
                                if abs(x-y)>1e-8:
                                    raise AssertionError(f'Batch mismatch: {policy}, {cost}, {ratio}, {seed}, {j}')
                        probes+=1
                    ref_env.close()
                    for episode,(path,result) in enumerate(zip(bank,results)):
                        profit,trades,volume,bias,mse=result
                        rows.append(dict(policy=policy,cost=cost,sigma_ratio=ratio,seed=seed,
                            delta=0.,episode=episode,path_hash=path.fingerprint(),profit=profit,
                            bayes_profit=bayes[episode][0],regret=bayes[episode][0]-profit,
                            trades=trades,volume=volume,bayes_trades=bayes[episode][1],
                            bayes_volume=bayes[episode][2],dp_expected_profit=dp.expected_profit,
                            estimate_bias=bias,estimate_mse=mse,input_out_of_range=False))
                print(f'Evaluated validation: sigma/tau={ratio}, cost={cost}, policy={policy}',flush=True)
    write_csv(target/'episodes.csv',rows)
    (target/'path_banks.json').write_text(json.dumps(banks,indent=2))
    (target/'batch_equivalence.json').write_text(json.dumps(dict(
        checkpoints_checked=len(models),model_sigma_cells=len(models)*len(c['sigma_ratios']),
        reference_episodes=probes,max_absolute_difference=max_error),indent=2))
    summarize(rows,target,specialist=False)


def run_worker(config_path,out,policy):
    c=load_config(config_path)
    if policy not in c['policies']:
        raise ValueError('Policy absent from config')
    c['policies']={policy:c['policies'][policy]}
    train(c,out,specialist=False)


def run(config_path,out,jobs):
    c=load_config(config_path)
    out=Path(out)
    if out.exists():
        raise FileExistsError(f'Use a fresh output directory: {out}')
    out.mkdir(parents=True)
    started=time.time()
    expected=metadata(c)
    (out/'config.json').write_text(json.dumps(c,indent=2)+'\n')
    runner_files=[Path(__file__),Path(__file__).with_name('run_pilot_parallel.py')]
    runner_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in runner_files}
    (out/'runner_sources').mkdir()
    for p in runner_files:
        shutil.copyfile(p,out/'runner_sources'/p.name)
    provenance=dict(status='running',jobs=jobs,started_unix=started,
        runner_sha256=runner_hashes,
        training='fresh mixture training; independent local process per policy',
        evaluation='fixed validation paths only; batched deterministic TradingEnv rollouts')
    (out/'orchestration.json').write_text(json.dumps(provenance,indent=2))
    workers=out/'workers'
    workers.mkdir()
    def spawn(policy):
        target=workers/policy
        cmd=[sys.executable,str(Path(__file__).resolve()),'--config',str(Path(config_path).resolve()),
             '--out',str(target.resolve()),'--worker-policy',policy]
        with (workers/f'{policy}.log').open('w') as log:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,
                env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
        subset=dict(c,policies={policy:c['policies'][policy]})
        if json.loads((target/'manifest.json').read_text())!=metadata(subset):
            raise ValueError(f'Worker manifest mismatch: {policy}')
        return policy
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures=[pool.submit(spawn,policy) for policy in c['policies']]
        for future in as_completed(futures):
            print(f'Completed policy training: {future.result()}',flush=True)
    if metadata(c)!=expected or any(hashlib.sha256(p.read_bytes()).hexdigest()!=runner_hashes[p.name] for p in runner_files):
        raise ValueError('Source/runtime changed during training')
    (out/'models').mkdir()
    for policy in c['policies']:
        for cost in c['costs']:
            for seed in c['seeds']:
                for suffix in ('.zip','.json'):
                    name=run_name(policy,cost,seed)+suffix
                    shutil.copyfile(workers/policy/'models'/name,out/'models'/name)
    (out/'manifest.json').write_text(json.dumps(expected,indent=2))
    evaluate_mixed(c,out)
    provenance.update(status='completed',finished_unix=time.time(),wall_minutes=(time.time()-started)/60)
    (out/'orchestration.json').write_text(json.dumps(provenance,indent=2))
    print(json.dumps(provenance,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--jobs',type=int,default=3)
    p.add_argument('--worker-policy')
    args=p.parse_args()
    if args.worker_policy is not None:
        run_worker(args.config,args.out,args.worker_policy)
    else:
        if not 1<=args.jobs<=3:
            raise ValueError('Use 1 to 3 processes')
        run(args.config,args.out,args.jobs)

if __name__=='__main__':
    main()
