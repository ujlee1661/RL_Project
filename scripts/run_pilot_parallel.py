"""Run unchanged Specialist PPO training in cost-separated local processes.

Batched inference speeds evaluation; rewards and observations still use TradingEnv.
Each worker's manifest is retained, and the combined manifest is verified against it.
"""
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
from rl_trading.cli import check_dp


def batched_rollouts(c, cost, spec, bank, model):
    """Run independent episodes with one batched deterministic predict per turn."""
    envs = [make_env(c, cost, spec) for _ in bank]
    obs = np.stack([env.reset(options={'path': p})[0] for env, p in zip(envs, bank)])
    n = len(bank)
    profits, trades, volumes = np.zeros(n), np.zeros(n, dtype=int), np.zeros(n, dtype=int)
    bias, mse = np.zeros(n), np.zeros(n)
    estimated = spec['mode'] in ('error_rms', 'signal_rms')
    for t in range(c['horizon']):
        if estimated:
            errors = np.array([env.sigma_hat()-p.sigma for env, p in zip(envs, bank)])
            bias += errors
            mse += errors**2
        actions, _ = model.predict(obs, deterministic=True)
        next_obs = []
        for j, (env, action) in enumerate(zip(envs, actions)):
            ob, reward, done, truncated, info = env.step(int(action))
            assert done == (t == c['horizon']-1) and not truncated
            profits[j] += reward
            trades[j] += info['trades']
            volumes[j] += info['volume']
            next_obs.append(ob)
        obs = np.stack(next_obs)
    for env in envs:
        env.close()
    return [(float(profits[j]), int(trades[j]), int(volumes[j]),
             float(bias[j]/c['horizon']) if estimated else None,
             float(mse[j]/c['horizon']) if estimated else None) for j in range(n)]


def evaluate_batched(c, out):
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(c.get('torch_threads', 1))
    if json.loads((out/'manifest.json').read_text()) != metadata(c):
        raise ValueError('Combined configuration/source/runtime mismatch')
    target = out/'validation'
    if target.exists():
        raise FileExistsError(target)
    target.mkdir()
    rows, banks = [], []
    max_probe_error = 0.
    for si, ratio in enumerate(c['sigma_ratios']):
        bank = path_bank(c, 'validation', si)
        bank_hash = hashlib.sha256(''.join(p.fingerprint() for p in bank).encode()).hexdigest()
        banks.append(dict(sigma_ratio=ratio, sha256=bank_hash, episodes=len(bank)))
        for cost in c['costs']:
            dp = BayesDP(ratio*c['tau'], cost, c['horizon'], c['tau'])
            env = make_env(c, cost, {'mode':'none'})
            bayes = [rollout(env, p, dp=dp) for p in bank]
            for seed in c['seeds']:
                model = PPO.load(out/'models'/run_name('specialist', cost, seed, si), device='cpu')
                values = batched_rollouts(c, cost, {'mode':'none'}, bank, model)
                # Check the new evaluation path against original single-episode inference
                # for every trained checkpoint, before accepting this evaluation output.
                for j in range(min(10, len(bank))):
                    reference = rollout(env, bank[j], model=model)
                    error = max(abs(values[j][k]-reference[k]) for k in range(3))
                    max_probe_error = max(max_probe_error, error)
                    if error > 1e-8:
                        raise AssertionError(f'Batched vs original evaluation differs: {cost}, {ratio}, {seed}, {j}')
                for episode, (path, result) in enumerate(zip(bank, values)):
                    profit, trades, volume, bias, mse = result
                    rows.append(dict(policy='specialist', cost=cost, sigma_ratio=ratio,
                                     seed=seed, delta=0., episode=episode,
                                     path_hash=path.fingerprint(), profit=profit,
                                     bayes_profit=bayes[episode][0], regret=bayes[episode][0]-profit,
                                     trades=trades, volume=volume,
                                     bayes_trades=bayes[episode][1], bayes_volume=bayes[episode][2],
                                     dp_expected_profit=dp.expected_profit, estimate_bias=bias,
                                     estimate_mse=mse, input_out_of_range=False))
            env.close()
            print(f'Evaluated validation: sigma/tau={ratio}, cost={cost}', flush=True)
    write_csv(target/'episodes.csv', rows)
    (target/'path_banks.json').write_text(json.dumps(banks, indent=2))
    (target/'batch_equivalence.json').write_text(json.dumps(dict(
        checkpoints_checked=len(c['costs'])*len(c['sigma_ratios'])*len(c['seeds']),
        reference_episodes_per_checkpoint=min(10, len(bank)),
        max_absolute_difference=max_probe_error), indent=2))
    summarize(rows, target, specialist=True)


def run_worker(config_path, out, cost):
    c = load_config(config_path)
    if cost not in c['costs']:
        raise ValueError('Worker cost not in original config')
    c['costs'] = [cost]
    train(c, out, specialist=True)


def run(config_path, out, jobs):
    out = Path(out)
    if out.exists():
        raise FileExistsError(f'Use a fresh output directory: {out}')
    out.mkdir(parents=True)
    started = time.time()
    c = load_config(config_path)
    expected_manifest = metadata(c)
    (out/'config.json').write_text(json.dumps(c, indent=2)+'\n')
    # Preserve an executable runner snapshot as well as its hash.
    shutil.copyfile(__file__, out/'runner_snapshot.py')
    provenance = dict(runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      jobs=jobs, started_unix=started, status='running',
                      training='fresh initialization, same seeds; cost-separated processes',
                      evaluation='TradingEnv steps with batched deterministic inference')
    (out/'orchestration.json').write_text(json.dumps(provenance, indent=2))
    check_dp(c, out)
    worker_root = out/'workers'
    worker_root.mkdir()
    def spawn(cost):
        worker = worker_root/f'cost{cost:g}'
        log = worker_root/f'cost{cost:g}.log'
        command = [sys.executable, str(Path(__file__).resolve()), '--config', str(Path(config_path).resolve()),
                   '--out', str(worker.resolve()), '--worker-cost', str(cost)]
        with log.open('w') as f:
            subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, check=True,
                           env=dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1'))
        return cost, worker
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(spawn, cost) for cost in c['costs']]
        for future in as_completed(futures):
            cost, worker = future.result()
            expected = dict(c, costs=[cost])
            if json.loads((worker/'manifest.json').read_text()) != metadata(expected):
                raise ValueError('Worker configuration/source/runtime mismatch')
            print(f'Completed training cost={cost:g}', flush=True)
    if metadata(c) != expected_manifest:
        raise ValueError('Source/runtime changed during training')
    (out/'models').mkdir()
    for cost in c['costs']:
        worker = worker_root/f'cost{cost:g}'
        for si in range(len(c['sigma_ratios'])):
            for seed in c['seeds']:
                for suffix in ('.zip', '.json'):
                    name = run_name('specialist', cost, seed, si)+suffix
                    shutil.copyfile(worker/'models'/name, out/'models'/name)
    (out/'manifest.json').write_text(json.dumps(expected_manifest, indent=2))
    evaluate_batched(c, out)
    provenance.update(status='completed', finished_unix=time.time(), wall_minutes=(time.time()-started)/60)
    (out/'orchestration.json').write_text(json.dumps(provenance, indent=2))
    print(json.dumps(provenance, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--jobs', type=int, default=3)
    parser.add_argument('--worker-cost', type=float)
    args = parser.parse_args()
    if args.worker_cost is not None:
        run_worker(args.config, args.out, args.worker_cost)
    else:
        if not 1 <= args.jobs <= 3:
            raise ValueError('Use between 1 and 3 worker processes')
        run(args.config, args.out, args.jobs)

if __name__ == '__main__':
    main()
