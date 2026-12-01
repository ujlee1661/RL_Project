import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import subprocess
from pathlib import Path
import time
import numpy as np
from scipy.stats import t as student_t
from .data import path_bank
from .env import TradingEnv
from .dp import BayesDP


def load_config(path):
    c = json.loads(Path(path).read_text())
    if c['ppo']['gamma'] != 1.:
        raise ValueError('Research objective requires gamma=1')
    if len(set(c['split_seeds'].values())) != 3:
        raise ValueError('Train/validation/test seeds must differ')
    if not c['seeds'] or len(set(c['seeds'])) != len(c['seeds']) or any(s < 0 for s in c['seeds']):
        raise ValueError('Training seeds must be distinct nonnegative integers')
    if c['total_timesteps'] < 1 or c['n_envs'] < 1 or min(c['episodes'].values()) < 2:
        raise ValueError('Invalid budget or evaluation count')
    rollout = c['n_envs']*c['ppo']['n_steps']
    if rollout % c['ppo']['batch_size']:
        raise ValueError('Batch size must divide rollout size')
    for spec in c['policies'].values():
        make_env(c, c['costs'][0], spec)
    return c


def make_env(c, cost, spec, fixed_sigma=None, multiplier=1.):
    return TradingEnv(**spec, horizon=c['horizon'], tau=c['tau'],
                      sigma_ratios=c['sigma_ratios'], cost=cost, calibration=c['calibration'],
                      fixed_sigma=fixed_sigma, sigma_input_multiplier=multiplier)


def run_name(policy, cost, seed, sigma_index=None):
    suffix = '' if sigma_index is None else f'_sigma{sigma_index}'
    return f'{policy}_c{cost:g}_seed{seed}{suffix}'


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metadata(c):
    source_hash = hashlib.sha256()
    for file in sorted(Path(__file__).parent.glob('*.py')):
        source_hash.update(file.name.encode())
        source_hash.update(file.read_bytes())
    try:
        git = subprocess.check_output(['git', 'rev-parse', 'HEAD'], stderr=subprocess.DEVNULL, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        git = None
    return {'config': c, 'source_sha256': source_hash.hexdigest(), 'git_commit': git,
            'python': platform.python_version(), 'platform': platform.platform(),
            'packages': {p: importlib.metadata.version(p) for p in
                         ('numpy', 'scipy', 'torch', 'gymnasium', 'stable-baselines3')}}


def train(c, out, specialist=False):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    torch.set_num_threads(c.get('torch_threads', 1))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out/'manifest.json'
    payload = metadata(c)
    if manifest.exists() and json.loads(manifest.read_text()) != payload:
        raise ValueError('Output contains a different configuration/source/runtime; use a new directory')
    manifest.write_text(json.dumps(payload, indent=2))
    records = []
    specs = {'specialist': {'mode': 'none'}} if specialist else c['policies']
    for cost in c['costs']:
        for policy, spec in specs.items():
            for si in (range(len(c['sigma_ratios'])) if specialist else [None]):
                sigma = None if si is None else c['sigma_ratios'][si]*c['tau']
                for seed in c['seeds']:
                    name = run_name(policy, cost, seed, si)
                    target = out/'models'/f'{name}.zip'
                    if target.exists():
                        print(f'Skip existing {name}', flush=True)
                        continue
                    env = DummyVecEnv([lambda: make_env(c, cost, spec, sigma) for _ in range(c['n_envs'])])
                    model = PPO('MlpPolicy', env, seed=seed, device='cpu',
                                policy_kwargs={'net_arch': {'pi': c['network'], 'vf': c['network']}},
                                **c['ppo'], verbose=0)
                    # PPO's seed controls weights/actions; independent seeds control market data.
                    market_seed = int(np.random.SeedSequence([c['split_seeds']['train'], seed]).generate_state(1)[0])
                    env.seed(market_seed)
                    start = time.perf_counter()
                    model.learn(total_timesteps=c['total_timesteps'])
                    elapsed = time.perf_counter()-start
                    target.parent.mkdir(parents=True, exist_ok=True)
                    model.save(target)
                    record = {'run': name, 'seconds': elapsed, 'actual_timesteps': model.num_timesteps,
                              'steps_per_second': model.num_timesteps/elapsed}
                    records.append(record)
                    (target.parent/f'{name}.json').write_text(json.dumps(record, indent=2))
                    print(json.dumps(record), flush=True)
                    env.close()
    return records


def rollout(env, path, model=None, dp=None):
    obs, _ = env.reset(options={'path': path})
    profit, trades, volume = 0., 0, 0
    estimates = []
    for _ in range(env.horizon):
        if env.mode in ('error_rms', 'signal_rms'):
            estimates.append(env.sigma_hat())
        action = dp.action(path.signals[env.t], env.q, env.t) if dp else int(model.predict(obs, deterministic=True)[0])
        obs, reward, done, truncated, info = env.step(action)
        profit += reward
        trades += info['trades']
        volume += info['volume']
    assert done and not truncated
    bias = float(np.mean(np.array(estimates)-path.sigma)) if estimates else None
    mse = float(np.mean((np.array(estimates)-path.sigma)**2)) if estimates else None
    return profit, trades, volume, bias, mse


def evaluate(c, out, split='validation', specialist=False, sensitivity=False):
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(c.get('torch_threads', 1))
    out = Path(out)
    if json.loads((out/'manifest.json').read_text()) != metadata(c):
        raise ValueError('Configuration/source/runtime differs from training manifest')
    label = f'{split}' + ('_sensitivity' if sensitivity else '')
    target = out/label
    if target.exists():
        raise FileExistsError(f'{target} exists; preserve results or choose a new run directory')
    target.mkdir()
    rows, banks = [], []
    specs = {'specialist': {'mode': 'none'}} if specialist else c['policies']
    if sensitivity:
        if specialist or 'oracle' not in specs:
            raise ValueError('Sensitivity requires an oracle policy')
        specs = {'oracle': specs['oracle']}
    for si, ratio in enumerate(c['sigma_ratios']):
        bank = path_bank(c, split, si)
        bank_hash = hashlib.sha256(''.join(p.fingerprint() for p in bank).encode()).hexdigest()
        banks.append({'sigma_ratio': ratio, 'sha256': bank_hash, 'episodes': len(bank)})
        for cost in c['costs']:
            dp = BayesDP(ratio*c['tau'], cost, c['horizon'], c['tau'])
            bayes_env = make_env(c, cost, {'mode': 'none'})
            bayes = [rollout(bayes_env, p, dp=dp) for p in bank]
            for policy, spec in specs.items():
                for seed in c['seeds']:
                    model = PPO.load(out/'models'/run_name(policy, cost, seed, si if specialist else None), device='cpu')
                    for delta in (c['sensitivity_deltas'] if sensitivity else [0.]):
                        env = make_env(c, cost, spec, multiplier=1+delta)
                        for episode, path in enumerate(bank):
                            profit, trades, volume, bias, mse = rollout(env, path, model=model)
                            rows.append({'policy': policy, 'cost': cost, 'sigma_ratio': ratio,
                                         'seed': seed, 'delta': delta, 'episode': episode,
                                         'path_hash': path.fingerprint(), 'profit': profit,
                                         'bayes_profit': bayes[episode][0], 'regret': bayes[episode][0]-profit,
                                         'trades': trades, 'volume': volume,
                                         'bayes_trades': bayes[episode][1], 'bayes_volume': bayes[episode][2],
                                         'dp_expected_profit': dp.expected_profit,
                                         'estimate_bias': bias, 'estimate_mse': mse,
                                         'input_out_of_range': bool(sensitivity and not min(c['sigma_ratios']) <= ratio*(1+delta) <= max(c['sigma_ratios']))})
                        env.close()
            bayes_env.close()
            print(f'Evaluated {split}: sigma/tau={ratio}, cost={cost}', flush=True)
    write_csv(target/'episodes.csv', rows)
    (target/'path_banks.json').write_text(json.dumps(banks, indent=2))
    summarize(rows, target, specialist=specialist)
    return target


def interval(values):
    values = np.array(values, dtype=float)
    mean = float(values.mean())
    if len(values) < 2:
        return mean, None, None
    half = float(student_t.ppf(.975, len(values)-1)*values.std(ddof=1)/math.sqrt(len(values)))
    return mean, mean-half, mean+half


def summarize(rows, target, specialist=False):
    from collections import defaultdict
    groups = defaultdict(list)
    for r in rows:
        groups[(r['policy'], r['cost'], r['sigma_ratio'], r['delta'], r['seed'])].append(r)
    seeds = []
    for (policy, cost, sigma, delta, seed), rs in groups.items():
        row = dict(policy=policy, cost=cost, sigma_ratio=sigma, delta=delta, seed=seed)
        for metric in ('profit', 'bayes_profit', 'regret', 'trades', 'volume', 'bayes_trades', 'bayes_volume'):
            row[metric] = float(np.mean([r[metric] for r in rs]))
        b = rs[0]['dp_expected_profit']
        row['dp_expected_profit'] = b
        row['normalized_score'] = row['profit']/row['bayes_profit'] if b >= 1 and row['bayes_profit'] > 0 else None
        row['regret_episode_se'] = float(np.std([r['regret'] for r in rs], ddof=1)/np.sqrt(len(rs)))
        row['estimate_bias'] = float(np.mean([r['estimate_bias'] for r in rs])) if rs[0]['estimate_bias'] is not None else None
        row['estimate_rmse'] = float(np.sqrt(np.mean([r['estimate_mse'] for r in rs]))) if rs[0]['estimate_mse'] is not None else None
        if specialist:
            threshold = max(.5, .1*b)
            row['pilot_threshold'] = threshold if b >= 1 else None
            row['pilot_status'] = ('low_profit_review' if b < 1 else
                                   'pass' if row['regret']+1.96*row['regret_episode_se'] <= threshold else
                                   'fail' if row['regret']-1.96*row['regret_episode_se'] > threshold else 'uncertain')
        seeds.append(row)
    write_csv(target/'seed_means.csv', seeds)
    grouped = defaultdict(list)
    for r in seeds:
        grouped[(r['policy'], r['cost'], r['sigma_ratio'], r['delta'])].append(r)
    summary = []
    for (policy, cost, sigma, delta), rs in grouped.items():
        for metric in ('profit', 'regret', 'trades', 'volume', 'normalized_score', 'estimate_bias', 'estimate_rmse'):
            vals = [r[metric] for r in rs if r[metric] is not None]
            if vals:
                mean, lo, hi = interval(vals)
                summary.append(dict(policy=policy, cost=cost, sigma_ratio=sigma, delta=delta,
                                    metric=metric, seeds=len(vals), mean=mean, ci_low=lo, ci_high=hi))
    write_csv(target/'summary.csv', summary)
    lookup = {(r['policy'], r['cost'], r['sigma_ratio'], r['delta'], r['seed']): r for r in seeds}
    paired = defaultdict(list)
    for r in seeds:
        base = lookup.get(('baseline', r['cost'], r['sigma_ratio'], 0., r['seed']))
        if base and r['policy'] != 'baseline':
            paired[(r['policy']+'-baseline', r['cost'], r['sigma_ratio'], r['delta'])].append(r['profit']-base['profit'])
        ref = lookup.get(('oracle', r['cost'], r['sigma_ratio'], 0., r['seed']))
        if ref and r['policy'] == 'oracle' and r['delta'] != 0:
            paired[('oracle_delta-minus-zero', r['cost'], r['sigma_ratio'], r['delta'])].append(r['profit']-ref['profit'])
    comparisons = []
    for (comparison, cost, sigma, delta), vals in paired.items():
        mean, lo, hi = interval(vals)
        comparisons.append(dict(comparison=comparison, cost=cost, sigma_ratio=sigma, delta=delta,
                                seeds=len(vals), mean=mean, ci_low=lo, ci_high=hi))
    write_csv(target/'paired.csv', comparisons)
    # Equal weights across sigma cells; seed remains the independent unit.
    overall = defaultdict(list)
    for r in seeds:
        overall[(r['policy'], r['cost'], r['delta'], r['seed'])].append(r['profit'])
    agg = defaultdict(list)
    for (policy, cost, delta, seed), vals in overall.items():
        agg[(policy, cost, delta)].append(float(np.mean(vals)))
    overall_rows = []
    for (policy, cost, delta), vals in agg.items():
        mean, lo, hi = interval(vals)
        overall_rows.append(dict(policy=policy, cost=cost, delta=delta, seeds=len(vals),
                                 mean_profit=mean, ci_low=lo, ci_high=hi))
    write_csv(target/'overall.csv', overall_rows)
