"""Run the semi-synthetic evaluation (docs/semisynthetic/SIMULATION_PLAN.md).

  python scripts/run_semisynthetic.py fetch
  python scripts/run_semisynthetic.py run --stage s1 --out results/semisynthetic_v1 [--smoke]
  python scripts/run_semisynthetic.py run --stage s2 --out results/semisynthetic_v1

Frozen PPO models from the main run are only read. No retraining, no model or setting selection.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from semisynthetic import (ROOT, BayesDP, ScheduleDP, ScheduledSigmaEnv, bank_from_paths, buy_and_hold,
                           describe, dp_simulate, fetch_prices, json_dump, load_prices, make_bank,
                           model_actor, normalize, sequential_rollout, sha256_file, simulate, window_starts)
from rl_trading.data import path_bank
from rl_trading.experiment import load_config, make_env, rollout, run_name

METRICS = ('profit', 'trades', 'volume', 'estimate_bias', 'estimate_mse')
TOL = 1e-8


def load_semi(path, smoke=False):
    c = json.loads(Path(path).read_text())
    c['asset_ids'] = {name: i for i, name in enumerate(c['assets'])}  # fixed seed keys, smoke or not
    if smoke:
        sm = c['smoke']
        c['assets'] = {k: c['assets'][k] for k in sm['assets']}
        for key in ('noise_draws', 'window_stride', 'probe_paths_per_cell'):
            c[key] = sm[key]
    return c


def git_commit():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def load_series(semi):
    series, info = {}, {}
    for name, a in semi['assets'].items():
        raw = ROOT/semi['raw_dir']/f'{name}.csv'
        if not raw.exists():
            raise FileNotFoundError(f'{raw} missing; run the fetch command first')
        dates, closes, dropped = load_prices(raw, a['max_abs_daily_log_return'])
        s = normalize(dates, closes, semi['ewma_lambda'], semi['burn_in'])
        series[name] = s
        info[name] = dict(ticker=a['ticker'], raw_csv=str(raw.relative_to(ROOT)), raw_sha256=sha256_file(raw),
                          price_rows=int(len(dates)), dropped_rows=[list(d) for d in dropped],
                          normalized=describe(s))
    return series, info


def load_models(c, main_run):
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(c.get('torch_threads', 1))
    models, hashes = {}, {}
    for cost in c['costs']:
        for policy in c['policies']:
            for seed in c['seeds']:
                f = main_run/'models'/f'{run_name(policy, cost, seed)}.zip'
                models[(cost, policy, seed)] = PPO.load(f, device='cpu')
                hashes[f.name] = sha256_file(f)
    return models, hashes


def manifest(semi, c, main_run, data_info, model_hashes, stage, smoke):
    main_manifest = json.loads((main_run/'manifest.json').read_text())
    if main_manifest['config'] != c:
        raise ValueError('Main config differs from the config the models were trained with')
    scripts = ['scripts/semisynthetic.py', 'scripts/run_semisynthetic.py']
    return dict(stage=stage, smoke=smoke, semisynthetic_config=semi, main_config=c,
                main_run=str(main_run.relative_to(ROOT)), main_git_commit=main_manifest.get('git_commit'),
                model_sha256=model_hashes, data=data_info,
                script_sha256={s: sha256_file(ROOT/s) for s in scripts}, git_commit=git_commit(),
                python=platform.python_version(), platform=platform.platform(),
                packages={p: importlib.metadata.version(p) for p in
                          ('numpy', 'scipy', 'torch', 'gymnasium', 'stable-baselines3', 'yfinance', 'pandas')})


def compare(batched, j, ref):
    worst = 0.
    for m in METRICS:
        a = None if m not in batched else batched[m][j]
        b = ref[m] if isinstance(ref, dict) else ref[METRICS.index(m)]
        if a is None or b is None:
            assert a is None and b is None, m
            continue
        worst = max(worst, abs(float(a)-float(b)))
    return worst


def per_row_actor(model):
    """Single-observation predictions, exactly what the sequential evaluator does."""
    def act(obs, t):
        return np.array([int(model.predict(o, deterministic=True)[0]) for o in obs])
    return act


def evaluate_model(bank, cells, spec, cost, model, c, probe, reference, log):
    """Batched run; each cell (slice of the bank) is probed against the sequential evaluator.

    A cell with any mismatch is re-run with single-row predictions (sequential-equivalent).
    """
    H, C = c['horizon'], c['calibration']
    out = simulate(bank, spec, cost, H, C, model_actor(model), record=True)
    for label, rows in cells:
        worst = max(compare(out, j, reference(j)) for j in rows[:probe])
        log['probes'] += min(probe, len(rows))
        log['max_abs_difference'] = max(log['max_abs_difference'], worst)
        if worst > TOL:
            sub = subset(bank, rows)
            redo = simulate(sub, spec, cost, H, C, per_row_actor(model), record=True)
            for k, v in redo.items():
                out[k][rows] = v
            log['sequential_fallback_cells'].append(label)
    return out


def subset(bank, rows):
    from dataclasses import fields, replace
    return replace(bank, **{f.name: (getattr(bank, f.name)[rows] if getattr(bank, f.name) is not None else None)
                            for f in fields(bank)})


def concat(banks):
    from dataclasses import fields
    from semisynthetic import Bank
    return Bank(**{f.name: (np.concatenate([getattr(b, f.name) for b in banks])
                            if getattr(banks[0], f.name) is not None else None) for f in fields(Bank)})


def exposure(positions):
    return np.abs(positions).mean(axis=1)


# --------------------------------------------------------------------------- synthetic reproduction

def reproduce_main_test(c, models, main_run, target, probe):
    """Plan check 3: batched simulator on the main test paths must reproduce the stored test results."""
    stored = {}
    with (main_run/'test'/'episodes.csv').open() as f:
        for r in csv.DictReader(f):
            stored[(r['policy'], float(r['cost']), float(r['sigma_ratio']), int(r['seed']), int(r['episode']))] = r
    banks = [bank_from_paths(path_bank(c, 'test', si), c['calibration']) for si in range(len(c['sigma_ratios']))]
    n = c['episodes']['test']
    bank = concat(banks)
    cells = [(dict(sigma_ratio=s), np.arange(i*n, (i+1)*n)) for i, s in enumerate(c['sigma_ratios'])]
    log = dict(probes=0, max_abs_difference=0., sequential_fallback_cells=[])
    checked, mismatched, worst = 0, [], 0.
    for (cost, policy, seed), model in models.items():
        spec = c['policies'][policy]
        env = make_env(c, cost, spec)
        out =evaluate_model(bank, [(dict(cell, policy=policy, cost=cost, seed=seed), rows) for cell, rows in cells],
                             spec, cost, model, c, probe,
                             lambda j: rollout(env, _test_path(c, j, n), model=model), log)
        env.close()
        for j in range(len(bank.x)):
            sigma = c['sigma_ratios'][j//n]
            r = stored[(policy, cost, sigma, seed, j % n)]
            diff = max(abs(out['profit'][j]-float(r['profit'])), abs(out['trades'][j]-int(r['trades'])),
                       abs(out['volume'][j]-int(r['volume'])))
            if r['estimate_mse']:
                diff = max(diff, abs(out['estimate_mse'][j]-float(r['estimate_mse'])))
            worst = max(worst, diff)
            checked += 1
            if diff > TOL:
                mismatched.append(dict(policy=policy, cost=cost, seed=seed, sigma_ratio=sigma, episode=j % n,
                                       batched_profit=float(out['profit'][j]), stored_profit=float(r['profit'])))
    result = dict(episodes_checked=checked, mismatched_episodes=len(mismatched), max_abs_difference=worst,
                  mismatches=mismatched[:50], probe_log=log)
    json_dump(target/'synthetic_reproduction.json', result)
    print(f'Synthetic reproduction: {checked} episodes, {len(mismatched)} mismatched, max diff {worst:.3g}', flush=True)
    return result


_TEST_CACHE = {}


def _test_path(c, j, n):
    si = j//n
    if si not in _TEST_CACHE:
        _TEST_CACHE[si] = path_bank(c, 'test', si)
    return _TEST_CACHE[si][j % n]


# --------------------------------------------------------------------------- stages

def window_table(series, starts, C, H, subperiods):
    rows = []
    for w, s in enumerate(starts):
        hd = series.dates[s+C:s+C+H]
        xh = series.x[s+C:s+C+H]
        z = (xh-xh.mean())/xh.std()
        mid = hd[H//2]
        label = next((k for k, (a, b) in subperiods.items() if a <= mid <= b), 'other')
        rows.append(dict(window=w, start_index=int(s), calibration_start=str(series.dates[s]),
                         horizon_start=str(hd[0]), horizon_end=str(hd[-1]), horizon_mid=str(mid),
                         subperiod=label, timeline=bool(s % H == 0),
                         mean_scale=float(series.scale[s+C:s+C+H].mean()),
                         horizon_x_sum=float(xh.sum()), horizon_excess_kurtosis=float(np.mean(z**4)-3)))
    return rows


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def stage_s1(semi, c, series, models, target):
    C, H, K = c['calibration'], c['horizon'], semi['noise_draws']
    sigmas, costs, policies, seeds = c['sigma_ratios'], c['costs'], list(c['policies']), c['seeds']
    log = dict(probes=0, max_abs_difference=0., sequential_fallback_cells=[])
    dp_checks = 0
    for asset, s in series.items():
        aid = semi['asset_ids'][asset]
        starts = window_starts(len(s.x), C+H, semi['window_stride'])
        nw = len(starts)
        windows = window_table(s, starts, C, H, semi['subperiods'])
        write_rows(target/f'{asset}_windows.csv', windows)
        tl = np.array([w['timeline'] for w in windows])
        banks = [make_bank(s, starts, C, H, sig, [sig]*H, K, [semi['noise_seed'], aid, si])
                 for si, sig in enumerate(sigmas)]
        n = nw*K
        bank = concat(banks)
        shape = (len(sigmas), len(costs), len(policies), len(seeds), nw, K)
        res = {m: np.full(shape, np.nan) for m in METRICS+('real_profit', 'exposure')}
        ref_shape = (len(sigmas), len(costs), nw, K)
        refs = {f'{r}_{m}': np.zeros(ref_shape) for r in ('bayes', 'buyhold')
                for m in ('profit', 'real_profit', 'trades', 'exposure')}
        tl_shape = (len(sigmas), len(costs), len(policies), len(seeds), int(tl.sum()), H)
        timeline = np.zeros(tl_shape, dtype=np.float32)
        tl_refs = {r: np.zeros((len(sigmas), len(costs), int(tl.sum()), H), dtype=np.float32)
                   for r in ('bayes', 'buyhold')}

        def fold(values):  # (len(sigmas)*n,) -> (sigma, window, draw)
            return np.asarray(values, dtype=float).reshape(len(sigmas), nw, K)

        def timeline_mean(rewards):  # mean over noise draws of the timeline windows
            return rewards.reshape(len(sigmas), nw, K, H)[:, tl].mean(axis=2)

        for ci, cost in enumerate(costs):
            for si, sig in enumerate(sigmas):
                rows = slice(si*n, (si+1)*n)
                dp = BayesDP(sig, cost, H, c['tau'])
                b = dp_simulate(banks[si], dp, cost, H, C, record=True)
                env = make_env(c, cost, {'mode': 'none'})
                for j in range(min(semi['probe_paths_per_cell'], n)):
                    ref = rollout(env, banks[si].market_path(j, C), dp=dp)
                    assert compare(b, j, ref) == 0., 'Batched Bayes DP differs from BayesDP.action'
                    dp_checks += 1
                env.close()
                bh = buy_and_hold(banks[si], cost, H, C, record=True)
                for name, out in (('bayes', b), ('buyhold', bh)):
                    refs[f'{name}_profit'][si, ci] = out['profit'].reshape(nw, K)
                    refs[f'{name}_real_profit'][si, ci] = (out['rewards']*banks[si].scale).sum(1).reshape(nw, K)
                    refs[f'{name}_trades'][si, ci] = out['trades'].reshape(nw, K)
                    refs[f'{name}_exposure'][si, ci] = exposure(out['positions']).reshape(nw, K)
                    tl_refs[name][si, ci] = out['rewards'].reshape(nw, K, H)[tl].mean(axis=1)
            for pi, policy in enumerate(policies):
                spec = c['policies'][policy]
                for ki, seed in enumerate(seeds):
                    model = models[(cost, policy, seed)]
                    env = make_env(c, cost, spec)
                    cells = [(dict(asset=asset, sigma_ratio=sig, cost=cost, policy=policy, seed=seed),
                              np.arange(si*n, (si+1)*n)) for si, sig in enumerate(sigmas)]
                    out = evaluate_model(bank, cells, spec, cost, model, c, semi['probe_paths_per_cell'],
                                         lambda j: rollout(env, bank.market_path(j, C), model=model), log)
                    env.close()
                    for m in METRICS:
                        if m in out:
                            res[m][:, ci, pi, ki] = fold(out[m])
                    res['real_profit'][:, ci, pi, ki] = fold((out['rewards']*bank.scale).sum(1))
                    res['exposure'][:, ci, pi, ki] = fold(exposure(out['positions']))
                    timeline[:, ci, pi, ki] = timeline_mean(out['rewards'])
                print(f'S1 {asset}: cost={cost:g} policy={policy} done', flush=True)
        tl_scale = s.scale[starts[tl][:, None]+C+np.arange(H)]
        tl_x = s.x[starts[tl][:, None]+C+np.arange(H)]
        tl_r = s.returns[starts[tl][:, None]+C+np.arange(H)]
        np.savez_compressed(target/f'{asset}.npz', **res, **refs, timeline=timeline,
                            timeline_bayes=tl_refs['bayes'], timeline_buyhold=tl_refs['buyhold'],
                            timeline_scale=tl_scale, timeline_x=tl_x, timeline_returns=tl_r,
                            timeline_dates=np.array([s.dates[st+C:st+C+H] for st in starts[tl]]),
                            bank_sha256=np.array([b.fingerprint() for b in banks]))
    meta = dict(stage='s1', axes=['sigma_ratio', 'cost', 'policy', 'seed', 'window', 'draw'],
                sigma_ratios=sigmas, costs=costs, policies=policies, seeds=seeds,
                noise_draws=K, window_stride=semi['window_stride'], assets=list(series),
                batch_equivalence=log, bayes_dp_exact_checks=dp_checks)
    json_dump(target/'meta.json', meta)
    return meta


def stage_s2(semi, c, series, models, target):
    C, H, K = c['calibration'], c['horizon'], semi['noise_draws']
    costs, policies, seeds = c['costs'], list(c['policies']), c['seeds']
    scenarios, switch = semi['s2']['scenarios'], semi['s2']['switch_step']
    log = dict(probes=0, max_abs_difference=0., sequential_fallback_cells=[])
    dp_checks = 0
    for asset, s in series.items():
        aid = semi['asset_ids'][asset]
        starts = window_starts(len(s.x), C+H, semi['window_stride'])
        n = len(starts)*K
        sched = [np.array([a]*switch+[b]*(H-switch)) for a, b in scenarios]
        banks = [make_bank(s, starts, C, H, a, sched[i], K, [semi['noise_seed'], aid, 100+i])
                 for i, (a, b) in enumerate(scenarios)]
        shape = (len(scenarios), len(costs), len(policies), len(seeds))
        step_reward = np.zeros(shape+(H,))
        step_exposure = np.zeros(shape+(H,))
        step_trades = np.zeros(shape+(H,))
        episode = {k: np.zeros(shape+(n,), dtype=np.float32) for k in ('profit', 'pre', 'post', 'post20')}
        ref_step = np.zeros((len(scenarios), len(costs), H))
        ref_episode = {k: np.zeros((len(scenarios), len(costs), n), dtype=np.float32)
                       for k in ('profit', 'pre', 'post', 'post20')}
        sigma_hat = {}
        for i, (a, b) in enumerate(scenarios):
            bank = banks[i]
            for ci, cost in enumerate(costs):
                dp = ScheduleDP(sched[i], cost, c['tau'])
                out = dp_simulate(bank, dp, cost, H, C, record=True)
                env = ScheduledSigmaEnv(schedule=sched[i], mode='none', horizon=H, tau=c['tau'],
                                        sigma_ratios=c['sigma_ratios'], cost=cost, calibration=C)
                for j in range(min(semi['probe_paths_per_cell'], n)):
                    ref = sequential_rollout(env, bank.market_path(j, C), sched[i], dp=dp)
                    assert compare(out, j, ref) == 0., 'Batched schedule DP differs from sequential'
                    dp_checks += 1
                env.close()
                ref_step[i, ci] = out['rewards'].mean(0)
                for k, v in split_profit(out['rewards'], switch).items():
                    ref_episode[k][i, ci] = v
                for pi, policy in enumerate(policies):
                    spec = c['policies'][policy]
                    for ki, seed in enumerate(seeds):
                        model = models[(cost, policy, seed)]
                        env = ScheduledSigmaEnv(schedule=sched[i], horizon=H, tau=c['tau'], cost=cost,
                                                calibration=C, sigma_ratios=c['sigma_ratios'], **spec)
                        out = evaluate_model(bank, [(dict(asset=asset, scenario=[a, b], cost=cost, policy=policy,
                                                          seed=seed), np.arange(n))],
                                             spec, cost, model, c, semi['probe_paths_per_cell'],
                                             lambda j: sequential_rollout(env, bank.market_path(j, C), sched[i],
                                                                          model=model), log)
                        env.close()
                        step_reward[i, ci, pi, ki] = out['rewards'].mean(0)
                        step_exposure[i, ci, pi, ki] = np.abs(out['positions']).mean(0)
                        moves = np.diff(np.concatenate([np.zeros((n, 1)), out['positions']], axis=1), axis=1) != 0
                        step_trades[i, ci, pi, ki] = moves.mean(0)
                        for k, v in split_profit(out['rewards'], switch).items():
                            episode[k][i, ci, pi, ki] = v
                        if 'sigma_hat' in out and (i, policy) not in sigma_hat:
                            sigma_hat[(i, policy)] = out['sigma_hat'].mean(0)
                    print(f'S2 {asset}: scenario={a}->{b} cost={cost:g} policy={policy} done', flush=True)
        est = [p for p in policies if c['policies'][p]['mode'] == 'error_rms']
        np.savez_compressed(target/f'{asset}.npz', step_reward=step_reward, step_exposure=step_exposure,
                            step_trades=step_trades, ref_step=ref_step,
                            sigma_hat=np.array([[sigma_hat[(i, p)] for p in est] for i in range(len(scenarios))]),
                            **{f'episode_{k}': v for k, v in episode.items()},
                            **{f'bayes_{k}': v for k, v in ref_episode.items()},
                            bank_sha256=np.array([b.fingerprint() for b in banks]))
    meta = dict(stage='s2', axes=['scenario', 'cost', 'policy', 'seed', 'step|episode'],
                scenarios=scenarios, switch_step=switch, costs=costs, policies=policies, seeds=seeds,
                estimated_policies=[p for p in policies if c['policies'][p]['mode'] == 'error_rms'],
                noise_draws=K, window_stride=semi['window_stride'], assets=list(series),
                batch_equivalence=log, schedule_dp_exact_checks=dp_checks)
    json_dump(target/'meta.json', meta)
    return meta


def split_profit(rewards, switch):
    return dict(profit=rewards.sum(1), pre=rewards[:, :switch].sum(1), post=rewards[:, switch:].sum(1),
                post20=rewards[:, switch:switch+20].sum(1))


# --------------------------------------------------------------------------- CLI

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='command', required=True)
    f = sub.add_parser('fetch')
    f.add_argument('--config', default='configs/semisynthetic.json')
    f.add_argument('--force', action='store_true')
    r = sub.add_parser('run')
    r.add_argument('--config', default='configs/semisynthetic.json')
    r.add_argument('--stage', choices=['s1', 's2'], required=True)
    r.add_argument('--out', required=True)
    r.add_argument('--smoke', action='store_true')
    r.add_argument('--skip-reproduction', action='store_true')
    args = ap.parse_args()

    if args.command == 'fetch':
        semi = load_semi(ROOT/args.config)
        for name, a in semi['assets'].items():
            target = ROOT/semi['raw_dir']/f'{name}.csv'
            if target.exists() and not args.force:
                print(f'{target} exists; keeping the saved copy (use --force to re-download)')
                continue
            fetch_prices(a['ticker'], semi['start'], semi['end_exclusive'], target)
            json_dump(target.with_suffix('.source.json'),
                      dict(ticker=a['ticker'], start=semi['start'], end_exclusive=semi['end_exclusive'],
                           downloaded_unix=time.time(), sha256=sha256_file(target),
                           yfinance=importlib.metadata.version('yfinance'), auto_adjust=True))
            print(f'Saved {target}')
        return

    semi = load_semi(ROOT/args.config, smoke=args.smoke)
    c = load_config(ROOT/semi['main_config'])
    main_run = ROOT/semi['main_run']
    out = Path(args.out)
    out = out if out.is_absolute() else ROOT/out
    target = out/args.stage
    if (target/'complete.json').exists():
        raise FileExistsError(f'{target} already completed; preserve results or choose a new --out')
    if target.exists():
        target.rename(out/f'{args.stage}_interrupted_{time.time_ns()}')
    target.mkdir(parents=True)
    series, data_info = load_series(semi)
    models, model_hashes = load_models(c, main_run)
    json_dump(target/'manifest.json', manifest(semi, c, main_run, data_info, model_hashes, args.stage, args.smoke))
    json_dump(out/'data_summary.json', data_info)
    started = time.time()
    if args.stage == 's1' and not args.skip_reproduction:
        reproduce_main_test(c, models, main_run, target, semi['probe_paths_per_cell'])
    meta = (stage_s1 if args.stage == 's1' else stage_s2)(semi, c, series, models, target)
    json_dump(target/'complete.json', dict(status='completed', seconds=time.time()-started,
                                           finished_unix=time.time(), batch_equivalence=meta['batch_equivalence']))
    print(f'Completed {args.stage} in {time.time()-started:.1f}s', flush=True)


if __name__ == '__main__':
    main()
