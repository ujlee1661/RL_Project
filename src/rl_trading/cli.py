import argparse
import json
from pathlib import Path
import math
import numpy as np
from .experiment import load_config, train, evaluate, write_csv, make_env, rollout
from .data import path_bank
from .dp import BayesDP


def check_dp(c, out):
    rows = []
    for si, ratio in enumerate(c['sigma_ratios']):
        bank = path_bank(c, 'validation', si)
        for cost in c['costs']:
            dp = BayesDP(ratio*c['tau'], cost, c['horizon'], c['tau'])
            if cost == 0:
                exact = c['horizon']*math.sqrt(2/math.pi)*c['tau']/math.sqrt(1+ratio**2)
                if not np.isclose(dp.expected_profit, exact, rtol=1e-11, atol=1e-11):
                    raise AssertionError('Zero-cost analytic check failed')
            env = make_env(c, cost, {'mode': 'none'})
            profits = np.array([rollout(env, p, dp=dp)[0] for p in bank])
            se = float(profits.std(ddof=1)/np.sqrt(len(profits)))
            rows.append(dict(cost=cost, sigma_ratio=ratio, dp_expected_profit=dp.expected_profit,
                             mc_profit=float(profits.mean()), mc_se=se,
                             difference=float(profits.mean()-dp.expected_profit),
                             within_4se=bool(abs(profits.mean()-dp.expected_profit) <= 4*se+1e-10)))
            env.close()
    target = Path(out)/'dp_checks.csv'
    write_csv(target, rows)
    print(json.dumps(rows, indent=2))
    # MC diagnostics are not deterministic correctness tests, especially for rare trades.
    return target


def main():
    parser = argparse.ArgumentParser(description='Signal reliability RL experiment')
    parser.add_argument('command', choices=['dp-check', 'train', 'evaluate', 'pilot', 'sensitivity', 'smoke'])
    parser.add_argument('--config', default='configs/main.json')
    parser.add_argument('--out', default='results/main')
    parser.add_argument('--split', choices=['validation', 'test'], default='validation')
    args = parser.parse_args()
    c = load_config(args.config)
    if args.command == 'dp-check':
        check_dp(c, args.out)
    elif args.command == 'train':
        train(c, args.out)
    elif args.command == 'pilot':
        check_dp(c, args.out)
        train(c, args.out, specialist=True)
        evaluate(c, args.out, split='validation', specialist=True)
    elif args.command == 'smoke':
        check_dp(c, args.out)
        train(c, args.out)
        evaluate(c, args.out, split='validation')
    elif args.command == 'sensitivity':
        evaluate(c, args.out, split=args.split, sensitivity=True)
    else:
        evaluate(c, args.out, split=args.split)

if __name__ == '__main__':
    main()
