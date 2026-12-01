from dataclasses import replace
import math
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from rl_trading.data import MarketPath, generate_path, path_bank
from rl_trading.env import TradingEnv
from rl_trading.dp import BayesDP
from rl_trading.experiment import interval, summarize


def fixed_path(changes, signals=None, sigma=1.):
    d = np.asarray(changes, dtype=float)
    return MarketPath(sigma, 1., np.ones(100), np.ones(100), d,
                      d.copy() if signals is None else np.asarray(signals, dtype=float))


def test_gym_contract():
    check_env(TradingEnv(), skip_render_check=True)


def test_reversal_liquidation_and_metrics():
    env = TradingEnv(horizon=2, cost=.3)
    env.reset(options={'path': fixed_path([2., 3.])})
    _, r1, done, truncated, i1 = env.step(0)
    _, r2, done, truncated, i2 = env.step(2)
    assert r1 == pytest.approx(-2-.3)
    assert r2 == pytest.approx(3-.6-.3)
    assert i1 == {'trades': 1, 'volume': 1}
    assert i2 == {'trades': 1, 'volume': 3}
    assert done and not truncated
    with pytest.raises(RuntimeError):
        env.step(1)


def test_flat_no_cost():
    env = TradingEnv(horizon=1, cost=1.)
    env.reset(options={'path': fixed_path([100.])})
    assert env.step(1)[1] == 0


def test_no_current_or_future_error_leak_and_rolling_update():
    p = fixed_path([2, 3], [5, 9])
    env = TradingEnv(mode='error_rms', window=10, horizon=2)
    obs, _ = env.reset(options={'path': p})
    other = TradingEnv(mode='error_rms', window=10, horizon=2)
    changed = replace(p, changes=np.array([-999., -999.]))
    obs2, _ = other.reset(options={'path': changed})
    np.testing.assert_array_equal(obs, obs2)
    assert obs[3] == 0
    next_obs = env.step(1)[0]
    assert next_obs[3] == pytest.approx(np.log(np.sqrt((9+9)/10)))
    reset_obs = env.reset(options={'path': p})[0]
    assert reset_obs[3] == 0
    assert len(env.errors) == 10


def test_common_path_across_windows_and_modes():
    paths = []
    for mode, window in [('none', 10), ('log_sigma', 10), ('error_rms', 10), ('error_rms', 50), ('error_rms', 100)]:
        env = TradingEnv(mode=mode, window=window)
        env.reset(seed=123)
        paths.append(env.path.fingerprint())
    assert len(set(paths)) == 1


def test_rng_independent_of_actions():
    e1, e2 = TradingEnv(horizon=2), TradingEnv(horizon=2)
    e1.reset(seed=42)
    e2.reset(seed=42)
    for _ in range(2):
        e1.step(0)
        e2.step(2)
    e1.reset()
    e2.reset()
    assert e1.path.fingerprint() == e2.path.fingerprint()


@pytest.mark.parametrize('sigma', [.25, .5, 1, 2, 4])
def test_zero_cost_dp(sigma):
    dp = BayesDP(sigma, 0)
    assert dp.expected_profit == pytest.approx(100*math.sqrt(2/math.pi)/math.sqrt(1+sigma*sigma), abs=1e-10)
    assert dp.action(1., 0, 0) == 2
    assert dp.action(-1., 0, 0) == 0
    assert dp.action(0., 1, 0) == 2


def test_dp_reference_and_rare_tail():
    assert BayesDP(1, .3).expected_profit == pytest.approx(31.172996195, abs=1e-8)
    assert BayesDP(.25, 3).expected_profit == pytest.approx(.000799639476, rel=1e-7)
    assert 0 < BayesDP(4, 1).expected_profit < 1e-6


def test_last_step_dp_includes_one_liquidation():
    dp = BayesDP(1, .3, horizon=1)
    for q in (-1, 0, 1):
        for signal in (-10., -1., 0., 1., 10.):
            action = dp.action(signal, q, 0)
            scores = [a*signal/2-.3*abs(a-q)-.3*abs(a) for a in (-1, 0, 1)]
            assert scores[action] == max(scores)


def test_terminal_bootstrap_and_auto_reset():
    env = DummyVecEnv([lambda: TradingEnv(horizon=1, cost=0)])
    model = PPO('MlpPolicy', env, n_steps=2, batch_size=2, n_epochs=1, gamma=1., seed=0)
    # A nonzero terminal value would expose accidental TimeLimit bootstrapping.
    import torch
    model.policy.predict_values = lambda obs: torch.full((obs.shape[0], 1), 123., device=obs.device)
    model.learn(2)
    np.testing.assert_allclose(model.rollout_buffer.returns, model.rollout_buffer.rewards, atol=1e-5)
    env.close()


def test_bank_split_separation():
    c = {'tau': 1., 'horizon': 2, 'calibration': 100, 'sigma_ratios': [1.],
         'split_seeds': {'validation': 123, 'test': 456}, 'episodes': {'validation': 2, 'test': 2}}
    assert path_bank(c, 'validation', 0)[0].fingerprint() == path_bank(c, 'validation', 0)[0].fingerprint()
    assert path_bank(c, 'validation', 0)[0].fingerprint() != path_bank(c, 'test', 0)[0].fingerprint()


def test_single_seed_no_invented_ci():
    assert interval([2.]) == (2., None, None)
    assert interval([1., 2., 3.])[0] == 2.


def test_summary_pairs_seeds_and_excludes_small_denominator(tmp_path):
    import csv
    rows = []
    for policy in ('baseline', 'oracle'):
        for seed in (0, 1):
            for episode in (0, 1):
                profit = seed+episode+(2 if policy == 'oracle' else 0)
                rows.append(dict(policy=policy, cost=.3, sigma_ratio=1., delta=0., seed=seed,
                                 profit=profit, bayes_profit=5., regret=5-profit, trades=1, volume=2,
                                 bayes_trades=1, bayes_volume=2, dp_expected_profit=.5,
                                 estimate_bias=None, estimate_mse=None))
    summarize(rows, tmp_path)
    with (tmp_path/'paired.csv').open() as f:
        pair = list(csv.DictReader(f))[0]
    assert float(pair['mean']) == 2.
    assert float(pair['ci_low']) == 2.
    assert int(pair['seeds']) == 2
    with (tmp_path/'seed_means.csv').open() as f:
        assert all(r['normalized_score'] == '' for r in csv.DictReader(f))


def test_signal_estimator_floor_and_oracle_multiplier():
    p = replace(fixed_path([0.]), calibration_signals=np.zeros(100))
    env = TradingEnv(mode='signal_rms', horizon=1)
    obs, _ = env.reset(options={'path': p})
    assert obs[3] == pytest.approx(np.log(1e-8))
    oracle = TradingEnv(mode='log_sigma', horizon=1, sigma_input_multiplier=1.5)
    obs, _ = oracle.reset(options={'path': p})
    assert obs[3] == pytest.approx(np.log(1.5))
    assert oracle.path.fingerprint() == p.fingerprint()
