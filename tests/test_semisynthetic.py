"""Checks for the semi-synthetic evaluation code (scripts/semisynthetic.py)."""
from pathlib import Path
import sys

import numpy as np
import pytest
from stable_baselines3 import PPO
from rl_trading.data import generate_path
from rl_trading.dp import BayesDP
from rl_trading.env import TradingEnv
from rl_trading.experiment import rollout

sys.path.insert(0, str(Path(__file__).parents[1]/'scripts'))
from semisynthetic import (ScheduleDP, ScheduledSigmaEnv, bank_from_paths, buy_and_hold, dp_simulate,  # noqa: E402
                           make_bank, model_actor, normalize, sequential_rollout, simulate, window_starts)


def fake_series(n=700, seed=0):
    rng = np.random.default_rng(seed)
    closes = 100*np.exp(np.cumsum(rng.standard_t(4, n)*0.01))
    dates = np.array([f'd{i:05d}' for i in range(n)])
    return normalize(dates, closes, .94, 60)


def test_normalization_uses_only_past_returns():
    rng = np.random.default_rng(1)
    closes = 100*np.exp(np.cumsum(rng.normal(0, .01, 400)))
    dates = np.array([f'd{i:04d}' for i in range(400)])
    base = normalize(dates, closes, .94, 60)
    k = 250  # perturb one price; scale up to the return it changes must be unaffected
    bumped = closes.copy()
    bumped[k:] *= 1.07
    other = normalize(dates, bumped, .94, 60)
    first_changed = k-1-60  # index of return r_k in the normalized arrays
    np.testing.assert_array_equal(base.scale[:first_changed+1], other.scale[:first_changed+1])
    assert base.x[first_changed] != other.x[first_changed]
    assert base.scale[first_changed+1] != other.scale[first_changed+1]
    assert np.allclose(base.x*base.scale, base.returns)


def test_bank_is_reproducible_and_uses_real_changes():
    s = fake_series()
    starts = window_starts(len(s.x), 200, 50)
    a = make_bank(s, starts, 100, 100, .5, [.5]*100, 3, [42001, 0, 1])
    b = make_bank(s, starts, 100, 100, .5, [.5]*100, 3, [42001, 0, 1])
    c = make_bank(s, starts, 100, 100, .5, [.5]*100, 3, [42001, 0, 2])
    assert a.fingerprint() == b.fingerprint() != c.fingerprint()
    np.testing.assert_array_equal(a.x[4], s.x[starts[1]:starts[1]+200])  # window 1, draw 1
    assert a.window[4] == 1 and a.draw[4] == 1
    np.testing.assert_array_equal(a.x[3], a.x[4])
    assert not np.array_equal(a.eps[3], a.eps[4])


def tiny_model(mode, window=10, seed=0):
    env = TradingEnv(mode=mode, window=window, cost=.3)
    return PPO('MlpPolicy', env, seed=seed, n_steps=64, batch_size=32, device='cpu')


@pytest.mark.parametrize('spec', [{'mode': 'none'}, {'mode': 'log_sigma'},
                                  {'mode': 'error_rms', 'window': 10}, {'mode': 'error_rms', 'window': 100}])
def test_batched_simulator_matches_trading_env(spec):
    s = fake_series()
    bank = make_bank(s, window_starts(len(s.x), 200, 100), 100, 100, 1., [1.]*100, 2, [7])
    model = tiny_model(spec['mode'], spec.get('window', 10))
    out = simulate(bank, spec, .3, 100, 100, model_actor(model))
    env = TradingEnv(**spec, cost=.3)
    for j in range(len(bank.x)):
        ref = rollout(env, bank.market_path(j, 100), model=model)
        assert out['profit'][j] == ref[0]
        assert out['trades'][j] == ref[1] and out['volume'][j] == ref[2]
        if spec['mode'] == 'error_rms':
            assert out['estimate_bias'][j] == pytest.approx(ref[3], abs=1e-12)
            assert out['estimate_mse'][j] == pytest.approx(ref[4], abs=1e-12)


def test_batched_simulator_matches_on_synthetic_paths():
    rng = np.random.default_rng(3)
    paths = [generate_path(rng, sig) for sig in (.25, 4.) for _ in range(3)]
    bank = bank_from_paths(paths, 100)
    model = tiny_model('error_rms', 50)
    out = simulate(bank, {'mode': 'error_rms', 'window': 50}, 1., 100, 100, model_actor(model))
    env = TradingEnv(mode='error_rms', window=50, cost=1.)
    for j, p in enumerate(paths):
        ref = rollout(env, p, model=model)
        assert (out['profit'][j], out['trades'][j]) == (ref[0], ref[1])


@pytest.mark.parametrize('sigma,cost', [(.25, .3), (1., 1.), (4., .3), (.5, 0.)])
def test_batched_bayes_dp_matches_original(sigma, cost):
    s = fake_series()
    bank = make_bank(s, window_starts(len(s.x), 200, 100), 100, 100, sigma, [sigma]*100, 2, [9])
    dp = BayesDP(sigma, cost)
    out = dp_simulate(bank, dp, cost, 100, 100)
    env = TradingEnv(cost=cost)
    for j in range(len(bank.x)):
        ref = rollout(env, bank.market_path(j, 100), dp=dp)
        assert (out['profit'][j], out['trades'][j], out['volume'][j]) == ref[:3]


def test_schedule_dp_equals_bayes_dp_for_constant_sigma():
    for sigma, cost in ((.5, .3), (2., 1.)):
        np.testing.assert_array_equal(ScheduleDP([sigma]*100, cost).values, BayesDP(sigma, cost).values)


def test_schedule_dp_prefers_trading_before_reliability_drops():
    calm, noisy = ScheduleDP([.5]*100, .3), ScheduleDP([.5]*50+[4.]*50, .3)
    assert noisy.expected_profit < calm.expected_profit


def test_scheduled_env_and_batched_simulator_follow_sigma_switch():
    s = fake_series()
    sched = np.array([.5]*50+[4.]*50)
    bank = make_bank(s, window_starts(len(s.x), 200, 100), 100, 100, .5, sched, 2, [11])
    assert np.std(bank.eps[:, 150:]) > 4*np.std(bank.eps[:, :150])
    for spec in ({'mode': 'log_sigma'}, {'mode': 'error_rms', 'window': 10}):
        model = tiny_model(spec['mode'], spec.get('window', 10))
        out = simulate(bank, spec, .3, 100, 100, model_actor(model), record=True)
        env = ScheduledSigmaEnv(schedule=sched, cost=.3, **spec)
        for j in range(len(bank.x)):
            ref = sequential_rollout(env, bank.market_path(j, 100), sched, model=model)
            assert (out['profit'][j], out['trades'][j], out['volume'][j]) == \
                (ref['profit'], ref['trades'], ref['volume'])
            if spec['mode'] == 'error_rms':
                assert out['estimate_bias'][j] == pytest.approx(ref['estimate_bias'], abs=1e-12)
        if spec['mode'] == 'log_sigma':
            obs = env.reset(options={'path': bank.market_path(0, 100)})[0]
            assert obs[3] == np.float32(np.log(.5))
            for _ in range(50):
                obs = env.step(1)[0]
            assert obs[3] == np.float32(np.log(4.))
    dp = ScheduleDP(sched, .3)
    out = dp_simulate(bank, dp, .3, 100, 100)
    env = ScheduledSigmaEnv(schedule=sched, cost=.3)
    for j in range(len(bank.x)):
        ref = sequential_rollout(env, bank.market_path(j, 100), sched, dp=dp)
        assert out['profit'][j] == ref['profit']


def test_scheduled_env_without_switch_matches_original_observations():
    path = generate_path(np.random.default_rng(5), 2.)
    for mode in ('none', 'log_sigma', 'error_rms'):
        a, b = TradingEnv(mode=mode), ScheduledSigmaEnv(mode=mode, schedule=[2.]*100)
        oa, ob = a.reset(options={'path': path})[0], b.reset(options={'path': path})[0]
        for t in range(100):
            np.testing.assert_array_equal(oa, ob)
            oa, ra, *_ = a.step(t % 3)
            ob, rb, *_ = b.step(t % 3)
            assert ra == rb


def test_buy_and_hold_pays_entry_and_exit_cost():
    s = fake_series()
    bank = make_bank(s, window_starts(len(s.x), 200, 100), 100, 100, 1., [1.]*100, 1, [1])
    out = buy_and_hold(bank, .3, 100, 100)
    np.testing.assert_allclose(out['profit'], bank.x[:, 100:].sum(1)-.6)
    assert (out['trades'] == 1).all() and (out['volume'] == 2).all()
