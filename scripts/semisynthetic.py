"""Semi-synthetic evaluation: real normalized price changes + synthetic Gaussian signal noise.

Kept outside src/rl_trading on purpose: metadata() hashes every module in that package, so adding
code there would break the reproducibility check of the frozen main experiment.

Core TradingEnv / BayesDP / PPO code is reused unchanged. The batched simulator below reproduces
TradingEnv step by step and is checked against the original sequential rollout.
"""
import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rl_trading.data import MarketPath
from rl_trading.dp import A, BayesDP, upper_envelope_expectation
from rl_trading.env import POSITIONS, TradingEnv

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------- data

def fetch_prices(ticker, start, end_exclusive, target):
    """Download adjusted daily closes once; later runs only read the saved CSV."""
    import yfinance as yf
    frame = yf.download(ticker, start=start, end=end_exclusive, auto_adjust=True,
                        progress=False, multi_level_index=False)
    if frame.empty:
        raise RuntimeError(f'No data returned for {ticker}')
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['date', 'close', 'volume'])
        for date, row in frame.iterrows():
            writer.writerow([date.strftime('%Y-%m-%d'), repr(float(row['Close'])), int(row['Volume'])])
    return target


def load_prices(path, max_abs_log_return):
    """Read saved closes, drop non-trading rows, and validate the series."""
    dates, closes, dropped = [], [], []
    with Path(path).open() as f:
        for row in csv.DictReader(f):
            close = float(row['close'])
            if not math.isfinite(close):
                dropped.append((row['date'], 'non-finite close'))
                continue
            if close <= 0:
                raise ValueError(f'Non-positive close on {row["date"]}')
            # Exchange holidays sometimes appear as zero-volume copies of the previous close.
            if int(row['volume']) == 0 and closes and close == closes[-1]:
                dropped.append((row['date'], 'zero volume, unchanged close'))
                continue
            dates.append(row['date'])
            closes.append(close)
    if dates != sorted(set(dates)):
        raise ValueError('Dates must be unique and increasing')
    closes = np.array(closes)
    returns = np.diff(np.log(closes))
    worst = int(np.argmax(np.abs(returns)))
    if abs(returns[worst]) > max_abs_log_return:
        raise ValueError(f'Implausible daily log return {returns[worst]:.3f} on {dates[worst+1]}')
    return np.array(dates), closes, dropped


@dataclass(frozen=True)
class NormalizedSeries:
    dates: np.ndarray   # date of each normalized change
    returns: np.ndarray  # daily log return r_t
    scale: np.ndarray   # EWMA volatility using returns strictly before t
    x: np.ndarray       # r_t / scale_t, the price change in tau units


def normalize(dates, closes, lam, burn_in):
    """x_t = r_t / v_{t-1}; v is a zero-mean EWMA volatility built only from earlier returns."""
    r = np.diff(np.log(closes))
    if len(r) <= burn_in:
        raise ValueError('Series shorter than burn-in')
    var = float(np.mean(r[:burn_in]**2))
    scale = np.empty(len(r)-burn_in)
    for i in range(burn_in, len(r)):
        scale[i-burn_in] = math.sqrt(var)
        var = lam*var + (1-lam)*r[i]**2
    kept = r[burn_in:]
    return NormalizedSeries(dates[1+burn_in:], kept, scale, kept/scale)


def describe(series):
    x = series.x
    z = (x-x.mean())/x.std()
    return dict(days=int(len(x)), first=str(series.dates[0]), last=str(series.dates[-1]),
                mean=float(x.mean()), std=float(x.std()), skew=float(np.mean(z**3)),
                excess_kurtosis=float(np.mean(z**4)-3), min=float(x.min()), max=float(x.max()),
                frac_abs_gt_4=float(np.mean(np.abs(x) > 4)),
                raw_daily_vol=float(series.returns.std()), mean_scale=float(series.scale.mean()))


# --------------------------------------------------------------------------- path banks

@dataclass
class Bank:
    """Batched paths. Column i < calibration is calibration history, the rest is the episode."""
    x: np.ndarray         # (n, calibration+horizon) price changes
    eps: np.ndarray       # (n, calibration+horizon) signal noise
    sigma: np.ndarray     # (n, horizon) true noise scale on each episode day
    scale: np.ndarray     # (n, horizon) EWMA volatility, converts tau units to log-return units
    window: np.ndarray    # (n,) window index
    draw: np.ndarray      # (n,) noise draw index
    exact_signals: np.ndarray = None  # set when signals were stored directly (synthetic MarketPaths)

    @property
    def signals(self):
        return self.x + self.eps if self.exact_signals is None else self.exact_signals

    def market_path(self, j, calibration):
        """Equivalent MarketPath for the original TradingEnv. Its scalar sigma is the first day's."""
        s = self.signals[j]
        return MarketPath(float(self.sigma[j, 0]), 1., self.eps[j, :calibration].copy(),
                          s[:calibration].copy(), self.x[j, calibration:].copy(), s[calibration:].copy())

    def fingerprint(self):
        h = hashlib.sha256()
        for a in (self.x, self.eps, self.sigma):
            h.update(np.ascontiguousarray(a, dtype='<f8').tobytes())
        return h.hexdigest()


def window_starts(n_days, length, stride):
    return np.arange(0, n_days-length+1, stride)


def make_bank(series, starts, calibration, horizon, sigma_calibration, sigma_schedule, draws, seed_key, tau=1.):
    """Real x on every window, independent Gaussian noise per (window, draw).

    sigma_schedule has one value per episode day; the calibration history uses sigma_calibration.
    """
    sigma_schedule = np.asarray(sigma_schedule, dtype=float)
    assert sigma_schedule.shape == (horizon,)
    length = calibration+horizon
    rng = np.random.default_rng(np.random.SeedSequence(seed_key))
    unit = rng.normal(0., 1., (len(starts), draws, length))
    noise_scale = np.concatenate([np.full(calibration, sigma_calibration), sigma_schedule])*tau
    idx = starts[:, None]+np.arange(length)
    x = np.repeat(series.x[idx][:, None, :], draws, axis=1)
    scale = np.repeat(series.scale[idx[:, calibration:]][:, None, :], draws, axis=1)
    n = len(starts)*draws
    return Bank(x=x.reshape(n, length), eps=(unit*noise_scale).reshape(n, length),
                sigma=np.tile(sigma_schedule*tau, (n, 1)), scale=scale.reshape(n, horizon),
                window=np.repeat(np.arange(len(starts)), draws), draw=np.tile(np.arange(draws), len(starts)))


def bank_from_paths(paths, calibration):
    """Synthetic MarketPaths in batched form; used to reproduce the main test results."""
    x = np.stack([np.concatenate([p.calibration_signals-p.calibration_errors, p.changes]) for p in paths])
    eps = np.stack([np.concatenate([p.calibration_errors, p.signals-p.changes]) for p in paths])
    horizon = len(paths[0].changes)
    sig = np.array([[p.sigma]*horizon for p in paths])
    # MarketPath stores signals directly; keep them bit-exact instead of recomputing x+eps.
    signals = np.stack([np.concatenate([p.calibration_signals, p.signals]) for p in paths])
    return Bank(x=x, eps=eps, sigma=sig, scale=np.ones((len(paths), horizon)),
                window=np.arange(len(paths)), draw=np.zeros(len(paths), dtype=int), exact_signals=signals)


# --------------------------------------------------------------------------- batched simulator

def simulate(bank, spec, cost, horizon, calibration, act, tau=1., record=False):
    """Batched replica of TradingEnv. act(obs float32 (n,4), t) -> action indices (n,).

    Returns per-path totals and, if record, per-day rewards and position.
    """
    mode, window = spec['mode'], spec.get('window', 10)
    if mode not in ('none', 'log_sigma', 'error_rms'):
        raise ValueError(f'Unsupported mode {mode}')
    s = bank.signals
    x = bank.x
    n = len(x)
    # TradingEnv appends signals[t]-changes[t] to its error history, not the original noise.
    errors = np.concatenate([bank.eps[:, :calibration], s[:, calibration:]-x[:, calibration:]], axis=1)
    q = np.zeros(n, dtype=np.int64)
    profit = np.zeros(n)
    trades = np.zeros(n, dtype=np.int64)
    volume = np.zeros(n, dtype=np.int64)
    est_bias, est_sq = np.zeros(n), np.zeros(n)
    rewards = np.zeros((n, horizon)) if record else None
    positions = np.zeros((n, horizon), dtype=np.int8) if record else None
    sigma_hat_path = np.zeros((n, horizon)) if record and mode == 'error_rms' else None
    for t in range(horizon):
        i = calibration+t
        z = np.zeros(n)
        if mode == 'log_sigma':
            z = np.log(bank.sigma[:, t]/tau)
        elif mode == 'error_rms':
            sigma_hat = np.sqrt(np.mean(np.square(errors[:, i-window:i]), axis=1))
            err = sigma_hat-bank.sigma[:, t]
            est_bias += err
            est_sq += err**2
            if sigma_hat_path is not None:
                sigma_hat_path[:, t] = sigma_hat
            z = np.log(np.maximum(sigma_hat, 1e-8*tau)/tau)
        obs = np.stack([s[:, i]/tau, q.astype(np.float64), np.full(n, t/horizon), z], axis=1).astype(np.float32)
        target = POSITIONS[np.asarray(act(obs, t), dtype=np.int64)]
        turnover = np.abs(target-q)
        trades += target != q
        reward = target*x[:, i]-cost*turnover
        q = target
        if t == horizon-1:
            turnover = turnover+np.abs(target)
            reward = reward-cost*np.abs(target)
        volume += turnover
        profit += reward
        if record:
            rewards[:, t] = reward
            positions[:, t] = target
    out = dict(profit=profit, trades=trades, volume=volume)
    if mode == 'error_rms':
        out['estimate_bias'] = est_bias/horizon
        out['estimate_mse'] = est_sq/horizon
    if record:
        out['rewards'] = rewards
        out['positions'] = positions
        if sigma_hat_path is not None:
            out['sigma_hat'] = sigma_hat_path
    return out


def model_actor(model):
    def act(obs, t):
        return model.predict(obs, deterministic=True)[0]
    return act


class ScheduleDP:
    """Gaussian Bayes DP with a known per-day noise scale; equals BayesDP for a constant schedule."""
    def __init__(self, sigmas, cost, tau=1.):
        sigmas = [float(v) for v in sigmas]
        self.sigmas, self.cost, self.tau, self.horizon = sigmas, cost, tau, len(sigmas)
        self.values = np.zeros((self.horizon+1, 3))
        self.values[self.horizon] = -cost*np.abs(A)
        for t in range(self.horizon-1, -1, -1):
            slopes = A*tau*tau/np.sqrt(tau*tau+sigmas[t]*sigmas[t])
            for j, q in enumerate(A):
                self.values[t, j] = upper_envelope_expectation(slopes, -cost*np.abs(A-q)+self.values[t+1])

    @property
    def expected_profit(self):
        return float(self.values[0, 1])

    def sigma_at(self, t):
        return self.sigmas[t]


def dp_actor(dp, signals, calibration, tau=1.):
    """Vectorized BayesDP.action / ScheduleDP action on the float64 signals, same exact-tie order."""
    def act(obs, t):
        sigma = dp.sigma_at(t) if hasattr(dp, 'sigma_at') else dp.sigma
        signal = signals[:, calibration+t]
        prev = np.rint(obs[:, 1]).astype(np.int64)
        scores = A[None, :]*signal[:, None]*dp.tau**2/(dp.tau**2+sigma**2)
        scores = scores-dp.cost*np.abs(A[None, :]-prev[:, None])+dp.values[t+1][None, :]
        best = scores.max(axis=1)
        rows = np.arange(len(obs))
        choice = np.full(len(obs), -1)
        for candidate in (prev+1, np.ones_like(prev), np.zeros_like(prev), np.full_like(prev, 2)):
            hit = (choice < 0) & (scores[rows, candidate] == best)
            choice[hit] = candidate[hit]
        assert (choice >= 0).all()
        return choice
    return act


def dp_simulate(bank, dp, cost, horizon, calibration, tau=1., record=False):
    return simulate(bank, {'mode': 'none'}, cost, horizon, calibration,
                    dp_actor(dp, bank.signals, calibration, tau), tau, record)


def buy_and_hold(bank, cost, horizon, calibration, record=False):
    return simulate(bank, {'mode': 'none'}, cost, horizon, calibration,
                    lambda obs, t: np.full(len(obs), 2), record=record)


# --------------------------------------------------------------------------- sequential reference

class ScheduledSigmaEnv(TradingEnv):
    """TradingEnv whose Oracle input follows a per-day sigma schedule (S2 reference only)."""
    def __init__(self, *, schedule, **kwargs):
        super().__init__(**kwargs)
        self.schedule = np.asarray(schedule, dtype=float)

    def _observation(self):
        obs = super()._observation()
        if self.mode == 'log_sigma':
            obs[3] = np.float32(np.log(self.schedule[self.t]/self.tau))
        return obs


def sequential_rollout(env, path, schedule, model=None, dp=None):
    """experiment.rollout with estimation error measured against the day's true sigma."""
    obs, _ = env.reset(options={'path': path})
    profit, trades, volume, errs = 0., 0, 0, []
    for t in range(env.horizon):
        if env.mode == 'error_rms':
            errs.append(env.sigma_hat()-schedule[t])
        if dp is not None:
            sigma = dp.sigma_at(env.t) if hasattr(dp, 'sigma_at') else dp.sigma
            action = _dp_action(dp, path.signals[env.t], env.q, env.t, sigma)
        else:
            action = int(model.predict(obs, deterministic=True)[0])
        obs, reward, done, truncated, info = env.step(action)
        profit += reward
        trades += info['trades']
        volume += info['volume']
    assert done and not truncated
    errs = np.array(errs)
    return dict(profit=profit, trades=trades, volume=volume,
                estimate_bias=float(errs.mean()) if len(errs) else None,
                estimate_mse=float(np.mean(errs**2)) if len(errs) else None)


def _dp_action(dp, signal, previous, t, sigma):
    scores = A*signal*dp.tau**2/(dp.tau**2+sigma**2)
    scores = scores-dp.cost*np.abs(A-previous)+dp.values[t+1]
    best = np.max(scores)
    for a in dict.fromkeys((previous, 0, -1, 1)):
        if scores[a+1] == best:
            return a+1
    raise RuntimeError('No maximizing action')


def json_dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2)+'\n')
    tmp.replace(path)
