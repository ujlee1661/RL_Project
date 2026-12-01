from collections import deque
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from .data import generate_path

POSITIONS = np.array([-1, 0, 1])

class TradingEnv(gym.Env):
    """Finite-horizon target-position trading; reset options can inject a fixed path."""
    metadata = {'render_modes': []}

    def __init__(self, *, mode='none', window=10, horizon=100, tau=1.,
                 sigma_ratios=(.25, .5, 1., 2., 4.), cost=.3, calibration=100,
                 fixed_sigma=None, sigma_input_multiplier=1.):
        if mode not in ('none', 'log_sigma', 'error_rms', 'signal_rms'):
            raise ValueError(f'Unknown observation mode: {mode}')
        if not 1 <= window <= calibration or horizon < 1 or tau <= 0 or cost < 0:
            raise ValueError('Invalid window/calibration/horizon/tau/cost')
        if any(s <= 0 for s in sigma_ratios) or (fixed_sigma is not None and fixed_sigma <= 0):
            raise ValueError('Sigma must be positive')
        if sigma_input_multiplier <= 0:
            raise ValueError('Sigma input multiplier must be positive')
        self.mode, self.window, self.horizon, self.tau = mode, window, horizon, tau
        self.sigma_ratios, self.cost, self.calibration = sigma_ratios, cost, calibration
        self.fixed_sigma, self.sigma_input_multiplier = fixed_sigma, sigma_input_multiplier
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=np.array([-np.inf, -1, 0, -np.inf], dtype=np.float32),
            high=np.array([np.inf, 1, 1, np.inf], dtype=np.float32), dtype=np.float32)
        self.done = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.path = (options or {}).get('path')
        if self.path is None:
            # Consume the mixture draw even for specialists to keep RNG structure aligned.
            sampled = float(self.np_random.choice(self.sigma_ratios)) * self.tau
            sigma = sampled if self.fixed_sigma is None else self.fixed_sigma
            self.path = generate_path(self.np_random, sigma, self.tau, self.horizon, self.calibration)
        if (len(self.path.changes) != self.horizon or len(self.path.signals) != self.horizon
                or self.path.tau != self.tau or len(self.path.calibration_errors) < self.window
                or len(self.path.calibration_signals) < self.window):
            raise ValueError('Path does not match environment')
        self.errors = deque(self.path.calibration_errors[-self.window:], maxlen=self.window)
        self.past_signals = deque(self.path.calibration_signals[-self.window:], maxlen=self.window)
        self.t, self.q, self.done = 0, 0, False
        return self._observation(), {}

    def sigma_hat(self):
        if self.mode == 'signal_rms':
            return np.sqrt(max(np.mean(np.square(self.past_signals)) - self.tau**2, (1e-8*self.tau)**2))
        return float(np.sqrt(np.mean(np.square(self.errors))))

    def _observation(self):
        z = 0.
        if self.mode == 'log_sigma':
            z = np.log(self.path.sigma*self.sigma_input_multiplier/self.tau)
        elif self.mode in ('error_rms', 'signal_rms'):
            z = np.log(max(self.sigma_hat(), 1e-8*self.tau)/self.tau)
        return np.array([self.path.signals[self.t]/self.tau, self.q, self.t/self.horizon, z], dtype=np.float32)

    def step(self, action):
        if self.done:
            raise RuntimeError('reset() required after termination')
        if not self.action_space.contains(action):
            raise ValueError(f'Invalid action {action}')
        target = int(POSITIONS[int(action)])
        turnover = abs(target-self.q)
        trades = int(target != self.q)
        reward = target*self.path.changes[self.t] - self.cost*turnover
        self.errors.append(self.path.signals[self.t]-self.path.changes[self.t])
        self.past_signals.append(self.path.signals[self.t])
        self.q = target
        self.t += 1
        self.done = self.t == self.horizon
        if self.done:
            turnover += abs(target)
            reward -= self.cost*abs(target)
        info = {'trades': trades, 'volume': turnover}
        obs = np.zeros(4, dtype=np.float32) if self.done else self._observation()
        return obs, float(reward), self.done, False, info
