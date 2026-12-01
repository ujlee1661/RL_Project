"""Action-independent paths and split-specific random streams."""
from dataclasses import dataclass
import hashlib
import numpy as np

@dataclass(frozen=True)
class MarketPath:
    sigma: float
    tau: float
    calibration_errors: np.ndarray
    calibration_signals: np.ndarray
    changes: np.ndarray
    signals: np.ndarray

    def fingerprint(self):
        h = hashlib.sha256()
        h.update(np.asarray([self.sigma, self.tau], dtype='<f8').tobytes())
        for array in (self.calibration_errors, self.calibration_signals, self.changes, self.signals):
            h.update(np.asarray(array, dtype='<f8').tobytes())
        return h.hexdigest()

def generate_path(rng, sigma, tau=1., horizon=100, calibration=100):
    changes = rng.normal(0, tau, calibration + horizon)
    errors = rng.normal(0, sigma, calibration + horizon)
    signals = changes + errors
    return MarketPath(sigma, tau, errors[:calibration].copy(), signals[:calibration].copy(),
                      changes[calibration:].copy(), signals[calibration:].copy())

def path_bank(config, split, sigma_index):
    if split not in ('validation', 'test'):
        raise ValueError('Evaluation split must be validation or test')
    rng = np.random.default_rng(np.random.SeedSequence([config['split_seeds'][split], sigma_index]))
    sigma = config['sigma_ratios'][sigma_index] * config['tau']
    return [generate_path(rng, sigma, config['tau'], config['horizon'], config['calibration'])
            for _ in range(config['episodes'][split])]
