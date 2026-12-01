"""Bayes DP using exact Gaussian integrals of the upper envelope of three lines."""
import math
import numpy as np
from scipy.special import ndtr

A = np.array([-1, 0, 1])

def upper_envelope_expectation(slopes, intercepts):
    cuts = sorted(set(float((intercepts[j]-intercepts[i])/(slopes[i]-slopes[j]))
                      for i in range(3) for j in range(i+1, 3)))
    bounds = [-np.inf, *cuts, np.inf]
    total = 0.
    for lo, hi in zip(bounds, bounds[1:]):
        x = (lo+hi)/2 if np.isfinite(lo) and np.isfinite(hi) else (hi-1 if not np.isfinite(lo) else lo+1)
        j = int(np.argmax(slopes*x+intercepts))
        prob = ndtr(hi)-ndtr(lo) if lo < 0 else ndtr(-lo)-ndtr(-hi)
        phi_lo = math.exp(-lo*lo/2)/math.sqrt(2*math.pi)
        phi_hi = math.exp(-hi*hi/2)/math.sqrt(2*math.pi)
        total += slopes[j]*(phi_lo-phi_hi)+intercepts[j]*prob
    return total

class BayesDP:
    def __init__(self, sigma, cost, horizon=100, tau=1.):
        self.sigma, self.cost, self.horizon, self.tau = sigma, cost, horizon, tau
        self.values = np.zeros((horizon+1, 3), dtype=np.float64)
        self.values[horizon] = -cost*np.abs(A)
        slopes = A*tau*tau/np.sqrt(tau*tau+sigma*sigma)
        for t in range(horizon-1, -1, -1):
            for j, q in enumerate(A):
                self.values[t, j] = upper_envelope_expectation(
                    slopes, -cost*np.abs(A-q)+self.values[t+1])

    @property
    def expected_profit(self):
        return float(self.values[0, 1])

    def action(self, signal, previous_position, t):
        scores = A*signal*self.tau**2/(self.tau**2+self.sigma**2)
        scores = scores-self.cost*np.abs(A-previous_position)+self.values[t+1]
        best = np.max(scores)
        # Exact ties only: near-equal scores are not silently made equivalent.
        for a in dict.fromkeys((previous_position, 0, -1, 1)):
            if scores[a+1] == best:
                return a+1
        raise RuntimeError('No maximizing action')
