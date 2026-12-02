"""Check that final comparisons use training seeds as the independent units."""
from pathlib import Path
import runpy
import pytest

AGGREGATE=runpy.run_path(str(Path(__file__).parents[1]/'scripts/analyze_main_experiment.py'))['aggregate']


def row(policy,seed,sigma,profit,delta=0.):
    return dict(policy=policy,cost='0.3',sigma_ratio=str(sigma),seed=str(seed),delta=str(delta),
                profit=str(profit),regret=str(10-profit),bayes_profit='10',dp_expected_profit='10',
                trades='2',volume='4',estimate_rmse='')


def test_equal_sigma_means_and_paired_seed_interval():
    c={'costs':[.3],'sigma_ratios':[.25,.5],'seeds':[0,1,2,3,4]}
    rows=[row(policy,seed,sigma,seed+sigma+(2 if policy=='oracle' else 0))
          for policy in ('baseline','oracle') for seed in c['seeds'] for sigma in c['sigma_ratios']]
    data=AGGREGATE(rows,c)
    base=next(r for r in data['overall'] if r['policy']=='baseline')
    assert base['mean_profit']==pytest.approx(2.375)
    assert base['ci_low']==pytest.approx(.4117568385,abs=1e-8)
    assert base['ci_high']==pytest.approx(4.3382431615,abs=1e-8)
    paired=next(r for r in data['overall_paired'] if r['policy']=='oracle')
    assert paired['seed_gains']==pytest.approx([2.]*5)
    assert paired['mean_gain']==paired['ci_low']==paired['ci_high']==2.


def test_sensitivity_is_paired_against_same_oracle_seed_at_delta_zero():
    c={'costs':[.3],'sigma_ratios':[.25,.5],'seeds':[0,1,2,3,4]}
    rows=[row('oracle',seed,sigma,seed+sigma+(3 if delta else 0),delta)
          for seed in c['seeds'] for sigma in c['sigma_ratios'] for delta in (0.,.25)]
    data=AGGREGATE(rows,c)
    gains={r['delta']:r for r in data['overall_paired']}
    assert gains[0.]['mean_gain']==0.
    assert gains[.25]['mean_gain']==3.
    assert gains[.25]['ci_low']==gains[.25]['ci_high']==3.
