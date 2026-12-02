"""Verify the declared budget-selection rule before freezing experiment settings."""
from pathlib import Path
import runpy
import pytest

MODULE=runpy.run_path(str(Path(__file__).parents[1]/'scripts/select_common_settings.py'))


def test_scaled_oracle_gap_excludes_low_profit_and_clips_negative_regret():
    result={'cells':[
        {'cost':.3,'sigma_ratio':1.,'dp_expected_profit':10.,'oracle_regret':2.},
        {'cost':.3,'sigma_ratio':2.,'dp_expected_profit':2.,'oracle_regret':-.2},
        {'cost':1.,'sigma_ratio':4.,'dp_expected_profit':.01,'oracle_regret':1.5}],
        'overall':[{'mean_profit':4.},{'mean_profit':6.}]}
    values=MODULE['metrics'](result)
    assert values['oracle_scaled_regret']==pytest.approx(1.)
    assert values['all_policy_macro_profit']==5.
    assert values['worst_low_profit_oracle_regret']==1.5


@pytest.mark.parametrize('score,profit,low,expected',[
    (1.,10.,1.,'1m'),
    (1.995,10.,1.,'500k'),
    (1.,9.4,1.,'500k'),
    (1.,10.,1.6,'500k'),
    (2.1,11.,0.,'500k'),
])
def test_primary_improvement_and_both_guardrails_required(score,profit,low,expected):
    old={'oracle_scaled_regret':2.,'all_policy_macro_profit':10.,'worst_low_profit_oracle_regret':1.}
    new={'oracle_scaled_regret':score,'all_policy_macro_profit':profit,'worst_low_profit_oracle_regret':low}
    choice,_=MODULE['choose'](old,new)
    assert choice==expected
