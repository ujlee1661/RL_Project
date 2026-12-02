from pathlib import Path
import runpy
import numpy as np
import pytest
from rl_trading.data import generate_path
from rl_trading.env import TradingEnv


@pytest.mark.parametrize('sigma',[.25,.5,1.,2.,4.])
@pytest.mark.parametrize('delta',[-.5,-.25,0.,.25,.5])
def test_oracle_input_override_matches_original_environment(monkeypatch,sigma,delta):
    folder=Path(__file__).parents[1]/'scripts'
    monkeypatch.syspath_prepend(str(folder))
    wrapper=runpy.run_path(str(folder/'run_main_experiment.py'))['OracleInput']
    path=generate_path(np.random.default_rng(42),sigma,horizon=2)
    env=TradingEnv(mode='log_sigma',horizon=2)
    ref=TradingEnv(mode='log_sigma',horizon=2,sigma_input_multiplier=1+delta)
    obs=env.reset(options={'path':path})[0]
    expected=ref.reset(options={'path':path})[0]
    class Capture:
        def predict(self,inputs,deterministic=True):
            assert deterministic
            return inputs,None
    policy=wrapper(Capture(),np.log(sigma*(1+delta)))
    before=obs.copy()
    actual,_=policy.predict(obs)
    np.testing.assert_array_equal(actual,expected)
    np.testing.assert_array_equal(obs,before)
    batch,_=policy.predict(np.stack([obs,obs]))
    np.testing.assert_array_equal(batch,np.stack([expected,expected]))
    assert env.path.fingerprint()==ref.path.fingerprint()
