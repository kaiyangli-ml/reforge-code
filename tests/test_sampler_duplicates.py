import sys,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'llama/src'))
import optuna
from reforge_llama.bo.common import create_bo_sampler
class SamplerChecks(unittest.TestCase):
 def test_repeated_gp_point_replaced_within_same_log_bounds(self):
  dist={'x':optuna.distributions.FloatDistribution(.001,100,log=True)}
  study=optuna.create_study(sampler=create_bo_sampler(optuna,seed=3))
  study.add_trial(optuna.trial.create_trial(params={'x':.001},distributions=dist,value=1))
  with patch.object(optuna.samplers.GPSampler,'sample_relative',return_value={'x':.001}):
   t=study.ask();p=study.sampler.sample_relative(study,t,dist)
  self.assertNotEqual(p['x'],.001);self.assertTrue(.001<=p['x']<=100)
  self.assertIn('sampler_duplicate_fallback',study.get_trials()[-1].user_attrs)
 def test_unique_gp_point_unchanged(self):
  study=optuna.create_study(sampler=create_bo_sampler(optuna,seed=3));t=study.ask()
  with patch.object(optuna.samplers.GPSampler,'sample_relative',return_value={'x':.5}):
   self.assertEqual(study.sampler.sample_relative(study,t,{'x':optuna.distributions.FloatDistribution(0,1)}),{'x':.5})
 def test_running_point_also_avoided(self):
  study=optuna.create_study(sampler=create_bo_sampler(optuna,seed=4));old=study.ask();old.suggest_float('x',.001,100,log=True);t=study.ask()
  with patch.object(optuna.samplers.GPSampler,'sample_relative',return_value=old.params):
   new=study.sampler.sample_relative(study,t,old.distributions)
  self.assertNotEqual(new,old.params)
if __name__=='__main__':unittest.main()
