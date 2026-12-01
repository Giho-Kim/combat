from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from pointmass_rl.env import Config
from pointmass_rl.final_mission_ppo import (
    _optimizers, train_target_allocation, save_checkpoint, model_from_checkpoint,
)


class AllocationLearningRateTests(unittest.TestCase):
    def test_separate_actor_rate_reaches_training_and_checkpoint(self):
        config = Config(n_agents=2, min_agents=2, n_targets=2, min_targets=2, horizon=4)
        for actor_rate in (None, 1e-4):
            with self.subTest(actor_rate=actor_rate), patch(
                    'pointmass_rl.final_mission_ppo._optimizers', wraps=_optimizers) as make:
                rates = []
                def capture(*args, **kwargs):
                    result = _optimizers(*args, **kwargs)
                    rates.append(tuple(o.param_groups[0]['lr'] for o in result))
                    return result
                make.side_effect = capture
                model, *_ = train_target_allocation(config, 8, n_envs=1, rollout_steps=4,
                    epochs=1, critic_epochs=1, eval_interval=0, device='cpu',
                    learning_rate=5e-4, actor_learning_rate=actor_rate,
                    target_coma_critic='action_embedding', actor_decision_minibatches=True)
                expected = 5e-4 if actor_rate is None else actor_rate
                self.assertEqual(rates, [(expected, 5e-4)])
                self.assertEqual(model.training_settings['actor_learning_rate'], expected)
                self.assertEqual(model.training_settings['critic_learning_rate'], 5e-4)
                with TemporaryDirectory() as directory:
                    path = Path(directory)/'model.pt'
                    save_checkpoint(path, model, {})
                    loaded = model_from_checkpoint(path, config)
                    self.assertEqual(loaded.training_settings['actor_learning_rate'], expected)
                    self.assertEqual(loaded.training_settings['critic_learning_rate'], 5e-4)
                for invalid in (0., -1., float('nan'), float('inf')):
                    with self.assertRaises(ValueError):
                        _optimizers(model, 5e-4, invalid)


if __name__ == '__main__':
    unittest.main()
