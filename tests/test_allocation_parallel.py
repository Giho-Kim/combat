import unittest

import torch

from pointmass_rl.allocation_parallel import AllocationParallelism
from pointmass_rl.env import Config
from pointmass_rl.final_mission_ppo import evaluate_model, evaluate_baseline, train_target_allocation
from pointmass_rl.final_mission_target_actor import TargetAllocationValueActorCritic
from pointmass_rl.policies import RandomPolicy, NearestTargetPolicy, TypePriorityPolicy


class AllocationParallelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_parallel_training_matches_serial_through_episode_resets(self):
        config = Config(n_agents=4, min_agents=3, n_targets=4, min_targets=3,
                        randomize_counts=True, randomize_target_composition=True,
                        horizon=6, final_mission_speed=100., service_steps_per_unit=1)
        options = dict(seed=7, n_envs=4, rollout_steps=4, epochs=1, minibatch_size=8,
                       eval_interval=0, target_coma_critic='value', device='cpu')
        serial, episodes, _, count = train_target_allocation(config, 100, **options)
        parallel, parallel_episodes, _, parallel_count = train_target_allocation(
            config, 100, env_workers=2, **options)
        self.assertEqual(count, parallel_count)
        self.assertTrue(episodes)
        self.assertTrue(any(row['team_return'] > 0 for row in episodes))
        self.assertEqual(episodes, parallel_episodes)
        for name, tensor in serial.state_dict().items():
            torch.testing.assert_close(tensor, parallel.state_dict()[name], rtol=0, atol=0)

    def test_parallel_evaluation_matches_both_modes_and_all_baselines(self):
        # Fixed five-target suite exercises episode-index-dependent task selection.
        config = Config(n_agents=2, min_agents=2, n_targets=5, min_targets=5,
                        horizon=100, final_mission_speed=100., service_steps_per_unit=1)
        torch.manual_seed(17)
        model = TargetAllocationValueActorCritic(5, 2)
        model.training_settings = dict(deadline_mask=False)
        serial = {name: evaluate_model(model, config, 3, seed=10000, resolver=enabled,
                                      deadline_mask=True if enabled else None)
                  for name, enabled in [('no_resolver', False), ('resolver', True)]}
        for name, cls in [('random', RandomPolicy), ('nearest', NearestTargetPolicy),
                          ('type_priority', TypePriorityPolicy)]:
            serial[name] = evaluate_baseline(cls, config, 3, seed=10000)
        with AllocationParallelism(eval_workers=2) as runner:
            parallel = runner.evaluate(model, config, 3, 10000, True, True)
        self.assertEqual(serial, parallel)


if __name__ == '__main__':
    unittest.main()
