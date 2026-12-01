from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from pointmass_rl.env import Config
from pointmass_rl.belief_training import train_belief
from pointmass_rl.exploration_parallel import ExplorationEnvironmentPool
from pointmass_rl.exploration_ppo import train_exploration_ppo


class ExplorationParallelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.config = replace(Config.load('configs/belief_exploration.json'),
            n_agents=5, n_targets=5, randomize_counts=False, belief_grid=2,
            belief_integration_order=8, horizon=3, sensor_range=200., sensor_fov_deg=360.)

    def assert_observations_equal(self, first, second):
        self.assertEqual(len(first), len(second))
        for a, b in zip(first, second):
            self.assertEqual(a.keys(), b.keys())
            for name in a:
                np.testing.assert_array_equal(a[name], b[name], err_msg=name)

    def test_persistent_workers_preserve_beliefs_rewards_and_subset_resets(self):
        reward_sum = 0.
        with ExplorationEnvironmentPool(1) as serial, ExplorationEnvironmentPool(2) as parallel:
            serial.configure(self.config, 2)
            parallel.configure(self.config, 2)
            obs = serial.reset([17, 18])
            self.assert_observations_equal(obs, parallel.reset([17, 18]))
            for step in range(5):
                actions = [o['mask'].argmax(-1) for o in obs]
                probability = [np.eye(4, dtype=np.float32)[a] for a in actions]
                first, second = serial.step(actions, probability), parallel.step(actions, probability)
                self.assert_observations_equal([r[0] for r in first], [r[0] for r in second])
                reset_ids = []
                obs = [r[0] for r in first]
                for i, (a, b) in enumerate(zip(first, second)):
                    self.assertEqual(a[1:], b[1:])
                    reward_sum += a[1]
                    if a[2] or a[3]:
                        reset_ids.append(i)
                if reset_ids:
                    seeds = [1000+step*10+i for i in reset_ids]
                    reset_obs = serial.reset(seeds, reset_ids)
                    self.assert_observations_equal(reset_obs, parallel.reset(seeds, reset_ids))
                    for i, o in zip(reset_ids, reset_obs):
                        obs[i] = o
            processes = list(parallel.processes)
        self.assertGreater(reward_sum, 0)
        self.assertTrue(all(not p.is_alive() for p in processes))

    def test_coma_training_matches_serial_weights_and_episodes(self):
        with tempfile.TemporaryDirectory() as directory:
            options = dict(n_envs=2, rollout_steps=2, epochs=1, critic_epochs=1,
                minibatch_size=2, eval_interval=0, checkpoint_interval=100,
                critic_action_embedding=True, device='cpu')
            first = train_belief(self.config, 48, Path(directory)/'serial', **options)
            second = train_belief(self.config, 48, Path(directory)/'parallel', env_workers=2, **options)
            self.assertEqual(first[1:], second[1:])
            self.assertTrue(first[1])
            for name, value in first[0].state_dict().items():
                torch.testing.assert_close(value, second[0].state_dict()[name], rtol=0, atol=0)

    def test_full_episode_ppo_collection_and_updates_match_serial(self):
        with tempfile.TemporaryDirectory() as directory:
            options = dict(n_envs=2, rollout_decisions=1, epochs=1, critic_epochs=1,
                minibatch_size=4, eval_interval=0, device='cpu')
            for sensor_range in (5., 200.):
                with self.subTest(sensor_range=sensor_range):
                    config = replace(self.config, sensor_range=sensor_range)
                    first = train_exploration_ppo(config, 1, Path(directory)/f'serial_{sensor_range}', **options)
                    second = train_exploration_ppo(config, 1, Path(directory)/f'parallel_{sensor_range}', env_workers=2, **options)
                    self.assertEqual(first[1:], second[1:])
                    for name, value in first[0].state_dict().items():
                        torch.testing.assert_close(value, second[0].state_dict()[name], rtol=0, atol=0)

    def test_worker_error_propagates_and_workers_close(self):
        with self.assertRaisesRegex(RuntimeError, 'Expected one available polygon'):
            with ExplorationEnvironmentPool(2) as pool:
                pool.configure(self.config, 2)
                pool.reset([17, 18])
                processes = list(pool.processes)
                pool.step([np.full(5, -1), np.zeros(5, dtype=int)],
                          [np.eye(4)[np.zeros(5, dtype=int)]]*2)
        self.assertTrue(all(not p.is_alive() for p in processes))


if __name__ == '__main__':
    unittest.main()
