from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pointmass_rl.env import Config, final_mission_action
from pointmass_rl.exploration import PolygonExplorationWorld
from pointmass_rl.exploration_parallel import ExplorationEnvironmentPool


class TransitReselectionTests(unittest.TestCase):
    def setUp(self):
        self.config = replace(Config.load('configs/belief_exploration.json'),
            n_agents=5, n_targets=5, randomize_counts=False, belief_grid=2,
            belief_integration_order=8, exploration_transit_reselect_seconds=10.)
        self.world = PolygonExplorationWorld(self.config)
        self.world.reset(7)
        self.world._world.pos[:] = [10., 10.]
        self.world._world.heading[:] = 0.
        self.route = [(np.array([80., 80.]), 0.), (np.array([90., 80.]), 0.)]

    def step(self, action, **kwargs):
        with patch.object(self.world, '_sense'), patch.object(self.world, '_waypoints', return_value=self.route):
            return self.world.step(final_mission_action(np.full(self.world.n, action)), **kwargs)

    def test_default_reselects_each_approach_step_and_keeps_unchanged_path(self):
        default = Config.load('configs/belief_exploration.json')
        self.assertEqual(default.exploration_transit_reselect_seconds, default.dt)
        self.world.c = replace(self.config, exploration_transit_reselect_seconds=default.dt)
        self.step(0)
        nav = self.world.navigation[0]
        path = nav['path']
        for _ in range(3):
            self.assertTrue(self.world.action_mask()[1].all())
            self.step(0)
            self.assertIs(self.world.navigation[0], nav)
            self.assertIs(nav['path'], path)
        self.step(1)
        self.assertEqual(self.world.navigation[0]['component'], 1)
        self.assertIsNot(self.world.navigation[0], nav)

    def test_ppo_and_coma_train_unchanged_approach_choices_but_not_sweeps(self):
        from copy import deepcopy
        from pointmass_rl.belief_policy import stack_observations
        from pointmass_rl.belief_training import make_model, update_action_embedding_model
        from pointmass_rl.exploration import ExplorationPPOActorCritic
        from pointmass_rl.exploration_ppo import collect_physics_decisions

        torch.set_num_threads(1)
        self.world.c = replace(self.config, exploration_transit_reselect_seconds=1.)
        model = ExplorationPPOActorCritic(hidden=16)
        state = {'observations': [self.world.observation()]}

        def same_choice(batch):
            probabilities = torch.zeros_like(batch['mask'], dtype=torch.float32)
            probabilities[..., 0] = 1.
            return torch.distributions.Categorical(probs=probabilities)

        with patch.object(self.world, '_sense'), \
                patch.object(self.world, '_waypoints', return_value=self.route), \
                patch.object(model, 'distribution', side_effect=same_choice):
            samples, _, _ = collect_physics_decisions(model, [self.world],
                np.random.default_rng(7), 3, state)
            self.assertEqual(len(samples), 3*self.world.n)
            self.assertTrue(all((sample['action'] == 0).all() for sample in samples))
            observations = [sample['obs'] for sample in state['critic_samples']]
            # Reaching the first sweep waypoint ends approach and locks the choice.
            for nav in self.world.navigation:
                nav['index'] = 1
                nav['path'] = None
            state['observations'] = [self.world.observation()]
            locked, _, _ = collect_physics_decisions(model, [self.world],
                np.random.default_rng(8), 2, state)
            self.assertEqual(locked, [])
            observations.extend(sample['obs'] for sample in state['critic_samples'])

        # COMA receives the same decision flags, including unchanged destinations.
        batch = stack_observations(observations)
        coma = make_model(self.world.c, hidden=16, critic_action_embedding=True)
        target = deepcopy(coma).requires_grad_(False)
        optimizers = (torch.optim.Adam(list(coma.actor_body.parameters())+
                                       list(coma.actor_head.parameters()), lr=.0005),
                      torch.optim.Adam(list(coma.q_body.parameters())+
                                       list(coma.q_head.parameters()), lr=.0005))
        action = torch.zeros((5, self.world.n), dtype=torch.long)
        distribution = coma.distribution(batch)
        with patch.object(coma, 'distribution', wraps=coma.distribution) as actor:
            result = update_action_embedding_model(coma, target, optimizers, batch, action,
                distribution.log_prob(action).detach(), distribution.probs.detach(),
                torch.arange(5, dtype=torch.float32), 1, 1, 32, .001, .2,
                target_kl=5., num_minibatches=2)
        self.assertEqual(result['decision_samples'], len(samples))
        self.assertEqual(result['actor_optimizer_steps'], 2)
        for call in actor.call_args_list:
            self.assertTrue(call.args[0]['decision'].all())

    def test_fast_evaluation_refreshes_observation_at_reselection(self):
        for step in range(10):
            obs, *_ = self.step(0, decisions_only=True)
            if step < 9:
                self.assertIsNone(obs)
            else:
                self.assertIsNotNone(obs)
                self.assertTrue(obs['decision'].all())

    def test_interval_same_choice_preserves_path_and_retarget_rebuilds_it(self):
        self.assertTrue(self.world.action_mask()[1].all())
        self.step(0)
        nav = self.world.navigation[0]
        path = nav['path']
        for _ in range(9):
            self.assertFalse(self.world.action_mask()[1].any())
            self.step(0)
        self.assertEqual(self.world._world.t, 10)
        self.assertTrue(self.world.action_mask()[1].all())
        self.step(0)  # A real decision even though the destination stays the same.
        self.assertIs(self.world.navigation[0], nav)
        self.assertIs(nav['path'], path)
        self.assertFalse(self.world.action_mask()[1].any())
        for _ in range(9):
            self.step(0)
        self.assertTrue(self.world.action_mask()[1].all())
        self.step(1)
        self.assertIsNot(self.world.navigation[0], nav)
        self.assertEqual(self.world.navigation[0]['component'], 1)
        self.assertFalse(self.world.action_mask()[1].any())

    def test_first_sweep_waypoint_locks_until_completion(self):
        self.step(0)
        for i, nav in enumerate(self.world.navigation):
            nav['waypoints'][0] = (self.world._world.pos[i].copy(), self.world._world.heading[i])
            nav['path'] = None
        self.step(0)
        self.assertTrue(all(nav['index'] == 1 for nav in self.world.navigation))
        self.world._world.t = 100  # Much later than the approach reselection interval.
        mask, decision = self.world.action_mask()
        self.assertFalse(decision.any())
        self.assertTrue((mask.sum(-1) == 1).all())
        with self.assertRaises(ValueError):
            self.step(1)
        for i, nav in enumerate(self.world.navigation):
            nav['waypoints'][-1] = (self.world._world.pos[i].copy(), self.world._world.heading[i])
            nav['path'] = None
        self.step(0)
        self.assertTrue(all(nav is None for nav in self.world.navigation))
        self.assertTrue(self.world.action_mask()[1].all())
        self.world.reset(8)
        self.assertTrue(self.world.action_mask()[1].all())

    def test_seconds_and_legacy_config(self):
        self.step(0)
        self.world.c = replace(self.config, dt=.5)
        self.world._world.c = self.world.c
        self.world._world.t = 19
        self.assertFalse(self.world.action_mask()[1].any())
        self.world._world.t = 20
        self.assertTrue(self.world.action_mask()[1].all())
        self.world.c = replace(self.config, exploration_transit_reselect_seconds=0.)
        self.assertFalse(self.world.action_mask()[1].any())
        for value in (-1., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                replace(self.config, exploration_transit_reselect_seconds=value)
        with self.assertRaises(ValueError):
            replace(self.config, exploration_every_step=True)

    def test_parallel_worlds_keep_reselection_schedule_and_observations(self):
        config = replace(self.config, exploration_transit_reselect_seconds=2., horizon=15)
        with ExplorationEnvironmentPool(1) as serial, ExplorationEnvironmentPool(2) as parallel:
            serial.configure(config, 2)
            parallel.configure(config, 2)
            obs = serial.reset([17, 18])
            other = parallel.reset([17, 18])
            decisions = 0
            for step in range(14):
                for a, b in zip(obs, other):
                    for key in a:
                        np.testing.assert_array_equal(a[key], b[key], err_msg=key)
                decisions += sum(int(o['decision'].sum()) for o in obs)
                actions = [np.where(o['decision'], (step//2) % 4, o['mask'].argmax(-1)) for o in obs]
                probabilities = [np.eye(4, dtype=np.float32)[a] for a in actions]
                first, second = serial.step(actions, probabilities), parallel.step(actions, probabilities)
                obs, other = [r[0] for r in first], [r[0] for r in second]
                for a, b in zip(first, second):
                    self.assertEqual(a[1:], b[1:])
            self.assertGreater(decisions, 10)


if __name__ == '__main__':
    unittest.main()
