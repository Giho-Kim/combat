from copy import deepcopy
import unittest

import torch

from pointmass_rl.context_value import ContextActionQBody
from pointmass_rl.env import Config, World
from pointmass_rl.final_mission_ppo import DecisionSchedule, _model_critic_state, _model_observation, allocated_actions
from pointmass_rl.final_mission_target_actor import (
    TargetAllocationActorCritic, TargetAllocationValueActorCritic,
)


class CompletedAllocationTargetTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        config = Config(n_agents=3, min_agents=3, n_targets=3, min_targets=3, horizon=10)
        self.world = World(config)
        self.world.reset(17)
        self.world.target_work_units[:] = [0, 1, 2]
        self.world.target_completed[:] = [True, False, False]
        self.schedule = DecisionSchedule(config)
        self.value = TargetAllocationValueActorCritic(3, 3, hidden=16)
        self.q = TargetAllocationActorCritic(3, 3, hidden=16, actor_absolute_positions=True)
        self.q.q_body = ContextActionQBody(16)
        self.q.target_q_body = deepcopy(self.q.q_body).requires_grad_(False)

    def test_actor_excludes_complete_but_keeps_partially_completed_target(self):
        for model in (self.value, self.q):
            with self.subTest(model=type(model).__name__):
                obs = torch.tensor(_model_observation(model, self.world, self.schedule))
                masks = []
                hook = model.actor_body.layers[0].register_forward_pre_hook(
                    lambda module, args: masks.append(args[2].detach().clone()))
                try:
                    features = model.actor_features(obs)
                finally:
                    hook.remove()
                self.assertFalse(masks[0][:, 0].any())
                self.assertTrue(masks[0][:, 1:].any())
                torch.testing.assert_close(features[:, 0], torch.zeros_like(features[:, 0]), rtol=0, atol=0)
                changed = obs.clone()
                target_start, target_end = 3+5*3, 3+5*3+6*3
                changed[:, target_start:target_start+6] = torch.tensor([99., -99., 0., 0., 1., 0.])
                changed[:, target_end:target_end+3] = .9
                previous_start = target_end+3*3+3
                changed[:, previous_start:previous_start+3] = 1
                torch.testing.assert_close(model.actor_features(changed), features, rtol=0, atol=0)
                self.assertFalse(model.available_actions(self.world)[:, 0].any())

    def test_v_and_q_ignore_complete_target_geometry_intents_and_gradients(self):
        for model, body in [(self.value, self.value.critic_body), (self.q, self.q.q_body)]:
            with self.subTest(critic=type(body).__name__):
                state = torch.tensor(_model_critic_state(model, self.world, self.schedule))[None]
                self.assertEqual(body.state_inputs(state, 3)[-1].tolist(), [[False, True, True]])
                target_start, target_end = 1+4*3, 1+4*3+6*3
                changed = state.clone()
                changed[:, target_start:target_start+6] = torch.tensor([-99., 99., 0., 0., 1., 0.])
                changed[:, target_end:target_end+3] = .9
                changed[:, target_end+3*3:target_end+3*3+3] = 1
                action = torch.tensor([[1, 2, 1]])
                evaluate = (lambda x: model.joint_q(x, action)) if model is self.q else model.values
                value = evaluate(state)
                torch.testing.assert_close(evaluate(changed), value, rtol=0, atol=0)
                differentiable = state.clone().requires_grad_()
                evaluate(differentiable).sum().backward()
                torch.testing.assert_close(differentiable.grad[:, target_start:target_start+6],
                                           torch.zeros(1, 6), rtol=0, atol=0)
                self.assertGreater(differentiable.grad[:, target_start+6:target_end].abs().sum().item(), 0)

    def test_all_completed_has_finite_values_and_zero_actor_features(self):
        self.world.target_work_units[:] = 0
        self.world.target_completed[:] = True
        for model, body in [(self.value, self.value.critic_body), (self.q, self.q.q_body)]:
            obs = torch.tensor(_model_observation(model, self.world, self.schedule))
            features = model.actor_features(obs)
            torch.testing.assert_close(features, torch.zeros_like(features), rtol=0, atol=0)
            state = torch.tensor(_model_critic_state(model, self.world, self.schedule))[None]
            self.assertFalse(body.state_inputs(state, 3)[-1].any())
            value = model.joint_q(state, torch.zeros(1, 3, dtype=torch.long)) if model is self.q else model.values(state)
            self.assertTrue(torch.isfinite(value).all())
            value.sum().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in body.parameters() if p.grad is not None))

    def test_all_completed_fallback_is_not_an_actor_training_decision(self):
        self.world.target_work_units[:]=0
        self.world.target_completed[:]=True
        for model in (self.value,self.q):
            _,traces=allocated_actions(model,[self.world],[self.schedule])
            self.assertFalse(traces[0]['decision'].any())
            self.assertTrue(torch.isfinite(torch.tensor(traces[0]['logp'])).all())


if __name__ == '__main__':
    unittest.main()
