from copy import deepcopy
import unittest
from unittest.mock import patch

import torch

from pointmass_rl.context_value import ContextActionQBody
from pointmass_rl.env import Config, World
from pointmass_rl.final_mission_ppo import (
    DecisionSchedule, _coma_update, _model_critic_state, _model_observation,
    _optimizers, _ppo_update,
)
from pointmass_rl.final_mission_target_actor import TargetAllocationActorCritic


class ActorDecisionMinibatchTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        config = Config(n_agents=3, min_agents=3, n_targets=3, min_targets=3, horizon=10)
        self.model = TargetAllocationActorCritic(3, 3, hidden=16, actor_absolute_positions=True)
        self.model.q_body = ContextActionQBody(16)
        self.model.target_q_body = deepcopy(self.model.q_body).requires_grad_(False)
        self.model.training_settings = dict(actor_minibatches='decision_rows_only', entropy_coef=.001,
                                           critic_epochs=1, critic_minibatch_size=2)
        world = World(config)
        world.reset(17)
        schedule = DecisionSchedule(config)
        obs = torch.tensor(_model_observation(self.model, world, schedule)).repeat(2, 1)
        obs[:, 0] = torch.arange(1, 7)/10  # Distinct row identities for inspecting actual minibatches.
        mask = torch.ones(6, 3, dtype=torch.bool)
        with torch.no_grad():
            distribution = self.model.distributions(obs, mask)
            target = distribution.probs.argmax(-1)
            self.probability = distribution.probs.reshape(2, 3, 3)
        state = torch.tensor(_model_critic_state(self.model, world, schedule)).repeat(2, 1)
        self.batch = dict(obs=obs, target=target, logp=distribution.log_prob(target), action_mask=mask,
            decision=torch.tensor([False, True, False, True, False, True]),
            active=torch.ones(6, dtype=torch.bool), advantage=torch.arange(6, dtype=torch.float32),
            state=state, joint_action=target.reshape(2, 3), returns=torch.tensor([1., 2.]),
            old_values=torch.zeros(2), critic_active=torch.ones(2, dtype=torch.bool))

    def assert_only_decision_rows(self, calls, expected_count):
        seen = torch.cat([call.args[0] for call in calls])
        self.assertEqual(len(seen), expected_count)
        allowed = self.batch['obs'][self.batch['decision']]
        for row in seen:
            self.assertTrue((row == allowed).all(-1).any())

    def test_actor_batches_exclude_nondecision_rows(self):
        with patch.object(self.model, 'evaluate_actions', wraps=self.model.evaluate_actions) as evaluate:
            _ppo_update(self.model, _optimizers(self.model), self.batch, epochs=2, minibatch_size=2)
        self.assert_only_decision_rows(evaluate.call_args_list, expected_count=6)

    def test_coma_keeps_all_critic_states_while_actor_uses_decisions(self):
        before = self.model.q_body.selected_embedding.detach().clone()
        with patch.object(self.model, 'joint_q', wraps=self.model.joint_q) as q, \
             patch.object(self.model, 'evaluate_actions', wraps=self.model.evaluate_actions) as evaluate:
            _coma_update(self.model, _optimizers(self.model), self.batch, self.probability,
                         epochs=1, minibatch_size=2)
        self.assert_only_decision_rows(evaluate.call_args_list, expected_count=3)
        self.assertEqual(len(q.call_args_list[0].args[0]), 2)
        self.assertFalse(torch.equal(before, self.model.q_body.selected_embedding))


if __name__ == '__main__':
    unittest.main()
