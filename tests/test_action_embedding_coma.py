from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from pointmass_rl.context_value import ContextActionQBody
from pointmass_rl.env import Config, World
from pointmass_rl.final_mission_ppo import (
    DecisionSchedule, _model_critic_state, model_from_checkpoint,
    save_checkpoint, train_target_allocation,
)
from pointmass_rl.final_mission_target_actor import TargetAllocationActorCritic


class ActionEmbeddingCOMATests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        self.config = Config(n_agents=3, min_agents=3, n_targets=3, min_targets=3,
                             horizon=6, final_mission_speed=100., service_steps_per_unit=1)
        self.model = TargetAllocationActorCritic(3, 3, hidden=16, actor_absolute_positions=True)
        self.model.q_body = ContextActionQBody(16)
        self.model.target_q_body = deepcopy(self.model.q_body).requires_grad_(False)
        states = []
        for seed in (17, 18):
            world = World(self.config)
            world.reset(seed)
            states.append(_model_critic_state(self.model, world, DecisionSchedule(self.config)))
        self.state = torch.as_tensor(np.stack(states))
        self.action = torch.tensor([[0, 1, 2], [2, 0, 1]])

    def test_only_selected_pairs_receive_the_shared_vector(self):
        body = self.model.q_body
        pairs, valid = body.encode_context_pairs(*body.state_inputs(self.state, 3))
        captures = []
        handle = body.pair_context.register_forward_pre_hook(
            lambda module, args: captures.append(args[0].detach().clone()))
        try:
            body(self.state, self.action)
        finally:
            handle.remove()
        selected = torch.nn.functional.one_hot(self.action, 3).flatten(1).bool() & valid
        expected = (pairs + selected[..., None]*body.selected_embedding).masked_fill(~valid[..., None], 0)
        torch.testing.assert_close(captures[0], expected)
        self.assertIsNone(body.peer_encoder)
        self.assertIsNone(body.candidate_encoder)

    def test_cached_counterfactual_values_equal_explicit_action_enumeration(self):
        probability = torch.softmax(torch.randn(2, 3, 3), -1)
        expected = torch.empty(2, 3, 3)
        with torch.no_grad():
            for i in range(3):
                for j in range(3):
                    changed = self.action.clone()
                    changed[:, i] = j
                    expected[:, i, j] = self.model.joint_q(self.state, changed)
            actual = self.model.q_body.counterfactual_q_values(self.state, self.action, self.model.q_head)
            torch.testing.assert_close(actual, expected)
            advantage = self.model.counterfactual_advantages(self.state, self.action, probability)
            baseline = (probability*expected).sum(-1)
            torch.testing.assert_close(advantage,
                self.model.joint_q(self.state, self.action)[:, None]-baseline)

    def test_legacy_selected_pair_q_checkpoint_keeps_original_predictions(self):
        self.model.q_body = ContextActionQBody(16,pair_self_attention=False)
        self.model.target_q_body = deepcopy(self.model.q_body).requires_grad_(False)
        expected = self.model.joint_q(self.state,self.action).detach()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'legacy_q.pt'
            save_checkpoint(path,self.model,{})
            restored = model_from_checkpoint(path,self.config)
            self.assertIsNone(restored.q_body.pair_context)
            self.assertTrue(restored.q_body.pool_time_concat)
            torch.testing.assert_close(restored.joint_q(self.state,self.action),expected,rtol=0,atol=0)

    def test_action_information_reaches_unselected_pairs_before_pooling(self):
        outputs=[]
        hook=self.model.q_body.pair_context.register_forward_hook(
            lambda module,args,output:outputs.append(output.detach().clone()))
        try:
            self.model.joint_q(self.state,self.action)
            changed=self.action.clone()
            changed[:,0]=(changed[:,0]+1)%3
            self.model.joint_q(self.state,changed)
        finally:
            hook.remove()
        # Drone 1/candidate 2 is unselected in both joint actions.
        self.assertFalse(torch.allclose(outputs[0][:,5],outputs[1][:,5]))

    def test_dead_drone_action_does_not_affect_q(self):
        state = self.state.clone()
        state[:, 3] = 0  # Drone 0 alive field in compact state.
        changed = self.action.clone()
        changed[:, 0] = (changed[:, 0]+1) % 3
        torch.testing.assert_close(self.model.joint_q(state, self.action),
                                   self.model.joint_q(state, changed), rtol=0, atol=0)

    def test_q_is_invariant_to_joint_drone_and_candidate_relabeling(self):
        body = self.model.q_body
        physical, targets, time, prob, prev, alive, valid = body.state_inputs(self.state, 3)
        dp, tp = torch.tensor([2, 0, 1]), torch.tensor([1, 2, 0])
        remapped = torch.argsort(tp)[self.action[:, dp]]
        pairs, mask = body.encode_context_pairs(physical[:, dp], targets[:, tp], time,
            prob[:, dp][:, :, tp], prev[:, dp][:, :, tp], alive[:, dp], valid[:, tp])
        expected = self.model.q_head(body.action_features(pairs, mask, time, remapped)).squeeze(-1)
        torch.testing.assert_close(self.model.joint_q(self.state, self.action), expected)

    def test_action_embedding_gets_value_gradient_and_roundtrips_checkpoint(self):
        value = self.model.joint_q(self.state, self.action)
        value.square().sum().backward()
        gradient = self.model.q_body.selected_embedding.grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.abs().sum().item(), 0)
        self.assertTrue(all(not p.requires_grad for p in self.model.target_q_body.parameters()))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'q.pt'
            save_checkpoint(path, self.model, {})
            restored = model_from_checkpoint(path, self.config)
            self.assertIsInstance(restored.q_body, ContextActionQBody)
            torch.testing.assert_close(restored.joint_q(self.state, self.action), value)
            torch.testing.assert_close(restored.target_joint_q(self.state, self.action),
                                       self.model.target_joint_q(self.state, self.action))

    def test_coma_training_with_parallel_collection_evaluation_and_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            model, episodes, evaluations, count = train_target_allocation(
                self.config, 48, n_envs=2, rollout_steps=4, epochs=1, critic_epochs=1,
                minibatch_size=4, target_coma_critic='action_embedding', device='cpu',
                env_workers=2, eval_workers=2, eval_interval=24, eval_episodes=2,
                best_path=run/'best.pt', latest_path=run/'latest.pt',
                checkpoint_dir=run, checkpoint_interval=24)
            self.assertGreaterEqual(count, 48)
            self.assertTrue(episodes)
            self.assertTrue(evaluations)
            self.assertFalse(hasattr(model, 'critic_body'))
            self.assertIsInstance(model.q_body, ContextActionQBody)
            restored = model_from_checkpoint(run/'latest.pt', self.config)
            torch.testing.assert_close(restored.joint_q(self.state, self.action),
                                       model.joint_q(self.state, self.action))


if __name__ == '__main__':
    unittest.main()
