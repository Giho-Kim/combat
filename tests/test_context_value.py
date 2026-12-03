import tempfile
import unittest
from pathlib import Path

import torch

from pointmass_rl.context_value import ContextValueBody
from pointmass_rl.env import Config
from pointmass_rl.final_mission_ppo import train_target_allocation, save_checkpoint, model_from_checkpoint


class ContextValueTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        self.body = ContextValueBody(hidden=16)
        self.physical = torch.rand(2, 3, 5)
        self.candidates = torch.rand(2, 4, 6)
        self.time = torch.rand(2, 1)
        self.probability = torch.rand(2, 3, 4)
        self.previous = torch.zeros(2, 3, 4)
        self.alive = torch.ones(2, 3, dtype=torch.bool)
        self.valid = torch.ones(2, 4, dtype=torch.bool)

    def value(self, physical=None, candidates=None, probability=None, previous=None, alive=None, valid=None):
        return self.body.context_features(
            self.physical if physical is None else physical,
            self.candidates if candidates is None else candidates, self.time,
            self.probability if probability is None else probability,
            self.previous if previous is None else previous,
            self.alive if alive is None else alive, self.valid if valid is None else valid)

    def test_other_candidate_does_not_change_the_same_pair_query_update(self):
        self.body = ContextValueBody(hidden=16, pair_self_attention=False)
        captures = []
        handle = self.body.layers[0].register_forward_hook(
            lambda module, args, output: captures.append((args[0].detach().clone(), output.detach().clone())))
        self.value()
        first_query, first_update = captures[0]
        captures.clear()
        changed = self.candidates.clone()
        changed[:, 1] += 10
        self.value(candidates=changed)
        second_query, second_update = captures[0]
        handle.remove()
        # Candidate 0 reads peers for candidate 0 only.
        torch.testing.assert_close(first_query[:, 0], second_query[:, 0])
        torch.testing.assert_close(first_update[:, 0], second_update[:, 0])

    def test_same_candidate_peer_intent_changes_query_update(self):
        self.body = ContextValueBody(hidden=16, pair_self_attention=False)
        captures = []
        handle = self.body.layers[0].register_forward_hook(
            lambda module, args, output: captures.append(output.detach().clone()))
        try:
            self.value()
            expected = captures[0][:, 0].clone()
            captures.clear()
            changed = self.probability.clone()
            changed[:, 1, 0] += 10
            self.value(probability=changed)
            self.assertFalse(torch.allclose(captures[0][:, 0], expected))
        finally:
            handle.remove()

    def test_pair_updates_match_actor_before_direct_team_pooling(self):
        self.body = ContextValueBody(hidden=16, pair_self_attention=False)
        from pointmass_rl.attention_actor import AttentionActorBody
        actor = AttentionActorBody(hidden=16, query_width=14, peer_width=7, time_embedding=False)
        actor.load_state_dict({k: v for k, v in self.body.state_dict().items()
                               if k.startswith(('query_encoder.', 'peer_encoder.', 'layers.'))})
        state = torch.cat((self.physical[:, :, None].expand(-1, -1, 4, -1),
                           self.previous[..., None], self.probability[..., None]), -1)
        query = torch.cat((self.candidates[:, None].expand(-1, 3, -1, -1),
                           self.time[:, None, None].expand(-1, 3, 4, -1), state), -1)
        peers = state.transpose(1, 2)[:, None].expand(-1, 3, -1, -1, -1)
        mask = ~torch.eye(3, dtype=torch.bool)[None, :, None].expand(2, -1, 4, -1)
        pairs = actor(query, peers, mask).flatten(1, 2)
        expected = self.body.team_encoder(torch.cat((self.body.pool_pairs(
            pairs, torch.ones(2, 12, dtype=torch.bool)), self.time), -1))
        torch.testing.assert_close(self.value(), expected)

    def test_query_does_not_read_own_other_candidate_intentions(self):
        self.body = ContextValueBody(hidden=16, pair_self_attention=False)
        captures = []
        handle = self.body.layers[0].register_forward_hook(
            lambda module, args, output: captures.append(output.detach().clone()))
        try:
            self.value()
            expected = captures[0][:, 0].clone()
            captures.clear()
            changed = self.probability.clone()
            changed[:, 0, 1] += 10
            self.value(probability=changed)
            torch.testing.assert_close(captures[0][:, 0], expected)
        finally:
            handle.remove()
        self.assertIsNone(self.body.candidate_encoder)

    def test_single_drone_has_finite_value_and_gradients_without_peers(self):
        value = self.body.context_features(self.physical[:, :1], self.candidates, self.time,
            self.probability[:, :1], self.previous[:, :1], self.alive[:, :1], self.valid)
        value.square().sum().backward()
        self.assertTrue(torch.isfinite(value).all())
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.body.parameters()
                            if p.grad is not None))

    def test_saved_all_candidate_critics_preserve_legacy_predictions(self):
        from pointmass_rl.context_value import mlp
        for candidate_tokens in (False, True):
            with self.subTest(candidate_tokens=candidate_tokens):
                self.body = ContextValueBody(hidden=16, pair_self_attention=False)
                self.body.peer_encoder = mlp(14, 16)
                self.body.candidate_encoder = mlp(9, 16) if candidate_tokens else None
                expected = self.value()
                restored = ContextValueBody(hidden=16)
                restored.load_state_dict(self.body.state_dict())
                actual = restored.context_features(self.physical, self.candidates, self.time,
                    self.probability, self.previous, self.alive, self.valid)
                torch.testing.assert_close(actual, expected)
                self.assertIsNone(restored.pair_context)
                self.assertTrue(restored.pool_time_concat)

    def test_global_attention_reads_other_drone_and_other_candidate_tokens(self):
        pairs, valid = self.body.encode_context_pairs(self.physical,self.candidates,
            self.time,self.probability,self.previous,self.alive,self.valid)
        before = self.body.pair_context(pairs,valid)
        changed = pairs.detach().clone().requires_grad_(True)
        output = self.body.pair_context(changed,valid)
        output[:,0].square().sum().backward()
        # Last token belongs to another drone AND another candidate.
        self.assertGreater(changed.grad[:,-1].abs().sum().item(),0)
        altered = pairs.clone()
        altered[:,-1] += torch.arange(16,dtype=pairs.dtype)
        self.assertFalse(torch.allclose(before[:,0],self.body.pair_context(altered,valid)[:,0]))
        self.assertIsNone(self.body.peer_encoder)
        self.assertEqual(len(self.body.layers),0)

    def test_time_is_encoded_only_in_initial_pairs(self):
        self.assertEqual(self.body.query_encoder[0].in_features,14)
        self.assertEqual(self.body.team_encoder[0].in_features,16)
        self.assertFalse(self.body.pool_time_concat)
        pairs, valid = self.body.encode_context_pairs(self.physical,self.candidates,
            self.time,self.probability,self.previous,self.alive,self.valid)
        torch.testing.assert_close(self.body.team_features_from_pairs(pairs,valid,self.time),
            self.body.team_features_from_pairs(pairs,valid,self.time+100),rtol=0,atol=0)
        initial = self.value()
        self.time = self.time+1
        self.assertFalse(torch.allclose(initial,self.value()))

    def test_both_entity_permutations_preserve_team_value(self):
        dp, tp = torch.tensor([2, 0, 1]), torch.tensor([3, 1, 0, 2])
        torch.testing.assert_close(self.value(), self.value(
            physical=self.physical[:, dp], candidates=self.candidates[:, tp],
            probability=self.probability[:, dp][:, :, tp], previous=self.previous[:, dp][:, :, tp]),
            atol=2e-5, rtol=1e-5)

    def test_padding_and_removed_entities_are_masked(self):
        expected = self.value()
        physical = torch.nn.functional.pad(self.physical, (0, 0, 0, 1), value=123)
        candidates = torch.nn.functional.pad(self.candidates, (0, 0, 0, 2), value=123)
        probability = torch.nn.functional.pad(self.probability, (0, 2, 0, 1), value=123)
        previous = torch.nn.functional.pad(self.previous, (0, 2, 0, 1), value=123)
        torch.testing.assert_close(expected, self.value(physical=physical, candidates=candidates,
            probability=probability, previous=previous,
            alive=torch.nn.functional.pad(self.alive, (0, 1)), valid=torch.nn.functional.pad(self.valid, (0, 2))),
            atol=2e-5, rtol=1e-5)
        self.assertTrue(torch.isfinite(self.value(alive=torch.zeros_like(self.alive))).all())

    def test_team_query_learns_and_empty_pool_has_finite_gradients(self):
        self.assertEqual(self.body.team_query.shape, (1, 1, 16))
        pairs = torch.randn(2, 5, 16, requires_grad=True)
        valid = torch.tensor([[True, False, True, False, True], [False]*5])
        pooled = self.body.pool_pairs(pairs, valid)
        self.assertEqual(pooled.shape, (2, 16))
        torch.testing.assert_close(pooled[1], torch.zeros_like(pooled[1]))
        pooled.square().sum().backward()
        self.assertGreater(self.body.team_query.grad.abs().sum().item(), 0)
        self.assertTrue(torch.isfinite(pairs.grad).all())
        torch.testing.assert_close(pairs.grad[~valid], torch.zeros_like(pairs.grad[~valid]))

    def test_legacy_gated_value_checkpoint_keeps_original_pool(self):
        from pointmass_rl.final_mission_target_actor import TargetAllocationValueActorCritic
        config = Config(n_agents=2, min_agents=2, n_targets=3, min_targets=3)
        model = TargetAllocationValueActorCritic(3, 2, team_attention_pool=False)
        state = torch.rand(2, model.state_dim)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'old_gated_value.pt'
            save_checkpoint(path, model, {})
            restored = model_from_checkpoint(path, config)
            self.assertFalse(restored.critic_body.team_attention_pool)
            torch.testing.assert_close(model.values(state), restored.values(state))

    def test_allocation_ppo_training_and_checkpoint(self):
        config = Config(n_agents=2, min_agents=2, n_targets=3, min_targets=3, horizon=3)
        model, _, _, _ = train_target_allocation(config, 12, n_envs=2, rollout_steps=3,
            epochs=1, critic_epochs=1, minibatch_size=4, eval_interval=0, device='cpu',
            target_coma_critic='value')
        self.assertEqual(model.architecture, 'target_allocation_value')
        self.assertFalse(hasattr(model, 'q_body'))
        self.assertEqual(model.training_settings['algorithm'], 'ppo')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'model.pt'
            save_checkpoint(path, model, {})
            restored = model_from_checkpoint(path, config)
            state = torch.rand(2, model.state_dim)
            torch.testing.assert_close(model.values(state), restored.values(state))


if __name__ == '__main__':
    unittest.main()
