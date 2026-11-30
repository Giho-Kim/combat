import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from pointmass_rl.graph_critic import GraphQBody, RelationAttention
from pointmass_rl.final_mission_target_actor import TargetAllocationActorCritic
from pointmass_rl.final_mission_ppo import save_checkpoint, model_from_checkpoint, train_target_allocation
from pointmass_rl.env import Config


def pack(time, drones, targets, probabilities, previous):
    return torch.cat((time, drones[..., :4].flatten(-2), targets.flatten(-2),
                      probabilities.transpose(-1, -2).flatten(-2),
                      previous.transpose(-1, -2).flatten(-2), drones[..., 4:].flatten(-2)), -1)


def example(n, t, batch=2):
    drones = torch.rand(batch, n, 6)
    drones[..., 2] = 1
    targets = torch.rand(batch, t, 6)
    targets[..., 2:5] = torch.nn.functional.one_hot(torch.arange(t) % 3, 3)
    probabilities = torch.randn(batch, n, t).softmax(-1)
    action = torch.arange(n).repeat(batch, 1) % t
    previous = torch.nn.functional.one_hot(action, t).float()
    return (torch.ones(batch, 1), drones, targets, probabilities, previous), action


class GraphCriticTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(29)

    def test_peer_critic_matches_actor_attention_with_current_choices(self):
        from pointmass_rl.attention_actor import AttentionActorBody
        model = TargetAllocationActorCritic(3, 2, actor_absolute_positions=True)
        body = model.q_body
        self.assertIsInstance(body.attention_body, AttentionActorBody)
        self.assertEqual(body.attention_body.query_encoder[0].in_features, 15)
        self.assertEqual(body.attention_body.peer_encoder[0].in_features, 8)
        self.assertEqual(len(body.attention_body.layers), 2)
        self.assertIsNone(body.drone_self)
        fields, action = example(2, 3)
        time, drones, targets, probabilities, previous = fields
        query, peers, valid = body.pair_inputs(drones[..., [0, 1, 4, 5, 3]],
            targets, time, probabilities, previous, drones[..., 2] > .5,
            targets[..., 2:5].sum(-1) > .5, action)
        selected = torch.nn.functional.one_hot(action, 3).float()
        torch.testing.assert_close(query[..., -1], selected)
        torch.testing.assert_close(peers[..., -1], selected.transpose(1, 2))
        # Per-drone batching must equal the actor body's full pair calculation.
        mask = valid[..., None] & (drones[..., 2] > .5)[:, None, None, :]
        mask = mask & ~torch.eye(2, dtype=torch.bool)[None, :, None, :]
        encoded = body.attention_body(query, peers[:, None].expand(-1, 2, -1, -1, -1), mask)
        messages = torch.sigmoid(body.team_gate(encoded))*torch.nn.functional.softplus(body.team_value(encoded))
        expected = body.team_encoder(torch.cat(((messages*valid[..., None]).sum((1, 2)), time), -1))
        torch.testing.assert_close(body(pack(*fields), action), expected)

    def test_peer_critic_is_invariant_to_drone_and_candidate_order(self):
        model = TargetAllocationActorCritic(4, 3)
        fields, action = example(3, 4)
        time, drones, targets, probs, previous = fields
        dp, tp = torch.tensor([2, 0, 1]), torch.tensor([3, 1, 0, 2])
        reordered = pack(time, drones[:, dp], targets[:, tp], probs[:, dp][:, :, tp], previous[:, dp][:, :, tp])
        torch.testing.assert_close(model.joint_q(pack(*fields), action),
            model.joint_q(reordered, torch.argsort(tp)[action[:, dp]]), atol=2e-5, rtol=1e-5)

    def test_scalar_time_is_concatenated_before_entity_encoding(self):
        body = GraphQBody()
        fields, action = example(3, 4)
        time = torch.tensor([[.2], [.7]], requires_grad=True)
        fields = (time, *fields[1:])
        captured = {}
        handles = [
            body.drone_encoder.register_forward_pre_hook(
                lambda module, args: captured.update(drones=args[0])),
            body.target_encoder.register_forward_pre_hook(
                lambda module, args: captured.update(targets=args[0]))]
        value = body(pack(*fields), action)
        for handle in handles:
            handle.remove()
        self.assertFalse(hasattr(body, 'time_encoder'))
        self.assertEqual(body.team_encoder[0].in_features, 65)
        for key, count in (('drones', 3), ('targets', 4)):
            self.assertEqual(captured[key].shape, (2, count, 6 if key == 'drones' else 7))
            torch.testing.assert_close(captured[key][..., -1], time.expand(-1, count))
        drones = fields[1]
        torch.testing.assert_close(captured['drones'][..., :5], drones[..., [0, 1, 4, 5, 3]])
        value.square().sum().backward()
        self.assertTrue(torch.isfinite(time.grad).all())
        self.assertGreater(time.grad.abs().sum().item(), 0)

    def test_relation_edges_use_absolute_coordinates_in_both_directions(self):
        body = GraphQBody()
        fields, action = example(2, 3)
        time, drones, targets, probabilities, previous = fields
        captured = {}
        handles = [
            body.target_reads[0].register_forward_pre_hook(
                lambda module, args: captured.update(forward=args[2].detach().clone())),
            body.drone_reads[0].register_forward_pre_hook(
                lambda module, args: captured.update(reverse=args[2].detach().clone()))]
        body(pack(*fields), action)
        for handle in handles:
            handle.remove()
        edges = captured['forward']
        self.assertEqual(edges.shape, (2, 3, 2, 7))
        torch.testing.assert_close(edges[..., 0], torch.nn.functional.one_hot(action, 3).transpose(1, 2).float())
        torch.testing.assert_close(edges[..., 1], probabilities.transpose(1, 2))
        torch.testing.assert_close(edges[..., 2], previous.transpose(1, 2))
        torch.testing.assert_close(edges[..., 3:5], targets[:, :, None, :2].expand(-1, -1, 2, -1))
        torch.testing.assert_close(edges[..., 5:7], drones[:, None, :, :2].expand(-1, 3, -1, -1))
        torch.testing.assert_close(captured['reverse'], edges.transpose(1, 2))

    def test_legacy_time_embedding_checkpoint(self):
        model = TargetAllocationActorCritic(3, 2, critic_time_concat=False, critic_absolute_positions=False,
                                          critic_compact_drones=False, critic_peer_attention=False)
        fields, action = example(2, 3)
        with TemporaryDirectory() as directory:
            path = Path(directory)/'legacy_time.pt'
            save_checkpoint(path, model, {})
            restored = model_from_checkpoint(path, Config(n_agents=2, min_agents=2,
                                                         n_targets=3, min_targets=3))
            self.assertFalse(restored.q_body.time_concat)
            self.assertFalse(restored.q_body.absolute_positions)
            self.assertFalse(restored.q_body.compact_drones)
            torch.testing.assert_close(restored.joint_q(pack(*fields), action),
                                       model.joint_q(pack(*fields), action))

    def test_same_weights_accept_different_slot_counts(self):
        model = TargetAllocationActorCritic(5, 5)
        other = TargetAllocationActorCritic(12, 8)
        other.q_body.load_state_dict(model.q_body.state_dict())
        other.q_head.load_state_dict(model.q_head.state_dict())
        for n, t in [(1, 1), (2, 3), (5, 5), (8, 12)]:
            fields, action = example(n, t)
            state = pack(*fields)
            actual = model.joint_q(state, action)
            self.assertEqual(actual.shape, (2,))
            self.assertTrue(torch.isfinite(actual).all())
            torch.testing.assert_close(actual, other.joint_q(state, action))
            torch.testing.assert_close(actual, model.target_joint_q(state, action))


    def test_aggregation_preserves_duplicate_message_multiplicity(self):
        attention = RelationAttention(16)
        query, source, edges = torch.randn(1, 1, 16), torch.randn(1, 1, 16), torch.randn(1, 1, 1, 5)
        one = attention.aggregate(query, source, edges, torch.ones(1, 1, 1, dtype=torch.bool))
        two = attention.aggregate(query, source.repeat(1, 2, 1), edges.repeat(1, 1, 2, 1),
                                  torch.ones(1, 1, 2, dtype=torch.bool))
        torch.testing.assert_close(two, 2 * one)
        self.assertTrue((one > 0).all())

    def test_joint_permutation_invariance(self):
        body = GraphQBody()
        fields, action = example(3, 4)
        time, drones, targets, probs, previous = fields
        dp, tp = torch.tensor([2, 0, 1]), torch.tensor([3, 1, 0, 2])
        reordered = pack(time, drones[:, dp], targets[:, tp], probs[:, dp][:, :, tp], previous[:, dp][:, :, tp])
        new_action = torch.argsort(tp)[action[:, dp]]
        torch.testing.assert_close(body(pack(*fields), action), body(reordered, new_action), atol=2e-5, rtol=1e-5)

    def test_padding_and_inactive_actions_do_not_change_q(self):
        model = TargetAllocationActorCritic(3, 2)
        fields, action = example(2, 3)
        time, drones, targets, probs, previous = fields
        expected = model.joint_q(pack(*fields), action)
        padded = pack(time, torch.cat((drones, torch.zeros(2, 2, 6)), 1),
                      torch.cat((targets, torch.zeros(2, 2, 6)), 1),
                      torch.nn.functional.pad(probs, (0, 2, 0, 2)),
                      torch.nn.functional.pad(previous, (0, 2, 0, 2)))
        padded_action = torch.cat((action, torch.zeros(2, 2, dtype=torch.long)), 1)
        for evaluator in (model.joint_q, model.target_joint_q):
            torch.testing.assert_close(evaluator(padded, padded_action), expected, atol=2e-5, rtol=1e-5)
            padded_action[:, -2:] = 4
            torch.testing.assert_close(evaluator(padded, padded_action), expected, atol=2e-5, rtol=1e-5)
        drones[..., 2] = 0
        self.assertTrue(torch.isfinite(model.joint_q(pack(time, drones, targets, probs, previous), action)).all())

    def test_counterfactual_runtime_sizes_and_action_sensitivity(self):
        model = TargetAllocationActorCritic(5, 5)
        fields, action = example(2, 3)
        state = pack(*fields)
        probabilities = torch.full((2, 2, 3), 1 / 3)
        expected = []
        actual = model.joint_q(state, action)
        for i in range(2):
            alternatives = []
            for j in range(3):
                changed = action.clone()
                changed[:, i] = j
                alternatives.append(model.joint_q(state, changed))
            expected.append(actual - torch.stack(alternatives).mean(0))
        advantage = model.counterfactual_advantages(state, action, probabilities)
        torch.testing.assert_close(advantage, torch.stack(expected, -1), atol=2e-5, rtol=1e-4)
        self.assertGreater(advantage.abs().max().item(), 1e-6)

    def test_gradients_target_update_and_checkpoint(self):
        model = TargetAllocationActorCritic(3, 2)
        fields, action = example(2, 3)
        loss = (model.joint_q(pack(*fields), action) - 3).square().mean()
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.q_body.parameters()))
        before = [p.clone() for p in model.target_q_body.parameters()]
        optimizer = torch.optim.Adam(model.q_body.parameters(), lr=.001)
        optimizer.step()
        model.update_target(.01)
        for old, online, target in zip(before, model.q_body.parameters(), model.target_q_body.parameters()):
            torch.testing.assert_close(target, old * .99 + online * .01)
            self.assertFalse(target.requires_grad)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'graph.pt'
            save_checkpoint(path, model, {})
            restored = model_from_checkpoint(path, Config(n_agents=2, min_agents=2, n_targets=3, min_targets=3))
            resized = TargetAllocationActorCritic(7, 4)
            actor_before = {k: v.clone() for k, v in resized.actor_body.state_dict().items()}
            resized.load_critic_checkpoint(path)
            larger_fields, larger_action = example(4, 7)
            larger_state = pack(*larger_fields)
            torch.testing.assert_close(resized.joint_q(larger_state, larger_action),
                                       model.joint_q(larger_state, larger_action))
            torch.testing.assert_close(resized.target_joint_q(larger_state, larger_action),
                                       model.target_joint_q(larger_state, larger_action))
            for k, v in resized.actor_body.state_dict().items():
                torch.testing.assert_close(v, actor_before[k])
        torch.testing.assert_close(restored.joint_q(pack(*fields), action), model.joint_q(pack(*fields), action))
        torch.testing.assert_close(restored.target_joint_q(pack(*fields), action), model.target_joint_q(pack(*fields), action))



if __name__ == '__main__':
    unittest.main()
