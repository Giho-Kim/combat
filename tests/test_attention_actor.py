import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from pointmass_rl.attention_actor import PeerCrossAttention
from pointmass_rl.env import Config, World
from pointmass_rl.final_mission_ppo import model_from_checkpoint, save_checkpoint, train_target_allocation
from pointmass_rl.final_mission_target_actor import TargetAllocationActorCritic


def example(n, t):
    drones = torch.rand(2, n, 5)
    drones[..., 2] = 1
    targets = torch.rand(2, t, 6)
    targets[..., 2:5] = torch.nn.functional.one_hot(torch.arange(t) % 3, 3)
    identity = torch.zeros(2, n)
    identity[:, 0] = 1
    return [torch.rand(2, 3), drones, targets, torch.rand(2, t, n),
            identity, torch.rand(2, t, n), torch.rand(2, n, 2)]


def pack(fields):
    return torch.cat([x.flatten(1) for x in fields], -1)


class AttentionActorTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(31)

    def test_time_changes_only_query_and_receives_gradient(self):
        model = TargetAllocationActorCritic(4, 3)
        obs = pack(example(3, 4))
        captured = []
        handle = model.actor_body.layers[0].register_forward_pre_hook(
            lambda module, args: captured.append(tuple(x.detach().clone() for x in args[:2])))
        logits = model.actor_logits(obs)
        later = obs.clone()
        later[:, 0] += .5
        later_logits = model.actor_logits(later)
        handle.remove()
        delta = .5 * model.actor_body.time_encoder.weight[:, 0]
        before, after = captured[0][0], captured[1][0]
        torch.testing.assert_close(after - before, delta.expand_as(before), atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(captured[0][1], captured[1][1])
        self.assertFalse(torch.allclose(logits, later_logits))
        logits.square().sum().backward()
        grad = model.actor_body.time_encoder.weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(), 0)

    def test_legacy_checkpoint(self):
        model = TargetAllocationActorCritic(4, 3, actor_time_embedding=False)
        obs = pack(example(3, 4))
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'legacy.pt'
            save_checkpoint(path, model, {})
            restored = model_from_checkpoint(path, Config(n_agents=3, min_agents=3,
                                                         n_targets=4, min_targets=4))
            torch.testing.assert_close(restored.actor_logits(obs), model.actor_logits(obs))
            from pointmass_rl.final_mission_ppo import load_checkpoint
            with self.assertRaisesRegex(ValueError, 'Actor time architecture differs'):
                load_checkpoint(path, TargetAllocationActorCritic(4, 3))

    def test_exploration_aligned_inputs_and_checkpoint(self):
        model = TargetAllocationActorCritic(4, 3, actor_absolute_positions=True)
        fields = example(3, 4)
        mission, drones, targets, probability, identity, previous, velocity = fields
        captured = []
        handle = model.actor_body.register_forward_pre_hook(
            lambda module, args: captured.append(tuple(x.detach().clone() for x in args)))
        logits = model.actor_logits(pack(fields))
        handle.remove()
        query, peers, mask = captured[0]
        physical = torch.cat((drones[..., :2], velocity, drones[..., 3:4]), -1)
        own = physical[:, 0, None].expand(-1, 4, -1)
        expected_query = torch.cat((targets, mission[:, :1, None].transpose(1, 2).expand(-1, 4, -1),
                                    own, previous[..., 0:1], probability[..., 0:1]), -1)
        expected_peers = torch.cat((physical[:, None].expand(-1, 4, -1, -1),
                                    previous.unsqueeze(-1), probability.unsqueeze(-1)), -1)
        self.assertEqual(query.shape, (2, 4, 14))
        self.assertEqual(peers.shape, (2, 4, 3, 7))
        torch.testing.assert_close(query, expected_query)
        torch.testing.assert_close(peers, expected_peers)
        self.assertFalse(mask[..., 0].any())
        self.assertFalse(model.actor_body.time_embedding)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'absolute.pt'
            save_checkpoint(path, model, {})
            restored = model_from_checkpoint(path, Config(n_agents=3, min_agents=3,
                                                         n_targets=4, min_targets=4))
            self.assertTrue(restored.actor_absolute_positions)
            self.assertFalse(restored.relative_actor_coordinates)
            torch.testing.assert_close(restored.actor_logits(pack(fields)), logits)

    def test_absolute_observation_coordinates(self):
        config = Config(n_agents=3, min_agents=3, n_targets=4, min_targets=4)
        world = World(config)
        world.reset(7)
        model = TargetAllocationActorCritic(4, 3, actor_absolute_positions=True)
        obs = torch.as_tensor(model.observation(world))
        drones = obs[:, 3:18].reshape(3, 3, 5)
        expected = torch.as_tensor(world.pos/config.size, dtype=obs.dtype)
        torch.testing.assert_close(drones[..., :2], expected[None].expand(3, -1, -1))

    def test_whole_checkpoint_resizes(self):
        model = TargetAllocationActorCritic(5, 5, actor_absolute_positions=True)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'actor.pt'
            save_checkpoint(path, model, {})
            for n, t in [(1, 1), (2, 3), (5, 5), (8, 12)]:
                restored = model_from_checkpoint(path, Config(n_agents=n, min_agents=n,
                                                             n_targets=t, min_targets=t))
                obs = pack(example(n, t))
                actual = restored.actor_logits(obs)
                self.assertEqual(actual.shape, (2, t))
                self.assertTrue(torch.isfinite(actual).all())
                torch.testing.assert_close(actual, model.actor_logits(obs, n_agents=n, n_targets=t))
                for key, value in model.state_dict().items():
                    torch.testing.assert_close(value, restored.state_dict()[key])
                world = World(Config(n_agents=n, min_agents=n, n_targets=t, min_targets=t))
                world.reset(seed=7)
                observation = torch.as_tensor(restored.observation(world), dtype=torch.float32)
                _, info = restored.act(observation, deterministic=True)
                self.assertEqual(info['probs'].shape, (n, t))
                self.assertTrue(torch.isfinite(info['probs']).all())
                torch.testing.assert_close(info['probs'].sum(-1), torch.ones(n))

    def test_permutations(self):
        model = TargetAllocationActorCritic(4, 3, actor_absolute_positions=True)
        fields = example(3, 4)
        m, d, t, p, identity, prev, v = fields
        dp, tp = torch.tensor([2, 0, 1]), torch.tensor([3, 1, 0, 2])
        changed = [m, d[:, dp], t[:, tp], p[:, tp][:, :, dp], identity[:, dp],
                   prev[:, tp][:, :, dp], v[:, dp]]
        torch.testing.assert_close(model.actor_logits(pack(changed)),
                                   model.actor_logits(pack(fields))[:, tp])

    def test_padding_and_ignored_fields(self):
        model = TargetAllocationActorCritic(3, 2, actor_absolute_positions=True)
        fields = example(2, 3)
        expected = model.actor_logits(pack(fields))
        m, d, t, p, identity, prev, v = fields
        m[:, 1:] = 999
        d[..., 4] = 999
        torch.testing.assert_close(model.actor_logits(pack(fields)), expected)
        padded = [m, torch.nn.functional.pad(d, (0, 0, 0, 2)),
                  torch.nn.functional.pad(t, (0, 0, 0, 2)),
                  torch.nn.functional.pad(p, (0, 2, 0, 2)),
                  torch.nn.functional.pad(identity, (0, 2)),
                  torch.nn.functional.pad(prev, (0, 2, 0, 2)),
                  torch.nn.functional.pad(v, (0, 0, 0, 2))]
        padded[1][:, 2:, :2] = 999
        padded[6][:, 2:] = 999
        torch.testing.assert_close(model.actor_logits(pack(padded), n_agents=4, n_targets=5)[:, :3], expected)

    def test_gradients_and_prior_intent(self):
        model = TargetAllocationActorCritic(3, 2, actor_absolute_positions=True)
        fields = example(2, 3)
        before = model.actor_logits(pack(fields))
        fields[3][:, 0, 1] += 10
        fields[5][:, 1, 0] += 10
        after = model.actor_logits(pack(fields))
        self.assertGreater((after - before).abs().max().item(), 1e-7)
        after.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            and p.grad.abs().sum() > 0 for p in model.actor_body.parameters()))

    def test_duplicate_messages_and_empty_peers(self):
        layer = PeerCrossAttention(16)
        query, peer = torch.randn(2, 3, 16), torch.randn(2, 3, 1, 16)
        one = layer.aggregate(query, peer, torch.ones(2, 3, 1))
        two = layer.aggregate(query, peer.repeat(1, 1, 2, 1), torch.ones(2, 3, 2))
        torch.testing.assert_close(two, 2 * one)
        torch.testing.assert_close(layer.aggregate(query, peer, torch.zeros(2, 3, 1)), torch.zeros_like(one))

    def test_no_targets_fallback_and_invalid_width(self):
        model = TargetAllocationActorCritic(3, 2)
        fields = example(2, 3)
        fields[2].zero_()
        probabilities = model.distributions(pack(fields)).probs
        torch.testing.assert_close(probabilities, torch.tensor([[1., 0., 0.], [1., 0., 0.]]))
        with self.assertRaises(ValueError):
            model.actor_logits(pack(fields)[..., :-1])

    def test_training_default(self):
        config = Config(n_agents=2, min_agents=2, n_targets=3, min_targets=3, horizon=4)
        model, _, _, _ = train_target_allocation(config, 24, n_envs=2, rollout_steps=4, epochs=1,
                                    critic_epochs=1, eval_interval=0, algorithm='target_coma')
        self.assertEqual(model.architecture, 'target_allocation')
        self.assertTrue(model.actor_absolute_positions)
        self.assertEqual(model.actor_body.query_encoder[0].in_features, 14)
        self.assertEqual(model.training_settings['actor_coordinates'], 'absolute')
        self.assertFalse(model.training_settings['commit_target'])
        self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))


if __name__ == '__main__':
    unittest.main()
