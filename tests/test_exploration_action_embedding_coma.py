from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from pointmass_rl.belief_policy import BeliefActorCritic, stack_observations
from pointmass_rl.belief_training import (
    GUARDED_EXPLORATION_RESOLVER, load_belief_checkpoint, make_model,
    save_belief_checkpoint, train_belief, update_action_embedding_model,
)
from pointmass_rl.env import Config
from pointmass_rl.exploration import PolygonExplorationWorld
from pointmass_rl.exploration_ppo import evaluate_exploration


class ExplorationActionEmbeddingCOMATests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        self.config = replace(Config.load('configs/belief_exploration.json'),
            n_agents=5, n_targets=5, randomize_counts=False, belief_grid=2,
            belief_integration_order=8, horizon=3)
        self.obs = stack_observations([PolygonExplorationWorld(self.config).reset(seed)
                                       for seed in (17, 18)])
        self.model = make_model(self.config, hidden=16, critic_action_embedding=True)
        self.obs['mask'][..., 2:] = False
        self.probability = self.model.distribution(self.obs).probs.detach()
        self.action = self.model.distribution(self.obs).sample()

    def test_actor_shaped_inputs_and_selected_pairs_only(self):
        self.assertEqual(self.model.actor_body.query_encoder[0].in_features, 24)
        self.assertEqual(self.model.actor_body.peer_encoder[0].in_features, 7)
        body = self.model.q_body
        self.assertEqual(body.query_encoder[0].in_features, 24)
        self.assertIsNone(body.peer_encoder)
        self.assertFalse(body.pool_time_concat)
        self.assertEqual(body.team_encoder[0].in_features,16)
        pairs, valid = body.encode_observation(self.obs)
        captures = []
        hook = body.pair_context.register_forward_pre_hook(
            lambda module, args: captures.append(args[0].detach().clone()))
        try:
            self.model.joint_q(self.obs, self.action)
        finally:
            hook.remove()
        selected = torch.nn.functional.one_hot(self.action, 4).flatten(1).bool() & valid
        expected = (pairs+selected[..., None]*body.selected_embedding).masked_fill(~valid[..., None], 0)
        torch.testing.assert_close(captures[0], expected)

    def test_cached_coma_matches_brute_force(self):
        with torch.no_grad():
            expected = BeliefActorCritic.advantages(self.model, self.obs, self.action, self.probability)
            actual = self.model.advantages(self.obs, self.action, self.probability)
        torch.testing.assert_close(actual, expected)
        self.obs['decision'][:, 1] = False
        self.assertTrue((self.model.advantages(self.obs, self.action, self.probability)[:, 1] == 0).all())

    def test_actor_and_q_updates_are_separate(self):
        target = deepcopy(self.model).requires_grad_(False)
        actor_parameters = list(self.model.actor_body.parameters())+list(self.model.actor_head.parameters())
        critic_parameters = list(self.model.q_body.parameters())+list(self.model.q_head.parameters())
        optimizers = (torch.optim.Adam(actor_parameters, lr=.001),
                      torch.optim.Adam(critic_parameters, lr=.001))
        old_logp = self.model.distribution(self.obs).log_prob(self.action).detach()
        before = [p.detach().clone() for p in actor_parameters]
        embedding_before = self.model.q_body.selected_embedding.detach().clone()
        update_action_embedding_model(self.model, target, optimizers, self.obs, self.action,
            old_logp, self.probability, torch.tensor([1., 2.]), 0, 1, 2, .001, .2)
        for p, expected in zip(actor_parameters, before):
            torch.testing.assert_close(p, expected, rtol=0, atol=0)
        self.assertFalse(torch.equal(embedding_before, self.model.q_body.selected_embedding))
        critic_before = [p.detach().clone() for p in critic_parameters]
        update_action_embedding_model(self.model, target, optimizers, self.obs, self.action,
            old_logp, self.probability, torch.tensor([1., 2.]), 1, 0, 2, .001, .2)
        for p, expected in zip(critic_parameters, critic_before):
            torch.testing.assert_close(p, expected, rtol=0, atol=0)
        self.assertTrue(any(not torch.equal(p, expected) for p, expected in zip(actor_parameters, before)))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'q.pt'
            save_belief_checkpoint(path, self.model, target, self.config, {}, optimizers)
            loaded, _, payload = load_belief_checkpoint(path)
            torch.testing.assert_close(loaded.joint_q(self.obs, self.action),
                                       self.model.joint_q(self.obs, self.action))
            self.assertIn('actor_optimizer_state_dict', payload)
            self.assertIn('critic_optimizer_state_dict', payload)
            self.assertFalse(payload['training_settings']['shared_optimizer'])
            self.assertEqual(payload['training_settings']['critic_attention'],
                             'all_drone_candidate_self_attention')
            self.assertEqual(payload['training_settings']['critic_action_encoding'],
                             'selected_pair_vector_before_self_attention')
            self.assertFalse(payload['training_settings']['critic_pool_time_concat'])

    def test_kl_stop_preserves_actor_and_keeps_critic_training(self):
        target = deepcopy(self.model).requires_grad_(False)
        actor = list(self.model.actor_body.parameters())+list(self.model.actor_head.parameters())
        critic = list(self.model.q_body.parameters())+list(self.model.q_head.parameters())
        optimizers = (torch.optim.Adam(actor, lr=.0005), torch.optim.Adam(critic, lr=.0005))
        old_logp = self.model.distribution(self.obs).log_prob(self.action).detach()-3.
        before = [p.detach().clone() for p in actor]
        q_before = self.model.q_body.selected_embedding.detach().clone()
        metrics = update_action_embedding_model(self.model, target, optimizers, self.obs,
            self.action, old_logp, self.probability, torch.tensor([1.,2.]),
            5, 1, 2, .001, .2, target_kl=5.)
        self.assertEqual(metrics['actor_early_stopped'], 1)
        self.assertEqual(metrics['actor_optimizer_steps'], 0)
        self.assertGreater(metrics['actor_stop_kl'], 5.)
        self.assertFalse(torch.equal(q_before, self.model.q_body.selected_embedding))
        for p, expected in zip(actor, before):
            torch.testing.assert_close(p, expected, rtol=0, atol=0)

    def test_actor_minibatches_count_individual_drone_choices(self):
        self.obs['decision'][:] = False
        self.obs['decision'][0, :1] = True
        self.obs['decision'][1, :3] = True
        actor = list(self.model.actor_body.parameters())+list(self.model.actor_head.parameters())
        critic = list(self.model.q_body.parameters())+list(self.model.q_head.parameters())
        optimizers = (torch.optim.Adam(actor, lr=.0005), torch.optim.Adam(critic, lr=.0005))
        target = deepcopy(self.model).requires_grad_(False)
        for width, count, expected_steps in ((1, None, 4), (32, 3, 3)):
            distribution = self.model.distribution(self.obs)
            result = update_action_embedding_model(self.model, target, optimizers, self.obs,
                self.action, distribution.log_prob(self.action).detach(),
                distribution.probs.detach(), torch.tensor([1., 2.]),
                1, 0, width, .001, .2, num_minibatches=count)
            self.assertEqual(result['decision_samples'], 4)
            self.assertEqual(result['actor_optimizer_steps'], expected_steps)

    def test_drone_minibatch_gradient_matches_mean_of_all_valid_choices(self):
        # Unequal decision counts and >32 choices exercise weighted accumulation.
        batch = {key: value[torch.arange(16) % 2].clone() for key, value in self.obs.items()}
        batch['time'] = torch.linspace(0., 1., 16).reshape_as(batch['time'])
        batch['decision'] = torch.arange(5)[None] <= torch.arange(16)[:, None] % 5
        self.assertGreater(int(batch['decision'].sum()), 32)
        actions = self.action[torch.arange(16) % 2]
        reference = deepcopy(self.model)
        target = deepcopy(self.model).requires_grad_(False)
        actor = list(self.model.actor_body.parameters())+list(self.model.actor_head.parameters())
        critic = list(self.model.q_body.parameters())+list(self.model.q_head.parameters())
        reference_actor = list(reference.actor_body.parameters())+list(reference.actor_head.parameters())
        optimizers = (torch.optim.SGD(actor, lr=.01), torch.optim.SGD(critic, lr=.01))
        ref_optimizer = torch.optim.SGD(reference_actor, lr=.01)
        distribution = self.model.distribution(batch)
        old_logp, probs = distribution.log_prob(actions).detach(), distribution.probs.detach()

        def advantage(obs, *args):
            return obs['time'].reshape(-1, 1)+torch.arange(5, dtype=torch.float32)

        raw = advantage(batch)
        valid = batch['decision']
        normalized = (raw-raw[valid].mean())/(raw[valid].std(unbiased=False)+1e-5)
        dist = reference.distribution(batch)
        ratio = (dist.log_prob(actions)-old_logp).exp()
        loss = -(ratio*normalized)[valid].mean()-.001*dist.entropy()[valid].mean()
        ref_optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reference_actor, 10.)
        ref_optimizer.step()
        with patch.object(self.model, 'advantages', side_effect=advantage):
            result = update_action_embedding_model(self.model, target, optimizers, batch,
                actions, old_logp, probs, torch.zeros(16), 1, 0, 32, .001, .2,
                target_kl=5., num_minibatches=1)
        self.assertEqual(result['actor_optimizer_steps'], 1)
        self.assertAlmostEqual(result['actor_loss'], float(loss.detach()), places=6)
        for actual, expected in zip(actor, reference_actor):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)

    def test_no_decision_samples_still_fit_critic(self):
        self.obs['decision'][:] = False
        actor = list(self.model.actor_body.parameters())+list(self.model.actor_head.parameters())
        critic = list(self.model.q_body.parameters())+list(self.model.q_head.parameters())
        optimizers = (torch.optim.Adam(actor, lr=.0005), torch.optim.Adam(critic, lr=.0005))
        target = deepcopy(self.model).requires_grad_(False)
        before = [p.detach().clone() for p in actor]
        q_before = self.model.q_body.selected_embedding.detach().clone()
        distribution = self.model.distribution(self.obs)
        result = update_action_embedding_model(self.model, target, optimizers, self.obs,
            self.action, distribution.log_prob(self.action).detach(), distribution.probs.detach(),
            torch.tensor([1., 2.]), 5, 1, 2, .001, .2, num_minibatches=32)
        self.assertEqual(result['actor_optimizer_steps'], 0)
        self.assertEqual(result['decision_samples'], 0)
        self.assertFalse(torch.equal(q_before, self.model.q_body.selected_embedding))
        for actual, expected in zip(actor, before):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_training_loop_and_guarded_parallel_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)/'training'
            model, _, _, steps = train_belief(self.config, 32, run, n_envs=2, rollout_steps=2,
                epochs=1, critic_epochs=1, minibatch_size=2, eval_interval=0,
                checkpoint_interval=10, critic_action_embedding=True, device='cpu')
            self.assertGreaterEqual(steps, 32)
            self.assertTrue((run/'checkpoint_0.pt').exists())
            loaded, _, _ = load_belief_checkpoint(run/'latest.pt')
            torch.testing.assert_close(loaded.actor_logits(self.obs), model.actor_logits(self.obs))
            resolver = (GUARDED_EXPLORATION_RESOLVER,)
            serial = evaluate_exploration(model, self.config, 2, 10000, workers=1, resolvers=resolver)
            parallel = evaluate_exploration(model, self.config, 2, 10000, workers=2, resolvers=resolver)
            self.assertEqual(serial, parallel)

    def test_initial_evaluation_compares_score_only_and_no_resolver(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(PolygonExplorationWorld, 'entry_deadline_mask',
                             side_effect=AssertionError('No evaluation time mask')), \
                patch('pointmass_rl.belief_training.ExplorationRevisitGuard',
                      side_effect=AssertionError('No evaluation revisit guard')):
            _, _, rows, _ = train_belief(self.config, 1, directory, n_envs=1,
                rollout_steps=1, epochs=1, critic_epochs=1, minibatch_size=2,
                eval_interval=100, eval_episodes=1, eval_workers=1,
                critic_action_embedding=True, device='cpu')
            self.assertEqual([(row['agent_transitions'],row['policy']) for row in rows],
                             [(0,'none'),(0,'score')])
            _, _, payload = load_belief_checkpoint(Path(directory)/'best.pt')
            self.assertEqual(payload['metadata']['best_policy'],'score')
            self.assertEqual(payload['metadata']['evaluation_policies'],['none','score'])


if __name__ == '__main__':
    unittest.main()
