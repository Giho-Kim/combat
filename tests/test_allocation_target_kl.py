import unittest
from unittest.mock import patch

import torch

import test_actor_decision_minibatches as fixtures
from pointmass_rl.final_mission_ppo import _coma_update, _optimizers, _ppo_update


class TargetKLTests(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.ActorDecisionMinibatchTests()
        fixture.setUp()
        self.model, self.batch, self.probability = fixture.model, fixture.batch, fixture.probability
        self.model.training_settings['target_kl'] = .03

    def test_coma_critic_fits_even_when_actor_stops_before_first_step(self):
        self.batch['logp'] = self.batch['logp'] - 1.
        actor = {k: v.clone() for k, v in self.model.actor_body.state_dict().items()}
        head = {k: v.clone() for k, v in self.model.target_head.state_dict().items()}
        critic = self.model.q_body.selected_embedding.detach().clone()
        metrics = _coma_update(self.model, _optimizers(self.model), self.batch, self.probability,
                               epochs=3, minibatch_size=2)
        self.assertEqual(metrics['actor_early_stopped'], 1)
        self.assertEqual(metrics['actor_optimizer_steps'], 0)
        self.assertGreater(metrics['actor_stop_kl'], .03)
        for k,v in self.model.actor_body.state_dict().items():
            torch.testing.assert_close(v,actor[k],rtol=0,atol=0)
        for k,v in self.model.target_head.state_dict().items():
            torch.testing.assert_close(v,head[k],rtol=0,atol=0)
        self.assertFalse(torch.equal(critic,self.model.q_body.selected_embedding))

    def test_stop_skips_all_remaining_actor_epochs(self):
        original = self.model.evaluate_actions
        calls = 0
        def evaluated(*args):
            nonlocal calls
            logp, entropy = original(*args)
            calls += 1
            # Simulate a policy that crossed the limit after the first update.
            return (logp if calls == 1 else logp + 2.), entropy
        optimizers = _optimizers(self.model)
        with patch.object(self.model,'evaluate_actions',side_effect=evaluated), \
             patch.object(optimizers[0],'step',wraps=optimizers[0].step) as step:
            metrics = _ppo_update(self.model,optimizers,self.batch,epochs=5,minibatch_size=2)
        self.assertEqual(step.call_count,1)
        self.assertEqual(calls,2)
        self.assertEqual(metrics['actor_optimizer_steps'],1)
        self.assertEqual(metrics['actor_early_stopped'],1)

    def test_kl_ignores_nondecision_rows_and_is_optional(self):
        self.model.training_settings['actor_minibatches'] = 'all_rollout_rows'
        self.batch['logp'][~self.batch['decision']] -= 2.
        for target in (.03,None):
            # Negligible learning rate isolates the masking/disabled behavior.
            self.model.training_settings['target_kl'] = target
            metrics = _ppo_update(self.model,_optimizers(self.model,1e-10),self.batch,
                                  epochs=2,minibatch_size=6)
            if target is not None:
                self.assertEqual(metrics['actor_early_stopped'],0)
                self.assertEqual(metrics['actor_optimizer_steps'],2)
            else:
                self.assertNotIn('actor_early_stopped',metrics)


if __name__ == '__main__':unittest.main()
