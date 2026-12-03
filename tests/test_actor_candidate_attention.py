from copy import deepcopy
from dataclasses import replace
import unittest

import torch

from pointmass_rl.attention_actor import AttentionActorBody,CandidateSelfAttention
from pointmass_rl.belief_policy import stack_observations
from pointmass_rl.env import Config
from pointmass_rl.exploration import ExplorationPPOActorCritic,PolygonExplorationWorld
from pointmass_rl.final_mission_target_actor import TargetAllocationActorCritic
from test_attention_actor import example,pack


class CandidateAttentionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(123)

    def test_variable_candidate_counts_and_permutation(self):
        layer=CandidateSelfAttention(16)
        for count in [0,1,3,9]:
            x=torch.randn(2,3,count,16)
            valid=torch.ones(2,3,count,dtype=torch.bool)
            y=layer(x,valid)
            self.assertEqual(y.shape,x.shape)
            self.assertTrue(torch.isfinite(y).all())
            permutation=torch.randperm(count)
            torch.testing.assert_close(layer(x[:,:,permutation],valid[:,:,permutation]),y[:,:,permutation])

    def test_padding_empty_rows_and_gradients(self):
        layer=CandidateSelfAttention(16)
        x=torch.randn(2,3,16,requires_grad=True)
        expected=layer(x)
        padded=torch.cat((x,torch.full((2,2,16),float('nan'))),1)
        valid=torch.tensor([[1,1,1,0,0],[1,1,1,0,0]],dtype=torch.bool)
        torch.testing.assert_close(layer(padded,valid)[:,:3],expected)
        empty=layer(padded,torch.zeros_like(valid))
        self.assertTrue(torch.isfinite(empty).all());self.assertEqual(empty.count_nonzero(),0)
        expected[0,0].square().sum().backward()
        self.assertGreater(x.grad[0,1:].abs().sum().item(),0)
        self.assertEqual(x.grad[1].count_nonzero(),0) # No mixing across drones/batches.

    def test_legacy_and_new_body_weights_restore_their_own_topology(self):
        old=AttentionActorBody(16,query_width=7,peer_width=5,time_embedding=False)
        new=AttentionActorBody(16,query_width=7,peer_width=5,time_embedding=False,candidate_attention=True)
        q,p=torch.randn(2,3,7),torch.randn(2,3,4,5)
        mask=torch.ones(2,3,4,dtype=torch.bool)
        new.load_state_dict(old.state_dict())
        self.assertIsNone(new.candidate_context)
        torch.testing.assert_close(new(q,p,mask),old(q,p,mask))
        new.enable_candidate_attention()
        expected=new(q,p,mask)
        old.load_state_dict(new.state_dict())
        self.assertIsNotNone(old.candidate_context)
        torch.testing.assert_close(old(q,p,mask),expected)

    def test_allocation_other_candidate_changes_focal_score(self):
        model=TargetAllocationActorCritic(4,3,actor_absolute_positions=True)
        fields=example(3,4);changed=deepcopy(fields)
        changed[2][:,1,:2]+=3
        legacy=deepcopy(model);legacy.actor_body.candidate_context=None
        torch.testing.assert_close(legacy.actor_logits(pack(fields))[:,0],legacy.actor_logits(pack(changed))[:,0])
        self.assertFalse(torch.allclose(model.actor_logits(pack(fields))[:,0],model.actor_logits(pack(changed))[:,0]))

    def test_exploration_candidate_padding_permutation_and_cross_candidate_effect(self):
        config=replace(Config.load('configs/belief_exploration.json'),n_agents=3,min_agents=3,
            n_targets=3,min_targets=3,randomize_counts=False)
        obs=stack_observations([PolygonExplorationWorld(config).reset(7)])
        obs={k:v.clone() for k,v in obs.items()}
        for key in ['beliefs','valid']:obs[key]=obs[key][:,:4].clone()
        for key in ['previous','previous_choice','mask']:obs[key]=obs[key][:,:,:4].clone()
        obs['mask'][:]=True
        model=ExplorationPPOActorCritic(hidden=16,absolute_positions=True)
        scores=model.actor_logits(obs)
        changed={k:v.clone() for k,v in obs.items()};changed['beliefs'][:,1,:2]+=3
        self.assertFalse(torch.allclose(scores[:,:,0],model.actor_logits(changed)[:,:,0]))
        permutation=torch.tensor([3,1,0,2]);changed={k:v.clone() for k,v in obs.items()}
        for key in ['beliefs','valid']:changed[key]=changed[key][:,permutation]
        for key in ['previous','previous_choice','mask']:changed[key]=changed[key][:,:,permutation]
        torch.testing.assert_close(model.actor_logits(changed),scores[:,:,permutation])
        padded={k:v.clone() for k,v in obs.items()}
        padded['beliefs']=torch.cat((padded['beliefs'],torch.full_like(padded['beliefs'][:,:2],999)),1)
        padded['valid']=torch.nn.functional.pad(padded['valid'],(0,2),value=False)
        for key in ['previous','previous_choice','mask']:
            padded[key]=torch.nn.functional.pad(padded[key],(0,2),value=False if key=='mask' else 0)
        torch.testing.assert_close(model.actor_logits(padded)[:,:,:4],scores)
        self.assertEqual(model.distribution(padded).probs[:,:,4:].count_nonzero(),0)
        model.actor_logits(padded).sum().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.actor_body.candidate_context.parameters()))


if __name__=='__main__':unittest.main()
