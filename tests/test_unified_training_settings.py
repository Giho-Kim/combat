from dataclasses import replace
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pointmass_rl.env import Config,World,final_mission_action
from pointmass_rl.exploration import ExplorationPPOActorCritic,PolygonExplorationWorld
from pointmass_rl.exploration_ppo import collect_physics_decisions,update_decisions
from pointmass_rl.final_mission_ppo import train_target_allocation,_optimizers,_value_loss
from pointmass_rl.minibatches import split_minibatches
from test_exploration_ppo import ScriptedOptions


class ShortWorld(ScriptedOptions):
    def step(self,action,probabilities):
        super().step(action,probabilities)
        done=self.t==5
        return self.observation(),7. if done else 0.,False,done,dict(team_return=7.)


class UnifiedTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(7)

    def fixture(self):
        config=replace(Config.load('configs/belief_exploration.json'),n_agents=2,min_agents=2,
            n_targets=2,min_targets=2,randomize_counts=False)
        template=PolygonExplorationWorld(config).reset(7)
        return config,template,ExplorationPPOActorCritic(hidden=16,absolute_positions=True)

    def test_horizons_and_service_duration(self):
        search=Config.load('configs/belief_exploration.json')
        allocation=Config.load('configs/target_allocation_semicircle_random_drones.json')
        self.assertEqual((search.horizon,allocation.horizon),(1500,300))
        self.assertEqual((search.dt,allocation.dt),(1.,1.))
        self.assertEqual(search.service_steps_per_unit,60)
        world=World(replace(allocation,n_agents=1,min_agents=1,n_targets=1,min_targets=1,
            randomize_counts=False,randomize_target_composition=False,formation_layout='legacy'))
        world.reset(7);world.pos[0]=world.targets[0]
        world.target_type[0]=2;world.target_work_units[0]=1
        for _ in range(59):world.step(final_mission_action(np.array([0])))
        self.assertTrue(world.agent_active[0]);self.assertEqual(world.target_work_units[0],1)
        world.step(final_mission_action(np.array([0])))
        self.assertFalse(world.agent_active[0]);self.assertEqual(world.target_work_units[0],0)

    def test_minibatch_count_and_complete_coverage(self):
        for size in [0,1,17,101,2400,12000]:
            order=torch.arange(size)
            batches=split_minibatches(order,256,32)
            self.assertEqual(len(batches),min(size,32))
            if size:
                torch.testing.assert_close(torch.cat(batches),order)
                self.assertLessEqual(max(map(len,batches))-min(map(len,batches)),1)
        self.assertEqual([len(b) for b in split_minibatches(torch.arange(7),3)],[3,3,1])

    def test_fixed_physics_collection_resets_and_bootstraps_without_reward_leak(self):
        config,template,model=self.fixture();world=ShortWorld(config,template);state={}
        def value(obs):return torch.full((len(obs['time']),),5.)
        with patch.object(model,'state_value',side_effect=value):
            samples,episodes,steps=collect_physics_decisions(model,[world],np.random.default_rng(7),8,state)
            self.assertEqual(steps,16);self.assertEqual(world.t,3);self.assertEqual(len(episodes),1)
            self.assertEqual(len(state['critic_samples']),8)
            expected=[5.,5.,5+2*.97**4,5+2*.97**4,5+2*.97]
            np.testing.assert_allclose(sorted(s['return'] for s in samples),expected,rtol=1e-6)
            self.assertAlmostEqual(samples[0]['advantage'],2*.97**4,places=5)
            self.assertTrue(all(s['obs']['decision'][s['agent']] for s in samples))
            _,episodes,steps=collect_physics_decisions(model,[world],np.random.default_rng(8),2,state)
            self.assertEqual(steps,4);self.assertEqual(world.t,0);self.assertEqual(len(episodes),1)

    def test_gae_matches_allocation_physical_step_calculation(self):
        from pointmass_rl.final_mission_ppo import _advantages
        config,template,model=self.fixture();state={}
        with patch.object(model,'state_value',side_effect=lambda obs:torch.full((len(obs['time']),),5.)):
            samples,_,_=collect_physics_decisions(model,[ShortWorld(config,template)],np.random.default_rng(7),8,state)
        rewards=np.array([[0],[0],[0],[0],[7],[0],[0],[0]],dtype=np.float32)
        done=np.array([[0],[0],[0],[0],[1],[0],[0],[0]],dtype=np.float32)
        values=np.full_like(rewards,5.)
        advantage,returns=_advantages(rewards,values,values,done,gamma=1.,gae_lambda=.97)
        np.testing.assert_allclose([s['return'] for s in state['critic_samples']],returns[:,0])
        for sample in samples:
            self.assertAlmostEqual(sample['advantage'],float(advantage[sample['step'],0]))

    def test_critic_learns_on_a_rollout_without_actor_decisions(self):
        config,template,model=self.fixture();world=ShortWorld(config,template);state={}
        rng=np.random.default_rng(7)
        collect_physics_decisions(model,[world],rng,1,state)
        samples,_,_=collect_physics_decisions(model,[world],rng,1,state)
        self.assertEqual(samples,[]);self.assertEqual(len(state['critic_samples']),1)
        optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
        before=model.q_head.weight.detach().clone()
        result=update_decisions(model,optimizer,samples,5,2,256,.001,.2,
            target_kl=5,num_minibatches=32,critic_samples=state['critic_samples'])
        self.assertEqual(result['actor_optimizer_steps'],0)
        self.assertEqual(result['critic_samples'],1)
        self.assertFalse(torch.equal(before,model.q_head.weight))

    def test_exploration_ppo_kl_stop_keeps_critic_epochs(self):
        config,template,model=self.fixture()
        samples,_,_=collect_physics_decisions(model,[ShortWorld(config,template)],
            np.random.default_rng(7),8,{})
        for sample in samples:sample['old_logp']-=10
        optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
        with patch.object(optimizer,'step',wraps=optimizer.step) as step:
            metrics=update_decisions(model,optimizer,samples,5,10,256,.001,.2,target_kl=5,num_minibatches=2)
        self.assertEqual(step.call_count,20)
        self.assertEqual(metrics['actor_optimizer_steps'],0)
        self.assertEqual(metrics['actor_early_stopped'],1)

    def test_allocation_ppo_independent_epoch_counts_and_minibatches(self):
        config=Config(n_agents=2,min_agents=2,n_targets=2,min_targets=2,horizon=4)
        calls={};order=[]
        def optimizers(*args,**kwargs):
            actor,critic=_optimizers(*args,**kwargs)
            for name,optimizer in [('actor',actor),('critic',critic)]:
                original=optimizer.step
                def step(*args,_name=name,_step=original,**kwargs):
                    calls[_name]=calls.get(_name,0)+1
                    order.append(_name)
                    return _step(*args,**kwargs)
                optimizer.step=step
            return actor,critic
        with patch('pointmass_rl.final_mission_ppo._optimizers',side_effect=optimizers):
            model,_,_,_=train_target_allocation(config,16,n_envs=2,rollout_steps=4,epochs=5,
                critic_epochs=10,num_minibatches=2,eval_interval=0,algorithm='target_allocation',
                target_coma_critic='value',actor_decision_minibatches=True,target_kl=5)
        self.assertEqual(calls,dict(actor=10,critic=20))
        self.assertEqual(order,['critic']*20+['actor']*10)
        self.assertEqual(model.training_settings['num_minibatches'],2)
        self.assertFalse(model.training_settings['value_normalization'])
        self.assertIsNone(model.training_settings['value_clipping'])
        self.assertEqual(model.training_settings['max_grad_norm'],10.)

    def test_allocation_value_loss_is_unclipped_raw_huber(self):
        from types import SimpleNamespace
        model=SimpleNamespace(training_settings=dict(value_normalization=False,value_clipping=None))
        values=torch.tensor([50.,-30.,500.],requires_grad=True)
        returns=torch.tensor([100.,-50.,-500.])
        active=torch.tensor([True,True,False])
        actual=_value_loss(model,values,torch.zeros(3),returns,active)
        expected=torch.nn.functional.huber_loss(values[:2],returns[:2],delta=10.)
        torch.testing.assert_close(actual,expected)
        actual.backward()
        torch.testing.assert_close(values.grad,torch.tensor([-5.,5.,0.]))


if __name__=='__main__':unittest.main()
