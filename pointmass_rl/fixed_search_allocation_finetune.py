"""Freeze the search policy and adapt allocation on its actual handoff states."""
import argparse
import csv
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from dataclasses import replace

import numpy as np
import torch

from .fixed_handoff_finetune import FixedHandoffWorld, snapshot
from .search_final_mission import FrozenPolicies
from .belief_training import ExplorationRevisitGuard, _write_csv
from .env import Config
from .final_mission_ppo import (allocated_actions, scheduled_action, _model_critic_state,
    _batch, _td_lambda_returns, _coma_update, _optimizers, model_from_checkpoint, save_checkpoint)

WORKER = {}

class AllocationTrainingWorld(FixedHandoffWorld):
    override_raw = None

    def _allocate(self, model):
        if self.override_raw is not None:
            return self.override_raw.copy()
        return super()._allocate(model)

    def switch_all(self):
        switching = self._world.agent_active & ~self.final_mission_agent
        self.final_mission_agent[switching] = True
        for i in np.flatnonzero(switching):
            self.navigation[i] = None
            self.chosen[i] = -1
        if switching.any():
            self.event += 1


def initialize(exploration, allocation, config, handoff):
    torch.set_num_threads(1)
    policies = FrozenPolicies(exploration, allocation, config)
    WORKER.update(policies=policies, config=config, handoff=handoff)


@torch.no_grad()
def collect(task):
    weights, seed, deterministic = task
    policies, config = WORKER['policies'], WORKER['config']
    model = policies.allocation
    model.load_state_dict({k:torch.from_numpy(v) for k,v in weights.items()})
    torch.manual_seed(seed)
    world = AllocationTrainingWorld(config)
    world.reset(seed)
    guard = ExplorationRevisitGuard(world)
    switch_step = config.horizon-WORKER['handoff']
    while not world.done and world._world.t < switch_step:
        action, probs = policies.explore(world, guard)
        world.step(action, probs, np.zeros(world.n,bool), model)
    assert world._world.t == switch_step
    discovered_at_handoff = world.metrics()['discovered_value']
    world.switch_all()
    rows, rewards, values = [], [], []
    while not world.done:
        view = world.view.refresh()
        state = _model_critic_state(model, view, world.schedule)
        if deterministic:
            world.override_raw = None
        else:
            action, traces = allocated_actions(model, [view], [world.schedule])
            trace = traces[0]
            active = view.agent_active.copy()
            trace['decision'] &= bool(view.target_exists.any())
            joint = np.where(active, action['target'][0], 0)
            q = float(model.target_joint_q(torch.tensor(state)[None],torch.tensor(joint)[None])[0])
            raw = action['target'][0].copy()
            raw[~(active & view.target_exists[raw])] = -1
            world.override_raw = raw
            rows.append(dict(state=state,obs=trace['obs'][0],action=joint,
                logp=trace['logp'][0],mask=trace['action_mask'][0],
                decision=trace['decision'][0],active=active,probs=trace['probs'][0]))
            values.append(q)
        reward,_ = world.step(np.zeros(world.n,dtype=int),
            np.eye(world.action_count,dtype=np.float32)[np.zeros(world.n,dtype=int)],
            np.zeros(world.n,bool),model)
        rewards.append(reward)
    if rows:
        next_q=np.r_[values[1:],0.][:,None]
        done=np.zeros((len(rows),1),np.float32);done[-1]=1
        targets=_td_lambda_returns(np.array(rewards,np.float32)[:,None],next_q,done,1.,.97)[:,0]
        for row,target in zip(rows,targets):row['return']=float(target)
    metrics=dict(seed=seed,**world.metrics(),handoff_step=switch_step,
        discovered_at_handoff=discovered_at_handoff,revisit_interventions=guard.interventions)
    return rows,metrics


def optimize(model, optimizers, rows, args, warmup):
    keys=lambda key:[r[key] for r in rows]
    n=model.n_agents
    batch=_batch(keys('obs'),keys('state'),keys('action'),keys('logp'),keys('mask'),
        np.zeros((len(rows),n),np.float32),keys('return'),keys('active'),keys('decision'),
        np.zeros(len(rows),np.float32))
    device=next(model.parameters()).device
    batch={k:v.to(device) for k,v in batch.items()}
    probs=torch.as_tensor(np.array(keys('probs')),device=device)
    metrics=_coma_update(model,optimizers,batch,probs,0 if warmup else args.epochs,args.minibatch_size)
    metrics.update(actor_samples=int(batch['decision'].sum()),critic_samples=len(rows),critic_warmup=int(warmup))
    return metrics


def parser():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--exploration',default='runs/fixed100_mass5_sources/exploration_mass5_2M.pt')
    p.add_argument('--allocation',default='runs/fixed100_mass5_sources/allocation_kl5_10M.pt')
    p.add_argument('--config',default='runs/fixed100_mass5_sources/config.json')
    p.add_argument('--out',default='runs/frozen_search_mass5_allocation_finetune')
    p.add_argument('--episodes',type=int,default=20000)
    p.add_argument('--horizon',type=int,default=1900)
    p.add_argument('--handoff',type=int,default=100)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--batch-episodes',type=int,default=8)
    p.add_argument('--eval-episodes',type=int,default=30)
    p.add_argument('--eval-interval',type=int,default=128)
    p.add_argument('--warmup',type=int,default=128)
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--critic-epochs',type=int,default=10)
    p.add_argument('--minibatch-size',type=int,default=256)
    p.add_argument('--learning-rate',type=float,default=1e-4)
    p.add_argument('--target-kl',type=float,default=5.)
    p.add_argument('--seed',type=int,default=7)
    p.add_argument('--device',default='cuda')
    return p


def main():
    args=parser().parse_args()
    if min(args.episodes,args.horizon,args.handoff,args.workers,args.batch_episodes,args.eval_episodes,
           args.eval_interval,args.epochs,args.critic_epochs,args.minibatch_size)<=0 or args.handoff>=args.horizon:
        raise ValueError('Invalid episode or phase sizes')
    torch.set_num_threads(1);torch.manual_seed(args.seed)
    config=replace(Config.load(args.config),horizon=args.horizon)
    known=replace(config,mode='known',belief_exploration_only=False,horizon=args.handoff)
    model=model_from_checkpoint(args.allocation,known,device=args.device)
    model.requires_grad_(True)
    model.target_q_body.requires_grad_(False)
    if hasattr(model,'target_q_head'):model.target_q_head.requires_grad_(False)
    model.training_settings.update(critic_epochs=args.critic_epochs,critic_minibatch_size=args.minibatch_size,
        actor_minibatches='decision_rows_only',target_kl=args.target_kl,entropy_coef=.001,
        policy_clipping=.2,actor_sample_mode='all',learning_rate=args.learning_rate,
        actor_learning_rate=args.learning_rate,critic_learning_rate=args.learning_rate)
    optimizers=_optimizers(model,args.learning_rate)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False);config.save(out/'config.json')
    metadata=dict(vars(args),episodes_done=0,trained='allocation actor and Q only',
        exploration_sha256=hashlib.sha256(Path(args.exploration).read_bytes()).hexdigest(),
        allocation_initial_sha256=hashlib.sha256(Path(args.allocation).read_bytes()).hexdigest(),
        frozen='mass5 2M search actor; deterministic score+deadline+revisit guard in training and evaluation',
        allocation_training='stochastic; same Dubins/service physics and feasible-action mask as evaluation; no score resolver',
        allocation_evaluation='deterministic score resolver',target='physical-step TD-lambda=.97 gamma=1 over the complete allocation phase')
    updates,episodes,evaluations=[],[],[];best=-np.inf
    rng=np.random.default_rng(args.seed)
    def save(name):
        save_checkpoint(out/name,model,metadata.copy())
        (out/'training_metadata.json').write_text(json.dumps(metadata,indent=2))
    def evaluate(pool):
        nonlocal best
        results=list(pool.map(collect,[(snapshot(model),10000+i,True) for i in range(args.eval_episodes)]))
        records=[r for _,r in results]
        row=dict(episodes=metadata['episodes_done'],team_return=float(np.mean([r['team_return'] for r in records])))
        evaluations.append(row);_write_csv(out/'training_evaluations.csv',evaluations)
        _write_csv(out/f"eval_{metadata['episodes_done']}_per_seed.csv",records)
        print('Eval',row,flush=True)
        if row['team_return']>best:best=row['team_return'];save('best.pt')
    save('checkpoint_0.pt')
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn'),
        initializer=initialize,initargs=(args.exploration,args.allocation,config,args.handoff)) as pool:
        evaluate(pool)
        while metadata['episodes_done']<args.episodes:
            done=metadata['episodes_done'];count=min(args.batch_episodes,args.episodes-done,args.eval_interval-done%args.eval_interval)
            results=list(pool.map(collect,[(snapshot(model),int(s),False) for s in rng.integers(0,2**30,size=count)]))
            rows=[r for rs,_ in results for r in rs]
            metrics=optimize(model,optimizers,rows,args,done<args.warmup)
            metadata['episodes_done']+=count
            row=dict(episodes=metadata['episodes_done'],team_return=float(np.mean([r['team_return'] for _,r in results])),**metrics)
            updates.append(row);episodes.extend(dict(update=metadata['episodes_done'],**r) for _,r in results)
            _write_csv(out/'training_updates.csv',updates);_write_csv(out/'training_episodes.csv',episodes)
            print('Update',row,flush=True);save('latest.pt')
            if metadata['episodes_done']%args.eval_interval==0:
                save(f"checkpoint_{metadata['episodes_done']}.pt");evaluate(pool)
        if evaluations[-1]['episodes']!=metadata['episodes_done']:evaluate(pool)
    save('final.pt')

if __name__=='__main__':main()
