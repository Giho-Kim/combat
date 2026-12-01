"""Fine-tune the search actor/value with fixed handoff timing and allocation actor."""
import argparse
import csv
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

from .belief_policy import stack_observations
from .belief_training import ExplorationRevisitGuard, _write_csv, load_belief_checkpoint
from .env import Config
from .search_final_mission import FrozenPolicies, SearchFinalMissionWorld

WORKER = {}


class FixedHandoffWorld(SearchFinalMissionWorld):
    """Switch every active explorer on request, independently of target availability."""

    def admit(self, terminate):
        return np.asarray(terminate, dtype=bool) & self._world.agent_active & ~self.final_mission_agent


def initialize(exploration, allocation, config, handoff_seconds, method='mc', gae_lambda=.97):
    torch.set_num_threads(1)
    policies = FrozenPolicies(exploration, allocation, config)
    if not hasattr(policies.exploration, 'state_value'):
        raise ValueError('A PPO exploration checkpoint with state_value is required')
    if method == 'coma':
        policies.exploration = make_coma(policies.exploration, config).eval().requires_grad_(False)
    WORKER.update(policies=policies, config=config, handoff_seconds=handoff_seconds, method=method, gae_lambda=gae_lambda)


def make_coma(pretrained, config):
    from .belief_training import make_model
    model = make_model(config, critic_action_embedding=True)
    model.actor_body.load_state_dict(pretrained.actor_body.state_dict())
    model.actor_head.load_state_dict(pretrained.actor_head.state_dict())
    return model


def gae_targets(samples, trace_lambda):
    """Semi-Markov GAE over joint selection events; gamma=1, lambda per event.

    The final event receives all subsequent allocation rewards with no bootstrap.
    Each sample return is its complete undiscounted reward-to-go.
    """
    carry = 0.
    for index in reversed(range(len(samples))):
        sample = samples[index]
        following = samples[index+1] if index+1 < len(samples) else None
        segment_reward = sample['return'] - (following['return'] if following else 0.)
        next_value = following['old_value'] if following else 0.
        delta = segment_reward+next_value-sample['old_value']
        carry = delta+trace_lambda*carry
        sample['advantage'] = carry
        sample['value_target'] = carry+sample['old_value']


@torch.no_grad()
def collect_episode(task):
    weights, seed, deterministic = task
    policies = WORKER['policies']
    model = policies.exploration
    model.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
    torch.manual_seed(seed)
    config = WORKER['config']
    world = FixedHandoffWorld(config)
    world.reset(seed)
    guard = ExplorationRevisitGuard(world) if deterministic else None
    earned, samples, handoffs = 0., [], []
    while not world.done:
        remaining_seconds = (config.horizon-world._world.t)*config.dt
        terminate = (world._world.agent_active & ~world.final_mission_agent
                     if remaining_seconds <= WORKER['handoff_seconds'] else np.zeros(world.n, bool))
        stopping = world.admit(terminate)
        obs = world.observation()
        mask, decision = world.action_mask()
        learn = decision & world._world.agent_active & ~world.final_mission_agent & ~stopping
        if decision.any():
            if deterministic:
                mask &= world.entry_deadline_mask()
            batch = stack_observations([obs])
            distribution = Categorical(logits=model.actor_logits(batch)[0].masked_fill(
                ~torch.as_tensor(mask), -torch.inf))
            action = distribution.probs.argmax(-1) if deterministic else distribution.sample()
            probabilities = distribution.probs.numpy()
            if learn.any() and not deterministic:
                samples.append(dict(obs=obs, action=action.numpy(), mask=mask.copy(), learn=learn.copy(),
                    old_logp=distribution.log_prob(action).numpy(), old_probs=probabilities.copy(),
                    old_value=0. if WORKER['method'] == 'coma' else float(model.state_value(batch)[0]),
                    prefix=earned))
            action = action.numpy()
            if deterministic:
                action, probabilities = policies.explore(world, guard)
        else:
            action = mask.argmax(-1)
            probabilities = np.eye(world.action_count, dtype=np.float32)[action]
        before = world.final_mission_agent.copy()
        reward, _ = world.step(action, probabilities, terminate, policies.allocation)
        new = world.final_mission_agent & ~before
        if new.any():
            handoffs.append(dict(step=world._world.t-1, count=int(new.sum()),
                early_forced=remaining_seconds > WORKER['handoff_seconds']))
        earned += reward
    for sample in samples:
        sample['return'] = earned-sample.pop('prefix')
    if WORKER['method'] == 'gae':
        gae_targets(samples, WORKER['gae_lambda'])
    metrics = dict(seed=int(seed), **world.metrics(),
        early_forced_handoffs=sum(h['count'] for h in handoffs if h['early_forced']),
        handoff_steps=','.join(str(h['step']) for h in handoffs),
        handoff_count=sum(h['count'] for h in handoffs),
        revisit_interventions=guard.interventions if guard is not None else 0)
    return samples, metrics


def snapshot(model):
    return {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}


def update(model, actor_optimizer, critic_optimizer, samples, args):
    if not samples:
        return dict(decision_samples=0, actor_loss=0., value_loss=0., entropy=0.)
    device = next(model.parameters()).device
    if args.method == 'coma':
        return update_coma(model, actor_optimizer, critic_optimizer, samples, args)
    returns = torch.tensor([r.get('value_target', r['return']) for r in samples], dtype=torch.float32, device=device)
    old_values = torch.tensor([r['old_value'] for r in samples], dtype=torch.float32, device=device)
    # Fixed behavior-state baseline, before fitting the critic on this batch.
    advantages = (torch.tensor([r['advantage'] for r in samples], dtype=torch.float32, device=device)
                  if args.method == 'gae' else returns-old_values)
    multiplicities = torch.tensor([int(r['learn'].sum()) for r in samples], device=device)
    mean = (advantages*multiplicities).sum()/multiplicities.sum()
    variance = ((advantages-mean).square()*multiplicities).sum()/multiplicities.sum()
    advantages = (advantages-mean)/variance.sqrt().clamp_min(1e-6)
    actor_losses, value_losses, entropies = [], [], []
    kls, stopped, stop_kl = [], False, 0.
    for _ in range(args.critic_epochs):
        for ix in torch.randperm(len(samples), device=device).split(args.minibatch_size):
            selected = [samples[i] for i in ix.cpu().tolist()]
            obs = stack_observations([r['obs'] for r in selected], device=device)
            prediction = model.state_value(obs)
            loss = torch.nn.functional.huber_loss(prediction, returns[ix], delta=5.)
            critic_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.q_body.parameters())+list(model.q_head.parameters()), 1.)
            critic_optimizer.step()
            value_losses.append(float(loss.detach()))
    for _ in range(args.epochs):
        if stopped:
            break
        for ix in torch.randperm(len(samples), device=device).split(args.minibatch_size):
            selected = [samples[i] for i in ix.cpu().tolist()]
            obs = stack_observations([r['obs'] for r in selected], device=device)
            tensor = lambda key: torch.as_tensor(np.stack([r[key] for r in selected]), device=device)
            mask, learn = tensor('mask'), tensor('learn')
            dist = Categorical(logits=model.actor_logits(obs).masked_fill(~mask, -torch.inf))
            log_ratio = dist.log_prob(tensor('action'))-tensor('old_logp')
            ratio = log_ratio.exp()
            kl = float((ratio-1-log_ratio)[learn].mean().detach())
            if args.target_kl is not None and (not np.isfinite(kl) or kl > args.target_kl):
                stopped, stop_kl = True, kl
                break
            kls.append(kl)
            advantage = advantages[ix, None]
            objective = torch.minimum(ratio*advantage, ratio.clamp(1-args.policy_clip, 1+args.policy_clip)*advantage)
            entropy = dist.entropy()[learn].mean()
            loss = -objective[learn].mean()-args.entropy_coef*entropy
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite exploration PPO loss')
            actor_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.actor_body.parameters())+list(model.actor_head.parameters()), 1.)
            actor_optimizer.step()
            actor_losses.append(float(loss.detach()))
            entropies.append(float(entropy.detach()))
    return dict(decision_samples=len(samples), actor_loss=float(np.mean(actor_losses)) if actor_losses else 0.,
        value_loss=float(np.mean(value_losses)), entropy=float(np.mean(entropies)) if entropies else 0.,
        approx_kl=float(np.mean(kls)) if kls else 0., actor_early_stopped=int(stopped),
        actor_stop_kl=stop_kl, actor_optimizer_steps=len(actor_losses))


def update_coma(model, actor_optimizer, critic_optimizer, samples, args):
    from copy import deepcopy
    from .belief_training import update_action_embedding_model
    device = next(model.parameters()).device
    obs = stack_observations([s['obs'] for s in samples], device=device)
    tensor = lambda key: torch.as_tensor(np.stack([s[key] for s in samples]), device=device)
    obs['decision'] = tensor('learn')
    obs['mask'] = tensor('mask')
    target = deepcopy(model).requires_grad_(False)
    metrics = update_action_embedding_model(model, target, (actor_optimizer, critic_optimizer),
        obs, tensor('action'), tensor('old_logp'), tensor('old_probs'), tensor('return').float(),
        args.epochs, args.critic_epochs, args.minibatch_size, args.entropy_coef, args.policy_clip,
        target_kl=args.target_kl)
    metrics['value_loss'] = metrics['q_loss']
    return metrics


def parser():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--exploration', default='runs/belief_exploration_context_ppo/checkpoint_2012087.pt')
    p.add_argument('--allocation', default='runs/target_allocation_variable_aligned_basic_warmstart/best.pt')
    p.add_argument('--config', default='configs/belief_exploration.json')
    p.add_argument('--out', default='runs/belief_mass1_fixed100_finetune')
    p.add_argument('--resume', default=None)
    p.add_argument('--method', choices=('mc','gae','coma'), default='mc')
    p.add_argument('--gae-lambda', type=float, default=.97)
    p.add_argument('--critic-warmup-episodes', type=int, default=128)
    p.add_argument('--episodes', type=int, default=20000)
    p.add_argument('--handoff-seconds', type=float, default=100.)
    p.add_argument('--total-horizon', type=int, default=None)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--batch-episodes', type=int, default=8)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--learning-rate', type=float, default=1e-5)
    p.add_argument('--critic-learning-rate', type=float, default=1e-4)
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--critic-epochs', type=int, default=4)
    p.add_argument('--minibatch-size', type=int, default=16)
    p.add_argument('--entropy-coef', type=float, default=.001)
    p.add_argument('--policy-clip', type=float, default=.2)
    p.add_argument('--target-kl', type=float, default=5.)
    p.add_argument('--eval-interval', type=int, default=128)
    p.add_argument('--eval-episodes', type=int, default=30)
    p.add_argument('--eval-seed', type=int, default=10000)
    p.add_argument('--checkpoint-interval', type=int, default=128)
    return p


def main():
    args = parser().parse_args()
    if min(args.episodes, args.workers, args.batch_episodes, args.minibatch_size,
           args.epochs, args.critic_epochs, args.eval_interval, args.eval_episodes,
           args.checkpoint_interval, args.handoff_seconds) <= 0:
        raise ValueError('Episode counts, intervals, epochs and handoff time must be positive')
    config = Config.load(args.config)
    if args.total_horizon is not None:
        if args.total_horizon <= args.handoff_seconds/config.dt:
            raise ValueError('Total horizon must exceed the allocation phase')
        config = replace(config, horizon=args.total_horizon)
    if config.discount_gamma != 1.:
        raise ValueError('Fixed handoff fine-tuning requires undiscounted returns')
    if args.target_kl is not None and (not np.isfinite(args.target_kl) or args.target_kl <= 0):
        raise ValueError('target_kl must be finite and positive')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    model, _, source = load_belief_checkpoint(args.resume or args.exploration, config)
    if not hasattr(model, 'state_value'):
        raise ValueError('PPO exploration checkpoint required')
    if not 0 <= args.gae_lambda <= 1 or args.critic_warmup_episodes < 0:
        raise ValueError('Invalid GAE lambda or critic warmup')
    if args.method == 'coma' and not args.resume:
        model = make_coma(model, config)
    model.requires_grad_(True).to(args.device)
    actor = torch.optim.Adam(list(model.actor_body.parameters())+list(model.actor_head.parameters()),
                             lr=args.learning_rate, eps=1e-5)
    critic = torch.optim.Adam(list(model.q_body.parameters())+list(model.q_head.parameters()),
                              lr=args.critic_learning_rate, eps=1e-5)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=bool(args.resume))
    config.save(out/'config.json')
    rng = np.random.default_rng(args.seed)
    metadata = dict(vars(args), episodes_done=0, trained='exploration actor and state-value critic only',
        frozen='original pretrained allocation model; no learned handoff network',
        handoff=f'all active explorers switch when remaining <= {args.handoff_seconds:g} seconds; no early forced handoff or target availability/capacity admission',
        reward='actual target processing team score increments only; no discovery bonus',
        actor_advantage=dict(mc='MC return minus behavior V', gae='selection-event GAE, gamma=1, lambda per event', coma='MC-fitted Q minus counterfactual policy-weighted Q')[args.method],
        critic_initialization='fresh action-embedding Q' if args.method=='coma' else 'pretrained exploration V',
        allocation_rule='frozen deterministic allocation actor with score resolver and deadline mask',
        exploration_rule='training: stochastic with environment action mask only; evaluation: deterministic score_time_limit resolver plus ExplorationRevisitGuard',
        evaluation='fixed seeds; separate from random training episodes', gamma=1.)
    updates, episodes, evaluations = [], [], []
    if args.resume:
        actor.load_state_dict(source['optimizer_state_dict'])
        critic.load_state_dict(source['critic_optimizer_state_dict'])
        rng.bit_generator.state = source['numpy_rng_state']
        torch.set_rng_state(source['torch_rng_state'].cpu())
        metadata['episodes_done'] = source['metadata']['episodes_done']
        metadata['evaluation_protocol'] = 'score_time_limit_revisit_guard'
        for name, destination in [('training_updates.csv', updates), ('training_episodes.csv', episodes)]:
            with (out/name).open(newline='') as stream:
                destination.extend(dict(row) for row in csv.DictReader(stream)
                                   if int(row.get('update', row.get('episodes', 0))) <= metadata['episodes_done'])
        for row in episodes:
            row.setdefault('revisit_interventions', 0)
    best = -float('inf')
    def save(name):
        payload = dict(source)
        payload.update(architecture=model.architecture, state_dict=model.state_dict(), target_state_dict=model.state_dict(), config=asdict(config),
            metadata=metadata.copy(), optimizer_state_dict=actor.state_dict(),
            critic_optimizer_state_dict=critic.state_dict(), allocation_source=args.allocation,
            numpy_rng_state=rng.bit_generator.state, torch_rng_state=torch.get_rng_state())
        payload['training_settings'] = dict(source.get('training_settings', {}),
            update='fixed-handoff '+args.method,
            method=args.method, critic_warmup_episodes=args.critic_warmup_episodes)
        if args.method == 'coma':
            payload['training_settings'].update(critic='actor_shaped_pair_action_embedding_team_Q',
                critic_attention='actor_rule_same_candidate_peers', critic_action_encoding='selected_pair_embedding',
                critic_peer_token_width=7, critic_candidate_token_width=0,
                q_target='complete_episode_MC_return', shared_optimizer=False)
        temp = out/(name+'.tmp')
        torch.save(payload, temp)
        temp.replace(out/name)
        (out/'training_metadata.json').write_text(json.dumps(metadata, indent=2))
    def evaluate(pool):
        nonlocal best
        weights = snapshot(model)
        results = list(pool.map(collect_episode, [(weights, args.eval_seed+i, True) for i in range(args.eval_episodes)]))
        records = [row for _, row in results]
        row = dict(episodes=metadata['episodes_done'], eval_episodes=len(records),
            team_return=float(np.mean([r['team_return'] for r in records])),
            score_fraction=float(np.mean([r['score_fraction'] for r in records])))
        evaluations.append(row)
        _write_csv(out/'training_evaluations.csv', evaluations)
        _write_csv(out/f"eval_{metadata['episodes_done']}_per_seed.csv", records)
        print('Eval '+json.dumps(row), flush=True)
        if row['team_return'] > best:
            best = row['team_return']
            save('best.pt')
    if not args.resume:
        save('checkpoint_0.pt')
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn'),
            initializer=initialize, initargs=(args.exploration, args.allocation, config, args.handoff_seconds, args.method, args.gae_lambda)) as pool:
        evaluate(pool)
        next_eval = (metadata['episodes_done']//args.eval_interval+1)*args.eval_interval
        next_checkpoint = (metadata['episodes_done']//args.checkpoint_interval+1)*args.checkpoint_interval
        while metadata['episodes_done'] < args.episodes:
            count = min(args.batch_episodes, args.episodes-metadata['episodes_done'],
                        next_eval-metadata['episodes_done'], next_checkpoint-metadata['episodes_done'])
            weights = snapshot(model)
            results = list(pool.map(collect_episode, [(weights, int(seed), False)
                for seed in rng.integers(0, 2**30, size=count)]))
            samples = [sample for records, _ in results for sample in records]
            warmup = metadata['episodes_done'] < args.critic_warmup_episodes
            actor_epochs = args.epochs
            if warmup:
                args.epochs = 0
            diagnostics = update(model, actor, critic, samples, args)
            args.epochs = actor_epochs
            diagnostics['critic_warmup'] = int(warmup)
            metadata['episodes_done'] += count
            row = dict(episodes=metadata['episodes_done'],
                team_return=float(np.mean([r['team_return'] for _, r in results])), **diagnostics)
            updates.append(row)
            episodes.extend(dict(update=metadata['episodes_done'], **r) for _, r in results)
            _write_csv(out/'training_updates.csv', updates)
            _write_csv(out/'training_episodes.csv', episodes)
            print('Update '+json.dumps(row), flush=True)
            save('latest.pt')
            if metadata['episodes_done'] == next_checkpoint:
                save(f"checkpoint_{next_checkpoint}.pt")
                next_checkpoint += args.checkpoint_interval
            if metadata['episodes_done'] == next_eval:
                evaluate(pool)
                next_eval += args.eval_interval
        if evaluations[-1]['episodes'] != metadata['episodes_done']:
            evaluate(pool)
    save('final.pt')


if __name__ == '__main__':
    main()
