"""Physical-step GAE with a decision-only search actor and dense team V critic.

The complete-option Monte Carlo collector remains as a legacy utility; current
training computes GAE every physics step and fits V at every valid team state.
"""
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .belief_policy import stack_observations
from .belief_training import (EXPLORATION_EVAL_METRICS, GUARDED_EXPLORATION_RESOLVER, _write_csv, evaluate_belief,
                              save_belief_checkpoint, summarize_belief_rows)
from .env import final_mission_action
from .exploration import ExplorationPPOActorCritic, PolygonExplorationWorld
from .minibatches import split_minibatches


_evaluation_model = None
_evaluation_config = None
EVALUATION_RESOLVERS = ('none', 'score')


def score_key(summary):
    return summary['team_return'], summary['mission_success']


def _initialize_evaluation(config, hidden, weights, device, absolute_positions):
    """Spawn independent environments with one frozen policy copy per process."""
    global _evaluation_model, _evaluation_config
    torch.set_num_threads(1)
    _evaluation_config = config
    from .peer_critic import critic_options
    if 'q_body.selected_embedding' in weights:
        from .exploration import ExplorationActionEmbeddingCOMAActorCritic
        _evaluation_model = ExplorationActionEmbeddingCOMAActorCritic(hidden)
    else:
        _evaluation_model = ExplorationPPOActorCritic(hidden, absolute_positions=absolute_positions,
                                                      **critic_options(weights))
    _evaluation_model.load_state_dict({name: torch.from_numpy(value) for name, value in weights.items()})
    _evaluation_model.to(device).eval()


def _evaluate_episode(task):
    resolver, episode, seed = task
    _, rows = evaluate_belief(_evaluation_model, _evaluation_config, episodes=1,
                              seed=seed, resolver=resolver)
    return resolver, episode, rows[0]


def evaluate_exploration(model, config, episodes=30, seed=10000, workers=4,
                         resolvers=EVALUATION_RESOLVERS):
    """Parallelize all resolver/episode pairs, retaining serial seeds and order.

    Use spawn rather than forking the CUDA training process. Worker actors use
    the training model's device; each worker runs physics and belief on its CPU.
    NumPy snapshots avoid passing live CUDA tensors or shared Torch storage.
    """
    if min(episodes, workers) <= 0:
        raise ValueError('Evaluation episodes and workers must be positive')
    if workers == 1:
        return {resolver: evaluate_belief(model, config, episodes, seed, resolver)
                for resolver in resolvers}
    weights = {name: value.detach().cpu().numpy().copy() for name, value in model.state_dict().items()}
    tasks = [(resolver, episode, seed+episode)
             for resolver in resolvers for episode in range(episodes)]
    rows = {resolver: [None]*episodes for resolver in resolvers}
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks)),
            mp_context=multiprocessing.get_context('spawn'), initializer=_initialize_evaluation,
            initargs=(config, model.hidden, weights, str(next(model.parameters()).device),
                      model.absolute_positions)) as pool:
        for resolver, episode, row in pool.map(_evaluate_episode, tasks, chunksize=1):
            rows[resolver][episode] = row
    return {resolver: (summarize_belief_rows(records), records) for resolver, records in rows.items()}


def finish_trajectory(trajectory, gamma, bootstrap=0.):
    """Discount in physical steps, not in the number of polygon selections."""
    future = bootstrap
    for sample in reversed(trajectory):
        future = sample['reward'] + gamma**sample['duration'] * future
        sample['return'] = future


@torch.no_grad()
def collect_decisions(model, worlds, rng, minimum_samples, env_pool=None):
    """Finish every started episode before changing the behavior policy.

minimum_samples is a lower bound; collecting whole waves of episodes also
retains decisions whose sweeps are interrupted by the finite mission horizon.
Every option receives the shared team rewards during its own time interval.
"""
    device = next(model.parameters()).device
    samples, episodes, transitions = [], [], 0
    while len(samples) < minimum_samples:
        seeds = [int(rng.integers(2**31)) for _ in worlds]
        observations = (env_pool.reset(seeds) if env_pool is not None else
                        [w.reset(seed) for w, seed in zip(worlds, seeds)])
        pending = [[None] * w.n for w in worlds]
        trajectories = [[[] for _ in range(w.n)] for w in worlds]
        running = set(range(len(worlds)))
        while running:
            ids = sorted(i for i in running if observations[i]['decision'].any())
            selected = {}
            if ids:
                batch = stack_observations([observations[i] for i in ids], device=device)
                distribution = model.distribution(batch)
                actions = distribution.sample()
                logps = distribution.log_prob(actions).cpu()
                values = model.state_value(batch).cpu()
                probabilities = distribution.probs.cpu().numpy()
                actions = actions.cpu()
                for row, i in enumerate(ids):
                    action = actions[row].numpy()
                    selected[i] = action, probabilities[row]
                    observation = {k: v.copy() for k, v in observations[i].items()}
                    for agent in np.flatnonzero(observation['decision']):
                        pending[i][agent] = dict(obs=observation, agent=int(agent),
                            action=action.copy(), old_logp=float(logps[row, agent]),
                            value=float(values[row]), reward=0., duration=0)
            step_ids = sorted(running)
            step_actions, step_probabilities = [], []
            for i in step_ids:
                world, obs = worlds[i], observations[i]
                if i in selected:
                    action, probabilities = selected[i]
                else:
                    # Locked options have one legal action; no network call.
                    action = obs['mask'].argmax(-1)
                    probabilities = np.eye(world.action_count, dtype=np.float32)[action]
                transitions += int(obs['active'].sum())
                step_actions.append(action)
                step_probabilities.append(probabilities)
            results = (env_pool.step(step_actions, step_probabilities, step_ids) if env_pool is not None else
                [worlds[i].step(final_mission_action(action), probability)
                 for i, action, probability in zip(step_ids, step_actions, step_probabilities)])
            for i, result in zip(step_ids, results):
                world = worlds[i]
                new_obs, reward, terminated, truncated, metrics = result
                done = terminated or truncated
                for agent, sample in enumerate(pending[i]):
                    if sample is None:
                        continue
                    sample['reward'] += world.c.discount_gamma**sample['duration'] * reward
                    sample['duration'] += 1
                    if done or new_obs['decision'][agent]:
                        trajectories[i][agent].append(sample)
                        pending[i][agent] = None
                observations[i] = new_obs
                if done:
                    running.remove(i)
                    episodes.append(dict(**metrics))
                    for trajectory in trajectories[i]:
                        finish_trajectory(trajectory, world.c.discount_gamma)
                        samples.extend(trajectory)
    return samples, episodes, transitions


@torch.no_grad()
def collect_physics_decisions(model, worlds, rng, steps, state, env_pool=None):
    """Physical-step GAE for all team states; retain actor samples at decisions."""
    from .final_mission_ppo import _advantages
    device=next(model.parameters()).device
    if 'observations' not in state:
        seeds=[int(rng.integers(2**31)) for _ in worlds]
        state['observations']=(env_pool.reset(seeds) if env_pool is not None else
            [world.reset(seed) for world,seed in zip(worlds,seeds)])
    observations=state['observations']
    pending=[[None]*world.n for world in worlds]
    samples,critic_samples,episodes=[],[],[]
    rewards,dones,values=[],[],[]
    transitions=0
    for tick in range(steps):
        snapshots=[{k:v.copy() for k,v in obs.items()} for obs in observations]
        batch=stack_observations(snapshots,device=device)
        current_values=model.state_value(batch).cpu().numpy()
        values.append(current_values)
        for i,obs in enumerate(snapshots):
            if obs['active'].any():
                critic_samples.append(dict(obs=obs,step=tick,environment=i,value=float(current_values[i])))
        ids=[i for i,obs in enumerate(snapshots) if obs['decision'].any()]
        selected={}
        if ids:
            actor_batch={key:value[ids] for key,value in batch.items()}
            distribution=model.distribution(actor_batch);actions=distribution.sample()
            logps=distribution.log_prob(actions).cpu()
            probabilities=distribution.probs.cpu().numpy();actions=actions.cpu().numpy()
            for row,i in enumerate(ids):
                selected[i]=actions[row],probabilities[row]
                for agent in np.flatnonzero(snapshots[i]['decision']):
                    sample=dict(obs=snapshots[i],agent=int(agent),action=actions[row].copy(),
                        old_logp=float(logps[row,agent]),value=float(current_values[i]),duration=0,
                        step=tick,environment=i)
                    samples.append(sample);pending[i][agent]=sample
        actions=[];probabilities=[]
        for i,(world,obs) in enumerate(zip(worlds,snapshots)):
            action,probability=selected.get(i,(None,None))
            if action is None:
                action=obs['mask'].argmax(-1)
                probability=np.eye(world.action_count,dtype=np.float32)[action]
            transitions+=int(obs['active'].sum())
            actions.append(action);probabilities.append(probability)
        results=(env_pool.step(actions,probabilities) if env_pool is not None else
            [world.step(final_mission_action(action),probability)
             for world,action,probability in zip(worlds,actions,probabilities)])
        reset_ids=[];step_rewards=[];step_dones=[]
        for i,(obs,reward,terminated,truncated,metrics) in enumerate(results):
            done=terminated or truncated
            step_rewards.append(reward);step_dones.append(done)
            for agent,sample in enumerate(pending[i]):
                if sample is not None:
                    sample['duration']+=1
                    if done or obs['decision'][agent]:pending[i][agent]=None
            observations[i]=obs
            if done:episodes.append(dict(metrics));reset_ids.append(i)
        rewards.append(step_rewards);dones.append(step_dones)
        if reset_ids:
            seeds=[int(rng.integers(2**31)) for _ in reset_ids]
            resets=(env_pool.reset(seeds,reset_ids) if env_pool is not None else
                [worlds[i].reset(seed) for i,seed in zip(reset_ids,seeds)])
            for i,obs in zip(reset_ids,resets):observations[i]=obs
    boundary=model.state_value(stack_observations(observations,device=device)).cpu().numpy()
    values=np.asarray(values,dtype=np.float32)
    next_values=np.concatenate((values[1:],boundary[None]),axis=0)
    advantages,returns=_advantages(np.asarray(rewards,dtype=np.float32),values,next_values,
        np.asarray(dones,dtype=np.float32),gamma=worlds[0].c.discount_gamma,
        gae_lambda=worlds[0].c.gae_lambda)
    for sample in samples:
        tick,i=sample['step'],sample['environment']
        sample.update(advantage=float(advantages[tick,i]),**{'return':float(returns[tick,i])})
    for sample in critic_samples:
        sample['return']=float(returns[sample['step'],sample['environment']])
    state.update(observations=observations,critic_samples=critic_samples)
    return samples,episodes,transitions


def update_decisions(model, optimizer, samples, epochs, critic_epochs, width, entropy_coef, clip,
                     target_kl=None, num_minibatches=None,critic_samples=None):
    # Single-optimizer inputs remain supported by older callers.
    actor_optimizer, critic_optimizer = optimizer if isinstance(optimizer, tuple) else (optimizer, optimizer)
    actor_parameters = list(model.actor_body.parameters())+list(model.actor_head.parameters())
    critic_parameters = list(model.q_body.parameters())+list(model.q_head.parameters())
    device = next(model.parameters()).device
    agents = torch.tensor([s['agent'] for s in samples], device=device,dtype=torch.long)
    actions = torch.as_tensor(np.stack([s['action'] for s in samples]), device=device) if samples else None
    old_logps = torch.tensor([s['old_logp'] for s in samples], device=device)
    returns = torch.tensor([s['return'] for s in samples], dtype=torch.float32, device=device)
    # Freeze the baseline recorded under the behavior policy before critic fitting.
    advantages = torch.tensor([s.get('advantage',s['return']-s['value']) for s in samples],device=device)
    if samples:advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-5)
    critic_samples=samples if critic_samples is None else critic_samples
    critic_returns=torch.tensor([s['return'] for s in critic_samples],dtype=torch.float32,device=device)
    value_losses, policy_losses, entropies = [], [], []
    for _ in range(critic_epochs):
        for ix in split_minibatches(torch.randperm(len(critic_samples), device=device),width,num_minibatches):
            observations = stack_observations([critic_samples[i]['obs'] for i in ix.tolist()], device=device)
            loss = nn.functional.huber_loss(model.state_value(observations), critic_returns[ix], delta=10.)
            critic_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(critic_parameters, 10.)
            critic_optimizer.step()
            value_losses.append(float(loss.detach()))
    kls=[];actor_stopped=False;stop_kl=0.
    for _ in range(epochs):
        if actor_stopped:break
        for ix in split_minibatches(torch.randperm(len(samples), device=device),width,num_minibatches):
            observations = stack_observations([samples[i]['obs'] for i in ix.tolist()], device=device)
            distribution = model.distribution(observations)
            rows = torch.arange(len(ix), device=device)
            logps = distribution.log_prob(actions[ix])[rows, agents[ix]]
            entropy = distribution.entropy()[rows, agents[ix]].mean()
            log_ratio=logps-old_logps[ix]
            ratio = log_ratio.exp()
            approx_kl=float((ratio-1-log_ratio).mean().detach())
            if target_kl is not None and (not np.isfinite(approx_kl) or approx_kl>target_kl):
                actor_stopped=True;stop_kl=approx_kl;break
            kls.append(approx_kl)
            objective = torch.minimum(ratio*advantages[ix], ratio.clamp(1-clip, 1+clip)*advantages[ix])
            loss = -objective.mean()-entropy_coef*entropy
            actor_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(actor_parameters, 10.)
            actor_optimizer.step()
            policy_losses.append(float(loss.detach()))
            entropies.append(float(entropy.detach()))
    result=dict(value_loss=float(np.mean(value_losses)) if value_losses else 0., actor_loss=float(np.mean(policy_losses)) if policy_losses else 0.,
                entropy=float(np.mean(entropies)) if entropies else 0., decision_samples=len(samples),
                critic_samples=len(critic_samples),
                mean_option_steps=float(np.mean([s['duration'] for s in samples])) if samples else 0.,
                mean_return=float(returns.mean()) if samples else 0.)
    if target_kl is not None:
        result.update(target_kl=target_kl,approx_kl=float(np.mean(kls)) if kls else 0.,
            actor_early_stopped=int(actor_stopped),actor_stop_kl=stop_kl,actor_optimizer_steps=len(policy_losses))
    return result


def train_exploration_ppo(*args, env_workers=1, **kwargs):
    from .exploration_parallel import ExplorationEnvironmentPool
    with ExplorationEnvironmentPool(env_workers) as pool:
        return _train_exploration_ppo(*args, _env_pool=pool, **kwargs)


def _train_exploration_ppo(config, total_steps, out, seed=7, n_envs=8, rollout_decisions=64,
                          epochs=4, critic_epochs=4, minibatch_size=32, learning_rate=5e-4,
                          entropy_coef=.01, policy_clip=.2, eval_interval=100000,
                          eval_episodes=30, eval_seed=10000, checkpoint_interval=500000, device='auto',
                          eval_workers=4, eval_screen_episodes=0, eval_revisit_guard=False,
                          rollout_physics_steps=None,target_kl=None,num_minibatches=None,_env_pool=None):
    if rollout_physics_steps is None:rollout_physics_steps=config.horizon
    if not config.belief_exploration_only or config.mode != 'belief':
        raise ValueError('Decision PPO requires belief_exploration_only in belief mode')
    if eval_revisit_guard and config.belief_representation != 'gaussian_uniform':
        raise ValueError('The revisit guard requires Gaussian belief exploration')
    eval_resolvers = (GUARDED_EXPLORATION_RESOLVER,) if eval_revisit_guard else EVALUATION_RESOLVERS
    best_policy = eval_resolvers[-1]
    if min(total_steps, n_envs, rollout_decisions, epochs, critic_epochs, minibatch_size,
           eval_episodes, checkpoint_interval, eval_workers) <= 0:
        raise ValueError('Training sizes must be positive')
    if eval_interval < 0 or eval_screen_episodes < 0 or learning_rate <= 0 or entropy_coef < 0 or not 0 < policy_clip < 1:
        raise ValueError('Invalid optimization or evaluation settings')
    if rollout_physics_steps is not None and rollout_physics_steps<=0:
        raise ValueError('rollout_physics_steps must be positive')
    if num_minibatches is not None and num_minibatches<=0:
        raise ValueError('num_minibatches must be positive')
    if target_kl is not None and (not np.isfinite(target_kl) or target_kl<=0):
        raise ValueError('target_kl must be positive and finite')
    if device not in ('auto', 'cpu', 'cuda'):
        raise ValueError('Device must be auto, cpu, or cuda')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; use a CUDA-enabled PyTorch environment')
    device = torch.device('cuda' if device == 'auto' and torch.cuda.is_available() else
                          'cpu' if device == 'auto' else device)
    out = Path(out)
    if (out/'config.json').exists():
        raise ValueError(f'Existing experiment: {out}; choose a new output directory')
    out.mkdir(parents=True, exist_ok=True)
    config.save(out/'config.json')
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ExplorationPPOActorCritic(absolute_positions=True).to(device)
    print(f'Device: {device}' + (f' ({torch.cuda.get_device_name(device)})' if device.type == 'cuda' else ''), flush=True)
    optimizer = (
        torch.optim.Adam(list(model.actor_body.parameters())+list(model.actor_head.parameters()), lr=learning_rate, eps=1e-5),
        torch.optim.Adam(list(model.q_body.parameters())+list(model.q_head.parameters()), lr=learning_rate, eps=1e-5))
    worlds = _env_pool.configure(config, n_envs)
    metadata = dict(seed=seed, mode='belief', algorithm='polygon_decision_ppo', agent_transitions=0,
        decision_samples=0, device=str(device), n_envs=n_envs, rollout_decisions=rollout_decisions, epochs=epochs,
        critic_epochs=critic_epochs, minibatch_size=minibatch_size, learning_rate=learning_rate,
        entropy_coef=entropy_coef, policy_clip=policy_clip, eval_seed=eval_seed, eval_episodes=eval_episodes,
        eval_workers=eval_workers, eval_screen_episodes=min(eval_screen_episodes, eval_episodes),
        evaluation_policies=list(eval_resolvers), best_policy=best_policy,
        evaluation_auxiliary_metrics=EXPLORATION_EVAL_METRICS.copy(),
        deadline_filter=('first physical entry along Dubins/lawnmower route'
                         if eval_revisit_guard else 'disabled; score resolver only'),
        return_target='full-episode Monte Carlo; physical-step discount; no GAE or Q bootstrap',
        actor_advantage='observed return minus frozen behavior state value',
        collection=('frozen policy; complete episode waves; per-physics-step decisions'
                    if config.exploration_every_step else
                    f'frozen policy; complete episode waves; approach decisions every {config.exploration_transit_reselect_seconds:g}s then locked sweep'
                    if config.exploration_transit_reselect_seconds else
                    'frozen policy; complete episode waves; asynchronous per-drone polygon options'),
        budget='agent physics transitions; finish episode wave before updating/stopping',
        checkpoint_kind='weights/optimizer; not an exact environment/RNG resume')
    metadata.update(env_workers=_env_pool.workers,
        environment_execution='persistent_process_workers' if _env_pool.workers > 1 else 'serial')
    metadata.update(rollout_physics_steps=rollout_physics_steps,num_minibatches=num_minibatches,target_kl=target_kl,
        gamma=config.discount_gamma,gae_lambda=config.gae_lambda,actor_advantage='physical_step_GAE',
        critic_samples='all_valid_team_states',actor_minibatch_unit='individual_drone_decision',
        critic_before_actor=True, max_grad_norm=10., value_normalization=False,
        value_clipping=None, huber_delta=10.)
    if num_minibatches is not None:metadata['minibatch_size']=None
    if rollout_physics_steps is not None:
        metadata.update(rollout_decisions=None,collection='fixed physics steps per environment; actor samples only at decisions',
            return_target='physical-step GAE lambda returns; terminal cut; behavior V bootstrap at unfinished boundary')
    episode_rows, evaluation_rows, update_rows = [], [], []
    screen_rows = []
    best = (-float('inf'), -float('inf'))
    best_screen = best
    next_eval = eval_interval if eval_interval else None
    next_checkpoint = checkpoint_interval

    def save(name):
        save_belief_checkpoint(out/name, model, model, config, metadata.copy(), optimizer)

    def evaluate(final=False):
        nonlocal best, best_screen
        screen_count = metadata['eval_screen_episodes']
        steps = metadata['agent_transitions']
        if not final and 0 < screen_count < eval_episodes:
            print(f'Screening {steps} on {screen_count} paired seeds', flush=True)
            screened = evaluate_exploration(model, config, screen_count, eval_seed, eval_workers,
                                            resolvers=eval_resolvers)
            for resolver, (summary, _) in screened.items():
                screen_rows.append(dict(agent_transitions=steps, policy=resolver,
                                        episodes=screen_count, **summary))
            key = score_key(screened[best_policy][0])
            promoted = key > best_screen
            for row in screen_rows[-len(eval_resolvers):]:
                row['promoted'] = promoted
            _write_csv(out/'training_eval_screening.csv', screen_rows)
            if not promoted:
                print(f'Screen {steps}: {key[0]:.3f} vs best checkpoint {best_screen[0]:.3f}; full evaluation skipped',
                      flush=True)
                return
            rest = evaluate_exploration(model, config, eval_episodes-screen_count,
                                        eval_seed+screen_count, eval_workers, resolvers=eval_resolvers)
            rows = {name: screened[name][1]+rest[name][1] for name in eval_resolvers}
            results = {name: (summarize_belief_rows(records), records) for name, records in rows.items()}
        else:
            print(f'Evaluating {steps} on all {eval_episodes} paired seeds with up to {eval_workers} workers',
                  flush=True)
            results = evaluate_exploration(model, config, eval_episodes, eval_seed, eval_workers,
                                           resolvers=eval_resolvers)
        for resolver in eval_resolvers:
            summary, rows = results[resolver]
            evaluation_rows.append(dict(agent_transitions=metadata['agent_transitions'], policy=resolver, **summary))
            print(f"Eval {metadata['agent_transitions']} [{resolver}]: {summary}", flush=True)
            if resolver == best_policy:
                key = score_key(summary)
                if key > best:
                    best = key
                    if screen_count:
                        best_screen = score_key(summarize_belief_rows(rows[:screen_count]))
                    save('best.pt')
        _write_csv(out/'training_evaluations.csv', evaluation_rows)

    save('latest.pt')
    save('checkpoint_0.pt')
    if next_eval is not None:
        evaluate(final=True)  # Initial evaluation always uses the full seed set.
    rollout_state={}
    while metadata['agent_transitions'] < total_steps:
        samples,episodes,steps=collect_physics_decisions(model,worlds,rng,rollout_physics_steps,rollout_state,env_pool=_env_pool)
        diagnostics = update_decisions(model, optimizer, samples, epochs, critic_epochs,
            minibatch_size, entropy_coef, policy_clip,target_kl,num_minibatches,rollout_state['critic_samples'])
        metadata['agent_transitions'] += steps
        metadata['decision_samples'] += len(samples)
        completed = metadata['agent_transitions']
        episode_rows.extend(dict(agent_transitions=completed, **row) for row in episodes)
        update_rows.append(dict(agent_transitions=completed, **diagnostics))
        print(f'Update {completed}/{total_steps}: {diagnostics}', flush=True)
        _write_csv(out/'training_updates.csv', update_rows)
        _write_csv(out/'training_episodes.csv', episode_rows)
        save('latest.pt')
        if completed >= next_checkpoint:
            save(f'checkpoint_{completed}.pt')
            while next_checkpoint <= completed:
                next_checkpoint += checkpoint_interval
        if next_eval is not None and completed >= next_eval and completed < total_steps:
            evaluate()
            while next_eval <= completed:
                next_eval += eval_interval
        (out/'training_metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    # Always evaluate the final policy when evaluation is enabled.
    if next_eval is not None and (not evaluation_rows or evaluation_rows[-1]['agent_transitions'] != completed):
        evaluate(final=True)
    save('exploration_ppo.pt')
    return model, episode_rows, evaluation_rows, metadata['agent_transitions']
