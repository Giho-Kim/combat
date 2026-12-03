"""COMA/PPO for the belief-mode game; a single shared encoder optimizer.

Q warm-up stops gradients at the shared encoder. The subsequent PPO stage
jointly optimizes policy loss and Q loss with one optimizer, so Q warm-up
cannot silently alter the behavior policy through shared representation.
The target copy includes the belief encoder and receives Polyak updates.
"""
import csv
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .belief_env import BeliefWorld
from .gaussian_belief import GAUSSIAN_FEATURES
from .belief_policy import BeliefActorCritic, choose_action, stack_observations, subset
from .env import Config, final_mission_action
from .final_mission_ppo import _td_lambda_returns, resolve_device
from .minibatches import split_minibatches


GUARDED_EXPLORATION_RESOLVER = 'score_time_limit_revisit_guard'
EXPLORATION_EVAL_METRICS = dict(
    transit_switch_rate='changed region / decisions while already approaching a region; zero when none',
    sweep_time_fraction='active drone-steps in sweep phase / all active drone-steps; phase at step start')


class ExplorationEvaluationStats:
    """Observe executed choices and controller phases without changing the policy."""
    def __init__(self):
        self.transit_decisions = self.switches = self.active_steps = self.sweep_steps = 0

    def record(self, world, decision, action):
        for agent in np.flatnonzero(world._world.agent_active):
            self.active_steps += 1
            nav = world.navigation[agent]
            if nav is None:
                continue
            if nav['index'] > 0:
                self.sweep_steps += 1
            elif decision[agent]:
                self.transit_decisions += 1
                self.switches += int(action[agent] != nav['component'])

    def metrics(self):
        return dict(transit_switch_rate=self.switches/max(1,self.transit_decisions),
                    sweep_time_fraction=self.sweep_steps/max(1,self.active_steps))


def make_world(config):
    if config.belief_exploration_only:
        from .exploration import PolygonExplorationWorld
        return PolygonExplorationWorld(config)
    return BeliefWorld(config)


def make_model(config, hidden=64, *, exploration_absolute=True, critic_time_concat=True, critic_absolute_positions=True,
               critic_compact_drones=True, critic_compact_regions=True, critic_peer_attention=True, critic_global_context=False, critic_team_attention_pool=True, critic_action_embedding=False):
    if critic_action_embedding:
        if not config.belief_exploration_only:
            raise ValueError('Action-embedding belief COMA requires polygon exploration')
        from .exploration import ExplorationActionEmbeddingCOMAActorCritic
        return ExplorationActionEmbeddingCOMAActorCritic(hidden)
    if config.belief_exploration_only:
        from .exploration import ExplorationActorCritic, ExplorationCOMAActorCritic
        if exploration_absolute:
            return ExplorationCOMAActorCritic(hidden, absolute_positions=True, critic_time_concat=critic_time_concat,
                                             critic_absolute_positions=critic_absolute_positions,
                                             critic_compact_drones=critic_compact_drones, critic_compact_regions=critic_compact_regions, critic_peer_attention=critic_peer_attention, critic_global_context=critic_global_context, critic_team_attention_pool=critic_team_attention_pool)
        return ExplorationActorCritic(hidden, critic_time_concat=critic_time_concat,
                                     critic_absolute_positions=critic_absolute_positions,
                                     critic_compact_drones=critic_compact_drones, critic_compact_regions=critic_compact_regions, critic_peer_attention=critic_peer_attention, critic_global_context=critic_global_context, critic_team_attention_pool=critic_team_attention_pool)
    return BeliefActorCritic(hidden, features=GAUSSIAN_FEATURES
                            if config.belief_representation == 'gaussian_uniform' else 14)


def save_belief_checkpoint(path, model, target, config, metadata, optimizer=None):
    expected_features = GAUSSIAN_FEATURES if config.belief_representation == 'gaussian_uniform' else 14
    if model.features != expected_features or target.features != expected_features:
        raise ValueError('Model feature count does not match the configured belief representation')
    payload = dict(architecture=model.architecture, hidden=model.hidden, features=model.features, mode='belief',
                   config=asdict(config), state_dict=model.state_dict(),
                   target_state_dict=target.state_dict(), metadata=metadata,
                   training_settings=dict(shared_encoder=True, shared_optimizer=True,
                       critic_truth_access=False, update='Q warm-up with detached encoder; joint PPO/Q',
                       belief=('joint Gaussian scale/centre/type-count posterior + incidental detections + tracks'
                               if config.belief_initial_intel else
                               'histogram unseen intensity + identified Gaussian tracks'),
                       controller='shared training/evaluation Dubins controller',
                       sensor_model=('distance/angle cosine-squared probabilities; cell-integrated misses'
                                     if config.belief_soft_detection else 'hard field of view'),
                       initial_intel_association='position/type likelihood; no hidden formation labels'))
    if hasattr(model, 'q_body'):
        payload['training_settings']['critic_time_input'] = (
            'scalar_concat' if model.q_body.time_concat else 'embedding_add')
        payload['training_settings']['critic_relation_coordinates'] = (
            'absolute_candidate_and_drone_in_pair_tokens' if getattr(model.q_body, 'peer_attention', False) else
            ('absolute_target_xy_drone_xy' if model.q_body.absolute_positions else 'relative_xy'))
    if isinstance(optimizer, tuple):
        payload['training_settings']['shared_optimizer'] = False
        payload['actor_optimizer_state_dict'] = optimizer[0].state_dict()
        payload['critic_optimizer_state_dict'] = optimizer[1].state_dict()
    elif optimizer is not None:
        payload['optimizer_state_dict']=optimizer.state_dict()
    if config.belief_representation == 'gaussian_uniform':
        payload['training_settings'].update(
            belief='per-reported-object Gaussian moments + initially uniform background + discovered tracks',
            sensor_model='continuous distance/angle detection; Gaussian assumed-density miss update',
            initial_intel_association=('position/type maximum-likelihood match, hard removal'
                                     if config.belief_report_association == 'hard' else
                                     'position/type likelihood with joint remaining-report subsets'),
            background_mass=config.belief_background_mass,
            background_redistribute=config.belief_background_redistribute,
            background_update=config.belief_background_update,
            report_association=config.belief_report_association,
            background_type_prior=list(config.belief_background_type_prior))
    if config.belief_exploration_only:
        payload['training_settings']['critic_attention'] = ('actor_peer_attention' if getattr(model.q_body, 'peer_attention', False) else 'bidirectional_graph')
        payload['training_settings']['critic_region_features'] = 16 if model.q_body.compact_regions else 18
        payload['training_settings']['critic_drone_input'] = (
            'absolute_xy_velocity_xy_busy' if model.q_body.compact_drones else 'legacy_drone14')
        payload['training_settings'].update(shared_encoder=False,
            policy='Target Allocation peer actor and cross-attention Q; separate encoders',
            update='Q warm-up; PPO with COMA advantages and auxiliary Q loss',
            reward='value of first detections',
            actions=('full search-support rectangular partition; choose every physics step'
                     if config.exploration_every_step else
                     f'full search-support rectangular partition; reselect every {config.exploration_transit_reselect_seconds:g}s during approach; lock after first sweep waypoint'
                     if config.exploration_transit_reselect_seconds else
                     'full search-support rectangular partition; hold until one sweep completes'))
        if model.architecture in ('polygon_exploration_decision_ppo', 'polygon_exploration_decision_ppo_absolute'):
            payload['training_settings'].update(
                policy='Target Allocation peer actor and action-independent graph V; separate encoders',
                update='complete polygon decisions; full-episode Monte Carlo return minus behavior V; PPO',
                discount='physical-step gamma within/across options; no GAE or Q bootstrap')
        if getattr(model.q_body, 'peer_attention', False):
            value = not model.q_body.action_conditioned
            payload['training_settings'].update(
                policy='separate actor and critic with candidate-conditioned peer attention',
                critic='actor_shaped_peer_attention_team_V' if value else 'actor_shaped_peer_attention_team_Q',
                critic_action_encoding='none' if value else 'own_and_peer_current_choice_for_each_candidate',
                critic_team_input='masked_gated_sum_of_all_drone_candidate_pairs_then_time_concat',
                critic_query_width=24 if value else 25, critic_peer_width=7 if value else 8)
    if (getattr(getattr(model, 'q_body', None), 'global_context', False)
            and getattr(model.q_body, 'pair_context', None) is None):
        payload['training_settings'].update(critic='all_context_pair_query_team_V',
            critic_attention=('actor_rule_all_candidates_and_peer_candidate_relations'
                if model.q_body.candidate_encoder is not None else
                ('actor_rule_same_candidate_peers' if model.q_body.peer_encoder[0].in_features == 7
                 else 'other_drones_all_candidate_relations_only')),
            critic_action_encoding='none', critic_query_width=24,
            critic_candidate_token_width=19 if model.q_body.candidate_encoder is not None else 0,
            critic_peer_token_width=model.q_body.peer_encoder[0].in_features,
            critic_team_input=('learned_team_query_attention_over_all_drone_candidate_queries_then_time_concat'
                if model.q_body.team_attention_pool else 'masked_gated_sum_of_all_drone_candidate_queries_then_time_concat'),
            critic_pooling='team_query_softmax_attention' if model.q_body.team_attention_pool else 'gated_sum',
            critic_pool_queries=1 if model.q_body.team_attention_pool else 0)
    if hasattr(getattr(model, 'q_body', None), 'selected_embedding'):
        payload['training_settings'].update(shared_encoder=False, shared_optimizer=False,
            policy='absolute-position exploration actor with same-candidate peer attention',
            critic='actor_shaped_pair_action_embedding_team_Q_with_target_Q',
            critic_action_encoding='add_shared_learned_vector_to_currently_selected_pairs_only_before_pooling',
            critic_action_embedding_width=model.hidden, critic_query_width=24,
            critic_peer_token_width=7, critic_candidate_token_width=0,
            update='fit Q first; freeze COMA advantages; PPO actor update with separate optimizer',
            actor_advantage='Q(s,a)-sum_a_i pi_old(a_i|o_i)Q(s,(a_-i,a_i))',
            q_target='sampled_SARSA_TD_lambda_return', discount='physical-step gamma')
    if getattr(getattr(model, 'q_body', None), 'pair_context', None) is not None:
        payload['training_settings'].update(model.q_body.architecture_settings())
    payload['training_settings']['actor_candidate_self_attention'] = (
        getattr(getattr(model, 'actor_body', None), 'candidate_context', None) is not None)
    for key in ('num_minibatches','target_kl','rollout_physics_steps','actor_minibatch_unit',
                'critic_before_actor','max_grad_norm','value_normalization','value_clipping','huber_delta'):
        if key in metadata:payload['training_settings'][key]=metadata[key]
    if metadata.get('rollout_physics_steps'):
        payload['training_settings'].update(
            update='physical-step GAE PPO; decision-only actor; all-valid-team-state V critic',
            actor_advantage='GAE_with_state_value',value_target='GAE_lambda_return',
            gamma=config.discount_gamma,gae_lambda=config.gae_lambda,
            discount='physical-step gamma and GAE lambda; terminal cuts the bootstrap',
            critic_samples='all_valid_team_states')
    torch.save(payload,Path(path))


def load_belief_checkpoint(path, config=None):
    payload=torch.load(path,map_location='cpu',weights_only=False)
    if payload.get('architecture') not in (BeliefActorCritic.architecture, 'belief_target_coma_gaussian_uniform_v2',
                                           'polygon_exploration_target_allocation', 'polygon_exploration_coma_absolute',
                                           'polygon_exploration_action_embedding_coma_absolute',
                                           'polygon_exploration_decision_ppo', 'polygon_exploration_decision_ppo_absolute'):
        raise ValueError('Belief mode requires a belief checkpoint; Target Allocation uses --mode known')
    config=config or Config.from_saved_dict(payload['config'])
    if config.mode!='belief':
        raise ValueError('Belief checkpoint requires --mode belief')
    features = GAUSSIAN_FEATURES if config.belief_representation == 'gaussian_uniform' else 14
    if features != payload.get('features', 14):
        raise ValueError('Checkpoint belief representation differs from config; train a new model for gaussian_uniform')
    from .peer_critic import critic_options
    options = critic_options(payload['state_dict'])
    if payload['architecture'] == 'polygon_exploration_action_embedding_coma_absolute':
        model = make_model(config, payload['hidden'], critic_action_embedding=True)
    elif payload['architecture'] in ('polygon_exploration_decision_ppo', 'polygon_exploration_decision_ppo_absolute'):
        if not config.belief_exploration_only:
            raise ValueError('Decision PPO checkpoint requires exploration-only config')
        from .exploration import ExplorationPPOActorCritic
        model = ExplorationPPOActorCritic(payload['hidden'],
            absolute_positions=payload['architecture'] == ExplorationPPOActorCritic.absolute_architecture, **options)
    else:
        model=make_model(config, payload['hidden'],
            exploration_absolute=payload['architecture']=='polygon_exploration_coma_absolute', **options)
    if model.architecture != payload['architecture']:
        raise ValueError('Checkpoint policy and configured belief task differ')
    state = payload['state_dict']
    if payload['architecture'] == 'polygon_exploration_decision_ppo_absolute':
        key = 'actor_body.query_encoder.0.weight'
        weight = state[key]
        if weight.shape[1] == GAUSSIAN_FEATURES+1+7:
            # Earlier absolute-position checkpoints included two zero track fields.
            state = dict(state)
            state[key] = torch.cat((weight[:, :10], weight[:, 12:]), dim=1)
    model.load_state_dict(state)
    model.eval()
    return model,config,payload


def baseline_action(obs, name, rng):
    mask=obs['mask']
    action=[]
    for i in range(len(mask)):
        valid=np.flatnonzero(mask[i])
        if name=='random':
            choice=rng.choice(valid)
        else:
            distance=np.linalg.norm(obs['beliefs'][valid,12:14]-obs['drones'][i,:2],axis=-1)
            if name=='type_priority':
                value=obs['beliefs'][valid,5:8] @ np.array([5.,2.,1.])
                # Same public belief for all baselines; no oracle access.
                choice=valid[np.lexsort((distance,-value))[0]]
            else:
                choice=valid[np.argmin(distance)]
        action.append(int(choice))
    return np.array(action),np.eye(mask.shape[1],dtype=np.float32)[action]


class ExplorationRevisitGuard:
    def __init__(self, world):
        self.centers = world.belief.bounds.mean(axis=1)
        self.previously_assigned = set()
        self.completed = set()
        self.last_assignment = {}
        self.interventions = 0

    def apply(self, world, decision, reachable, action, probs):
        deciding = np.flatnonzero(decision)
        state = world._world
        if deciding.size and state.t > 0 and world.belief.remaining_types.sum() == 0:
            self.completed.update(self.last_assignment[i] for i in deciding
                                  if i in self.last_assignment and world.navigation[i] is None)
            assigned = set(action[state.agent_active])
            mass = world.belief.weights.sum(axis=1)
            distance_km = np.linalg.norm(state.pos[:, None] - self.centers[None], axis=-1) / 10
            scores = mass[None, :] / (1 + distance_km)
            for i in deciding:
                old = action[i]
                if old not in self.completed:
                    continue
                unavailable = assigned | self.previously_assigned
                candidates = [j for j in np.flatnonzero(reachable[i]) if j not in unavailable]
                if not candidates:
                    continue
                new = candidates[np.argmax(scores[i, candidates])]
                if scores[i, new] <= scores[i, old]:
                    continue
                action[i] = new
                probs[i].fill(0.)
                probs[i, new] = 1.
                assigned.discard(old)
                assigned.add(new)
                self.interventions += 1
        for i in deciding:
            self.last_assignment[i] = action[i]
            self.previously_assigned.add(action[i])


def evaluate_belief(model, config, episodes=30, seed=10000, resolver='none', baseline=None,
                    replay_frames=None):
    guarded = resolver == GUARDED_EXPLORATION_RESOLVER
    if guarded and (baseline is not None or not config.belief_exploration_only
                    or config.belief_representation != 'gaussian_uniform'):
        raise ValueError('The revisit guard requires Gaussian belief exploration policy evaluation')
    action_resolver = 'score_time_limit' if guarded else resolver
    rows=[]
    for episode in range(episodes):
        world=make_world(config)
        obs=world.reset(seed+episode)
        guard = ExplorationRevisitGuard(world) if guarded else None
        recording = replay_frames is not None and episode == episodes-1
        if recording:
            from .belief_report import frame
            replay_frames.append(frame(world,obs))
        rng=np.random.default_rng(seed+episode)
        planner = None
        if baseline == 'belief_lookahead':
            from .belief_lookahead import BeliefLookahead
            planner = BeliefLookahead(world)
        fast_exploration = (config.belief_exploration_only and not recording
                            and config.belief_representation == 'gaussian_uniform'
                            and (baseline is None or planner is not None))
        one_hot = np.eye(obs['mask'].shape[1], dtype=np.float32)
        stats = ExplorationEvaluationStats() if config.belief_exploration_only else None
        while not world.done:
            if stats is not None:
                decision = world.action_mask()[1] if obs is None else obs['decision']
            if fast_exploration and (obs is None or not obs['decision'].any()):
                mask = world.action_mask()[0] if obs is None else obs['mask']
                action = mask.argmax(axis=1)
                prob = one_hot[action]
            elif planner is not None:
                action = planner.choose(obs)
                prob = one_hot[action]
            elif baseline:
                action, prob = baseline_action(obs, baseline, rng)
            else:
                candidate_mask = world.entry_deadline_mask() if action_resolver == 'score_time_limit' else None
                action, prob = choose_action(model, obs, deterministic=True, resolver=action_resolver,
                                             candidate_mask=candidate_mask)
                if guard is not None:
                    guard.apply(world, obs['decision'], candidate_mask, action, prob)
            if stats is not None:
                stats.record(world,decision,action)
            if fast_exploration:
                obs, _, _, _, metrics = world.step(final_mission_action(action), prob, decisions_only=True)
            else:
                obs, _, _, _, metrics = world.step(final_mission_action(action), prob)
            if recording:
                replay_frames.append(frame(world,obs,action))
        if guard is not None:
            metrics['interventions'] = guard.interventions
        if stats is not None:
            metrics.update(stats.metrics())
        rows.append(dict(seed=seed+episode,**metrics))
    return summarize_belief_rows(rows),rows


def summarize_belief_rows(rows):
    keys=('team_return','discounted_team_return','mission_success','discovery_fraction','discovered_objects')
    keys += tuple(key for key in EXPLORATION_EVAL_METRICS if rows and all(key in r for r in rows))
    return {key:float(np.mean([r[key] for r in rows])) for key in keys}


def _write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def update_model(model, target, optimizer, batch, action, old_logp, probs, returns,
                 epochs, critic_epochs, width, entropy_coef, clip, coma_advantage='q', target_kl=None,
                 num_minibatches=None):
    if isinstance(optimizer, tuple):
        return update_action_embedding_model(model, target, optimizer, batch, action, old_logp,
            probs, returns, epochs, critic_epochs, width, entropy_coef, clip, coma_advantage, target_kl,num_minibatches)
    q_losses=[]
    size=len(action)
    device=action.device
    for _ in range(critic_epochs):
        for ix in split_minibatches(torch.randperm(size, device=device),width,num_minibatches):
            loss=nn.functional.huber_loss(model.joint_q(subset(batch,ix),action[ix],detach_encoder=True),returns[ix],delta=10.)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),10.)
            optimizer.step()
            target.soft_update(model)
            q_losses.append(float(loss.detach()))
    with torch.no_grad():
        advantage=torch.cat([model.advantages(subset(batch,slice(i,i+32)),action[i:i+32],probs[i:i+32],
                        returns[i:i+32] if coma_advantage=='sampled_return' else None)
                             for i in range(0,size,32)])
        chosen=advantage[batch['decision']]
        if len(chosen):
            advantage=(advantage-chosen.mean())/(chosen.std(unbiased=False)+1e-5)
    actor_losses=[]
    for _ in range(epochs):
        for ix in split_minibatches(torch.randperm(size, device=device),width,num_minibatches):
            obs=subset(batch,ix)
            decision=obs['decision']
            if not decision.any():
                continue
            distribution=model.distribution(obs)
            ratio=(distribution.log_prob(action[ix])-old_logp[ix]).exp()
            surrogate=torch.minimum(ratio*advantage[ix],ratio.clamp(1-clip,1+clip)*advantage[ix])
            actor_loss=-surrogate[decision].mean()-entropy_coef*distribution.entropy()[decision].mean()
            q_loss=nn.functional.huber_loss(model.joint_q(obs,action[ix]),returns[ix],delta=10.)
            # One Adam owns the shared parameters; both losses train the same encoder.
            optimizer.zero_grad(set_to_none=True)
            (actor_loss+.5*q_loss).backward()
            nn.utils.clip_grad_norm_(model.parameters(),10.)
            optimizer.step()
            target.soft_update(model)
            actor_losses.append(float(actor_loss.detach()))
    return dict(q_loss=float(np.mean(q_losses)) if q_losses else 0.,
                actor_loss=float(np.mean(actor_losses)) if actor_losses else 0.)


def update_action_embedding_model(model, target, optimizers, batch, action, old_logp, probs,
                                  returns, epochs, critic_epochs, width, entropy_coef, clip,
                                  coma_advantage='q', target_kl=None,num_minibatches=None):
    actor_optimizer, critic_optimizer = optimizers
    actor_parameters = list(model.actor_body.parameters())+list(model.actor_head.parameters())
    critic_parameters = list(model.q_body.parameters())+list(model.q_head.parameters())
    size, device = len(action), action.device
    q_losses, actor_losses, entropies = [], [], []
    kls, actor_stopped, stop_kl = [], False, 0.
    for _ in range(critic_epochs):
        for ix in split_minibatches(torch.randperm(size, device=device),width,num_minibatches):
            loss = nn.functional.huber_loss(model.joint_q(subset(batch, ix), action[ix]), returns[ix], delta=10.)
            critic_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(critic_parameters, 10.)
            critic_optimizer.step()
            target.soft_update(model)
            q_losses.append(float(loss.detach()))
    with torch.no_grad():
        advantage = torch.cat([model.advantages(subset(batch, slice(i, i+32)), action[i:i+32],
            probs[i:i+32], returns[i:i+32] if coma_advantage == 'sampled_return' else None)
            for i in range(0, size, 32)])
        chosen = advantage[batch['decision']]
        if len(chosen):
            advantage = (advantage-chosen.mean())/(chosen.std(unbiased=False)+1e-5)
    # One actor sample is one deciding drone, retaining its complete team state
    # and joint action for the already-computed counterfactual advantage.
    team_rows, agents = batch['decision'].nonzero(as_tuple=True)
    for _ in range(epochs):
        if actor_stopped:
            break
        order=torch.randperm(len(team_rows),device=device)
        for ix in split_minibatches(order,width,num_minibatches):
            if not len(ix):
                continue
            actor_optimizer.zero_grad(set_to_none=True)
            actor_loss, actor_entropy, approx_kl = 0., 0., 0.
            # Bound activation memory while accumulating the exact mean over
            # this drone-level minibatch; take only one optimizer step below.
            for chunk in ix.split(32):
                teams, drone = team_rows[chunk], agents[chunk]
                unique, inverse = teams.unique(return_inverse=True)
                distribution = model.distribution(subset(batch, unique))
                logp = distribution.log_prob(action[unique])[inverse, drone]
                log_ratio = logp-old_logp[teams, drone]
                ratio = log_ratio.exp()
                weight = len(chunk)/len(ix)
                approx_kl += float((ratio-1-log_ratio).mean().detach())*weight
                surrogate = torch.minimum(ratio*advantage[teams, drone],
                    ratio.clamp(1-clip, 1+clip)*advantage[teams, drone])
                entropy = distribution.entropy()[inverse, drone].mean()
                loss = -surrogate.mean()-entropy_coef*entropy
                (loss*weight).backward()
                actor_loss += float(loss.detach())*weight
                actor_entropy += float(entropy.detach())*weight
            if target_kl is not None and (not np.isfinite(approx_kl) or approx_kl > target_kl):
                actor_optimizer.zero_grad(set_to_none=True)
                actor_stopped, stop_kl = True, approx_kl
                break
            kls.append(approx_kl)
            nn.utils.clip_grad_norm_(actor_parameters, 10.)
            actor_optimizer.step()
            target.soft_update(model)
            actor_losses.append(actor_loss)
            entropies.append(actor_entropy)
    return dict(q_loss=float(np.mean(q_losses)) if q_losses else 0.,
        actor_loss=float(np.mean(actor_losses)) if actor_losses else 0.,
        entropy=float(np.mean(entropies)) if entropies else 0.,
        decision_samples=int(batch['decision'].sum()),
        approx_kl=float(np.mean(kls)) if kls else 0.,
        actor_early_stopped=int(actor_stopped), actor_stop_kl=stop_kl,
        actor_optimizer_steps=len(actor_losses))


def train_belief(*args, env_workers=1, **kwargs):
    from .exploration_parallel import ExplorationEnvironmentPool
    with ExplorationEnvironmentPool(env_workers) as pool:
        return _train_belief(*args, _env_pool=pool, **kwargs)


def _train_belief(config, total_steps, out, seed=7, n_envs=8, rollout_steps=64,
                 epochs=4, critic_epochs=4, minibatch_size=32, learning_rate=5e-4,
                 entropy_coef=.01, policy_clip=.2, eval_interval=100000,
                 eval_episodes=30, eval_seed=10000, checkpoint_interval=100000,
                 coma_advantage='q', eval_revisit_guard=False, device='cpu',
                 critic_action_embedding=False, eval_workers=1, target_kl=None,num_minibatches=None,_env_pool=None):
    if min(total_steps,n_envs,rollout_steps,epochs,critic_epochs,minibatch_size,checkpoint_interval,eval_episodes,eval_workers)<=0:
        raise ValueError('Training and evaluation sizes must be positive')
    if eval_interval<0 or learning_rate<=0 or entropy_coef<0 or not 0<policy_clip<1:
        raise ValueError('Invalid optimization or evaluation settings')
    if num_minibatches is not None and num_minibatches<=0:
        raise ValueError('num_minibatches must be positive')
    if coma_advantage not in ('q','sampled_return'):
        raise ValueError('Invalid COMA advantage')
    if target_kl is not None and (not critic_action_embedding or not np.isfinite(target_kl) or target_kl <= 0):
        raise ValueError('target_kl requires action-embedding COMA and a finite positive value')
    device=resolve_device(device)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    out=Path(out)
    if (out/'config.json').exists():
        raise ValueError(f'Existing experiment: {out}; choose a new output directory')
    out.mkdir(parents=True,exist_ok=True)
    config.save(out/'config.json')
    model=make_model(config, critic_action_embedding=critic_action_embedding).to(device)
    print(f'Training device: {device}', flush=True)
    target=deepcopy(model).requires_grad_(False)
    if critic_action_embedding:
        optimizer = (
            torch.optim.Adam(list(model.actor_body.parameters())+list(model.actor_head.parameters()), lr=learning_rate, eps=1e-5),
            torch.optim.Adam(list(model.q_body.parameters())+list(model.q_head.parameters()), lr=learning_rate, eps=1e-5))
    else:
        optimizer=torch.optim.Adam(model.parameters(),lr=learning_rate,eps=1e-5)
    worlds=_env_pool.configure(config, n_envs)
    obs=_env_pool.reset([int(rng.integers(2**31)) for _ in worlds])
    completed=0
    next_eval=eval_interval if eval_interval else None
    next_checkpoint=checkpoint_interval
    episode_rows,evaluation_rows,update_rows=[],[],[]
    best=(-float('inf'),-float('inf'))
    metadata=dict(seed=seed,mode='belief',device=str(device),agent_transitions=0,
                  training_distribution='world.reset(seed)',n_envs=n_envs,rollout_steps=rollout_steps,
                  epochs=epochs,critic_epochs=critic_epochs,minibatch_size=minibatch_size,
                  learning_rate=learning_rate,entropy_coef=entropy_coef,policy_clip=policy_clip,
                  coma_advantage=coma_advantage,eval_seed=eval_seed,eval_episodes=eval_episodes,
                  checkpoint_kind='weights/target/optimizer; not an exact environment/RNG resume')
    metadata.update(critic_action_embedding=critic_action_embedding, eval_workers=eval_workers, target_kl=target_kl,
        num_minibatches=num_minibatches)
    if critic_action_embedding:
        metadata['actor_minibatch_unit']='individual_drone_decision'
        metadata.update(critic_before_actor=True,max_grad_norm=10.,
            value_normalization=False,value_clipping=None,huber_delta=10.)
    if num_minibatches is not None:metadata['minibatch_size']=None
    metadata.update(env_workers=_env_pool.workers,
        environment_execution='persistent_process_workers' if _env_pool.workers > 1 else 'serial')

    eval_resolvers = ((GUARDED_EXPLORATION_RESOLVER,) if eval_revisit_guard else
                     ('none', 'score') if config.belief_exploration_only else
                     ('none', 'score', 'distance'))
    best_policy = ('score' if config.belief_exploration_only and 'score' in eval_resolvers
                   else eval_resolvers[0])
    metadata['evaluation_policies'] = list(eval_resolvers)
    metadata['best_policy'] = best_policy
    if config.belief_exploration_only:
        metadata['evaluation_auxiliary_metrics'] = EXPLORATION_EVAL_METRICS.copy()

    def evaluate_at_current():
        nonlocal best
        if critic_action_embedding and eval_workers > 1:
            from .exploration_ppo import evaluate_exploration
            results = evaluate_exploration(model, config, eval_episodes, eval_seed,
                                            workers=eval_workers, resolvers=eval_resolvers)
        else:
            results = {resolver: evaluate_belief(model,config,eval_episodes,eval_seed,resolver)
                       for resolver in eval_resolvers}
        for resolver in eval_resolvers:
            summary,_=results[resolver]
            evaluation_rows.append(dict(agent_transitions=completed,policy=resolver,**summary))
            print(f'Eval {completed} [{resolver}]: {summary}',flush=True)
            if resolver==best_policy:
                key=(summary['team_return'],summary['mission_success'])
                if key>best:
                    best=key
                    save_belief_checkpoint(out/'best.pt',model,target,config,metadata,optimizer)
        _write_csv(out/'training_evaluations.csv',evaluation_rows)

    if critic_action_embedding:
        save_belief_checkpoint(out/'checkpoint_0.pt',model,target,config,metadata,optimizer)
    if next_eval is not None:
        evaluate_at_current()
    while completed<total_steps:
        stored,actions,logps,probabilities,values,rewards,dones=[],[],[],[],[],[],[]
        for _ in range(rollout_steps):
            batch=stack_observations(obs, device=device)
            with torch.no_grad():
                distribution=model.distribution(batch)
                action=distribution.sample()
                values.append(target.joint_q(batch,action).cpu().numpy())
            stored.append(batch)
            actions.append(action)
            logps.append(distribution.log_prob(action).detach())
            probabilities.append(distribution.probs.detach())
            step_reward,step_done=[],[]
            active_count=int(batch['active'].sum())
            completed+=active_count
            cpu_actions=action.cpu().numpy()
            cpu_probabilities=probabilities[-1].cpu().numpy()
            reset_ids, reset_seeds = [], []
            for i, result in enumerate(_env_pool.step(cpu_actions, cpu_probabilities)):
                obs[i],reward,terminated,truncated,metrics=result
                done=terminated or truncated
                step_reward.append(reward)
                step_done.append(done)
                if done:
                    episode_rows.append(dict(agent_transitions=completed,**metrics))
                    reset_ids.append(i)
                    reset_seeds.append(int(rng.integers(2**31)))
            if reset_ids:
                for i, observation in zip(reset_ids, _env_pool.reset(reset_seeds, reset_ids)):
                    obs[i] = observation
            rewards.append(step_reward)
            dones.append(step_done)
            if completed>=total_steps:
                break
        with torch.no_grad():
            boundary=stack_observations(obs, device=device)
            boundary_action=model.distribution(boundary).sample()
            boundary_q=target.joint_q(boundary,boundary_action).cpu().numpy()
        next_values=np.concatenate((np.asarray(values)[1:],boundary_q[None]),axis=0)
        returns=_td_lambda_returns(np.asarray(rewards,dtype=np.float32),next_values,
                                    np.asarray(dones,dtype=np.float32),config.discount_gamma,config.gae_lambda)
        batch={k:torch.cat([o[k] for o in stored]) for k in stored[0]}
        diagnostics=update_model(model,target,optimizer,batch,torch.cat(actions),torch.cat(logps),
                                 torch.cat(probabilities),torch.as_tensor(returns.flatten(), device=device),
                                 epochs,critic_epochs,minibatch_size,entropy_coef,policy_clip,coma_advantage,target_kl,
                                 num_minibatches)
        metadata['agent_transitions']=completed
        update_rows.append(dict(agent_transitions=completed,**diagnostics))
        print(f'Update {completed}/{total_steps}: {diagnostics}',flush=True)
        _write_csv(out/'training_updates.csv',update_rows)
        _write_csv(out/'training_episodes.csv',episode_rows)
        if completed>=next_checkpoint:
            # Filename uses actual collected transitions, never a nominal
            # threshold whose weights were collected later.
            save_belief_checkpoint(out/f'checkpoint_{completed}.pt',model,target,config,metadata,optimizer)
            while next_checkpoint<=completed:
                next_checkpoint+=checkpoint_interval
        if next_eval is not None and completed>=next_eval:
            evaluate_at_current()
            while next_eval<=completed:
                next_eval+=eval_interval
        save_belief_checkpoint(out/'latest.pt',model,target,config,metadata,optimizer)
    save_belief_checkpoint(out/'belief_target_coma.pt',model,target,config,metadata,optimizer)
    (out/'training_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    return model,episode_rows,evaluation_rows,completed


def command_train(args, config):
    if args.algorithm!='target_coma':
        raise ValueError('Belief mode uses --algorithm target_coma')
    if (args.guided_training or args.lookahead_credit or args.deadline_mask or args.actor_samples!='all'
            or args.target_coma_critic not in ('graph', 'action_embedding') or args.target_coma_actor!='attention'
            or args.policy_temperature!=1 or config.sticky_assignment):
        raise ValueError('Belief mode requires graph/action_embedding critic, attention actor and no legacy interventions')
    if args.target_coma_critic == 'action_embedding' and (not config.belief_exploration_only
                                                       or getattr(args, 'exploration_ppo', False)):
        raise ValueError('Action-embedding belief COMA requires exploration without --exploration-ppo')
    if args.critic_minibatch_size is not None and args.critic_minibatch_size!=args.minibatch_size:
        raise ValueError('Belief mode uses a shared --minibatch-size in environment steps')
    if getattr(args, 'exploration_ppo', False):
        from .exploration_ppo import train_exploration_ppo
        return train_exploration_ppo(config, args.steps, args.out, seed=args.seed,
            n_envs=args.n_envs, rollout_decisions=args.rollout_steps, epochs=args.epochs,
            critic_epochs=args.critic_epochs or args.epochs, minibatch_size=args.minibatch_size or 32,
            learning_rate=args.learning_rate, entropy_coef=args.entropy_coef, policy_clip=args.policy_clip,
            eval_interval=args.eval_interval, eval_episodes=args.eval_episodes, eval_seed=args.eval_seed,
            device=args.device, eval_workers=args.eval_workers, eval_screen_episodes=args.eval_screen_episodes,
            env_workers=args.env_workers,
            rollout_physics_steps=args.rollout_steps if getattr(args,'exploration_physics_rollout',False) else None,
            target_kl=getattr(args,'target_kl',None),num_minibatches=getattr(args,'num_minibatches',None),
            eval_revisit_guard=getattr(args, 'eval_revisit_guard', False),
            checkpoint_interval=getattr(args, 'exploration_checkpoint_interval', 500000))
    return train_belief(config,args.steps,args.out,seed=args.seed,n_envs=args.n_envs,
            rollout_steps=args.rollout_steps,epochs=args.epochs,critic_epochs=args.critic_epochs or args.epochs,
            minibatch_size=args.minibatch_size or 32,learning_rate=args.learning_rate,
            entropy_coef=args.entropy_coef,policy_clip=args.policy_clip,eval_interval=args.eval_interval,
            eval_episodes=args.eval_episodes,eval_seed=args.eval_seed,coma_advantage=args.coma_advantage,
            checkpoint_interval=(getattr(args, 'exploration_checkpoint_interval', 500000)
                                 if config.belief_exploration_only else 100000),
            eval_revisit_guard=getattr(args, 'eval_revisit_guard', False),
            device=getattr(args, 'device', 'auto'),
            critic_action_embedding=args.target_coma_critic == 'action_embedding',
            eval_workers=args.eval_workers, env_workers=args.env_workers,
            target_kl=getattr(args, 'target_kl', None),num_minibatches=getattr(args,'num_minibatches',None))


def command_evaluate(args, config):
    torch.set_num_threads(1)
    model,config,_=load_belief_checkpoint(args.model,config) if args.model else (None,config,None)
    summaries,all_rows,runs={},[],{}
    policies = (('none','score') if config.belief_exploration_only and model is not None else
                ('random','nearest','type_priority') + (('none','score','distance') if model else ()))
    if getattr(args, 'belief_lookahead', False):
        if not config.belief_exploration_only or config.belief_representation != 'gaussian_uniform':
            raise ValueError('--belief-lookahead requires Gaussian polygon exploration mode')
        policies = (*policies, 'belief_lookahead') if model is not None else ('belief_lookahead',)
    for name in policies:
        baseline=name if name in ('random','nearest','type_priority','belief_lookahead') else None
        frames=[]
        summary,rows=evaluate_belief(model,config,args.episodes,args.seed,
                                    resolver=name if baseline is None else 'none',baseline=baseline,
                                    replay_frames=frames)
        summaries[name]=summary
        runs[name]=frames
        all_rows.extend(dict(policy=name,**r) for r in rows)
        print(f'{name}: {summary}',flush=True)
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    config.save(out/'config.json')
    _write_csv(out/'episodes.csv',all_rows)
    from .belief_report import replay
    replay(out/'replay.html',config,runs,args.seed+args.episodes-1)
    (out/'summary.json').write_text(json.dumps(dict(mode='belief',seed=args.seed,episodes=args.episodes,
        movement='dubins',lawnmower=config.belief_lawnmower,
        distribution='world.reset(seed)',summaries=summaries),indent=2)+'\n')
