"""Centralized PPO for cooperative final_mission-target prioritization.

Each drone's shared actor sees the global state and its one-hot identity.
The actor masks completed targets and targets whose final_mission slots are full.
"""
from pathlib import Path
from copy import deepcopy
from dataclasses import replace
from .minibatches import split_minibatches
import csv
import numpy as np
from tqdm.auto import tqdm
try:
    import torch
    from torch import nn
    from torch.distributions import Categorical
except ImportError as exc:
    raise ImportError("Install the rl extra: pip install -e '.[rl]'") from exc
from .env import PROGRESS_REWARD_RATE, EVALUATION_TASKS, SUCCESS_THRESHOLDS, evaluation_task_for_episode, final_mission_action

def _uses_balanced_thresholds(config):
    return config.n_targets == 5 and config.min_targets == 5 and (not config.randomize_counts) and (not config.randomize_target_composition)

def _evaluation_threshold(config, episode):
    return SUCCESS_THRESHOLDS[episode % len(SUCCESS_THRESHOLDS)] if _uses_balanced_thresholds(config) and evaluation_task_for_episode(config, episode) is None else None

def _validate_evaluation_episodes(config, episodes):
    if evaluation_task_for_episode(config, 0) is not None:
        if episodes % len(EVALUATION_TASKS) != 0:
            raise ValueError(f'evaluation episodes must be a multiple of {len(EVALUATION_TASKS)} to represent every task equally')
    elif _uses_balanced_thresholds(config) and episodes % len(SUCCESS_THRESHOLDS) != 0:
        raise ValueError(f'evaluation episodes must be a multiple of {len(SUCCESS_THRESHOLDS)} to represent every B case equally')

def resolve_device(device='auto'):
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    result = torch.device(device)
    if result.type == 'cuda' and (not torch.cuda.is_available()):
        raise ValueError('CUDA requested but unavailable; install CUDA-enabled PyTorch or use --device cpu')
    return result

def model_tensor(model, value, dtype=None):
    return torch.as_tensor(value, dtype=dtype, device=next(model.parameters()).device)

class ValueNorm(nn.Module):

    def __init__(self, beta=0.99999, epsilon=1e-05):
        super().__init__()
        self.beta = beta
        self.epsilon = epsilon
        self.register_buffer('running_mean', torch.zeros(()))
        self.register_buffer('running_mean_sq', torch.zeros(()))
        self.register_buffer('debiasing_term', torch.zeros(()))

    def moments(self):
        denominator = self.debiasing_term.clamp(min=self.epsilon)
        mean = self.running_mean / denominator
        variance = (self.running_mean_sq / denominator - mean.square()).clamp(min=0.01)
        return (mean, variance)

    @torch.no_grad()
    def update(self, returns):
        self.running_mean.mul_(self.beta).add_(returns.mean() * (1 - self.beta))
        self.running_mean_sq.mul_(self.beta).add_(returns.square().mean() * (1 - self.beta))
        self.debiasing_term.mul_(self.beta).add_(1 - self.beta)

    def normalize(self, returns):
        (mean, variance) = self.moments()
        return (returns - mean) / variance.sqrt()

    def denormalize(self, values):
        (mean, variance) = self.moments()
        return values * variance.sqrt() + mean

def _initialization_mlp(input_dim, hidden):
    body = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden), nn.ReLU(), nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.ReLU(), nn.LayerNorm(hidden))
    for layer in body.modules():
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, gain=nn.init.calculate_gain('relu'))
            nn.init.zeros_(layer.bias)
    return body

class _ActorCriticBase(nn.Module):
    """Shared global-state actor with agent ID and a team-state critic."""
    one_hot_target_type = True
    relative_actor_coordinates = True
    algorithm = 'target_coma'
    autoregressive = False
    uses_previous_action_probabilities = True

    def __init__(self, n_targets, n_agents, hidden=64):
        super().__init__()
        self.n_targets = n_targets
        self.n_agents = n_agents
        self.target_features = 6 if self.one_hot_target_type else 4
        self.state_dim = 3 + 5 * n_agents + self.target_features * n_targets + n_agents * n_targets
        self.obs_dim = self.state_dim + n_agents
        self.hidden = hidden
        self.actor_body = _initialization_mlp(self.obs_dim, hidden)
        self.target_head = nn.Linear(hidden, n_targets)
        self.critic_body = _initialization_mlp(self.state_dim, hidden)
        self.value_head = nn.Linear(hidden, 1)
        nn.init.orthogonal_(self.target_head.weight, gain=0.01)
        nn.init.zeros_(self.target_head.bias)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)
        self.value_normalizer = ValueNorm()

    def actor_logits(self, obs):
        h = self.actor_body(obs)
        return self.target_head(h)

    def observation(self, world, previous_action_probabilities=None):
        return actor_observation(world, relative=self.relative_actor_coordinates, one_hot=self.one_hot_target_type, previous_action_probabilities=previous_action_probabilities)

    def available_actions(self, world):
        global_obs = model_tensor(self, actor_observation(world, one_hot=self.one_hot_target_type), dtype=torch.float32)
        available = self.target_mask(global_obs).cpu().numpy()
        if getattr(self, 'training_settings', {}).get('deadline_mask', False):
            from .final_mission_lookahead import deadline_action_mask
            available = deadline_action_mask(world, available)
        return available

    def target_mask(self, obs):
        target_start = 3 + 5 * self.n_agents
        width = self.target_features
        target_records = obs[..., target_start:target_start + width * self.n_targets].reshape(*obs.shape[:-1], self.n_targets, width)
        work_units = target_records[..., -1]
        type_one = target_records[..., 2] > 0.5 if self.one_hot_target_type else target_records[..., 2] < 0.5
        drone_start = 3
        drone_records = obs[..., drone_start:drone_start + 5 * self.n_agents]
        participating = drone_records[..., 3::5] > 0.5
        assignment_start = target_start + width * self.n_targets
        assignment_end = assignment_start + self.n_targets * self.n_agents
        assignments = obs[..., assignment_start:assignment_end].reshape(*obs.shape[:-1], self.n_targets, self.n_agents) > 0.5
        occupied = (assignments & participating.unsqueeze(-2)).sum(dim=-1)
        capacity = torch.where(type_one, 2, 1)
        remaining_work_units = torch.round(work_units * 2).long()
        capacity = torch.minimum(capacity, remaining_work_units)
        identities = obs[..., -self.n_agents:].argmax(dim=-1)
        own_participation = participating.gather(-1, identities.unsqueeze(-1)).squeeze(-1)
        own_assignment = assignments.gather(-1, identities[..., None, None].expand(*identities.shape, self.n_targets, 1)).squeeze(-1)
        own_slot = own_participation.unsqueeze(-1) & own_assignment
        mask = (work_units > 0) & ((occupied < capacity) | own_slot)
        mask = mask.clone()
        mask[..., 0] |= ~mask.any(dim=-1)
        return mask

    def distributions(self, obs, action_mask=None):
        if action_mask is None:
            action_mask = self.target_mask(obs)
        temperature = getattr(self, 'training_settings', {}).get('policy_temperature', 1.0)
        logits = (self.actor_logits(obs) / temperature).masked_fill(~action_mask, -torch.inf)
        return Categorical(logits=logits)

    def values(self, state):
        h = self.critic_body(state)
        return self.value_head(h).squeeze(-1)

    def act(self, obs, deterministic=False, action_mask=None):
        if action_mask is None:
            action_mask = self.target_mask(obs)
        dist = self.distributions(obs, action_mask)
        target = dist.probs.argmax(-1) if deterministic else dist.sample()
        return (final_mission_action(target.cpu().numpy()), {'logp': dist.log_prob(target), 'action_mask': action_mask, 'probs': dist.probs})

    def evaluate_actions(self, obs, target, action_mask):
        dist = self.distributions(obs, action_mask)
        return (dist.log_prob(target), dist.entropy())

class _CounterfactualBase(_ActorCriticBase):
    """PPO actor trained with counterfactual advantages."""
    algorithm = 'target_coma'

    def __init__(self, n_targets, n_agents, hidden=64):
        super().__init__(n_targets, n_agents, hidden)
        joint_action_dim = n_agents * n_targets
        self.q_body = _initialization_mlp(self.state_dim + joint_action_dim, hidden)
        self.q_head = nn.Linear(hidden, 1)
        nn.init.orthogonal_(self.q_head.weight, gain=1.0)
        nn.init.zeros_(self.q_head.bias)

    def joint_q(self, state, joint_action):
        encoded_action = torch.nn.functional.one_hot(joint_action.long(), self.n_targets).to(state.dtype).flatten(-2)
        features = torch.cat((state, encoded_action), dim=-1)
        return self.q_head(self.q_body(features)).squeeze(-1)

    def counterfactual_advantages(self, state, joint_action, action_probabilities, sampled_returns=None):
        """Hold other actions fixed and marginalize only each agent's action."""
        batch = state.shape[0]
        alternatives = joint_action[:, None, None, :].expand(batch, self.n_agents, self.n_targets, self.n_agents).clone()
        agent = torch.arange(self.n_agents, device=state.device)
        action = torch.arange(self.n_targets, device=state.device)
        alternatives[:, agent[:, None], action[None, :], agent[:, None]] = action
        expanded_state = state[:, None, None, :].expand(batch, self.n_agents, self.n_targets, self.state_dim)
        q_values = self.joint_q(expanded_state.reshape(-1, self.state_dim), alternatives.reshape(-1, self.n_agents)).reshape(batch, self.n_agents, self.n_targets)
        actual_q = q_values.gather(-1, joint_action.unsqueeze(-1)).squeeze(-1)
        baseline = (action_probabilities * q_values).sum(dim=-1)
        outcome = actual_q if sampled_returns is None else sampled_returns[:, None]
        return outcome - baseline

class _TargetQBase(_CounterfactualBase):
    """Q-only counterfactual PPO; target Q and returns use raw reward units."""
    critic_previous_probabilities = True
    critic_mask_inactive_intent = False

    def __init__(self, n_targets, n_agents, hidden=64):
        super().__init__(n_targets, n_agents, hidden)
        del self.critic_body, self.value_head, self.value_normalizer
        if self.critic_previous_probabilities:
            self.state_dim += n_agents * n_targets
            self.q_body = _initialization_mlp(self.state_dim + n_agents * n_targets, hidden)
        self.target_q_body = deepcopy(self.q_body).requires_grad_(False)
        self.target_q_head = deepcopy(self.q_head).requires_grad_(False)

    def values(self, state):
        raise RuntimeError('COMA uses joint_q(state, action), not a separate V critic')

    def target_joint_q(self, state, joint_action):
        action = torch.nn.functional.one_hot(joint_action.long(), self.n_targets).to(state.dtype).flatten(-2)
        return self.target_q_head(self.target_q_body(torch.cat((state, action), -1))).squeeze(-1)

    @torch.no_grad()
    def update_target(self, tau=0.01):
        for (online, target) in ((self.q_body, self.target_q_body), (self.q_head, self.target_q_head)):
            for (source, destination) in zip(online.parameters(), target.parameters()):
                destination.lerp_(source, tau)

class DecisionSchedule:

    def __init__(self, config):
        self.interval = config.decision_interval
        self.commit_target = config.commit_target
        self.targets = np.full(config.n_agents, -1, dtype=int)
        self.next_decision = np.zeros(config.n_agents, dtype=int)
        self.previous_action_probabilities = np.full((config.n_agents, config.n_targets), 1.0 / config.n_targets, dtype=np.float32)

    def reset(self):
        self.targets.fill(-1)
        self.next_decision.fill(0)
        self.previous_action_probabilities.fill(1.0 / self.previous_action_probabilities.shape[-1])

    def mask(self, world, available):
        if world.t == 0:
            self.reset()
        mask = available.copy()
        decision = np.zeros(world.n, dtype=bool)
        if not np.any(world.target_exists & ~world.target_completed & (world.target_work_units > 0)):
            # Numerical fallback slot zero is not an actual policy decision.
            return mask, decision
        locks = world.locked_targets()
        for agent in range(world.n):
            if not world.agent_active[agent]:
                continue
            target = self.targets[agent]
            if locks[agent] >= 0:
                target = int(locks[agent])
            elif target < 0 or (not self.commit_target and world.t >= self.next_decision[agent]) or (not available[agent, target]):
                decision[agent] = True
                continue
            mask[agent] = False
            mask[agent, target] = True
        return (mask, decision)

    def record(self, world, targets, decision, probabilities=None):
        self.targets[decision] = targets[decision]
        self.next_decision[decision] = world.t + self.interval
        if probabilities is not None:
            self.previous_action_probabilities[:] = probabilities

def _normalized_drone_velocities(world):
    """Measured displacement/dt, in world axes, normalized by movement speed."""
    return (world.vel / world.c.final_mission_speed * world.agent_active[:, None]).astype(np.float32)

def _model_observation(model, world, schedule):
    if getattr(model, 'actor_previous_actions', False):
        return model.observation(world, schedule.previous_action_probabilities, schedule.targets)
    if model.uses_previous_action_probabilities:
        return model.observation(world, schedule.previous_action_probabilities)
    return model.observation(world)

def _model_critic_state(model, world, schedule):
    state = critic_state(world, one_hot=model.one_hot_target_type)[0]
    if getattr(model, 'compact_inputs', False):
        target_start = 3 + 5 * model.n_agents
        drones = state[3:target_start].reshape(model.n_agents, 5)
        target_end = target_start + model.target_features * model.n_targets
        body = getattr(model, 'q_body', None)
        if body is None:
            body = model.critic_body
        status = 3 if getattr(body, 'drone_status', 'progress') == 'busy' else 4
        parts = [state[:1], drones[:, [0, 1, 2, status]].reshape(-1), state[target_start:target_end]]
        if model.critic_final_mission_participants:
            parts.append(world.final_mission_participants.astype(np.float32).reshape(-1))
        state = np.concatenate(parts)
    if getattr(model, 'critic_previous_probabilities', False):
        probabilities = np.full_like(schedule.previous_action_probabilities, 1.0 / model.n_targets) if world.t == 0 else schedule.previous_action_probabilities
        if getattr(model, 'critic_mask_inactive_intent', False):
            probabilities = probabilities * world.agent_active[:, None]
        state = np.concatenate((state, probabilities.T.reshape(-1)))
    if getattr(model, 'critic_previous_actions', False):
        previous = np.zeros((model.n_agents, model.n_targets), dtype=np.float32)
        if world.t > 0:
            valid = world.agent_active & (schedule.targets >= 0)
            previous[np.flatnonzero(valid), schedule.targets[valid]] = 1.0
        state = np.concatenate((state, previous.T.reshape(-1)))
    if getattr(model, 'drone_velocity', False):
        state = np.concatenate((state, _normalized_drone_velocities(world).reshape(-1)))
    return state

def allocated_actions(model, worlds, schedules, deterministic=False):
    """Sample every drone once and pass the joint action through unchanged."""
    if getattr(model, 'training_settings', {}).get('action_selection') == 'sequential_current_choices':
        from .assignment_learning import sequential_actions
        return sequential_actions(model, worlds, schedules, deterministic)
    for (world, schedule) in zip(worlds, schedules):
        if world.t == 0:
            schedule.reset()
    observations = np.stack([_model_observation(model, world, schedule) for (world, schedule) in zip(worlds, schedules)])
    available = np.stack([model.available_actions(world) for world in worlds])
    scheduled = [schedule.mask(world, available[index]) for (index, (world, schedule)) in enumerate(zip(worlds, schedules))]
    masks = np.stack([entry[0] for entry in scheduled])
    decisions = np.stack([entry[1] for entry in scheduled])
    active = np.stack([world.agent_active for world in worlds])
    tensor_obs = model_tensor(model, observations, dtype=torch.float32)
    (action, stats) = model.act(tensor_obs, deterministic=deterministic, action_mask=model_tensor(model, masks))
    targets = action['target']
    probabilities = stats['probs'].detach().cpu().numpy().copy() if 'probs' in stats else None
    traces = [dict(obs=observations, target=targets.copy(), logp=stats['logp'].detach().cpu().numpy(), probs=probabilities, action_mask=stats['action_mask'].detach().cpu().numpy().copy(), decision=decisions.copy())]
    for (index, (world, schedule)) in enumerate(zip(worlds, schedules)):
        changed = active[index] & decisions[index]
        schedule.record(world, targets[index], changed, None if probabilities is None else probabilities[index])
    return (final_mission_action(targets), traces)

def evaluation_resolved_action(model, world, schedule, deterministic=True):
    """Actor-score rejection/reselection used only for evaluation."""
    (action, traces) = allocated_actions(model, [world], [schedule], deterministic)
    trace = traces[0]
    targets = action['target'][0].copy()
    initial = targets.copy()
    tensor_obs = model_tensor(model, trace['obs'], dtype=torch.float32)
    with torch.no_grad():
        scores = model.actor_logits(tensor_obs, targets=model_tensor(model, initial[None])) if model.autoregressive else model.actor_logits(tensor_obs)
    priority = scores[0].detach().cpu().numpy()
    available = model.available_actions(world)
    masks = trace['action_mask'][0].copy()
    locked = world.locked_targets()
    rejected_before = np.zeros_like(masks)
    probabilities = trace['probs'][0].copy() if trace['probs'] is not None else None
    for _ in range(world.n * world.c.n_targets + 1):
        rejected = []
        for target in range(world.c.n_targets):
            candidates = np.flatnonzero(world.agent_active & (targets == target))
            capacity = min(2 if world.target_type[target] == 1 else 1, int(world.target_work_units[target]))
            ranked = sorted(candidates, key=lambda agent: (locked[agent] != target, -float(priority[agent, target]), int(agent)))
            rejected.extend((agent for agent in ranked[capacity:] if locked[agent] < 0))
        if not rejected:
            break
        movable = []
        for agent in rejected:
            rejected_before[agent, targets[agent]] = True
            alternatives = available[agent] & ~rejected_before[agent]
            if alternatives.any():
                masks[agent] = alternatives
                movable.append(agent)
        if not movable:
            break
        sampling_mask = masks.copy()
        for agent in range(world.n):
            if agent not in movable:
                sampling_mask[agent] = False
                sampling_mask[agent, targets[agent]] = True
        (proposed, stats) = model.act(model_tensor(model, trace['obs']), deterministic=deterministic, action_mask=model_tensor(model, sampling_mask[None]))
        targets[movable] = proposed['target'][0, movable]
        if probabilities is not None:
            probabilities[movable] = stats['probs'][0, movable].detach().cpu().numpy()
    changed = world.agent_active & (trace['decision'][0] | (targets != initial))
    schedule.record(world, targets, changed, probabilities)
    return (final_mission_action(targets), {'allocation_traces': traces, 'resolver_changed': targets != initial})

def scheduled_action(model, world, schedule, deterministic=True, resolver=False):
    if resolver:
        return evaluation_resolved_action(model, world, schedule, deterministic)
    (action, traces) = allocated_actions(model, [world], [schedule], deterministic)
    return (final_mission_action(action['target'][0]), {'allocation_traces': traces})

def save_checkpoint(path, model, metadata):
    settings = dict(getattr(model, 'training_settings', {}))
    settings['actor_candidate_self_attention'] = getattr(model.actor_body, 'candidate_context', None) is not None
    torch.save({'state_dict': model.state_dict(), 'obs_dim': model.obs_dim, 'n_targets': model.n_targets, 'n_agents': model.n_agents, 'architecture': model.architecture, 'hidden': model.hidden, 'training_settings': settings, 'metadata': metadata}, Path(path))

def checkpoint_payload(path):
    from torch.torch_version import TorchVersion
    safe_context = getattr(torch.serialization, 'safe_globals', None)
    if safe_context is not None:
        with safe_context([TorchVersion]):
            payload = torch.load(Path(path), map_location='cpu', weights_only=True)
    else:
        torch.serialization.add_safe_globals([TorchVersion])
        payload = torch.load(Path(path), map_location='cpu', weights_only=True)
    # Accept the historical serialized identifier without exposing it as a name.
    if payload.get('architecture') in ('final_mission_target_coma_v' + str(15),
                                       'strike_target_coma_v' + str(15)):
        payload['architecture'] = 'target_allocation'
    return payload

def model_from_checkpoint(path, config, device='cpu'):
    payload = checkpoint_payload(path)
    if payload.get('architecture') not in ('target_allocation','target_allocation_temporal','target_allocation_value'):
        raise ValueError('Target Allocation requires a Target Allocation checkpoint')
    from .final_mission_target_actor import TargetAllocationActorCritic
    if payload['architecture'] == 'target_allocation_value':
        from .final_mission_target_actor import TargetAllocationValueActorCritic
        model = TargetAllocationValueActorCritic(config.n_targets, config.n_agents, payload.get('hidden', 64),
            actor_absolute_positions=payload['state_dict']['actor_body.query_encoder.0.weight'].shape[1] == 14,
            team_attention_pool='critic_body.team_query' in payload['state_dict'])
        load_checkpoint(path, model)
        return model.to(resolve_device(device))
    actor_absolute = payload['state_dict']['actor_body.query_encoder.0.weight'].shape[1] == 14
    from .peer_critic import critic_options
    options = critic_options(payload['state_dict'])
    options.pop('critic_compact_regions')
    options.pop('critic_global_context')
    options.pop('critic_team_attention_pool', None)
    if payload['architecture']=='target_allocation_temporal':
        from .temporal_critic import TemporalActorCritic
        settings=payload.get('training_settings',{})
        if settings.get('temporal_horizon')!=config.horizon or settings.get('temporal_gamma')!=config.discount_gamma:
            raise ValueError('Temporal checkpoint requires matching horizon and discount')
        options.pop('critic_peer_attention')
        model=TemporalActorCritic(config.n_targets,config.n_agents,payload.get('hidden',64),config.horizon,config.discount_gamma,actor_time_embedding='actor_body.time_encoder.weight' in payload['state_dict'],
            actor_absolute_positions=actor_absolute, **options)
    else:
        model = TargetAllocationActorCritic(config.n_targets, config.n_agents, payload.get('hidden', 64),
            actor_time_embedding='actor_body.time_encoder.weight' in payload['state_dict'],
            actor_absolute_positions=actor_absolute, **options)
    load_checkpoint(path, model)
    return model.to(resolve_device(device))

def load_checkpoint(path, model):
    payload = checkpoint_payload(path)
    if payload.get('architecture') != model.architecture:
        raise ValueError('Checkpoint architecture does not match the requested policy')
    if ('actor_body.time_encoder.weight' in payload['state_dict']) != model.actor_body.time_embedding:
        raise ValueError('Actor time architecture differs: start a new run for vector time embedding; use model_from_checkpoint to evaluate legacy checkpoints')
    saved_query_width = payload['state_dict']['actor_body.query_encoder.0.weight'].shape[1]
    if saved_query_width != model.actor_body.query_encoder[0].in_features:
        raise ValueError('Actor inputs differ; use model_from_checkpoint to load the saved input layout')
    if model.architecture == 'target_allocation_value':
        saved_pool = 'critic_body.team_query' in payload['state_dict']
        if model.critic_body.team_attention_pool != saved_pool:
            from .context_value import ContextValueBody
            model.critic_body = ContextValueBody(model.hidden, team_attention_pool=saved_pool).to(next(model.parameters()).device)
        model.load_state_dict(payload['state_dict'])
        model.training_settings = payload.get('training_settings', {})
        return payload.get('metadata', {})
    # Match the saved topology exactly; old graph checkpoints keep their behavior.
    from .peer_critic import allocation_critic_from_weights
    temporal = model.architecture == 'target_allocation_temporal'
    kwargs = dict(horizon=model.q_body.horizon, gamma=model.q_body.gamma) if temporal else {}
    device = next(model.parameters()).device
    saved_body = {key[len('q_body.'):]: value for key, value in payload['state_dict'].items()
                  if key.startswith('q_body.')}
    current_body = model.q_body.state_dict()
    if current_body.keys() != saved_body.keys() or any(current_body[key].shape != saved_body[key].shape for key in current_body):
        model.q_body = allocation_critic_from_weights(payload['state_dict'], model.hidden, **kwargs).to(device)
        model.target_q_body = deepcopy(model.q_body).requires_grad_(False)
    model.load_state_dict(payload['state_dict'])
    model.training_settings = payload.get('training_settings', {})
    return payload.get('metadata', {})

def critic_state(world, one_hot=True):
    """Global mission, drone, target, and current-assignment state."""
    c = world.c
    value_scale = max(1.0, 5.0 * c.n_targets)
    mission = np.array([(c.horizon - world.t) / c.horizon, world.formation_one_initial_score / value_scale, world.score / value_scale])
    participation = world.final_mission_participants.any(axis=0)
    drones = np.column_stack((world.pos / c.size, world.agent_active.astype(float), participation.astype(float), world.agent_final_mission_progress / c.service_steps_per_unit))
    target_type = (world.target_type[:, None] == np.arange(1, 4)).astype(float) * world.target_exists[:, None] if one_hot else world.target_type / 3.0
    targets = np.column_stack((np.nan_to_num(world.targets, nan=0.0) / c.size, target_type, world.target_work_units / 2.0))
    state = np.concatenate((mission, drones.ravel(), targets.ravel(), world.target_assignment.astype(float).ravel())).astype(np.float32)
    return np.repeat(state[None], world.c.n_agents, axis=0)

def actor_observation(world, relative=True, one_hot=True, previous_action_probabilities=None):
    """Team state plus either hard assignments or previous policy probabilities."""
    state = critic_state(world, one_hot=one_hot)
    width = 6 if one_hot else 4
    if previous_action_probabilities is not None:
        probabilities = np.asarray(previous_action_probabilities, dtype=np.float32)
        expected = (world.n, world.c.n_targets)
        if probabilities.shape != expected:
            raise ValueError(f'Expected previous action probabilities with shape {expected}, got {probabilities.shape}')
        assignment_start = 3 + 5 * world.n + width * world.c.n_targets
        state[:, assignment_start:assignment_start + probabilities.size] = probabilities.T.reshape(-1)
    if relative:
        target_start = 3 + 5 * world.n
        for agent in range(world.n):
            origin = world.pos[agent] / world.c.size
            drones = state[agent, 3:target_start].reshape(world.n, 5)
            drones[:, :2] -= origin
            targets = state[agent, target_start:target_start + width * world.c.n_targets].reshape(-1, width)
            targets[:, :2] -= origin
            targets[~world.target_exists, :2] = 0
    identity = np.eye(world.n, dtype=np.float32)
    return np.concatenate((state, identity), axis=1)

def _advantages(reward, value, next_value, done, gamma=0.99, gae_lambda=0.97):
    advantage = np.zeros_like(reward)
    carry = np.zeros(reward.shape[1], dtype=np.float32)
    for t in reversed(range(len(reward))):
        delta = reward[t] + gamma * next_value[t] * (1 - done[t]) - value[t]
        carry = delta + gamma * gae_lambda * (1 - done[t]) * carry
        advantage[t] = carry
    return (advantage, advantage + value)

def _batch(obs, state, target, logp, action_mask, advantage, returns, active, decision, old_values, critic_active=None):
    observations = np.asarray(obs)
    states = np.asarray(state)
    target_array = np.asarray(target)
    joint_target_array = np.where(np.asarray(active), target_array, 0)
    return dict(obs=torch.as_tensor(observations.reshape(-1, observations.shape[-1]), dtype=torch.float32), state=torch.as_tensor(states.reshape(-1, states.shape[-1]), dtype=torch.float32), target=torch.as_tensor(target_array.reshape(-1), dtype=torch.long), joint_action=torch.as_tensor(joint_target_array.reshape(-1, target_array.shape[-1]), dtype=torch.long), logp=torch.as_tensor(np.asarray(logp).reshape(-1), dtype=torch.float32), action_mask=torch.as_tensor(np.asarray(action_mask).reshape(-1, np.asarray(action_mask).shape[-1]), dtype=torch.bool), advantage=torch.as_tensor(np.asarray(advantage).reshape(-1), dtype=torch.float32), returns=torch.as_tensor(np.asarray(returns).reshape(-1), dtype=torch.float32), old_values=torch.as_tensor(np.asarray(old_values).reshape(-1), dtype=torch.float32), active=torch.as_tensor(np.asarray(active).reshape(-1), dtype=torch.bool), critic_active=torch.as_tensor((np.asarray(active).any(axis=-1) if critic_active is None else np.asarray(critic_active)).reshape(-1), dtype=torch.bool), decision=torch.as_tensor((np.asarray(active) & np.asarray(decision)).reshape(-1), dtype=torch.bool))

def _scale_actor_advantage(advantage, decision):
    """Apply the conventional PPO mean/std normalization to decisions."""
    chosen = advantage[decision]
    if not len(chosen):
        return advantage
    return (advantage - chosen.mean()) / (chosen.std(unbiased=False) + 1e-05)

def _value_loss(model, values, old_values, returns, active):
    if not getattr(model, 'training_settings', {}).get('value_normalization', False):
        return nn.functional.huber_loss(values[active], returns[active], delta=10.)
    model.value_normalizer.update(returns)
    normalized = model.value_normalizer.normalize(returns)
    clipped = old_values + (values - old_values).clamp(-0.2, 0.2)

    def huber(error):
        magnitude = error.abs()
        quadratic = magnitude.clamp(max=10.0)
        return 0.5 * quadratic.square() + 10.0 * (magnitude - quadratic)
    loss = torch.maximum(huber(normalized - values), huber(normalized - clipped))
    return loss[active].mean()

def _critic_parameters(model):
    if isinstance(model, _TargetQBase):
        return list(model.q_body.parameters()) + list(model.q_head.parameters())
    parameters = list(model.critic_body.parameters()) + list(model.value_head.parameters())
    if isinstance(model, _TargetQBase):
        parameters += list(model.q_body.parameters()) + list(model.q_head.parameters())
    return parameters

def _td_lambda_returns(rewards, next_q, done, gamma, trace_lambda):
    """Terminal cuts the trace; rollout cutoff bootstraps from target Q."""
    returns = np.empty_like(rewards)
    carry = next_q[-1].copy()
    for t in reversed(range(len(rewards))):
        carry = rewards[t] + gamma * (1 - done[t]) * ((1 - trace_lambda) * next_q[t] + trace_lambda * carry)
        returns[t] = carry
    return returns

def _coma_update(model, optimizers, batch, probabilities, epochs, minibatch_size):
    """Fit Q first, then freeze counterfactual advantages for all PPO epochs."""
    optimizer = optimizers[1]
    losses = []
    size = len(batch['state'])
    settings = getattr(model, 'training_settings', {})
    width = settings.get('critic_minibatch_size') or minibatch_size or size
    for _ in range(settings.get('critic_epochs') or epochs):
        order = torch.randperm(size, device=batch['state'].device)
        for indices in split_minibatches(order, width, settings.get('num_minibatches')):
            indices = indices[batch['critic_active'][indices]]
            if not len(indices):
                continue
            if 'temporal_previous' in batch:
                loss=model.q_body.completion_loss(batch['state'][indices],batch['joint_action'][indices],batch['temporal_previous'][indices],batch['temporal_next'][indices],batch['temporal_observed'][indices])
            else:
                prediction = model.joint_q(batch['state'][indices], batch['joint_action'][indices])
                loss = torch.nn.functional.huber_loss(prediction, batch['returns'][indices], delta=10.0)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(_critic_parameters(model), settings.get('max_grad_norm', 10.0))
            optimizer.step()
            model.update_target(tau=settings.get('target_q_polyak_tau', 0.01))
            losses.append(loss.item())
    batch = dict(batch)
    with torch.no_grad():
        advantages = [model.counterfactual_advantages(batch['state'][start:start + 256], batch['joint_action'][start:start + 256], probabilities[start:start + 256], sampled_returns=batch['returns'][start:start + 256] if settings.get('coma_advantage') == 'sampled_return' else None) for start in range(0, size, 256)]
        batch['advantage'] = torch.cat(advantages).flatten()
        if 'lookahead_advantage' in batch:
            batch['advantage'] += settings.get('lookahead_credit', 0.0) * batch['lookahead_advantage']
    metrics = _ppo_update(model, optimizers, batch, epochs, minibatch_size)
    metrics['q_loss'] = float(np.mean(losses)) if losses else 0.0
    if 'temporal_previous' in batch:
        metrics['completion_nll']=metrics['q_loss']
        remaining=(batch['state'][:,0]*model.q_body.horizon).round().long()
        metrics['completion_full_horizon_fraction']=float((batch['temporal_observed'].sum(-1)>=remaining).float().mean())
    return metrics

def _optimizers(model, learning_rate=0.0005, actor_learning_rate=None):
    actor_rate = learning_rate if actor_learning_rate is None else actor_learning_rate
    if any(not np.isfinite(rate) or rate <= 0 for rate in (actor_rate, learning_rate)):
        raise ValueError('Actor and critic learning rates must be finite and positive')
    actor = list(model.actor_body.parameters()) + list(model.target_head.parameters())
    critic = _critic_parameters(model)
    return (torch.optim.Adam(actor, lr=actor_rate, eps=1e-05), torch.optim.Adam(critic, lr=learning_rate, eps=1e-05))

def _ppo_update(model, optimizers, batch, epochs, minibatch_size=None):
    (actor_optimizer, critic_optimizer) = optimizers
    settings = getattr(model, 'training_settings', {})
    policy_clip = settings.get('policy_clipping', 0.2)
    entropy_coef = settings.get('entropy_coef', 0.01)
    target_kl = settings.get('target_kl')
    advantage = _scale_actor_advantage(batch['advantage'], batch['decision'])
    batch_size = len(batch['obs'])
    actor_minibatch_size = minibatch_size or batch_size
    if settings.get('actor_minibatches') == 'decision_rows_only':
        actor_rows = batch['decision'].any(dim=-1) if model.autoregressive else batch['decision']
        actor_indices = torch.nonzero(actor_rows, as_tuple=False).flatten()
    else:
        actor_indices = torch.arange(batch_size, device=batch['obs'].device)
    records = []
    actor_stopped, stop_kl, actor_updates = False, 0.0, 0
    critic_epochs = settings.get('critic_epochs') or epochs
    # COMA fits Q in _coma_update; PPO fits V here before any actor update.
    for _ in range(0 if isinstance(model, _TargetQBase) else critic_epochs):
        critic_batch_size = len(batch['state'])
        critic_minibatch_size = settings.get('critic_minibatch_size') or minibatch_size or critic_batch_size
        critic_order = torch.randperm(critic_batch_size, device=batch['state'].device)
        for indices in split_minibatches(critic_order, critic_minibatch_size, settings.get('num_minibatches')):
            sample = {key: batch[key][indices] for key in ('state', 'old_values', 'returns', 'critic_active', 'joint_action')}
            if not sample['critic_active'].any():
                continue
            values = model.values(sample['state'])
            value_loss = _value_loss(model, values, sample['old_values'], sample['returns'], sample['critic_active'])
            critic_optimizer.zero_grad()
            value_loss.backward()
            critic_grad = nn.utils.clip_grad_norm_(_critic_parameters(model), settings.get('max_grad_norm', 10.0))
            critic_optimizer.step()
            records.append(dict(value_loss=value_loss.item(), critic_grad_norm=float(critic_grad)))
    for epoch in range(epochs):
        order = actor_indices[torch.randperm(len(actor_indices), device=actor_indices.device)]
        for indices in split_minibatches(order, actor_minibatch_size, settings.get('num_minibatches')):
            if actor_stopped:
                break
            sample = {key: batch[key][indices] for key in ('obs', 'target', 'logp', 'action_mask', 'decision', 'active')}
            decision = sample['decision']
            if not sample['active'].any():
                continue
            metrics = dict(policy_loss=0.0, entropy=0.0, approx_kl=0.0, clip_fraction=0.0, actor_grad_norm=0.0)
            if decision.any():
                (logp, entropy) = model.evaluate_actions(sample['obs'], sample['target'], sample['action_mask'])
                log_ratio = logp - sample['logp']
                ratio = log_ratio.exp()
                approx_kl = (ratio - 1 - log_ratio)[decision].mean().detach().item()
                if target_kl is not None and (not np.isfinite(approx_kl) or approx_kl > target_kl):
                    actor_stopped, stop_kl = True, approx_kl
                    break
                surrogate = torch.minimum(ratio * advantage[indices], ratio.clamp(1 - policy_clip, 1 + policy_clip) * advantage[indices])
                actor_loss = -surrogate[decision].mean()
                actor_entropy = entropy[decision].mean()
                actor_optimizer.zero_grad()
                (actor_loss - entropy_coef * actor_entropy).backward()
                actor_grad = nn.utils.clip_grad_norm_(list(model.actor_body.parameters()) + list(model.target_head.parameters()), settings.get('max_grad_norm', 10.0))
                actor_optimizer.step()
                actor_updates += 1
                metrics.update(policy_loss=actor_loss.item(), entropy=actor_entropy.item(), approx_kl=approx_kl, clip_fraction=((ratio - 1).abs() > policy_clip)[decision].float().mean().item(), actor_grad_norm=float(actor_grad))
            if decision.any():
                records.append(metrics)
    keys = ('policy_loss', 'entropy', 'approx_kl', 'clip_fraction', 'actor_grad_norm', 'value_loss', 'q_loss', 'critic_grad_norm')
    result = {key: float(np.mean([row[key] for row in records if key in row])) if any((key in row for row in records)) else 0.0 for key in keys}
    if target_kl is not None:
        result.update(target_kl=target_kl, actor_early_stopped=int(actor_stopped),
                      actor_stop_kl=stop_kl, actor_optimizer_steps=actor_updates)
    return result

def _summarize(rows):
    keys = ('team_return', 'discounted_team_return', 'mission_success', 'score', 'baseline_score', 'completion_fraction', 'score_auc', 'steps')
    summary = {key: float(np.mean([row[key] for row in rows])) for key in keys}
    for baseline in sorted({int(row['baseline_score']) for row in rows}):
        group = [row for row in rows if int(row['baseline_score']) == baseline]
        summary[f'success_b{baseline}'] = float(np.mean([row['mission_success'] for row in group]))
        summary[f'episodes_b{baseline}'] = len(group)
    for (case_index, task) in enumerate(EVALUATION_TASKS, start=1):
        group = [row for row in rows if row.get('evaluation_task') == task]
        if group:
            task_metrics = {'completion_score': float(np.mean([row['score'] for row in group])), 'success': float(np.mean([row['mission_success'] for row in group])), 'team_return': float(np.mean([row['team_return'] for row in group])), 'discounted_return': float(np.mean([row['discounted_team_return'] for row in group]))}
            for (metric, value) in task_metrics.items():
                summary[f'{metric}_{task}'] = value
                summary[f'case{case_index}_{metric}'] = value
            summary[f'episodes_{task}'] = len(group)
            summary[f'case{case_index}_episodes'] = len(group)
    return summary

def _suite_checkpoint_key(resolved, unresolved):
    """Maximize the evaluation suite; break ties with unaided policy quality."""
    return (float(np.mean([resolved[f'case{i}_completion_score'] for i in (1, 2, 3)])), float(np.mean([unresolved[f'case{i}_completion_score'] for i in (1, 2, 3)])), resolved['discounted_team_return'])

def evaluate_model(model, config, episodes=3, seed=10000, resolver=True, deadline_mask=None):
    """Evaluate the current actor/resolver on held-out scenario seeds.

    deadline_mask overrides the model's time-limit mask for this evaluation only.
    """
    from .env import World
    _validate_evaluation_episodes(config, episodes)
    if deadline_mask is not None:
        settings = model.training_settings
        saved = settings.get('deadline_mask', False)
        settings['deadline_mask'] = deadline_mask
        try:
            return evaluate_model(model, config, episodes, seed, resolver)
        finally:
            settings['deadline_mask'] = saved
    rows = []
    with torch.no_grad():
        for episode in range(episodes):
            world = World(config)
            task = evaluation_task_for_episode(config, episode)
            obs = world.reset(seed + episode, success_threshold=_evaluation_threshold(config, episode), evaluation_task=task)
            schedule = DecisionSchedule(config)
            while not world.done:
                (action, _) = scheduled_action(model, world, schedule, resolver=resolver)
                (obs, _, _, _, _) = world.step(action)
            rows.append(dict(world.metrics(), evaluation_task=task))
    return _summarize(rows)

def evaluate_baseline(policy_class, config, episodes=3, seed=10000):
    """Evaluate a baseline on exactly the same held-out scenario seeds."""
    from .env import World
    _validate_evaluation_episodes(config, episodes)
    rows = []
    for episode in range(episodes):
        episode_seed = seed + episode
        world = World(config)
        task = evaluation_task_for_episode(config, episode)
        obs = world.reset(episode_seed, success_threshold=_evaluation_threshold(config, episode), evaluation_task=task)
        policy = policy_class(config, episode_seed)
        while not world.done:
            action = policy.predict(obs)
            (obs, _, _, _, _) = world.step(action)
        rows.append(dict(world.metrics(), evaluation_task=task))
    return _summarize(rows)

def _reset_training_world(world, rng, b12_probability=0.0):
    """Sample the original random-B training task and near/far layout."""
    seed = int(rng.integers(2 ** 31))
    if b12_probability and rng.random() < b12_probability:
        original = world.c
        world.c = replace(original, formation_separation=25.0, formation_distance_spread=33.0)
        try:
            world.reset(seed, success_threshold=12)
        finally:
            world.c = original
    else:
        world.reset(seed)
    return None

def _training_team_reward(world, previous_work_units, previous_score):
    """Training target values: type 3/2/1 totals are 1/2/5."""
    work_units_lost = np.maximum(np.asarray(previous_work_units) - world.target_work_units, 0)
    value_per_work_units = np.select([world.target_type == 1, world.target_type == 2, world.target_type == 3], [2.5, 2.0, 1.0], default=0.0)
    return float(PROGRESS_REWARD_RATE * np.dot(work_units_lost, value_per_work_units))

def _actor_event_state(world):
    return (world.agent_active.copy(),
            (world.agent_active & world.final_mission_participants.any(axis=0)).copy(),
            world.target_work_units.copy())

def _actor_event(world, previous=None):
    """Keep initial states and states after observed service starts/completions."""
    if world.t == 0:
        return True
    if previous is None:
        return False
    active, busy, work = _actor_event_state(world)
    old_active, old_busy, old_work = previous
    return bool((busy & ~old_busy).any() or (old_active & ~active).any()
                or (work < old_work).any())

def train_target_allocation(*args, env_workers=1, eval_workers=1, **kwargs):
    from .allocation_parallel import AllocationParallelism
    with AllocationParallelism(env_workers, eval_workers) as parallel:
        return _train_target_allocation(*args, _parallel=parallel, **kwargs)


def _train_target_allocation(config, total_agent_transitions, seed=7, rollout_steps=200, epochs=10, minibatch_size=None, learning_rate=0.0005, progress=False, eval_interval=10000, eval_episodes=3, eval_seed=10000, best_path=None, latest_path=None, checkpoint_dir=None, checkpoint_interval=100000, n_envs=32, diagnostics_path=None, algorithm='target_coma', entropy_coef=0.01, policy_clip=0.2, policy_temperature=1.0, actor_samples='all', guided_training=False, coma_advantage='q', critic_epochs=None, critic_minibatch_size=None, best_metric='case1', lookahead_credit=0.0, deadline_mask=False, eval_deadline_mask=False, initial_checkpoint=None, actor_target_distances=False, training_b12_probability=0.0, actor_decision_minibatches=False, target_coma_critic='graph', target_coma_actor='attention', device='auto', start_transitions=0, previous_best_key=None, failure_replay_probability=0.0, failure_pool_size=512, actor_learning_rate=None, target_kl=None, num_minibatches=None, _parallel=None):
    from .env import World
    from .final_mission_lookahead import counterfactual_credit
    device = resolve_device(device)
    if num_minibatches is not None and num_minibatches <= 0:
        raise ValueError('num_minibatches must be positive')
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    if coma_advantage not in ('q', 'sampled_return'):
        raise ValueError('coma_advantage must be q or sampled_return')
    if target_coma_critic not in ('graph','temporal','value','action_embedding') or target_coma_actor != 'attention' or actor_target_distances:
        raise ValueError('Target Allocation requires attention actor and value/action_embedding/graph/temporal critic')
    if not 0 <= training_b12_probability <= 1:
        raise ValueError('training_b12_probability must be between zero and one')
    if training_b12_probability and (not _uses_balanced_thresholds(config)):
        raise ValueError('B12 curriculum requires the fixed five-target training distribution')
    if best_metric not in ('case1', 'suite_completion_score'):
        raise ValueError('best_metric must be case1 or suite_completion_score')
    if not np.isfinite(lookahead_credit) or lookahead_credit < 0:
        raise ValueError('lookahead_credit must be finite and nonnegative')
    if (deadline_mask or eval_deadline_mask) and config.target_motion_scale != 0:
        raise ValueError('deadline_mask requires stationary targets')
    if any((value is not None and value <= 0 for value in (critic_epochs, critic_minibatch_size))):
        raise ValueError('Critic training sizes must be positive')
    if target_kl is not None and (not np.isfinite(target_kl) or target_kl <= 0):
        raise ValueError('target_kl must be finite and positive')
    if actor_samples not in ('all', 'events'):
        raise ValueError('actor_samples must be all or events')
    if guided_training and actor_samples != 'all':
        raise ValueError('guided_training requires actor_samples=all to learn approach decisions')
    if config.commit_target and actor_samples != 'all':
        raise ValueError('commit_target requires actor_samples=all to retain every actual reselection')
    if min(total_agent_transitions, rollout_steps, epochs, n_envs) <= 0:
        raise ValueError('Training sizes must be positive')
    if entropy_coef < 0 or not 0 < policy_clip < 1:
        raise ValueError('entropy_coef must be nonnegative and policy_clip must be in (0, 1)')
    if policy_temperature != 1.0:
        raise ValueError('Target Allocation uses policy_temperature=1')
    if not 0<=failure_replay_probability<=1 or failure_pool_size<1:
        raise ValueError('Invalid failure curriculum probability or capacity')
    curriculum=None
    if failure_replay_probability:
        if training_b12_probability:raise ValueError('Failure curriculum cannot mix B12 task overrides')
        from .failure_curriculum import FailureCurriculum
        curriculum=FailureCurriculum(failure_replay_probability,failure_pool_size)
    worlds = [World(config) for _ in range(n_envs)]
    schedules = [DecisionSchedule(config) for _ in worlds]
    for world in worlds:
        if curriculum is None:_reset_training_world(world, rng, training_b12_probability)
        else:curriculum.reset(world,rng)
    from .final_mission_target_actor import TargetAllocationActorCritic
    model_class = TargetAllocationActorCritic
    if target_coma_critic == 'value':
        from .final_mission_target_actor import TargetAllocationValueActorCritic
        model_class = TargetAllocationValueActorCritic
    if target_coma_critic=='temporal':
        if guided_training or lookahead_credit or deadline_mask:
            raise ValueError('Temporal critic requires the unmodified reward and action space')
        from .temporal_critic import TemporalActorCritic
        old=checkpoint_payload(initial_checkpoint) if initial_checkpoint else None
        actor_time=(not old) or 'actor_body.time_encoder.weight' in old['state_dict']
        actor_absolute = old is None or old['state_dict']['actor_body.query_encoder.0.weight'].shape[1] == 14
        from .peer_critic import critic_options
        saved_options = critic_options(old['state_dict']) if old else {}
        critic_time_concat = saved_options.get('critic_time_concat', True)
        critic_absolute = saved_options.get('critic_absolute_positions', True)
        critic_compact = saved_options.get('critic_compact_drones', True)
        model=TemporalActorCritic(config.n_targets,config.n_agents,horizon=config.horizon,
            gamma=config.discount_gamma,actor_time_embedding=actor_time,
            actor_absolute_positions=actor_absolute,critic_time_concat=critic_time_concat,
            critic_absolute_positions=critic_absolute, critic_compact_drones=critic_compact)
        if old and old['architecture']=='target_allocation':
            current=model.state_dict()
            prefixes=('actor_body.','target_head.','q_body.drone_encoder.','q_body.target_encoder.','q_body.time_encoder.','q_body.target_reads.','q_body.drone_reads.')
            for key,value in old['state_dict'].items():
                if key.startswith(prefixes) and key in current and current[key].shape==value.shape:current[key]=value
            model.load_state_dict(current)
            model.target_q_body=deepcopy(model.q_body).requires_grad_(False)
        elif initial_checkpoint:load_checkpoint(initial_checkpoint,model)
    else:
        if initial_checkpoint is None:
            model = model_class(config.n_targets, config.n_agents, actor_absolute_positions=True)
        else:
            model = model_from_checkpoint(initial_checkpoint, config, device=device)
            if model.architecture != model_class.architecture:
                raise ValueError('Checkpoint architecture does not match the requested policy')
    if target_coma_critic == 'action_embedding':
        from .context_value import ContextActionQBody
        if initial_checkpoint is None:
            model.q_body = ContextActionQBody(model.hidden)
            model.target_q_body = deepcopy(model.q_body).requires_grad_(False)
        elif not isinstance(model.q_body, ContextActionQBody):
            raise ValueError('action_embedding continuation requires a matching Q checkpoint')
    model.to(device)
    if progress:
        print(f'Training device: {device}', flush=True)
    critic_body = model.q_body if isinstance(model, _TargetQBase) else model.critic_body
    model.training_settings = dict(device=str(device), n_envs=n_envs, rollout_steps=rollout_steps, epochs=epochs, minibatch_size=minibatch_size, learning_rate=learning_rate, critic_learning_rate=learning_rate, adam_epsilon=1e-05, hidden=64, initial_checkpoint=str(initial_checkpoint) if initial_checkpoint is not None else None, optimizer_reinitialized=initial_checkpoint is not None, actor_target_distances=actor_target_distances, training_b12_probability=training_b12_probability, activation='relu', feature_normalization=True, orthogonal=True, actor_gain=0.01, value_normalization=False, huber_delta=10.0, value_clipping=None, policy_clipping=policy_clip, entropy_coef=entropy_coef, policy_temperature=policy_temperature, target_type_encoding='one_hot', actor_sample_mode=actor_samples, actor_minibatches='decision_rows_only' if actor_decision_minibatches else 'all_rollout_rows', guided_training=guided_training, lookahead_credit=lookahead_credit, deadline_mask=deadline_mask, lookahead_credit_description='auxiliary_counterfactual_assignment_completion_score_forecast' if lookahead_credit else None, progress_shaping_scale=1.0 if guided_training else 0.0, switch_cost=0.02 if guided_training else 0.0, training_reward='target_value_type3_1_type2_2_type1_5', success_bonus=0.0, completion_score_reward_rate=PROGRESS_REWARD_RATE, value_loss_coef=1.0, max_grad_norm=10.0, recurrent=False, gamma=config.discount_gamma, gae_lambda=config.gae_lambda, finite_horizon_terminal=True, rollout_execution='synchronous_batched', decision_interval=config.decision_interval, commit_target=config.commit_target, training_distribution='B12_mixture_with_uniform_B_distance_25_58' if training_b12_probability else 'uniform_B_5_8_9_11_12_distance_25_58' if evaluation_task_for_episode(config, 0) is not None else 'uniform_agent_target_counts_random_majority_F1_iid_types' if config.randomize_counts and config.randomize_target_composition else 'random', selection_allocation='direct_joint_action_no_rejection_or_reselection')
    model.training_settings.update(failure_replay_probability=failure_replay_probability,failure_pool_size=failure_pool_size,curriculum='oracle_gap_prioritized_initial_layouts' if curriculum else None)
    model.training_settings.update(critic_before_actor=True,shared_optimizer=False,
        critic_loss='raw_return_huber',huber_delta=10.)
    model.training_settings['evaluation_allocation'] = 'actor_score_priority_rejection_reselection'
    model.training_settings.update(env_workers=_parallel.env_workers, eval_workers=_parallel.eval_workers,
        rollout_execution='process_parallel_physics_central_batched_inference' if _parallel.env_workers > 1 else 'synchronous_batched')
    model.training_settings['evaluation_modes'] = ['no_resolver', 'resolver']
    model.training_settings['eval_deadline_mask'] = eval_deadline_mask
    model.training_settings['best_evaluation_mode'] = 'resolver'
    model.training_settings['best_metric'] = best_metric
    if getattr(model, 'drone_velocity', False):
        model.training_settings.update(actor_drone_velocity='self_and_peers_world_vx_vy_over_final_mission_speed', critic_drone_velocity='all_drones_world_vx_vy_over_final_mission_speed')
    model.training_settings.update(
        actor_coordinates='absolute' if model.actor_absolute_positions else 'self_relative',
        critic_coordinates='absolute', previous_joint_action='softmax_probabilities',
        actor_input_layout='target6_time1_drone7' if model.actor_absolute_positions else 'legacy_target_query',
        actor_time_embedding=model.actor_body.time_embedding,
        critic_time_input='scalar_concat' if critic_body.time_concat else 'embedding_add',
        critic_drone_input='absolute_xy_velocity_xy_busy' if critic_body.compact_drones else 'legacy_drone6',
        critic_attention='actor_peer_attention' if getattr(critic_body, 'peer_attention', False) else 'bidirectional_graph',
        critic_relation_coordinates=('absolute_candidate_and_drone_in_pair_tokens' if getattr(critic_body, 'peer_attention', False) else
            ('absolute_target_xy_drone_xy' if critic_body.absolute_positions else 'relative_xy')))
    model.training_settings['actor_architecture'] = 'shared_target_scorer_with_teammates'
    model.training_settings.update(actor_architecture='own_target_query_peer_cross_attention', actor_slot_independent_weights=True, actor_attention='unnormalized_sigmoid_positive_messages', actor_activation='silu', actor_feature_normalization=False, actor_body_initialization='pytorch_default', actor_heads=4, actor_layers=2, actor_relation_inputs='previous_probabilities_and_choices_only')
    model.training_settings['actor_candidate_self_attention'] = model.actor_body.candidate_context is not None
    model.training_settings.update(num_minibatches=num_minibatches, critic_epochs=critic_epochs or epochs,
        critic_minibatch_size=critic_minibatch_size)
    model.training_settings['actor_intent_active_only'] = True
    if getattr(model, 'actor_previous_actions', False):
        model.training_settings['actor_previous_actual_choice'] = 'target_major_one_hot'
    if getattr(model, 'critic_previous_probabilities', False):
        model.training_settings['critic_previous_joint_action'] = 'active_previous_probabilities_appended' if getattr(model, 'critic_mask_inactive_intent', False) else 'previous_probabilities_appended'
    if getattr(model, 'critic_previous_actions', False):
        model.training_settings['critic_previous_actual_choice'] = 'active_target_major_one_hot'
    if isinstance(model, _TargetQBase):
        model.training_settings.update(algorithm='coma_counterfactual_advantage_with_ppo_clip', critic='centralized_joint_action_Q_with_target_Q', actor_advantage='Q(s,a)-sum_a_i pi_old(a_i|o_i)Q(s,(a_-i,a_i))', coma_advantage=coma_advantage, critic_epochs=critic_epochs if critic_epochs is not None else 2 * epochs, critic_minibatch_size=critic_minibatch_size, q_target='sampled_SARSA_TD_lambda_return', value_normalization=False, value_clipping=None, target_q_polyak_tau=0.01, target_q_update_frequency='every_critic_optimizer_step', critic_before_actor=True)
        model.training_settings['critic'] = 'pair_embedding_target_concat_joint_Q_with_target_Q'
        model.training_settings['critic_action_encoding'] = 'encode_selected_drone_target_pairs_then_pool_per_target'
        model.training_settings['critic_team_input'] = 'raw_state_concat_ordered_target_pools_and_counts'
        model.training_settings.update(critic='variable_slot_relational_graph_Q_with_target_Q', critic_action_encoding='current_assignment_relation_on_bipartite_edges', critic_team_input='time_query_gated_readout_of_drone_and_target_tokens', critic_attention='unnormalized_sigmoid_gates_positive_messages', critic_hidden=64, critic_heads=4, critic_rounds=2, critic_slot_independent_weights=True)
        if coma_advantage == 'sampled_return':
            model.training_settings['algorithm'] = 'sampled_return_counterfactual_ppo'
            model.training_settings['actor_advantage'] = 'sampled_return-sum_a_i pi_old(a_i|o_i)Q(s,(a_-i,a_i))'
        if lookahead_credit:
            model.training_settings['algorithm'] = 'model_assisted_counterfactual_ppo'
            model.training_settings['actor_advantage'] += f'+{lookahead_credit:g}*counterfactual_assignment_completion_score_forecast'
    model.training_settings['critic_type_self_attention'] = critic_body.drone_self is not None
    model.training_settings['critic_drone_status'] = getattr(critic_body, 'drone_status', 'progress')
    if getattr(critic_body, 'peer_attention', False):
        model.training_settings.update(critic='actor_shaped_peer_attention_team_Q_with_target_Q',
            critic_action_encoding='own_and_peer_current_choice_for_each_candidate',
            critic_team_input='masked_gated_sum_of_all_drone_candidate_pairs_then_time_concat',
            critic_attention='actor_peer_attention', critic_query_width=15, critic_peer_width=8)
    if target_coma_critic == 'value':
        model.training_settings.update(algorithm='ppo', critic='all_context_pair_query_team_V',
            actor_advantage='GAE_with_state_value', critic_action_encoding='none',
            critic_attention=('all_drone_candidate_self_attention' if critic_body.pair_context is not None else
                'actor_rule_all_candidates_and_peer_candidate_relations'
                if critic_body.candidate_encoder is not None else
                ('actor_rule_same_candidate_peers' if critic_body.peer_encoder[0].in_features == 7
                 else 'other_drones_all_candidate_relations_only')),
            critic_query_width=14,
            critic_candidate_token_width=9 if critic_body.candidate_encoder is not None else 0,
            critic_peer_token_width=(critic_body.peer_encoder[0].in_features
                                     if critic_body.peer_encoder is not None else 0),
            critic_team_input=('learned_team_query_attention_over_all_drone_candidate_queries_then_time_concat'
                if critic_body.team_attention_pool else 'masked_gated_sum_of_all_drone_candidate_queries_then_time_concat'),
            critic_pooling='team_query_softmax_attention' if critic_body.team_attention_pool else 'gated_sum',
            critic_pool_queries=1 if critic_body.team_attention_pool else 0)
    if target_coma_critic == 'action_embedding':
        model.training_settings.update(critic='actor_shaped_pair_action_embedding_team_Q_with_target_Q',
            critic_attention='actor_rule_same_candidate_peers', critic_query_width=14, critic_peer_width=7,
            critic_action_encoding='add_shared_learned_vector_to_currently_selected_pairs_only_before_pooling',
            critic_team_input='learned_team_query_attention_over_all_drone_candidate_queries_then_time_concat',
            critic_pooling='team_query_softmax_attention', critic_pool_queries=1,
            critic_action_embedding_width=model.hidden, critic_type_self_attention=False)
    if getattr(critic_body, 'pair_context', None) is not None:
        model.training_settings.update(critic_body.architecture_settings())
    if target_coma_critic=='temporal':
        model.training_settings.update(critic='target_completion_time_distribution',temporal_horizon=config.horizon,temporal_gamma=config.discount_gamma,q_target='observed_completion_paths_with_censoring',temporal_work_units_cap=2,critic_team_input='sum_expected_target_rewards_before_deadline',critic_loss='completion_path_negative_log_likelihood',huber_delta=None)
    optimizers = _optimizers(model, learning_rate, actor_learning_rate)
    model.training_settings['actor_learning_rate'] = optimizers[0].param_groups[0]['lr']
    model.training_settings['target_kl'] = target_kl
    (completed, episode_rows, evaluation_rows) = (start_transitions, [], [])
    end_transitions = start_transitions + total_agent_transitions
    best_key = previous_best_key if previous_best_key is not None else (-float('inf'), -float('inf'))
    baseline_evaluations = None
    next_eval = ((start_transitions // eval_interval) + 1) * eval_interval if eval_interval > 0 else None
    next_checkpoint = ((start_transitions // checkpoint_interval) + 1) * checkpoint_interval if checkpoint_dir is not None else None
    progress_bar = tqdm(total=total_agent_transitions, desc='Train', unit='transition', dynamic_ncols=True, disable=not progress)

    def run_evaluation(agent_transitions):
        nonlocal best_key, baseline_evaluations
        if latest_path is not None:
            save_checkpoint(latest_path, model, {'agent_transitions': agent_transitions, 'seed': seed})
        from .policies import NearestTargetPolicy, RandomPolicy, TypePriorityPolicy
        if _parallel.eval_workers > 1:
            results = _parallel.evaluate(model, config, eval_episodes, eval_seed,
                                         baseline_evaluations is None, eval_deadline_mask)
            if baseline_evaluations is None:
                baseline_evaluations = {name: results[name] for name in ('random', 'nearest', 'type_priority')}
            evaluations = dict(baseline_evaluations)
            evaluations.update({f'{algorithm}_{mode}': results[mode] for mode in ('no_resolver', 'resolver')})
        else:
            if baseline_evaluations is None:
                baseline_evaluations = {'random': evaluate_baseline(RandomPolicy, config, eval_episodes, eval_seed), 'nearest': evaluate_baseline(NearestTargetPolicy, config, eval_episodes, eval_seed), 'type_priority': evaluate_baseline(TypePriorityPolicy, config, eval_episodes, eval_seed)}
            evaluations = dict(baseline_evaluations)
            for (mode, enabled) in (('no_resolver', False), ('resolver', True)):
                evaluations[f'{algorithm}_{mode}'] = evaluate_model(model, config, eval_episodes, eval_seed, resolver=enabled, deadline_mask=True if enabled and eval_deadline_mask else None)
        task_evaluation = evaluations[f'{algorithm}_resolver']
        policy_success = task_evaluation['mission_success']
        policy_return = task_evaluation['team_return']
        policy_discounted_return = task_evaluation['discounted_team_return']
        if best_metric == 'suite_completion_score' and 'case1_completion_score' in task_evaluation:
            candidate_key = _suite_checkpoint_key(task_evaluation, evaluations[f'{algorithm}_no_resolver'])
            best_metadata = {'best_metric': 'mean_case_completion_score_then_no_resolver_completion_score_then_discounted_return', 'best_case_completion_score': [task_evaluation[f'case{i}_completion_score'] for i in (1, 2, 3)], 'best_mean_completion_score': candidate_key[0], 'best_mean_no_resolver_completion_score': candidate_key[1]}
        elif 'case1_completion_score' in task_evaluation:
            candidate_key = (task_evaluation['case1_completion_score'], task_evaluation['case1_discounted_return'])
            best_metadata = {'best_metric': 'case1_completion_score_then_case1_discounted_return', 'best_case1_completion_score': task_evaluation['case1_completion_score'], 'best_case1_success': task_evaluation['case1_success'], 'best_case1_team_return': task_evaluation['case1_team_return'], 'best_case1_discounted_return': task_evaluation['case1_discounted_return']}
        elif config.randomize_target_composition:
            candidate_key = (policy_return, policy_discounted_return)
            best_metadata = {'best_metric': 'mean_team_return_then_discounted_return', 'best_value': policy_return, 'best_discounted_value': policy_discounted_return, 'best_success': policy_success}
        else:
            candidate_key = (policy_success, policy_return)
            best_metadata = {'best_metric': 'mean_success_then_mean_team_return', 'best_success': policy_success, 'best_value': policy_return, 'best_discounted_value': policy_discounted_return}
        if best_path is not None and candidate_key > best_key:
            best_key = candidate_key
            save_checkpoint(best_path, model, dict(best_metadata, **{'agent_transitions': agent_transitions, 'eval_episodes': eval_episodes, 'eval_seed': eval_seed, 'evaluation_allocation': 'actor_score_priority_rejection_reselection'}))
            if best_metric == 'suite_completion_score' and 'case1_completion_score' in task_evaluation:
                progress_bar.write(f'Saved best checkpoint: {best_path} (mean_case_D={candidate_key[0]:.3f})')
            elif 'case1_completion_score' in task_evaluation:
                progress_bar.write(f"Saved best checkpoint: {best_path} (case1_score={task_evaluation['case1_completion_score']:.3f}, case1_discounted_return={task_evaluation['case1_discounted_return']:.3f})")
            elif config.randomize_target_composition:
                progress_bar.write(f'Saved best checkpoint: {best_path} (return={policy_return:.3f}, discounted_return={policy_discounted_return:.3f})')
            else:
                progress_bar.write(f'Saved best checkpoint: {best_path} (success={policy_success:.3f}, undiscounted_return={policy_return:.3f}, discounted_return={policy_discounted_return:.3f})')
        for (policy_name, evaluation) in evaluations.items():
            evaluation_rows.append(dict(agent_transitions=agent_transitions, policy=policy_name, episodes=eval_episodes, seed=eval_seed, **evaluation))
            score_by_task = ' '.join((f"case{index}={evaluation['completion_score_' + task]:.3f}" for (index, task) in enumerate(EVALUATION_TASKS, start=1) if 'completion_score_' + task in evaluation))
            score_display = f'D_by_case=[{score_by_task}]' if score_by_task else f"D={evaluation['score']:.3f}"
            case_one_display = f" case1_return={evaluation['case1_team_return']:.3f} case1_success={evaluation['case1_success']:.3f}" if 'case1_team_return' in evaluation else ''
            progress_bar.write(f"Eval @ {agent_transitions:,} [{policy_name}]: {score_display} discounted_return={evaluation['discounted_team_return']:.3f}{case_one_display}")
        if checkpoint_dir is not None:
            # Preserve each completed evaluation while a long training run is active.
            fields=list(dict.fromkeys(key for row in evaluation_rows for key in row))
            with (Path(checkpoint_dir)/'training_evaluations.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(evaluation_rows)
    if next_eval is not None and start_transitions == 0:
        run_evaluation(0)
    previous_actor_states = [None] * n_envs
    while completed < end_transitions:
        steps = min(rollout_steps, max(1, int(np.ceil((end_transitions - completed) / (config.n_agents * n_envs)))))
        (observations, states, targets, logps, action_masks, values) = ([] for _ in range(6))
        (next_values, rewards, dones, active, decisions) = ([] for _ in range(5))
        allocation_records = []
        temporal_progress=[]
        lookahead_advantages = []
        (shaping_total, switch_total) = (0.0, 0)
        collected = 0
        for _ in range(steps):
            event_mask = np.array([_actor_event(world, previous)
                                   for world, previous in zip(worlds, previous_actor_states)])
            previous_actor_states = [_actor_event_state(world) for world in worlds]
            state = np.stack([_model_critic_state(model, world, schedule) for (world, schedule) in zip(worlds, schedules)])
            with torch.no_grad():
                (action, traces) = allocated_actions(model, worlds, schedules)
                if isinstance(model, _TargetQBase):
                    joint = np.where(np.stack([w.agent_active for w in worlds]), action['target'], 0)
                    value = model.target_joint_q(model_tensor(model, state), model_tensor(model, joint))
                else:
                    value = model.values(model_tensor(model, state, dtype=torch.float32))
            if actor_samples == 'events':
                for trace in traces:
                    trace['decision'] &= event_mask[:, None]
            allocation_records.append(traces)
            if lookahead_credit:
                lookahead_advantages.append(np.stack([counterfactual_credit(world, action['target'][index], traces[0]['probs'][index]) for (index, world) in enumerate(worlds)]))
            active_before = np.stack([world.agent_active.copy() for world in worlds])
            (step_rewards, step_dones, completed_episodes) = ([], [], [])
            progress_step=[]
            stepped = _parallel.step(worlds, action['target'], guided_training, target_coma_critic=='temporal')
            worlds = [row[0] for row in stepped]
            for world, reward, done, metrics, shaping, switches, work_progress in stepped:
                if work_progress is not None:progress_step.append(work_progress)
                step_rewards.append(reward)
                shaping_total += shaping
                switch_total += switches
                step_dones.append(done)
                if done:
                    completed_episodes.append((world, metrics))
            with torch.no_grad():
                next_state = np.stack([_model_critic_state(model, world, schedule) for (world, schedule) in zip(worlds, schedules)])
                next_value = torch.zeros(n_envs, device=device) if isinstance(model, _TargetQBase) else model.values(model_tensor(model, next_state, dtype=torch.float32))
            if target_coma_critic=='temporal':temporal_progress.append(progress_step)
            states.append(state)
            values.append(value.detach().cpu().numpy())
            next_values.append(next_value.detach().cpu().numpy())
            rewards.append(step_rewards)
            dones.append(step_dones)
            active.append(active_before)
            collected += int(active_before.sum())
            for (world, metrics) in completed_episodes:
                if curriculum:curriculum.record(world,metrics['score'])
                episode_rows.append(dict(agent_transitions=completed + collected, **metrics))
                if curriculum is None:_reset_training_world(world, rng, training_b12_probability)
                else:curriculum.reset(world,rng)
        values_array = np.asarray(values)
        next_values_array = np.asarray(next_values)
        if isinstance(model, _TargetQBase):
            with torch.no_grad():
                boundary_state = np.stack([_model_critic_state(model, w, schedule) for (w, schedule) in zip(worlds, schedules)])
                (boundary_action, _) = allocated_actions(model, worlds, deepcopy(schedules))
                boundary_joint = np.where(np.stack([w.agent_active for w in worlds]), boundary_action['target'], 0)
                boundary_q = model.target_joint_q(model_tensor(model, boundary_state), model_tensor(model, boundary_joint)).detach().cpu().numpy()
            raw_values = values_array
            raw_next_values = np.concatenate((values_array[1:], boundary_q[None]), axis=0)
            team_returns = _td_lambda_returns(np.asarray(rewards, dtype=np.float32), raw_next_values, np.asarray(dones, dtype=np.float32), config.discount_gamma, config.gae_lambda)
            team_advantage = np.zeros_like(team_returns)
            old_probabilities = np.asarray([traces[0]['probs'] for traces in allocation_records])
        else:
            if model.training_settings.get('value_normalization', False):
                with torch.no_grad():
                    raw_values = model.value_normalizer.denormalize(model_tensor(model, values_array)).cpu().numpy()
                    raw_next_values = model.value_normalizer.denormalize(model_tensor(model, next_values_array)).cpu().numpy()
            else:
                raw_values, raw_next_values = values_array, next_values_array
            (team_advantage, team_returns) = _advantages(np.asarray(rewards, dtype=np.float32), raw_values, raw_next_values, np.asarray(dones, dtype=np.float32), gamma=config.discount_gamma, gae_lambda=config.gae_lambda)
        (actor_advantages, actor_active) = ([], [])
        for (step, traces) in enumerate(allocation_records):
            for trace in traces:
                observations.append(trace['obs'])
                targets.append(trace['target'])
                logps.append(trace['logp'])
                action_masks.append(trace['action_mask'])
                decisions.append(trace['decision'])
                actor_active.append(active[step])
                actor_advantages.append(np.repeat(team_advantage[step, :, None], config.n_agents, axis=-1))
        tensors = _batch(observations, states, targets, logps, action_masks, actor_advantages, team_returns, actor_active, decisions, values_array, critic_active=np.asarray(active).any(axis=-1))
        if target_coma_critic=='temporal':
            from .temporal_critic import trajectory_labels
            tensors.update({k:torch.as_tensor(v) for k,v in trajectory_labels(temporal_progress,dones,config.horizon).items()})
        if lookahead_credit:
            tensors['lookahead_advantage'] = torch.as_tensor(np.asarray(lookahead_advantages).reshape(-1), dtype=torch.float32)
        tensors = {key: value.to(device) for (key, value) in tensors.items()}
        if isinstance(model, _TargetQBase):
            probabilities = torch.as_tensor(old_probabilities.reshape(-1, config.n_agents, config.n_targets), dtype=torch.float32, device=device)
            diagnostics = _coma_update(model, optimizers, tensors, probabilities, epochs, minibatch_size)
        else:
            diagnostics = _ppo_update(model, optimizers, tensors, epochs, minibatch_size)
        count = int(np.asarray(active).sum())
        completed += count
        variance = float(np.var(team_returns))
        diagnostics.update(agent_transitions=completed, explained_variance=1 - float(np.var(team_returns - raw_values)) / variance if variance > 1e-12 else float('nan'), actor_samples=int(tensors['decision'].sum()), progress_shaping_sum=shaping_total, penalized_switches=switch_total, critic_samples=int(tensors['critic_active'].sum()))
        if diagnostics_path is not None:
            path = Path(diagnostics_path)
            has_header = path.exists() and path.stat().st_size > 0
            with path.open('a', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(diagnostics))
                if not has_header:
                    writer.writeheader()
                writer.writerow(diagnostics)
        if curriculum and checkpoint_dir is not None:
            curriculum.save(Path(checkpoint_dir)/'failure_curriculum.json')
            progress_bar.write(f'Curriculum @ {completed:,}: pool={len(curriculum.pool)}, fresh={curriculum.fresh}, replayed={curriculum.replayed}')
        progress_bar.update(min(count, total_agent_transitions - progress_bar.n))
        while next_checkpoint is not None and completed >= next_checkpoint:
            checkpoint_path = Path(checkpoint_dir) / f'checkpoint_{next_checkpoint}.pt'
            save_checkpoint(checkpoint_path, model, {'agent_transitions': completed, 'checkpoint_transition': next_checkpoint, 'seed': seed})
            progress_bar.write(f'Saved periodic checkpoint: {checkpoint_path}')
            next_checkpoint += checkpoint_interval
        if next_eval is not None and completed >= next_eval:
            run_evaluation(completed)
            while next_eval <= completed:
                next_eval += eval_interval
        if episode_rows:
            latest = episode_rows[-1]
            progress_bar.set_postfix(episodes=len(episode_rows), score=latest['score'], success=int(latest['mission_success']))
    progress_bar.close()
    if latest_path is not None:
        save_checkpoint(latest_path, model, {'agent_transitions': completed, 'seed': seed})
    return (model, episode_rows, evaluation_rows, completed)
