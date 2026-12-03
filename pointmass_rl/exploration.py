"""Full-area polygon exploration with the Target Allocation attention topology.

Candidates are a fixed rectangular partition of the spawn/search support.
The filter remains continuous; rectangles only define actions and quadrature.
"""
import math

import numpy as np
import torch
from torch import nn

from .attention_actor import AttentionActorBody
from .belief_env import BeliefWorld, _BeliefLayoutWorld
from .belief_policy import BeliefActorCritic
from .env import split_final_mission_action, target_remaining_value
from .gaussian_belief import GAUSSIAN_FEATURES
from .formation_spawns import sample_edge_anchor, sample_semicircle_center
from .graph_critic import GraphQBody
from .navigation import DubinsPath, rectangle_entry_distance


DRONE_FEATURES = 14


class _ExplorationLayoutWorld(_BeliefLayoutWorld):
    def _sample_agent_count(self, actual_targets):
        return self._count(max(self.c.min_agents, actual_targets), self.c.n_agents)

    def _sample_start_center(self):
        point, self._spawn_inward = sample_edge_anchor(self.rng, self.c)
        return point

    def _sample_formation_center(self, formation, centers, evaluation_task, success_threshold,
                                 balanced_five_target_case):
        return sample_semicircle_center(self.rng, self.c, self.agent_start_center,
                                        self._spawn_inward, formation)

    def _valid_spawn(self, point, min_base_distance):
        margin = self.c.belief_search_margin
        return bool(np.all(point >= margin) and np.all(point <= self.c.size-margin))

    def _individual_reports(self):
        # Reports observe the sampled sites. Their uncertainty never relocates sites.
        c = self.c
        reports = []
        ids = np.flatnonzero(self.target_exists & (self.target_formation == 0))
        for target in ids:
            sigma = float(self.rng.lognormal(np.log(c.belief_intel_sigma),
                                             c.belief_intel_log_sigma_std))
            for _ in range(4000):
                reported = self.targets[target] + self.rng.normal(0., sigma, 2)
                if self._valid_spawn(reported, 0):
                    break
            else:
                raise RuntimeError('Could not place a report inside the search area')
            reports.append(dict(position=reported.tolist(), type=int(self.target_type[target]),
                                sigma_hint=c.belief_intel_sigma,
                                log_sigma_std=c.belief_intel_log_sigma_std))
        self.initial_report = dict(objects=reports,
            position=np.mean([r['position'] for r in reports], axis=0).tolist(),
            type_counts=np.bincount(self.target_type[ids], minlength=4)[1:4].tolist())


class PolygonExplorationWorld(BeliefWorld):
    layout_world = _ExplorationLayoutWorld

    def __init__(self, config):
        super().__init__(config)
        self.action_count = config.belief_grid**2

    def reset(self, seed=None):
        observation = super().reset(seed)
        self._world.done = False
        return observation

    @property
    def polygons(self):
        # Stable candidate identities throughout an episode; no coverage gaps.
        return np.array([[lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]]
                         for lo, hi in self.belief.bounds])

    def action_mask(self):
        w = self._world
        mask = np.ones((self.n, self.action_count), dtype=bool)
        decision = w.agent_active.copy()
        mask[~decision, 1:] = False
        for i, nav in enumerate(self.navigation):
            if nav is not None and not self.c.exploration_every_step:
                interval = self.c.exploration_transit_reselect_seconds
                # Index zero is approach to the first lawnmower waypoint.
                # Once that waypoint is reached, finish the entire sweep.
                reselect = (interval > 0 and nav['index'] == 0
                            and (w.t - nav['last_selection_t']) * self.c.dt >= interval - 1e-9)
                if not reselect:
                    mask[i] = False
                    mask[i, nav['component']] = True
                    decision[i] = False
        return mask, decision

    def observation(self):
        obs = super().observation()
        obs['drones'] = np.pad(obs['drones'], ((0, 0), (0, DRONE_FEATURES-9)))
        obs['beliefs'] = obs['beliefs'][:self.action_count].copy()
        obs['valid'] = np.ones(self.action_count, dtype=bool)
        # Keep all polygons available, even when almost no mass remains there.
        for k, (lo, hi) in enumerate(self.belief.bounds):
            obs['beliefs'][k, 12:14] = (lo+hi)/(2*self.c.size)
            obs['beliefs'][k, 15:17] = (hi-lo)/self.c.size
        for i, nav in enumerate(self.navigation):
            obs['drones'][i, 3] = float(nav is not None)
            obs['drones'][i, 4] = (nav['index']/len(nav['waypoints']) if nav else 0.)
            if nav:
                destination, heading = nav['waypoints'][nav['index']]
                obs['drones'][i, 9:11] = destination/self.c.size
                obs['drones'][i, 11:13] = [math.cos(heading), math.sin(heading)]
                obs['drones'][i, 13] = np.sign(nav['waypoints'][-1][0][1]-nav['waypoints'][0][0][1])
        return obs

    def _waypoints(self, component, position):
        lo, hi = self.belief.bounds[component]
        rows = max(2, math.ceil((hi[1]-lo[1])/self.c.belief_sweep_spacing))
        ys = lo[1]+(np.arange(rows)+.5)*(hi[1]-lo[1])/rows
        if abs(position[1]-ys[-1]) < abs(position[1]-ys[0]):
            ys = ys[::-1]
        left, right = lo[0]-self.c.sensor_range, hi[0]+self.c.sensor_range
        east = abs(position[0]-left) <= abs(position[0]-right)
        result = []
        for y in ys:
            start, end, angle = (left, right, 0.) if east else (right, left, math.pi)
            result.extend([(np.array([start, y]), angle), (np.array([end, y]), angle)])
            east = not east
        return result

    def _navigate_polygon(self, i, component):
        w, c = self._world, self.c
        nav = self.navigation[i]
        if nav is None or ((c.exploration_every_step or c.exploration_transit_reselect_seconds > 0)
                           and nav['component'] != component):
            nav = dict(component=int(component), sweeping=True, index=0, path=None,
                       waypoints=self._waypoints(component, w.pos[i]), last_selection_t=w.t)
            self.navigation[i] = nav
        budget = c.final_mission_speed*c.dt
        while budget > 1e-10 and nav['index'] < len(nav['waypoints']):
            destination, heading = nav['waypoints'][nav['index']]
            w.last_goal[i] = destination
            if nav['path'] is None:
                nav['path'] = DubinsPath(w.pos[i], w.heading[i], destination, heading,
                                         c.belief_turn_radius)
            w.pos[i], w.heading[i], budget = nav['path'].move(w.pos[i], w.heading[i], budget)
            if not nav['path'].done:
                break
            nav['path'] = None
            nav['index'] += 1
        if nav['index'] == len(nav['waypoints']):
            self.navigation[i] = None
            self.chosen[i] = -1

    def polygon_entry_steps(self, agent, component):
        """Physics steps until first region entry along the actual controller route."""
        w, c = self._world, self.c
        lo, hi = self.belief.bounds[component]
        position, heading = w.pos[agent].copy(), w.heading[agent]
        if np.all(position >= lo) and np.all(position <= hi):
            return 0
        travelled = 0.
        for destination, end_heading in self._waypoints(component, position):
            path = DubinsPath(position, heading, destination, end_heading, c.belief_turn_radius)
            entry = rectangle_entry_distance(path, position, heading, lo, hi)
            if math.isfinite(entry):
                return max(0, math.ceil((travelled+entry)/(c.final_mission_speed*c.dt)-1e-9))
            travelled += path.length
            position, heading = destination, end_heading
        return math.inf

    def entry_deadline_mask(self):
        """Evaluation filter only: retain options reachable before the horizon.

        Locked sweeps continue. If no candidate can be entered, preserve the
        original choices because the environment has no idle/stop action.
        """
        mask, decision = self.action_mask()
        remaining = self.c.horizon-self._world.t
        for agent in np.flatnonzero(decision):
            feasible = np.array([self.polygon_entry_steps(agent, component) <= remaining
                                 for component in range(self.action_count)], dtype=bool)
            allowed = mask[agent] & feasible
            if allowed.any():
                mask[agent] = allowed
        return mask

    def step(self, action, probabilities=None, *, decisions_only=False):
        w, c = self._world, self.c
        if w.done:
            raise RuntimeError('Episode ended; call reset()')
        proposed = split_final_mission_action(action)
        mask, decision = self.action_mask()
        if (proposed.shape != (self.n,) or not np.issubdtype(proposed.dtype, np.integer)
                or np.any(proposed < 0) or np.any(proposed >= self.action_count)
                or not mask[np.arange(self.n), proposed].all()):
            raise ValueError('Expected one available polygon per drone')
        if probabilities is None:
            probabilities = np.eye(self.action_count, dtype=np.float32)[proposed]
        probabilities = np.asarray(probabilities, dtype=np.float32)
        if (probabilities.shape != mask.shape or not np.isfinite(probabilities).all()
                or (probabilities < 0).any() or not np.allclose(probabilities.sum(-1), 1., atol=1e-5)
                or (probabilities[~mask] > 1e-6).any()):
            raise ValueError('Probabilities must match the observed action mask')
        self.previous = probabilities.copy()
        self.previous_choice = np.eye(self.action_count, dtype=np.float32)[proposed]
        self.chosen[decision] = proposed[decision]
        for i in np.flatnonzero(decision):
            if self.navigation[i] is not None:
                # Repeating the current choice is still a fresh decision, but
                # must preserve the current Dubins path and sweep progress.
                self.navigation[i]['last_selection_t'] = w.t
        before, old_pos = w.discovered.copy(), w.pos.copy()
        for i in np.flatnonzero(w.agent_active):
            self._navigate_polygon(i, proposed[i])
        w.vel = (w.pos-old_pos)/c.dt
        w.last_progress_value_by_agent.fill(0)
        w.last_agent_terminated.fill(False)
        w.t += 1
        # Always update the filter. Its observation summaries are needed only
        # at decisions in evaluations that do not record a replay.
        observe = not decisions_only or self.action_mask()[1].any()
        if observe:
            self._sense()
        else:
            self._sense(refresh=False)
        newly_found = w.discovered & ~before & w.target_exists
        reward = sum(target_remaining_value(w.target_type[j], w.target_work_units[j])
                     for j in np.flatnonzero(newly_found))
        w.rewards_total += reward
        w.discounted_rewards_total += c.discount_gamma**(w.t-1)*reward
        complete = bool(w.discovered[w.target_exists].all())
        w.done = complete or w.t >= c.horizon
        observation = self.observation() if observe else None
        return observation, float(reward), complete, w.t >= c.horizon, self.metrics()

    def metrics(self):
        result = super().metrics()
        w = self._world
        found = sum(target_remaining_value(w.target_type[j], w.target_work_units[j])
                    for j in np.flatnonzero(w.discovered & w.target_exists))
        total = sum(target_remaining_value(w.target_type[j], w.target_work_units[j])
                    for j in np.flatnonzero(w.target_exists))
        result.update(score=float(found), success_threshold=float(total),
                      mission_success=bool(w.discovered[w.target_exists].all()),
                      discovered_value=float(found), completed_sites=0,
                      agent_count=w.initial_agent_count, target_count=int(w.target_exists.sum()))
        return result


class PolygonQBody(GraphQBody):
    """Original cross-attention and time-conditioned team readout, new inputs."""
    def __init__(self, hidden, time_concat=True, absolute_positions=True, compact_drones=True, compact_regions=True):
        super().__init__(hidden, self_attention=False, time_concat=time_concat, absolute_positions=absolute_positions)
        self.compact_drones = compact_drones
        self.compact_regions = compact_regions
        extra = int(time_concat)
        self.drone_encoder = nn.Sequential(nn.Linear((5 if compact_drones else DRONE_FEATURES)+extra, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.target_encoder = nn.Sequential(nn.Linear(GAUSSIAN_FEATURES-2*int(compact_regions)+extra, hidden), nn.SiLU(), nn.Linear(hidden, hidden))

    def encode(self, obs, action):
        drones, records = obs['drones'], obs['beliefs']
        alive, valid = obs['active'], obs['valid']
        k = records.shape[1]
        if action is not None and (action.shape != drones.shape[:2] or torch.any((action < 0) | (action >= k))):
            raise ValueError('Invalid polygon joint action')
        chosen = (torch.zeros((drones.shape[0], k, drones.shape[1]), device=drones.device, dtype=torch.bool)
                  if action is None else
                  action[:, None, :] == torch.arange(k, device=action.device)[None, :, None])
        mask = valid[:, :, None] & alive[:, None, :]
        edges, reverse = self.relation_edges(
            chosen, obs['previous'].transpose(1, 2), obs['previous_choice'].transpose(1, 2),
            drones[..., :2], records[..., 12:14], mask)
        # Match the actor's physical state; candidate-specific intentions are edges.
        physical = drones[..., [0, 1, 5, 6, 3]] if self.compact_drones else drones
        candidates = torch.cat((records[..., :10], records[..., 12:]), -1) if self.compact_regions else records
        d, target, time = self.encode_entities(
            physical.masked_fill(~alive[..., None], 0),
            candidates.masked_fill(~valid[..., None], 0), obs['time'])
        for target_read, drone_read in zip(self.target_reads, self.drone_reads):
            target = target_read(target, d, edges, mask)
            d = drone_read(d, target, reverse, mask.transpose(1, 2))
        return d, target, time, alive, valid, records


class ExplorationActorCritic(BeliefActorCritic):
    architecture = 'polygon_exploration_target_allocation'

    def __init__(self, hidden=64, features=GAUSSIAN_FEATURES, *, critic_time_concat=True, critic_absolute_positions=True,
                 critic_compact_drones=True, critic_compact_regions=True, critic_peer_attention=True, critic_global_context=False, critic_team_attention_pool=True):
        # Inherit distribution, COMA enumeration and target update, not encoders.
        nn.Module.__init__(self)
        if features != GAUSSIAN_FEATURES:
            raise ValueError('Polygon exploration uses continuous Gaussian/uniform belief')
        self.hidden, self.features = hidden, features
        self.actor_body = AttentionActorBody(hidden, time_embedding=False,
            query_width=features+DRONE_FEATURES+1, peer_width=DRONE_FEATURES+2, time_index=features,
            candidate_attention=True)
        self.actor_head = nn.Linear(hidden, 1)
        nn.init.orthogonal_(self.actor_head.weight, gain=.01)
        nn.init.zeros_(self.actor_head.bias)
        self.q_body = PolygonQBody(hidden, time_concat=critic_time_concat, absolute_positions=critic_absolute_positions,
                                  compact_drones=critic_compact_drones, compact_regions=critic_compact_regions)
        if critic_peer_attention:
            from .peer_critic import PeerPolygonQBody
            self.q_body = PeerPolygonQBody(hidden, action_conditioned=not self.architecture.startswith('polygon_exploration_decision_ppo'))
        self.q_head = nn.Linear(hidden, 1)

    def actor_logits(self, obs):
        return self.actor_head(self.actor_features(obs)).squeeze(-1)

    def actor_features(self, obs):
        """The frozen actor's per-drone, per-region features before scoring."""
        d = obs['drones']
        b, n, _ = d.shape
        k = obs['beliefs'].shape[1]
        candidates = obs['beliefs'][:, None].expand(b, n, k, -1).clone()
        candidates[..., :2] -= d[:, :, None, :2]
        candidates[..., 12:14] -= d[:, :, None, :2]
        own = d[:, :, 2:].clone()
        own[..., 7:9] -= d[..., :2]*(d[..., 3:4] > .5)
        query = torch.cat((candidates, obs['time'][:, None, None].expand(b, n, k, 1),
            obs['previous'][..., None], obs['previous_choice'][..., None],
            own[:, :, None].expand(b, n, k, DRONE_FEATURES-2)), -1)
        relative = d[:, None, :, :2]-d[:, :, None, :2]
        peer_state = d[:, None, :, 2:].expand(b, n, n, DRONE_FEATURES-2).clone()
        peer_state[..., 7:9] -= d[:, :, None, :2]*(peer_state[..., 1:2] > .5)
        physical = torch.cat((relative, peer_state), -1)
        peers = torch.cat((physical[:, :, None].expand(b, n, k, n, DRONE_FEATURES),
            obs['previous'].transpose(1, 2)[:, None, :, :, None].expand(b, n, k, n, 1),
            obs['previous_choice'].transpose(1, 2)[:, None, :, :, None].expand(b, n, k, n, 1)), -1)
        mask = (obs['active'][:, None, None, :] & obs['valid'][:, None, :, None]
                & ~torch.eye(n, dtype=torch.bool, device=d.device)[None, :, None, :])
        valid = obs['active'][:, :, None] & obs['valid'][:, None, :]
        return self.actor_body(query, peers, mask, candidate_mask=valid)

    def joint_q(self, obs, action, detach_encoder=False):
        # Actor and critic encoders are separate, as in the reference policy.
        return self.q_head(self.q_body(obs, action)).squeeze(-1)


class ExplorationPPOActorCritic(ExplorationActorCritic):
    """Same actor and graph topology, with an action-independent state value."""
    architecture = 'polygon_exploration_decision_ppo'

    absolute_architecture = 'polygon_exploration_decision_ppo_absolute'

    def __init__(self, hidden=64, features=GAUSSIAN_FEATURES, *, absolute_positions=False,
                 critic_time_concat=True, critic_absolute_positions=True, critic_compact_drones=True, critic_compact_regions=True, critic_peer_attention=True, critic_global_context=None, critic_team_attention_pool=True):
        super().__init__(hidden, features, critic_time_concat=critic_time_concat,
                         critic_absolute_positions=critic_absolute_positions, critic_compact_drones=critic_compact_drones, critic_compact_regions=critic_compact_regions, critic_peer_attention=critic_peer_attention)
        if critic_global_context is None:
            critic_global_context = self.architecture.startswith('polygon_exploration_decision_ppo')
        if critic_global_context:
            from .context_value import PolygonContextValueBody
            self.q_body = PolygonContextValueBody(hidden, team_attention_pool=critic_team_attention_pool)
        self.absolute_positions = absolute_positions
        if absolute_positions:
            self.architecture = self.absolute_architecture
            self.actor_body = AttentionActorBody(hidden, time_embedding=False,
                query_width=GAUSSIAN_FEATURES-2+1+7, peer_width=7, time_index=GAUSSIAN_FEATURES-2,
                candidate_attention=True)

    def actor_features(self, obs):
        if not self.absolute_positions:
            return super().actor_features(obs)

        drones = obs['drones']
        batch, n, _ = drones.shape
        regions = obs['beliefs'].shape[1]
        physical = drones[..., [0, 1, 5, 6, 3]]  # Absolute position, velocity, busy.
        state = torch.cat((physical[:, :, None].expand(-1, -1, regions, -1),
                           obs['previous_choice'][..., None], obs['previous'][..., None]), -1)
        beliefs = obs['beliefs']
        # Detection flag and observation age belong to individual tracks.
        region_features = torch.cat((beliefs[..., :10], beliefs[..., 12:]), -1)
        query = torch.cat((region_features[:, None].expand(-1, n, -1, -1),
                           obs['time'].reshape(batch, 1, 1, 1).expand(-1, n, regions, -1),
                           state), -1)
        peers = state.transpose(1, 2)[:, None].expand(-1, n, -1, -1, -1)
        mask = (obs['active'][:, None, None, :] & obs['valid'][:, None, :, None]
                & ~torch.eye(n, dtype=torch.bool, device=drones.device)[None, :, None, :])
        valid = obs['active'][:, :, None] & obs['valid'][:, None, :]
        return self.actor_body(query, peers, mask, candidate_mask=valid)

    def state_value(self, obs):
        # Previous intentions are observed state; the newly sampled action is not.
        return self.q_head(self.q_body(obs, None)).squeeze(-1)


class ExplorationCOMAActorCritic(ExplorationPPOActorCritic):
    """Exploration actor with joint-action Q used by the COMA trainer."""
    architecture = 'polygon_exploration_coma'
    absolute_architecture = 'polygon_exploration_coma_absolute'


class ExplorationActionEmbeddingCOMAActorCritic(ExplorationCOMAActorCritic):
    """Same absolute actor as PPO; mark current choices just before team pooling."""
    architecture = absolute_architecture = 'polygon_exploration_action_embedding_coma_absolute'

    def __init__(self, hidden=64):
        super().__init__(hidden, absolute_positions=True)
        from .context_value import PolygonContextActionQBody
        self.q_body = PolygonContextActionQBody(hidden)

    @torch.no_grad()
    def advantages(self, obs, actions, probabilities, sampled_returns=None):
        return self.q_body.advantages(obs, actions, probabilities, self.q_head, sampled_returns)

    def state_value(self, obs):
        raise RuntimeError('COMA uses Q(s,a), not a separate state-value critic')
