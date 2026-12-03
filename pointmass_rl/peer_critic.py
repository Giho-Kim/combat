"""Actor-shaped, candidate-conditioned peer attention for centralized team values."""
import torch
from torch import nn

from .attention_actor import AttentionActorBody
from .graph_critic import GraphQBody


def critic_options(weights, prefix='q_body.'):
    """Infer saved topology, including checkpoints from before peer critics."""
    if (prefix+'candidate_encoder.0.weight' in weights
            or prefix+'peer_encoder.0.weight' in weights
            or prefix+'pair_context.attention.in_proj_weight' in weights):
        return dict(critic_global_context=True, critic_team_attention_pool=prefix+'team_query' in weights,
                    critic_peer_attention=False, critic_time_concat=True,
                    critic_absolute_positions=True, critic_compact_drones=True, critic_compact_regions=True)
    peer = prefix+'attention_body.query_encoder.0.weight' in weights
    concat = prefix+'time_encoder.weight' not in weights
    if peer:
        return dict(critic_global_context=False, critic_peer_attention=True, critic_time_concat=True,
                    critic_absolute_positions=True, critic_compact_drones=True,
                    critic_compact_regions=True)
    edge = weights.get(prefix+'target_reads.0.edge_key.weight')
    drone = weights.get(prefix+'drone_encoder.0.weight')
    target = weights.get(prefix+'target_encoder.0.weight')
    return dict(critic_global_context=False, critic_peer_attention=False, critic_time_concat=concat,
                critic_absolute_positions=edge is not None and edge.shape[1] == 7,
                critic_compact_drones=drone is not None and drone.shape[1] == 5+int(concat),
                critic_compact_regions=target is not None and target.shape[1] == 16+int(concat))


class PeerTeamQBody(nn.Module):
    """Each (drone, candidate) query reads fixed peers; masked pooling gives team Q."""
    dimensions = staticmethod(GraphQBody.dimensions)

    def __init__(self, hidden=64, candidate_width=6, action_conditioned=True):
        super().__init__()
        self.peer_attention = True
        self.time_concat = self.absolute_positions = self.compact_drones = True
        self.compact_regions = True
        self.drone_self = self.target_self = None
        self.action_conditioned = action_conditioned
        self.attention_body = AttentionActorBody(hidden, time_embedding=False,
            query_width=candidate_width+8+int(action_conditioned),
            peer_width=7+int(action_conditioned), time_index=candidate_width)
        self.team_gate = nn.Linear(hidden, 1)
        self.team_value = nn.Linear(hidden, hidden)
        self.team_encoder = nn.Sequential(nn.Linear(hidden+1, hidden), nn.SiLU(), nn.Linear(hidden, hidden))

    def pair_inputs(self, physical, candidates, time, probability, previous, alive, valid, action):
        n, t = physical.shape[-2], candidates.shape[-2]
        pair_valid = alive.unsqueeze(-1) & valid.unsqueeze(-2)
        state = torch.cat((physical.unsqueeze(-2).expand(*physical.shape[:-1], t, 5),
                           previous.unsqueeze(-1), probability.unsqueeze(-1)), -1)
        if self.action_conditioned:
            if action is None or action.shape != physical.shape[:-1] or torch.any((action < 0) | (action >= t)):
                raise ValueError('Peer Q critic requires a valid joint action')
            chosen = action.unsqueeze(-1) == torch.arange(t, device=action.device)
            state = torch.cat((state, chosen.to(physical.dtype).unsqueeze(-1)), -1)
        elif action is not None:
            raise ValueError('State-value critic does not accept a current action')
        state = state.masked_fill(~pair_valid.unsqueeze(-1), 0)
        candidates = candidates.masked_fill(~valid.unsqueeze(-1), 0)
        query = torch.cat((candidates.unsqueeze(-3).expand(*state.shape[:-1], candidates.shape[-1]),
                           time.unsqueeze(-2).unsqueeze(-2).expand(*state.shape[:-1], 1), state), -1)
        return query, state.transpose(-3, -2), pair_valid

    def team_features(self, physical, candidates, time, probability, previous, alive, valid, action):
        query, peers, pair_valid = self.pair_inputs(
            physical, candidates, time, probability, previous, alive, valid, action)
        # Encode fixed peers once, reusing them across focal drones and both layers.
        encoded_peers = self.attention_body.peer_encoder(peers)
        summary = torch.zeros((*time.shape[:-1], self.team_value.out_features), device=time.device, dtype=time.dtype)
        n = physical.shape[-2]
        for i in range(n):
            encoded = self.attention_body.query_encoder(query[..., i, :, :])
            mask = valid.unsqueeze(-1) & alive.unsqueeze(-2)
            mask = mask & (torch.arange(n, device=time.device) != i)
            for layer in self.attention_body.layers:
                encoded = layer(encoded, encoded_peers, mask)
            messages = torch.sigmoid(self.team_gate(encoded))*torch.nn.functional.softplus(self.team_value(encoded))
            summary = summary + (messages*pair_valid[..., i, :, None]).sum(-2)
        return self.team_encoder(torch.cat((summary, time), -1))

    def forward(self, state, joint_action):
        n, t = self.dimensions(state, joint_action)
        end = 1+4*n
        drones = state[..., 1:end].reshape(*state.shape[:-1], n, 4)
        targets = state[..., end:end+6*t].reshape(*state.shape[:-1], t, 6)
        start = end+6*t
        probability = state[..., start:start+n*t].reshape(*state.shape[:-1], t, n).transpose(-1, -2)
        previous = state[..., start+n*t:start+2*n*t].reshape(*state.shape[:-1], t, n).transpose(-1, -2)
        velocity = state[..., -2*n:].reshape(*state.shape[:-1], n, 2)
        physical = torch.cat((drones[..., :2], velocity, drones[..., 3:4]), -1)
        return self.team_features(physical, targets, state[..., :1], probability, previous,
                                  drones[..., 2] > .5, targets[..., 2:5].sum(-1) > .5, joint_action)


class PeerPolygonQBody(PeerTeamQBody):
    def __init__(self, hidden=64, action_conditioned=True):
        super().__init__(hidden, candidate_width=16, action_conditioned=action_conditioned)

    def forward(self, obs, action):
        drones, records = obs['drones'], obs['beliefs']
        candidates = torch.cat((records[..., :10], records[..., 12:]), -1)
        return self.team_features(drones[..., [0, 1, 5, 6, 3]], candidates, obs['time'],
            obs['previous'], obs['previous_choice'], obs['active'], obs['valid'], action)


def allocation_critic_from_weights(weights, hidden, *, horizon=None, gamma=None):
    if 'q_body.selected_embedding' in weights:
        from .context_value import ContextActionQBody
        return ContextActionQBody(hidden)
    options = critic_options(weights)
    if options['critic_peer_attention']:
        if horizon is not None:
            raise ValueError('Peer team Q is not a temporal event-distribution critic')
        return PeerTeamQBody(hidden)
    kwargs = dict(self_attention='q_body.drone_self.block.self_attn.in_proj_weight' in weights,
                  time_concat=options['critic_time_concat'],
                  absolute_positions=options['critic_absolute_positions'],
                  compact_drones=options['critic_compact_drones'])
    if horizon is not None:
        from .temporal_critic import TemporalGraphQBody
        return TemporalGraphQBody(hidden, horizon, gamma, **kwargs)
    return GraphQBody(hidden, **kwargs)
