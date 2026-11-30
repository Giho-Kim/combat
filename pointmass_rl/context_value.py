"""Action-independent team value: each drone/candidate reads all context."""
import torch
from torch import nn

from .attention_actor import PeerCrossAttention


def mlp(width, hidden):
    return nn.Sequential(nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, hidden))


class ContextValueBody(nn.Module):
    """Actor-shaped pair queries reading every candidate and peer relation."""
    def __init__(self, hidden=64, candidate_width=6, team_attention_pool=True):
        super().__init__()
        self.global_context = True
        self.action_conditioned = False
        self.time_concat = self.absolute_positions = self.compact_drones = self.compact_regions = True
        self.drone_self = self.target_self = None
        self.team_attention_pool = team_attention_pool
        self.query_encoder = mlp(candidate_width+8, hidden)
        # Target tokens keep the querying drone's intention for that target.
        self.candidate_encoder = mlp(candidate_width+3, hidden)
        # Peer tokens preserve which target each peer's intention refers to.
        self.peer_encoder = mlp(candidate_width+8, hidden)
        self.layers = nn.ModuleList([PeerCrossAttention(hidden, 4) for _ in range(2)])
        if team_attention_pool:
            self.team_query = nn.Parameter(torch.empty(1, 1, hidden))
            nn.init.normal_(self.team_query, std=.02)
            self.team_attention = nn.MultiheadAttention(hidden, 4, batch_first=True)
        else:
            # Exact topology for older gated-sum value checkpoints.
            self.team_gate = nn.Linear(hidden, 1)
            self.team_value = nn.Linear(hidden, hidden)
        self.team_encoder = mlp(hidden+1, hidden)

    def pool_pairs(self, pairs, valid):
        if not self.team_attention_pool:
            message = torch.sigmoid(self.team_gate(pairs))*torch.nn.functional.softplus(self.team_value(pairs))
            return (message*valid.unsqueeze(-1)).sum(-2)
        shape = pairs.shape
        tokens = pairs.masked_fill(~valid.unsqueeze(-1), 0).reshape(-1, shape[-2], shape[-1])
        mask = valid.reshape(-1, shape[-2])
        # An empty team has no readable token; avoid an all-masked softmax.
        empty = ~mask.any(-1)
        safe = mask.clone()
        safe[empty, 0] = True
        pooled, _ = self.team_attention(self.team_query.expand(tokens.shape[0], -1, -1),
            tokens, tokens, key_padding_mask=~safe, need_weights=False)
        return pooled[:, 0].masked_fill(empty.unsqueeze(-1), 0).reshape(*shape[:-2], shape[-1])

    def context_features(self, physical, candidates, time, probability, previous, alive, valid):
        n, t = physical.shape[-2], candidates.shape[-2]
        pair_valid = alive.unsqueeze(-1) & valid.unsqueeze(-2)
        physical = physical.masked_fill(~alive.unsqueeze(-1), 0)
        candidates = candidates.masked_fill(~valid.unsqueeze(-1), 0)
        intention = torch.stack((previous, probability), -1).masked_fill(~pair_valid.unsqueeze(-1), 0)
        all_candidates = candidates.unsqueeze(-3).expand(*pair_valid.shape, candidates.shape[-1])
        all_time = time.unsqueeze(-2).unsqueeze(-2).expand(*pair_valid.shape, 1)
        candidate_inputs = torch.cat((all_candidates, all_time, intention), -1)
        peer_inputs = torch.cat((all_candidates, all_time,
            physical.unsqueeze(-2).expand(*pair_valid.shape, 5), intention), -1)
        encoded_candidates = self.candidate_encoder(candidate_inputs)
        encoded_peers = self.peer_encoder(peer_inputs).flatten(-3, -2)
        query = self.query_encoder(peer_inputs)
        pairs = []
        for i in range(n):
            # Candidate tokens include all targets; peer-target tokens exclude self.
            tokens = torch.cat((encoded_candidates[..., i, :, :], encoded_peers), -2)
            peer_mask = pair_valid & (torch.arange(n, device=time.device) != i).unsqueeze(-1)
            mask = torch.cat((valid, peer_mask.flatten(-2)), -1)
            # Bound candidate-by-context attention memory without changing queries.
            for start in range(0, t, 16):
                updated = query[..., i, start:start+16, :]
                for layer in self.layers:
                    updated = layer(updated, tokens.unsqueeze(-3), mask.unsqueeze(-2))
                pairs.append(updated)
        summary = self.pool_pairs(torch.cat(pairs, -2), pair_valid.flatten(-2))
        return self.team_encoder(torch.cat((summary, time), -1))

    def forward(self, state, *, n_agents):
        n = n_agents
        t, remainder = divmod(state.shape[-1]-1-6*n, 6+2*n)
        if n < 1 or t < 1 or remainder:
            raise ValueError('Invalid value critic state dimensions')
        end = 1+4*n
        drones = state[..., 1:end].reshape(*state.shape[:-1], n, 4)
        candidates = state[..., end:end+6*t].reshape(*state.shape[:-1], t, 6)
        start = end+6*t
        probability = state[..., start:start+n*t].reshape(*state.shape[:-1], t, n).transpose(-1, -2)
        previous = state[..., start+n*t:start+2*n*t].reshape(*state.shape[:-1], t, n).transpose(-1, -2)
        velocity = state[..., -2*n:].reshape(*state.shape[:-1], n, 2)
        return self.context_features(torch.cat((drones[..., :2], velocity, drones[..., 3:4]), -1),
            candidates, state[..., :1], probability, previous, drones[..., 2] > .5,
            candidates[..., 2:5].sum(-1) > .5)


class PolygonContextValueBody(ContextValueBody):
    def __init__(self, hidden=64, team_attention_pool=True):
        super().__init__(hidden, candidate_width=16, team_attention_pool=team_attention_pool)

    def forward(self, obs, action=None):
        if action is not None:
            raise ValueError('State value does not accept a current action')
        records = obs['beliefs']
        return self.context_features(obs['drones'][..., [0, 1, 5, 6, 3]],
            torch.cat((records[..., :10], records[..., 12:]), -1), obs['time'],
            obs['previous'], obs['previous_choice'], obs['active'], obs['valid'])
