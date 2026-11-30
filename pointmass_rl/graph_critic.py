"""Size-independent relational critic with unnormalized, gated attention.

Sigmoid gates do not divide by neighborhood size: duplicating an identical
message doubles its aggregate. No count feature or slot-ID embedding is used.
"""
import torch
from torch import nn


class RelationAttention(nn.Module):
    def __init__(self, hidden, heads=4, edge_width=5):
        super().__init__()
        if hidden % heads:
            raise ValueError('hidden must be divisible by heads')
        self.heads, self.width = heads, hidden // heads
        self.query = nn.Linear(hidden, hidden)
        self.key = nn.Linear(hidden, hidden)
        self.value = nn.Linear(hidden, hidden)
        self.edge_key = nn.Linear(edge_width, hidden)
        self.edge_value = nn.Linear(edge_width, hidden)
        # Do not normalize the aggregate: its magnitude contains multiplicity.
        self.update = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(),
                                    nn.Linear(hidden, hidden))

    def aggregate(self, query, source, edges, mask):
        shape = (*edges.shape[:-1], self.heads, self.width)
        q = self.query(query).unsqueeze(-2).reshape(
            *query.shape[:-1], 1, self.heads, self.width)
        k = (self.key(source).unsqueeze(-3) + self.edge_key(edges)).reshape(shape)
        v = torch.nn.functional.softplus(
            self.value(source).unsqueeze(-3) + self.edge_value(edges)).reshape(shape)
        gates = torch.sigmoid((q * k).sum(-1) / self.width ** .5)
        messages = gates.unsqueeze(-1) * v * mask[..., None, None]
        return messages.sum(dim=-3).flatten(-2)

    def forward(self, query, source, edges, mask):
        message = self.aggregate(query, source, edges, mask)
        return query + self.update(torch.cat((query, message), dim=-1))


class TypeSelfAttention(nn.Module):
    """One pre-normalized self-attention/FFN block with entity masking."""
    def __init__(self, hidden, heads):
        super().__init__()
        self.block = nn.TransformerEncoderLayer(hidden, heads, 2 * hidden,
            dropout=0.0, activation=torch.nn.functional.silu,
            batch_first=True, norm_first=True)

    def forward(self, tokens, valid):
        shape = tokens.shape
        tokens = tokens.reshape(-1, shape[-2], shape[-1])
        valid = valid.reshape(-1, shape[-2])
        tokens = tokens.masked_fill(~valid.unsqueeze(-1), 0)
        safe = valid.clone()
        safe[~safe.any(-1), 0] = True
        result = self.block(tokens, src_key_padding_mask=~safe)
        return result.masked_fill(~valid.unsqueeze(-1), 0).reshape(shape)


class GraphQBody(nn.Module):
    """All parameter shapes are independent of drone/target slot counts."""
    def __init__(self, hidden=64, heads=4, rounds=2, self_attention=True, time_concat=True, absolute_positions=True,
                 compact_drones=True):
        super().__init__()
        self.time_concat = time_concat
        self.absolute_positions = absolute_positions
        self.compact_drones = compact_drones
        entity_width = 7 if time_concat else 6
        self.drone_encoder = nn.Sequential(nn.Linear((5 if compact_drones else 6)+int(time_concat), hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.target_encoder = nn.Sequential(nn.Linear(entity_width, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        if not time_concat:
            self.time_encoder = nn.Linear(1, hidden)
        self.drone_self = TypeSelfAttention(hidden, heads) if self_attention else None
        self.target_self = TypeSelfAttention(hidden, heads) if self_attention else None
        self.target_reads = nn.ModuleList([RelationAttention(hidden, heads, 7 if absolute_positions else 5) for _ in range(rounds)])
        self.drone_reads = nn.ModuleList([RelationAttention(hidden, heads, 7 if absolute_positions else 5) for _ in range(rounds)])
        self.team_query = nn.Parameter(torch.zeros(hidden))
        self.team_key = nn.Linear(hidden, hidden)
        self.team_value = nn.Linear(hidden, hidden)
        if time_concat:
            self.team_query_encoder = nn.Linear(hidden+1, hidden)
        team_width = hidden+1 if time_concat else 2*hidden
        self.team_encoder = nn.Sequential(nn.Linear(team_width, hidden), nn.SiLU(), nn.Linear(hidden, hidden))

    def encode_entities(self, drones, targets, time):
        if self.time_concat:
            drone_time = time.unsqueeze(-2).expand(*drones.shape[:-1], 1)
            target_time = time.unsqueeze(-2).expand(*targets.shape[:-1], 1)
            d = self.drone_encoder(torch.cat((drones, drone_time), -1))
            target = self.target_encoder(torch.cat((targets, target_time), -1))
            return d, target, time
        embedded_time = self.time_encoder(time)
        d = self.drone_encoder(drones) + embedded_time.unsqueeze(-2)
        target = self.target_encoder(targets) + embedded_time.unsqueeze(-2)
        return d, target, embedded_time

    def relation_edges(self, chosen, probability, previous, drone_positions, target_positions, mask):
        relations = torch.stack((chosen.to(probability.dtype), probability, previous), -1)
        target_xy = target_positions.unsqueeze(-2).expand(*relations.shape[:-1], 2)
        drone_xy = drone_positions.unsqueeze(-3).expand(*relations.shape[:-1], 2)
        if self.absolute_positions:
            # Keep target xy, drone xy in fixed columns in both read directions.
            edges = torch.cat((relations, target_xy, drone_xy), -1)
        else:
            edges = torch.cat((relations, target_xy-drone_xy), -1)
        edges = edges.masked_fill(~mask.unsqueeze(-1), 0)
        reverse = edges if self.absolute_positions else torch.cat((edges[..., :3], -edges[..., 3:]), -1)
        return edges, reverse.transpose(-3, -2)

    @staticmethod
    def dimensions(state, joint_action):
        n = joint_action.shape[-1]
        remaining = state.shape[-1] - 1 - 6 * n
        t, remainder = divmod(remaining, 6 + 2 * n)
        if n < 1 or t < 1 or remainder or state.shape[:-1] != joint_action.shape[:-1]:
            raise ValueError('Invalid graph critic state/action shape')
        if joint_action.dtype not in (torch.int32, torch.int64):
            raise ValueError('joint_action must contain integer target IDs')
        if torch.any((joint_action < 0) | (joint_action >= t)):
            raise ValueError('joint_action contains an invalid target')
        return n, t

    def encode(self, state, joint_action):
        n, t = self.dimensions(state, joint_action)
        drone_end, target_end = 1 + 4 * n, 1 + 4 * n + 6 * t
        drones = state[..., 1:drone_end].reshape(*state.shape[:-1], n, 4)
        targets = state[..., drone_end:target_end].reshape(*state.shape[:-1], t, 6)
        velocity = state[..., -2 * n:].reshape(*state.shape[:-1], n, 2)
        probability = state[..., target_end:target_end + n * t].reshape(*state.shape[:-1], t, n)
        previous = state[..., target_end + n * t:target_end + 2 * n * t].reshape(*state.shape[:-1], t, n)
        alive = drones[..., 2] > .5
        exists = targets[..., 2:5].sum(-1) > .5
        mask = exists.unsqueeze(-1) & alive.unsqueeze(-2)
        chosen = joint_action.unsqueeze(-2) == torch.arange(t, device=state.device).unsqueeze(-1)
        edges, reverse = self.relation_edges(
            chosen, probability, previous, drones[..., :2], targets[..., :2], mask)
        physical = (torch.cat((drones[..., :2], velocity, drones[..., 3:4]), -1)
                    if self.compact_drones else torch.cat((drones, velocity), -1))
        drones = physical.masked_fill(~alive.unsqueeze(-1), 0)
        targets = torch.where(exists.unsqueeze(-1), targets, torch.zeros_like(targets))
        d, target, time = self.encode_entities(drones, targets, state[..., :1])
        if self.drone_self is not None:
            d = self.drone_self(d, alive)
            target = self.target_self(target, exists)
        for target_read, drone_read in zip(self.target_reads, self.drone_reads):
            target = target_read(target, d, edges, mask)
            d = drone_read(d, target, reverse, mask.transpose(-1, -2))
        return d,target,time,alive,exists,targets

    def forward(self, state, joint_action):
        d,target,time,alive,exists,_=self.encode(state,joint_action)
        tokens = torch.cat((d, target), dim=-2)
        valid = torch.cat((alive, exists), dim=-1)
        if self.time_concat:
            query = self.team_query_encoder(torch.cat((
                self.team_query.expand(*time.shape[:-1], -1), time), -1))
        else:
            query = time + self.team_query
        gates = torch.sigmoid((self.team_key(tokens) * query.unsqueeze(-2)).sum(-1)
                              / query.shape[-1] ** .5)
        messages = torch.nn.functional.softplus(self.team_value(tokens))
        summary = (messages * (gates * valid).unsqueeze(-1)).sum(-2)
        return self.team_encoder(torch.cat((time, summary), -1))
