"""Permutation-equivariant scoring from peers and the candidate set.

No current joint action enters this actor. Sigmoid-gated positive messages
retain peer multiplicity; optional self-attention then mixes each drone's
candidate embeddings before their shared scoring head.
"""
import torch
from torch import nn


class PeerCrossAttention(nn.Module):
    def __init__(self, hidden=64, heads=4):
        super().__init__()
        if hidden % heads:
            raise ValueError('hidden must be divisible by heads')
        self.heads, self.width = heads, hidden // heads
        self.query = nn.Linear(hidden, hidden)
        self.key = nn.Linear(hidden, hidden)
        self.value = nn.Linear(hidden, hidden)
        self.ff = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))

    def aggregate(self, query, peers, mask):
        q = self.query(query).reshape(*query.shape[:-1], self.heads, self.width).unsqueeze(-3)
        k = self.key(peers).reshape(*peers.shape[:-1], self.heads, self.width)
        v = torch.nn.functional.softplus(self.value(peers)).reshape_as(k)
        gate = torch.sigmoid((q * k).sum(-1) / self.width ** .5)
        return (gate.unsqueeze(-1) * v * mask[..., None, None]).sum(-3).flatten(-2)

    def forward(self, query, peers, mask):
        message = self.aggregate(query, peers, mask)
        return query + self.ff(torch.cat((query, message), -1))


class AttentionActorBody(nn.Module):
    def __init__(self, hidden=64, heads=4, layers=2, time_embedding=True,
                 query_width=13, peer_width=7, time_index=6, candidate_attention=False):
        super().__init__()
        # Query: target6, time1, own previous probability/choice2,
        # own alive/idle2 and velocity2. Peer: xy2, idle1, velocity2, intent2.
        self.time_embedding = time_embedding
        self.time_index = time_index
        self.query_encoder = nn.Sequential(nn.Linear(query_width-int(time_embedding), hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.peer_encoder = nn.Sequential(nn.Linear(peer_width, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        if time_embedding:
            self.time_encoder = nn.Linear(1, hidden)
        self.layers = nn.ModuleList([PeerCrossAttention(hidden, heads) for _ in range(layers)])
        self.hidden, self.heads = hidden, heads
        self.candidate_context = CandidateSelfAttention(hidden, heads) if candidate_attention else None

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Saved weights identify the topology: legacy policies retain their exact
        # scores; new policies restore the candidate-attention block strictly.
        enabled = prefix+'candidate_context.attention.in_proj_weight' in state_dict
        if enabled and self.candidate_context is None:
            self.enable_candidate_attention()
        elif not enabled:
            self.candidate_context = None
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def enable_candidate_attention(self):
        """Explicitly upgrade a loaded legacy actor before fine-tuning."""
        if self.candidate_context is None:
            reference = self.query_encoder[0].weight
            self.candidate_context = CandidateSelfAttention(self.hidden, self.heads).to(reference)
        return self

    def forward(self, query_features, peer_features, mask, *, candidate_mask=None):
        if self.time_embedding:
            index = self.time_index
            time = self.time_encoder(query_features[..., index:index+1])
            entity = torch.cat((query_features[..., :index], query_features[..., index+1:]), -1)
            query = self.query_encoder(entity) + time
            peers = self.peer_encoder(peer_features)
        else:
            # Restore the original scalar-time architecture for old checkpoints.
            query = self.query_encoder(query_features)
            peers = self.peer_encoder(peer_features)
        for layer in self.layers:
            query = layer(query, peers, mask)
        if self.candidate_context is not None:
            query = self.candidate_context(query, candidate_mask)
        return query


class CandidateSelfAttention(nn.Module):
    """Mix one drone's candidate set, without slot or positional embeddings."""
    def __init__(self, hidden=64, heads=4):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.attention = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.ff_norm = nn.LayerNorm(hidden)
        self.ff = nn.Sequential(nn.Linear(hidden, 2*hidden), nn.SiLU(), nn.Linear(2*hidden, hidden))

    def forward(self, features, valid=None):
        if valid is None:
            valid = torch.ones(features.shape[:-1], dtype=torch.bool, device=features.device)
        if valid.shape != features.shape[:-1] or valid.dtype != torch.bool:
            raise ValueError('Candidate mask must be boolean and match candidate features')
        shape = features.shape
        if shape[-2] == 0:
            return features
        valid = valid.reshape(-1, shape[-2])
        tokens = features.reshape(-1, shape[-2], shape[-1]).masked_fill(~valid[..., None], 0)
        # All-invalid drones still need one safe key to avoid softmax NaNs.
        safe = valid.clone()
        safe[~safe.any(-1), 0] = True
        normalized = self.norm(tokens)
        message, _ = self.attention(normalized, normalized, normalized,
            key_padding_mask=~safe, need_weights=False)
        tokens = tokens + message
        tokens = tokens + self.ff(self.ff_norm(tokens))
        return tokens.masked_fill(~valid[..., None], 0).reshape(shape)
