"""Actor-shaped pair attention followed directly by team-query pooling."""
import torch
from torch import nn

from .attention_actor import PeerCrossAttention


def mlp(width, hidden):
    return nn.Sequential(nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, hidden))


class ContextValueBody(nn.Module):
    """Each pair query reads peers for its own candidate, then joins the team pool."""
    def __init__(self, hidden=64, candidate_width=6, team_attention_pool=True):
        super().__init__()
        self.global_context = True
        self.action_conditioned = False
        self.drone_status = 'busy'
        self.time_concat = self.absolute_positions = self.compact_drones = self.compact_regions = True
        self.drone_self = self.target_self = None
        self.team_attention_pool = team_attention_pool
        self.query_encoder = mlp(candidate_width+8, hidden)
        self.candidate_encoder = None
        # Same seven peer features as the actor: physical state and candidate intent.
        self.peer_encoder = mlp(7, hidden)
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

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Reconstruct historical critics when evaluating saved checkpoints.
        # New critics read seven-feature peers for the query's candidate only.
        reference = self.query_encoder[0].weight
        peer_weight = state_dict.get(prefix+'peer_encoder.0.weight')
        if peer_weight is not None and peer_weight.shape[1] != self.peer_encoder[0].in_features:
            self.peer_encoder = mlp(peer_weight.shape[1], reference.shape[0]).to(reference)
        self.drone_status = 'busy' if self.peer_encoder[0].in_features == 7 else 'progress'
        if prefix+'candidate_encoder.0.weight' in state_dict:
            self.candidate_encoder = mlp(reference.shape[1]-5, reference.shape[0]).to(reference)
        else:
            self.candidate_encoder = None
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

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

    def encode_context_pairs(self, physical, candidates, time, probability, previous, alive, valid):
        n, t = physical.shape[-2], candidates.shape[-2]
        pair_valid = alive.unsqueeze(-1) & valid.unsqueeze(-2)
        physical = physical.masked_fill(~alive.unsqueeze(-1), 0)
        candidates = candidates.masked_fill(~valid.unsqueeze(-1), 0)
        intention = torch.stack((previous, probability), -1).masked_fill(~pair_valid.unsqueeze(-1), 0)
        all_candidates = candidates.unsqueeze(-3).expand(*pair_valid.shape, candidates.shape[-1])
        all_time = time.unsqueeze(-2).unsqueeze(-2).expand(*pair_valid.shape, 1)
        peer_inputs = torch.cat((all_candidates, all_time,
            physical.unsqueeze(-2).expand(*pair_valid.shape, 5), intention), -1)
        encoded_candidates = (self.candidate_encoder(torch.cat((all_candidates, all_time, intention), -1))
                              if self.candidate_encoder is not None else None)
        same_candidate = self.peer_encoder[0].in_features == 7
        if same_candidate:
            peer_state = torch.cat((physical.unsqueeze(-2).expand(*pair_valid.shape, 5), intention), -1)
            encoded_peers = self.peer_encoder(peer_state).transpose(-3, -2)
        else:
            encoded_peers = self.peer_encoder(peer_inputs).flatten(-3, -2)
        query = self.query_encoder(peer_inputs)
        pairs = []
        for i in range(n):
            peer_mask = pair_valid & (torch.arange(n, device=time.device) != i).unsqueeze(-1)
            if same_candidate:
                tokens, mask = encoded_peers, peer_mask.transpose(-2, -1)
            else:
                tokens, mask = encoded_peers.unsqueeze(-3), peer_mask.flatten(-2).unsqueeze(-2)
                if encoded_candidates is not None:
                    tokens = torch.cat((encoded_candidates[..., i, :, :].unsqueeze(-3), tokens), -2)
                    mask = torch.cat((valid.unsqueeze(-2), mask), -1)
            # Bound intermediate attention memory without mixing candidate identities.
            for start in range(0, t, 16):
                updated = query[..., i, start:start+16, :]
                chunk_tokens = tokens[..., start:start+16, :, :] if same_candidate else tokens
                chunk_mask = mask[..., start:start+16, :] if same_candidate else mask
                for layer in self.layers:
                    updated = layer(updated, chunk_tokens, chunk_mask)
                pairs.append(updated)
        return torch.cat(pairs, -2), pair_valid.flatten(-2)

    def context_features(self, physical, candidates, time, probability, previous, alive, valid):
        pairs, pair_valid = self.encode_context_pairs(
            physical, candidates, time, probability, previous, alive, valid)
        summary = self.pool_pairs(pairs, pair_valid)
        return self.team_encoder(torch.cat((summary, time), -1))

    @staticmethod
    def state_inputs(state, n_agents):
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
        return (torch.cat((drones[..., :2], velocity, drones[..., 3:4]), -1),
            candidates, state[..., :1], probability, previous, drones[..., 2] > .5,
            (candidates[..., 2:5].sum(-1) > .5) & (candidates[..., 5] > 0))

    def forward(self, state, *, n_agents):
        return self.context_features(*self.state_inputs(state, n_agents))


class ContextActionQBody(ContextValueBody):
    """Same state pair encoder as V; add one vector only to currently selected pairs."""
    def __init__(self, hidden=64, candidate_width=6):
        super().__init__(hidden, candidate_width=candidate_width)
        self.action_conditioned = True
        self.selected_embedding = nn.Parameter(torch.empty(hidden))
        nn.init.normal_(self.selected_embedding, std=.02)

    @staticmethod
    def dimensions(state, joint_action):
        from .graph_critic import GraphQBody
        return GraphQBody.dimensions(state, joint_action)

    def action_features(self, pairs, valid, time, joint_action):
        n = joint_action.shape[-1]
        t = pairs.shape[-2]//n
        selected = (joint_action.unsqueeze(-1) == torch.arange(t, device=pairs.device))
        selected = selected.flatten(-2) & valid
        marked = pairs + selected.unsqueeze(-1).to(pairs.dtype)*self.selected_embedding
        summary = self.pool_pairs(marked, valid)
        return self.team_encoder(torch.cat((summary, time), -1))

    def forward(self, state, joint_action):
        n, _ = self.dimensions(state, joint_action)
        pairs, valid = self.encode_context_pairs(*self.state_inputs(state, n))
        return self.action_features(pairs, valid, state[..., :1], joint_action)

    def counterfactual_q_values(self, state, joint_action, head):
        """Reuse the state encoder; only action marking and pooling vary across alternatives."""
        n, t = self.dimensions(state, joint_action)
        pairs, valid = self.encode_context_pairs(*self.state_inputs(state, n))
        batch = state.shape[0]
        values = []
        for start in range(0, batch*n*t, 512):
            index = torch.arange(start, min(start+512, batch*n*t), device=state.device)
            batch_index, alternative = index//(n*t), index % (n*t)
            actions = joint_action[batch_index].clone()
            actions[torch.arange(len(index), device=state.device), alternative//t] = alternative % t
            features = self.action_features(pairs[batch_index], valid[batch_index],
                                            state[batch_index, :1], actions)
            values.append(head(features).squeeze(-1))
        return torch.cat(values).reshape(batch, n, t)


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


class PolygonContextActionQBody(ContextActionQBody):
    """Exploration Q with action-independent pair attention and selected-pair marking."""
    def __init__(self, hidden=64):
        super().__init__(hidden, candidate_width=16)

    def encode_observation(self, obs):
        records = obs['beliefs']
        return self.encode_context_pairs(obs['drones'][..., [0, 1, 5, 6, 3]],
            torch.cat((records[..., :10], records[..., 12:]), -1), obs['time'],
            obs['previous'], obs['previous_choice'], obs['active'], obs['valid'])

    def forward(self, obs, joint_action):
        if joint_action is None or joint_action.shape != obs['active'].shape:
            raise ValueError('Exploration Q requires one current action per drone')
        if joint_action.dtype not in (torch.int32, torch.int64):
            raise ValueError('Exploration actions must be integer candidate IDs')
        if torch.any((joint_action < 0) | (joint_action >= obs['beliefs'].shape[1])):
            raise ValueError('Invalid exploration candidate ID')
        pairs, valid = self.encode_observation(obs)
        return self.action_features(pairs, valid, obs['time'], joint_action)

    @torch.no_grad()
    def advantages(self, obs, actions, probabilities, head, sampled_returns=None):
        pairs, valid = self.encode_observation(obs)
        actual = (head(self.action_features(pairs, valid, obs['time'], actions)).squeeze(-1)
                  if sampled_returns is None else sampled_returns)
        batch, n = actions.shape
        deciding = obs['decision'] & obs['active']
        rows, agents, candidates = (obs['mask'] & deciding[..., None]).nonzero(as_tuple=True)
        baseline = actual.new_zeros(batch*n)
        # Only the marked tokens and pooling change; encode the belief state once.
        for start in range(0, len(rows), 128):
            ix, agent, alternative = rows[start:start+128], agents[start:start+128], candidates[start:start+128]
            changed = actions[ix].clone()
            changed[torch.arange(len(ix), device=actions.device), agent] = alternative
            q = head(self.action_features(pairs[ix], valid[ix], obs['time'][ix], changed)).squeeze(-1)
            baseline.index_add_(0, ix*n+agent, probabilities[ix, agent, alternative]*q)
        return (actual[:, None]-baseline.reshape(batch, n)).masked_fill(~deciding, 0.)
