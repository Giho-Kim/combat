"""Global drone/candidate self-attention and team-query value pooling."""
import torch
from torch import nn

from .attention_actor import CandidateSelfAttention, PeerCrossAttention


def mlp(width, hidden):
    return nn.Sequential(nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, hidden))


class ContextValueBody(nn.Module):
    """Encode time in each pair, mix the complete pair set, then pool the team."""
    def __init__(self, hidden=64, candidate_width=6, team_attention_pool=True,
                 pair_self_attention=True):
        super().__init__()
        self.global_context = True
        self.action_conditioned = False
        self.drone_status = 'busy'
        self.time_concat = self.absolute_positions = self.compact_drones = self.compact_regions = True
        self.drone_self = self.target_self = None
        self.team_attention_pool = team_attention_pool
        self.query_encoder = mlp(candidate_width+8, hidden)
        self.candidate_encoder = None
        self.pair_context = CandidateSelfAttention(hidden, 4) if pair_self_attention else None
        # Kept only for explicitly constructed or restored historical critics.
        self.peer_encoder = None if pair_self_attention else mlp(7, hidden)
        self.layers = nn.ModuleList([] if pair_self_attention else
                                    [PeerCrossAttention(hidden, 4) for _ in range(2)])
        if team_attention_pool:
            self.team_query = nn.Parameter(torch.empty(1, 1, hidden))
            nn.init.normal_(self.team_query, std=.02)
            self.team_attention = nn.MultiheadAttention(hidden, 4, batch_first=True)
        else:
            # Exact topology for older gated-sum value checkpoints.
            self.team_gate = nn.Linear(hidden, 1)
            self.team_value = nn.Linear(hidden, hidden)
        self.pool_time_concat = not pair_self_attention
        self.team_encoder = mlp(hidden+int(self.pool_time_concat), hidden)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Saved weights determine the topology, preserving historical predictions.
        reference = self.query_encoder[0].weight
        hidden = reference.shape[0]
        if prefix+'pair_context.attention.in_proj_weight' in state_dict:
            if self.pair_context is None:
                self.pair_context = CandidateSelfAttention(hidden, 4).to(reference)
        else:
            self.pair_context = None
        peer_weight = state_dict.get(prefix+'peer_encoder.0.weight')
        if peer_weight is not None:
            if self.peer_encoder is None or peer_weight.shape[1] != self.peer_encoder[0].in_features:
                self.peer_encoder = mlp(peer_weight.shape[1], hidden).to(reference)
            if not self.layers:
                self.layers = nn.ModuleList([PeerCrossAttention(hidden, 4) for _ in range(2)]).to(reference)
        else:
            self.peer_encoder = None
            self.layers = nn.ModuleList()
        self.drone_status = 'busy' if peer_weight is None or peer_weight.shape[1] == 7 else 'progress'
        if prefix+'candidate_encoder.0.weight' in state_dict:
            self.candidate_encoder = mlp(reference.shape[1]-5, reference.shape[0]).to(reference)
        else:
            self.candidate_encoder = None
        team_weight = state_dict.get(prefix+'team_encoder.0.weight')
        if team_weight is not None:
            self.pool_time_concat = team_weight.shape[1] == hidden+1
            if self.team_encoder[0].in_features != team_weight.shape[1]:
                self.team_encoder = mlp(team_weight.shape[1], hidden).to(reference)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    def pool_pairs(self, pairs, valid):
        if pairs.shape[-2] == 0:
            return pairs.sum(-2)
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
        if self.pair_context is not None:
            pairs = self.query_encoder(peer_inputs).flatten(-3, -2)
            flat_valid = pair_valid.flatten(-2)
            return pairs.masked_fill(~flat_valid.unsqueeze(-1), 0), flat_valid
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
        return self.team_features_from_pairs(pairs, pair_valid, time)

    def team_features_from_pairs(self, pairs, valid, time):
        if self.pair_context is not None:
            pairs = self.pair_context(pairs, valid)
        summary = self.pool_pairs(pairs, valid)
        return self.team_encoder(torch.cat((summary, time), -1) if self.pool_time_concat else summary)

    def counterfactual_batch_size(self, tokens, maximum):
        # Global attention must run again for each alternative joint action.
        return max(1, min(maximum, 8192//max(tokens, 1))) if self.pair_context is not None else maximum

    def architecture_settings(self):
        return dict(critic='global_pair_self_attention_team_Q_with_target_Q'
                    if self.action_conditioned else 'global_pair_self_attention_team_V',
            critic_attention='all_drone_candidate_self_attention',
            critic_pair_self_attention=True,critic_heads=4,critic_layers=1,
            critic_query_width=self.query_encoder[0].in_features,
            critic_peer_width=0,critic_peer_token_width=0,critic_candidate_token_width=0,
            critic_time_input='scalar_concat_in_pair_encoder',critic_pool_time_concat=False,
            critic_action_encoding='selected_pair_vector_before_self_attention'
                    if self.action_conditioned else 'none',
            critic_team_input='learned_team_query_attention_over_contextualized_drone_candidate_pairs',
            critic_pooling='team_query_softmax_attention' if self.team_attention_pool else 'gated_sum',
            critic_pool_queries=int(self.team_attention_pool))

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
    """Mark currently selected pairs before global self-attention and pooling."""
    def __init__(self, hidden=64, candidate_width=6, *, pair_self_attention=True):
        super().__init__(hidden, candidate_width=candidate_width, pair_self_attention=pair_self_attention)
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
        return self.team_features_from_pairs(marked, valid, time)

    def forward(self, state, joint_action):
        n, _ = self.dimensions(state, joint_action)
        pairs, valid = self.encode_context_pairs(*self.state_inputs(state, n))
        return self.action_features(pairs, valid, state[..., :1], joint_action)

    def counterfactual_q_values(self, state, joint_action, head):
        """Reuse pair encodings; recompute action marking, self-attention and pooling."""
        n, t = self.dimensions(state, joint_action)
        pairs, valid = self.encode_context_pairs(*self.state_inputs(state, n))
        batch = state.shape[0]
        values = []
        width = self.counterfactual_batch_size(pairs.shape[-2], 512)
        for start in range(0, batch*n*t, width):
            index = torch.arange(start, min(start+width, batch*n*t), device=state.device)
            batch_index, alternative = index//(n*t), index % (n*t)
            actions = joint_action[batch_index].clone()
            actions[torch.arange(len(index), device=state.device), alternative//t] = alternative % t
            features = self.action_features(pairs[batch_index], valid[batch_index],
                                            state[batch_index, :1], actions)
            values.append(head(features).squeeze(-1))
        return torch.cat(values).reshape(batch, n, t)


class PolygonContextValueBody(ContextValueBody):
    def __init__(self, hidden=64, team_attention_pool=True, *, pair_self_attention=True):
        super().__init__(hidden, candidate_width=16, team_attention_pool=team_attention_pool,
                         pair_self_attention=pair_self_attention)

    def forward(self, obs, action=None):
        if action is not None:
            raise ValueError('State value does not accept a current action')
        records = obs['beliefs']
        return self.context_features(obs['drones'][..., [0, 1, 5, 6, 3]],
            torch.cat((records[..., :10], records[..., 12:]), -1), obs['time'],
            obs['previous'], obs['previous_choice'], obs['active'], obs['valid'])


class PolygonContextActionQBody(ContextActionQBody):
    """Exploration Q with selected-pair marking before global self-attention."""
    def __init__(self, hidden=64, *, pair_self_attention=True):
        super().__init__(hidden, candidate_width=16, pair_self_attention=pair_self_attention)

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
        # Encode the belief pairs once; action-conditioned attention runs per alternative.
        width = self.counterfactual_batch_size(pairs.shape[-2], 128)
        for start in range(0, len(rows), width):
            ix, agent, alternative = rows[start:start+width], agents[start:start+width], candidates[start:start+width]
            changed = actions[ix].clone()
            changed[torch.arange(len(ix), device=actions.device), agent] = alternative
            q = head(self.action_features(pairs[ix], valid[ix], obs['time'][ix], changed)).squeeze(-1)
            baseline.index_add_(0, ix*n+agent, probabilities[ix, agent, alternative]*q)
        return (actual[:, None]-baseline.reshape(batch, n)).masked_fill(~deciding, 0.)
