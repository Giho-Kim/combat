import unittest

import numpy as np
import torch

from pointmass_rl.context_value import ContextActionQBody
from pointmass_rl.env import Config, World
from pointmass_rl.final_mission_ppo import DecisionSchedule, _model_critic_state, _model_observation
from pointmass_rl.final_mission_target_actor import (
    TargetAllocationActorCritic, TargetAllocationValueActorCritic,
)


class AllocationBusyInputTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.config = Config(n_agents=3, min_agents=3, n_targets=3, min_targets=3, horizon=10)
        self.world = World(self.config)
        self.world.reset(17)
        self.world.final_mission_participants[:] = False
        self.world.final_mission_participants[0, 0] = True
        self.world.agent_final_mission_progress[:] = [3, 0, 0]
        self.world.target_work_units[:] = [2, 1, 0]
        self.schedule = DecisionSchedule(self.config)

    def test_v_and_q_busy_match_actor_and_keep_target_remaining_work(self):
        value = TargetAllocationValueActorCritic(3, 3)
        q = TargetAllocationActorCritic(3, 3, actor_absolute_positions=True)
        q.q_body = ContextActionQBody()
        for model, body in [(value, value.critic_body), (q, q.q_body)]:
            with self.subTest(critic=type(body).__name__):
                self.world.agent_final_mission_progress[0] = 3
                state = torch.tensor(_model_critic_state(model, self.world, self.schedule))[None]
                physical, targets, *_ = body.state_inputs(state, 3)
                actor_queries = []
                hook = model.actor_body.query_encoder.register_forward_pre_hook(
                    lambda module, args: actor_queries.append(args[0].detach()))
                try:
                    obs = torch.tensor(_model_observation(model, self.world, self.schedule))
                    model.actor_features(obs)
                finally:
                    hook.remove()
                torch.testing.assert_close(physical[0, :, 4], torch.tensor([1., 0., 0.]))
                torch.testing.assert_close(actor_queries[0][:, 0, 11], physical[0, :, 4])
                torch.testing.assert_close(targets[0, :, -1], torch.tensor([1., .5, 0.]))
                self.world.agent_final_mission_progress[0] = 8
                np.testing.assert_array_equal(state[0].numpy(),
                    _model_critic_state(model, self.world, self.schedule))

    def test_legacy_graph_critic_retains_original_progress_input(self):
        model = TargetAllocationActorCritic(3, 3)
        state = _model_critic_state(model, self.world, self.schedule)
        self.assertAlmostEqual(float(state[4]), .3)


if __name__ == '__main__':
    unittest.main()
