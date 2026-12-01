from types import SimpleNamespace
import unittest

import numpy as np

from pointmass_rl.env import Config, World
from pointmass_rl.exploration import _ExplorationLayoutWorld


class AllocationSemicircleSpawnTests(unittest.TestCase):
    def setUp(self):
        self.config = Config.load('configs/target_allocation_semicircle_random_drones.json')

    def test_geometry_matches_exploration_for_identical_random_draws(self):
        for seed in range(12):
            search = SimpleNamespace(c=self.config, rng=np.random.default_rng(seed))
            allocation = SimpleNamespace(c=self.config, rng=np.random.default_rng(seed))
            search.agent_start_center = _ExplorationLayoutWorld._sample_start_center(search)
            allocation.formation_spawn_anchor = World._sample_start_center(allocation)
            np.testing.assert_array_equal(search.agent_start_center, allocation.formation_spawn_anchor)
            for formation in (0, 1):
                expected = _ExplorationLayoutWorld._sample_formation_center(search, formation, [], None, None, False)
                actual = World._sample_formation_center(allocation, formation, [], None, None, False)
                np.testing.assert_array_equal(actual, expected)

    def test_border_anchor_arcs_and_all_targets_stay_in_support(self):
        all_drones = []
        for seed in range(32):
            world = World(self.config)
            world.reset(seed)
            anchor = world.formation_spawn_anchor
            margin = self.config.belief_search_margin+self.config.friendly_formation_radius
            self.assertTrue(np.any(np.isclose(anchor, margin) | np.isclose(anchor, self.config.size-margin)))
            offset = world.formation_centers-anchor
            np.testing.assert_allclose(np.linalg.norm(offset, axis=1), [80., 40.], atol=1e-10)
            self.assertTrue((offset @ world._spawn_inward >= -1e-10).all())
            targets = world.targets[world.target_exists]
            self.assertTrue((targets >= self.config.belief_search_margin).all())
            self.assertTrue((targets <= self.config.size-self.config.belief_search_margin).all())
            radius = np.linalg.norm(targets-world.formation_centers[world.target_formation[world.target_exists]], axis=1)
            self.assertTrue((radius <= self.config.target_formation_radius+1e-10).all())
            all_drones.extend(world.pos[world.agent_active])
        drones = np.asarray(all_drones)
        self.assertTrue(((drones >= 0) & (drones < self.config.size)).all())
        # Drones cover the map, independently of the arc/search-support bounds.
        self.assertTrue((drones < self.config.belief_search_margin).any())
        self.assertTrue((drones > self.config.size-self.config.belief_search_margin).any())
        self.assertGreater(np.linalg.norm(drones.std(axis=0)), 30.)

    def test_same_seed_reproduces_drones_targets_and_anchor(self):
        first, second = World(self.config), World(self.config)
        first.reset(10000)
        second.reset(10000)
        for field in ('pos', 'targets', 'formation_centers', 'formation_spawn_anchor', 'target_type'):
            np.testing.assert_array_equal(getattr(first, field), getattr(second, field))


if __name__ == '__main__':
    unittest.main()
