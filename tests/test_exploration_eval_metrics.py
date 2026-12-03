from types import SimpleNamespace
import unittest

import numpy as np

from pointmass_rl.belief_training import ExplorationEvaluationStats,summarize_belief_rows


class ExplorationEvaluationMetricsTests(unittest.TestCase):
    def test_switches_include_keeps_but_exclude_initial_choices_and_sweeps(self):
        world=SimpleNamespace(_world=SimpleNamespace(agent_active=np.array([True,True,False])))
        stats=ExplorationEvaluationStats()
        phases=[
            ([None,None], [True,True], [0,0]),
            ([dict(index=0,component=0),dict(index=0,component=0)], [True,True], [1,0]),
            ([dict(index=0,component=1),dict(index=1,component=0)], [True,False], [1,0]),
            ([dict(index=1,component=1),dict(index=1,component=0)], [False,False], [1,0]),
            ([dict(index=1,component=1),None], [False,True], [1,0]),
        ]
        for navigation,decision,action in phases:
            # An inactive drone's phase and action must contribute nothing.
            world.navigation=navigation+[dict(index=1,component=0)]
            stats.record(world,np.array(decision+[True]),np.array(action+[1]))
        self.assertAlmostEqual(stats.metrics()['transit_switch_rate'],1/3)
        self.assertAlmostEqual(stats.metrics()['sweep_time_fraction'],4/10)

    def test_zero_denominators_and_a_fully_locked_sweep(self):
        stats=ExplorationEvaluationStats()
        self.assertEqual(stats.metrics(),dict(transit_switch_rate=0.,sweep_time_fraction=0.))
        world=SimpleNamespace(_world=SimpleNamespace(agent_active=np.array([True])),
                              navigation=[dict(index=1,component=0)])
        stats.record(world,np.array([False]),np.array([0]))
        self.assertEqual(stats.metrics(),dict(transit_switch_rate=0.,sweep_time_fraction=1.))

    def test_summary_averages_episode_ratios_and_supports_historical_rows(self):
        old=dict(team_return=1.,discounted_team_return=1.,mission_success=0.,
                 discovery_fraction=.5,discovered_objects=2.)
        rows=[dict(old,transit_switch_rate=.2,sweep_time_fraction=.4),
              dict(old,transit_switch_rate=.8,sweep_time_fraction=.8)]
        summary=summarize_belief_rows(rows)
        self.assertAlmostEqual(summary['transit_switch_rate'],.5)
        self.assertAlmostEqual(summary['sweep_time_fraction'],.6)
        self.assertEqual(summarize_belief_rows([old]),old)


if __name__=='__main__':unittest.main()
