"""Shared inward 8 km/4 km semicircle formation geometry."""
import numpy as np


def sample_edge_anchor(rng, config):
    margin = config.belief_search_margin + config.friendly_formation_radius
    lo, hi = config.belief_search_margin, config.size-config.belief_search_margin
    corners = np.array([[lo, lo], [lo, hi], [hi, lo], [hi, hi]])
    for _ in range(4000):
        side = int(rng.integers(4))
        point = rng.uniform(margin, config.size-margin, 2)
        axis, upper = divmod(side, 2)
        point[axis] = config.size-margin if upper else margin
        if np.linalg.norm(corners-point, axis=1).max() > 80.:
            inward = np.zeros(2)
            inward[axis] = -1 if upper else 1
            return point, inward
    raise RuntimeError('Search area cannot accommodate the 8 km spawn radius')


def sample_semicircle_center(rng, config, anchor, inward, formation):
    radius = 80. if formation == 0 else 40.
    lateral = np.array([-inward[1], inward[0]])
    margin = config.belief_search_margin
    for _ in range(4000):
        angle = rng.uniform(-np.pi/2, np.pi/2)
        point = anchor + radius*(np.cos(angle)*inward + np.sin(angle)*lateral)
        if np.all(point >= margin) and np.all(point <= config.size-margin):
            return point
    raise RuntimeError('Semicircle does not intersect the search area for this anchor')
