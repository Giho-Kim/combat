"""Process workers for allocation physics and fixed-seed policy evaluation."""
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def _initialize_worker():
    import torch
    torch.set_num_threads(1)


def _step_group(task):
    from .env import final_mission_action
    from .final_mission_guidance import progress_potential, avoidable_switches
    entries, guided, temporal = task
    results = []
    for world, target in entries:
        potential = progress_potential(world) if guided else 0.
        switches = avoidable_switches(world, target) if guided else 0
        before = world.target_work_units.copy() if temporal else None
        _, reward, terminated, truncated, metrics = world.step(final_mission_action(target))
        shaping = world.c.discount_gamma*progress_potential(world)-potential if guided else 0.
        results.append((world, float(np.sum(reward))+shaping-.02*switches,
                        terminated or truncated, metrics, shaping, switches,
                        before-world.target_work_units if temporal else None))
    return results


def _evaluate_group(task):
    import torch
    from .env import World, evaluation_task_for_episode
    from .final_mission_ppo import (DecisionSchedule, _evaluation_threshold,
                                   model_from_checkpoint, scheduled_action)
    from .policies import RandomPolicy, NearestTargetPolicy, TypePriorityPolicy
    checkpoint, config, device, seed, tasks, eval_deadline = task
    baselines = dict(random=RandomPolicy, nearest=NearestTargetPolicy, type_priority=TypePriorityPolicy)
    model = model_from_checkpoint(checkpoint, config, device=device).eval()
    results = []
    with torch.no_grad():
        for name, index in tasks:
            world = World(config)
            evaluation_task = evaluation_task_for_episode(config, index)
            obs = world.reset(seed+index, success_threshold=_evaluation_threshold(config, index),
                              evaluation_task=evaluation_task)
            schedule = DecisionSchedule(config)
            baseline = baselines[name](config, seed+index) if name in baselines else None
            original_mask = model.training_settings.get('deadline_mask', False)
            model.training_settings['deadline_mask'] = original_mask or (eval_deadline and name == 'resolver')
            while not world.done:
                action = (baseline.predict(obs) if baseline is not None else
                          scheduled_action(model, world, schedule, resolver=name == 'resolver')[0])
                obs, _, _, _, _ = world.step(action)
            model.training_settings['deadline_mask'] = original_mask
            results.append((name, index, dict(world.metrics(), evaluation_task=evaluation_task)))
    return results


class AllocationParallelism:
    def __init__(self, env_workers=1, eval_workers=1):
        if env_workers < 1 or eval_workers < 1:
            raise ValueError('Worker counts must be positive')
        self.env_workers, self.eval_workers = env_workers, eval_workers
        self.env_pool = self.eval_pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for pool in (self.env_pool, self.eval_pool):
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)

    @staticmethod
    def _pool(workers):
        return ProcessPoolExecutor(max_workers=workers,
            mp_context=multiprocessing.get_context('spawn'), initializer=_initialize_worker)

    def step(self, worlds, targets, guided=False, temporal=False):
        entries = list(zip(worlds, targets))
        if self.env_workers == 1:
            return _step_group((entries, guided, temporal))
        if self.env_pool is None:
            self.env_pool = self._pool(self.env_workers)
        groups = [entries[int(indices[0]):int(indices[-1])+1]
                  for indices in np.array_split(np.arange(len(entries)), min(self.env_workers, len(entries)))]
        return [row for group in self.env_pool.map(_step_group,
            [(group, guided, temporal) for group in groups]) for row in group]

    def evaluate(self, model, config, episodes, seed, include_baselines, eval_deadline):
        from .final_mission_ppo import save_checkpoint, _summarize, _validate_evaluation_episodes
        _validate_evaluation_episodes(config, episodes)
        names = ('no_resolver', 'resolver')
        if include_baselines:
            names = ('random', 'nearest', 'type_priority', *names)
        tasks = [(name, index) for name in names for index in range(episodes)]
        if self.eval_pool is None:
            self.eval_pool = self._pool(self.eval_workers)
        # All workers read one immutable snapshot; GPU optimization is paused here.
        with TemporaryDirectory(prefix='allocation-eval-') as directory:
            checkpoint = str(Path(directory)/'snapshot.pt')
            save_checkpoint(checkpoint, model, {})
            chunks = [tasks[i::self.eval_workers] for i in range(min(self.eval_workers, len(tasks)))]
            groups = self.eval_pool.map(_evaluate_group, [(checkpoint, config,
                str(next(model.parameters()).device), seed, chunk, eval_deadline) for chunk in chunks])
            rows = [row for group in groups for row in group]
        return {name: _summarize([row for policy, _, row in sorted(rows, key=lambda r: r[1])
                                  if policy == name]) for name in names}
