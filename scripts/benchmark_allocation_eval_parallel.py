"""Time serial/parallel evaluation with identical actors, seeds and resolvers."""
import argparse
import hashlib
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from pointmass_rl.env import Config, World, evaluation_task_for_episode
from pointmass_rl.final_mission_ppo import (
    DecisionSchedule, _evaluation_threshold, model_from_checkpoint, scheduled_action,
)

DATA = {}


def initialize(checkpoint, config_path, device):
    torch.set_num_threads(1)
    config = Config.load(config_path)
    model = model_from_checkpoint(checkpoint, config, device=device).eval()
    if device == 'cuda':
        torch.cuda.synchronize()
    DATA.update(config=config, model=model)


@torch.no_grad()
def episode(task):
    index, resolver = task
    config, model = DATA['config'], DATA['model']
    world = World(config)
    world.reset(10000+index, success_threshold=_evaluation_threshold(config, index),
                evaluation_task=evaluation_task_for_episode(config, index))
    schedule = DecisionSchedule(config)
    digest = hashlib.sha256()
    while not world.done:
        action, _ = scheduled_action(model, world, schedule, resolver=resolver)
        digest.update(np.asarray(action['target']).tobytes())
        world.step(action)
    return dict(seed=10000+index, resolver=resolver, actions_sha256=digest.hexdigest(),
                **world.metrics())


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--run', type=Path, default=Path('runs/target_allocation_actor_shaped_v_ppo'))
    p.add_argument('--device', default='cuda')
    p.add_argument('--workers', type=int, nargs='+', default=[4, 8])
    args = p.parse_args()
    out = args.run/'eval_parallel_benchmark'
    out.mkdir(exist_ok=True)
    checkpoint = out/'snapshot.pt'
    checkpoint.write_bytes((args.run/'latest.pt').read_bytes())
    source = torch.load(checkpoint, map_location='cpu', weights_only=False)
    config = str(args.run/'config.json')
    tasks = [(index, resolver) for resolver in (False, True) for index in range(30)]
    print(f"Snapshot: {source.get('metadata')}; device={args.device}; 60 episodes per mode", flush=True)
    timings = []
    init_start = time.perf_counter()
    initialize(str(checkpoint), config, args.device)
    init_seconds = time.perf_counter()-init_start
    start = time.perf_counter()
    reference = []
    for task in tasks:
        reference.append(episode(task))
        if len(reference) % 15 == 0:
            print(f'serial {len(reference)}/60 ({time.perf_counter()-start:.1f}s)', flush=True)
    serial_seconds = time.perf_counter()-start
    timings.append(dict(workers=1, rollout_seconds=serial_seconds,
                        startup_seconds=init_seconds, total_seconds=serial_seconds+init_seconds))
    print(json.dumps(timings[-1]), flush=True)
    (out/'serial_per_seed.json').write_text(json.dumps(reference, indent=2))
    for workers in args.workers:
        start = time.perf_counter()
        with ProcessPoolExecutor(max_workers=workers,
                mp_context=multiprocessing.get_context('spawn'), initializer=initialize,
                initargs=(str(checkpoint), config, args.device)) as pool:
            rows = list(pool.map(episode, tasks))
        elapsed = time.perf_counter()-start
        matches = [a == b for a, b in zip(reference, rows)]
        row = dict(workers=workers, total_seconds=elapsed,
                   speedup_excluding_serial_startup=serial_seconds/elapsed,
                   matching_episodes=sum(matches), evaluated_episodes=len(rows))
        timings.append(row)
        print(json.dumps(row), flush=True)
        (out/f'parallel_{workers}_per_seed.json').write_text(json.dumps(rows, indent=2))
        if not all(matches):
            raise AssertionError(f'Parallel evaluation changed {len(rows)-sum(matches)} episodes')
        (out/'summary.json').write_text(json.dumps(dict(device=args.device,
            checkpoint_metadata=source.get('metadata'), seed_start=10000, seed_end=10029,
            conditions=['no_resolver','resolver'], timings=timings), indent=2))


if __name__ == '__main__':
    main()
