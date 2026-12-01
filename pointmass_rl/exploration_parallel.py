"""Persistent CPU environments with centrally sampled actions and GPU learning."""
import multiprocessing
import traceback
from types import SimpleNamespace


def _worker(connection, config, ids):
    import torch
    from .belief_training import make_world
    from .env import final_mission_action
    torch.set_num_threads(1)
    try:
        worlds = {i: make_world(config) for i in ids}
        while True:
            command, entries = connection.recv()
            if command == 'close':
                break
            if command == 'reset':
                result = [(i, worlds[i].reset(seed)) for i, seed in entries]
            elif command == 'step':
                result = [(i, worlds[i].step(final_mission_action(action), probability))
                          for i, action, probability in entries]
            else:
                raise ValueError(f'Unknown environment command: {command}')
            connection.send((True, result))
    except (EOFError, BrokenPipeError, ConnectionResetError):
        pass
    except BaseException:
        try:
            connection.send((False, traceback.format_exc()))
        except (OSError, EOFError):
            pass
    finally:
        connection.close()


class ExplorationEnvironmentPool:
    """Workers retain paths, beliefs and RNGs; only actions/observations cross IPC."""
    def __init__(self, workers=1):
        if workers < 1:
            raise ValueError('Environment worker count must be positive')
        self.workers = workers
        self.connections, self.processes = [], []
        self.worlds = []

    def __enter__(self):
        return self

    def configure(self, config, n_envs):
        if self.worlds:
            raise RuntimeError('Environment pool already configured')
        self.workers = min(self.workers, n_envs)
        if self.workers == 1:
            from .belief_training import make_world
            self.worlds = [make_world(config) for _ in range(n_envs)]
            return self.worlds
        context = multiprocessing.get_context('spawn')
        self.owner = {i: i % self.workers for i in range(n_envs)}
        for worker in range(self.workers):
            parent, child = context.Pipe()
            ids = [i for i in range(n_envs) if self.owner[i] == worker]
            process = context.Process(target=_worker, args=(child, config, ids), daemon=True)
            process.start()
            child.close()
            self.connections.append(parent)
            self.processes.append(process)
        count = config.belief_grid**2 + (0 if config.belief_exploration_only else config.n_targets)
        self.worlds = [SimpleNamespace(n=config.n_agents, action_count=count, c=config) for _ in range(n_envs)]
        return self.worlds

    def _request(self, command, entries):
        groups = {}
        for entry in entries:
            groups.setdefault(self.owner[entry[0]], []).append(entry)
        for worker, group in groups.items():
            self.connections[worker].send((command, group))
        result = {}
        for worker in groups:
            ok, values = self.connections[worker].recv()
            if not ok:
                raise RuntimeError(f'Exploration environment worker failed:\n{values}')
            result.update(values)
        return [result[entry[0]] for entry in entries]

    def reset(self, seeds, ids=None):
        ids = list(range(len(self.worlds))) if ids is None else list(ids)
        if len(ids) != len(seeds):
            raise ValueError('One reset seed is required per environment')
        if self.workers == 1:
            return [self.worlds[i].reset(seed) for i, seed in zip(ids, seeds)]
        return self._request('reset', list(zip(ids, seeds)))

    def step(self, actions, probabilities, ids=None):
        ids = list(range(len(self.worlds))) if ids is None else list(ids)
        if len(ids) != len(actions) or len(ids) != len(probabilities):
            raise ValueError('One action/probability batch is required per environment')
        if self.workers == 1:
            from .env import final_mission_action
            return [self.worlds[i].step(final_mission_action(action), probability)
                    for i, action, probability in zip(ids, actions, probabilities)]
        return self._request('step', list(zip(ids, actions, probabilities)))

    def __exit__(self, *exc):
        for connection in self.connections:
            try:
                connection.send(('close', []))
            except (BrokenPipeError, EOFError, OSError):
                pass
            connection.close()
        for process in self.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
