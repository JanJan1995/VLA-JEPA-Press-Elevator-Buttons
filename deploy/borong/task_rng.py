"""Task RNG lifecycle shared by successive synchronous requests."""
import re
import random

class TaskRNG:
    def configure_task_seed(self, seed):
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError('Task seed must be an integer in [0, 2**32)')
        self.inference_seed = seed
        self._task_generators.clear()
        self.metadata.update(inference_seed=seed, inference_rng_mode='task_once')

    def _generator(self, task):
        if task is None:
            return None  # Warmup cannot consume any task's generator.
        if (not isinstance(task, dict) or not isinstance(task.get('id'), str)
                or not re.fullmatch(r'[0-9a-f]{32}', task['id'])
                or type(task.get('index')) is not int or task['index'] < 0):
            raise ValueError('Invalid task_rng identity/index')
        key, index = task['id'], task['index']
        if key not in self._task_generators:
            if index != 0:
                raise ValueError('Task RNG state missing; start a new task instead of replaying a stale request')
            import torch
            generator = torch.Generator(device=self.model.action_model.device)
            generator.manual_seed(self.inference_seed)
            self._task_generators[key] = [generator, 0]
            if len(self._task_generators) > 64:
                self._task_generators.popitem(last=False)
        generator, expected = self._task_generators[key]
        if index != expected:
            raise ValueError(f'Task RNG index mismatch: expected {expected}, got {index}')
        self._task_generators[key][1] += 1
        self._task_generators.move_to_end(key)
        return generator

def seed_inference_once(seed):
    """Seed after model loading, once per server process, never per request."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('server.seed must be an integer in [0, 2**32)')
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
