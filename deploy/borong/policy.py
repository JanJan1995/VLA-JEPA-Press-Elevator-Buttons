"""Borong H7 serial inference: five selected raw joints in, five radian targets out."""
import time
from collections import OrderedDict

import numpy as np
from PIL import Image

from deploy.borong.compatibility import compatibility_digest, normalization_digest
from deploy.borong.contract import CONTRACT, validate_metadata, validate_observation
from deploy.borong.task_rng import TaskRNG
from starVLA.model.modules.joint_space import unnormalize_joint_actions


def validate_config(config):
    if compatibility_digest(config) != CONTRACT['compatibility_sha256']:
        raise ValueError('Checkpoint is incompatible with the Borong H7 serial client')
    action = config['framework']['action_model']
    if (action['state_dim'], action['action_dim'], action['action_horizon']) != (5, 5, 7):
        raise ValueError('Expected five active joints and H7')
    if action.get('rtc_training_max_delay', 0) != 0:
        raise ValueError('This endpoint is for the non-RTC Borong serial model')


class BorongPolicy(TaskRNG):
    """Serial task RNG lifecycle; five active Borong joints."""

    def __init__(self, model, config, statistics, identities, checkpoint, seed=42):
        validate_config(config)
        normalization_hash = normalization_digest(statistics)
        self.model = model
        self.stats = statistics['new_embodiment']
        self._task_generators = OrderedDict()
        self.metadata = dict(
            CONTRACT, **identities, checkpoint=str(checkpoint),
            compatibility_sha256=compatibility_digest(config),
            normalization_sha256=normalization_hash,
            num_inference_timesteps=int(model.action_model.num_inference_timesteps),
            inference_mode='serial', trained_rtc=False,
        )
        self.configure_task_seed(seed)
        validate_metadata(self.metadata)

    def infer(self, payload):
        if not isinstance(payload, dict):
            raise ValueError('Payload must be a dictionary')
        validate_observation(payload)
        # The client already selected J1/J2/J3/J4/J6. Do not select indices a
        # second time, convert degrees again, or append the fixed physical J5.
        raw = np.asarray(payload['state'], dtype=np.float32)
        low = np.asarray(self.stats['state']['min'], dtype=np.float32)
        high = np.asarray(self.stats['state']['max'], dtype=np.float32)
        state = (2 * (raw - low) / (high - low) - 1)[None, None, :]
        images = [Image.fromarray(payload[key]) for key in CONTRACT['camera_order']]
        task = payload.get('task_rng')
        generator = self._generator(task)
        started = time.perf_counter()
        import torch
        with torch.inference_mode():
            result = self.model.predict_action(
                batch_images=[images], instructions=[payload['prompt'].strip()],
                state=state, return_subtask_logits=True,
                fm_generator=generator, return_fm_noise=True,
            )
        normalized = np.asarray(result['normalized_actions'], dtype=np.float32)
        logits = np.asarray(result['subtask_logits'], dtype=np.float32)
        if normalized.shape != (1, 7, 5) or not np.isfinite(normalized).all():
            raise ValueError('Invalid model action output; expected finite [1,7,5]')
        if logits.shape != (1, 3) or not np.isfinite(logits).all():
            raise ValueError('Invalid model phase output; expected finite [1,3]')
        probabilities = np.exp(logits[0] - logits[0].max())
        probabilities /= probabilities.sum()
        phase = int(probabilities.argmax())
        return dict(
            action=unnormalize_joint_actions(normalized, self.stats['action']),
            phase_probabilities=probabilities, phase_index=phase,
            phase_number=phase + 1, phase_confidence=float(probabilities[phase]),
            task_rng=dict(task, seed=self.inference_seed) if task else None,
            fm_initial_noise=result.get('fm_initial_noise'),
            server_inference_s=time.perf_counter() - started,
        )
