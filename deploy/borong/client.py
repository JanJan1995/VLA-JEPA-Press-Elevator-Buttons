"""Borong five-active-axis/radian transport adapted from Darui's serial client."""
import argparse
import json
import threading
import time
import uuid
import numpy as np
from PIL import Image
from deploy.borong.contract import CONTRACT, validate_metadata, validate_observation
from deploy.borong import msgpack_numpy


def validate_response(response):
    action = np.asarray(response['action'], dtype=np.float32)
    probabilities = np.asarray(response['phase_probabilities'], dtype=np.float32)
    if action.shape != (1, 7, 5) or not np.isfinite(action).all():
        raise ValueError('Expected finite [1,7,5] absolute targets in radian (J1,J2,J3,J4,J6)')
    if (probabilities.shape != (3,) or not np.isfinite(probabilities).all()
            or np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1, atol=1e-5)):
        raise ValueError('Invalid phase probabilities')
    phase = int(probabilities.argmax())
    if response.get('phase_index') != phase or response.get('phase_number') != phase + 1:
        raise ValueError('Phase index/number/probabilities mismatch')
    if not np.isclose(response.get('phase_confidence', float('nan')), probabilities[phase]):
        raise ValueError('Phase confidence mismatch')
    return response


class BorongClient:
    def __init__(self, host='localhost', port=8302, timeout=120):
        self.uri = f'ws://{host}:{port}'
        self.timeout = timeout
        self._lock = threading.Lock()
        self._ws = None
        self._task_rng = None
        self.connect()

    def check_task_rng(self):
        if self.metadata.get('inference_rng_mode') != 'task_once':
            raise RuntimeError('Server must support task_once RNG; restart the updated H200 service')

    def begin_task(self):
        """Call only after the previous pending inference is drained."""
        self.check_task_rng()
        self._task_rng = {'id': uuid.uuid4().hex, 'index': 0}
        return dict(self._task_rng, seed=self.metadata['inference_seed'])

    @property
    def is_connected(self):
        return self._ws is not None

    def connect(self):
        from websockets.sync.client import connect
        self.close()
        self._ws = connect(self.uri, compression=None, proxy=None, open_timeout=15,
                           max_size=32*1024*1024, ping_timeout=180, close_timeout=5)
        try:
            self.metadata = msgpack_numpy.unpackb(self._ws.recv(timeout=15))
            validate_metadata(self.metadata)
        except Exception:
            self.close()
            raise

    def infer(self, observation):
        validate_observation(observation)
        request_id = uuid.uuid4().hex
        with self._lock:
            if self._ws is None:
                raise RuntimeError('Connection closed; reconnect and acquire a fresh observation')
            try:
                started = time.monotonic()
                payload = dict(observation)
                if self._task_rng is not None:
                    payload['task_rng'] = dict(self._task_rng)
                    # Never reuse an uncertain index after a failed connection.
                    self._task_rng['index'] += 1
                self._ws.send(msgpack_numpy.packb({'type': 'infer', 'request_id': request_id,
                              'client_timestamp_ns': time.time_ns(), 'payload': payload}))
                result = msgpack_numpy.unpackb(self._ws.recv(timeout=self.timeout))
                if not isinstance(result, dict) or result.get('request_id') != request_id or not result.get('ok'):
                    raise RuntimeError(f'Invalid/error response: {result}')
                validate_response(result)
                result['client_round_trip_s'] = time.monotonic() - started
                return result
            except Exception:
                # Never consume a late reply as the next observation's prediction.
                self.close()
                raise

    def close(self):
        ws, self._ws = self._ws, None
        if ws is not None:
            ws.close()


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)

