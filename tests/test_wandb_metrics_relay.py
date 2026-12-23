"""CPU-only relay tests; W&B SDK is replaced and no run/network is created."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from scripts.relay_wandb_metrics import (
    JsonlReader, MetricsFormatError, forward_available, relay, stable_run_id, PRIMARY_METRICS,
)


class FakeRun:
    url = 'https://wandb.example/entity/project/runs/test'

    def __init__(self):
        self.history = []
        self.definitions = []
        self.finished = []

    def log(self, data):  # No step keyword accepted: duplicate trainer steps work.
        self.history.append(data)

    def define_metric(self, *args, **kwargs):
        self.definitions.append((args, kwargs))

    def finish(self, exit_code):
        self.finished.append(exit_code)


class FakeWandb:
    Settings = staticmethod(lambda **kwargs: kwargs)

    def __init__(self):
        self.run = FakeRun()
        self.inits = []

    def init(self, **kwargs):
        self.inits.append(kwargs)
        return self.run


class RelayTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.metrics = self.root / 'metrics.jsonl'
        self.config = self.root / 'config.yaml'
        self.config.write_text('run_id: stable-training\napi_key: hidden-test-value\n')
        self.args = SimpleNamespace(run_dir=self.root, config=self.config,
                                    project='project', entity=None, poll_seconds=0.001)

    def append(self, value):
        with self.metrics.open('ab') as handle:
            handle.write(value)

    def test_missing_file_partial_unicode_and_duplicate_steps(self):
        reader = JsonlReader(self.metrics)
        self.assertIsNone(reader.next_record())
        first = json.dumps({'step': 2, 'metrics': {'action_loss': 1}}).encode() + b'\n'
        second = json.dumps({'step': 2, 'metrics': {'eval/action_loss_unweighted': 3, '说明': '保留本地'}}, ensure_ascii=False).encode() + b'\n'
        split = second.index('说'.encode()) + 1
        self.append(first + second[:split])
        run = FakeRun()
        self.assertEqual(forward_available(run, reader, lambda _: None), 1)
        self.assertEqual(reader.offset, len(first))
        self.assertTrue(reader.has_partial_line())
        self.append(second[split:])
        self.assertEqual(forward_available(run, reader, lambda _: None), 1)
        self.assertEqual([row['trainer_step'] for row in run.history], [2, 2])
        self.assertFalse(reader.has_partial_line())
        self.assertEqual(self.metrics.read_bytes(), first + second)

    def test_failed_log_does_not_advance_reader(self):
        self.append(b'{"step": 1, "metrics": {"action_loss": 2}}\n')
        reader = JsonlReader(self.metrics)
        failing = SimpleNamespace(log=lambda _: (_ for _ in ()).throw(ConnectionError('private')))
        with self.assertRaises(ConnectionError):
            forward_available(failing, reader, lambda _: None)
        self.assertEqual(reader.offset, 0)
        run = FakeRun()
        self.assertEqual(forward_available(run, reader, lambda _: None), 1)

    def test_completed_partial_waits_then_drains_and_finishes(self):
        wandb = FakeWandb()
        self.append(b'{"step": 3, "metrics":')
        (self.root / 'train_status.json').write_text('{"status":"completed"}')
        sleeps = []

        def finish_line(_):
            sleeps.append(1)
            self.append(b'{"action_loss": 1}}\n')

        self.assertEqual(relay(self.args, wandb, finish_line), 0)
        self.assertEqual(len(sleeps), 1)
        self.assertEqual(wandb.run.finished, [0])
        self.assertEqual(wandb.run.history, [{'action_loss': 1, 'trainer_step': 3}])
        state = json.loads((self.root / 'wandb_relay.json').read_text())
        self.assertEqual(state['status'], 'completed')
        self.assertEqual(state['offset'], self.metrics.stat().st_size)
        self.assertEqual(state['url'], wandb.run.url)
        self.assertNotIn('hidden-test-value', json.dumps(state))
        self.assertEqual(wandb.inits[0]['config']['api_key'], '[redacted]')
        self.assertEqual(wandb.inits[0]['mode'], 'online')
        for metric in PRIMARY_METRICS:
            self.assertIn(((metric,), {'step_metric': 'trainer_step'}), wandb.run.definitions)
        self.assertTrue(wandb.inits[0]['settings']['x_disable_stats'])
        self.assertIn((('trainer_step',), {'hidden': True}), wandb.run.definitions)

    def test_resume_cursor_and_failed_training_exit(self):
        self.append(b'{"step": 1, "metrics": {"action_loss": 2}}\n')
        (self.root / 'train_status.json').write_text('{"status":"completed"}')
        one = FakeWandb()
        self.assertEqual(relay(self.args, one), 0)
        self.append(b'{"step": 1, "metrics": {"eval/action_loss_unweighted": 3}}\n')
        (self.root / 'train_status.json').write_text('{"status":"failed"}')
        two = FakeWandb()
        self.assertEqual(relay(self.args, two), 1)
        self.assertEqual(two.run.history, [{'eval/action_loss_unweighted': 3, 'trainer_step': 1}])
        self.assertEqual(one.inits[0]['id'], two.inits[0]['id'])
        self.assertEqual(two.inits[0]['resume'], 'allow')
        self.assertEqual(two.run.finished, [1])

    def test_network_exception_message_is_not_printed_or_persisted(self):
        wandb = FakeWandb()
        original_init = wandb.init
        attempt = []

        def init(**kwargs):
            if not attempt:
                attempt.append(1)
                raise ConnectionError('SECRET_AUTH_HEADER')
            return original_init(**kwargs)

        wandb.init = init
        (self.root / 'train_status.json').write_text('{"status":"completed"}')
        output = io.StringIO()
        with contextlib.redirect_stderr(output):
            self.assertEqual(relay(self.args, wandb, lambda _: None), 0)
        self.assertIn('ConnectionError', output.getvalue())
        self.assertNotIn('SECRET_AUTH_HEADER', output.getvalue())
        self.assertNotIn('SECRET_AUTH_HEADER', (self.root / 'wandb_relay.json').read_text())

    def test_invalid_complete_line_and_truncation_fail_explicitly(self):
        self.append(b'{broken}\n')
        with self.assertRaises(MetricsFormatError):
            JsonlReader(self.metrics).next_record()
        with self.assertRaises(MetricsFormatError):
            JsonlReader(self.metrics, offset=100).next_record()

    def test_only_six_metrics_forwarded_and_ignored_records_advance_cursor(self):
        selected = {key: index for index, key in enumerate(PRIMARY_METRICS)}
        raw = {'step': 7, 'metrics': {**selected, 'gradient_norm': 9, 'trainer_step': 999}}
        ignored = {'step': 8, 'metrics': {'gradient_norm': 8}}
        data = (json.dumps(raw) + '\n' + json.dumps(ignored) + '\n').encode()
        self.append(data)
        reader = JsonlReader(self.metrics)
        run = FakeRun()
        cursors = []
        self.assertEqual(forward_available(run, reader, cursors.append), 2)
        self.assertEqual(run.history, [{**selected, 'trainer_step': 7}])
        self.assertEqual(cursors, [7, 8])
        self.assertEqual(reader.offset, len(data))
        self.assertEqual(self.metrics.read_bytes(), data)
        self.assertEqual(forward_available(run, reader, cursors.append), 0)

    def test_run_identity_stable_and_nonempty(self):
        self.assertEqual(stable_run_id({'run_id': 'x'}), stable_run_id({'run_id': 'x'}))
        self.assertNotEqual(stable_run_id({'run_id': 'x'}), stable_run_id({'run_id': 'y'}))
        with self.assertRaises(ValueError):
            stable_run_id({})


if __name__ == '__main__':
    unittest.main()
