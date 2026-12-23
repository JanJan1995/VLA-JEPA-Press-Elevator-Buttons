"""Checkpoint retention safety checks; all files live in TemporaryDirectory."""
import tempfile
import unittest
from pathlib import Path

from starVLA.training.trainer_utils.trainer_tools import prune_old_checkpoints


class CheckpointRetentionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.checkpoints = self.root / 'checkpoints'
        self.checkpoints.mkdir()

    def checkpoint(self, step):
        name = f'steps_{step}'
        path = self.checkpoints / name
        path.mkdir()
        (path / 'state.bin').write_bytes(b'test optimizer state')
        (self.checkpoints / f'{name}_pytorch_model.pt').write_bytes(b'test model state')
        return path

    def test_default_is_disabled(self):
        for step in (1, 2, 3):
            self.checkpoint(step)
        before = sorted(str(p.relative_to(self.checkpoints)) for p in self.checkpoints.rglob('*'))
        self.assertEqual(prune_old_checkpoints(self.checkpoints), [])
        self.assertEqual(before, sorted(str(p.relative_to(self.checkpoints)) for p in self.checkpoints.rglob('*')))

    def test_retains_latest_steps_numerically_and_removes_matching_export(self):
        for step in (0, 2, 9, 10):
            self.checkpoint(step)
        removed = prune_old_checkpoints(self.checkpoints, save_total_limit=2, current_step=10)
        self.assertEqual(set(removed), {'steps_0', 'steps_2'})
        self.assertEqual({p.name for p in self.checkpoints.iterdir()}, {
            'steps_9', 'steps_10', 'steps_9_pytorch_model.pt', 'steps_10_pytorch_model.pt',
        })

    def test_current_step_is_protected_when_it_is_not_the_largest(self):
        for step in (2, 9, 10):
            self.checkpoint(step)
        prune_old_checkpoints(self.checkpoints, save_total_limit=2, current_step=2)
        self.assertTrue((self.checkpoints / 'steps_2/state.bin').is_file())
        self.assertTrue((self.checkpoints / 'steps_10/state.bin').is_file())
        self.assertFalse((self.checkpoints / 'steps_9').exists())
        self.assertFalse((self.checkpoints / 'steps_9_pytorch_model.pt').exists())

    def test_unknown_names_or_orphan_exports_are_preserved(self):
        self.checkpoint(1)
        self.checkpoint(2)
        unknown_dirs = ('steps_01', 'steps_-1', 'steps_1_backup', 'steps_3.tmp', 'final_model', 'notes')
        for name in unknown_dirs:
            path = self.checkpoints / name
            path.mkdir()
            (path / 'keep').write_text('keep')
        unknown_files = ('steps_100_pytorch_model.pt', 'steps_5', 'README.md', 'steps_1.pt')
        for name in unknown_files:
            (self.checkpoints / name).write_text('keep')
        prune_old_checkpoints(self.checkpoints, save_total_limit=1, current_step=2)
        for name in unknown_dirs:
            self.assertEqual((self.checkpoints / name / 'keep').read_text(), 'keep')
        for name in unknown_files:
            self.assertEqual((self.checkpoints / name).read_text(), 'keep')
        self.assertFalse((self.checkpoints / 'steps_1').exists())
        self.assertTrue((self.checkpoints / 'steps_2').is_dir())

    def test_symlink_checkpoint_and_export_never_delete_external_data(self):
        external = self.root / 'external'
        external.mkdir()
        external_data = external / 'important'
        external_data.write_text('preserve')
        (self.checkpoints / 'steps_0').symlink_to(external, target_is_directory=True)
        old = self.checkpoint(1)
        export = self.checkpoints / 'steps_1_pytorch_model.pt'
        export.unlink()
        export.symlink_to(external_data)
        self.checkpoint(2)
        prune_old_checkpoints(self.checkpoints, save_total_limit=1, current_step=2)
        self.assertFalse(old.exists())
        self.assertTrue((self.checkpoints / 'steps_0').is_symlink())
        self.assertTrue(export.is_symlink())
        self.assertEqual(external_data.read_text(), 'preserve')

    def test_symlink_checkpoint_root_is_rejected_without_deletion(self):
        self.checkpoint(1)
        self.checkpoint(2)
        link = self.root / 'linked_checkpoints'
        link.symlink_to(self.checkpoints, target_is_directory=True)
        with self.assertRaises(ValueError):
            prune_old_checkpoints(link, save_total_limit=1, current_step=2)
        self.assertTrue((self.checkpoints / 'steps_1/state.bin').is_file())

    def test_invalid_limit_is_rejected_without_deletion(self):
        self.checkpoint(1)
        self.checkpoint(2)
        for limit in (0, -1, True, 1.5, '2'):
            with self.subTest(limit=limit), self.assertRaises((TypeError, ValueError)):
                prune_old_checkpoints(self.checkpoints, save_total_limit=limit, current_step=2)
        self.assertTrue((self.checkpoints / 'steps_1/state.bin').is_file())
        self.assertTrue((self.checkpoints / 'steps_2/state.bin').is_file())


if __name__ == '__main__':
    unittest.main()
