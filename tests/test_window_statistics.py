"""Real two-rank Gloo reduction of bs16 x GA4 training statistics."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from starVLA.training.trainer_utils.window_normalization import WindowNormalization


def sample(index, invalid=False, empty_progress=False):
    weights = (0., .5, 1., 1.) if index < 64 else (0., .25, .25, 1.)
    progress = float('nan') if empty_progress or index % 13 == 0 else (float('inf') if index % 11 == 0 else index / 10.)
    return {'action_loss_valid':[not (invalid and index % 17 == 0)] * 7,
            'video_frame_valid':[[True] * 4] * 2,
            'sarm_weight':weights[index % 4], 'sarm_progress_delta':progress}


def worker(rank, rendezvous, output):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=f'file://{rendezvous}', world_size=2, rank=rank)
    try:
        rows = []
        for invalid, weighted, empty in ((False,True,False),(True,True,False),(True,False,False),(False,True,True)):
            items = [sample(index,invalid,empty) for index in range(rank*64,(rank+1)*64)]
            batches = [items[start:start+16] for start in range(0,64,16)]
            normalization = WindowNormalization.from_batches(batches,7,weighted,'cpu')
            rows.append({'statistics':normalization.statistics(), 'denominators':normalization.denominators.tolist()})
        (Path(output)/f'rank_{rank}.json').write_text(json.dumps(rows))
    finally:
        dist.destroy_process_group()


class GlobalWindowStatisticsTest(unittest.TestCase):
    def test_bs16_ga4_two_ranks_have_128_samples_and_global_weight_statistics(self):
        with TemporaryDirectory() as directory:
            mp.spawn(worker,args=(str(Path(directory)/'gloo'),directory),nprocs=2,join=True)
            ranks=[json.loads((Path(directory)/f'rank_{rank}.json').read_text()) for rank in (0,1)]
        self.assertEqual(ranks[0],ranks[1])
        for row,(invalid,weighted,empty) in zip(ranks[0],((False,True,False),(True,True,False),(True,False,False),(False,True,True))):
            items=[sample(index,invalid,empty) for index in range(128)]
            valid=[item['action_loss_valid'][0] for item in items]
            effective=[(item['sarm_weight'] if weighted else 1.) if flag else 0. for item,flag in zip(items,valid)]
            metrics=row['statistics']
            self.assertEqual(metrics['sample_count'],128)
            self.assertEqual(metrics['action_valid_samples'],sum(valid))
            self.assertEqual(row['denominators'],[sum(effective),128.,128.])
            if weighted:
                self.assertAlmostEqual(metrics['sample_weight_mean'],sum(effective)/128)
                self.assertAlmostEqual(metrics['sample_weight_zero_fraction'],sum(weight==0 for weight in effective)/128)
                self.assertAlmostEqual(metrics['sample_weight_full_fraction'],sum(weight==1 for weight in effective)/128)
                deltas=[item['sarm_progress_delta'] for item in items if math.isfinite(item['sarm_progress_delta'])]
                self.assertEqual(metrics['sarm_progress_delta_finite_count'],len(deltas))
                self.assertAlmostEqual(metrics['sarm_progress_delta_mean'],sum(deltas)/max(len(deltas),1))
            else:
                self.assertNotIn('sample_weight_mean',metrics)
        self.assertEqual(ranks[0][0]['statistics']['action_valid_samples'],128)
        self.assertEqual(ranks[0][0]['statistics']['sample_weight_mean'],.5)
        self.assertEqual(ranks[0][1]['statistics']['action_valid_samples'],120)
        self.assertEqual(ranks[0][3]['statistics']['sarm_progress_delta_mean'],0.)
        self.assertEqual(ranks[0][3]['statistics']['sarm_progress_delta_finite_count'],0)


if __name__=='__main__':unittest.main()
