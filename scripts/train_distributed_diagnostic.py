#!/usr/bin/env python3
"""Observe the current trainer without fixing its sampler or loss semantics.

GPU entrypoint: execute only on H200 via SSH. Online W&B is handled by the
separate shared-file relay on the network-connected server.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from starVLA.training import train_starvla as base
from starVLA.training.trainer_utils.distributed_audit import forecast_sampler, summarize_rank_indices
from starVLA.training.trainer_utils.loss_aggregation import action_sample_validity, wm_valid_pair_count


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


class DiagnosticTrainer(base.VLATrainer):
    def prepare_training(self):
        before = self.model.action_model
        low_before = before._action_norm_low.detach().float().cpu().clone()
        high_before = before._action_norm_high.detach().float().cpu().clone()
        super().prepare_training()
        self.audit_dir = Path(self.config.output_dir) / 'distributed_audit'
        self.audit_dir.mkdir(parents=True, exist_ok=True)
        self.audit_microbatch = 0
        self.audit_forecasts = {}
        for name, loader in [('train', self.vla_train_dataloader), ('eval', self.vla_eval_dataloader)]:
            if loader is None:
                continue
            report = forecast_sampler(loader)
            self.audit_forecasts[name] = report
            write_json(self.audit_dir / f'{name}_forecast_rank_{self.accelerator.process_index}.json', report)
            gathered = [None] * self.accelerator.num_processes
            dist.all_gather_object(gathered, report)
            summary = summarize_rank_indices(gathered)
            if self.config.trainer.get('require_full_sampler_coverage', False) and summary['missing']:
                raise RuntimeError(f'{name} sampler omits {summary["missing"]} dataset indices')
            if self.accelerator.is_main_process:
                summary['scope'] = 'Full epoch sampler forecast, not decoded or trained samples'
                write_json(self.audit_dir / f'{name}_coverage_forecast.json', summary)
                print(f'DIAGNOSTIC {name} sampler forecast: {json.dumps(summary)}', flush=True)
        model = self.accelerator.unwrap_model(self.model)
        action = model.action_model
        low = action._action_norm_low.detach().float().cpu()
        high = action._action_norm_high.detach().float().cpu()
        write_json(self.audit_dir / f'normalization_rank_{self.accelerator.process_index}.json', {
            'dtype_after_prepare': str(action._action_norm_low.dtype),
            'low_before': low_before.tolist(), 'high_before': high_before.tolist(),
            'low_after': low.tolist(), 'high_after': high.tolist(),
            'max_abs_low_change': float((low-low_before).abs().max()),
            'max_abs_high_change': float((high-high_before).abs().max()),
            'collapsed_rotation_dimensions': torch.where(high[3:9] <= low[3:9])[0].tolist(),
        })
        self.audit_trace = (self.audit_dir / f'train_samples_rank_{self.accelerator.process_index}.jsonl').open('a', buffering=1)
        children = self.vla_train_dataloader.dataset.datasets
        self.audit_sources = [str(child.metadata.root) for child in children]
        # Current recipe has exactly one source; fail rather than conflate IDs.
        if len(children) != 1:
            raise ValueError('Diagnostic sample trace currently requires exactly one dataset source')
        write_json(self.audit_dir / f'train_expected_prefix_rank_{self.accelerator.process_index}.json', {
            'raw_indices': [int(children[0].indices[i]) for i in self.audit_forecasts['train']['indices'][:64]],
            'scope': 'Map first 64 prepared sampler indices to actual source indices without decoding',
        })
        if self.accelerator.is_main_process:
            write_json(Path(self.config.output_dir) / 'training_progress.json', {'status':'prepared','step':self.completed_steps})
        self.accelerator.wait_for_everyone()

    def _append_metrics(self, step, metrics):
        if not self.accelerator.is_main_process:
            return
        with (Path(self.config.output_dir) / 'metrics.jsonl').open('a') as handle:
            handle.write(json.dumps({'step':int(step), 'metrics':metrics}, allow_nan=False) + '\n')

    def _log_metrics(self, metrics):
        super()._log_metrics(metrics)
        if self.completed_steps % self.config.trainer.logging_frequency == 0 or 'wm_shared_hidden_grad_norm' in metrics:
            self._append_metrics(self.completed_steps, {**metrics, 'diagnostic/optimizer_step':self.completed_steps})
            if self.accelerator.is_main_process:
                write_json(Path(self.config.output_dir) / 'training_progress.json', {
                    'status':'running', 'step':self.completed_steps,
                    'max_train_steps':int(self.config.trainer.max_train_steps),
                    'microbatches_per_rank':self.audit_microbatch,
                })

    def _train_step(self, batch_vla, batch_vlm=None):
        probe_interval = max(1, int(self.config.trainer.get('diagnostic_probe_interval', 100)))
        probe = self.audit_microbatch % (probe_interval * int(self.config.trainer.gradient_accumulation_steps)) == 0
        captured = {}
        original = self.model.forward
        if probe:
            def observed_forward(*args, **kwargs):
                output = original(*args, **kwargs)
                captured['action_loss'] = output['action_loss'].detach()
                captured['wm_loss'] = output['wm_loss'].detach()
                return output
            self.model.forward = observed_forward
        try:
            result = super()._train_step(batch_vla, batch_vlm)
        finally:
            if probe:
                self.model.forward = original
        self.audit_microbatch += 1
        self.audit_trace.write(json.dumps({
            'microbatch':self.audit_microbatch,
            'optimizer_step_before':self.completed_steps,
            'sync_gradients':bool(self.accelerator.sync_gradients),
            'engine_global_steps':int(getattr(self.model, 'global_steps', -1)),
            'source':self.audit_sources[0],
            'samples':[[int(s['index']),int(s['episode_index']),int(s['frame_index'])] for s in batch_vla],
        }) + '\n')
        if probe:
            losses = captured['action_loss']
            valid = action_sample_validity(batch_vla, device=losses.device, action_horizon=int(self.config.framework.action_model.action_horizon))
            weights = torch.tensor([s['sarm_weight'] for s in batch_vla], device=losses.device, dtype=losses.dtype).float()
            weights = torch.where(valid, weights, 0.)
            losses = torch.where(valid, losses.float(), 0.)
            local = torch.stack([(losses*weights).sum(), weights.sum(), (losses*weights).sum()/weights.sum().clamp_min(1e-6), losses.new_tensor(wm_valid_pair_count(batch_vla)), captured['wm_loss'].float()]).double()
            gathered = [torch.zeros_like(local) for _ in range(self.accelerator.num_processes)]
            dist.all_gather(gathered, local)
            rows = torch.stack(gathered).cpu()
            if self.accelerator.is_main_process:
                rank_mean = float(rows[:,2].mean())
                global_mean = float(rows[:,0].sum()/rows[:,1].sum().clamp_min(1e-6))
                record = {'step_before_update':self.completed_steps,'microbatch':self.audit_microbatch,
                          'rank_values':rows.tolist(), 'columns':['action_numerator','action_denominator','local_action_mean','wm_valid_pairs','wm_local_loss'],
                          'mean_of_rank_action_means':rank_mean, 'global_weighted_action_mean':global_mean,
                          'difference':rank_mean-global_mean,
                          'scope':'Hypothetical legacy local-mean comparison for one microbatch; production uses full-window normalization',
                          'production_window_denominators':self._window_normalization.denominators.cpu().tolist()}
                with (self.audit_dir/'weighted_reduction_probes.jsonl').open('a') as handle:
                    handle.write(json.dumps(record)+'\n')
                self._append_metrics(self.completed_steps, {'diagnostic/rank_vs_global_action_gap':rank_mean-global_mean})
        return result

    def evaluate(self):
        original = self.model.forward
        actual = []
        def observed_eval(*args, **kwargs):
            result = original(*args, **kwargs)
            batch = args[0] if args else kwargs['examples']
            actual.extend([[int(s['index']),int(s['episode_index']),int(s['frame_index'])] for s in batch])
            return result
        self.model.forward = observed_eval
        try:
            metrics = super().evaluate()
        finally:
            self.model.forward = original
        write_json(self.audit_dir/f'eval_samples_step_{self.completed_steps}_rank_{self.accelerator.process_index}.json', {
            'samples':actual, 'eval_max_batches':self.config.trainer.eval_max_batches,
            'scope':'Actual evaluated subset; not full held-out evaluation'})
        self._append_metrics(self.completed_steps, metrics)
        return metrics

    def _save_checkpoint(self):
        super()._save_checkpoint()
        if self.accelerator.is_main_process:
            path = Path(self.checkpoint_dir)/f'steps_{self.completed_steps}'
            files = [{'path':str(p.relative_to(path)), 'bytes':p.stat().st_size} for p in path.rglob('*') if p.is_file()]
            with (self.audit_dir/'checkpoint_saves.jsonl').open('a') as handle:
                handle.write(json.dumps({'step':self.completed_steps,'path':str(path),'files':files,'total_bytes':sum(p['bytes'] for p in files),'scope':'Save completed; not a functional reload test'})+'\n')

    def _finalize_training(self):
        if self.completed_steps % int(self.config.trainer.eval_interval) != 0:
            self.evaluate()
        super()._finalize_training()
        self.audit_trace.close()
        if self.accelerator.is_main_process:
            write_json(Path(self.config.output_dir)/'training_progress.json', {'status':'training_finished','step':self.completed_steps})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config_yaml', required=True)
    args, extra = parser.parse_known_args()
    cfg = OmegaConf.merge(OmegaConf.load(args.config_yaml), OmegaConf.from_dotlist(base.normalize_dotlist_args(extra)))
    if cfg.get('wandb_mode') != 'disabled':
        raise ValueError('H200 diagnostic uses disabled in-process W&B; online relay runs on connected server')
    base.VLATrainer = DiagnosticTrainer
    base.main(cfg)


if __name__ == '__main__':
    main()
