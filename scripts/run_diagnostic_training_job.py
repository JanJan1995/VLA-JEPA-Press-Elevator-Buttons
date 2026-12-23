#!/usr/bin/env python3
"""Supervise an explicitly selected test run and clean its temporary weights."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from omegaconf import OmegaConf


def write_json(path, data):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--recipe', type=Path, required=True)
    args = parser.parse_args()
    if socket.gethostname() != 'metachiph200server':
        raise RuntimeError('Run this GPU job only on H200 through SSH')
    recipe = args.recipe.resolve()
    cfg = OmegaConf.load(recipe/'train.yaml')
    if not cfg.trainer.get('diagnostic_test_run', False):
        raise ValueError('Automatic cleanup requires explicit diagnostic_test_run=true')
    output = Path(cfg.run_root_dir)/cfg.run_id
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite existing run: {output}')
    output.mkdir(parents=True)
    (recipe/'logs').mkdir(exist_ok=True)
    state = {'status':'running', 'pid':os.getpid(), 'hostname':socket.gethostname(),
             'started_at':datetime.now(timezone.utc).isoformat(), 'run_id':cfg.run_id,
             'expected_optimizer_steps':int(cfg.trainer.max_train_steps), 'config':str(recipe/'train.yaml')}
    write_json(output/'train_status.json',state)
    code = 1
    try:
        with (output/'launcher.log').open('w',buffering=1) as log:
            code = subprocess.call(['bash',str(recipe/'train.sh'),'train'],stdout=log,stderr=subprocess.STDOUT)
        state['train_exit_code'] = code
        if code != 0:
            raise RuntimeError('Training process failed; see launcher.log')
        progress = json.loads((output/'training_progress.json').read_text())
        if progress['step'] != int(cfg.trainer.max_train_steps):
            raise RuntimeError('Training did not reach requested optimizer step')
        audit = output/'distributed_audit'
        saved = [json.loads(line) for line in (audit/'checkpoint_saves.jsonl').read_text().splitlines()]
        expected = list(range(int(cfg.trainer.save_interval),int(cfg.trainer.max_train_steps)+1,int(cfg.trainer.save_interval)))
        if int(cfg.trainer.max_train_steps) not in expected:
            expected.append(int(cfg.trainer.max_train_steps))
        if [s['step'] for s in saved] != expected:
            raise RuntimeError('Checkpoint save schedule differs from requested schedule')
        final = output/'checkpoints'/f'steps_{cfg.trainer.max_train_steps}'
        meta=json.loads((final/'trainer_state.json').read_text())
        if meta['steps'] != int(cfg.trainer.max_train_steps):
            raise RuntimeError('Final checkpoint metadata has wrong step')
        final_files=list(final.rglob('*optim_states.pt'))
        if len(final_files) != 2 or any(p.stat().st_size==0 for p in final_files):
            raise RuntimeError('Final checkpoint does not contain two nonempty optimizer shards')
        rank_trace=[]
        union=set()
        for rank in range(2):
            rows=[json.loads(line) for line in (audit/f'train_samples_rank_{rank}.jsonl').read_text().splitlines()]
            ids=[tuple(sample) for row in rows for sample in row['samples']]
            unique=set(ids);union.update(unique)
            expected_prefix=json.loads((audit/f'train_expected_prefix_rank_{rank}.json').read_text())['raw_indices']
            if [sample[0] for sample in ids[:len(expected_prefix)]] != expected_prefix:
                raise RuntimeError(f'Actual sampler prefix differs from forecast on rank {rank}')
            if len(rows) != int(cfg.trainer.max_train_steps)*int(cfg.trainer.gradient_accumulation_steps):
                raise RuntimeError(f'Unexpected microbatch count on rank {rank}')
            if sum(row['sync_gradients'] for row in rows) != int(cfg.trainer.max_train_steps):
                raise RuntimeError(f'Unexpected optimizer update count on rank {rank}')
            expected_engine_step=0
            for row in rows:
                expected_engine_step += int(row['sync_gradients'])
                if row['engine_global_steps'] != expected_engine_step:
                    raise RuntimeError(f'DeepSpeed optimizer boundary mismatch on rank {rank}')
            rank_trace.append({'rank':rank,'microbatches':len(rows),'processed':len(ids),'unique':len(unique),
                               'sync_updates':sum(row['sync_gradients'] for row in rows),
                               'engine_final_step':rows[-1]['engine_global_steps'],'first_64_match_sampler_forecast':True})
        write_json(audit/'completion_summary.json', {
            'completed_steps':int(cfg.trainer.max_train_steps), 'checkpoint_steps':expected,
            'actual_training':{'ranks':rank_trace,'combined_unique':len(union)},
            'limits':['Full epoch coverage is sampler forecast, not short-run observed coverage',
                      'Checkpoint save and file structure verified; no functional resume test',
                      'Epoch-tail GA behavior not reached by this short run',
                      'Evaluation capped at configured number of batches; not full held-out metrics'],
        })
        removed=[]
        # Exact run-owned directories only; no globbing across other experiments.
        for leaf in ('checkpoints','final_model'):
            path=output/leaf
            if not path.exists():continue
            if path.is_symlink() or path.resolve().parent != output.resolve():
                raise RuntimeError('Refusing cleanup outside this run')
            allocated=int(subprocess.check_output(['du','-s','-B1',str(path)],text=True).split()[0])
            shutil.rmtree(path)
            removed.append({'path':str(path),'allocated_bytes':allocated})
        write_json(output/'artifact_cleanup.json',{'removed':removed,'preserved':'logs, metrics, sample traces, configs and manifests','authorization':'User requested automatic cleanup after validation'})
        state['status']='completed'
        state['checkpoint_validation']='Save schedule, metadata and two optimizer shards checked; no reload test'
        state['temporary_weights_cleaned']=True
        code=0
    except Exception as exc:
        state['status']='failed'
        state['error_type']=type(exc).__name__
        state['error']=str(exc)
        state['temporary_weights_cleaned']=False
        state['note']='Inspect failed validation before cleaning any diagnostic checkpoint'
        code=1
    finally:
        state['finished_at']=datetime.now(timezone.utc).isoformat()
        write_json(output/'train_status.json',state)
    return code


if __name__ == '__main__':
    sys.exit(main())
