"""Convert training checkpoints to .pt; inference accepts only exported flat weights."""
from pathlib import Path
import argparse
import json
import os
import shutil
import torch


def resolve_checkpoint(path):
    path = Path(path).expanduser().resolve()
    if (path / 'checkpoints').is_dir():
        candidates = []
        for folder in (path / 'checkpoints').glob('steps_*'):
            suffix = folder.name.removeprefix('steps_')
            if suffix.isdigit() and (folder / 'trainer_state.json').is_file():
                try:
                    if json.loads((folder / 'trainer_state.json').read_text())['steps'] == int(suffix):
                        if (folder / 'pytorch_model/mp_rank_00_model_states.pt').is_file():
                            candidates.append((int(suffix), folder))
                except (ValueError, KeyError):
                    continue
        if not candidates:
            raise FileNotFoundError('No completed steps_N checkpoint in run')
        path = max(candidates)[1]
    if path.is_dir():
        path = path / 'pytorch_model/mp_rank_00_model_states.pt'
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.name == 'mp_rank_00_model_states.pt':
        folder = path.parent.parent
        if folder.name.startswith('steps_'):
            marker = folder / 'trainer_state.json'
            if not marker.is_file() or json.loads(marker.read_text()).get('steps') != int(folder.name.removeprefix('steps_')):
                raise ValueError('DeepSpeed checkpoint has not completed saving')
    run = next((p for p in path.parents if (p / 'config.yaml').is_file()
                and (p / 'dataset_statistics.json').is_file()), None)
    if run is None:
        raise FileNotFoundError('Checkpoint needs parent config.yaml and dataset_statistics.json')
    return path, run


def load_export_state(path):
    payload = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if 'module' in payload:
        if payload.get('ds_config', {}).get('zero_optimization', {}).get('stage') != 2:
            raise ValueError('Only complete ZeRO-2 module checkpoints are supported; ZeRO-3 requires consolidation')
        if int(payload.get('mp_world_size', 1)) != 1:
            raise ValueError('Tensor/model parallel checkpoints require consolidation')
        payload = payload['module']
    if not payload or not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in payload.items()):
        raise ValueError('Expected a flat tensor state_dict')
    return payload


def resolve_inference_checkpoint(path):
    path = Path(path).expanduser().resolve()
    if not path.is_file() or path.suffix != '.pt':
        raise ValueError('Inference requires an exported .pt file; run deploy.borong.checkpoint first')
    run = next((p for p in path.parents if (p / 'config.yaml').is_file()
                and (p / 'dataset_statistics.json').is_file()), None)
    if run is None:
        raise FileNotFoundError('Exported .pt needs parent config.yaml and dataset_statistics.json')
    return path, run


def load_state(path):
    """Never unpack a DeepSpeed training payload in the inference path."""
    path = Path(path)
    if not path.is_file() or path.suffix != '.pt':
        raise ValueError('Inference requires an exported .pt file')
    state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if (not isinstance(state, dict) or not state
            or not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items())):
        raise ValueError('Expected exported flat tensor state_dict, not a DeepSpeed checkpoint; convert first')
    return state




def export(checkpoint, output):
    """New destination only. Training state is never modified; base model assets still required."""
    source, run = resolve_checkpoint(checkpoint)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    target = output / 'checkpoints/pytorch_model.pt'
    target.parent.mkdir()
    temporary = target.with_suffix('.tmp')
    try:
        state = load_export_state(source)
        torch.save(state, temporary)
        restored = torch.load(temporary, map_location='cpu', weights_only=True, mmap=True)
        if list(state) != list(restored):
            raise ValueError('Export key mismatch')
        for key, value in state.items():
            if not torch.equal(value, restored[key]) or (value.is_floating_point() and not torch.isfinite(value).all()):
                raise ValueError(f'Export mismatch/nonfinite tensor: {key}')
        for name in ('config.yaml', 'config.json', 'dataset_statistics.json'):
            if (run / name).exists():
                shutil.copy2(run / name, output / name)
        os.replace(temporary, target)
        (output / 'export.json').write_text(json.dumps({
            'source': str(source), 'weight': str(target), 'tensor_count': len(state),
            'all_tensors_equal_and_finite': True,
            'format': 'flat state_dict extracted from full module; optimizer not needed',
        }, indent=2) + '\n')
    finally:
        temporary.unlink(missing_ok=True)
    return target


if __name__ == '__main__':
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, help='Run directory (latest completed), steps_N, or flat .pt')
    parser.add_argument('--output', required=True, help='New bundle directory')
    args = parser.parse_args()
    print(export(args.checkpoint, args.output))
