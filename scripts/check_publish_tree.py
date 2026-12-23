"""Reject private workspace projects, weights and logs in published Git history."""
import argparse
import fnmatch
from pathlib import PurePosixPath
import subprocess
import sys
from check_public_privacy import scan_tree

WEIGHTS = ('*.pt', '*.pth', '*.pth.tar', '*.ckpt', '*.safetensors', '*.onnx', '*.bin',
           '*.h5', '*.hdf5', '*.pkl', '*.pickle', '*.engine', '*.plan', '*.tflite',
           '*.pb', '*.weights', '*.gguf', '*.ggml', '*.data-?????-of-?????')
LOGS = ('*.log', '*.log.*', '*.out', '*.err', '*.tfevents.*', 'events.jsonl',
        'metrics.jsonl', 'summary.jsonl', '*_check.txt')
DIRS = {'logs', 'logs_async', 'wandb', 'tensorboard', 'checkpoints', 'final_model',
        '.client_backups', '.deployment_sync_backup', '.borong_backups', '__pycache__'}


def forbidden(name):
    path = PurePosixPath(name)
    if path.parts[0] == 'workspace':
        if not name.startswith('workspace/template/'):
            return True
        if any(part in ('preparation', 'outputs', 'runs') for part in path.parts):
            return True
    return bool(set(path.parts[:-1]) & DIRS) or any(
        fnmatch.fnmatch(path.name.lower(), pattern) for pattern in (*WEIGHTS, *LOGS))


def check_tree(tree):
    raw = subprocess.check_output(['git', 'ls-tree', '-rz', '--name-only', tree])
    bad = [p.decode() for p in raw.split(b'\0') if p and forbidden(p.decode())]
    if bad:
        print(f'Publish blocked: {tree} contains excluded files:', file=sys.stderr)
        print('\n'.join(bad[:30]), file=sys.stderr)
        raise SystemExit(1)


def check_history(tip):
    commits = subprocess.check_output(['git', 'rev-list', tip], text=True).splitlines()
    checked = set()
    for commit in commits:
        tree = subprocess.check_output(['git', 'rev-parse', f'{commit}^{{tree}}'], text=True).strip()
        if tree not in checked:
            check_tree(tree)
            checked.add(tree)


def check_public_tip(tip):
    findings = scan_tree(tip)
    if findings:
        print('Publish blocked: public tip contains address/credential candidates:', file=sys.stderr)
        for finding in findings[:30]:
            print(f"{finding['path']}:{finding['line']} {finding['kind']}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tree')
    parser.add_argument('--pre-push', action='store_true')
    args = parser.parse_args()
    if args.pre_push:
        for line in sys.stdin:
            local_ref, local_sha, _remote_ref, _remote_sha = line.split()
            if set(local_sha) != {'0'}:
                check_history(local_sha)
                check_public_tip(local_sha)
    elif args.tree:
        check_tree(args.tree)
        check_public_tip(args.tree)
    else:
        parser.error('Select --tree TREE or --pre-push')
