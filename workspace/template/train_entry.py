"""Register the template dataset before entering the standard trainer."""
import argparse
import runpy
from pathlib import Path
import sys

from omegaconf import OmegaConf
from prepare import register

if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--config_yaml', required=True)
    args, _ = parser.parse_known_args()
    register(OmegaConf.load(args.config_yaml))
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    runpy.run_path(str(root / 'starVLA/training/train_starvla.py'), run_name='__main__')
