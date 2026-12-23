#!/usr/bin/env python3
"""Export actual source, JEPA letterbox, and Qwen images for visual inspection."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from starVLA.dataloader.lerobot_v3_datasets import get_lerobot_v3_train_eval_datasets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    _, evaluation, _ = get_lerobot_v3_train_eval_datasets(
        cfg.datasets.vla_data, 7, 4, .1, 42, cfg.trainer.sample_weighting)
    wrapped = evaluation.datasets[0]
    positions = [0, len(wrapped)//2, len(wrapped)-1]
    canvas = Image.new('RGB', (1152, len(positions)*2*330), 'white')
    draw = ImageDraw.Draw(canvas)
    records = []
    for sample_number, position in enumerate(positions):
        raw = wrapped.dataset[int(wrapped.indices[position])]
        sample = wrapped[position]
        for view, key in enumerate(wrapped.image_keys):
            pixels = (raw[key][0].permute(1, 2, 0).numpy()*255).round().clip(0, 255).astype(np.uint8)
            source = Image.fromarray(pixels)
            images = [source, Image.fromarray(sample['video'][view][0]), sample['image'][view]]
            y = (sample_number*2+view)*330
            for column, (label, im) in enumerate(zip(['source', 'JEPA letterbox 384', 'Qwen warp 224'], images)):
                im = im.copy()
                im.thumbnail((384, 300))
                canvas.paste(im, (column*384+(384-im.width)//2, y+24))
                draw.text((column*384+5, y+5), f'{position} {key.split(".")[-1]} {label}', fill='black')
            records.append({'sample':position, 'camera':key, 'source_size':source.size})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output)
    args.output.with_suffix('.json').write_text(json.dumps(records, indent=2)+'\n')


if __name__ == '__main__':
    main()
