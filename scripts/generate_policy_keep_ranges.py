#!/usr/bin/env python3
"""Generate policy sampling ranges from SARM invalid intervals.

The source invalid-interval JSON uses inclusive endpoints.  The generated
policy sidecar uses half-open ranges, matching Python slicing.
"""

import argparse
import json
from pathlib import Path

import pandas as pd


def _merge_ranges(ranges: list[tuple[int, int]], length: int) -> list[list[int]]:
    clipped = sorted((max(0, start), min(length, end)) for start, end in ranges if end > start)
    merged: list[list[int]] = []
    for start, end in clipped:
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return merged


def _complement(ranges: list[list[int]], length: int) -> list[list[int]]:
    keep = []
    cursor = 0
    for start, end in ranges:
        if cursor < start:
            keep.append([cursor, start])
        cursor = max(cursor, end)
    if cursor < length:
        keep.append([cursor, length])
    return keep


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--invalid-intervals", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--default-initial-invalid-frames",
        type=int,
        default=28,
        help="Exclude frames [0, N) when no human interval begins at frame 0.",
    )
    args = parser.parse_args()

    dataset_root = args.dataset_root.expanduser().resolve()
    invalid_path = args.invalid_intervals.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    with invalid_path.open("r", encoding="utf-8") as file:
        human_intervals = json.load(file)

    parquet_paths = sorted((dataset_root / "meta" / "episodes").glob("chunk-*/*.parquet"))
    if not parquet_paths:
        raise FileNotFoundError(f"No episode parquet files under {dataset_root / 'meta' / 'episodes'}")
    episodes = pd.concat(
        [pd.read_parquet(path, columns=["episode_index", "length"]) for path in parquet_paths],
        ignore_index=True,
    ).sort_values("episode_index")
    if episodes["episode_index"].duplicated().any():
        raise ValueError("Duplicate episode_index values in episode metadata")

    output_episodes = {}
    total_frames = 0
    total_excluded = 0
    human_initial_episode_count = 0
    default_initial_episode_count = 0
    human_extra_interval_count = 0

    for row in episodes.itertuples(index=False):
        episode_index = int(row.episode_index)
        length = int(row.length)
        total_frames += length
        raw_human = human_intervals.get(str(episode_index), [])
        converted_human = [
            (int(interval["start_frame"]), int(interval["end_frame"]) + 1)
            for interval in raw_human
        ]
        has_human_initial = any(start == 0 for start, _end in converted_human)
        excluded = list(converted_human)
        if has_human_initial:
            human_initial_episode_count += 1
            source = "human_initial_override"
        else:
            excluded.append((0, args.default_initial_invalid_frames))
            default_initial_episode_count += 1
            source = "default_initial_invalid_frames"
        human_extra_interval_count += sum(start != 0 for start, _end in converted_human)

        excluded_ranges = _merge_ranges(excluded, length)
        keep_ranges = _complement(excluded_ranges, length)
        excluded_count = sum(end - start for start, end in excluded_ranges)
        total_excluded += excluded_count
        output_episodes[str(episode_index)] = {
            "episode_length": length,
            "source": source,
            "excluded_ranges": excluded_ranges,
            "keep_ranges": keep_ranges,
        }

    unknown_episodes = sorted(set(human_intervals) - set(output_episodes))
    if unknown_episodes:
        raise ValueError(f"Invalid intervals reference unknown episodes: {unknown_episodes[:10]}")

    payload = {
        "schema_version": "vla_jepa_policy_keep_ranges_v1",
        "range_semantics": "half_open",
        "dataset_root": str(dataset_root),
        "human_invalid_intervals_path": str(invalid_path),
        "default_initial_invalid_frames": args.default_initial_invalid_frames,
        "policy": {
            "human_initial_interval_overrides_default": True,
            "exclude_all_human_invalid_intervals": True,
        },
        "summary": {
            "episode_count": int(len(episodes)),
            "source_frame_count": total_frames,
            "excluded_source_frame_count": total_excluded,
            "kept_source_frame_count": total_frames - total_excluded,
            "human_initial_episode_count": human_initial_episode_count,
            "default_initial_episode_count": default_initial_episode_count,
            "human_extra_interval_count": human_extra_interval_count,
        },
        "episodes": output_episodes,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(json.dumps({"output": str(output_path), **payload["summary"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
