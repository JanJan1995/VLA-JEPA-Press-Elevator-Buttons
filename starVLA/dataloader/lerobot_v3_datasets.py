import bisect
import hashlib
import json
import os
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

from starVLA.dataloader.gr00t_lerobot.mixtures import DATASET_NAMED_MIXTURES
from starVLA.model.modules.image_geometry import rgb_geometry
from starVLA.dataloader.joint_jump_filter import resolve_jump_filter, filter_dataset_indices
from starVLA.dataloader.rabc_tail_padding import resolve_tail_padding, boundary_tail_progress


DEFAULT_ACTION_STRIDE = 3


def _to_jsonable_stats(stats: dict) -> dict:
    output = {}
    for name, value in stats.items():
        if isinstance(value, torch.Tensor):
            value = value.cpu().numpy()
        if isinstance(value, np.ndarray):
            value = value.tolist()
        output[name] = value
    return output


def _normalize_min_max(values: torch.Tensor, stats: dict, normalized_dims: int) -> torch.Tensor:
    """Normalize arm joints to [-1, 1] while leaving remaining dimensions unchanged."""
    values = values.to(torch.float32).clone()
    if normalized_dims <= 0:
        return values

    low = torch.as_tensor(stats["min"], dtype=values.dtype, device=values.device)[:normalized_dims]
    high = torch.as_tensor(stats["max"], dtype=values.dtype, device=values.device)[:normalized_dims]
    scale = high - low
    valid = scale != 0

    normalized = torch.zeros_like(values[..., :normalized_dims])
    normalized[..., valid] = 2 * (values[..., :normalized_dims][..., valid] - low[valid]) / scale[valid] - 1
    values[..., :normalized_dims] = normalized
    return values


def _scale_vector_stats(stats: dict, scale: torch.Tensor) -> dict:
    """Scale vector-valued statistics while leaving counts and scalar metadata unchanged."""
    output = deepcopy(stats)
    vector_keys = {"min", "max", "mean", "std", "q01", "q10", "q50", "q90", "q99"}
    scale_array = scale.cpu().numpy()
    for key in vector_keys:
        if key not in output:
            continue
        value = np.asarray(output[key])
        if value.shape == scale_array.shape:
            output[key] = (value * scale_array).tolist()
    return output


def _resolve_feature_indices(indices, source_dim, name):
    """Explicit feature selection; never confuse source and policy dimensions."""
    if indices is None:
        return list(range(source_dim))
    indices = list(indices)
    if (not indices or any(isinstance(i, bool) or not isinstance(i, int)
                           or i < 0 or i >= source_dim for i in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError(f"{name} must contain unique integer indices in [0,{source_dim})")
    return indices


def _select_feature_stats(stats, indices, source_dim):
    output = deepcopy(stats)
    for key in ("min", "max", "mean", "std", "q01", "q10", "q50", "q90", "q99"):
        if key in output:
            value = np.asarray(output[key])
            if value.shape != (source_dim,):
                raise ValueError(f"Invalid {key} statistics shape: {value.shape}; expected {(source_dim,)}")
            output[key] = value[indices].tolist()
    return output


def _feature_stats(values: np.ndarray) -> dict:
    """Compute the LeRobot vector statistics used by this adapter."""
    values = np.asarray(values, dtype=np.float64)
    return {
        "min": np.min(values, axis=0).tolist(),
        "max": np.max(values, axis=0).tolist(),
        "mean": np.mean(values, axis=0).tolist(),
        "std": np.std(values, axis=0).tolist(),
        "count": [int(values.shape[0])],
        "q01": np.quantile(values, 0.01, axis=0).tolist(),
        "q10": np.quantile(values, 0.10, axis=0).tolist(),
        "q50": np.quantile(values, 0.50, axis=0).tolist(),
        "q90": np.quantile(values, 0.90, axis=0).tolist(),
        "q99": np.quantile(values, 0.99, axis=0).tolist(),
    }


def _compute_split_statistics(
    dataset_root: Path,
    episode_ids: set[int],
    feature_keys: tuple[str, ...],
) -> dict[str, dict]:
    """Compute exact statistics from only the selected training episodes."""
    feature_keys = tuple(dict.fromkeys(feature_keys))
    values = {key: [] for key in feature_keys}
    parquet_paths = sorted((dataset_root / "data").glob("chunk-*/*.parquet"))
    if not parquet_paths:
        raise FileNotFoundError(f"No parquet data found under {dataset_root / 'data'}")

    for parquet_path in parquet_paths:
        frame = pd.read_parquet(parquet_path, columns=["episode_index", *feature_keys])
        frame = frame[frame["episode_index"].isin(episode_ids)]
        for key in feature_keys:
            if len(frame):
                values[key].append(np.stack(frame[key].to_numpy()).astype(np.float64))

    missing = [key for key, chunks in values.items() if not chunks]
    if missing:
        raise ValueError(f"No training values found for features: {missing}")
    return {key: _feature_stats(np.concatenate(chunks, axis=0)) for key, chunks in values.items()}


def _episode_task(episode: dict) -> str:
    tasks = episode.get("tasks", [])
    if isinstance(tasks, str):
        return tasks
    return " | ".join(str(task) for task in tasks)


def _stratified_episode_split(metadata, eval_ratio: float, seed: int, eval_excluded_episode_ids=None) -> tuple[list[int], list[int], dict]:
    """Deterministically shuffle and split episodes while preserving task balance."""
    if not 0.0 < eval_ratio < 1.0:
        raise ValueError(f"eval_ratio must be between 0 and 1, got {eval_ratio}")

    groups: dict[str, list[int]] = {}
    for episode in metadata.episodes:
        groups.setdefault(_episode_task(episode), []).append(int(episode["episode_index"]))

    excluded = set(eval_excluded_episode_ids or [])
    known = {eid for ids in groups.values() for eid in ids}
    if not excluded <= known:
        raise ValueError("Eval exclusions contain unknown episodes")
    rng = np.random.default_rng(seed)
    target_eval = int(round(len(metadata.episodes) * eval_ratio))
    eval_counts = {}
    fractions = []
    for task, episode_ids in groups.items():
        raw_count = len(episode_ids) * eval_ratio
        count = min(int(np.floor(raw_count)), max(0, len(episode_ids) - 1))
        if len(episode_ids) >= 2:
            count = max(1, count)
        eval_counts[task] = count
        fractions.append((raw_count - np.floor(raw_count), float(rng.random()), task))

    remaining = target_eval - sum(eval_counts.values())
    for _fraction, _tie_breaker, task in sorted(fractions, reverse=True):
        if remaining <= 0:
            break
        if eval_counts[task] < len(groups[task]) - 1:
            eval_counts[task] += 1
            remaining -= 1
    if remaining != 0:
        raise ValueError(f"Unable to allocate requested eval episodes; remaining={remaining}")

    train_ids, eval_ids = [], []
    task_counts = {}
    for task in sorted(groups):
        episode_ids = np.asarray(groups[task], dtype=np.int64)
        rng.shuffle(episode_ids)
        eval_count = eval_counts[task]
        candidates = [int(eid) for eid in episode_ids if int(eid) not in excluded]
        if len(candidates) < eval_count:
            raise ValueError(f"Not enough SARM-unseen eval candidates for task {task}")
        chosen = set(candidates[:eval_count])
        eval_ids.extend(candidates[:eval_count])
        train_ids.extend(int(eid) for eid in episode_ids if int(eid) not in chosen)
        task_counts[task] = {
            "total": int(len(episode_ids)),
            "train": int(len(episode_ids) - eval_count),
            "eval": int(eval_count),
        }
    rng.shuffle(train_ids)
    rng.shuffle(eval_ids)

    manifest = {
        "seed": int(seed),
        "eval_ratio": float(eval_ratio),
        "split_unit": "episode",
        "strategy": "task_stratified_shuffle",
        "train_episode_count": len(train_ids),
        "eval_episode_count": len(eval_ids),
        "train_episode_ids": train_ids,
        "eval_episode_ids": eval_ids,
        "task_counts": task_counts,
    }
    if excluded:
        manifest["eval_excluded_episode_ids"] = sorted(excluded)
    return train_ids, eval_ids, manifest


VIDEO_SAMPLING_PROFILES = {
    "h0_dense": [0, 1, 2, 3],
    "h2_uniform_sparse": [0, 6, 12, 18],
    "h1_endpoint_pair": [0, 1, 18, 19],
}


def resolve_video_offsets(data_cfg, num_frames, tubelet_size=2):
    profile = data_cfg.get("video_sampling_profile", "h0_dense")
    if profile not in VIDEO_SAMPLING_PROFILES:
        raise ValueError(f"Unknown video_sampling_profile: {profile}")
    offsets = list(data_cfg.get("video_sampling_profiles", VIDEO_SAMPLING_PROFILES)[profile])
    if any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in offsets):
        raise ValueError("Video offsets must be non-negative integers")
    if len(offsets) != num_frames or len(offsets) % tubelet_size or any(a >= b for a, b in zip(offsets, offsets[1:])):
        raise ValueError("Video offsets must be strictly increasing, match num_frames and contain complete tubelets")
    if offsets != VIDEO_SAMPLING_PROFILES[profile]:
        raise ValueError(f"Profile {profile} must use its documented offsets {VIDEO_SAMPLING_PROFILES[profile]}")
    return offsets


def final_pose_hold_validity(anchor, last_frame, offsets, raw_is_pad, hold_config, eligible, supervise):
    overflow = np.maximum(0, int(anchor) + np.asarray(offsets) - int(last_frame))
    valid = (~np.asarray(raw_is_pad, dtype=bool)) & (overflow == 0)
    if bool(hold_config.get("enabled", False)) and eligible and supervise:
        valid |= (overflow > 0) & (overflow <= int(hold_config.get("max_extension_frames", 14)))
    return valid


class SARMStageLabels:
    """Per-frame labels and optional dense action-window voting; no label is a policy input."""
    def __init__(self, progress_path, num_classes=3):
        if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 2:
            raise ValueError("SARM num_classes must be an integer >= 2")
        self.num_classes = num_classes
        frame = pd.read_parquet(progress_path, columns=["index", "episode_index", "frame_index", "stage_dense"])
        if frame["index"].duplicated().any() or frame.duplicated(["episode_index", "frame_index"]).any():
            raise ValueError("Duplicate SARM stage identities")
        stages = frame["stage_dense"].to_numpy()
        if not np.isfinite(stages).all() or not np.isin(stages, np.arange(num_classes)).all():
            raise ValueError(f"SARM stage_dense labels must be finite integers in [0,{num_classes})")
        self.rows = frame.set_index("index")
        self.episodes = {
            int(eid): rows.sort_values("frame_index")[["index", "frame_index", "stage_dense"]].to_numpy(dtype=np.int64)
            for eid, rows in frame.groupby("episode_index")
        }
        ordered = frame.sort_values(["episode_index", "frame_index"])
        self.final_stages = {int(k): int(v) for k, v in ordered.groupby("episode_index")["stage_dense"].last().items()}
        self.final_frames = {int(k): int(v) for k, v in ordered.groupby("episode_index")["frame_index"].last().items()}

    def lookup(self, global_index, episode_index, frame_index):
        row = self.rows.loc[global_index]
        if int(row.episode_index) != episode_index or int(row.frame_index) != frame_index:
            raise ValueError("SARM stage identity mismatch")
        return int(row.stage_dense)


    def validate_episode(self, episode_index, global_start, global_stop):
        """Fail before training if a selected episode has missing/misaligned labels."""
        rows = self.episodes.get(int(episode_index))
        length = int(global_stop) - int(global_start)
        if (rows is None or len(rows) != length
                or not np.array_equal(rows[:, 1], np.arange(length))
                or not np.array_equal(rows[:, 0], np.arange(global_start, global_stop))):
            raise ValueError(f"Action-window SARM labels require full aligned coverage of episode {episode_index}")

    def action_window(self, global_index, episode_index, frame_index, start_offset, end_offset, last_frame,
                      padding="exclude"):
        """Vote on the dense action span; optionally repeat the terminal phase for padding.

        Missing real labels always raise. Only indices beyond the real episode
        tail may be repeated. Earliest occurrence among tied winners breaks ties.
        """
        if padding not in ("exclude", "repeat_last"):
            raise ValueError(f"Unknown sarm_stage_padding: {padding}")
        if start_offset < 0 or end_offset < start_offset:
            raise ValueError("Invalid action-window offsets")
        current = self.lookup(global_index, episode_index, frame_index)
        requested = np.arange(int(frame_index) + int(start_offset), int(frame_index) + int(end_offset) + 1)
        is_pad = requested > int(last_frame)
        frames = np.minimum(requested, int(last_frame)) if padding == "repeat_last" else requested[~is_pad]
        result = {"stage_dense_current": current, "stage_dense": -100,
                  "stage_window_distribution": np.zeros(self.num_classes, dtype=np.float32),
                  "stage_window_purity": 0.0, "stage_window_valid_frames": int((~is_pad).sum()),
                  "stage_window_padded_frames": int(is_pad.sum()) if padding == "repeat_last" else 0,
                  "stage_window_vote_frames": len(frames)}
        if not len(frames):
            return result
        rows = self.episodes[int(episode_index)]
        positions = np.searchsorted(rows[:, 1], frames)
        if (np.any(positions >= len(rows)) or not np.array_equal(rows[positions, 1], frames)
                or not np.array_equal(rows[positions, 0], int(global_index) + frames - int(frame_index))):
            raise ValueError(f"Missing or misaligned SARM labels in episode {episode_index}, frames {frames[0]}..{frames[-1]}")
        stages = rows[positions, 2]
        counts = np.bincount(stages, minlength=self.num_classes)
        label = int(stages[np.flatnonzero(counts[stages] == counts.max())[0]])
        result.update(stage_dense=label, stage_window_distribution=(counts / len(stages)).astype(np.float32),
                      stage_window_purity=float(counts.max() / len(stages)))
        return result


def _success_labels(path):
    if not path:
        return {}
    path = Path(path)
    if path.suffix == ".parquet":
        records = pd.read_parquet(path, columns=["episode_index", "success"]).to_dict("records")
    else:
        records = json.loads(path.read_text())
        if isinstance(records, dict):
            records = [{"episode_index": key, "success": value} for key, value in records.items()]
    result = {}
    for record in records:
        value = record["success"]
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError("Episode success annotations must be booleans")
        key = int(record["episode_index"])
        if key in result:
            raise ValueError("Duplicate success annotation")
        result[key] = bool(value)
    return result


def _source_rgb_uint8(video):
    if video.ndim != 4 or video.shape[1] != 3:
        raise ValueError("Expected source RGB [T,3,H,W]")
    if video.dtype != torch.uint8:
        if not torch.isfinite(video).all() or video.min() < 0 or video.max() > 1.0 + 1e-6:
            raise ValueError("Decoded floating-point source RGB must be finite in [0,1]")
        video = (video.float() * 255.0).clamp(0, 255).round().to(torch.uint8)
    return video.permute(0, 2, 3, 1).cpu().numpy()


def _current_qwen_image(frame, image_size, geometry_policy="square_warp"):
    raw = _source_rgb_uint8(frame.unsqueeze(0))[0]
    return Image.fromarray(rgb_geometry(raw, image_size, geometry_policy))


def _video_to_uint8_thwc(video, output_size, geometry_policy="crop"):
    raw = _source_rgb_uint8(video)
    return np.stack([rgb_geometry(frame, output_size, geometry_policy) for frame in raw])


def _build_delta_timestamps(
    fps: int,
    image_keys: list[str],
    state_key: str,
    action_key: str,
    video_horizon: int,
    action_horizon: int,
    action_start_offset: int = 0,
    action_stride: int = DEFAULT_ACTION_STRIDE,
    video_offsets: list[int] | None = None,
) -> dict[str, list[float]]:
    if action_stride <= 0:
        raise ValueError(f"action_stride must be positive, got {action_stride}")
    timestamps = {key: [step / fps for step in (range(video_horizon) if video_offsets is None else video_offsets)] for key in image_keys}
    action_steps = [action_start_offset + index * action_stride for index in range(action_horizon)]
    if state_key == action_key:
        if action_start_offset != 1:
            raise ValueError(
                "A shared state/action feature currently supports only next-observation "
                f"targets with action_start_offset=1, got {action_start_offset}"
            )
        # LeRobot's delta_timestamps is a dict keyed by the resolved feature
        # name.  A shared state/target source must therefore be requested once
        # with the union of offsets, then sliced in __getitem__.
        shared_steps = sorted(set([0, *action_steps]))
        timestamps[state_key] = [step / fps for step in shared_steps]
    else:
        timestamps[state_key] = [0.0]
        timestamps[action_key] = [step / fps for step in action_steps]
    return timestamps


def _load_policy_keep_ranges(
    keep_ranges_path: str | Path | None,
    metadata: LeRobotDatasetMetadata,
) -> tuple[dict[int, list[tuple[int, int]]] | None, dict | None]:
    """Load valid local-frame ranges used to construct policy samples.

    Ranges are half-open ``[start, end)`` intervals.  They are deliberately
    independent of SARM progress/weights: this sidecar removes sample anchors,
    whereas SARM only changes the action-loss weight of retained samples.
    """
    if keep_ranges_path is None:
        return None, None

    path = Path(keep_ranges_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Policy keep-ranges file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if payload.get("range_semantics") != "half_open":
        raise ValueError(f"Policy keep ranges must use half_open semantics: {path}")

    configured_root = payload.get("dataset_root")
    if configured_root is not None and Path(configured_root).expanduser().resolve() != Path(metadata.root).resolve():
        raise ValueError(
            "Policy keep-ranges dataset mismatch: "
            f"file targets {configured_root}, loader opened {metadata.root}"
        )

    episode_entries = payload.get("episodes")
    if not isinstance(episode_entries, dict):
        raise ValueError(f"Policy keep-ranges file has no episodes mapping: {path}")

    resolved = {}
    kept_frames = 0
    for fallback_episode_index, episode in enumerate(metadata.episodes):
        episode_index = int(episode.get("episode_index", fallback_episode_index))
        episode_length = int(episode["dataset_to_index"]) - int(episode["dataset_from_index"])
        entry = episode_entries.get(str(episode_index))
        if entry is None:
            raise KeyError(f"Episode {episode_index} is missing from policy keep-ranges file {path}")
        configured_length = int(entry.get("episode_length", episode_length))
        if configured_length != episode_length:
            raise ValueError(
                f"Episode {episode_index} length mismatch in {path}: "
                f"expected {episode_length}, got {configured_length}"
            )

        ranges = []
        previous_end = 0
        for raw_range in entry.get("keep_ranges", []):
            if not isinstance(raw_range, list) or len(raw_range) != 2:
                raise ValueError(f"Invalid keep range for episode {episode_index}: {raw_range!r}")
            start, end = (int(raw_range[0]), int(raw_range[1]))
            if start < previous_end or start < 0 or end <= start or end > episode_length:
                raise ValueError(
                    f"Invalid or overlapping keep range for episode {episode_index}: [{start}, {end})"
                )
            ranges.append((start, end))
            kept_frames += end - start
            previous_end = end
        resolved[episode_index] = ranges

    statistics = {
        "path": str(path),
        "range_semantics": "half_open",
        "episode_count": len(resolved),
        "kept_source_frame_count": kept_frames,
        "excluded_source_frame_count": int(metadata.total_frames) - kept_frames,
    }
    return resolved, statistics


def _validate_hold_action_semantics(data_cfg):
    if data_cfg.get("final_pose_hold", {}).get("enabled", False):
        if data_cfg.get("action_type") != "absolute_j6_rot6d" or data_cfg.get("action_key") != "observation.ee_state":
            raise ValueError("final_pose_hold is supported only for absolute_j6_rot6d targets from observation.ee_state")


def _resolve_padding_policy(data_cfg: dict) -> tuple[bool, bool]:
    """Resolve endpoint sampling while preserving legacy boolean options."""

    if "final_pose_hold" in data_cfg:
        if data_cfg.get("treat_action_padding_as_valid", False):
            if data_cfg["final_pose_hold"].get("enabled", False):
                raise ValueError("Action padding conflicts with bounded final_pose_hold")
        else:
            return False, False  # Preserve the historical bounded-hold policy.
    strategy = data_cfg.get("padding_strategy", None)
    require_full_horizon = bool(data_cfg.get("require_full_horizon", True))
    treat_action_padding_as_valid = bool(data_cfg.get("treat_action_padding_as_valid", False))
    if strategy is None:
        return require_full_horizon, treat_action_padding_as_valid
    if str(strategy).lower() != "first_last":
        raise ValueError(f"Unsupported padding_strategy: {strategy!r}; expected 'first_last'")
    if "require_full_horizon" in data_cfg and require_full_horizon:
        raise ValueError("padding_strategy='first_last' requires require_full_horizon=false")
    if "treat_action_padding_as_valid" in data_cfg and not treat_action_padding_as_valid:
        raise ValueError("padding_strategy='first_last' requires treat_action_padding_as_valid=true")
    return False, True


class RABCProgressWeights:
    """Compute fixed per-frame RA-BC weights from a SARM progress sidecar."""

    def __init__(
        self,
        progress_path: str | Path,
        *,
        head_mode: str,
        chunk_size: int,
        kappa: float | str,
        statistics_episode_ids: set[int],
        epsilon: float = 1e-6,
        fallback_weight: float = 1.0,
        require_finite_progress: bool = False,
        tail_padding: dict | None = None,
    ) -> None:
        self.progress_path = Path(progress_path).expanduser().resolve()
        self.progress_column = f"progress_{head_mode}"
        self.chunk_size = int(chunk_size)
        self.auto_kappa = kappa == 'auto'
        self.kappa = 0.0 if self.auto_kappa else float(kappa)
        if not np.isfinite(self.kappa) or self.kappa < 0:
            raise ValueError('RA-BC kappa must be finite and nonnegative, or auto')
        self.epsilon = float(epsilon)
        self.fallback_weight = float(fallback_weight)
        if self.chunk_size <= 0:
            raise ValueError(f"RA-BC chunk_size must be positive, got {self.chunk_size}")
        if not self.progress_path.is_file():
            raise FileNotFoundError(f"SARM progress file not found: {self.progress_path}")

        frame = pd.read_parquet(
            self.progress_path,
            columns=["index", "episode_index", "frame_index", self.progress_column],
        ).sort_values("index")
        if frame["index"].duplicated().any():
            raise ValueError(f"Duplicate global indices in SARM progress file: {self.progress_path}")
        indices = frame["index"].to_numpy(dtype=np.int64)
        if not np.array_equal(indices, np.arange(len(frame), dtype=np.int64)):
            raise ValueError("SARM progress indices must be contiguous and start at zero")

        progress = frame[self.progress_column].to_numpy(dtype=np.float64)
        if require_finite_progress and (not np.isfinite(progress).all() or ((progress < 0) | (progress > 1)).any()):
            raise ValueError("RA-BC requires complete finite progress in [0, 1]")
        episodes = frame["episode_index"].to_numpy(dtype=np.int64)
        self.tail_padding = resolve_tail_padding(tail_padding, self.chunk_size)
        self.tail_episode_audit = []
        if self.tail_padding is not None:
            progress, future_progress, self.tail_episode_audit = boundary_tail_progress(
                frame, self.progress_column, self.tail_padding)
            deltas = future_progress - progress
        else:
            deltas = np.full(len(frame), np.nan, dtype=np.float64)
            future_progress = np.full(len(frame), np.nan, dtype=np.float64)
            for _episode_id, locations in frame.groupby("episode_index", sort=False).indices.items():
                locations = np.asarray(locations, dtype=np.int64)
                future = np.minimum(np.arange(len(locations)) + self.chunk_size, len(locations) - 1)
                future_progress[locations] = progress[locations[future]]
                deltas[locations] = future_progress[locations] - progress[locations]
        self.progress = progress
        self.future_progress = future_progress

        self.episode_indices = episodes
        self.frame_indices = frame["frame_index"].to_numpy(dtype=np.int64)
        self._deltas64 = deltas
        self.deltas = deltas.astype(np.float32)
        self._statistics_episode_ids = set(statistics_episode_ids)
        self.fit_statistics()

    def fit_statistics(self, indices=None):
        """Use only retained train anchors when explicitly requested by the recipe.

        Missing progress stays NaN and receives fallback_weight; it is never
        treated as a zero delta or included in mean/std estimation.
        """
        deltas = self._deltas64
        statistics_mask = np.isin(self.episode_indices, list(self._statistics_episode_ids))
        scope = "train_episodes"
        if indices is not None:
            indices = np.asarray(indices)
            if (indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer)
                    or not len(indices) or len(np.unique(indices)) != len(indices)
                    or (indices < 0).any() or (indices >= len(deltas)).any()):
                raise ValueError("Invalid RA-BC statistics indices")
            if not statistics_mask[indices].all():
                raise ValueError("RA-BC statistics must not include evaluation episodes")
            statistics_mask[:] = False
            statistics_mask[indices] = True
            scope = "retained_train_anchors"
        valid_statistics = deltas[statistics_mask & np.isfinite(deltas)]
        if not len(valid_statistics):
            raise ValueError("No valid train-split progress deltas are available for RA-BC")
        self.delta_mean = max(float(valid_statistics.mean()), 0.0)
        self.delta_std = max(float(valid_statistics.std()), self.epsilon)
        if self.auto_kappa:
            self.kappa = self.delta_mean

        lower_bound = self.delta_mean - 2 * self.delta_std
        soft_weights = np.clip(
            (deltas - lower_bound) / (4 * self.delta_std + self.epsilon),
            0.0,
            1.0,
        )
        weights = np.zeros(len(deltas), dtype=np.float32)
        weights[deltas > self.kappa] = 1.0
        moderate = (deltas >= 0) & (deltas <= self.kappa)
        weights[moderate] = soft_weights[moderate]
        weights[~np.isfinite(deltas)] = self.fallback_weight

        self.weights = weights
        train_weights = weights[statistics_mask]
        self.statistics = {
            "type": "rabc",
            "progress_path": str(self.progress_path),
            "progress_column": self.progress_column,
            "chunk_size": self.chunk_size,
            "kappa": self.kappa,
            "delta_mean": self.delta_mean,
            "delta_std": self.delta_std,
            "delta_variance": float(valid_statistics.var()),
            "statistics_scope": scope,
            "statistics_sample_count": int(statistics_mask.sum()),
            "finite_progress_sample_count": len(valid_statistics),
            "fallback_sample_count": int((statistics_mask & ~np.isfinite(deltas)).sum()),
            "fallback_weight": self.fallback_weight,
            "statistics_indices_sha256": hashlib.sha256(
                np.flatnonzero(statistics_mask).astype('<i8').tobytes()).hexdigest(),
            "progress_sha256": hashlib.sha256(self.progress_path.read_bytes()).hexdigest(),
            "train_zero_weight_fraction": float(np.mean(train_weights == 0)),
            "train_full_weight_fraction": float(np.mean(train_weights == 1)),
            "train_soft_weight_fraction": float(np.mean((train_weights > 0) & (train_weights < 1))),
        }
        if self.auto_kappa:
            self.statistics['kappa_mode'] = 'retained_statistics_delta_mean'
        if self.tail_padding is not None:
            self.statistics['tail_padding'] = deepcopy(self.tail_padding)

    def lookup(self, global_index: int, episode_index: int, frame_index: int) -> tuple[float, float]:
        if not 0 <= global_index < len(self.weights):
            raise IndexError(f"Global index {global_index} is outside SARM progress file")
        if self.episode_indices[global_index] != episode_index or self.frame_indices[global_index] != frame_index:
            raise ValueError(
                "SARM progress identity mismatch at global index "
                f"{global_index}: expected episode/frame "
                f"{self.episode_indices[global_index]}/{self.frame_indices[global_index]}, "
                f"got {episode_index}/{frame_index}"
            )
        return float(self.weights[global_index]), float(self.deltas[global_index])



def _refit_rabc_on_retained_anchors(weights, config, indices):
    if weights is None:
        return
    scope = config.get("statistics_scope", "train_episodes")
    if scope == "retained_train_anchors":
        weights.fit_statistics(indices)
    elif scope != "train_episodes":
        raise ValueError(f"Unknown RA-BC statistics scope: {scope}")


def _tail_padding_for_loader(weighting, data, final_offset):
    config = weighting.get('tail_padding')
    if resolve_tail_padding(config, final_offset) is not None:
        full, valid = _resolve_padding_policy(data)
        if full or not valid:
            raise ValueError('RA-BC tail_padding requires require_full_horizon=false and '
                             'treat_action_padding_as_valid=true')
    return config


class VLAJEPALeRobotDataset(Dataset):
    """Adapt a LeRobot v3 dataset to the example dictionaries consumed by StarVLA."""

    def __init__(
        self,
        dataset: LeRobotDataset,
        metadata: LeRobotDatasetMetadata,
        image_keys: list[str],
        state_key: str,
        action_key: str,
        image_size: int,
        video_size: int,
        normalized_arm_dims: int,
        required_future_steps: int,
        require_full_horizon: bool,
        expected_action_dim: int | None = None,
        expected_state_dim: int | None = None,
        normalized_action_dims: int | None = None,
        normalized_state_dims: int | None = None,
        position_dims: int = 0,
        position_scale: float = 1.0,
        included_episode_ids: set[int] | None = None,
        action_stats: dict | None = None,
        state_stats: dict | None = None,
        action_horizon: int = 1,
        action_start_offset: int = 0,
        action_stride: int = DEFAULT_ACTION_STRIDE,
        treat_action_padding_as_valid: bool = False,
        rabc_weights: RABCProgressWeights | None = None,
        policy_keep_ranges: dict[int, list[tuple[int, int]]] | None = None,
        policy_keep_ranges_statistics: dict | None = None,
        video_offsets: list[int] | None = None,
        video_geometry_policy: str = "crop",
        image_geometry_policy: str = "square_warp",
        final_pose_hold: dict | None = None,
        stage_labels: SARMStageLabels | None = None,
        sarm_stage_target: str = "current_frame",
        sarm_stage_padding: str = "exclude",
        action_indices: list[int] | None = None,
        state_indices: list[int] | None = None,
        expected_feature_names: list[str] | None = None,
        source_joint_unit: str | None = None,
        joint_jump_filter: dict | None = None,
    ) -> None:
        self.dataset = dataset
        self.metadata = metadata
        self.video_offsets = video_offsets
        self.video_geometry_policy = video_geometry_policy
        self.image_geometry_policy = image_geometry_policy
        self.final_pose_hold = dict(final_pose_hold or {})
        if treat_action_padding_as_valid and self.final_pose_hold.get("enabled", False):
            raise ValueError("Unbounded action padding conflicts with bounded final_pose_hold; choose one policy")
        self.stage_labels = stage_labels
        self.sarm_stage_target = sarm_stage_target
        self.sarm_stage_padding = sarm_stage_padding
        if sarm_stage_padding not in ("exclude", "repeat_last"):
            raise ValueError(f"Unknown sarm_stage_padding: {sarm_stage_padding}")
        if sarm_stage_target not in ("current_frame", "action_window_majority"):
            raise ValueError(f"Unknown sarm_stage_target: {sarm_stage_target}")
        if sarm_stage_target == "action_window_majority" and self.final_pose_hold.get("enabled", False):
            raise ValueError("Action-window stage padding is separate from synthetic final_pose_hold, which is unsupported here")
        if self.final_pose_hold.get("enabled", False):
            for key, expected in (("value_policy", "repeat_last"), ("tubelet_validity", "all_frames_within_extension")):
                if self.final_pose_hold.get(key, expected) != expected:
                    raise ValueError(f"Unsupported final_pose_hold {key}")
            if int(self.final_pose_hold.get("max_extension_frames", 14)) != 14:
                raise ValueError("This absolute-pose migration requires a bounded 14-frame hold")
            if not self.final_pose_hold.get("require_success", True) or int(self.final_pose_hold.get("required_sarm_stage", 2)) != 2:
                raise ValueError("Final pose hold requires explicit success and terminal SARM stage 2")
            if not self.final_pose_hold.get("preserve_raw_masks", True):
                raise ValueError("Raw padding masks must be preserved")
        successes = _success_labels(self.final_pose_hold.get("success_path"))
        self.episode_last_frames = {}
        self.hold_eligible = {}
        unknown = 0
        for fallback, episode in enumerate(metadata.episodes):
            eid = int(episode.get("episode_index", fallback))
            self.episode_last_frames[eid] = int(episode["dataset_to_index"]) - int(episode["dataset_from_index"]) - 1
            success = successes.get(eid, episode.get("success", episode.get("task_success")))
            if not isinstance(success, (bool, np.bool_)):
                success = None
                if included_episode_ids is None or eid in included_episode_ids:
                    unknown += 1
            final_stage = stage_labels.final_stages.get(eid) if stage_labels is not None else None
            final_frame = stage_labels.final_frames.get(eid) if stage_labels is not None else None
            self.hold_eligible[eid] = bool(success) and final_stage == 2 and final_frame == self.episode_last_frames[eid]
        self.final_pose_hold_statistics = {
            "unknown_success_episode_count": unknown,
            "hold_eligible_count": sum(value for eid, value in self.hold_eligible.items() if included_episode_ids is None or eid in included_episode_ids),
        }

        self.image_keys = image_keys
        self.state_key = state_key
        self.action_key = action_key
        self.action_horizon = int(action_horizon)
        self.action_start_offset = int(action_start_offset)
        self.action_stride = int(action_stride)
        if self.action_start_offset < 0 or self.action_horizon < 1:
            raise ValueError("Action offsets must be non-negative and the horizon positive")
        if video_offsets is not None and (len(video_offsets) != 4 or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in video_offsets) or any(a >= b for a, b in zip(video_offsets, video_offsets[1:]))):
            raise ValueError("Video offsets must be four strictly increasing non-negative integers")
        if self.action_stride <= 0:
            raise ValueError(f"action_stride must be positive, got {self.action_stride}")
        self.action_offsets = [
            self.action_start_offset + index * self.action_stride
            for index in range(self.action_horizon)
        ]
        self.temporal_sampling = {
            "fps": float(metadata.fps), "video_offsets": video_offsets,
            "action_offsets": self.action_offsets,
            "sarm_stage_target": self.sarm_stage_target,
            "sarm_stage_padding": self.sarm_stage_padding,
            "video_span_frames": None if video_offsets is None else video_offsets[-1] - video_offsets[0],
            "action_span_frames": self.action_offsets[-1] - self.action_offsets[0],
        }
        self.shared_state_action_source = state_key == action_key
        self.treat_action_padding_as_valid = bool(treat_action_padding_as_valid)
        self.rabc_weights = rabc_weights
        self.policy_keep_ranges = policy_keep_ranges
        self.policy_keep_ranges_statistics = policy_keep_ranges_statistics
        self.image_size = image_size
        self.video_size = video_size
        self.normalized_action_dims = (
            normalized_arm_dims if normalized_action_dims is None else normalized_action_dims
        )
        self.normalized_state_dims = (
            normalized_arm_dims if normalized_state_dims is None else normalized_state_dims
        )
        self.included_episode_ids = included_episode_ids
        required_future_steps = max(required_future_steps, self.action_offsets[-1], max(video_offsets or [0]))
        self.indices = self._build_sample_indices(required_future_steps, require_full_horizon)
        self.joint_jump_filter_statistics = None
        threshold_deg = resolve_jump_filter(joint_jump_filter)
        if threshold_deg is not None:
            if not self.shared_state_action_source or action_indices is None:
                raise ValueError('Joint jump filtering requires observation-only actions and explicit action_indices')
            self.indices, self.joint_jump_filter_statistics = filter_dataset_indices(
                metadata, self.indices, state_key, action_indices, source_joint_unit,
                threshold_deg, required_future_steps, included_episode_ids)
        if stage_labels is not None and self.sarm_stage_target == "action_window_majority":
            for fallback, episode in enumerate(metadata.episodes):
                eid = int(episode.get("episode_index", fallback))
                if included_episode_ids is None or eid in included_episode_ids:
                    stage_labels.validate_episode(eid, int(episode["dataset_from_index"]), int(episode["dataset_to_index"]))

        if len(image_keys) != 2:
            raise ValueError(f"Piper VLA-JEPA expects exactly two synchronized cameras, got {image_keys}")

        action_stats = _to_jsonable_stats(metadata.stats[action_key]) if action_stats is None else deepcopy(action_stats)
        state_stats = _to_jsonable_stats(metadata.stats[state_key]) if state_stats is None else deepcopy(state_stats)
        source_action_dim = metadata.features[action_key]["shape"][0]
        source_state_dim = metadata.features[state_key]["shape"][0]
        if expected_feature_names is not None:
            for key in {state_key, action_key}:
                if list(metadata.features[key].get("names") or []) != list(expected_feature_names):
                    raise ValueError(f"Unexpected joint ordering for {key}")
        self.action_indices = _resolve_feature_indices(action_indices, source_action_dim, "action_indices")
        self.state_indices = _resolve_feature_indices(state_indices, source_state_dim, "state_indices")
        action_stats = _select_feature_stats(action_stats, self.action_indices, source_action_dim)
        state_stats = _select_feature_stats(state_stats, self.state_indices, source_state_dim)
        action_dim, state_dim = len(self.action_indices), len(self.state_indices)
        # Explicit selections carry a normalization contract for inference.
        if action_indices is not None:
            action_stats.update(normalization="min_max", feature_indices=self.action_indices,
                                source_dim=source_action_dim)
        if state_indices is not None:
            state_stats.update(normalization="min_max", feature_indices=self.state_indices,
                               source_dim=source_state_dim)
        if expected_action_dim is not None and action_dim != expected_action_dim:
            raise ValueError(f"Expected {expected_action_dim}D action, got {action_dim}D")
        if expected_state_dim is not None and state_dim != expected_state_dim:
            raise ValueError(f"Expected {expected_state_dim}D state, got {state_dim}D")
        if self.normalized_action_dims > action_dim:
            raise ValueError(
                f"normalized_action_dims={self.normalized_action_dims} exceeds action_dim={action_dim}"
            )
        if self.normalized_state_dims > state_dim:
            raise ValueError(
                f"normalized_state_dims={self.normalized_state_dims} exceeds state_dim={state_dim}"
            )

        if source_joint_unit not in (None, "radian", "degree"):
            raise ValueError("source_joint_unit must be radian or degree")
        for key in {state_key, action_key}:
            declared = metadata.features[key].get("unit")
            if declared in ("radian", "degree"):
                if declared == "degree" and source_joint_unit is None:
                    raise ValueError("Degree dataset requires explicit source_joint_unit=degree")
                if source_joint_unit is not None and declared != source_joint_unit:
                    raise ValueError("Dataset joint unit differs from source_joint_unit")
        if source_joint_unit is not None and (position_dims or position_scale != 1.0):
            raise ValueError("Joint unit conversion cannot be combined with Cartesian scaling")
        joint_scale = np.pi / 180.0 if source_joint_unit == "degree" else 1.0
        self.action_scale = torch.full((action_dim,), joint_scale, dtype=torch.float32)
        self.state_scale = torch.full((state_dim,), joint_scale, dtype=torch.float32)
        if source_joint_unit is not None:
            action_stats.update(unit="radian", source_unit=source_joint_unit)
            state_stats.update(unit="radian", source_unit=source_joint_unit)
        if position_dims:
            if position_dims > min(action_dim, state_dim):
                raise ValueError(
                    f"position_dims={position_dims} exceeds state/action dimensions "
                    f"({state_dim}/{action_dim})"
                )
            self.action_scale[:position_dims] = position_scale
            self.state_scale[:position_dims] = position_scale
        self.action_stats = _scale_vector_stats(action_stats, self.action_scale)
        self.state_stats = _scale_vector_stats(state_stats, self.state_scale)

        self.action_stats["mask"] = [index < self.normalized_action_dims for index in range(action_dim)]
        self.state_stats["mask"] = [index < self.normalized_state_dims for index in range(state_dim)]
        self.dataset_statistics = {
            "new_embodiment": {
                "action": self.action_stats,
                "state": self.state_stats,
                "num_trajectories": metadata.total_episodes,
                "num_transitions": len(self.indices),
            }
        }

    def _build_sample_indices(self, required_future_steps: int, require_full_horizon: bool) -> np.ndarray:
        episode_indices = []
        for fallback_episode_index, episode in enumerate(self.metadata.episodes):
            episode_index = int(episode.get("episode_index", fallback_episode_index))
            if self.included_episode_ids is not None and episode_index not in self.included_episode_ids:
                continue
            episode_global_start = int(episode["dataset_from_index"])
            episode_global_stop = int(episode["dataset_to_index"])
            episode_length = episode_global_stop - episode_global_start
            keep_ranges = (
                [(0, episode_length)]
                if self.policy_keep_ranges is None
                else self.policy_keep_ranges[episode_index]
            )
            for keep_start, keep_end in keep_ranges:
                # Padding is valid only at the real episode tail.  Before an
                # excluded interval, require every requested future frame to
                # remain inside the same keep range so invalid frames cannot
                # leak in as action/video targets.
                allow_tail_padding = not require_full_horizon and keep_end == episode_length
                anchor_stop = keep_end if allow_tail_padding else keep_end - required_future_steps
                if anchor_stop > keep_start:
                    episode_indices.append(
                        np.arange(
                            episode_global_start + keep_start,
                            episode_global_start + anchor_stop,
                            dtype=np.int64,
                        )
                    )
        if not episode_indices:
            raise ValueError("No episode is long enough for the configured video/action horizons")
        return np.concatenate(episode_indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict:
        global_index = int(self.indices[index])
        sample = self.dataset[global_index]
        action_pad_key = f"{self.action_key}_is_pad"
        if action_pad_key not in sample:
            action_pad_key = "action_is_pad"
        videos = [_video_to_uint8_thwc(sample[key], self.video_size, self.video_geometry_policy) for key in self.image_keys]
        # Qwen consumes its own current source images; JEPA geometry is independent.
        images = [_current_qwen_image(sample[key][0], self.image_size, self.image_geometry_policy) for key in self.image_keys]

        if self.shared_state_action_source:
            shared = sample[self.state_key]
            shared_pad = sample.get(f"{self.state_key}_is_pad")
            # _build_delta_timestamps requests current state first, followed by
            # sparse future targets, e.g. [0, 1, 4, ..., 19].  LeRobot returns
            # those requested values in order; the tensor is not a dense 0..19
            # sequence and must therefore be split by list position.
            expected_length = 1 + self.action_horizon
            if self.action_start_offset != 1 or len(shared) < expected_length:
                raise ValueError(
                    "Shared state/action source requires action_start_offset=1 and "
                    f"at least {expected_length} temporal values, got {len(shared)}"
                )
            state = shared[0:1, self.state_indices].to(torch.float32) * self.state_scale
            action = shared[1 : 1 + self.action_horizon, self.action_indices].to(torch.float32) * self.action_scale
            if shared_pad is None:
                action_is_pad = torch.zeros(self.action_horizon, dtype=torch.bool)
            else:
                action_is_pad = shared_pad[1 : 1 + self.action_horizon].to(torch.bool)
        else:
            action = sample[self.action_key][..., self.action_indices].to(torch.float32) * self.action_scale
            state = sample[self.state_key][..., self.state_indices].to(torch.float32) * self.state_scale
            action_is_pad = sample[action_pad_key].to(torch.bool)
        action = _normalize_min_max(action, self.action_stats, self.normalized_action_dims)
        state = _normalize_min_max(state, self.state_stats, self.normalized_state_dims)

        output = {
            "action": action.cpu().numpy().astype(np.float32),
            "action_is_pad": action_is_pad.cpu().numpy(),
            "image": images,
            "lang": sample["task"],
            "video": np.stack(videos, axis=0),
            "video_is_pad": np.stack(
                [sample[f"{key}_is_pad"].cpu().numpy() for key in self.image_keys], axis=0
            ),
            "state": state.cpu().numpy().astype(np.float32),
            "episode_index": int(sample["episode_index"]),
            "frame_index": int(sample["frame_index"]),
            "index": int(sample.get("index", global_index)),
        }
        episode, anchor = output["episode_index"], output["frame_index"]
        offsets = self.video_offsets if self.video_offsets is not None else list(range(output["video"].shape[1]))
        eligible = self.hold_eligible.get(episode, False)
        last_frame = self.episode_last_frames[episode]
        output["action_loss_valid"] = final_pose_hold_validity(
            anchor, last_frame, self.action_offsets, output["action_is_pad"], self.final_pose_hold,
            eligible, self.final_pose_hold.get("supervise_action", True),
        )
        if self.treat_action_padding_as_valid:
            # Only true episode-tail padding is a repeat-last action target.
            # Keep internal invalid positions masked and preserve the raw mask.
            tail = anchor + np.asarray(self.action_offsets) > last_frame
            output["action_loss_valid"] |= output["action_is_pad"] & tail
        output["video_frame_valid"] = final_pose_hold_validity(
            anchor, last_frame, offsets, output["video_is_pad"], self.final_pose_hold,
            eligible, self.final_pose_hold.get("supervise_video", True),
        )
        if self.stage_labels is not None:
            if self.sarm_stage_target == "action_window_majority":
                output.update(self.stage_labels.action_window(
                    output["index"], episode, anchor, self.action_offsets[0], self.action_offsets[-1], last_frame,
                    padding=self.sarm_stage_padding))
            else:
                output["stage_dense"] = self.stage_labels.lookup(output["index"], episode, anchor)
        if self.rabc_weights is not None:
            weight, delta = self.rabc_weights.lookup(
                output["index"], output["episode_index"], output["frame_index"]
            )
            output["sarm_weight"] = weight
            output["sarm_progress_delta"] = delta
        return output


class MixtureDataset(Dataset):
    def __init__(self, datasets: list[VLAJEPALeRobotDataset]) -> None:
        self.final_pose_hold_statistics = {
            key: sum(dataset.final_pose_hold_statistics[key] for dataset in datasets)
            for key in ("unknown_success_episode_count", "hold_eligible_count")
        }
        self.temporal_sampling = [dataset.temporal_sampling for dataset in datasets]
        if not datasets:
            raise ValueError("At least one dataset is required")
        self.datasets = datasets
        self.cumulative_sizes = []
        total = 0
        for dataset in datasets:
            total += len(dataset)
            self.cumulative_sizes.append(total)

        if len(datasets) == 1:
            self.dataset_statistics = deepcopy(datasets[0].dataset_statistics)
            self.policy_keep_ranges_statistics = deepcopy(
                datasets[0].policy_keep_ranges_statistics
            )
            self.sample_weighting_statistics = (
                deepcopy(datasets[0].rabc_weights.statistics)
                if datasets[0].rabc_weights is not None
                else None
            )
        else:
            self.dataset_statistics = {}
            self.policy_keep_ranges_statistics = {}
            self.sample_weighting_statistics = {}
            for dataset in datasets:
                key = Path(dataset.metadata.root).name
                self.dataset_statistics[key] = next(iter(dataset.dataset_statistics.values()))
                if dataset.policy_keep_ranges_statistics is not None:
                    self.policy_keep_ranges_statistics[key] = deepcopy(
                        dataset.policy_keep_ranges_statistics
                    )
                if dataset.rabc_weights is not None:
                    self.sample_weighting_statistics[key] = deepcopy(dataset.rabc_weights.statistics)

    def __len__(self) -> int:
        return self.cumulative_sizes[-1]

    def __getitem__(self, index: int) -> dict:
        dataset_index = bisect.bisect_right(self.cumulative_sizes, index)
        previous_size = 0 if dataset_index == 0 else self.cumulative_sizes[dataset_index - 1]
        return self.datasets[dataset_index][index - previous_size]


def collate_fn(batch: list[dict]) -> list[dict]:
    return batch


def get_lerobot_v3_datasets(
    data_cfg: dict,
    action_horizon: int,
    video_horizon: int,
    sample_weighting_cfg: dict | None = None,
) -> MixtureDataset:
    data_root_dir = data_cfg.data_root_dir
    mixture_spec = DATASET_NAMED_MIXTURES[data_cfg.data_mix]
    image_keys = list(data_cfg.img_keys)
    state_key = data_cfg.get("state_key", "observation.state")
    action_key = data_cfg.get("action_key", "action")
    video_backend = data_cfg.get("video_backend", "pyav")
    image_size = int(data_cfg.get("resolution_size", 224))
    video_size = int(data_cfg.get("video_resolution_size", 256))
    normalized_arm_dims = int(data_cfg.get("normalized_arm_dims", 6))
    normalized_action_dims = int(data_cfg.get("normalized_action_dims", normalized_arm_dims))
    normalized_state_dims = int(data_cfg.get("normalized_state_dims", normalized_arm_dims))
    expected_action_dim = int(data_cfg.get("expected_action_dim", 7))
    expected_state_dim = int(data_cfg.get("expected_state_dim", 7))
    position_dims = int(data_cfg.get("position_dims", 0))
    position_scale = float(data_cfg.get("position_scale", 1.0))
    _validate_hold_action_semantics(data_cfg)
    require_full_horizon, treat_action_padding_as_valid = _resolve_padding_policy(data_cfg)
    action_start_offset = int(data_cfg.get("action_start_offset", 0))
    action_stride = int(data_cfg.get("action_stride", DEFAULT_ACTION_STRIDE))
    target_end_offset = action_start_offset + (action_horizon - 1) * action_stride
    video_offsets = resolve_video_offsets(data_cfg, video_horizon)
    required_future_steps = max(video_offsets[-1], target_end_offset)
    stage_path = data_cfg.get("sarm_progress_path", None)
    if stage_path is None and sample_weighting_cfg is not None:
        stage_path = sample_weighting_cfg.get("progress_path", None)
    stage_labels = SARMStageLabels(stage_path, num_classes=int(data_cfg.get("sarm_num_classes", 3))) if stage_path else None
    policy_keep_ranges_path = data_cfg.get("policy_keep_ranges_path", None)

    datasets = []
    seen = set()
    for dataset_name, _weight, _robot_type in mixture_spec:
        if dataset_name in seen:
            continue
        seen.add(dataset_name)
        repo_id = os.path.join(data_root_dir, dataset_name)
        metadata = LeRobotDatasetMetadata(repo_id)
        policy_keep_ranges, policy_keep_ranges_statistics = _load_policy_keep_ranges(
            policy_keep_ranges_path, metadata
        )

        required_features = [*image_keys, state_key, action_key]
        missing = [key for key in required_features if key not in metadata.features]
        if missing:
            raise KeyError(f"Dataset {repo_id} is missing required features: {missing}")

        delta_timestamps = _build_delta_timestamps(
            fps=metadata.fps,
            image_keys=image_keys,
            state_key=state_key,
            action_key=action_key,
            video_horizon=video_horizon,
            video_offsets=video_offsets,
            action_horizon=action_horizon,
            action_start_offset=action_start_offset,
            action_stride=action_stride,
        )
        dataset = LeRobotDataset(repo_id, delta_timestamps=delta_timestamps, video_backend=video_backend)
        rabc_weights = None
        if sample_weighting_cfg is not None and bool(sample_weighting_cfg.get("enabled", True)):
            chunk_size = int(sample_weighting_cfg.get("chunk_size", target_end_offset))
            if chunk_size != target_end_offset:
                raise ValueError(
                    "RA-BC chunk_size must match the final target offset: "
                    f"expected {target_end_offset}, got {chunk_size}"
                )
            rabc_weights = RABCProgressWeights(
                sample_weighting_cfg.get("progress_path"),
                head_mode=str(sample_weighting_cfg.get("head_mode", "dense")),
                chunk_size=chunk_size,
                kappa=sample_weighting_cfg.get("kappa"),
                statistics_episode_ids={int(episode["episode_index"]) for episode in metadata.episodes},
                epsilon=float(sample_weighting_cfg.get("epsilon", 1e-6)),
                fallback_weight=float(sample_weighting_cfg.get("fallback_weight", 1.0)),
                require_finite_progress=bool(sample_weighting_cfg.get("require_finite_progress", False)),
                tail_padding=_tail_padding_for_loader(sample_weighting_cfg, data_cfg, target_end_offset),
            )
        datasets.append(
            VLAJEPALeRobotDataset(
                dataset=dataset,
                metadata=metadata,
                image_keys=image_keys,
                state_key=state_key,
                action_key=action_key,
                action_indices=data_cfg.get("action_indices"),
                state_indices=data_cfg.get("state_indices"),
                expected_feature_names=data_cfg.get("expected_feature_names"),
                source_joint_unit=data_cfg.get("source_joint_unit"),
                joint_jump_filter=data_cfg.get("joint_jump_filter"),
                image_size=image_size,
                video_size=video_size,
                video_offsets=video_offsets,
                video_geometry_policy=data_cfg.get("video_geometry_policy", "crop"),
                image_geometry_policy=data_cfg.get("image_geometry_policy", "square_warp"),
                final_pose_hold=data_cfg.get("final_pose_hold", None),
                stage_labels=stage_labels,
                sarm_stage_target=data_cfg.get("sarm_stage_target", "current_frame"),
                sarm_stage_padding=data_cfg.get("sarm_stage_padding", "exclude"),
                normalized_arm_dims=normalized_arm_dims,
                required_future_steps=required_future_steps,
                require_full_horizon=require_full_horizon,
                expected_action_dim=expected_action_dim,
                expected_state_dim=expected_state_dim,
                normalized_action_dims=normalized_action_dims,
                normalized_state_dims=normalized_state_dims,
                position_dims=position_dims,
                position_scale=position_scale,
                action_horizon=action_horizon,
                action_start_offset=action_start_offset,
                action_stride=action_stride,
                treat_action_padding_as_valid=treat_action_padding_as_valid,
                rabc_weights=rabc_weights,
                policy_keep_ranges=policy_keep_ranges,
                policy_keep_ranges_statistics=policy_keep_ranges_statistics,
            )
        )
        _refit_rabc_on_retained_anchors(rabc_weights, sample_weighting_cfg, datasets[-1].indices)

    return MixtureDataset(datasets)


def get_lerobot_v3_train_eval_datasets(
    data_cfg: dict,
    action_horizon: int,
    video_horizon: int,
    eval_ratio: float,
    split_seed: int,
    sample_weighting_cfg: dict | None = None,
) -> tuple[MixtureDataset, MixtureDataset, dict]:
    """Build task-stratified train/eval datasets sharing train-only normalization stats."""
    data_root_dir = data_cfg.data_root_dir
    mixture_spec = DATASET_NAMED_MIXTURES[data_cfg.data_mix]
    image_keys = list(data_cfg.img_keys)
    state_key = data_cfg.get("state_key", "observation.state")
    action_key = data_cfg.get("action_key", "action")
    video_backend = data_cfg.get("video_backend", "pyav")
    image_size = int(data_cfg.get("resolution_size", 224))
    video_size = int(data_cfg.get("video_resolution_size", 256))
    normalized_arm_dims = int(data_cfg.get("normalized_arm_dims", 6))
    normalized_action_dims = int(data_cfg.get("normalized_action_dims", normalized_arm_dims))
    normalized_state_dims = int(data_cfg.get("normalized_state_dims", normalized_arm_dims))
    expected_action_dim = int(data_cfg.get("expected_action_dim", 7))
    expected_state_dim = int(data_cfg.get("expected_state_dim", 7))
    position_dims = int(data_cfg.get("position_dims", 0))
    position_scale = float(data_cfg.get("position_scale", 1.0))
    _validate_hold_action_semantics(data_cfg)
    require_full_horizon, treat_action_padding_as_valid = _resolve_padding_policy(data_cfg)
    action_start_offset = int(data_cfg.get("action_start_offset", 0))
    action_stride = int(data_cfg.get("action_stride", DEFAULT_ACTION_STRIDE))
    target_end_offset = action_start_offset + (action_horizon - 1) * action_stride
    video_offsets = resolve_video_offsets(data_cfg, video_horizon)
    required_future_steps = max(video_offsets[-1], target_end_offset)
    stage_path = data_cfg.get("sarm_progress_path", None)
    if stage_path is None and sample_weighting_cfg is not None:
        stage_path = sample_weighting_cfg.get("progress_path", None)
    stage_labels = SARMStageLabels(stage_path, num_classes=int(data_cfg.get("sarm_num_classes", 3))) if stage_path else None
    policy_keep_ranges_path = data_cfg.get("policy_keep_ranges_path", None)

    train_datasets, eval_datasets = [], []
    split_manifest = {"datasets": {}}
    seen = set()
    for dataset_offset, (dataset_name, _weight, _robot_type) in enumerate(mixture_spec):
        if dataset_name in seen:
            continue
        seen.add(dataset_name)
        repo_id = Path(data_root_dir) / dataset_name
        metadata = LeRobotDatasetMetadata(str(repo_id))
        policy_keep_ranges, policy_keep_ranges_statistics = _load_policy_keep_ranges(
            policy_keep_ranges_path, metadata
        )
        train_ids, eval_ids, manifest = _stratified_episode_split(
            metadata, eval_ratio=eval_ratio, seed=split_seed + dataset_offset,
            eval_excluded_episode_ids=data_cfg.get("eval_excluded_episode_ids")
        )
        split_manifest["datasets"][dataset_name] = manifest
        if policy_keep_ranges_statistics is not None:
            manifest["policy_keep_ranges"] = deepcopy(policy_keep_ranges_statistics)

        train_stats = _compute_split_statistics(
            repo_id,
            set(train_ids),
            (action_key, state_key),
        )
        rabc_weights = None
        if sample_weighting_cfg is not None and bool(sample_weighting_cfg.get("enabled", True)):
            weighting_type = str(sample_weighting_cfg.get("type", "rabc")).lower()
            if weighting_type != "rabc":
                raise ValueError(f"Unsupported sample weighting type: {weighting_type}")
            chunk_size = int(sample_weighting_cfg.get("chunk_size", target_end_offset))
            if chunk_size != target_end_offset:
                raise ValueError(
                    "RA-BC chunk_size must match the final target offset: "
                    f"expected {target_end_offset}, got {chunk_size}"
                )
            rabc_weights = RABCProgressWeights(
                sample_weighting_cfg.get("progress_path"),
                head_mode=str(sample_weighting_cfg.get("head_mode", "dense")),
                chunk_size=chunk_size,
                kappa=sample_weighting_cfg.get("kappa"),
                statistics_episode_ids=set(train_ids),
                epsilon=float(sample_weighting_cfg.get("epsilon", 1e-6)),
                fallback_weight=float(sample_weighting_cfg.get("fallback_weight", 1.0)),
                require_finite_progress=bool(sample_weighting_cfg.get("require_finite_progress", False)),
                tail_padding=_tail_padding_for_loader(sample_weighting_cfg, data_cfg, target_end_offset),
            )
            manifest["sample_weighting"] = deepcopy(rabc_weights.statistics)
        delta_timestamps = _build_delta_timestamps(
            fps=metadata.fps,
            image_keys=image_keys,
            state_key=state_key,
            action_key=action_key,
            video_horizon=video_horizon,
            video_offsets=video_offsets,
            action_horizon=action_horizon,
            action_start_offset=action_start_offset,
            action_stride=action_stride,
        )
        dataset = LeRobotDataset(str(repo_id), delta_timestamps=delta_timestamps, video_backend=video_backend)

        common_kwargs = dict(
            dataset=dataset,
            metadata=metadata,
            action_indices=data_cfg.get("action_indices"),
            state_indices=data_cfg.get("state_indices"),
            expected_feature_names=data_cfg.get("expected_feature_names"),
            source_joint_unit=data_cfg.get("source_joint_unit"),
            joint_jump_filter=data_cfg.get("joint_jump_filter"),
            image_keys=image_keys,
            state_key=state_key,
            action_key=action_key,
            image_size=image_size,
            video_size=video_size,
            video_offsets=video_offsets,
            video_geometry_policy=data_cfg.get("video_geometry_policy", "crop"),
            image_geometry_policy=data_cfg.get("image_geometry_policy", "square_warp"),
            final_pose_hold=data_cfg.get("final_pose_hold", None),
            stage_labels=stage_labels,
            sarm_stage_target=data_cfg.get("sarm_stage_target", "current_frame"),
            sarm_stage_padding=data_cfg.get("sarm_stage_padding", "exclude"),
            normalized_arm_dims=normalized_arm_dims,
            required_future_steps=required_future_steps,
            require_full_horizon=require_full_horizon,
            expected_action_dim=expected_action_dim,
            expected_state_dim=expected_state_dim,
            normalized_action_dims=normalized_action_dims,
            normalized_state_dims=normalized_state_dims,
            position_dims=position_dims,
            position_scale=position_scale,
            action_stats=train_stats[action_key],
            state_stats=train_stats[state_key],
            action_horizon=action_horizon,
            action_start_offset=action_start_offset,
            action_stride=action_stride,
            treat_action_padding_as_valid=treat_action_padding_as_valid,
            policy_keep_ranges=policy_keep_ranges,
            policy_keep_ranges_statistics=policy_keep_ranges_statistics,
        )
        train_datasets.append(
            VLAJEPALeRobotDataset(
                **common_kwargs,
                included_episode_ids=set(train_ids),
                rabc_weights=rabc_weights,
            )
        )
        eval_datasets.append(
            VLAJEPALeRobotDataset(
                **common_kwargs,
                included_episode_ids=set(eval_ids),
                rabc_weights=rabc_weights,
            )
        )
        _refit_rabc_on_retained_anchors(rabc_weights, sample_weighting_cfg, train_datasets[-1].indices)
        if rabc_weights is not None:
            manifest["sample_weighting"] = deepcopy(rabc_weights.statistics)
        if train_datasets[-1].joint_jump_filter_statistics is not None:
            manifest['joint_jump_filter'] = {
                'train': deepcopy(train_datasets[-1].joint_jump_filter_statistics),
                'eval': deepcopy(eval_datasets[-1].joint_jump_filter_statistics),
            }

    split_manifest["train_sample_count"] = sum(len(dataset) for dataset in train_datasets)
    split_manifest["eval_sample_count"] = sum(len(dataset) for dataset in eval_datasets)
    return MixtureDataset(train_datasets), MixtureDataset(eval_datasets), split_manifest
