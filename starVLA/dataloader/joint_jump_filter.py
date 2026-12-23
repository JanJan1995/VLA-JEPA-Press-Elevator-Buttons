"""Reject sample windows crossing large adjacent-frame physical joint jumps.

Operate on raw joint values before normalization, never across episode borders.
This is not a limit on the total range of otherwise continuous motion.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

JUMP_COMPARISON_ATOL_DEG = 1e-6


def resolve_jump_filter(config):
    config = dict(config or {})
    if set(config) - {'enabled', 'threshold_deg'}:
        raise ValueError('Unknown joint_jump_filter setting')
    enabled = config.get('enabled', False)
    if type(enabled) is not bool:
        raise ValueError('joint_jump_filter.enabled must be boolean')
    if not enabled:
        return None
    threshold = config.get('threshold_deg')
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not np.isfinite(threshold) or threshold <= 0:
        raise ValueError('joint_jump_filter.threshold_deg must be finite and positive')
    return float(threshold)


def adjacent_joint_jumps(values, joint_indices, source_unit, threshold_deg):
    """Return frame b for jumps between frames b-1 and b, and their magnitudes."""
    if source_unit not in ('degree', 'radian'):
        raise ValueError('Enabled joint jump filter requires an explicit joint unit')
    q = np.asarray(values, dtype=np.float64)
    indices = list(joint_indices)
    if q.ndim != 2 or not indices or len(set(indices)) != len(indices) or any(
        type(j) is not int or j < 0 or j >= q.shape[1] for j in indices
    ):
        raise ValueError('Joint jump filter requires valid selected joint indices')
    q = q[:, indices]
    if not np.isfinite(q).all():
        raise ValueError('Nonfinite joint positions in jump filter')
    if source_unit == 'radian':
        q = np.rad2deg(q)
    changes = np.abs(np.diff(q, axis=0)).max(axis=1)
    # A degree -> radian -> degree round trip must not turn exactly 12 into
    # an artificial violation such as 12.000000000000002 degrees.
    boundaries = np.flatnonzero(changes > threshold_deg + JUMP_COMPARISON_ATOL_DEG) + 1
    return boundaries, changes[boundaries - 1]


def keep_anchors(anchors, boundaries, future_span):
    """Keep t iff there is no discontinuity b with t < b <= t+future_span.

    t=b is retained: its current state and future are already on the new side.
    Repeated terminal padding introduces no additional discontinuity.
    """
    if type(future_span) is not int or future_span < 0:
        raise ValueError('future_span must be a nonnegative integer')
    anchors = np.asarray(anchors, dtype=np.int64)
    boundaries = np.asarray(boundaries, dtype=np.int64)
    if boundaries.ndim != 1 or (np.diff(boundaries) <= 0).any():
        raise ValueError('Jump boundaries must be sorted and unique')
    left = np.searchsorted(boundaries, anchors, side='right')
    right = np.searchsorted(boundaries, anchors + future_span, side='right')
    return left == right


def filter_dataset_indices(metadata, indices, state_key, joint_indices, source_unit,
                           threshold_deg, future_span, included_episode_ids=None):
    """Inspect parquet state only; retain the existing sampler's order exactly."""
    declared = metadata.features[state_key].get('unit')
    if declared in ('degree', 'radian') and declared != source_unit:
        raise ValueError('Jump filter source unit disagrees with dataset metadata')
    paths = sorted((Path(metadata.root) / 'data').glob('chunk-*/*.parquet'))
    if not paths:
        raise ValueError('Joint jump filter found no local parquet data')
    columns = ['index', 'episode_index', 'frame_index', state_key]
    rows = pd.concat([pd.read_parquet(p, columns=columns) for p in paths], ignore_index=True)
    if rows['index'].duplicated().any() or rows.duplicated(['episode_index', 'frame_index']).any():
        raise ValueError('Duplicate frame indices in joint jump filter')
    groups = {int(eid): ep.sort_values('frame_index') for eid, ep in rows.groupby('episode_index')}
    keep = np.ones(len(indices), dtype=bool)
    reports = []
    affected_before = affected_retained = 0
    for fallback, episode in enumerate(metadata.episodes):
        eid = int(episode.get('episode_index', fallback))
        if included_episode_ids is not None and eid not in included_episode_ids:
            continue
        start, stop = int(episode['dataset_from_index']), int(episode['dataset_to_index'])
        ep = groups.get(eid)
        if ep is None or not np.array_equal(ep.frame_index.to_numpy(), np.arange(stop - start)) or not np.array_equal(ep['index'].to_numpy(), np.arange(start, stop)):
            raise ValueError(f'Joint jump filter frame identity mismatch for episode {eid}')
        boundaries, magnitudes = adjacent_joint_jumps(np.stack(ep[state_key]), joint_indices, source_unit, threshold_deg)
        positions = np.flatnonzero((indices >= start) & (indices < stop))
        valid = keep_anchors(indices[positions] - start, boundaries, future_span)
        keep[positions] = valid
        if len(boundaries):
            affected_before += 1
            affected_retained += int(valid.any())
        reports.append({'episode_index': eid, 'jump_frames': boundaries.tolist(),
                        'jump_deg': magnitudes.tolist(), 'samples_before': len(positions),
                        'samples_removed': int((~valid).sum()), 'samples_retained': int(valid.sum())})
    filtered = indices[keep]
    if not len(filtered):
        raise ValueError('Joint jump filter removed every sample in this split')
    report = {'version': 1, 'threshold_deg': threshold_deg, 'comparison': 'greater_than',
              'comparison_atol_deg': JUMP_COMPARISON_ATOL_DEG,
              'source_joint_unit': source_unit, 'joint_indices': list(joint_indices),
              'future_span_frames': future_span, 'scope': 'dense_adjacent_frames_current_to_last_action_or_video',
              'episodes_scanned': len(reports), 'episodes_with_jumps': affected_before,
              'episodes_with_jumps_still_represented': affected_retained,
              'samples_before': len(indices), 'samples_removed': int((~keep).sum()),
              'samples_retained': len(filtered), 'episodes': reports,
              'retained_indices_sha256': hashlib.sha256(filtered.astype('<i8').tobytes()).hexdigest()}
    return filtered, report
