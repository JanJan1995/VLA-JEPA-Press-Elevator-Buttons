"""Virtual repeat-last targets and boundary progress, without adding anchors."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


def resolve_tail_padding(config, final_action_offset):
    # Old recipes retain their original objective. New recipes explicitly record
    # this block, whose enabled/frames defaults are true/auto.
    if config is None or not config.get('enabled', True):
        return None
    allowed = {'enabled', 'frames', 'progress_mode', 'boundary_path',
               'phase_proportions', 'add_training_anchors'}
    if set(config) - allowed:
        raise ValueError('Unknown RA-BC tail_padding option')
    n = int(final_action_offset)
    frames = config.get('frames', 'auto')
    if n <= 0 or (frames != 'auto' and (type(frames) is not int or frames != n)):
        raise ValueError('RA-BC tail frames must equal the final action offset (or auto)')
    if config.get('progress_mode', 'boundary_piecewise_linear') != 'boundary_piecewise_linear':
        raise ValueError('Tail progress currently requires boundary_piecewise_linear')
    if config.get('add_training_anchors', False) is not False:
        raise ValueError('Virtual tail frames must not add training anchors')
    path = Path(config['boundary_path']).expanduser()
    proportions = np.asarray(config['phase_proportions'], dtype=np.float64)
    if (proportions.shape != (3,) or not np.isfinite(proportions).all()
            or (proportions <= 0).any() or not np.isclose(proportions.sum(), 1., rtol=0, atol=1e-8)):
        raise ValueError('Expected three positive phase proportions summing to one')
    return dict(version=1, frames=n, progress_mode='boundary_piecewise_linear',
                boundary_path=str(path), boundary_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                phase_proportions=proportions.tolist(), add_training_anchors=False,
                target_policy='repeat_episode_terminal_target')


def boundary_tail_progress(frame, progress_column, contract):
    """Return p(t), p(t+N), audit; original sidecar must match the boundary curve.

    Knots 0/b1/b2 stay fixed. Only the final knot moves from L-1 to L-1+N.
    We do not append rows, change global indices or extrapolate neural progress.
    """
    boundaries = pd.read_csv(contract['boundary_path'])
    required = ['episode', 'length', 'b1', 'b2']
    if not set(required).issubset(boundaries.columns):
        raise ValueError('Tail boundary CSV requires episode, length, b1, b2')
    values = boundaries[required].to_numpy(dtype=np.float64)
    if (not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all()
            or boundaries['episode'].duplicated().any()):
        raise ValueError('Invalid or duplicate tail boundary identities')
    if set(boundaries.episode) != set(frame.episode_index):
        raise ValueError('Tail boundaries and progress must cover the same episodes')
    by_id = boundaries.set_index('episode')
    progress = np.empty(len(frame), dtype=np.float64)
    future_progress = np.empty(len(frame), dtype=np.float64)
    knots = np.r_[0., np.cumsum(contract['phase_proportions'])]
    knots[-1] = 1.
    n = contract['frames']
    audit = []
    for eid, positions in frame.groupby('episode_index', sort=False).indices.items():
        positions = np.asarray(positions, dtype=np.int64)
        row = by_id.loc[eid]
        length, b1, b2 = (int(row[k]) for k in ('length', 'b1', 'b2'))
        t = frame.iloc[positions]['frame_index'].to_numpy()
        if (length != len(positions) or not np.array_equal(t, np.arange(length))
                or not 0 < b1 < b2 < length - 1):
            raise ValueError(f'Invalid tail episode length, frame order or boundaries: {eid}')
        original = np.interp(t, [0, b1, b2, length - 1], knots)
        supplied = frame.iloc[positions][progress_column].to_numpy(dtype=np.float64)
        if not np.allclose(supplied, original, rtol=0, atol=1e-7):
            raise ValueError(f'Tail extension requires original boundary-derived progress: episode {eid}')
        extended_knots = [0, b1, b2, length - 1 + n]
        progress[positions] = np.interp(t, extended_knots, knots)
        future_progress[positions] = np.interp(t + n, extended_knots, knots)
        audit.append(dict(episode_index=int(eid), original_frames=length,
                          virtual_frames=n, progress_at_original_end=float(progress[positions[-1]]),
                          final_anchor_delta=float(1. - progress[positions[-1]])))
    return progress, future_progress, audit
