"""Joint policy contracts and physical-unit conversions (no robot I/O)."""
import numpy as np


def validate_joint_policy(config):
    data = config.datasets.vla_data
    if data.get("action_type") != "absolute_joint":
        return
    action = config.framework.action_model
    if data.get("joint_unit") != "radian":
        raise ValueError("absolute_joint requires joint_unit=radian")
    if data.get("source_joint_unit", "radian") not in ("radian", "degree"):
        raise ValueError("source_joint_unit must be radian or degree")
    if data.get("state_key") != "observation.state" or data.get("action_key") != "observation.state":
        raise ValueError("Joint imitation targets must come from future observation.state")
    if int(data.get("action_start_offset", 0)) != 1 or int(data.get("action_stride", 0)) < 1:
        raise ValueError("Joint observation targets require start_offset=1 and positive stride")
    if int(data.get("position_dims", 0)) != 0 or float(data.get("position_scale", 1)) != 1:
        raise ValueError("Joint angles must not use Cartesian position scaling")
    if action.get("rotation_loss", {}).get("enabled", False):
        raise ValueError("Joint policy cannot use the Rot6D/SO(3) loss")
    for kind in ("action", "state"):
        indices = list(data.get(f"{kind}_indices", []))
        if (not indices or len(set(indices)) != len(indices)
                or any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in indices)):
            raise ValueError(f"Invalid {kind}_indices")
        dim = int(action[f"{kind}_dim"])
        if dim != len(indices) or dim != int(data[f"expected_{kind}_dim"]) or dim != int(data[f"normalized_{kind}_dims"]):
            raise ValueError(f"Joint {kind} dimensions and selected statistics must agree")
    if int(action.action_horizon) != int(action.future_action_window_size) + 1 or int(action.past_action_window_size) != 0:
        raise ValueError("Joint horizon must agree with future window and have no past actions")
    subtask = config.framework.get("subtask", {})
    if subtask.get("enabled", False):
        if not data.get("sarm_progress_path"):
            raise ValueError("Subtask training requires the new dataset's SARM sidecar")
        if int(subtask.get("num_classes", 3)) != int(data.get("sarm_num_classes", 3)):
            raise ValueError("Subtask head and SARM label class counts differ")


def _bounds(stats, dim):
    if stats.get("normalization") != "min_max":
        raise ValueError("Joint conversion requires explicit min_max statistics")
    low, high = np.asarray(stats["min"], dtype=np.float32), np.asarray(stats["max"], dtype=np.float32)
    if low.shape != (dim,) or high.shape != (dim,) or not np.isfinite([low, high]).all() or np.any(high < low):
        raise ValueError("Invalid joint normalization bounds")
    return low, high


def normalize_joint_state(raw_state, stats):
    """Select calibrated raw joints (rad); preserve train-time min/max behavior."""
    raw = np.asarray(raw_state, dtype=np.float32)
    if raw.ndim < 1 or raw.shape[-1] != int(stats["source_dim"]) or not np.isfinite(raw).all():
        raise ValueError("Expected finite raw state with the recorded source dimension")
    selected = raw[..., stats["feature_indices"]]
    low, high = _bounds(stats, selected.shape[-1])
    scale = high - low
    valid = scale != 0
    result = np.zeros_like(selected)
    result[..., valid] = 2 * (selected[..., valid] - low[valid]) / scale[valid] - 1
    mask = np.asarray(stats.get("mask", np.ones_like(low, dtype=bool)), dtype=bool)
    if mask.shape != low.shape:
        raise ValueError("Invalid normalization mask")
    return np.where(mask, result, selected)


def unnormalize_joint_actions(normalized_actions, stats):
    """Return predicted joints in rad, without gripper logic or adding fixed joints."""
    actions = np.asarray(normalized_actions, dtype=np.float32)
    if actions.ndim < 1 or not np.isfinite(actions).all():
        raise ValueError("Expected finite normalized joint actions")
    low, high = _bounds(stats, actions.shape[-1])
    mask = np.asarray(stats.get("mask", np.ones_like(low, dtype=bool)), dtype=bool)
    if mask.shape != low.shape:
        raise ValueError("Invalid normalization mask")
    physical = .5 * (np.clip(actions, -1, 1) + 1) * (high - low) + low
    return np.where(mask, physical, actions)


def darui_joint_targets(normalized_actions, stats):
    """J1-J4 in software-zero rad, followed by J5=0 rad; no command is sent."""
    if list(stats.get("feature_indices", [])) != [0, 1, 2, 3] or stats.get("source_dim") != 5:
        raise ValueError("Darui output requires J1-J4 selected from a five-joint source")
    joints = unnormalize_joint_actions(normalized_actions, stats)
    if joints.shape[-1] != 4:
        raise ValueError("Darui policy must predict exactly four joints")
    return np.concatenate((joints, np.zeros_like(joints[..., :1])), axis=-1)
