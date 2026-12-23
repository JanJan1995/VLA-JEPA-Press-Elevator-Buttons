"""P3-only action filtering, adapted from Darui trained RTC motion.deoscillate.

Source SHA256: 52c7fa746c8796783f771e2dfe4ee9f82e627a91c17407e2f29947192ba22677
This is joint-space smoothing, not a Cartesian monotonicity guarantee.
The Borong H7 prediction is wholly uncommitted; no RTC prefix is modified.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator


def deoscillation_enabled(settings, phase, p3_probability):
    options = settings.get('p3_postprocess', {})
    return bool(options.get('enabled', False) and phase == 3
                and p3_probability is not None
                and np.float32(p3_probability) > np.float32(options['deoscillate_threshold']))


def prepare_actions(targets, settings, phase, p3_probability):
    """Return fresh targets and provenance; offsets never persist across calls."""
    raw = np.array(targets, dtype=float, copy=True)
    if raw.shape != (7, 6) or not np.isfinite(raw).all():
        raise ValueError('Expected seven finite six-joint targets')
    raw[:, 4] = 0.
    enabled = deoscillation_enabled(settings, phase, p3_probability)
    options = settings.get('p3_postprocess', {})
    cleaned = deoscillate(raw) if enabled else raw.copy()
    applied = cleaned.copy()
    compensation = bool(enabled and np.float32(p3_probability) > np.float32(options['compensation_threshold']))
    offset_deg = np.zeros(6)
    if compensation:
        offset_deg[1] = options['last_step_j2_offset_deg']
        offset_deg[2] = options['last_step_j3_offset_deg']
        applied[6] += np.deg2rad(offset_deg)
    applied[:, 4] = 0.
    return applied, dict(deoscillated=enabled, compensated=compensation,
        p3_probability=p3_probability, last_step_offset_deg=offset_deg,
        deoscillated_model_degree=np.rad2deg(cleaned),
        max_smoothing_change_deg=float(np.rad2deg(np.max(np.abs(cleaned-raw)))))


def _pava(y,weights):
    """Pool adjacent violators: the L2-optimal monotone fit of a 1-D series."""
    values=[];wts=[];counts=[]
    for value,weight in zip(y,weights):
        values.append(float(value));wts.append(float(weight));counts.append(1)
        while len(values)>1 and values[-2]>values[-1]:
            v2,w2,c2=values.pop(),wts.pop(),counts.pop()
            v1,w1,c1=values.pop(),wts.pop(),counts.pop()
            values.append((v1*w1+v2*w2)/(w1+w2));wts.append(w1+w2);counts.append(c1+c2)
    out=np.empty(len(y),dtype=float);position=0
    for value,count in zip(values,counts):
        out[position:position+count]=value;position+=count
    return out


def deoscillate(points,guard_ratio=0.5):
    """Remove the back-and-forth from a run of reference points.

    The model predicts a smooth trajectory but its output oscillates around it:
    the measured path/net displacement is 1.28 (the training data is 1.00) and the
    main joint reverses twice per window.  Every reversal forces the executor to
    brake and turn, which is what stretches a 1.0 s window into 2.2 s and leaves
    the committed trajectory 3.5x slower than the training distribution.

    Each joint is fitted with a pinned-endpoint isotonic (monotone) regression
    and re-interpolated onto the SAME grid with a shape preserving spline, so the
    result still has one point per action slot.  When the net displacement is
    negligible the signal is 'wobbling in place': forcing a direction would
    amplify noise, so the run is flattened to its mean instead.

    Only the SUFFIX may be cleaned this way.  The prefix is committed motion and
    has to stay bit exact (the server checks it), but it comes from our own
    planner and is already monotone.
    """
    points=np.asarray(points,dtype=float)
    if points.ndim!=2 or len(points)<3:
        return points.copy()
    out=points.copy()
    grid=np.arange(len(points),dtype=float)
    for joint in range(points.shape[1]):
        column=points[:,joint]
        if not np.isfinite(column).all():
            continue
        net=column[-1]-column[0]
        steps=np.abs(np.diff(column))
        scale=float(np.median(steps)) if len(steps) else 0.0
        if abs(net)<=guard_ratio*scale:
            # No trustworthy direction: hold the mean instead of inventing one.
            out[:,joint]=float(np.mean(column))
            continue
        increasing=net>0
        series=column if increasing else -column
        weights=np.ones(len(column));weights[0]=weights[-1]=1e6
        fit=_pava(series,weights)
        if not increasing:
            fit=-fit
        # The step function is smoothed a little, then interpolated C1 back onto
        # the original grid: monotone, no overshoot, one point per slot.
        smoothed=np.convolve(np.pad(fit,1,mode='edge'),np.array([.25,.5,.25]),mode='valid')
        # The endpoints are committed facts (the joint at the switch and the
        # last target of the window); they are pinned before the interpolation
        # so the curve passes exactly through them.
        smoothed[0]=column[0]
        smoothed[-1]=column[-1]
        out[:,joint]=PchipInterpolator(grid,smoothed,extrapolate=True)(grid)
    # The endpoints are committed facts: keep them exactly.
    out[0]=points[0]
    out[-1]=points[-1]
    return out


