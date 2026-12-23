"""Offline subtask metrics on configured targets (current frame or future-window phase)."""
import numpy as np


def compute_subtask_metrics(records, num_classes=3, bins=15):
    # DDP evaluation can pad with duplicate examples; count each frame once.
    unique = {(int(r['episode_index']), int(r['frame_index'])): r for r in records if 0 <= int(r['label']) < num_classes}
    rows = [unique[k] for k in sorted(unique)]
    if not rows:
        return {'samples': 0, 'macro_f1': 0.0, 'ece': 0.0, 'boundary_matches': 0, 'boundary_mae_frames': None, 'temporal_flicker_rate': None}
    probabilities = np.asarray([r['probabilities'] for r in rows], dtype=np.float64)
    if probabilities.shape != (len(rows), num_classes) or not np.isfinite(probabilities).all():
        raise ValueError('Invalid subtask probabilities')
    labels = np.asarray([r['label'] for r in rows], dtype=np.int64)
    predicted = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(confusion, (labels, predicted), 1)
    f1 = []
    for c in range(num_classes):
        tp = confusion[c,c]
        denominator = confusion[c,:].sum() + confusion[:,c].sum()
        f1.append(float(2*tp / denominator) if denominator else 0.0)
    correct = predicted == labels
    ece = 0.0
    bin_ids = np.minimum((confidence*bins).astype(int), bins-1)
    for b in range(bins):
        mask = bin_ids == b
        if mask.any():
            ece += float(mask.mean() * abs(correct[mask].mean()-confidence[mask].mean()))
    # Temporal measures only use adjacent observed source frames within an episode.
    segments, segment = [], []
    for i, row in enumerate(rows):
        if segment and (row['episode_index'] != rows[segment[-1]]['episode_index'] or row['frame_index'] != rows[segment[-1]]['frame_index'] + 1):
            segments.append(segment); segment = []
        segment.append(i)
    if segment: segments.append(segment)
    errors, true_count, stable_pairs, flickers, adjacent_pairs, transitions = [], 0, 0, 0, 0, 0
    for segment in segments:
        true_events, predicted_events = [], []
        for a,b in zip(segment,segment[1:]):
            adjacent_pairs += 1
            changed = predicted[a] != predicted[b]
            transitions += int(changed)
            if labels[a] == labels[b]:
                stable_pairs += 1; flickers += int(changed)
            else: true_events.append((rows[b]['frame_index'], int(labels[b])))
            if changed: predicted_events.append((rows[b]['frame_index'], int(predicted[b])))
        true_count += len(true_events)
        used = set()
        for frame,stage in true_events:
            candidates = [(abs(frame-pframe),j) for j,(pframe,pstage) in enumerate(predicted_events) if pstage==stage and j not in used]
            if candidates:
                error,j = min(candidates);used.add(j);errors.append(error)
    return {'samples':len(rows), 'accuracy':float(correct.mean()), 'macro_f1':float(np.mean(f1)),
            'ece':ece, 'confusion_matrix':confusion.tolist(), 'boundary_matches':len(errors),
            'boundary_count':true_count, 'boundary_recall':len(errors)/true_count if true_count else None,
            'boundary_mae_frames':float(np.mean(errors)) if errors else None,
            'adjacent_pairs':adjacent_pairs, 'temporal_flicker_rate':flickers/stable_pairs if stable_pairs else None,
            'predicted_transition_rate':transitions/adjacent_pairs if adjacent_pairs else None}
