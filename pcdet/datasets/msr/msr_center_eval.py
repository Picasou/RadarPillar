"""Class-agnostic MSR center-distance evaluation.

The protocol deliberately does not inspect box dimensions, heading, semantic
labels, or IoU. It matches scored predicted centers to GT centers one-to-one.
"""
import math

import numpy as np


def _frame_id_from_info(info):
    return str(info['point_cloud']['lidar_idx'])


def _match_frame(gt_xy, pred_xyvxvy, pred_scores, threshold):
    """Score-greedy one-to-one center matching: frame arrays -> match indices."""
    gt_xy = np.asarray(gt_xy, dtype=np.float32).reshape(-1, 2)
    pred = np.asarray(pred_xyvxvy, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(pred_scores, dtype=np.float32).reshape(-1)
    if len(pred) == 0 or len(gt_xy) == 0:
        return [], list(range(len(gt_xy))), list(range(len(pred)))

    order = np.argsort(-scores, kind='stable')
    distances = np.linalg.norm(pred[order, None, :2] - gt_xy[None, :, :], axis=2)
    used_gt = np.zeros(len(gt_xy), dtype=bool)
    matches = []
    unmatched_pred = []
    for ordered_index, pred_index in enumerate(order):
        candidates = np.where(~used_gt)[0]
        if len(candidates) == 0:
            unmatched_pred.append(int(pred_index))
            continue
        candidate_distances = distances[ordered_index, candidates]
        nearest = int(candidates[np.argmin(candidate_distances)])
        distance = float(candidate_distances.min())
        if distance <= threshold:
            used_gt[nearest] = True
            matches.append((nearest, int(pred_index), distance))
        else:
            unmatched_pred.append(int(pred_index))
    unmatched_gt = np.where(~used_gt)[0].astype(int).tolist()
    return matches, unmatched_gt, unmatched_pred


def evaluate_msr_center_distance(msr_infos, det_annos, thresholds=(0.5, 1.0, 2.0),
                                  velocity_gate=0.5):
    """Distance-only evaluation: return human text and flat JSON-safe metrics."""
    predictions = {str(anno['frame_id']): anno for anno in det_annos}
    gt_by_frame = {_frame_id_from_info(info): info for info in msr_infos if 'annos' in info}
    threshold_values = tuple(float(x) for x in thresholds)
    result = [
        'MSR class-agnostic center-distance evaluation',
        'Matching: score-greedy one-to-one; metric: Euclidean center distance only',
        'IoU: not used; semantic labels: not used',
    ]
    metrics = {}
    for threshold in threshold_values:
        tp = fp = fn = 0
        distances = []
        vel_errors = []
        speed_errors = []
        direction_errors = []
        for frame_id, info in gt_by_frame.items():
            annos = info['annos']
            gt_boxes = np.asarray(annos.get('gt_boxes_lidar', np.zeros((0, 7))), dtype=np.float32)
            gt_xy = gt_boxes[:, :2]
            gt_vel = np.asarray(annos.get('gt_velocities', np.zeros((len(gt_xy), 2))), dtype=np.float32)
            anno = predictions.get(frame_id, {})
            pred = np.asarray(anno.get('pred_xyvxvy', np.zeros((0, 4))), dtype=np.float32)
            scores = np.asarray(anno.get('score', anno.get('pred_scores', np.zeros(len(pred)))), dtype=np.float32)
            matches, unmatched_gt, unmatched_pred = _match_frame(gt_xy, pred, scores, threshold)
            tp += len(matches)
            fn += len(unmatched_gt)
            fp += len(unmatched_pred)
            for gt_index, pred_index, distance in matches:
                distances.append(distance)
                if len(gt_vel) > gt_index and pred.shape[1] >= 4:
                    delta = pred[pred_index, 2:4] - gt_vel[gt_index, :2]
                    vel_errors.append(float(np.linalg.norm(delta)))
                    gt_speed = float(np.linalg.norm(gt_vel[gt_index, :2]))
                    speed_errors.append(abs(float(np.linalg.norm(pred[pred_index, 2:4])) - gt_speed))
                    if gt_speed >= velocity_gate:
                        gt_angle = math.atan2(float(gt_vel[gt_index, 1]), float(gt_vel[gt_index, 0]))
                        pred_angle = math.atan2(float(pred[pred_index, 3]), float(pred[pred_index, 2]))
                        direction_errors.append(abs(math.atan2(math.sin(pred_angle - gt_angle),
                                                               math.cos(pred_angle - gt_angle))))
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        key = f'{threshold:g}m'
        metrics[f'center/{key}_tp'] = float(tp)
        metrics[f'center/{key}_fp'] = float(fp)
        metrics[f'center/{key}_fn'] = float(fn)
        metrics[f'center/{key}_precision'] = float(precision)
        metrics[f'center/{key}_recall'] = float(recall)
        metrics[f'center/{key}_miss_rate'] = float(fn / max(tp + fn, 1))
        metrics[f'center/{key}_false_rate'] = float(fp / max(tp + fp, 1))
        metrics[f'center/{key}_mean_distance_m'] = float(np.mean(distances)) if distances else 0.0
        metrics[f'center/{key}_median_distance_m'] = float(np.median(distances)) if distances else 0.0
        metrics[f'center/{key}_velocity_l2_mae_mps'] = float(np.mean(vel_errors)) if vel_errors else 0.0
        metrics[f'center/{key}_speed_abs_error_mps'] = float(np.mean(speed_errors)) if speed_errors else 0.0
        metrics[f'center/{key}_velocity_angle_mae_deg'] = float(np.degrees(np.mean(direction_errors))) if direction_errors else 0.0
        result.append(
            f'center <= {threshold:g}m: TP={tp} FP={fp} FN={fn} '
            f'precision={precision:.4f} recall={recall:.4f}')
    return '\n'.join(result), metrics
