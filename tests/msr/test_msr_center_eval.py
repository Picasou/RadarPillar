"""Classless MSR center-distance evaluator tests."""
import numpy as np

from pcdet.datasets.msr.msr_center_eval import evaluate_msr_center_distance


def _info(frame, xy, vel):
    xy = np.asarray(xy, dtype=np.float32).reshape(-1, 2)
    boxes = np.zeros((len(xy), 7), dtype=np.float32)
    boxes[:, :2] = xy
    return {
        'point_cloud': {'lidar_idx': frame},
        'annos': {
            'gt_boxes_lidar': boxes,
            'gt_velocities': np.asarray(vel, dtype=np.float32),
        },
    }


def _pred(frame, rows, scores):
    return {
        'frame_id': frame,
        'pred_xyvxvy': np.asarray(rows, dtype=np.float32),
        'score': np.asarray(scores, dtype=np.float32),
    }


def test_distance_metrics_and_velocity_errors():
    infos = [_info('b', [[10, 0], [20, 0]], [[2, 0], [0, 0]]),
             _info('a', [[0, 0]], [[0, 0]])]
    preds = [_pred('a', [[0.2, 0.0, 0.1, 0.0]], [0.9]),
             _pred('b', [[20.1, 0.0, 0.0, 0.0], [100, 0, 0, 0]], [0.8, 0.7])]
    text, metrics = evaluate_msr_center_distance(infos, preds, thresholds=[0.5, 1.0])
    assert 'IoU: not used' in text
    assert metrics['center/0.5m_tp'] == 2.0
    assert metrics['center/0.5m_fp'] == 1.0
    assert metrics['center/0.5m_fn'] == 1.0
    assert metrics['center/0.5m_recall'] == 2 / 3
    assert metrics['center/1m_tp'] == 2.0
    assert metrics['center/1m_velocity_l2_mae_mps'] >= 0.0


def test_score_greedy_is_one_to_one_and_frame_order_independent():
    infos = [_info('frame-2', [[0, 0]], [[0, 0]])]
    preds = [_pred('frame-2', [[0.2, 0, 0, 0], [0.3, 0, 0, 0]], [0.9, 0.8])]
    _, metrics = evaluate_msr_center_distance(infos, preds, thresholds=[0.5])
    assert metrics['center/0.5m_tp'] == 1.0
    assert metrics['center/0.5m_fp'] == 1.0
    assert metrics['center/0.5m_fn'] == 0.0


def test_empty_inputs_are_finite():
    text, metrics = evaluate_msr_center_distance(
        [_info('empty', [], np.zeros((0, 2)))],
        [_pred('empty', [], [])], thresholds=[1.0])
    assert 'center-distance' in text
    assert all(np.isfinite(v) for v in metrics.values())
