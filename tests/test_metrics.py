import pytest

from roadvision.metrics import (
    calibrate_thresholds_on_val,
    compute_iou_xyxy,
    compute_protocol_score,
    evaluate_class_at_threshold,
    filter_predictions_by_class,
    healthy_road_fp_stats,
    operational_confusion_matrix,
)


def test_compute_iou_xyxy():
    assert compute_iou_xyxy((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert compute_iou_xyxy((0, 0, 10, 10), (10, 10, 20, 20)) == pytest.approx(0.0)
    assert compute_iou_xyxy((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50.0 / 150.0)


def test_filter_predictions_by_class_exact_boundaries():
    raw = [
        (0, 0.24, (0, 0, 10, 10)),  # dropped (D00 thr=0.25)
        (0, 0.25, (0, 0, 10, 10)),  # kept
        (3, 0.14, (0, 0, 10, 10)),  # kept (D40 thr=0.14)
        (3, 0.10, (0, 0, 10, 10)),  # dropped (D40 thr=0.14)
        (99, 0.99, (0, 0, 10, 10)), # unknown class -> dropped
    ]
    kept = filter_predictions_by_class(raw, {"D00": 0.25, "D10": 0.25, "D20": 0.25, "D40": 0.14})
    assert [(c, conf) for c, conf, _ in kept] == [(0, 0.25), (3, 0.14)]


def test_calibration_and_operational_confusion_matrix():
    records = [
        # img 1: true D40, pred D40 (0.60) + low-conf junk D00 (0.08)
        (
            {0: [], 1: [], 2: [], 3: [[10, 10, 50, 50]]},
            {0: [(0.08, (200, 200, 240, 240))], 1: [], 2: [], 3: [(0.60, (12, 12, 50, 50))]},
        ),
        # img 2: true D00, misclassified as D10 (0.70)
        (
            {0: [[0, 0, 20, 100]], 1: [], 2: [], 3: []},
            {0: [], 1: [(0.70, (2, 0, 20, 98))], 2: [], 3: []},
        ),
        # img 3: healthy negative road with 1 false alarm D00 (0.50)
        (
            {0: [], 1: [], 2: [], 3: []},
            {0: [(0.50, (30, 30, 60, 60))], 1: [], 2: [], 3: []},
        ),
        # img 4: clean healthy negative road (no FP)
        (
            {0: [], 1: [], 2: [], 3: []},
            {0: [(0.12, (30, 30, 60, 60))], 1: [], 2: [], 3: []},
        ),
    ]

    ev_d40 = evaluate_class_at_threshold(records, 3, 0.30)
    assert (ev_d40["tp"], ev_d40["fp"], ev_d40["fn"]) == (1, 0, 0)

    thr, _ = calibrate_thresholds_on_val(records, grid=[0.2, 0.4, 0.6])
    assert thr["D40"] >= 0.2

    cm = operational_confusion_matrix(records, {"D00": 0.30, "D10": 0.30, "D20": 0.30, "D40": 0.30})
    mat = cm["matrix"]
    # True D40 -> Pred D40
    assert mat[3][3] == 1
    # True D00 -> Pred D10 (class confusion)
    assert mat[0][1] == 1
    # Background -> Pred D00 (false alarm on healthy img 3; junk 0.08 & 0.12 excluded!)
    assert mat[4][0] == 1

    neg = healthy_road_fp_stats(records, {"D00": 0.30, "D10": 0.30, "D20": 0.30, "D40": 0.30})
    assert neg["negative_images"] == 2
    assert neg["false_alarm_images"] == 1
    assert neg["false_alarm_rate"] == pytest.approx(0.5)
    assert neg["fp_per_image"] == pytest.approx(0.5)


def test_protocol_score_penalty():
    assert compute_protocol_score(0.40, 0.50, latency_ms_b1=30.0) == pytest.approx(0.50)
    assert compute_protocol_score(0.40, 0.50, latency_ms_b1=70.0) == pytest.approx(0.46)
