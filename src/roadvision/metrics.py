"""Pure evaluation helpers: IoU, threshold calibration, confusion matrix, healthy-road FP, protocol score."""

from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .taxonomy import CLASS_CODES, CLASSES


def compute_iou_xyxy(b1: Sequence[float], b2: Sequence[float]) -> float:
    x1 = max(float(b1[0]), float(b2[0]))
    y1 = max(float(b1[1]), float(b2[1]))
    x2 = min(float(b1[2]), float(b2[2]))
    y2 = min(float(b1[3]), float(b2[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, float(b1[2]) - float(b1[0])) * max(0.0, float(b1[3]) - float(b1[1]))
    a2 = max(0.0, float(b2[2]) - float(b2[0])) * max(0.0, float(b2[3]) - float(b2[1]))
    union = a1 + a2 - inter
    return float(inter / union) if union > 0.0 else 0.0


def filter_predictions_by_class(
    raw_preds: Sequence[Tuple[int, float, Sequence[float]]],
    per_class_thresholds: Mapping[str, float],
) -> List[Tuple[int, float, Tuple[float, float, float, float]]]:
    """Filter (cls_id, conf, xyxy) using exact per-class confidence thresholds."""
    kept: List[Tuple[int, float, Tuple[float, float, float, float]]] = []
    for cls_id, conf, box in raw_preds:
        meta = CLASSES.get(int(cls_id))
        if meta is None:
            continue
        thr = float(per_class_thresholds.get(meta.code, 0.25))
        if float(conf) >= thr:
            kept.append(
                (int(cls_id), float(conf), (float(box[0]), float(box[1]), float(box[2]), float(box[3])))
            )
    return kept


def evaluate_class_at_threshold(
    records: Sequence[Tuple[Dict[int, List[Sequence[float]]], Dict[int, List[Tuple[float, Sequence[float]]]]]],
    cls_id: int,
    threshold: float,
    iou_match: float = 0.50,
) -> Dict[str, float]:
    """Greedy confidence-sorted TP/FP/FN matching for one class at one threshold."""
    tp = fp = fn = 0
    for gt_by_cls, pred_by_cls in records:
        gts = gt_by_cls.get(cls_id, [])
        preds = sorted(
            (p for p in pred_by_cls.get(cls_id, []) if p[0] >= threshold),
            key=lambda item: item[0],
            reverse=True,
        )
        matched = set()
        img_tp = 0
        for _, pbox in preds:
            best_iou = 0.0
            best_j = -1
            for j, gbox in enumerate(gts):
                if j in matched:
                    continue
                iou = compute_iou_xyxy(pbox, gbox)
                if iou > best_iou:
                    best_iou = iou
                    best_j = j
            if best_iou >= iou_match and best_j >= 0:
                matched.add(best_j)
                img_tp += 1
        tp += img_tp
        fp += len(preds) - img_tp
        fn += len(gts) - img_tp

    precision = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def calibrate_thresholds_on_val(
    val_records: Sequence[Tuple[Dict[int, List[Sequence[float]]], Dict[int, List[Tuple[float, Sequence[float]]]]]],
    grid: Sequence[float] | None = None,
    iou_match: float = 0.50,
    min_threshold: float = 0.10,
) -> Tuple[Dict[str, float], Dict[str, List[Dict[str, float]]]]:
    """
    Sweep confidence thresholds per class on the FULL validation split to maximize F1.
    Returns (best_thresholds_by_code, full_sweep_table_by_code).
    """
    thresholds = list(grid) if grid is not None else [round(0.10 + 0.025 * i, 3) for i in range(25)]
    thresholds = [t for t in thresholds if t >= min_threshold]
    best_thresholds: Dict[str, float] = {}
    sweep: Dict[str, List[Dict[str, float]]] = {}

    for cls_id in sorted(CLASSES):
        code = CLASSES[cls_id].code
        rows = []
        best_score = (-1.0, -1.0, 0.25)  # (f1, precision, threshold)
        for thr in thresholds:
            metrics = evaluate_class_at_threshold(val_records, cls_id, thr, iou_match=iou_match)
            row = {"threshold": thr, **metrics}
            rows.append(row)
            cand = (metrics["f1"], metrics["precision"], thr)
            if cand > best_score:
                best_score = cand
        sweep[code] = rows
        best_thresholds[code] = float(best_score[2])

    return best_thresholds, sweep


def operational_confusion_matrix(
    records: Sequence[Tuple[Dict[int, List[Sequence[float]]], Dict[int, List[Tuple[float, Sequence[float]]]]]],
    thresholds_by_code: Mapping[str, float],
    iou_match: float = 0.45,
) -> Dict[str, object]:
    """
    Compute a REAL operational confusion matrix using per-class val-calibrated thresholds
    (NOT conf=0.001!). Layout: matrix[true_idx][pred_idx], where index 4 = background (FN/FP).
    """
    n_cls = len(CLASS_CODES)
    labels = [*CLASS_CODES, "background"]
    mat = np.zeros((n_cls + 1, n_cls + 1), dtype=int)

    for gt_by_cls, pred_by_cls in records:
        flat_gt: List[Tuple[int, Sequence[float]]] = []
        for c_id, boxes in gt_by_cls.items():
            if c_id in CLASSES:
                for b in boxes:
                    flat_gt.append((c_id, b))

        flat_pred: List[Tuple[int, float, Sequence[float]]] = []
        for c_id, preds in pred_by_cls.items():
            if c_id not in CLASSES:
                continue
            thr = float(thresholds_by_code.get(CLASSES[c_id].code, 0.25))
            for conf, box in preds:
                if conf >= thr:
                    flat_pred.append((c_id, float(conf), box))

        flat_pred.sort(key=lambda item: item[1], reverse=True)
        matched_gt = set()

        for p_cls, _, p_box in flat_pred:
            best_iou = 0.0
            best_idx = -1
            for gi, (_, g_box) in enumerate(flat_gt):
                if gi in matched_gt:
                    continue
                iou = compute_iou_xyxy(p_box, g_box)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = gi
            if best_iou >= iou_match and best_idx >= 0:
                g_cls = flat_gt[best_idx][0]
                mat[g_cls, p_cls] += 1
                matched_gt.add(best_idx)
            else:
                mat[n_cls, p_cls] += 1  # False positive on background

        for gi, (g_cls, _) in enumerate(flat_gt):
            if gi not in matched_gt:
                mat[g_cls, n_cls] += 1  # False negative (missed defect)

    return {"labels": labels, "matrix": mat.tolist()}


def healthy_road_fp_stats(
    records: Sequence[Tuple[Dict[int, List[Sequence[float]]], Dict[int, List[Tuple[float, Sequence[float]]]]]],
    thresholds_by_code: Mapping[str, float],
) -> Dict[str, float]:
    """Measure false positives on truly negative (healthy road, 0 GT boxes) images."""
    neg_images = 0
    false_alarm_images = 0
    total_fp = 0
    fp_by_class = {code: 0 for code in CLASS_CODES}

    for gt_by_cls, pred_by_cls in records:
        if sum(len(v) for v in gt_by_cls.values()) > 0:
            continue
        neg_images += 1
        img_fp = 0
        for c_id, preds in pred_by_cls.items():
            if c_id not in CLASSES:
                continue
            code = CLASSES[c_id].code
            thr = float(thresholds_by_code.get(code, 0.25))
            count = sum(1 for conf, _ in preds if conf >= thr)
            fp_by_class[code] += count
            img_fp += count
        total_fp += img_fp
        if img_fp > 0:
            false_alarm_images += 1

    if neg_images == 0:
        return {
            "negative_images": 0,
            "false_alarm_images": 0,
            "false_alarm_rate": None,
            "fp_per_image": None,
            "fp_by_class": fp_by_class,
        }
    return {
        "negative_images": neg_images,
        "false_alarm_images": false_alarm_images,
        "false_alarm_rate": round(false_alarm_images / float(neg_images), 4),
        "fp_per_image": round(total_fp / float(neg_images), 4),
        "fp_by_class": fp_by_class,
    }


def compute_protocol_score(
    map50_95: float,
    recall_d40: float,
    latency_ms_b1: float,
    d40_weight: float = 0.20,
    latency_budget_ms: float = 50.0,
    latency_penalty_per_ms: float = 0.002,
) -> float:
    """
    A-priori selection rule defined in configs/experiments.yaml:
        Score = mAP50:95 + 0.20 * Recall_D40 - 0.002 * max(0, Latency_ms - 50)
    """
    penalty = latency_penalty_per_ms * max(0.0, float(latency_ms_b1) - float(latency_budget_ms))
    return round(float(map50_95) + d40_weight * float(recall_d40) - penalty, 4)
