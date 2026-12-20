"""
RoadVision AI v2 — Programmatic, 100% Honest Error Analysis Gallery
===================================================================
Extracts REAL worst errors directly from the locked test split (never hardcoded!):
  - False Negatives (missed D40 potholes & cracks)
  - False Positives (highest-confidence mistakes on healthy or background areas)
  - Class Confusions (localized box with IoU >= 0.45 but wrong damage class)

Renders Ground Truth (GREEN) vs Prediction (RED) side-by-side cards and writes errors.csv.
"""

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from roadvision.detector import RoadDamageDetector
from roadvision.io_utils import read_image_bgr, write_image_bgr
from roadvision.metrics import compute_iou_xyxy
from roadvision.taxonomy import CLASSES


def load_gt_xyxy(lbl_path: Path, w: int, h: int) -> List[Tuple[int, List[float]]]:
    out = []
    if not lbl_path.exists():
        return out
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid = int(float(parts[0]))
        xc, yc, bw, bh = map(float, parts[1:5])
        out.append((cid, [(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h]))
    return out


def render_gt_vs_pred_card(
    img_bgr: np.ndarray,
    gt_boxes: List[Tuple[int, List[float]]],
    pred_boxes: List[Tuple[int, float, List[float]]],
    title: str,
) -> np.ndarray:
    left = img_bgr.copy()
    right = img_bgr.copy()
    for cid, b in gt_boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        cv2.rectangle(left, (x1, y1), (x2, y2), (46, 204, 113), 2)
        cv2.putText(left, f"GT:{CLASSES[cid].code}", (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (46, 204, 113), 2)

    for cid, conf, b in pred_boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        cv2.rectangle(right, (x1, y1), (x2, y2), (60, 76, 231), 2)
        cv2.putText(right, f"{CLASSES[cid].code} {conf:.2f}", (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 76, 231), 2)

    h, w = img_bgr.shape[:2]
    pair = np.hstack([left, right])
    header = np.full((42, w * 2, 3), (20, 24, 30), dtype=np.uint8)
    cv2.putText(header, f"{title}   |   LEFT: Ground Truth (Green)   |   RIGHT: Prediction (Red)", (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 247, 250), 1, cv2.LINE_AA)
    return np.vstack([header, pair])


def main() -> None:
    parser = argparse.ArgumentParser(description="Build real GT-vs-Pred error gallery from locked test split.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data-yaml", type=Path, default=ROOT / "data" / "processed" / "yamls" / "data_multicountry.yaml")
    parser.add_argument("--metrics-json", type=Path, default=ROOT / "results" / "metrics.json")
    parser.add_argument("--exp-id", required=True)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "error_analysis")
    parser.add_argument("--per-category", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    # Load val-calibrated thresholds from metrics.json (no test tuning!)
    thresholds = {c.code: 0.25 for c in CLASSES.values()}
    if args.metrics_json.exists():
        data = json.loads(args.metrics_json.read_text(encoding="utf-8"))
        exp = data.get("experiments", {}).get(args.exp_id)
        if exp and "calibrated_thresholds" in exp:
            thresholds = exp["calibrated_thresholds"]

    ds_root = Path(yaml.safe_load(args.data_yaml.read_text(encoding="utf-8"))["path"])
    img_dir = ds_root / "images" / "test"
    lbl_dir = ds_root / "labels" / "test"
    detector = RoadDamageDetector(args.weights, device=args.device, imgsz=args.imgsz, class_thresholds=thresholds)

    fn_cases = []
    fp_cases = []
    conf_cases = []

    for img_p in sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}):
        bgr = read_image_bgr(img_p)
        h, w = bgr.shape[:2]
        gts = load_gt_xyxy(lbl_dir / f"{img_p.stem}.txt", w, h)
        raw, _ = detector.predict_raw(bgr, conf_floor=min(thresholds.values()), imgsz=args.imgsz)
        preds = [
            (cid, conf, list(box))
            for cid, conf, box in raw
            if cid in CLASSES and conf >= thresholds[CLASSES[cid].code]
        ]
        preds.sort(key=lambda x: x[1], reverse=True)

        matched_gt = set()
        for p_cls, p_conf, p_box in preds:
            best_iou, best_gi = 0.0, -1
            for gi, (_, g_box) in enumerate(gts):
                if gi in matched_gt:
                    continue
                iou = compute_iou_xyxy(p_box, g_box)
                if iou > best_iou:
                    best_iou, best_gi = iou, gi
            if best_iou >= 0.45 and best_gi >= 0:
                g_cls = gts[best_gi][0]
                matched_gt.add(best_gi)
                if g_cls != p_cls:
                    conf_cases.append({
                        "type": "class_confusion",
                        "sample_id": img_p.stem,
                        "image_path": str(img_p),
                        "gt_class": CLASSES[g_cls].code,
                        "pred_class": CLASSES[p_cls].code,
                        "confidence": round(p_conf, 3),
                        "iou": round(best_iou, 3),
                        "score": p_conf,
                        "gts": gts,
                        "preds": preds,
                    })
            else:
                fp_cases.append({
                    "type": "healthy_road_fp" if not gts else "false_positive",
                    "sample_id": img_p.stem,
                    "image_path": str(img_p),
                    "gt_class": "NONE" if not gts else ";".join(sorted({CLASSES[g[0]].code for g in gts})),
                    "pred_class": CLASSES[p_cls].code,
                    "confidence": round(p_conf, 3),
                    "iou": round(best_iou, 3),
                    "score": p_conf + (0.25 if not gts else 0.0),
                    "gts": gts,
                    "preds": preds,
                })

        for gi, (g_cls, g_box) in enumerate(gts):
            if gi not in matched_gt:
                # Prioritize missed D40 potholes
                fn_cases.append({
                    "type": "false_negative",
                    "sample_id": img_p.stem,
                    "image_path": str(img_p),
                    "gt_class": CLASSES[g_cls].code,
                    "pred_class": "MISSED",
                    "confidence": 0.0,
                    "iou": 0.0,
                    "score": 2.0 if g_cls == 3 else (1.0 if g_cls == 2 else 0.5),
                    "gts": gts,
                    "preds": preds,
                })

    selected = []
    for bucket_name, bucket in [("false_negative", fn_cases), ("false_positive", fp_cases), ("class_confusion", conf_cases)]:
        bucket.sort(key=lambda r: r["score"], reverse=True)
        seen = set()
        kept = []
        for item in bucket:
            if item["sample_id"] in seen:
                continue
            seen.add(item["sample_id"])
            kept.append(item)
            if len(kept) >= args.per_category:
                break
        selected.extend(kept)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_rows = []
    for idx, item in enumerate(selected, start=1):
        img_bgr = read_image_bgr(Path(item["image_path"]))
        title = f"[{item['type'].upper()}] {item['sample_id']} | GT={item['gt_class']} Pred={item['pred_class']} (conf={item['confidence']:.2f}, iou={item['iou']:.2f})"
        card = render_gt_vs_pred_card(img_bgr, item["gts"], item["preds"], title)
        out_img = args.out_dir / f"{idx:02d}_{item['type']}_{item['sample_id']}.jpg"
        write_image_bgr(out_img, card)
        csv_rows.append({
            "rank": idx,
            "error_type": item["type"],
            "sample_id": item["sample_id"],
            "gt_class": item["gt_class"],
            "pred_class": item["pred_class"],
            "confidence": item["confidence"],
            "iou": item["iou"],
            "card_file": out_img.name,
        })

    pd.DataFrame(csv_rows).to_csv(args.out_dir / "errors.csv", index=False)
    print(f"[+] Saved {len(csv_rows)} real GT-vs-Pred cards to {args.out_dir}")


if __name__ == "__main__":
    main()
