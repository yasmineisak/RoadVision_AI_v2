"""
RoadVision AI v2 — Canonical Single-GPU Evaluator
=================================================
Produces ONE trustworthy results/metrics.json record per experiment:
  1. Official COCO-style mAP@50 & mAP@50:95 + per-class AP on locked test_mc.
  2. Per-country breakdown (US, India, Japan) & zero-shot unseen country (Czech).
  3. Isolated OOD Kaggle Potholes D40 stress test (never blended into main score).
  4. Per-class threshold calibration on the FULL val split (never test!).
  5. REAL operational P/R/F1, confusion matrix, and healthy-road FP/image at val thresholds.
  6. Fair batch=1 latency (median + p95 ms after 20 warmups), peak VRAM, params, MB.
"""

import argparse
import json
from pathlib import Path
import platform
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from roadvision.detector import RoadDamageDetector
from roadvision.io_utils import read_image_bgr
from roadvision.metrics import (
    calibrate_thresholds_on_val,
    compute_protocol_score,
    evaluate_class_at_threshold,
    healthy_road_fp_stats,
    operational_confusion_matrix,
)
from roadvision.taxonomy import CLASS_CODES, CLASSES


def load_yolo_gt(lbl_path: Path, img_w: int, img_h: int) -> Dict[int, List[List[float]]]:
    gt: Dict[int, List[List[float]]] = {cid: [] for cid in CLASSES}
    if not lbl_path.exists():
        return gt
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid = int(float(parts[0]))
        if cid not in gt:
            continue
        xc, yc, bw, bh = map(float, parts[1:5])
        gt[cid].append([
            (xc - bw / 2.0) * img_w,
            (yc - bh / 2.0) * img_h,
            (xc + bw / 2.0) * img_w,
            (yc + bh / 2.0) * img_h,
        ])
    return gt


def cache_split_predictions(
    detector: RoadDamageDetector,
    dataset_root: Path,
    split: str,
    imgsz: int,
    tta: bool = False,
) -> List[Tuple[Dict[int, List[List[float]]], Dict[int, List[Tuple[float, Tuple[float, float, float, float]]]]]]:
    img_dir = dataset_root / "images" / split
    lbl_dir = dataset_root / "labels" / split
    img_paths = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    records = []
    for p in tqdm(img_paths, desc=f"Caching {dataset_root.name}/{split}"):
        bgr = read_image_bgr(p)
        h, w = bgr.shape[:2]
        gt = load_yolo_gt(lbl_dir / f"{p.stem}.txt", w, h)
        raw, _ = detector.predict_raw(bgr, conf_floor=0.05, imgsz=imgsz, tta=tta)
        pred_by_cls: Dict[int, List[Tuple[float, Tuple[float, float, float, float]]]] = {cid: [] for cid in CLASSES}
        for cid, conf, box in raw:
            if cid in pred_by_cls:
                pred_by_cls[cid].append((conf, box))
        records.append((gt, pred_by_cls))
    return records


def run_ultralytics_val(detector: RoadDamageDetector, yaml_path: Path, split: str, imgsz: int, tta: bool) -> Dict[str, object]:
    m = detector.model.val(
        data=str(yaml_path),
        split=split,
        imgsz=imgsz,
        augment=tta,
        device=detector.device,
        verbose=False,
        plots=False,
    )
    per_class = {}
    if hasattr(m.box, "ap_class_index") and m.box.ap_class_index is not None:
        for i, cid in enumerate(m.box.ap_class_index):
            cid_int = int(cid)
            if cid_int in CLASSES:
                code = CLASSES[cid_int].code
                per_class[code] = {
                    "ap50": round(float(m.box.ap50[i]), 4),
                    "ap50_95": round(float(m.box.ap[i]), 4),
                    "precision": round(float(m.box.p[i]), 4),
                    "recall": round(float(m.box.r[i]), 4),
                }
    return {
        "precision": round(float(m.box.mp), 4),
        "recall": round(float(m.box.mr), 4),
        "map50": round(float(m.box.map50), 4),
        "map50_95": round(float(m.box.map), 4),
        "per_class": per_class,
    }


def benchmark_latency_b1(detector: RoadDamageDetector, imgsz: int, warmup: int = 20, runs: int = 100) -> Dict[str, object]:
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    is_cuda = detector.device.startswith("cuda") and torch.cuda.is_available()
    if is_cuda:
        torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        detector.predict_raw(dummy, conf_floor=0.25, imgsz=imgsz)
    if is_cuda:
        torch.cuda.synchronize()

    latencies: List[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        detector.model.predict(
            source=dummy,
            conf=0.25,
            iou=detector.iou_threshold,
            imgsz=imgsz,
            device=detector.device,
            verbose=False,
        )
        if is_cuda:
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies)
    gpu_name = torch.cuda.get_device_name(0) if is_cuda else f"CPU ({platform.processor() or platform.machine()})"
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if is_cuda else None
    params_m = round(sum(p.numel() for p in detector.model.model.parameters()) / 1e6, 2)
    return {
        "device_label": gpu_name,
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "fps_median": round(1000.0 / max(float(np.median(arr)), 1e-3), 1),
        "peak_vram_mb": peak_vram_mb,
        "params_m": params_m,
        "checkpoint_mb": round(detector.weights_path.stat().st_size / (1024 ** 2), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Canonical single-GPU evaluator for RoadVision AI v2.")
    parser.add_argument("--exp-id", required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--yamls-dir", type=Path, default=ROOT / "data" / "processed" / "yamls")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out-json", type=Path, default=ROOT / "results" / "metrics.json")
    parser.add_argument("--experiments-cfg", type=Path, default=ROOT / "configs" / "experiments.yaml")
    parser.add_argument("--label", default="")
    args = parser.parse_args()

    detector = RoadDamageDetector(args.weights, device=args.device, imgsz=args.imgsz)
    mc_yaml = args.yamls_dir / "data_multicountry.yaml"
    mc_root = Path(yaml.safe_load(mc_yaml.read_text(encoding="utf-8"))["path"])

    # 1. Calibrate per-class thresholds on FULL val split (never test!)
    val_records = cache_split_predictions(detector, mc_root, "val", args.imgsz, tta=args.tta)
    calibrated_thr, _ = calibrate_thresholds_on_val(val_records, iou_match=0.50, min_threshold=0.10)
    print(f"[+] Val-calibrated thresholds (full val, n={len(val_records)}): {calibrated_thr}")

    # 2. Official COCO-style metrics on locked test_mc
    test_mc_map = run_ultralytics_val(detector, mc_yaml, "test", args.imgsz, args.tta)

    # 3. Real operational metrics + confusion matrix + healthy-road FP on locked test_mc
    test_records = cache_split_predictions(detector, mc_root, "test", args.imgsz, tta=args.tta)
    op_by_class = {
        CLASSES[cid].code: evaluate_class_at_threshold(test_records, cid, calibrated_thr[CLASSES[cid].code])
        for cid in sorted(CLASSES)
    }
    op_cm = operational_confusion_matrix(test_records, calibrated_thr, iou_match=0.45)
    neg_fp = healthy_road_fp_stats(test_records, calibrated_thr)

    # 4. Per-country breakdown
    per_country: Dict[str, Dict[str, object]] = {}
    for p in sorted(args.yamls_dir.glob("eval_test_*.yaml")):
        country_key = p.stem.replace("eval_test_", "")
        per_country[country_key] = run_ultralytics_val(detector, p, "test", args.imgsz, args.tta)

    # 5. Zero-shot unseen country (e.g., Czech)
    zero_shot: Dict[str, Dict[str, object]] = {}
    for p in sorted(args.yamls_dir.glob("eval_zeroshot_*.yaml")):
        country_key = p.stem.replace("eval_zeroshot_", "")
        zs_map = run_ultralytics_val(detector, p, "test", args.imgsz, args.tta)
        zs_root = Path(yaml.safe_load(p.read_text(encoding="utf-8"))["path"])
        zs_recs = cache_split_predictions(detector, zs_root, "test", args.imgsz, tta=args.tta)
        zs_neg = healthy_road_fp_stats(zs_recs, calibrated_thr)
        zero_shot[country_key] = {**zs_map, "healthy_road_fp": zs_neg}

    # 6. Isolated OOD Kaggle Potholes stress test (D40 only!)
    ood_kaggle: Optional[Dict[str, object]] = None
    ood_yaml = args.yamls_dir / "eval_ood_kaggle.yaml"
    if ood_yaml.exists():
        ood_map = run_ultralytics_val(detector, ood_yaml, "test", args.imgsz, args.tta)
        ood_kaggle = ood_map["per_class"].get("D40", ood_map)

    # 7. Standardized batch=1 latency & VRAM
    efficiency = benchmark_latency_b1(detector, args.imgsz)

    # 8. Protocol Score on locked multi-country test set (strictly a priori)
    exp_cfg = yaml.safe_load(args.experiments_cfg.read_text(encoding="utf-8"))
    ps_cfg = exp_cfg["protocol_score"]
    d40_recall_op = float(op_by_class["D40"]["recall"])
    protocol_score = compute_protocol_score(
        map50_95=float(test_mc_map["map50_95"]),
        recall_d40=d40_recall_op,
        latency_ms_b1=float(efficiency["median_ms"]),
        d40_weight=float(ps_cfg["d40_recall_weight"]),
        latency_budget_ms=float(ps_cfg["latency_budget_ms"]),
        latency_penalty_per_ms=float(ps_cfg["latency_penalty_per_ms"]),
    )

    entry = {
        "exp_id": args.exp_id,
        "label": args.label or args.exp_id,
        "weights_file": args.weights.name,
        "model_family": detector.model_family,
        "imgsz": args.imgsz,
        "tta": bool(args.tta),
        "val_images_calibrated_on": len(val_records),
        "calibrated_thresholds": calibrated_thr,
        "test_multicountry": test_mc_map,
        "operational_test_metrics": op_by_class,
        "operational_confusion_matrix": op_cm,
        "healthy_road_fp": neg_fp,
        "per_country_test": per_country,
        "zero_shot_unseen": zero_shot,
        "ood_kaggle_d40": ood_kaggle,
        "efficiency": efficiency,
        "protocol_score": protocol_score,
    }

    # Merge idempotently into results/metrics.json
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    if args.out_json.exists():
        store = json.loads(args.out_json.read_text(encoding="utf-8"))
    else:
        store = {"schema_version": "2.0", "experiments": {}}
    store["experiments"][args.exp_id] = entry
    args.out_json.write_text(json.dumps(store, indent=2), encoding="utf-8")

    print("=" * 72)
    print(f"[DONE] {args.exp_id} | Protocol Score = {protocol_score:.4f}")
    print(f"  mAP@50={test_mc_map['map50']:.4f} | mAP@50:95={test_mc_map['map50_95']:.4f} | D40 op-Recall={d40_recall_op:.4f}")
    print(f"  Healthy-road FP/img={neg_fp['fp_per_image']} | False-alarm rate={neg_fp['false_alarm_rate']}")
    print(f"  Latency b=1 median={efficiency['median_ms']} ms (p95={efficiency['p95_ms']} ms) on {efficiency['device_label']}")
    print(f"  Saved to: {args.out_json}")
    print("=" * 72)


if __name__ == "__main__":
    main()
