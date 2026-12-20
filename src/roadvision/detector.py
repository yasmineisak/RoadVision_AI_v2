"""Clean, honest, single-model RoadDamageDetector (NO silent specialist fusion!)."""

from pathlib import Path
import time
from typing import Dict, List, Mapping, Optional, Tuple, Union

import numpy as np
from PIL import Image
import torch
from ultralytics import RTDETR, YOLO

from .contracts import Detection, InspectionResult, ModelLoadError
from .io_utils import (
    coerce_to_bgr,
    compute_priority_index,
    draw_detections,
    format_header,
    lane_zone_for_box,
    union_damaged_area_pct,
)
from .metrics import filter_predictions_by_class
from .taxonomy import CLASS_CODES, CLASSES


def resolve_device(requested: str = "auto") -> str:
    if requested == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return requested


def infer_model_family(weights_path: Path, explicit: str = "auto") -> str:
    req = explicit.lower()
    if req in {"rtdetr", "rt-detr"}:
        return "rtdetr"
    if req in {"yolo", "yolov8", "yolo11"}:
        return "yolo"
    name = weights_path.name.lower()
    if "rtdetr" in name or "detr" in name:
        return "rtdetr"
    return "yolo"


def _build_detection(
    cls_id: int,
    conf: float,
    raw_xyxy: Tuple[float, float, float, float],
    img_w: int,
    img_h: int,
    track_id: Optional[int] = None,
) -> Optional[Detection]:
    meta = CLASSES.get(cls_id)
    if meta is None:
        return None
    x1 = max(0, min(int(round(raw_xyxy[0])), img_w))
    y1 = max(0, min(int(round(raw_xyxy[1])), img_h))
    x2 = max(0, min(int(round(raw_xyxy[2])), img_w))
    y2 = max(0, min(int(round(raw_xyxy[3])), img_h))
    if x2 <= x1 or y2 <= y1:
        return None
    return Detection(
        class_id=cls_id,
        class_code=meta.code,
        label_en=meta.name_en,
        label_fr=meta.name_fr,
        confidence=round(float(conf), 4),
        bbox_xyxy=(x1, y1, x2, y2),
        bbox_norm_xyxy=(
            round(x1 / img_w, 4),
            round(y1 / img_h, 4),
            round(x2 / img_w, 4),
            round(y2 / img_h, 4),
        ),
        area_px=(x2 - x1) * (y2 - y1),
        lane_zone=lane_zone_for_box((x1, y1, x2, y2), img_w),
        track_id=track_id,
    )


class RoadDamageDetector:
    """
    Single-model detector for RDD2022 road damage classes (D00, D10, D20, D40).
    Explicitly validates class count, never hides a second model behind defaults,
    and applies exact per-class confidence thresholds.
    """

    def __init__(
        self,
        weights_path: Union[str, Path],
        model_family: str = "auto",
        device: str = "auto",
        imgsz: int = 640,
        iou_threshold: float = 0.60,
        class_thresholds: Optional[Mapping[str, float]] = None,
        strict_num_classes: bool = True,
    ) -> None:
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise ModelLoadError(f"Weights file not found: {self.weights_path}")

        self.device = resolve_device(device)
        self.model_family = infer_model_family(self.weights_path, model_family)
        self.model_name = self.weights_path.stem
        self.imgsz = int(imgsz)
        self.iou_threshold = float(iou_threshold)
        self.class_thresholds: Dict[str, float] = {
            code: 0.25 for code in CLASS_CODES
        }
        if class_thresholds:
            self.update_thresholds(class_thresholds)

        try:
            cls = RTDETR if self.model_family == "rtdetr" else YOLO
            self.model = cls(str(self.weights_path.resolve()))
        except Exception as exc:
            raise ModelLoadError(f"Failed to load {self.model_family} from {self.weights_path}: {exc}") from exc

        if strict_num_classes and hasattr(self.model, "names"):
            n_cls = len(self.model.names)
            if n_cls != len(CLASSES):
                raise ModelLoadError(
                    f"Expected {len(CLASSES)} classes ({CLASS_CODES}), but '{self.weights_path.name}' "
                    f"has {n_cls} classes: {dict(list(self.model.names.items())[:8])}"
                )

    def update_thresholds(self, overrides: Mapping[str, float]) -> None:
        for code, val in overrides.items():
            if code in self.class_thresholds:
                v = float(val)
                if not (0.0 < v <= 1.0):
                    raise ValueError(f"Threshold for {code} must be in (0, 1], got {v}")
                self.class_thresholds[code] = v

    def resolve_thresholds(self, overrides: Optional[Mapping[str, float]] = None) -> Dict[str, float]:
        merged = dict(self.class_thresholds)
        if overrides:
            for code, val in overrides.items():
                if code in merged and val is not None:
                    v = float(val)
                    if not (0.0 < v <= 1.0):
                        raise ValueError(f"Threshold for {code} must be in (0, 1], got {v}")
                    merged[code] = v
        return merged

    def predict_raw(
        self,
        img_bgr: np.ndarray,
        conf_floor: float = 0.001,
        iou: Optional[float] = None,
        imgsz: Optional[int] = None,
        tta: bool = False,
    ) -> Tuple[List[Tuple[int, float, Tuple[float, float, float, float]]], float]:
        """Run single forward pass and return raw (cls_id, conf, xyxy) tuples + elapsed ms."""
        t0 = time.perf_counter()
        results = self.model.predict(
            source=img_bgr,
            conf=float(conf_floor),
            iou=float(iou if iou is not None else self.iou_threshold),
            imgsz=int(imgsz if imgsz is not None else self.imgsz),
            augment=bool(tta),
            device=self.device,
            verbose=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        preds: List[Tuple[int, float, Tuple[float, float, float, float]]] = []
        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            xyxys = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            for b, c, cid in zip(xyxys, confs, clss):
                preds.append((int(cid), float(c), (float(b[0]), float(b[1]), float(b[2]), float(b[3]))))
        return preds, elapsed_ms

    def predict(
        self,
        image_input: Union[str, Path, np.ndarray, Image.Image],
        class_thresholds: Optional[Mapping[str, float]] = None,
        iou: Optional[float] = None,
        imgsz: Optional[int] = None,
        tta: bool = False,
        annotate: bool = True,
    ) -> Tuple[np.ndarray, InspectionResult]:
        bgr, img_id = coerce_to_bgr(image_input)
        h, w = bgr.shape[:2]
        thresholds = self.resolve_thresholds(class_thresholds)
        iou_t = float(iou if iou is not None else self.iou_threshold)
        size = int(imgsz if imgsz is not None else self.imgsz)

        raw_preds, elapsed_ms = self.predict_raw(
            bgr,
            conf_floor=min(thresholds.values()),
            iou=iou_t,
            imgsz=size,
            tta=tta,
        )
        filtered = filter_predictions_by_class(raw_preds, thresholds)

        detections: List[Detection] = []
        for cls_id, conf, xyxy in filtered:
            det = _build_detection(cls_id, conf, xyxy, w, h)
            if det is not None:
                detections.append(det)

        counts = {code: 0 for code in CLASS_CODES}
        for det in detections:
            counts[det.class_code] += 1

        area_pct = union_damaged_area_pct([d.bbox_xyxy for d in detections], w, h)
        priority = compute_priority_index(detections, area_pct)
        fps = 1000.0 / max(elapsed_ms, 1e-3)

        result = InspectionResult(
            image_id=img_id,
            source_path=str(image_input) if isinstance(image_input, (str, Path)) else None,
            model_name=self.model_name,
            model_family=self.model_family,
            device=self.device,
            imgsz=size,
            resolution_wh=(w, h),
            detections=tuple(detections),
            class_counts=counts,
            thresholds_used=thresholds,
            iou_threshold=iou_t,
            damaged_area_pct=area_pct,
            priority_index=priority,
            inference_ms=round(elapsed_ms, 2),
            fps_equivalent=round(fps, 1),
            tta_enabled=bool(tta),
        )
        annotated = draw_detections(bgr, detections, header_text=format_header(result)) if annotate else bgr
        return annotated, result
