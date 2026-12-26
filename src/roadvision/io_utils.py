"""Unicode-safe image I/O, validation, geometry helpers, and visual annotation."""

from pathlib import Path
from typing import Iterable, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from .contracts import Detection, ImageValidationError, InspectionResult
from .taxonomy import ALLOWED_IMAGE_EXTENSIONS, CLASSES, MAX_IMAGE_BYTES


def validate_image_path(path: Union[str, Path]) -> Path:
    p = Path(path)
    if not p.exists():
        raise ImageValidationError(f"Image file does not exist: {p}")
    if not p.is_file():
        raise ImageValidationError(f"Path is not a regular file: {p}")
    if p.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
        raise ImageValidationError(
            f"Unsupported extension '{p.suffix}'. Allowed: {sorted(ALLOWED_IMAGE_EXTENSIONS)}"
        )
    size = p.stat().st_size
    if size == 0:
        raise ImageValidationError(f"Image file is empty (0 bytes): {p}")
    if size > MAX_IMAGE_BYTES:
        raise ImageValidationError(
            f"Image exceeds {MAX_IMAGE_BYTES // (1024 * 1024)} MB limit: {p}"
        )
    return p


def read_image_bgr(path: Union[str, Path]) -> np.ndarray:
    """Unicode-safe image loader (works on Windows paths with accented characters)."""
    p = validate_image_path(path)
    data = np.fromfile(str(p), dtype=np.uint8)
    if data.size == 0:
        raise ImageValidationError(f"Could not read bytes from: {p}")
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ImageValidationError(f"Corrupted or unreadable image: {p}")
    return img


def write_image_bgr(path: Union[str, Path], img_bgr: np.ndarray) -> Path:
    """Unicode-safe image writer."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix.lower() or ".jpg"
    ok, buf = cv2.imencode(ext, img_bgr)
    if not ok:
        raise IOError(f"Failed to encode image as '{ext}' for: {p}")
    buf.tofile(str(p))
    return p


def coerce_to_bgr(
    image_input: Union[str, Path, np.ndarray, Image.Image],
) -> Tuple[np.ndarray, str]:
    """Convert path, PIL Image, or ndarray into a clean BGR uint8 array + image_id."""
    if isinstance(image_input, (str, Path)):
        p = Path(image_input)
        return read_image_bgr(p), p.stem

    if isinstance(image_input, Image.Image):
        rgb = np.asarray(image_input.convert("RGB"), dtype=np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), "pil_image"

    if isinstance(image_input, np.ndarray):
        if image_input.size == 0 or image_input.ndim < 2:
            raise ImageValidationError("Empty or invalid numpy image array.")
        arr = image_input
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR), "numpy_array"
        if arr.shape[2] == 4:
            return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR), "numpy_array"
        if arr.shape[2] == 3:
            return arr.copy(), "numpy_array"
        raise ImageValidationError(f"Unsupported channel count: {arr.shape[2]}")

    raise ImageValidationError(f"Unsupported image input type: {type(image_input).__name__}")


def lane_zone_for_box(bbox_xyxy: Sequence[float], img_w: int) -> str:
    if img_w <= 0:
        return "center"
    xc = (float(bbox_xyxy[0]) + float(bbox_xyxy[2])) / 2.0
    if xc < img_w / 3.0:
        return "left"
    if xc > (2.0 * img_w) / 3.0:
        return "right"
    return "center"


def union_damaged_area_pct(
    boxes_xyxy: Iterable[Sequence[int]], img_w: int, img_h: int
) -> float:
    """Exact pixel-union bounding-box coverage % (never double-counts overlapping boxes)."""
    if img_w <= 0 or img_h <= 0:
        return 0.0
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    for x1, y1, x2, y2 in boxes_xyxy:
        cx1 = max(0, min(int(x1), img_w))
        cy1 = max(0, min(int(y1), img_h))
        cx2 = max(0, min(int(x2), img_w))
        cy2 = max(0, min(int(y2), img_h))
        if cx2 > cx1 and cy2 > cy1:
            mask[cy1:cy2, cx1:cx2] = 1
    covered = int(mask.sum())
    return round((covered / float(img_w * img_h)) * 100.0, 2)


def compute_priority_index(detections: Sequence[Detection], damaged_area_pct: float) -> float:
    """
    Transparent 0-100 visual maintenance priority heuristic (100 = no damage detected).
    Weights each detection by class hazard * (0.5 + 0.5 * confidence) plus a capped area term.
    Explicitly NOT a certified ASTM D6433 engineering PCI measurement.
    """
    if not detections:
        return 100.0
    penalty = 0.0
    for det in detections:
        meta = CLASSES.get(det.class_id)
        weight = meta.hazard_weight if meta else 5.0
        penalty += weight * (0.5 + 0.5 * det.confidence)
    # Mild spatial extent adjustment capped at 15 pts
    penalty += min(15.0, damaged_area_pct * 0.5)
    return round(max(0.0, min(100.0, 100.0 - penalty)), 1)


def draw_detections(
    bgr_img: np.ndarray,
    detections: Sequence[Detection],
    header_text: str | None = None,
) -> np.ndarray:
    """Render clean bounding boxes, confidence labels, and optional translucent header."""
    canvas = bgr_img.copy()
    h, w = canvas.shape[:2]

    if detections:
        overlay = canvas.copy()
        for det in detections:
            x1, y1, x2, y2 = det.bbox_xyxy
            cv2.rectangle(overlay, (x1, y1), (x2, y2), CLASSES[det.class_id].color_bgr, -1)
        cv2.addWeighted(overlay, 0.16, canvas, 0.84, 0, canvas)

    thickness = max(2, int(round(min(h, w) / 260)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.45, min(0.85, min(h, w) / 1000.0))
    txt_thick = max(1, thickness // 2)

    for det in detections:
        x1, y1, x2, y2 = det.bbox_xyxy
        color = CLASSES[det.class_id].color_bgr
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        prefix = f"#{det.track_id} " if det.track_id is not None else ""
        cls_name = CLASSES[det.class_id].name_en
        label = f"{prefix}{cls_name} ({det.class_code}) {det.confidence * 100:.0f}%"
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, txt_thick)
        by1 = max(0, y1 - th - baseline - 6)
        by2 = by1 + th + baseline + 6
        bx1 = max(0, min(x1, w - tw - 10))
        bx2 = min(w, bx1 + tw + 10)
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), color, -1)
        cv2.putText(
            canvas,
            label,
            (bx1 + 5, by2 - baseline - 3),
            font,
            font_scale,
            (255, 255, 255),
            txt_thick,
            cv2.LINE_AA,
        )

    if header_text:
        banner_h = max(32, int(h * 0.055))
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (w, banner_h), (18, 22, 28), -1)
        cv2.addWeighted(overlay, 0.80, canvas, 0.20, 0, canvas)
        cv2.putText(
            canvas,
            header_text,
            (10, int(banner_h * 0.68)),
            font,
            max(0.42, min(0.70, min(h, w) / 1200.0)),
            (245, 247, 250),
            1,
            cv2.LINE_AA,
        )
    return canvas


def format_header(result: InspectionResult) -> str:
    counts = " ".join(f"{k}:{v}" for k, v in result.class_counts.items() if v > 0) or "clean"
    return (
        f"RoadVision v2 [{result.model_name}] | {len(result.detections)} det ({counts}) | "
        f"{result.inference_ms:.1f} ms ({result.fps_equivalent:.1f} FPS)"
    )
