"""Typed, JSON-serializable data contracts shared across CLI, eval, video, and UI."""

from dataclasses import asdict, dataclass
import json
from typing import Any, Dict, List, Optional, Tuple


class RoadVisionError(Exception):
    """Base exception for RoadVision AI v2."""


class ImageValidationError(RoadVisionError):
    """Raised when an input image is missing, unsupported, corrupted, or oversized."""


class ModelLoadError(RoadVisionError):
    """Raised when model weights cannot be loaded or have incompatible classes."""


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_code: str
    label_en: str
    label_fr: str
    confidence: float
    bbox_xyxy: Tuple[int, int, int, int]
    bbox_norm_xyxy: Tuple[float, float, float, float]
    area_px: int
    lane_zone: str  # "left" | "center" | "right"
    track_id: Optional[int] = None


@dataclass(frozen=True)
class InspectionResult:
    image_id: str
    source_path: Optional[str]
    model_name: str
    model_family: str
    device: str
    imgsz: int
    resolution_wh: Tuple[int, int]
    detections: Tuple[Detection, ...]
    class_counts: Dict[str, int]
    thresholds_used: Dict[str, float]
    iou_threshold: float
    damaged_area_pct: float  # Union-mask area (no overlap double-counting)
    priority_index: float  # Transparent 0-100 visual heuristic (100 = cleanest)
    inference_ms: float
    fps_equivalent: float
    tta_enabled: bool = False

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["num_detections"] = len(self.detections)
        return payload

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)


@dataclass(frozen=True)
class TrackedDefect:
    track_id: int
    class_id: int
    class_code: str
    label_en: str
    first_frame: int
    last_frame: int
    frames_seen: int
    max_confidence: float
    peak_area_pct: float
    lane_zone: str
    best_frame_idx: int
    best_crop_path: Optional[str] = None
    # Optional GPS coordinates (only populated if real GPX/CSV provided or explicitly flagged simulated)
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    gps_is_simulated: bool = False


@dataclass(frozen=True)
class VideoInspectionSummary:
    video_name: str
    model_name: str
    device: str
    imgsz: int
    total_frames_processed: int
    source_fps: float
    frame_stride: int
    processing_seconds: float
    avg_inference_ms: float
    unique_defects: Tuple[TrackedDefect, ...]
    unique_counts_by_class: Dict[str, int]
    raw_frame_detections_total: int
    output_video_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)
