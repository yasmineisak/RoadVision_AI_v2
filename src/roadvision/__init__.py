"""RoadVision AI v2 — Multi-country road damage detection & video inspection."""

__version__ = "2.0.0"

from .taxonomy import CLASSES, CLASS_ID_BY_CODE, CLASS_CODES
from .contracts import Detection, InspectionResult, TrackedDefect, VideoInspectionSummary
from .detector import RoadDamageDetector

__all__ = [
    "__version__",
    "CLASSES",
    "CLASS_ID_BY_CODE",
    "CLASS_CODES",
    "Detection",
    "InspectionResult",
    "TrackedDefect",
    "VideoInspectionSummary",
    "RoadDamageDetector",
]
