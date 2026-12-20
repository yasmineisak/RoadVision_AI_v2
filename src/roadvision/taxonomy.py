"""Single source of truth for the official 4-class RDD2022 damage taxonomy."""

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class DamageClass:
    class_id: int
    code: str
    name_en: str
    name_fr: str
    color_rgb: Tuple[int, int, int]
    color_bgr: Tuple[int, int, int]
    # Transparent heuristic weight for maintenance prioritization (NOT ASTM D6433 PCI)
    hazard_weight: float
    urgency_label: str
    action_hint: str


CLASSES: Dict[int, DamageClass] = {
    0: DamageClass(
        class_id=0,
        code="D00",
        name_en="Longitudinal Crack",
        name_fr="Fissure longitudinale",
        color_rgb=(46, 204, 113),
        color_bgr=(113, 204, 46),
        hazard_weight=4.0,
        urgency_label="Preventive (< 6 months)",
        action_hint="Crack sealing to limit water infiltration.",
    ),
    1: DamageClass(
        class_id=1,
        code="D10",
        name_en="Transverse Crack",
        name_fr="Fissure transversale",
        color_rgb=(52, 152, 219),
        color_bgr=(219, 152, 52),
        hazard_weight=6.0,
        urgency_label="Preventive (< 6 months)",
        action_hint="Clean and hot-pour seal before freeze/thaw cycles.",
    ),
    2: DamageClass(
        class_id=2,
        code="D20",
        name_en="Alligator Crack",
        name_fr="Faiencage (Alligator)",
        color_rgb=(243, 156, 18),
        color_bgr=(18, 156, 243),
        hazard_weight=12.0,
        urgency_label="Medium-term (< 3 months)",
        action_hint="Structural fatigue zone: inspect sub-base and plan resurfacing.",
    ),
    3: DamageClass(
        class_id=3,
        code="D40",
        name_en="Pothole",
        name_fr="Nid-de-poule",
        color_rgb=(231, 76, 60),
        color_bgr=(60, 76, 231),
        hazard_weight=25.0,
        urgency_label="Immediate (< 48 h)",
        action_hint="Safety hazard: cold/hot asphalt patching recommended.",
    ),
}

CLASS_ID_BY_CODE: Dict[str, int] = {meta.code: cid for cid, meta in CLASSES.items()}
CLASS_CODES = tuple(CLASSES[cid].code for cid in sorted(CLASSES))
ALLOWED_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
ALLOWED_VIDEO_EXTENSIONS = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm"})
MAX_IMAGE_BYTES = 50 * 1024 * 1024
