import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from roadvision.contracts import Detection, ImageValidationError, InspectionResult
from roadvision.io_utils import (
    compute_priority_index,
    lane_zone_for_box,
    read_image_bgr,
    union_damaged_area_pct,
    write_image_bgr,
)
from roadvision.video import TrackAggregator, interpolate_gps


def test_union_damaged_area_does_not_double_count_overlap():
    # Two identical overlapping 50x50 boxes on a 100x100 image -> MUST be 25%, NOT 50%!
    pct = union_damaged_area_pct([(0, 0, 50, 50), (0, 0, 50, 50)], img_w=100, img_h=100)
    assert pct == pytest.approx(25.0)
    # Disjoint diagonal quarters -> 50%
    assert union_damaged_area_pct([(0, 0, 50, 50), (50, 50, 100, 100)], 100, 100) == pytest.approx(50.0)
    # Full left + right halves -> 100%
    assert union_damaged_area_pct([(0, 0, 50, 100), (50, 0, 100, 100)], 100, 100) == pytest.approx(100.0)


def test_unicode_windows_safe_image_io(tmp_path: Path):
    folder = tmp_path / "épreuves_chaussée"
    img = np.full((64, 96, 3), 123, dtype=np.uint8)
    out = write_image_bgr(folder / "fissure_été.png", img)
    loaded = read_image_bgr(out)
    assert loaded.shape == (64, 96, 3)
    assert int(loaded[0, 0, 0]) == 123


def test_image_validation_errors(tmp_path: Path):
    with pytest.raises(ImageValidationError):
        read_image_bgr(tmp_path / "missing.jpg")
    empty = tmp_path / "empty.jpg"
    empty.touch()
    with pytest.raises(ImageValidationError):
        read_image_bgr(empty)
    bad = tmp_path / "notes.txt"
    bad.write_text("hi", encoding="utf-8")
    with pytest.raises(ImageValidationError):
        read_image_bgr(bad)


def test_priority_index_and_lane_zone():
    assert lane_zone_for_box((0, 0, 20, 20), 300) == "left"
    assert lane_zone_for_box((140, 0, 160, 20), 300) == "center"
    assert lane_zone_for_box((260, 0, 290, 20), 300) == "right"

    assert compute_priority_index([], 0.0) == 100.0
    pothole = Detection(3, "D40", "Pothole", "Nid-de-poule", 1.0, (0, 0, 50, 50), (0, 0, 0.5, 0.5), 2500, "center")
    assert compute_priority_index([pothole], 10.0) == pytest.approx(70.0)


def test_track_aggregator_deduplicates_and_majority_votes(tmp_path: Path):
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    agg = TrackAggregator(min_frames_seen=2)

    # Track #7 seen across 3 frames (2x D40, 1x D20 flicker) -> counted ONCE as D40!
    d1 = Detection(3, "D40", "Pothole", "Nid-de-poule", 0.55, (10, 10, 40, 40), (0.1, 0.1, 0.4, 0.4), 900, "left", track_id=7)
    d2 = Detection(3, "D40", "Pothole", "Nid-de-poule", 0.85, (12, 12, 46, 46), (0.12, 0.12, 0.46, 0.46), 1156, "center", track_id=7)
    d3 = Detection(2, "D20", "Alligator Crack", "Faiencage", 0.40, (10, 10, 40, 40), (0.1, 0.1, 0.4, 0.4), 900, "left", track_id=7)
    # Track #9 seen only 1 frame (noise) -> dropped by min_frames_seen=2
    noise = Detection(0, "D00", "Longitudinal Crack", "Fissure", 0.30, (0, 0, 10, 10), (0, 0, 0.1, 0.1), 100, "left", track_id=9)

    agg.update(0, frame, [d1, noise])
    agg.update(2, frame, [d2])
    agg.update(4, frame, [d3])

    crops_dir = tmp_path / "crops"
    defects, counts = agg.finalize(
        crops_dir=crops_dir,
        gps_points=[(48.0, 2.0), (48.01, 2.02)],
        gps_is_simulated=True,
        total_frames=5,
    )
    assert agg.raw_detections_total == 4
    assert len(defects) == 1
    assert defects[0].track_id == 7
    assert defects[0].class_code == "D40"
    assert defects[0].max_confidence == pytest.approx(0.85)
    assert defects[0].lane_zone == "center"
    assert defects[0].gps_is_simulated is True
    assert defects[0].best_crop_path is not None and Path(defects[0].best_crop_path).exists()
    assert counts["D40"] == 1 and counts["D00"] == 0


def test_interpolate_gps_and_result_json():
    assert interpolate_gps([(0.0, 0.0), (10.0, 20.0)], 0.5) == (5.0, 10.0)
    res = InspectionResult(
        image_id="s1",
        source_path=None,
        model_name="exp02_yolo11m_multicountry",
        model_family="yolo",
        device="cpu",
        imgsz=640,
        resolution_wh=(640, 640),
        detections=(),
        class_counts={"D00": 0, "D10": 0, "D20": 0, "D40": 0},
        thresholds_used={"D00": 0.25, "D10": 0.25, "D20": 0.25, "D40": 0.25},
        iou_threshold=0.60,
        damaged_area_pct=0.0,
        priority_index=100.0,
        inference_ms=12.5,
        fps_equivalent=80.0,
    )
    parsed = json.loads(res.to_json())
    assert parsed["num_detections"] == 0
    assert parsed["model_name"] == "exp02_yolo11m_multicountry"
