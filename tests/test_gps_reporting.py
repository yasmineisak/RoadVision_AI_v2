import json
from pathlib import Path
import sys

import pandas as pd
import pytest

from roadvision.contracts import Detection, InspectionResult, TrackedDefect, VideoInspectionSummary
from roadvision.gps import GPSTrackError, parse_gps_csv, parse_gps_file, parse_gps_gpx
from roadvision.reporting import (
    build_video_html_report,
    image_result_to_csv,
    video_summary_to_csv,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from generate_report import generate_report


def test_parse_gps_csv_and_validation(tmp_path: Path):
    good = tmp_path / "route.csv"
    good.write_text("latitude,longitude\n48.8566,2.3522\n48.8600,2.3600\n", encoding="utf-8")
    pts = parse_gps_csv(good)
    assert len(pts) == 2
    assert pts[0] == pytest.approx((48.8566, 2.3522))

    bad_range = tmp_path / "bad.csv"
    bad_range.write_text("lat,lon\n120.0,2.0\n", encoding="utf-8")
    with pytest.raises(GPSTrackError):
        parse_gps_csv(bad_range)

    missing_cols = tmp_path / "nocol.csv"
    missing_cols.write_text("x,y\n1,2\n", encoding="utf-8")
    with pytest.raises(GPSTrackError):
        parse_gps_csv(missing_cols)


def test_parse_gps_gpx_and_dispatch(tmp_path: Path):
    gpx = tmp_path / "track.gpx"
    gpx.write_text(
        '<?xml version="1.0"?><gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1">'
        '<trk><trkseg><trkpt lat="33.5731" lon="-7.5898"/><trkpt lat="33.5800" lon="-7.6000"/></trkseg></trk></gpx>',
        encoding="utf-8",
    )
    pts = parse_gps_file(gpx)
    assert len(pts) == 2
    assert pts[1] == pytest.approx((33.58, -7.6))

    with pytest.raises(GPSTrackError):
        parse_gps_file(tmp_path / "bad.txt")

    malformed = tmp_path / "broken.gpx"
    malformed.write_text("<gpx><trkpt", encoding="utf-8")
    with pytest.raises(GPSTrackError):
        parse_gps_gpx(malformed)


def test_csv_and_html_report_builders():
    det = Detection(3, "D40", "Pothole", "Nid-de-poule", 0.88, (10, 20, 60, 70), (0.1, 0.2, 0.6, 0.7), 2500, "center")
    res = InspectionResult(
        "img_01", None, "exp02", "yolo", "cpu", 640, (100, 100),
        (det,), {"D00": 0, "D10": 0, "D20": 0, "D40": 1},
        {"D00": 0.25, "D10": 0.25, "D20": 0.25, "D40": 0.25},
        0.60, 25.0, 65.5, 18.2, 54.9,
    )
    img_csv = image_result_to_csv(res)
    assert "D40" in img_csv and "Immediate" in img_csv

    td = TrackedDefect(7, 3, "D40", "Pothole", 0, 12, 5, 0.91, 4.2, "left", 6, latitude=33.57, longitude=-7.59, gps_is_simulated=False)
    vid = VideoInspectionSummary(
        "road_clip.mp4", "exp02", "cpu", 640, 20, 25.0, 2, 4.5, 15.0,
        (td,), {"D00": 0, "D10": 0, "D20": 0, "D40": 1}, 5,
    )
    vid_csv = video_summary_to_csv(vid)
    assert "33.57" in vid_csv and "Pothole" in vid_csv
    html_out = build_video_html_report(vid)
    assert "Uploaded real GPS track" in html_out
    assert "not a certified ASTM D6433 PCI" in html_out
    assert "#7" in html_out


def test_generate_report_creates_markdown_and_all_figures(tmp_path: Path):
    def _exp(eid, fam, map50, map95, d40_rec, fp_img, lat, score, cz):
        return {
            "exp_id": eid,
            "model_family": fam,
            "imgsz": 640,
            "calibrated_thresholds": {"D00": 0.25, "D10": 0.20, "D20": 0.30, "D40": 0.22},
            "test_multicountry": {
                "map50": map50,
                "map50_95": map95,
                "per_class": {
                    c: {"ap50": map50, "ap50_95": map95} for c in ("D00", "D10", "D20", "D40")
                },
            },
            "operational_test_metrics": {
                c: {"precision": 0.7, "recall": d40_rec if c == "D40" else 0.6, "f1": 0.64}
                for c in ("D00", "D10", "D20", "D40")
            },
            "operational_confusion_matrix": {
                "labels": ["D00", "D10", "D20", "D40", "background"],
                "matrix": [
                    [50, 2, 1, 0, 5],
                    [3, 40, 0, 0, 4],
                    [1, 0, 20, 1, 2],
                    [0, 0, 1, 18, 3],
                    [4, 3, 2, 1, 0],
                ],
            },
            "healthy_road_fp": {"fp_per_image": fp_img, "negative_images": 50},
            "per_country_test": {
                "united_states": {"map50": map50},
                "india": {"map50": map50 - 0.03},
            },
            "zero_shot_unseen": {"czech": {"map50": cz}},
            "ood_kaggle_d40": {"ap50": 0.61},
            "efficiency": {"device_label": "Tesla T4", "median_ms": lat, "p95_ms": lat + 4.0},
            "protocol_score": score,
        }

    metrics_p = tmp_path / "metrics.json"
    metrics_p.write_text(json.dumps({
        "schema_version": "2.0",
        "experiments": {
            "exp01_us": _exp("exp01_us", "yolo", 0.45, 0.24, 0.30, 0.45, 19.0, 0.30, 0.22),
            "exp02_mc": _exp("exp02_mc", "yolo", 0.63, 0.36, 0.58, 0.14, 19.5, 0.476, 0.41),
        },
    }), encoding="utf-8")

    manifest_p = tmp_path / "dataset_manifest.json"
    manifest_p.write_text(json.dumps({
        "train_countries": ["United_States", "India"],
        "zero_shot_country": "Czech",
        "dedup": {"num_groups": 100, "exact_dupe_links": 1, "near_dupe_links": 3},
        "splits": {
            "mc_train": {"images": 70, "negative_images": 10, "boxes": {"D00": 40, "D10": 20, "D20": 10, "D40": 15}},
            "mc_val": {"images": 15, "negative_images": 2, "boxes": {"D00": 8, "D10": 4, "D20": 2, "D40": 3}},
            "mc_test": {"images": 15, "negative_images": 2, "boxes": {"D00": 8, "D10": 4, "D20": 2, "D40": 3}},
        },
    }), encoding="utf-8")

    logs_dir = tmp_path / "training_logs"
    (logs_dir / "exp02_mc").mkdir(parents=True)
    pd.DataFrame({"epoch": [1, 2, 3], "metrics/mAP50(B)": [0.2, 0.45, 0.63], "metrics/mAP50-95(B)": [0.1, 0.25, 0.36]}).to_csv(
        logs_dir / "exp02_mc" / "results.csv", index=False
    )
    err_csv = tmp_path / "errors.csv"
    pd.DataFrame([{"error_type": "false_negative", "sample_id": "s1"}]).to_csv(err_csv, index=False)

    figs_dir = tmp_path / "figures"
    out_md = tmp_path / "RESULTS.md"
    result_md = generate_report(metrics_p, manifest_p, logs_dir, err_csv, figs_dir, out_md)
    text = result_md.read_text(encoding="utf-8")
    assert "`exp02_mc`" in text
    assert "0.4760" in text
    assert "Czech" in text
    assert (figs_dir / "pareto_map_vs_latency.png").exists()
    assert (figs_dir / "per_country_and_zeroshot.png").exists()
    assert (figs_dir / "healthy_road_fp.png").exists()
    assert (figs_dir / "confusion_matrix_exp02_mc.png").exists()
    assert (figs_dir / "learning_curves.png").exists()
    assert (figs_dir / "dataset_class_distribution.png").exists()
