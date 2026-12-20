"""
RoadVision AI v2 — Clean Interactive Inspection Dashboard (Streamlit)
=====================================================================
Four focused tabs driven strictly by real model outputs & results/metrics.json:
  1. Image Inspection  — Single model or side-by-side A/B model comparison
  2. Video Inspection  — ByteTrack tracking, deduplicated unique defects, crops & map
  3. Benchmarks        — 100% dynamic charts from results/metrics.json (no hardcoded numbers!)
  4. Error Analysis    — Auto-generated GT-vs-Pred cards from locked test set
"""

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from typing import Dict, List, Optional, Tuple

import altair as alt
import pandas as pd
from PIL import Image
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from roadvision.detector import RoadDamageDetector
from roadvision.gps import GPSTrackError, parse_gps_file
from roadvision.io_utils import coerce_to_bgr
from roadvision.reporting import (
    build_video_html_report,
    image_result_to_csv,
    video_summary_to_csv,
)
from roadvision.taxonomy import CLASS_CODES, CLASSES
from roadvision.video import inspect_video

WEIGHTS_DIR = ROOT / "weights"
METRICS_PATH = ROOT / "results" / "metrics.json"
ERRORS_DIR = ROOT / "results" / "error_analysis"
MANIFEST_PATH = ROOT / "results" / "dataset_manifest.json"

# Optional explicitly-labeled demo route waypoints (Paris loop placeholder if user toggles map preview)
DEMO_ROUTE_WAYPOINTS: List[Tuple[float, float]] = [
    (48.8566, 2.3522),
    (48.8584, 2.3565),
    (48.8602, 2.3610),
    (48.8615, 2.3660),
]

st.set_page_config(page_title="RoadVision AI v2", page_icon="🛣️", layout="wide")


@st.cache_resource(show_spinner=False)
def load_detector(weights_str: str, imgsz: int, mtime: float) -> RoadDamageDetector:
    return RoadDamageDetector(weights_str, imgsz=imgsz, device="auto")


def load_metrics() -> Dict[str, dict]:
    if not METRICS_PATH.exists():
        return {}
    return json.loads(METRICS_PATH.read_text(encoding="utf-8")).get("experiments", {})


def available_weights() -> List[Path]:
    if not WEIGHTS_DIR.exists():
        return []
    return sorted(WEIGHTS_DIR.glob("*.pt"))


def recommended_thresholds(exp_id: str, metrics: Dict[str, dict]) -> Dict[str, float]:
    exp = metrics.get(exp_id)
    if exp and "calibrated_thresholds" in exp:
        return {code: float(exp["calibrated_thresholds"].get(code, 0.25)) for code in CLASS_CODES}
    return {code: 0.25 for code in CLASS_CODES}


def render_sidebar(weights: List[Path], metrics: Dict[str, dict]):
    st.sidebar.title("RoadVision AI v2")
    st.sidebar.caption("Multi-country RDD2022 · Zero-shot eval · ByteTrack video")
    st.sidebar.divider()

    if not weights:
        st.sidebar.warning("No `.pt` weights found in `weights/`. Drop trained checkpoints there after running the Colab notebook.")
        return None, None, 640, {c: 0.25 for c in CLASS_CODES}, 0.60, False

    names = [w.name for w in weights]
    primary_name = st.sidebar.selectbox("Primary model", names, index=0)
    primary_path = WEIGHTS_DIR / primary_name
    exp_id = primary_path.stem

    ab_options = ["(None)"] + [n for n in names if n != primary_name]
    compare_name = st.sidebar.selectbox("Compare side-by-side (optional)", ab_options, index=0)
    compare_path = (WEIGHTS_DIR / compare_name) if compare_name != "(None)" else None

    default_imgsz = int(metrics.get(exp_id, {}).get("imgsz", 640))
    imgsz_opts = [480, 640, 960]
    imgsz = st.sidebar.select_slider(
        "Inference resolution",
        options=imgsz_opts,
        value=default_imgsz if default_imgsz in imgsz_opts else 640,
    )
    iou_thr = st.sidebar.slider("NMS IoU threshold", 0.30, 0.90, 0.60, 0.05)
    tta = st.sidebar.checkbox("Test-Time Augmentation (TTA)", value=False)

    st.sidebar.divider()
    st.sidebar.subheader("Per-class confidence thresholds")
    rec = recommended_thresholds(exp_id, metrics)
    use_val_defaults = st.sidebar.checkbox(
        "Use val-calibrated thresholds",
        value=exp_id in metrics,
        help="Applies F1-optimal thresholds calibrated on full val split. Uncheck to adjust sliders freely.",
    )
    if use_val_defaults:
        thresholds = rec
        st.sidebar.caption(
            "Active (locked to val): " + " | ".join(f"{k}={v:.3f}" for k, v in thresholds.items())
        )
    else:
        thresholds = {}
        for cid in sorted(CLASSES):
            code = CLASSES[cid].code
            thresholds[code] = st.sidebar.slider(
                f"{code} — {CLASSES[cid].name_en}",
                0.05,
                0.90,
                float(rec[code]),
                0.01,
            )

    return primary_path, compare_path, imgsz, thresholds, iou_thr, tta


def main() -> None:
    metrics = load_metrics()
    weights = available_weights()
    primary_path, compare_path, imgsz, thresholds, iou_thr, tta = render_sidebar(weights, metrics)

    st.title("RoadVision AI v2")
    tab_img, tab_vid, tab_bench, tab_err = st.tabs([
        "Image Inspection",
        "Video Inspection (ByteTrack)",
        "Verified Benchmarks",
        "Error Analysis",
    ])

    # ------------------------------------------------------------------ TAB 1
    with tab_img:
        uploaded = st.file_uploader("Upload a road image", type=["jpg", "jpeg", "png", "webp"])
        if primary_path is None:
            st.info("Place trained `.pt` weights inside `weights/` to run live inference.")
        elif uploaded is not None:
            img_bytes = uploaded.getvalue()
            img_hash = hashlib.sha256(img_bytes).hexdigest()[:16]
            img = Image.open(uploaded).convert("RGB")
            bgr, _ = coerce_to_bgr(img)
            det_a = load_detector(str(primary_path), imgsz, primary_path.stat().st_mtime)
            key_a = (
                img_hash,
                str(primary_path),
                primary_path.stat().st_mtime,
                imgsz,
                round(iou_thr, 3),
                bool(tta),
                tuple(sorted(thresholds.items())),
            )
            if st.session_state.get("cache_key_a") != key_a:
                ann_a, res_a = det_a.predict(
                    bgr,
                    class_thresholds=thresholds,
                    iou=iou_thr,
                    imgsz=imgsz,
                    tta=tta,
                )
                st.session_state["cache_key_a"] = key_a
                st.session_state["cache_val_a"] = (ann_a, res_a)
            else:
                ann_a, res_a = st.session_state["cache_val_a"]

            if compare_path is not None:
                det_b = load_detector(str(compare_path), imgsz, compare_path.stat().st_mtime)
                key_b = (
                    img_hash,
                    str(compare_path),
                    compare_path.stat().st_mtime,
                    imgsz,
                    round(iou_thr, 3),
                    bool(tta),
                    tuple(sorted(thresholds.items())),
                )
                if st.session_state.get("cache_key_b") != key_b:
                    ann_b, res_b = det_b.predict(
                        bgr,
                        class_thresholds=thresholds,
                        iou=iou_thr,
                        imgsz=imgsz,
                        tta=tta,
                    )
                    st.session_state["cache_key_b"] = key_b
                    st.session_state["cache_val_b"] = (ann_b, res_b)
                else:
                    ann_b, res_b = st.session_state["cache_val_b"]
                c1, c2 = st.columns(2)
                with c1:
                    st.subheader(f"A: {res_a.model_name}")
                    st.image(ann_a[:, :, ::-1], width="stretch")
                    st.caption(
                        f"{len(res_a.detections)} det | union area {res_a.damaged_area_pct}% | "
                        f"priority {res_a.priority_index}/100 | {res_a.inference_ms} ms"
                    )
                with c2:
                    st.subheader(f"B: {res_b.model_name}")
                    st.image(ann_b[:, :, ::-1], width="stretch")
                    st.caption(
                        f"{len(res_b.detections)} det | union area {res_b.damaged_area_pct}% | "
                        f"priority {res_b.priority_index}/100 | {res_b.inference_ms} ms"
                    )
            else:
                k1, k2, k3, k4, k5 = st.columns(5)
                k1.metric("Detections", len(res_a.detections))
                k2.metric("Union damaged area", f"{res_a.damaged_area_pct:.1f}%")
                k3.metric("Priority index*", f"{res_a.priority_index:.1f}/100")
                k4.metric("Latency", f"{res_a.inference_ms:.1f} ms")
                k5.metric("Device", res_a.device.upper())

                c1, c2 = st.columns(2)
                with c1:
                    st.image(img, caption="Source image", width="stretch")
                with c2:
                    st.image(ann_a[:, :, ::-1], caption=f"{res_a.model_name} detections", width="stretch")

                st.caption("*Heuristic visual prioritization index (100 = cleanest), NOT a certified ASTM D6433 PCI rating.")

            if res_a.detections:
                urg = Counter(CLASSES[d.class_id].urgency_label for d in res_a.detections)
                st.caption("Priority breakdown: " + " · ".join(f"**{k}**: {v}" for k, v in sorted(urg.items())))
                rows = [
                    {
                        "Class": d.class_code,
                        "Type": d.label_en,
                        "Confidence": f"{d.confidence * 100:.1f}%",
                        "Lane zone": d.lane_zone,
                        "Box [x1,y1,x2,y2]": list(d.bbox_xyxy),
                        "Urgency": CLASSES[d.class_id].urgency_label,
                    }
                    for d in res_a.detections
                ]
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
                dl1, dl2 = st.columns(2)
                dl1.download_button(
                    "Download JSON report",
                    data=res_a.to_json(),
                    file_name=f"{Path(uploaded.name).stem}_report.json",
                    mime="application/json",
                )
                dl2.download_button(
                    "Download CSV table",
                    data=image_result_to_csv(res_a),
                    file_name=f"{Path(uploaded.name).stem}_detections.csv",
                    mime="text/csv",
                )
        else:
            st.info("Upload a dashcam or road photo above to inspect it.")

    # ------------------------------------------------------------------ TAB 2
    with tab_vid:
        st.write(
            "Tracks damages across frames using **ByteTrack**, so a pothole visible in 20 frames is "
            "logged **once** with its highest-confidence crop."
        )
        vid_file = st.file_uploader("Upload a short dashcam video", type=["mp4", "avi", "mov", "mkv"])
        gps_file = st.file_uploader("Optional real GPS track (.csv or .gpx)", type=["csv", "gpx"])
        vc1, vc2, vc3, vc4 = st.columns(4)
        stride = vc1.number_input("Frame stride", min_value=1, max_value=10, value=2)
        min_frames = vc2.number_input("Min frames per track", min_value=1, max_value=10, value=2)
        max_frames = vc3.number_input("Max frames (0 = all)", min_value=0, max_value=1000, value=180)
        sim_gps = vc4.checkbox("Demo route map (simulated GPS)", value=False, disabled=(gps_file is not None))

        if primary_path is not None and vid_file is not None and st.button("Run ByteTrack Video Inspection", type="primary"):
            tmp_dir = Path(tempfile.mkdtemp(prefix="roadvision_vid_"))
            in_vid = tmp_dir / vid_file.name
            in_vid.write_bytes(vid_file.getvalue())

            gps_points = None
            gps_is_sim = False
            if gps_file is not None:
                gps_path = tmp_dir / gps_file.name
                gps_path.write_bytes(gps_file.getvalue())
                try:
                    gps_points = parse_gps_file(gps_path)
                    gps_is_sim = False
                except GPSTrackError as exc:
                    st.error(f"Invalid GPS file: {exc}")
                    st.stop()
            elif sim_gps:
                gps_points = DEMO_ROUTE_WAYPOINTS
                gps_is_sim = True

            det = load_detector(str(primary_path), imgsz, primary_path.stat().st_mtime)
            bar = st.progress(0.0, text="Tracking damages across frames...")
            summary = inspect_video(
                detector=det,
                video_path=in_vid,
                output_dir=tmp_dir / "out",
                class_thresholds=thresholds,
                frame_stride=int(stride),
                min_frames_seen=int(min_frames),
                max_frames=int(max_frames),
                gps_points=gps_points,
                gps_is_simulated=gps_is_sim,
                progress_cb=lambda cur, tot: bar.progress(cur / float(max(1, tot))),
            )
            bar.empty()
            st.session_state["video_summary"] = summary

        summary = st.session_state.get("video_summary")
        if summary is not None:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Unique defects", len(summary.unique_defects))
            m2.metric("Raw frame boxes (deduped)", summary.raw_frame_detections_total)
            m3.metric("Frames processed", summary.total_frames_processed)
            m4.metric("Avg latency / frame", f"{summary.avg_inference_ms:.1f} ms")

            if summary.output_video_path and Path(summary.output_video_path).exists():
                st.video(summary.output_video_path)

            if summary.unique_defects:
                df_vid = pd.DataFrame([
                    {
                        "Track ID": d.track_id,
                        "Class": d.class_code,
                        "Frames": f"{d.first_frame}–{d.last_frame} ({d.frames_seen}x)",
                        "Max conf": f"{d.max_confidence * 100:.1f}%",
                        "Peak area %": d.peak_area_pct,
                        "Lane": d.lane_zone,
                    }
                    for d in summary.unique_defects
                ])
                st.dataframe(df_vid, width="stretch", hide_index=True)

                st.subheader("Best-frame defect thumbnails")
                cols = st.columns(4)
                for i, d in enumerate(summary.unique_defects[:12]):
                    if d.best_crop_path and Path(d.best_crop_path).exists():
                        with cols[i % 4]:
                            st.image(
                                d.best_crop_path,
                                caption=f"#{d.track_id} {d.class_code} ({d.max_confidence*100:.0f}%)",
                                width="stretch",
                            )

                if any(d.latitude is not None for d in summary.unique_defects):
                    is_sim_flag = any(d.gps_is_simulated for d in summary.unique_defects)
                    label = (
                        "Defect map (SIMULATED demo GPS track)"
                        if is_sim_flag
                        else "Defect map (Uploaded REAL GPS track)"
                    )
                    st.subheader(label)
                    map_df = pd.DataFrame([
                        {"lat": d.latitude, "lon": d.longitude}
                        for d in summary.unique_defects
                        if d.latitude is not None
                    ])
                    st.map(map_df)

            vdl1, vdl2, vdl3 = st.columns(3)
            vdl1.download_button(
                "Download JSON report",
                data=summary.to_json(),
                file_name=f"{Path(summary.video_name).stem}_video_report.json",
                mime="application/json",
            )
            vdl2.download_button(
                "Download CSV log",
                data=video_summary_to_csv(summary),
                file_name=f"{Path(summary.video_name).stem}_unique_defects.csv",
                mime="text/csv",
            )
            vdl3.download_button(
                "Download printable HTML report",
                data=build_video_html_report(summary),
                file_name=f"{Path(summary.video_name).stem}_inspection_report.html",
                mime="text/html",
            )

    # ------------------------------------------------------------------ TAB 3
    with tab_bench:
        if not metrics:
            st.info("No `results/metrics.json` yet. Run the Colab Pro notebook (`scripts/evaluate.py`) to populate verified results.")
        else:
            rows = []
            for eid, e in metrics.items():
                mc = e["test_multicountry"]
                eff = e["efficiency"]
                neg = e["healthy_road_fp"]
                ood = e.get("ood_kaggle_d40") or {}
                zs = e.get("zero_shot_unseen", {})
                zs_key = next(iter(zs.keys()), None)
                rows.append({
                    "Experiment": eid,
                    "Family": e["model_family"].upper(),
                    "imgsz": e["imgsz"],
                    "mAP@50": mc["map50"],
                    "mAP@50:95": mc["map50_95"],
                    "D40 op-Recall": e["operational_test_metrics"]["D40"]["recall"],
                    "Healthy FP/img": neg["fp_per_image"],
                    "Zero-shot mAP@50": zs[zs_key]["map50"] if zs_key else None,
                    "OOD Kaggle D40 AP@50": ood.get("ap50"),
                    "Latency b=1 (ms)": eff["median_ms"],
                    "GPU": eff["device_label"],
                    "Protocol Score": e["protocol_score"],
                })
            df_bench = pd.DataFrame(rows).sort_values("Protocol Score", ascending=False)
            st.dataframe(df_bench, width="stretch", hide_index=True)

            pareto = (
                alt.Chart(df_bench)
                .mark_circle(size=180)
                .encode(
                    x=alt.X("Latency b=1 (ms):Q", title="Batch=1 median latency (ms)"),
                    y=alt.Y("mAP@50:95:Q", title="Locked multi-country test mAP@50:95"),
                    color="Family:N",
                    tooltip=["Experiment", "mAP@50", "mAP@50:95", "D40 op-Recall", "Latency b=1 (ms)", "Protocol Score"],
                )
                .properties(height=340)
            )
            st.altair_chart(pareto, width="stretch")

            # Per-country breakdown
            c_rows = []
            for eid, e in metrics.items():
                for co, cm in e.get("per_country_test", {}).items():
                    c_rows.append({"Experiment": eid, "Country": co, "mAP@50": cm["map50"], "Split": "In-dist"})
                for co, cm in e.get("zero_shot_unseen", {}).items():
                    c_rows.append({"Experiment": eid, "Country": f"{co} (zero-shot)", "mAP@50": cm["map50"], "Split": "Zero-shot"})
            if c_rows:
                st.subheader("Per-country & zero-shot generalization (mAP@50)")
                c_chart = (
                    alt.Chart(pd.DataFrame(c_rows))
                    .mark_bar()
                    .encode(
                        x="Country:N",
                        y="mAP@50:Q",
                        color="Experiment:N",
                        xOffset="Experiment:N",
                        tooltip=["Experiment", "Country", "Split", "mAP@50"],
                    )
                    .properties(height=320)
                )
                st.altair_chart(c_chart, width="stretch")

            # Operational confusion matrix (at val-calibrated thresholds, NOT conf=0.001!)
            chosen_id = st.selectbox("Inspect operational confusion matrix for:", list(metrics.keys()))
            cm_obj = metrics[chosen_id]["operational_confusion_matrix"]
            labels = cm_obj["labels"]
            cm_df = pd.DataFrame(cm_obj["matrix"], index=[f"True:{l}" for l in labels], columns=[f"Pred:{l}" for l in labels])
            st.caption("Computed at val-calibrated per-class F1 thresholds (never conf=0.001).")
            st.dataframe(cm_df, width="stretch")

            if MANIFEST_PATH.exists():
                with st.expander("Dataset manifest summary"):
                    st.json(json.loads(MANIFEST_PATH.read_text(encoding="utf-8")))

    # ------------------------------------------------------------------ TAB 4
    with tab_err:
        csv_path = ERRORS_DIR / "errors.csv"
        if not csv_path.exists():
            st.info("No real error gallery generated yet. Run `scripts/error_analysis.py` after evaluation.")
        else:
            df_err = pd.read_csv(csv_path)
            types = ["ALL"] + sorted(df_err["error_type"].unique().tolist())
            pick = st.selectbox("Filter error type", types)
            view = df_err if pick == "ALL" else df_err[df_err["error_type"] == pick]
            for _, row in view.iterrows():
                card_p = ERRORS_DIR / row["card_file"]
                if card_p.exists():
                    st.image(
                        str(card_p),
                        caption=(
                            f"[{row['error_type']}] {row['sample_id']} | "
                            f"GT={row['gt_class']} Pred={row['pred_class']} "
                            f"(conf={row['confidence']}, iou={row['iou']})"
                        ),
                        width="stretch",
                    )


if __name__ == "__main__":
    main()
