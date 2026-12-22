"""
RoadVision — Clean Local Web Application Server (FastAPI)
=========================================================
Serves the minimal Photo + Video road inspection UI and JSON/media endpoints.
Launch:
    python app/server.py
"""

from collections import OrderedDict
import csv
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Dict, List, Optional, Tuple
import uuid

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
import uvicorn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from roadvision.contracts import (
    ImageValidationError,
    InspectionResult,
    ModelLoadError,
    VideoInspectionSummary,
)
from roadvision.detector import RoadDamageDetector
from roadvision.gps import GPSTrackError, parse_gps_file
from roadvision.reporting import (
    build_video_html_report,
    image_result_to_csv,
    video_summary_to_csv,
)
from roadvision.taxonomy import (
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS,
    CLASS_CODES,
    CLASSES,
)
from roadvision.video import inspect_video

STATIC_DIR = Path(__file__).resolve().parent / "static"
WEIGHTS_DIR = Path(os.environ.get("ROADVISION_WEIGHTS_DIR", str(ROOT / "weights")))
METRICS_PATH = ROOT / "results" / "metrics.json"
MAX_UPLOAD_IMAGE_BYTES = 25 * 1024 * 1024
MAX_UPLOAD_VIDEO_BYTES = 250 * 1024 * 1024
MAX_UPLOAD_GPS_BYTES = 5 * 1024 * 1024
MAX_VIDEO_JOBS = 5
SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")

# User-friendly sensitivity presets (no intimidating raw slider grid)
SENSITIVITY_MULT: Dict[str, float] = {
    "precise": 1.35,    # fewer false alarms
    "balanced": 1.00,   # val-calibrated (or 0.25 default)
    "sensitive": 0.65,  # catch fainter damage
}

app = FastAPI(title="RoadVision", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_DETECTOR_CACHE: Dict[Tuple[str, float], RoadDamageDetector] = {}
_VIDEO_JOBS: "OrderedDict[str, dict]" = OrderedDict()


def _load_metrics_map() -> Dict[str, dict]:
    if not METRICS_PATH.exists():
        return {}
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8")).get("experiments", {})
    except Exception:
        return {}


def _friendly_model_name(stem: str) -> str:
    known = {
        "exp02_yolo11m_multicountry": "YOLO11m · Multi-Country",
        "exp03_rtdetr_l_multicountry": "RT-DETR-L · Multi-Country",
        "exp04_yolo11m_960_ablation": "YOLO11m · High-Res (960px)",
        "exp01_yolo11m_us_baseline": "YOLO11m · US Baseline",
    }
    if stem in known:
        return known[stem]
    clean = stem.replace("_best", "").replace("_", " ").strip()
    return clean.title() if clean.islower() else clean


def _list_models() -> List[dict]:
    if not WEIGHTS_DIR.is_dir():
        return []
    metrics = _load_metrics_map()
    preferred = [
        "exp02_yolo11m_multicountry",
        "exp04_yolo11m_960_ablation",
        "exp03_rtdetr_l_multicountry",
        "exp01_yolo11m_us_baseline",
    ]
    pts = [p for p in WEIGHTS_DIR.glob("*.pt") if p.is_file()]
    pts.sort(key=lambda p: (preferred.index(p.stem) if p.stem in preferred else 99, p.name))

    models = []
    for p in pts:
        m = metrics.get(p.stem, {})
        # Skip single-class pothole specialists if accidentally placed in folder
        models.append({
            "id": p.name,
            "label": _friendly_model_name(p.stem),
            "imgsz": int(m.get("imgsz", 640)),
            "has_calibrated": "calibrated_thresholds" in m,
        })
    return models


def _resolve_model_path(model_id: Optional[str]) -> Path:
    models = _list_models()
    if not models:
        raise HTTPException(
            status_code=503,
            detail="No trained model weights found in the weights folder yet.",
        )
    chosen = model_id or models[0]["id"]
    if not SAFE_NAME_RE.match(chosen) or Path(chosen).name != chosen:
        raise HTTPException(status_code=400, detail="Invalid model identifier.")
    path = WEIGHTS_DIR / chosen
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Model '{chosen}' not found.")
    return path


def _get_detector(weights_path: Path) -> RoadDamageDetector:
    key = (str(weights_path.resolve()), weights_path.stat().st_mtime)
    if key not in _DETECTOR_CACHE:
        try:
            _DETECTOR_CACHE[key] = RoadDamageDetector(weights_path, device="auto")
        except ModelLoadError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _DETECTOR_CACHE[key]


def _resolve_thresholds(weights_path: Path, sensitivity: str) -> Dict[str, float]:
    metrics = _load_metrics_map()
    exp = metrics.get(weights_path.stem, {})
    base = exp.get("calibrated_thresholds") or {c: 0.25 for c in CLASS_CODES}
    mult = SENSITIVITY_MULT.get(sensitivity.lower(), 1.0)
    return {
        c: round(max(0.08, min(0.85, float(base.get(c, 0.25)) * mult)), 3)
        for c in CLASS_CODES
    }


def _verdict_for_counts(counts: Dict[str, int]) -> dict:
    if counts.get("D40", 0) > 0:
        n = counts["D40"]
        return {
            "level": "critical",
            "title": f"Action needed: {n} pothole{'s' if n != 1 else ''} found",
            "summary": "Immediate safety hazard for tires and suspension. Prioritize patching within 48 hours.",
        }
    if counts.get("D20", 0) > 0:
        n = counts["D20"]
        return {
            "level": "warning",
            "title": f"Attention: {n} alligator crack zone{'s' if n != 1 else ''}",
            "summary": "Structural pavement fatigue detected. Schedule resurfacing within 3 months.",
        }
    cracks = counts.get("D00", 0) + counts.get("D10", 0)
    if cracks > 0:
        return {
            "level": "minor",
            "title": f"Minor wear: {cracks} surface crack{'s' if cracks != 1 else ''}",
            "summary": "Preventive crack sealing within 6 months will help prevent water damage.",
        }
    return {
        "level": "clear",
        "title": "Road looks clear",
        "summary": "No visible cracks or potholes detected at the current sensitivity.",
    }


def _evict_old_video_jobs() -> None:
    while len(_VIDEO_JOBS) > MAX_VIDEO_JOBS:
        _, old = _VIDEO_JOBS.popitem(last=False)
        shutil.rmtree(old["dir"], ignore_errors=True)


def _image_html_report(result: InspectionResult, verdict: dict) -> str:
    rows = "".join(
        f"<tr><td><strong>{d.label_en}</strong> <span style='color:#6b7280'>({d.class_code})</span></td>"
        f"<td>{d.confidence * 100:.0f}%</td><td>{d.lane_zone.title()} lane</td>"
        f"<td>{CLASSES[d.class_id].urgency_label}</td><td>{CLASSES[d.class_id].action_hint}</td></tr>"
        for d in result.detections
    ) or "<tr><td colspan='5'>No damage detected.</td></tr>"
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8" />
<title>RoadVision Report — {result.image_id}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; color:#14171a; margin:32px; line-height:1.5; }}
  table {{ border-collapse:collapse; width:100%; margin-top:16px; font-size:0.9rem; }}
  th, td {{ border:1px solid #e3e1da; padding:8px 10px; text-align:left; }}
  th {{ background:#14171a; color:#fff; }}
  .kpi {{ display:flex; gap:24px; margin:14px 0; }}
  .note {{ margin-top:20px; color:#5b6168; font-size:0.82rem; }}
</style></head><body>
<h1>RoadVision Inspection Report</h1>
<p><strong>{verdict['title']}</strong> — {verdict['summary']}</p>
<div class="kpi">
  <div><strong>Health score:</strong> {result.priority_index:.0f}/100</div>
  <div><strong>Area affected:</strong> {result.damaged_area_pct:.1f}%</div>
  <div><strong>Defects:</strong> {len(result.detections)}</div>
  <div><strong>Model:</strong> {_friendly_model_name(result.model_name)}</div>
</div>
<table><thead><tr><th>Damage</th><th>Confidence</th><th>Location</th><th>Priority</th><th>Recommended action</th></tr></thead>
<tbody>{rows}</tbody></table>
<p class="note">Health score and urgency labels are visual heuristics derived from detections, not a certified ASTM D6433 PCI survey.</p>
</body></html>"""


def _build_pdf_bytes(payload: dict) -> bytes:
    """Render a clean A4 inspection report PDF using PyMuPDF (no extra deps)."""
    import datetime as _dt
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)  # A4 portrait in points
    margin = 40
    y = 42

    title = "RoadVision Inspection Report"
    file_name = str(payload.get("file_name") or "road_inspection")
    mode = str(payload.get("mode") or "photo").title()
    model_label = str(payload.get("model_label") or "YOLO11m · Multi-Country")
    generated_at = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")

    # Header bar
    page.draw_rect(pymupdf.Rect(margin, y, 595 - margin, y + 52), color=None, fill=(0.08, 0.09, 0.10))
    page.insert_text((margin + 14, y + 24), title, fontsize=16, fontname="helv", color=(1, 1, 1))
    page.insert_text(
        (margin + 14, y + 40),
        f"{mode} · {file_name} · {model_label} · {generated_at}",
        fontsize=8.5,
        fontname="helv",
        color=(0.82, 0.84, 0.86),
    )
    y += 66

    # Verdict box
    verdict = payload.get("verdict") or {}
    v_level = str(verdict.get("level") or "clear")
    v_colors = {
        "critical": ((0.99, 0.94, 0.94), (0.78, 0.12, 0.12)),
        "warning": ((1.0, 0.98, 0.92), (0.71, 0.33, 0.04)),
        "minor": ((0.94, 0.96, 1.0), (0.11, 0.31, 0.85)),
        "clear": ((0.93, 0.99, 0.96), (0.02, 0.47, 0.34)),
    }
    bg, fg = v_colors.get(v_level, v_colors["clear"])
    page.draw_rect(pymupdf.Rect(margin, y, 595 - margin, y + 46), color=fg, width=0.8, fill=bg)
    page.insert_text(
        (margin + 12, y + 19),
        str(verdict.get("title") or "Inspection summary"),
        fontsize=11.5,
        fontname="helv",
        color=fg,
    )
    page.insert_text(
        (margin + 12, y + 35),
        str(verdict.get("summary") or "")[:110],
        fontsize=8.5,
        fontname="helv",
        color=(0.28, 0.31, 0.35),
    )
    y += 60

    # KPI + Human validation summary strip
    items = payload.get("items") or []
    counts = {"approved": 0, "declined": 0, "pending": 0}
    for it in items:
        s = str(it.get("validation_status") or "pending").lower()
        counts[s if s in counts else "pending"] += 1

    kpis = [
        ("Defects", str(len(items))),
        ("Health", f"{payload.get('health_score')}/100" if payload.get("health_score") is not None else "—"),
        ("Area", f"{float(payload.get('area_pct', 0)):.1f}%" if payload.get("area_pct") is not None else "—"),
        ("Approved", str(counts["approved"])),
        ("Declined", str(counts["declined"])),
        ("Pending", str(counts["pending"])),
    ]
    box_w = (595 - 2 * margin) / len(kpis)
    for i, (lbl, val) in enumerate(kpis):
        x0 = margin + i * box_w
        page.draw_rect(
            pymupdf.Rect(x0, y, x0 + box_w - 4, y + 42),
            color=(0.88, 0.87, 0.84),
            width=0.6,
            fill=(0.97, 0.97, 0.95),
        )
        page.insert_text((x0 + 8, y + 15), lbl, fontsize=7.5, fontname="helv", color=(0.38, 0.41, 0.45))
        page.insert_text((x0 + 8, y + 32), val, fontsize=11.5, fontname="helv", color=(0.08, 0.09, 0.10))
    y += 58

    # Findings table
    page.insert_text((margin, y), "Detailed Findings & Human Validation", fontsize=11, fontname="helv", color=(0.08, 0.09, 0.10))
    y += 10

    cols = [
        (margin, 24, "#"),
        (margin + 24, 118, "Damage"),
        (margin + 142, 42, "Code"),
        (margin + 184, 48, "Conf."),
        (margin + 232, 66, "Location"),
        (margin + 298, 66, "Status"),
        (margin + 364, 151, "Recommended Action"),
    ]

    def draw_table_header(y_pos: float) -> float:
        page.draw_rect(pymupdf.Rect(margin, y_pos, 595 - margin, y_pos + 20), color=None, fill=(0.08, 0.09, 0.10))
        for cx, _, header in cols:
            page.insert_text((cx + 5, y_pos + 13), header, fontsize=8, fontname="helv", color=(1, 1, 1))
        return y_pos + 20

    y = draw_table_header(y)
    if not items:
        page.insert_text((margin + 6, y + 18), "No road damage detected.", fontsize=9, fontname="helv", color=(0.35, 0.38, 0.42))
        y += 28
    else:
        status_colors = {
            "approved": (0.02, 0.47, 0.34),
            "declined": (0.78, 0.12, 0.12),
            "pending": (0.38, 0.41, 0.45),
        }
        for idx, it in enumerate(items, start=1):
            if y > 770:
                page = doc.new_page(width=595, height=842)
                y = draw_table_header(42)
            row_h = 22
            if idx % 2 == 0:
                page.draw_rect(pymupdf.Rect(margin, y, 595 - margin, y + row_h), color=None, fill=(0.97, 0.97, 0.95))
            page.draw_line((margin, y + row_h), (595 - margin, y + row_h), color=(0.88, 0.87, 0.84), width=0.5)

            st = str(it.get("validation_status") or "pending").lower()
            if st not in status_colors:
                st = "pending"
            conf = float(it.get("confidence", 0.0)) * 100.0
            loc = str(it.get("location") or it.get("lane") or "—")
            action = str(it.get("action") or "—")[:42]

            vals = [
                str(idx),
                str(it.get("name") or "Damage")[:22],
                str(it.get("code") or "—"),
                f"{conf:.0f}%",
                loc[:13],
                st.title(),
                action,
            ]
            for c_i, ((cx, _, _), text) in enumerate(zip(cols, vals)):
                col_rgb = status_colors[st] if c_i == 5 else (0.12, 0.14, 0.16)
                page.insert_text((cx + 5, y + 14), text, fontsize=7.8, fontname="helv", color=col_rgb)
            y += row_h

    # Multi-model validation history section (if provided)
    history = payload.get("history") or []
    if history:
        if y > 690:
            page = doc.new_page(width=595, height=842)
            y = 42
        else:
            y += 22
        page.insert_text(
            (margin, y),
            f"Validation History Across Models ({len(history)} run{'s' if len(history) != 1 else ''})",
            fontsize=11,
            fontname="helv",
            color=(0.08, 0.09, 0.10),
        )
        y += 10

        h_cols = [
            (margin, 98, "File"),
            (margin + 98, 126, "Model"),
            (margin + 224, 52, "Mode"),
            (margin + 276, 56, "Approved"),
            (margin + 332, 54, "Declined"),
            (margin + 386, 50, "Pending"),
            (margin + 436, 79, "Time"),
        ]

        def draw_history_header(y_pos: float) -> float:
            page.draw_rect(pymupdf.Rect(margin, y_pos, 595 - margin, y_pos + 19), color=None, fill=(0.20, 0.22, 0.25))
            for cx, _, header in h_cols:
                page.insert_text((cx + 4, y_pos + 13), header, fontsize=7.6, fontname="helv", color=(1, 1, 1))
            return y_pos + 19

        y = draw_history_header(y)
        status_colors = {
            "approved": (0.02, 0.47, 0.34),
            "declined": (0.78, 0.12, 0.12),
            "pending": (0.38, 0.41, 0.45),
        }
        for h_idx, h in enumerate(history, start=1):
            if y > 760:
                page = doc.new_page(width=595, height=842)
                y = draw_history_header(42)
            row_h = 19
            if h_idx % 2 == 0:
                page.draw_rect(pymupdf.Rect(margin, y, 595 - margin, y + row_h), color=None, fill=(0.97, 0.97, 0.95))
            page.draw_line((margin, y + row_h), (595 - margin, y + row_h), color=(0.88, 0.87, 0.84), width=0.5)

            ts_raw = str(h.get("timestamp") or "")
            ts_short = ts_raw[:16].replace("T", " ") if len(ts_raw) >= 16 else ts_raw
            h_vals = [
                str(h.get("fileName") or "road")[:19],
                str(h.get("modelLabel") or "Model")[:26],
                str(h.get("mode") or "photo").title(),
                str(h.get("approved", 0)),
                str(h.get("declined", 0)),
                str(h.get("pending", 0)),
                ts_short,
            ]
            for c_i, ((cx, _, _), text) in enumerate(zip(h_cols, h_vals)):
                rgb = (
                    status_colors["approved"] if c_i == 3
                    else status_colors["declined"] if c_i == 4
                    else status_colors["pending"] if c_i == 5
                    else (0.12, 0.14, 0.16)
                )
                page.insert_text((cx + 4, y + 13), text, fontsize=7.3, fontname="helv", color=rgb)
            y += row_h

            # Compact per-defect line under each history run showing exact model validation decisions
            h_items = h.get("items") or []
            if h_items:
                detail = ", ".join(
                    f"{it.get('code', '?')} {it.get('confidence', 0)}% ({str(it.get('status', 'pending')).title()})"
                    for it in h_items[:8]
                )
                if len(h_items) > 8:
                    detail += f" +{len(h_items) - 8} more"
                if y > 775:
                    page = doc.new_page(width=595, height=842)
                    y = 42
                page.insert_text(
                    (margin + 8, y + 11),
                    f"Defects: {detail}"[:118],
                    fontsize=6.8,
                    fontname="helv",
                    color=(0.38, 0.41, 0.45),
                )
                y += 14

    # Footer note
    footer_y = max(y + 24, 795)
    if footer_y > 815:
        footer_y = 815
    page.insert_text(
        (margin, footer_y),
        "Note: Health score and urgency labels are visual heuristics derived from detections, not a certified ASTM D6433 PCI rating.",
        fontsize=7.2,
        fontname="helv",
        color=(0.45, 0.48, 0.52),
    )

    data = doc.tobytes()
    doc.close()
    return data


@app.post("/api/report/pdf")
async def api_report_pdf(request: Request) -> Response:
    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid report payload.") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Invalid report payload.")
    raw_name = Path(str(payload.get("file_name") or "road")).stem
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_name).strip("_") or "road"
    pdf_bytes = _build_pdf_bytes(payload)
    return Response(
        pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{safe_stem}_report.pdf"'},
    )


@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/models")
def api_models() -> JSONResponse:
    return JSONResponse({"models": _list_models()})


@app.post("/api/inspect/image")
async def api_inspect_image(
    file: UploadFile = File(...),
    model_id: Optional[str] = Form(None),
    sensitivity: str = Form("balanced"),
) -> JSONResponse:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image format '{ext}'. Please upload JPG, PNG, or WebP.",
        )
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    if len(data) > MAX_UPLOAD_IMAGE_BYTES:
        raise HTTPException(status_code=400, detail="Image is too large (max 25 MB).")

    w_path = _resolve_model_path(model_id)
    detector = _get_detector(w_path)
    thresholds = _resolve_thresholds(w_path, sensitivity)
    metrics = _load_metrics_map()
    imgsz = int(metrics.get(w_path.stem, {}).get("imgsz", 640))

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)

    try:
        _, result = detector.predict(
            tmp_path,
            class_thresholds=thresholds,
            imgsz=imgsz,
            annotate=False,
        )
    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)

    verdict = _verdict_for_counts(result.class_counts)
    # Build clean response for UI + inline exports
    findings = [
        {
            "id": idx,
            "code": d.class_code,
            "name": d.label_en,
            "confidence": d.confidence,
            "lane": d.lane_zone,
            "bbox": list(d.bbox_xyxy),
            "area_px": d.area_px,
            "urgency": CLASSES[d.class_id].urgency_label,
            "action": CLASSES[d.class_id].action_hint,
        }
        for idx, d in enumerate(result.detections, start=1)
    ]
    return JSONResponse({
        "file_name": file.filename or "road.jpg",
        "model_label": _friendly_model_name(result.model_name),
        "device": result.device.upper(),
        "resolution": list(result.resolution_wh),
        "health_score": round(result.priority_index),
        "area_pct": result.damaged_area_pct,
        "inference_ms": result.inference_ms,
        "sensitivity": sensitivity,
        "verdict": verdict,
        "findings": findings,
        "exports": {
            "json": result.to_json(),
            "csv": image_result_to_csv(result),
            "html": _image_html_report(result, verdict),
        },
    })


@app.post("/api/inspect/video")
async def api_inspect_video(
    file: UploadFile = File(...),
    gps_file: Optional[UploadFile] = File(None),
    model_id: Optional[str] = Form(None),
    sensitivity: str = Form("balanced"),
    frame_stride: int = Form(2),
    max_frames: int = Form(240),
) -> JSONResponse:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext}'. Please upload MP4, AVI, MOV, or MKV.",
        )
    v_bytes = await file.read()
    if not v_bytes:
        raise HTTPException(status_code=400, detail="The uploaded video is empty.")
    if len(v_bytes) > MAX_UPLOAD_VIDEO_BYTES:
        raise HTTPException(status_code=400, detail="Video is too large (max 250 MB).")

    w_path = _resolve_model_path(model_id)
    detector = _get_detector(w_path)
    thresholds = _resolve_thresholds(w_path, sensitivity)
    stride = max(1, min(10, int(frame_stride)))
    cap_frames = max(0, min(1200, int(max_frames)))

    job_id = uuid.uuid4().hex[:12]
    job_dir = Path(tempfile.mkdtemp(prefix=f"roadvision_{job_id}_"))
    in_vid = job_dir / f"input{ext}"
    in_vid.write_bytes(v_bytes)

    gps_points = None
    if gps_file is not None and gps_file.filename:
        g_ext = Path(gps_file.filename).suffix.lower()
        g_bytes = await gps_file.read()
        if len(g_bytes) > MAX_UPLOAD_GPS_BYTES:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail="GPS file is too large (max 5 MB).")
        g_path = job_dir / f"track{g_ext}"
        g_path.write_bytes(g_bytes)
        try:
            gps_points = parse_gps_file(g_path)
        except GPSTrackError as exc:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        summary = inspect_video(
            detector=detector,
            video_path=in_vid,
            output_dir=job_dir / "out",
            class_thresholds=thresholds,
            frame_stride=stride,
            min_frames_seen=2,
            max_frames=cap_frames,
            gps_points=gps_points,
            gps_is_simulated=False,
        )
    except Exception as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Video inspection failed: {exc}") from exc

    in_vid.unlink(missing_ok=True)
    _VIDEO_JOBS[job_id] = {"dir": job_dir, "summary": summary, "video_name": file.filename or "clip.mp4"}
    _evict_old_video_jobs()

    verdict = _verdict_for_counts(summary.unique_counts_by_class)
    defects = []
    for d in summary.unique_defects:
        crop_url = (
            f"/api/media/{job_id}/crop/{Path(d.best_crop_path).name}"
            if d.best_crop_path and Path(d.best_crop_path).exists()
            else None
        )
        timestamp_s = round(d.best_frame_idx / max(summary.source_fps, 1.0), 2)
        defects.append({
            "track_id": d.track_id,
            "code": d.class_code,
            "name": d.label_en,
            "confidence": d.max_confidence,
            "frames_seen": d.frames_seen,
            "timestamp_s": timestamp_s,
            "lane": d.lane_zone,
            "area_pct": d.peak_area_pct,
            "urgency": CLASSES[d.class_id].urgency_label,
            "action": CLASSES[d.class_id].action_hint,
            "crop_url": crop_url,
            "lat": d.latitude,
            "lon": d.longitude,
        })

    return JSONResponse({
        "job_id": job_id,
        "file_name": file.filename or "clip.mp4",
        "model_label": _friendly_model_name(summary.model_name),
        "video_url": f"/api/media/{job_id}/video",
        "frames_processed": summary.total_frames_processed,
        "raw_boxes_deduped": summary.raw_frame_detections_total,
        "avg_ms": summary.avg_inference_ms,
        "processing_seconds": summary.processing_seconds,
        "has_gps": any(d["lat"] is not None for d in defects),
        "verdict": verdict,
        "defects": defects,
        "reports": {
            "json": f"/api/media/{job_id}/report/json",
            "csv": f"/api/media/{job_id}/report/csv",
            "html": f"/api/media/{job_id}/report/html",
        },
    })


@app.get("/api/media/{job_id}/video")
def api_video_file(job_id: str) -> FileResponse:
    job = _VIDEO_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Video session expired.")
    out_path = Path(job["summary"].output_video_path)
    if not out_path.is_file():
        raise HTTPException(status_code=404, detail="Processed video not found.")
    return FileResponse(out_path, media_type="video/mp4")


@app.get("/api/media/{job_id}/crop/{filename}")
def api_crop_file(job_id: str, filename: str) -> FileResponse:
    job = _VIDEO_JOBS.get(job_id)
    if not job or not SAFE_NAME_RE.match(filename) or Path(filename).name != filename:
        raise HTTPException(status_code=404, detail="Crop not found.")
    crop_path = job["dir"] / "out" / "crops" / filename
    if not crop_path.is_file():
        raise HTTPException(status_code=404, detail="Crop not found.")
    return FileResponse(crop_path, media_type="image/jpeg")


@app.get("/api/media/{job_id}/report/{fmt}")
def api_video_report(job_id: str, fmt: str) -> Response:
    job = _VIDEO_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Video session expired.")
    summary: VideoInspectionSummary = job["summary"]
    stem = Path(job["video_name"]).stem
    if fmt == "json":
        return Response(
            summary.to_json(),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{stem}_report.json"'},
        )
    if fmt == "csv":
        return Response(
            video_summary_to_csv(summary),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{stem}_defects.csv"'},
        )
    if fmt == "html":
        return Response(
            build_video_html_report(summary),
            media_type="text/html",
            headers={"Content-Disposition": f'attachment; filename="{stem}_report.html"'},
        )
    raise HTTPException(status_code=400, detail="Unsupported report format.")


def main() -> None:
    port = int(os.environ.get("ROADVISION_PORT", "8000"))
    print(f"RoadVision running at http://127.0.0.1:{port} (weights: {WEIGHTS_DIR})")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
