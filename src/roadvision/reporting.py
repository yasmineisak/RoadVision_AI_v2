"""Offline CSV and printable HTML maintenance report builders (no external CDN deps)."""

from collections import Counter
import csv
import html
import io
from typing import Sequence

from .contracts import InspectionResult, VideoInspectionSummary
from .taxonomy import CLASSES


def image_result_to_csv(result: InspectionResult) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "image_id", "model_name", "class_code", "label_en", "confidence",
        "x1", "y1", "x2", "y2", "area_px", "lane_zone", "urgency", "recommended_action",
    ])
    for d in result.detections:
        meta = CLASSES[d.class_id]
        writer.writerow([
            result.image_id,
            result.model_name,
            d.class_code,
            d.label_en,
            f"{d.confidence:.4f}",
            *d.bbox_xyxy,
            d.area_px,
            d.lane_zone,
            meta.urgency_label,
            meta.action_hint,
        ])
    return buf.getvalue()


def video_summary_to_csv(summary: VideoInspectionSummary) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "track_id", "class_code", "label_en", "first_frame", "last_frame",
        "frames_seen", "max_confidence", "peak_area_pct", "lane_zone",
        "latitude", "longitude", "gps_is_simulated", "urgency", "recommended_action",
    ])
    for d in summary.unique_defects:
        meta = CLASSES[d.class_id]
        writer.writerow([
            d.track_id,
            d.class_code,
            d.label_en,
            d.first_frame,
            d.last_frame,
            d.frames_seen,
            f"{d.max_confidence:.4f}",
            d.peak_area_pct,
            d.lane_zone,
            "" if d.latitude is None else d.latitude,
            "" if d.longitude is None else d.longitude,
            d.gps_is_simulated,
            meta.urgency_label,
            meta.action_hint,
        ])
    return buf.getvalue()


def build_video_html_report(summary: VideoInspectionSummary) -> str:
    """Self-contained printable HTML maintenance inspection report."""
    urgency_counts = Counter(CLASSES[d.class_id].urgency_label for d in summary.unique_defects)
    gps_note = "None"
    if any(d.latitude is not None for d in summary.unique_defects):
        is_sim = any(d.gps_is_simulated for d in summary.unique_defects)
        gps_note = "SIMULATED demo route" if is_sim else "Uploaded real GPS track"

    rows_html = []
    for d in summary.unique_defects:
        meta = CLASSES[d.class_id]
        coords = (
            f"{d.latitude:.5f}, {d.longitude:.5f}"
            if d.latitude is not None and d.longitude is not None
            else "—"
        )
        rows_html.append(
            "<tr>"
            f"<td>#{d.track_id}</td>"
            f"<td><strong>{html.escape(d.class_code)}</strong> — {html.escape(d.label_en)}</td>"
            f"<td>{d.first_frame}–{d.last_frame} ({d.frames_seen}x)</td>"
            f"<td>{d.max_confidence * 100:.1f}%</td>"
            f"<td>{d.peak_area_pct:.2f}%</td>"
            f"<td>{html.escape(d.lane_zone)}</td>"
            f"<td>{html.escape(coords)}</td>"
            f"<td>{html.escape(meta.urgency_label)}</td>"
            f"<td>{html.escape(meta.action_hint)}</td>"
            "</tr>"
        )
    table_body = "\n".join(rows_html) or "<tr><td colspan='9'>No road damage detected.</td></tr>"
    urgency_items = "".join(
        f"<li><strong>{html.escape(k)}:</strong> {v} unique defect(s)</li>"
        for k, v in sorted(urgency_counts.items())
    ) or "<li>No maintenance actions triggered.</li>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>RoadVision AI v2 — Inspection Report ({html.escape(summary.video_name)})</title>
<style>
  body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; color: #1f2937; margin: 32px; line-height: 1.45; }}
  h1 {{ margin-bottom: 4px; }}
  .meta {{ color: #4b5563; font-size: 0.92rem; margin-bottom: 20px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 18px 0; }}
  .kpi {{ border: 1px solid #d1d5db; border-radius: 8px; padding: 12px; background: #f9fafb; }}
  .kpi .val {{ font-size: 1.4rem; font-weight: 700; color: #111827; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: 16px; font-size: 0.88rem; }}
  th, td {{ border: 1px solid #d1d5db; padding: 8px 10px; text-align: left; }}
  th {{ background: #111827; color: #ffffff; }}
  tr:nth-child(even) {{ background: #f3f4f6; }}
  .note {{ margin-top: 18px; font-size: 0.82rem; color: #6b7280; }}
</style>
</head>
<body>
  <h1>RoadVision AI v2 — Video Inspection Report</h1>
  <div class="meta">
    Video: <strong>{html.escape(summary.video_name)}</strong> |
    Model: <strong>{html.escape(summary.model_name)}</strong> |
    Device: <strong>{html.escape(summary.device)}</strong> |
    Resolution: <strong>{summary.imgsz}px</strong> |
    GPS source: <strong>{html.escape(gps_note)}</strong>
  </div>
  <div class="kpis">
    <div class="kpi"><div>Unique defects</div><div class="val">{len(summary.unique_defects)}</div></div>
    <div class="kpi"><div>Raw frame boxes</div><div class="val">{summary.raw_frame_detections_total}</div></div>
    <div class="kpi"><div>Frames processed</div><div class="val">{summary.total_frames_processed}</div></div>
    <div class="kpi"><div>Avg latency / frame</div><div class="val">{summary.avg_inference_ms:.1f} ms</div></div>
  </div>
  <h2>Maintenance Priority Summary</h2>
  <ul>{urgency_items}</ul>
  <h2>Deduplicated Defect Log (ByteTrack)</h2>
  <table>
    <thead>
      <tr>
        <th>Track</th><th>Damage Type</th><th>Frames</th><th>Max Conf</th>
        <th>Peak Area</th><th>Lane</th><th>GPS</th><th>Urgency</th><th>Action</th>
      </tr>
    </thead>
    <tbody>{table_body}</tbody>
  </table>
  <p class="note">
    Note: Urgency labels and prioritization are visual heuristics derived from object detections,
    not a certified ASTM D6433 PCI engineering inspection.
  </p>
</body>
</html>
"""
