"""
RoadVision AI v2 — Unified CLI for Images, Folders, and Dashcam Video (ByteTrack)
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from roadvision.detector import RoadDamageDetector
from roadvision.io_utils import write_image_bgr
from roadvision.taxonomy import ALLOWED_IMAGE_EXTENSIONS, ALLOWED_VIDEO_EXTENSIONS
from roadvision.video import inspect_video


def main() -> None:
    parser = argparse.ArgumentParser(description="RoadVision AI v2 — Image & Video Inspection CLI")
    parser.add_argument("--input", "-i", type=Path, required=True, help="Image, folder, or video path")
    parser.add_argument("--weights", "-w", type=Path, required=True, help="Path to trained .pt weights")
    parser.add_argument("--output-dir", "-o", type=Path, default=ROOT / "results" / "predictions")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25, help="Default confidence threshold")
    parser.add_argument("--iou", type=float, default=0.60)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--stride", type=int, default=1, help="Video frame stride")
    parser.add_argument("--min-frames", type=int, default=2, help="Min tracked frames per unique defect")
    parser.add_argument("--save-json", action="store_true")
    args = parser.parse_args()

    thr = {code: args.conf for code in ("D00", "D10", "D20", "D40")}
    detector = RoadDamageDetector(
        args.weights,
        device=args.device,
        imgsz=args.imgsz,
        iou_threshold=args.iou,
        class_thresholds=thr,
    )

    if args.input.is_file() and args.input.suffix.lower() in ALLOWED_VIDEO_EXTENSIONS:
        summary = inspect_video(
            detector=detector,
            video_path=args.input,
            output_dir=args.output_dir,
            frame_stride=args.stride,
            min_frames_seen=args.min_frames,
        )
        print(
            f"[DONE VIDEO] {summary.video_name} | {summary.total_frames_processed} frames | "
            f"{len(summary.unique_defects)} unique defects ({summary.unique_counts_by_class}) "
            f"from {summary.raw_frame_detections_total} raw frame detections"
        )
        return

    paths = (
        [args.input]
        if args.input.is_file()
        else sorted(p for p in args.input.iterdir() if p.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS)
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for p in paths:
        annotated, res = detector.predict(p, tta=args.tta)
        write_image_bgr(args.output_dir / f"{p.stem}_pred.jpg", annotated)
        if args.save_json:
            (args.output_dir / f"{p.stem}_pred.json").write_text(res.to_json(), encoding="utf-8")
        print(f"{p.name}: {len(res.detections)} det | area={res.damaged_area_pct}% | priority={res.priority_index} | {res.inference_ms} ms")


if __name__ == "__main__":
    main()
