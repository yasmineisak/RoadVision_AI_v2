"""Dashcam video inspection with ByteTrack tracking & deduplicated defect reporting."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import time
from typing import Callable, Dict, List, Mapping, Optional, Tuple

import cv2
import numpy as np

from .contracts import Detection, TrackedDefect, VideoInspectionSummary
from .detector import RoadDamageDetector, _build_detection
from .io_utils import draw_detections, write_image_bgr
from .taxonomy import CLASS_CODES, CLASSES


@dataclass
class _TrackState:
    track_id: int
    class_votes: Counter
    first_frame: int
    last_frame: int
    frames_seen: int
    max_conf: float
    peak_area_pct: float
    best_frame_idx: int
    best_lane_zone: str
    best_crop: Optional[np.ndarray] = None


class TrackAggregator:
    """
    Aggregates per-frame tracked detections into UNIQUE road defects.
    Prevents counting the same pothole 18 times across 18 consecutive video frames.
    """

    def __init__(self, min_frames_seen: int = 2) -> None:
        self.min_frames_seen = max(1, int(min_frames_seen))
        self._states: Dict[int, _TrackState] = {}
        self.raw_detections_total = 0

    @property
    def active_unique_count(self) -> int:
        return len(self._states)

    def update(
        self,
        frame_idx: int,
        frame_bgr: np.ndarray,
        detections: List[Detection],
        keep_crops: bool = True,
    ) -> None:
        h, w = frame_bgr.shape[:2]
        frame_area = float(max(1, w * h))
        for det in detections:
            self.raw_detections_total += 1
            if det.track_id is None:
                continue
            tid = int(det.track_id)
            area_pct = round((det.area_px / frame_area) * 100.0, 3)

            if tid not in self._states:
                crop = _extract_crop(frame_bgr, det.bbox_xyxy) if keep_crops else None
                self._states[tid] = _TrackState(
                    track_id=tid,
                    class_votes=Counter([det.class_id]),
                    first_frame=frame_idx,
                    last_frame=frame_idx,
                    frames_seen=1,
                    max_conf=det.confidence,
                    peak_area_pct=area_pct,
                    best_frame_idx=frame_idx,
                    best_lane_zone=det.lane_zone,
                    best_crop=crop,
                )
            else:
                st = self._states[tid]
                st.class_votes[det.class_id] += 1
                st.last_frame = frame_idx
                st.frames_seen += 1
                if det.confidence > st.max_conf:
                    st.max_conf = det.confidence
                    st.best_frame_idx = frame_idx
                    st.best_lane_zone = det.lane_zone
                    if keep_crops:
                        st.best_crop = _extract_crop(frame_bgr, det.bbox_xyxy)
                if area_pct > st.peak_area_pct:
                    st.peak_area_pct = area_pct

    def finalize(
        self,
        crops_dir: Optional[Path] = None,
        gps_points: Optional[List[Tuple[float, float]]] = None,
        gps_is_simulated: bool = False,
        total_frames: int = 1,
    ) -> Tuple[List[TrackedDefect], Dict[str, int]]:
        defects: List[TrackedDefect] = []
        counts = {code: 0 for code in CLASS_CODES}

        for tid in sorted(self._states):
            st = self._states[tid]
            if st.frames_seen < self.min_frames_seen:
                continue
            # Majority vote stabilizes transient label flicker across frames
            cls_id = st.class_votes.most_common(1)[0][0]
            meta = CLASSES[cls_id]
            crop_path_str: Optional[str] = None
            if crops_dir is not None and st.best_crop is not None:
                crop_path = crops_dir / f"track_{tid:04d}_{meta.code}.jpg"
                write_image_bgr(crop_path, st.best_crop)
                crop_path_str = str(crop_path)

            lat = lon = None
            sim_flag = False
            if gps_points and len(gps_points) >= 2:
                frac = min(1.0, max(0.0, st.best_frame_idx / float(max(1, total_frames - 1))))
                lat, lon = interpolate_gps(gps_points, frac)
                sim_flag = bool(gps_is_simulated)

            defects.append(
                TrackedDefect(
                    track_id=tid,
                    class_id=cls_id,
                    class_code=meta.code,
                    label_en=meta.name_en,
                    first_frame=st.first_frame,
                    last_frame=st.last_frame,
                    frames_seen=st.frames_seen,
                    max_confidence=round(st.max_conf, 4),
                    peak_area_pct=st.peak_area_pct,
                    lane_zone=st.best_lane_zone,
                    best_frame_idx=st.best_frame_idx,
                    best_crop_path=crop_path_str,
                    latitude=lat,
                    longitude=lon,
                    gps_is_simulated=sim_flag,
                )
            )
            counts[meta.code] += 1

        return defects, counts


def _extract_crop(frame_bgr: np.ndarray, bbox_xyxy: Tuple[int, int, int, int], pad: int = 16) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    x1 = max(0, bbox_xyxy[0] - pad)
    y1 = max(0, bbox_xyxy[1] - pad)
    x2 = min(w, bbox_xyxy[2] + pad)
    y2 = min(h, bbox_xyxy[3] + pad)
    return frame_bgr[y1:y2, x1:x2].copy()


def interpolate_gps(waypoints: List[Tuple[float, float]], frac: float) -> Tuple[float, float]:
    """Linearly interpolate (lat, lon) along a waypoint sequence for progress frac in [0, 1]."""
    if len(waypoints) == 1:
        return round(waypoints[0][0], 6), round(waypoints[0][1], 6)
    pos = min(1.0, max(0.0, float(frac))) * (len(waypoints) - 1)
    idx = int(pos)
    if idx >= len(waypoints) - 1:
        return round(waypoints[-1][0], 6), round(waypoints[-1][1], 6)
    t = pos - idx
    lat = waypoints[idx][0] + t * (waypoints[idx + 1][0] - waypoints[idx][0])
    lon = waypoints[idx][1] + t * (waypoints[idx + 1][1] - waypoints[idx][1])
    return round(lat, 6), round(lon, 6)


def transcode_to_h264(src_mp4: Path) -> Path:
    """
    Re-encode OpenCV mp4v output into browser-compatible H.264 (yuv420p) when ffmpeg
    (system PATH or optional imageio-ffmpeg wheel) is available. Falls back cleanly.
    """
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        try:
            import imageio_ffmpeg  # type: ignore

            ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return src_mp4

    dst = src_mp4.with_name(f"{src_mp4.stem}_h264.mp4")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(src_mp4),
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-crf",
        "23",
        "-preset",
        "veryfast",
        "-an",
        str(dst),
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if dst.exists() and dst.stat().st_size > 0:
            src_mp4.unlink(missing_ok=True)
            dst.replace(src_mp4)
    except (subprocess.SubprocessError, OSError):
        dst.unlink(missing_ok=True)
    return src_mp4


def inspect_video(
    detector: RoadDamageDetector,
    video_path: Path,
    output_dir: Path,
    class_thresholds: Optional[Mapping[str, float]] = None,
    tracker: str = "bytetrack.yaml",
    frame_stride: int = 1,
    min_frames_seen: int = 2,
    max_frames: int = 0,
    gps_points: Optional[List[Tuple[float, float]]] = None,
    gps_is_simulated: bool = False,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> VideoInspectionSummary:
    """Process a dashcam video with ByteTrack, write annotated MP4 + unique defect crops + JSON."""
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"OpenCV could not open video: {video_path}")

    output_dir = Path(output_dir)
    crops_dir = output_dir / "crops"
    output_dir.mkdir(parents=True, exist_ok=True)

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    stride = max(1, int(frame_stride))
    out_fps = max(1.0, src_fps / float(stride))
    out_video_path = output_dir / f"{video_path.stem}_tracked.mp4"
    writer = cv2.VideoWriter(
        str(out_video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        out_fps,
        (width, height),
    )

    thresholds = detector.resolve_thresholds(class_thresholds)
    conf_floor = min(thresholds.values())
    aggregator = TrackAggregator(min_frames_seen=min_frames_seen)

    t_start = time.perf_counter()
    inf_times: List[float] = []
    frame_idx = 0
    processed = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % stride != 0:
                frame_idx += 1
                continue

            ti0 = time.perf_counter()
            res_list = detector.model.track(
                source=frame,
                persist=True,
                tracker=tracker,
                conf=conf_floor,
                iou=detector.iou_threshold,
                imgsz=detector.imgsz,
                device=detector.device,
                verbose=False,
            )
            inf_times.append((time.perf_counter() - ti0) * 1000.0)

            detections: List[Detection] = []
            if res_list and res_list[0].boxes is not None and len(res_list[0].boxes) > 0:
                boxes = res_list[0].boxes
                xyxys = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                clss = boxes.cls.cpu().numpy().astype(int)
                ids = (
                    boxes.id.int().cpu().numpy()
                    if boxes.id is not None
                    else [None] * len(clss)
                )
                for b, c, cid, tid in zip(xyxys, confs, clss, ids):
                    meta = CLASSES.get(int(cid))
                    if meta is None or float(c) < thresholds.get(meta.code, 0.25):
                        continue
                    det = _build_detection(
                        int(cid),
                        float(c),
                        (float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                        width,
                        height,
                        track_id=int(tid) if tid is not None else None,
                    )
                    if det is not None:
                        detections.append(det)

            aggregator.update(frame_idx, frame, detections, keep_crops=True)
            header = (
                f"RoadVision v2 [{detector.model_name}] | Frame {frame_idx} | "
                f"Active: {len(detections)} | Unique tracked: {aggregator.active_unique_count}"
            )
            writer.write(draw_detections(frame, detections, header_text=header))

            processed += 1
            if progress_cb is not None and total_src_frames > 0:
                progress_cb(min(frame_idx + 1, total_src_frames), total_src_frames)
            frame_idx += 1
            if max_frames > 0 and processed >= max_frames:
                break
    finally:
        cap.release()
        writer.release()

    out_video_path = transcode_to_h264(out_video_path)

    defects, unique_counts = aggregator.finalize(
        crops_dir=crops_dir,
        gps_points=gps_points,
        gps_is_simulated=gps_is_simulated,
        total_frames=max(frame_idx, 1),
    )

    summary = VideoInspectionSummary(
        video_name=video_path.name,
        model_name=detector.model_name,
        device=detector.device,
        imgsz=detector.imgsz,
        total_frames_processed=processed,
        source_fps=round(src_fps, 2),
        frame_stride=stride,
        processing_seconds=round(time.perf_counter() - t_start, 2),
        avg_inference_ms=round(float(np.mean(inf_times)) if inf_times else 0.0, 2),
        unique_defects=tuple(defects),
        unique_counts_by_class=unique_counts,
        raw_frame_detections_total=aggregator.raw_detections_total,
        output_video_path=str(out_video_path),
    )
    (output_dir / f"{video_path.stem}_video_report.json").write_text(
        summary.to_json(), encoding="utf-8"
    )
    return summary
