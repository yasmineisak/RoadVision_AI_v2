"""
RoadVision AI v2 — ONNX Export & CPU Latency Benchmark
======================================================
Exports a trained .pt model to ONNX and measures PyTorch vs ONNX Runtime latency on CPU.
"""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
from ultralytics import RTDETR, YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from roadvision.detector import infer_model_family


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trained model to ONNX and compare CPU latency.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--runs", type=int, default=20)
    args = parser.parse_args()

    family = infer_model_family(args.weights)
    cls = RTDETR if family == "rtdetr" else YOLO
    model = cls(str(args.weights))
    onnx_path = Path(model.export(format="onnx", imgsz=args.imgsz, dynamic=False, simplify=False))
    print(f"[+] Exported ONNX model: {onnx_path} ({onnx_path.stat().st_size / (1024**2):.2f} MB)")

    dummy = np.zeros((args.imgsz, args.imgsz, 3), dtype=np.uint8)
    for _ in range(3):
        model.predict(dummy, imgsz=args.imgsz, device="cpu", verbose=False)
    t_pt = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        model.predict(dummy, imgsz=args.imgsz, device="cpu", verbose=False)
        t_pt.append((time.perf_counter() - t0) * 1000.0)

    onnx_model = YOLO(str(onnx_path), task="detect")
    for _ in range(3):
        onnx_model.predict(dummy, imgsz=args.imgsz, device="cpu", verbose=False)
    t_ox = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        onnx_model.predict(dummy, imgsz=args.imgsz, device="cpu", verbose=False)
        t_ox.append((time.perf_counter() - t0) * 1000.0)

    pt_med, ox_med = float(np.median(t_pt)), float(np.median(t_ox))
    print(f"[+] CPU median latency | PyTorch: {pt_med:.1f} ms | ONNX: {ox_med:.1f} ms | Speedup: {pt_med / max(ox_med, 1e-3):.2f}x")


if __name__ == "__main__":
    main()
