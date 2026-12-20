"""
RoadVision AI v2 — Isolated OOD Pothole Stress Test Builder
===========================================================
Prepares Kaggle Pothole Detection (andrewmvd/pothole-detection) STRICTLY as an
isolated out-of-distribution (OOD) D40 test set. NEVER mixed into train or val!
"""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from roadvision.data_prep import parse_voc_xml, write_yolo_label
from roadvision.taxonomy import CLASSES


def main() -> None:
    parser = argparse.ArgumentParser(description="Build isolated OOD pothole stress test set.")
    parser.add_argument("--raw-dir", type=Path, required=True, help="Folder with images/ and annotations/")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed" / "ood_kaggle_potholes")
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    img_dir = args.raw_dir / "images"
    xml_dir = args.raw_dir / "annotations"
    if not img_dir.is_dir() or not xml_dir.is_dir():
        raise FileNotFoundError(f"Expected images/ and annotations/ inside {args.raw_dir}")

    imgs = {p.stem: p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}}
    xmls = {p.stem: p for p in xml_dir.iterdir() if p.is_file() and p.suffix.lower() == ".xml"}
    common = sorted(set(imgs) & set(xmls))

    rng = np.random.default_rng(args.seed)
    rng.shuffle(common)
    n_test = max(1, int(round(len(common) * args.test_fraction)))
    chosen = sorted(common[:n_test])

    out_dir = args.out_dir
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_img_dir = out_dir / "images" / "test"
    out_lbl_dir = out_dir / "labels" / "test"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    total_boxes = 0
    dropped = 0
    for stem in chosen:
        img_p = imgs[stem]
        xml_p = xmls[stem]
        _, _, boxes, ignored = parse_voc_xml(xml_p, img_p, label_map={"pothole": 3, "Pothole": 3})
        dropped += len(ignored)
        if not boxes:
            continue
        shutil.copy2(img_p, out_img_dir / img_p.name)
        write_yolo_label(out_lbl_dir / f"{stem}.txt", boxes)
        total_boxes += len(boxes)

    yaml_path = out_dir.parent / "yamls" / "eval_ood_kaggle.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "path": str(out_dir.resolve()),
        "train": "images/test",
        "val": "images/test",
        "test": "images/test",
        "names": {cid: CLASSES[cid].code for cid in sorted(CLASSES)},
    }
    yaml_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    print(f"[+] OOD Kaggle Potholes test set ready: {len(list(out_img_dir.iterdir()))} imgs, {total_boxes} D40 boxes (dropped={dropped})")
    print(f"[+] YAML written to: {yaml_path}")


if __name__ == "__main__":
    main()
