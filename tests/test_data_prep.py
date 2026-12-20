from pathlib import Path

from PIL import Image
import pytest

from roadvision.data_prep import (
    SampleRecord,
    cap_country_records,
    compute_dhash,
    compute_sha256,
    group_stratified_split,
    parse_voc_xml,
    write_yolo_label,
)


def _write_xml(path: Path, objects: list[tuple[str, int, int, int, int]]) -> None:
    obj_xml = "".join(
        f"<object><name>{name}</name><bndbox>"
        f"<xmin>{x1}</xmin><ymin>{y1}</ymin><xmax>{x2}</xmax><ymax>{y2}</ymax>"
        f"</bndbox></object>"
        for name, x1, y1, x2, y2 in objects
    )
    path.write_text(f"<annotation>{obj_xml}</annotation>", encoding="utf-8")


def test_parse_voc_xml_uses_real_non_square_dimensions(tmp_path: Path):
    # Deliberately NOT 640x640!
    img_p = tmp_path / "india_sample.jpg"
    Image.new("RGB", (720, 480), color=(120, 120, 120)).save(img_p)
    xml_p = tmp_path / "india_sample.xml"
    _write_xml(
        xml_p,
        [
            ("D00", 180, 120, 540, 360),   # valid: xc=0.5, yc=0.5, w=0.5, h=0.5
            ("D40", 300, 100, 300, 200),   # degenerate (width=0) -> dropped
            ("D44", 10, 10, 100, 100),     # excluded class -> logged in ignored
            ("D10", -20, 0, 999, 480),     # clamped to [0..720, 0..480]
        ],
    )

    w, h, boxes, ignored = parse_voc_xml(xml_p, img_p)
    assert (w, h) == (720, 480)
    assert len(boxes) == 2
    assert boxes[0][0] == 0
    assert boxes[0][1:] == pytest.approx((0.5, 0.5, 0.5, 0.5))
    assert boxes[1][0] == 1
    assert boxes[1][1:] == pytest.approx((0.5, 0.5, 1.0, 1.0))
    assert "degenerate:D40" in ignored
    assert "D44" in ignored


def test_empty_xml_writes_empty_label_file(tmp_path: Path):
    img_p = tmp_path / "clean.jpg"
    Image.new("RGB", (600, 600), color=(180, 180, 180)).save(img_p)
    xml_p = tmp_path / "clean.xml"
    _write_xml(xml_p, [])

    _, _, boxes, _ = parse_voc_xml(xml_p, img_p)
    assert boxes == []
    lbl_p = tmp_path / "labels" / "clean.txt"
    write_yolo_label(lbl_p, boxes)
    assert lbl_p.exists()
    assert lbl_p.read_text(encoding="utf-8") == ""


def test_group_stratified_split_keeps_duplicates_together_and_preserves_negatives(tmp_path: Path):
    records = []
    # Create 20 unique positive images + 10 negatives + 2 exact duplicates of sample 0
    for i in range(30):
        img_p = tmp_path / f"img_{i}.png"
        # Different horizontal gradient so dhash differs across distinct samples
        im = Image.new("L", (32, 32))
        px = im.load()
        for x in range(32):
            for y in range(32):
                px[x, y] = (x * (i + 1) + y * (i % 5 + 1)) % 256
        im.convert("RGB").save(img_p)
        boxes = () if i >= 20 else ((3 if i < 6 else 0, 0.5, 0.5, 0.2, 0.2),)
        records.append(
            SampleRecord(
                sample_id=f"US__{i}",
                country="United_States" if i % 2 == 0 else "India",
                image_path=img_p,
                width=32,
                height=32,
                boxes=boxes,
                ignored_labels=(),
                sha256=compute_sha256(img_p),
                dhash=compute_dhash(img_p),
            )
        )

    # Exact duplicate of record 0
    dup_p = tmp_path / "img_0_dup.png"
    dup_p.write_bytes(records[0].image_path.read_bytes())
    records.append(
        SampleRecord(
            sample_id="US__0_dup",
            country="United_States",
            image_path=dup_p,
            width=32,
            height=32,
            boxes=records[0].boxes,
            ignored_labels=(),
            sha256=compute_sha256(dup_p),
            dhash=compute_dhash(dup_p),
        )
    )

    splits, dedup = group_stratified_split(records, ratios=(0.70, 0.15, 0.15), seed=42)
    assert len(splits) == len(records)
    assert dedup["exact_dupe_links"] >= 1
    # Exact duplicate MUST be assigned to the exact same split as original!
    assert splits[0] == splits[-1]
    # Negative images preserved across splits
    neg_splits = [splits[i] for i in range(20, 30)]
    assert "train" in neg_splits
    assert set(splits) == {"train", "val", "test"}


def test_cap_country_records_always_retains_rare_d40(tmp_path: Path):
    dummy = tmp_path / "x.jpg"
    dummy.write_bytes(b"0")
    recs = [
        SampleRecord(f"d40_{i}", "US", dummy, 640, 640, ((3, 0.5, 0.5, 0.1, 0.1),), (), f"h4_{i}", i)
        for i in range(5)
    ] + [
        SampleRecord(f"d00_{i}", "US", dummy, 640, 640, ((0, 0.5, 0.5, 0.1, 0.1),), (), f"h0_{i}", 100 + i)
        for i in range(20)
    ] + [
        SampleRecord(f"neg_{i}", "US", dummy, 640, 640, (), (), f"hn_{i}", 200 + i)
        for i in range(20)
    ]
    kept = cap_country_records(recs, max_images=12, max_negative_ratio=0.25, seed=42)
    assert len(kept) == 12
    assert sum(any(b[0] == 3 for b in r.boxes) for r in kept) == 5
