"""Safe CSV and GPX track parsers for optional real GPS tagging of dashcam videos."""

from pathlib import Path
from typing import List, Tuple, Union
import xml.etree.ElementTree as ET

import pandas as pd

from .contracts import RoadVisionError


class GPSTrackError(RoadVisionError):
    """Raised when an uploaded GPS track (.csv or .gpx) is invalid or empty."""


def _validate_point(lat: float, lon: float) -> Tuple[float, float]:
    if not (-90.0 <= lat <= 90.0) or not (-180.0 <= lon <= 180.0):
        raise GPSTrackError(f"Out-of-range coordinate: lat={lat}, lon={lon}")
    return (float(lat), float(lon))


def parse_gps_csv(source: Union[str, Path]) -> List[Tuple[float, float]]:
    """Parse a CSV containing lat/lon (or latitude/longitude) columns."""
    df = pd.read_csv(source)
    if df.empty:
        raise GPSTrackError("GPS CSV file is empty.")
    cols = {c.strip().lower(): c for c in df.columns}
    lat_col = cols.get("lat") or cols.get("latitude")
    lon_col = cols.get("lon") or cols.get("lng") or cols.get("longitude")
    if not lat_col or not lon_col:
        raise GPSTrackError(
            f"GPS CSV must contain lat/lon (or latitude/longitude) columns. Found: {list(df.columns)}"
        )

    points: List[Tuple[float, float]] = []
    for _, row in df.iterrows():
        lat_val, lon_val = row[lat_col], row[lon_col]
        if pd.isna(lat_val) or pd.isna(lon_val):
            continue
        points.append(_validate_point(float(lat_val), float(lon_val)))

    if not points:
        raise GPSTrackError("No valid coordinate rows found in GPS CSV.")
    return points


def parse_gps_gpx(source: Union[str, Path]) -> List[Tuple[float, float]]:
    """Parse <trkpt lat='...' lon='...'> points from a standard GPX XML file."""
    try:
        tree = ET.parse(source)
    except ET.ParseError as exc:
        raise GPSTrackError(f"Malformed GPX XML: {exc}") from exc

    root = tree.getroot()
    points: List[Tuple[float, float]] = []
    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if tag in {"trkpt", "rtept", "wpt"} and "lat" in elem.attrib and "lon" in elem.attrib:
            points.append(_validate_point(float(elem.attrib["lat"]), float(elem.attrib["lon"])))

    if not points:
        raise GPSTrackError("No track/route/way points found in GPX file.")
    return points


def parse_gps_file(path: Union[str, Path]) -> List[Tuple[float, float]]:
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".csv":
        return parse_gps_csv(p)
    if ext == ".gpx":
        return parse_gps_gpx(p)
    raise GPSTrackError(f"Unsupported GPS file format '{ext}'. Expected .csv or .gpx.")
