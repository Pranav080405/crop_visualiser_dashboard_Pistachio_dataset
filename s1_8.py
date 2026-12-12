r"""
================================================================================
SCRIPT 2 - EDGE PIPELINE (Raspberry Pi 4B / laptop / Jetson) + LOCAL DASHBOARD
================================================================================
Reads the Sequoia captures as they are written to the image folder and, per capture:
  - Enforces KML boundary (queried from weights&kml):
      * Waits until the drone enters the KML polygon before starting processing/uploads
      * Immediately stops capture processing as soon as the drone exits the KML polygon
  - YOLOv8 segmentation, NDVI, NDRE, live 2D incremental SIFT mosaic
  - shows them on the local dashboard (http://localhost:5000, optional Cloudflare link)
  - uploads the PROCESSED products + live_state.json directly to the SFTP server
    (local staging files are deleted immediately after upload; nothing saved locally):
        <base>/processed/<session>/{segmentation,ndvi,ndre,mosaic,orthomosaic}_output/
        <base>/processed/<session>/live_state.json            (-> Script 1 dashboard)

When the sortie is over (KML exit / --total / --idle-timeout / SORTIE_DONE marker):
  1. writes mission.json (captures_complete = true)  -> Script 3 starts sending RAW images
  2. runs the true orthorectification + orthomosaic pipeline (SfM + bundle adjustment +
     dense stereo DEM + orthorectification + seams + multiband blending) ON THE BUFFERED
     IN-BOUNDARY IMAGES, uploads all products to SFTP, and cleans up temporary files.
================================================================================
"""
import argparse
import io
import os
import re
import csv
import sys
import math
import time
import json
import shutil
import platform
import tempfile
import zipfile
import threading
import queue
import xml.etree.ElementTree as ET
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any, Iterable, Callable

import cv2
import numpy as np
import tifffile
from PIL import Image

try:
    from scipy import ndimage
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    from scipy.spatial.transform import Rotation as Rot
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

# ==============================================================================
# 1. DIRECTORY & SFTP CONFIGURATION
# ==============================================================================
IS_WINDOWS = os.name == "nt"
# ARM (Raspberry Pi) gets lighter processing defaults; EDGE_LITE=1 / 0 forces it on / off.
IS_ARM = (os.environ.get("EDGE_LITE") == "1" if os.environ.get("EDGE_LITE") in ("0", "1")
          else platform.machine().lower() in ("aarch64", "arm64", "armv7l", "armv8l"))
_default_pista = Path("/home/pi4b/PiProjects/crop_seg/pistachio_dataset/images_nadir_RGB")
_default_sequoia = Path("/home/pi4b/PiProjects/crop_seg/Parrot Sequioa_NRSC")
_default_in = _default_pista if _default_pista.is_dir() else _default_sequoia
LOCAL_FOLDER = Path(os.environ.get("SEQUOIA_IMAGE_DIR", str(_default_in)))
SFTP_DATASET_FOLDER = os.environ.get("NRSC_DATASET_FOLDER", "")   # empty by default: save raw and processed directly under Transmit_complete_data

_default_pi_proc = (
    Path("/home/pi4b/PiProjects/crop_seg/processed_local")
    if Path("/home/pi4b").exists()
    else Path(__file__).resolve().parent / "processed_local"
)
LOCAL_PROCESSED_ROOT = Path(os.environ.get(
    "NRSC_LOCAL_PROCESSED_DIR",
    str(_default_pi_proc)
))
STAGE_ROOT_DIR = Path(tempfile.mkdtemp(prefix="nrsc_proc_work_"))
LOCAL_OUTPUT_DIR = LOCAL_PROCESSED_ROOT

def find_crop_seg_dir() -> Path:
    candidates = [
        Path("/home/pi4b/PiProjects/crop_seg"),
        Path("/home/pi4b/crop_seg"),
        Path.home() / "PiProjects" / "crop_seg",
        Path.home() / "crop_seg",
        Path("/home/pi/PiProjects/crop_seg"),
        Path("/home/pi/crop_seg"),
        Path(__file__).resolve().parent.parent / "crop_seg",
        Path(__file__).resolve().parent / "crop_seg",
        Path(r"C:\Sequoia_SFTP_Uploader\crop_seg") if IS_WINDOWS else None,
        Path(r"C:\crop_seg") if IS_WINDOWS else None,
    ]
    for c in candidates:
        if c and c.is_dir():
            return c
    return Path("/home/pi4b/PiProjects/crop_seg")

def resolve_weights_kml_dir() -> Path:
    env_dir = os.environ.get("NRSC_WEIGHTS_KML_DIR") or os.environ.get("WEIGHTS_KML_DIR")
    if env_dir and Path(env_dir).is_dir():
        return Path(env_dir)
    crop_seg = find_crop_seg_dir()
    candidates = [
        crop_seg / "weights&kml",
        Path(r"/home/pi4b/PiProjects/crop_seg/weights&kml"),
        Path.home() / "PiProjects" / "crop_seg" / "weights&kml",
        Path.home() / "crop_seg" / "weights&kml",
        Path(__file__).resolve().parent / "weights&kml",
        Path.cwd() / "weights&kml",
        Path(__file__).resolve().parent.parent / "crop_seg" / "weights&kml",
        Path(r"C:\Sequoia_SFTP_Uploader\crop_seg\weights&kml") if IS_WINDOWS else None,
        Path(r"C:\Sequoia_SFTP_Uploader\weights&kml") if IS_WINDOWS else None,
        Path(r"C:\crop_seg\weights&kml") if IS_WINDOWS else None,
    ]
    for c in candidates:
        if c and c.is_dir():
            return c
    return crop_seg / "weights&kml"

# KML Directory Settings & Survey Field Configuration (searched in weights&kml)
WEIGHTS_KML_DIR = resolve_weights_kml_dir()
KML_FILE_PATH = str(WEIGHTS_KML_DIR / "asdma.kml")

DEFAULT_KML_CONTENT = """<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
  <Document>
    <name>NRSC Agriculture Survey Field</name>
    <Placemark>
      <name>Survey Field Boundary</name>
      <Polygon>
        <outerBoundaryIs>
          <LinearRing>
            <coordinates>
              78.4450,17.4670,549.0
              78.4500,17.4670,549.0
              78.4500,17.4710,549.0
              78.4450,17.4710,549.0
              78.4450,17.4670,549.0
            </coordinates>
          </LinearRing>
        </outerBoundaryIs>
      </Polygon>
    </Placemark>
  </Document>
</kml>
"""

ALLOWED_KML_EXTENSIONS = {".kml", ".kmz"}

def resolve_kml_dir() -> Path:
    candidates = [
        WEIGHTS_KML_DIR,
        Path(__file__).resolve().parent / "kml",
        Path.cwd() / "kml",
    ]
    for c in candidates:
        if c.is_dir():
            return c
    fallback = STAGE_ROOT_DIR / "kml"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback

KML_DIR = resolve_kml_dir()

# SFTP Server details
SFTP_HOST = os.environ.get("NRSC_SFTP_HOST", "ftp5.nrsc.gov.in")
SFTP_PORT = int(os.environ.get("NRSC_SFTP_PORT", "22"))
SFTP_USERNAME = "hrdpg_nrsc"
SFTP_PASSWORD = os.environ.get("NRSC_SFTP_PASSWORD", "")   # empty -> prompted at start-up

REMOTE_PARENT = "Transmit_complete_data"

REMOTE_PROCESSED_SUBFOLDERS = {
    "segmentation": "segmentation_output",
    "ndvi":         "ndvi_output",
    "ndre":         "ndre_output",
    "mosaic":       "mosaic_output",
    "orthomosaic":  "orthomosaic_output",
}

RGB_WORK_WIDTH = 960 if IS_ARM else 1280
MOSAIC_PREVIEW_MAX_DIM = 1600 if IS_ARM else 2400
JPEG_QUALITY = 90
BLACK_CORNER_THRESH = 15
EDGE_MARGIN = 0.02
SEAM_FEATHER_PX = 12

SIFT_FEATURES = 2500
SIFT_RATIO = 0.70
MIN_INLIERS = 8

CONNECT_TIMEOUT = 25
SOCKET_TIMEOUT = 15
CHUNK_SIZE = 1024 * 1024
DASHBOARD_PORT = 5000

RAW_BANDS = ["RGB", "REG", "RED", "NIR", "GRE"]
CAPTURE_REGEX = re.compile(
    r"^(?P<cap>.+)_(?P<band>RGB|REG|RED|NIR|GRE)\.(?P<ext>jpg|jpeg|tif|tiff)$",
    re.IGNORECASE
)


# ==============================================================================
# 2. KML / KMZ PARSER, SEARCH & TERMINAL QUERY
# ==============================================================================
def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].split(":")[-1]


def parse_coordinate_text(value: Optional[str]) -> List[List[float]]:
    points: List[List[float]] = []
    for token in (value or "").replace("\n", " ").replace("\t", " ").split():
        parts = token.split(",")
        if len(parts) >= 2:
            try:
                lon, lat = float(parts[0]), float(parts[1])
                alt = float(parts[2]) if len(parts) > 2 and parts[2] else 0.0
                if -180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0:
                    points.append([lon, lat, alt])
            except ValueError:
                continue
    return points


def extract_kml_bytes(data: bytes) -> bytes:
    if data[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            kml_files = [n for n in archive.namelist() if n.lower().endswith(".kml") and not n.startswith("__MACOSX/")]
            if not kml_files:
                raise ValueError("No .kml file found in the KMZ archive.")
            doc_file = next((n for n in kml_files if Path(n).name.lower() == "doc.kml"), kml_files[0])
            return archive.read(doc_file)
    return data


def parse_kml_data(data: bytes, filename: str = "kml") -> Dict[str, Any]:
    xml_data = extract_kml_bytes(data)
    root = ET.fromstring(xml_data)

    features: List[Dict[str, Any]] = []
    flight_paths: List[List[List[float]]] = []
    points: List[List[float]] = []

    for placemark in root.iter():
        if local_name(placemark.tag) != "Placemark":
            continue

        name = "Feature"
        for child in placemark:
            if local_name(child.tag) == "name" and child.text:
                name = child.text.strip()
                break

        for geom in placemark.iter():
            kind = local_name(geom.tag)
            if kind == "Polygon":
                coords_el = next((x for x in geom.iter() if local_name(x.tag) == "coordinates"), None)
                pts = parse_coordinate_text(coords_el.text if coords_el is not None else None)
                if len(pts) >= 3:
                    if pts[0][:2] != pts[-1][:2]:
                        pts.append(pts[0])
                    features.append({
                        "type": "Feature",
                        "properties": {"name": name, "kind": "boundary"},
                        "geometry": {"type": "Polygon", "coordinates": [pts]}
                    })
            elif kind == "LineString":
                coords_el = next((x for x in geom.iter() if local_name(x.tag) == "coordinates"), None)
                pts = parse_coordinate_text(coords_el.text if coords_el is not None else None)
                if len(pts) >= 2:
                    features.append({
                        "type": "Feature",
                        "properties": {"name": name, "kind": "flight_path"},
                        "geometry": {"type": "LineString", "coordinates": pts}
                    })
                    flight_paths.append(pts)
            elif kind == "Point":
                coords_el = next((x for x in geom.iter() if local_name(x.tag) == "coordinates"), None)
                pts = parse_coordinate_text(coords_el.text if coords_el is not None else None)
                if pts:
                    features.append({
                        "type": "Feature",
                        "properties": {"name": name, "kind": "point"},
                        "geometry": {"type": "Point", "coordinates": pts[0]}
                    })
                    points.append(pts[0])

    for track in root.iter():
        if local_name(track.tag) == "Track":
            track_pts = []
            for coord in track:
                if local_name(coord.tag) == "coord" and coord.text:
                    parts = coord.text.strip().split()
                    if len(parts) >= 2:
                        try:
                            lon, lat = float(parts[0]), float(parts[1])
                            alt = float(parts[2]) if len(parts) > 2 else 0.0
                            track_pts.append([lon, lat, alt])
                        except ValueError:
                            pass
            if len(track_pts) >= 2:
                features.append({
                    "type": "Feature",
                    "properties": {"name": "Flight Track", "kind": "flight_path"},
                    "geometry": {"type": "LineString", "coordinates": track_pts}
                })
                flight_paths.append(track_pts)

    drone_pos = flight_paths[0][0] if flight_paths else (points[0] if points else None)
    return {
        "loaded": len(features) > 0,
        "filename": filename,
        "feature_count": len(features),
        "has_flight_path": len(flight_paths) > 0,
        "drone_position": drone_pos,
        "geojson": {"type": "FeatureCollection", "features": features}
    }


def is_point_in_polygon(lat: float, lon: float, poly_pts: List[List[float]]) -> bool:
    if len(poly_pts) < 3:
        return True
    inside = False
    n = len(poly_pts)
    p1x, p1y = poly_pts[0][0], poly_pts[0][1]  # lon, lat
    for i in range(1, n + 1):
        p2x, p2y = poly_pts[i % n][0], poly_pts[i % n][1]
        if min(p1y, p2y) < lat <= max(p1y, p2y):
            if lon <= max(p1x, p2x):
                x_inters = (lat - p1y) * (p2x - p1x) / (p2y - p1y + 1e-12) + p1x
                if p1x == p2x or lon <= x_inters:
                    inside = not inside
        p1x, p1y = p2x, p2y
    return inside


def check_drone_in_kml_boundary(lat: Optional[float], lon: Optional[float], kml_dict: Dict[str, Any]) -> bool:
    if lat is None or lon is None:
        return False
    if not kml_dict or not kml_dict.get("loaded") or not kml_dict.get("geojson"):
        return True
    features = kml_dict.get("geojson", {}).get("features", [])
    found_poly = False
    for f in features:
        geom = f.get("geometry", {})
        if geom.get("type") == "Polygon":
            coords = geom.get("coordinates", [])
            if coords and len(coords[0]) >= 3:
                found_poly = True
                if is_point_in_polygon(lat, lon, coords[0]):
                    return True
    return not found_poly  # If no polygon feature, default inside


def find_kml_in_weights_dir(kml_name: str, kml_dir: Path) -> Optional[Path]:
    """Search for the KML file given by the user in the specified directory."""
    if not kml_dir.is_dir():
        return None
    name_clean = Path(kml_name.strip().strip("'\"")).name
    if not name_clean:
        return None

    # 1. Exact name match
    direct = kml_dir / name_clean
    if direct.is_file() and direct.suffix.lower() in ALLOWED_KML_EXTENSIONS:
        return direct

    # 2. Case-insensitive exact match
    for p in kml_dir.iterdir():
        if p.is_file() and p.name.lower() == name_clean.lower():
            return p

    # 3. Match with .kml or .kmz appended if user omitted extension
    for ext in ALLOWED_KML_EXTENSIONS:
        target_name = f"{name_clean}{ext}".lower()
        for p in kml_dir.iterdir():
            if p.is_file() and p.name.lower() == target_name:
                return p

    # 4. Match by stem (e.g. user entered asdma.kml and file is asdma.kmz or vice versa)
    stem_target = Path(name_clean).stem.lower()
    for p in kml_dir.iterdir():
        if p.is_file() and p.stem.lower() == stem_target and p.suffix.lower() in ALLOWED_KML_EXTENSIONS:
            return p

    return None


CURRENT_ACTIVE_KML: Optional[Dict[str, Any]] = None


def query_and_resolve_kml(cli_kml: str = "") -> Tuple[Path, Dict[str, Any]]:
    """
    Queries the terminal for the KML file name upon execution (just like SFTP password)
    and searches the 'weights&kml' folder to find and load the file.
    """
    global CURRENT_ACTIVE_KML, KML_FILE_PATH
    weights_dir = resolve_weights_kml_dir()

    search_dirs = [weights_dir]
    for d in [Path(__file__).resolve().parent / "weights&kml", Path.cwd() / "weights&kml", KML_DIR, Path("kml"), Path.cwd()]:
        if d.is_dir() and d not in search_dirs:
            search_dirs.append(d)

    available_files: List[str] = []
    if weights_dir.is_dir():
        available_files = [p.name for p in weights_dir.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED_KML_EXTENSIONS]

    kml_input = cli_kml.strip() if cli_kml else os.environ.get("NRSC_KML_FILE", "").strip()

    while True:
        if not kml_input:
            if available_files:
                print(f"[KML] Files available in '{weights_dir.name}': {', '.join(sorted(available_files))}")
            default_kml = "asdma.kml" if "asdma.kml" in [f.lower() for f in available_files] or not available_files else sorted(available_files)[0]
            try:
                user_val = input(f"Enter KML file name to use from '{weights_dir.name}' [default: {default_kml}]: ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nAborted.")
                sys.exit(0)

            kml_input = user_val if user_val else default_kml

        # Search the folder named "weights&kml"
        matched = find_kml_in_weights_dir(kml_input, weights_dir)

        # Fallback to secondary search directories if not found in primary weights&kml
        if not matched:
            for alt_dir in search_dirs[1:]:
                matched = find_kml_in_weights_dir(kml_input, alt_dir)
                if matched:
                    break

        if matched and matched.is_file():
            try:
                parsed = parse_kml_data(matched.read_bytes(), matched.name)
                if parsed.get("loaded"):
                    CURRENT_ACTIVE_KML = parsed
                    KML_FILE_PATH = str(matched)
                    print(f"[KML] Loaded geofence '{matched.name}' ({parsed.get('feature_count', 0)} features) from: {matched}")
                    return matched, parsed
                else:
                    print(f"[KML ERROR] File '{matched.name}' contains no valid boundary polygon or coordinates.")
            except Exception as e:
                print(f"[KML ERROR] Failed parsing '{matched.name}': {e}")
        else:
            print(f"[KML NOT FOUND] Could not find '{kml_input}' in folder '{weights_dir}'.")
            if available_files:
                print(f"                Available files: {', '.join(sorted(available_files))}")
            else:
                print(f"                Folder '{weights_dir}' contains no .kml or .kmz files.")

        # Re-prompt
        kml_input = ""


def load_active_kml(preferred_path: Optional[Path] = None) -> Dict[str, Any]:
    global CURRENT_ACTIVE_KML, KML_FILE_PATH
    if CURRENT_ACTIVE_KML is not None and not preferred_path:
        return CURRENT_ACTIVE_KML

    if preferred_path and preferred_path.is_file():
        try:
            parsed = parse_kml_data(preferred_path.read_bytes(), preferred_path.name)
            if parsed.get("loaded"):
                CURRENT_ACTIVE_KML = parsed
                KML_FILE_PATH = str(preferred_path)
                return parsed
        except Exception as e:
            print(f"[KML WARNING] Failed parsing {preferred_path}: {e}")

    # Fallback search if not already queried
    weights_dir = resolve_weights_kml_dir()
    for d in [weights_dir, KML_DIR, Path("kml"), Path(__file__).resolve().parent / "kml", Path.cwd()]:
        if d.is_dir():
            candidates = [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED_KML_EXTENSIONS]
            if candidates:
                asdma = next((p for p in candidates if p.name.lower() == "asdma.kml"), None)
                chosen = asdma or max(candidates, key=lambda p: p.stat().st_mtime)
                try:
                    parsed = parse_kml_data(chosen.read_bytes(), chosen.name)
                    if parsed.get("loaded"):
                        CURRENT_ACTIVE_KML = parsed
                        KML_FILE_PATH = str(chosen)
                        return parsed
                except Exception:
                    pass

    target_kml = STAGE_ROOT_DIR / "sample_farm_field.kml"
    target_kml.write_text(DEFAULT_KML_CONTENT, encoding="utf-8")
    parsed = parse_kml_data(target_kml.read_bytes(), target_kml.name)
    CURRENT_ACTIVE_KML = parsed
    KML_FILE_PATH = str(target_kml)
    return parsed

# ================================================================
# 3. CAPTURE DISCOVERY & GPS POSE EXTRACTION
# ================================================================
def natural_key(s: str) -> List[Any]:
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r"(\d+)", str(s))]


def discover_sequoia_captures(folder: Path) -> List[Tuple[str, Dict[str, Path]]]:
    grouped: Dict[str, Dict[str, Path]] = {}
    if not folder.exists():
        return []

    for file_path in folder.iterdir():
        if not file_path.is_file():
            continue
        m = CAPTURE_REGEX.match(file_path.name)
        if not m:
            continue
        cap_id = m.group("cap")
        band = m.group("band").upper()
        if cap_id not in grouped:
            grouped[cap_id] = {}
        grouped[cap_id][band] = file_path

    complete = []
    for cap_id in sorted(grouped.keys(), key=natural_key):
        bands = grouped[cap_id]
        if all(b in bands for b in RAW_BANDS):
            complete.append((cap_id, bands))
    return complete


RGB_ONLY_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def discover_rgb_captures(folder: Path) -> List[Tuple[str, Dict[str, Path]]]:
    """RGB-only dataset (e.g. pistachio nadir RGB): every image file is one capture."""
    if not folder.exists():
        return []
    out = []
    for p in folder.iterdir():
        if (p.is_file() and p.suffix.lower() in RGB_ONLY_EXTS and not p.name.startswith(".")
                and p.stat().st_size > 10_000):
            out.append((p.stem, {"RGB": p}))
    out.sort(key=lambda t: natural_key(t[0]))
    return out


class CaptureSource:
    """mode 'sequoia' = RGB+REG+RED+NIR+GRE files per capture, 'rgb' = RGB-only dataset,
    'auto' = Sequoia if any REG/RED/NIR/GRE band file exists in the folder, otherwise RGB-only."""

    def __init__(self, folder: Path, mode: str = "auto"):
        self.folder, self.mode = folder, mode

    def discover(self):
        if self.mode == "sequoia":
            return discover_sequoia_captures(self.folder)
        if self.mode == "rgb":
            return discover_rgb_captures(self.folder)
        if not self.folder.exists():
            return []
        has_bands = any((m := CAPTURE_REGEX.match(p.name)) and m.group("band").upper() != "RGB"
                        for p in self.folder.iterdir() if p.is_file())
        if has_bands:
            self.mode = "sequoia"
            return discover_sequoia_captures(self.folder)
        caps = discover_rgb_captures(self.folder)
        if caps:
            self.mode = "rgb"
        return caps


def na_tile(label: str, cap_id: str, size=(640, 480)) -> np.ndarray:
    t = np.full((size[1], size[0], 3), 30, np.uint8)
    cv2.putText(t, f"{label} not available", (40, size[1] // 2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (190, 190, 190), 2)
    cv2.putText(t, "RGB-only dataset: no NIR / RED / REG bands", (40, size[1] // 2 + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140, 140, 140), 1)
    cv2.putText(t, f"{label} | {cap_id}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 100, 100), 2)
    return t


def parse_dms(values, ref: str) -> Optional[float]:
    try:
        d = float(values[0])
        m = float(values[1])
        s = float(values[2])
        dec = d + (m / 60.0) + (s / 3600.0)
        if ref.upper() in ["S", "W"]:
            dec = -dec
        return dec
    except Exception:
        return None


def extract_gps_pose(img_path: Path, bands: Optional[Dict[str, Path]] = None) -> Dict[str, Any]:
    pose = {"lat": None, "lon": None, "alt": 549.0, "head": 0.0}
    candidates = [img_path]
    if bands:
        for b in ("RED", "NIR", "REG", "GRE"):
            if b in bands and bands[b] not in candidates:
                candidates.append(bands[b])

    try:
        from PIL import Image, ExifTags
    except Exception:
        return pose

    for p in candidates:
        try:
            with Image.open(p) as im:
                gps_info = None
                if hasattr(im, "_getexif"):
                    ex = im._getexif() or {}
                    gps_info = next((v for k, v in ex.items() if ExifTags.TAGS.get(k) == "GPSInfo"), None)
                if not gps_info and hasattr(im, "getexif"):
                    ex = im.getexif()
                    try:
                        gps_info = ex.get_ifd(0x8825)
                    except Exception:
                        gps_info = None
                if gps_info and 2 in gps_info and 4 in gps_info:
                    lat = parse_dms(gps_info.get(2), gps_info.get(1, "N"))
                    lon = parse_dms(gps_info.get(4), gps_info.get(3, "E"))
                    if lat is not None and lon is not None:
                        alt = gps_info.get(6, 549.0)
                        if isinstance(alt, tuple):
                            alt = float(alt[0]) / float(alt[1]) if alt[1] != 0 else 549.0
                        pose["lat"] = lat
                        pose["lon"] = lon
                        pose["alt"] = float(alt)
                        return pose
        except Exception:
            continue
    return pose


def bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    delta_lambda = math.radians(lon2 - lon1)
    y = math.sin(delta_lambda) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(delta_lambda)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


# ==============================================================================
# 4. YOLOV8 SEGMENTATION MODEL
# ==============================================================================
class YoloSegmenter:
    def __init__(self, weights_path: Path):
        from ultralytics import YOLO
        self.model = YOLO(str(weights_path))
        print(f"[YOLO] Loaded weights from: {weights_path}")

    def infer_and_draw(self, rgb_bgr: np.ndarray, cap_id: str) -> Tuple[np.ndarray, int]:
        results = self.model(rgb_bgr, verbose=False)
        rendered = rgb_bgr.copy()
        count = 0
        if results and len(results) > 0:
            res = results[0]
            count = len(res.boxes) if res.boxes is not None else 0
            if hasattr(res, "plot"):
                rendered = res.plot(boxes=True, masks=True)

        cv2.putText(rendered, f"YOLOv8-SEG | {cap_id} | Dets: {count}", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 229, 255), 2)
        return rendered, count


def load_yolo_model() -> Optional[YoloSegmenter]:
    crop_seg = find_crop_seg_dir()
    candidates = [
        crop_seg / "weights&kml" / "segment_best.pt",
        Path(r"C:\Sequoia_SFTP_Uploader\NRSC_Laptop_Dashboard\models\segment_best.pt"),
        Path(r"C:\Sequoia_SFTP_Uploader\models\segment_best.pt"),
        Path(__file__).resolve().parent / "models" / "segment_best.pt",
        Path(__file__).resolve().parent / "segment_best.pt",
        Path("segment_best.pt"),
        Path("yolov8n-seg.pt"),
    ]
    if os.environ.get("YOLO_MODEL_PATH"):
        candidates.insert(0, Path(os.environ["YOLO_MODEL_PATH"]))
    candidates += sorted(Path(__file__).resolve().parent.glob("*.pt"))      # any weights next to the script
    for p in candidates:
        if p.is_file():
            try:
                return YoloSegmenter(p)
            except Exception as e:
                print(f"[YOLO WARNING] Failed to load {p}: {e}")
    return None


# ==============================================================================
# 5. NDVI & NDRE (SEQUOIA MULTISPECTRAL)
# ==============================================================================
# ==============================================================================
# 5a. BAND ALIGNMENT (Sequoia bands are separate sensors -> mis-registered)
#     per capture: gradient images -> phase-correlation start -> coarse-to-fine ECC
#     (homography) -> quality check (fallback to identity) -> warp onto the reference
#     band -> keep only the area covered by ALL bands.  Applied BEFORE NDVI / NDRE.
# ==============================================================================
ALIGN_REFERENCE_BAND = "RED"     # spectrally in the middle of REG / NIR -> correlates with both
ALIGN_PYRAMID_LEVELS = 4         # 1280x960 -> 160x120 at the coarsest level
ALIGN_ECC_MAX_ITER = 150         # reference script: 300 (lower = faster per capture)
ALIGN_ECC_EPSILON = 1e-6
ALIGN_GRAD_BLUR_SIGMA = 1.5
ALIGN_MIN_ECC_CC = 0.30          # below this ECC correlation the result is rejected (identity used)
ALIGN_MAX_SHIFT_FRAC = 0.05      # a centre shift larger than this fraction of the width is rejected


def _to_unit(dn: np.ndarray) -> np.ndarray:
    """Robust 0-1 stretch (1st-99th percentile)."""
    lo, hi = np.percentile(dn, (1, 99))
    return np.clip((dn - lo) / (hi - lo + 1e-6), 0, 1).astype(np.float32)


def gradient_image(dn: np.ndarray) -> np.ndarray:
    """Blurred Sobel gradient magnitude: band-independent structure (edges survive the
    large brightness differences between spectral bands)."""
    img = cv2.GaussianBlur(_to_unit(dn), (0, 0), ALIGN_GRAD_BLUR_SIGMA)
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    g = cv2.magnitude(gx, gy)
    return (g / (g.max() + 1e-6)).astype(np.float32)


def _build_pyramid(img: np.ndarray, levels: int) -> List[np.ndarray]:
    pyr = [img]
    for _ in range(levels - 1):
        pyr.append(cv2.pyrDown(pyr[-1]))
    return pyr[::-1]          # coarsest first


def _warp_img(img, W, shape_hw, interp=cv2.INTER_LINEAR):
    h, w = shape_hw
    return cv2.warpPerspective(img, W, (w, h), flags=interp + cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _ncc(a, b, mask=None) -> float:
    """Zero-mean normalised cross-correlation."""
    if mask is not None:
        a, b = a[mask], b[mask]
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-12))


def _upscale_homography(Hc: np.ndarray) -> np.ndarray:
    S = np.diag([0.5, 0.5, 1.0])
    Hf = np.linalg.inv(S) @ Hc @ S
    return (Hf / Hf[2, 2]).astype(np.float32)


def _phase_correlation_init(ref, mov) -> np.ndarray:
    """Coarse translation guess. Both signs are tested (robust to convention)."""
    win = cv2.createHanningWindow((ref.shape[1], ref.shape[0]), cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(ref, mov, win)
    candidates = [np.eye(3, dtype=np.float32)]
    for sign in (1.0, -1.0):
        W = np.eye(3, dtype=np.float32)
        W[0, 2], W[1, 2] = sign * dx, sign * dy
        candidates.append(W)
    scores = [_ncc(ref, _warp_img(mov, W, ref.shape)) for W in candidates]
    return candidates[int(np.argmax(scores))]


def register_band(ref_grad: np.ndarray, mov_grad: np.ndarray):
    """Homography W with  warpPerspective(mov, W, WARP_INVERSE_MAP) ~ ref.
    Coarse-to-fine ECC, initialised with phase correlation."""
    ref_pyr = _build_pyramid(ref_grad, ALIGN_PYRAMID_LEVELS)
    mov_pyr = _build_pyramid(mov_grad, ALIGN_PYRAMID_LEVELS)
    W = _phase_correlation_init(ref_pyr[0], mov_pyr[0])
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, ALIGN_ECC_MAX_ITER, ALIGN_ECC_EPSILON)
    cc = -1.0
    for lvl, (r, m) in enumerate(zip(ref_pyr, mov_pyr)):
        try:
            cc, W = cv2.findTransformECC(r, m, W.astype(np.float32), cv2.MOTION_HOMOGRAPHY, criteria, None, 5)
        except cv2.error:
            pass                      # keep the previous estimate at this level
        if lvl < len(ref_pyr) - 1:
            W = _upscale_homography(W)
    return W.astype(np.float32), float(cc)


def align_bands(dn: Dict[str, np.ndarray], ref_band: str):
    """dn: {band: 2-D float32 DN}. Returns aligned DN dict, common-valid mask, per-band info."""
    ref = dn[ref_band]
    shape = ref.shape
    ref_g = gradient_image(ref)
    aligned = {ref_band: ref.copy()}
    valid_all = np.ones(shape, dtype=bool)
    info = {ref_band: dict(cc=1.0, ncc_before=1.0, ncc_after=1.0, used="reference", shift_px=(0.0, 0.0))}
    for band, arr in dn.items():
        if band == ref_band:
            continue
        mov_g = gradient_image(arr)
        W, cc = register_band(ref_g, mov_g)
        valid = _warp_img(np.ones(shape, dtype=np.float32), W, shape) > 0.999
        ncc_before = _ncc(ref_g, mov_g)
        ncc_after = _ncc(ref_g, _warp_img(mov_g, W, shape), valid)
        h_, w_ = shape
        p = W @ np.array([w_ / 2, h_ / 2, 1.0])
        shift = (float(p[0] / p[2] - w_ / 2), float(p[1] / p[2] - h_ / 2))
        used = "ECC homography"
        if ncc_after <= ncc_before:                # alignment did not help -> identity
            reason = "no improvement"
        elif cc < ALIGN_MIN_ECC_CC:                # ECC did not converge to a trustworthy match
            reason = f"low cc {cc:.2f}"
        elif math.hypot(*shift) > ALIGN_MAX_SHIFT_FRAC * w_:
            reason = f"implausible shift {math.hypot(*shift):.0f}px"
        else:
            reason = None
        if reason:
            W = np.eye(3, dtype=np.float32)
            valid = np.ones(shape, dtype=bool)
            ncc_after = ncc_before
            shift = (0.0, 0.0)
            used = f"identity (fallback: {reason})"
        aligned[band] = _warp_img(arr, W, shape)
        valid_all &= valid
        info[band] = dict(cc=cc, ncc_before=ncc_before, ncc_after=ncc_after, used=used, shift_px=shift)
    return aligned, valid_all, info


def largest_valid_rectangle(mask: np.ndarray, ds: int = 4):
    """Largest axis-aligned rectangle containing only True pixels (histogram + stack method),
    searched on a `ds`-times reduced mask for speed. Returns (r0, r1, c0, c1), end-exclusive."""
    h, w = mask.shape
    small = (cv2.resize(mask.astype(np.float32), (max(1, w // ds), max(1, h // ds)),
                        interpolation=cv2.INTER_AREA) > 0.999) if ds > 1 else mask
    sh, sw = small.shape
    heights = np.zeros(sw, dtype=np.int32)
    best_area, best = 0, None
    for r in range(sh):
        heights = np.where(small[r], heights + 1, 0)
        hl = heights.tolist() + [0]
        stack = []
        for c, cur in enumerate(hl):
            start = c
            while stack and stack[-1][1] >= cur:
                s_idx, hgt = stack.pop()
                area = hgt * (c - s_idx)
                if area > best_area:
                    best_area, best = area, (r - hgt + 1, r + 1, s_idx, c)
                start = s_idx
            stack.append((start, cur))
    if best is None:
        raise RuntimeError("no region is covered by all bands after alignment")
    r0, r1, c0, c1 = best
    return (max(0, r0 * ds), min(h, r1 * ds), max(0, c0 * ds), min(w, c1 * ds))


def _false_colour(nir, red, third) -> np.ndarray:
    chans = []
    for band in (nir, red, third):                 # R = NIR, G = RED, B = REG
        b = np.nan_to_num(band, nan=0.0)
        lo, hi = np.percentile(b, (1, 99))
        chans.append((np.clip((b - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8))
    return cv2.merge(chans[::-1])                  # BGR for OpenCV


def align_sequoia_bands(nir_raw, red_raw, reg_raw, want_qc: bool = False) -> Dict[str, Any]:
    """Align NIR and REG onto RED, crop to the area covered by all three bands.
    Returns float32 DN arrays (NaN outside the common area) plus a validity mask."""
    red = red_raw.astype(np.float32)
    h, w = red.shape[:2]

    def same_size(a):
        a = a.astype(np.float32)
        return cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA) if a.shape[:2] != (h, w) else a

    dn = {ALIGN_REFERENCE_BAND: red, "NIR": same_size(nir_raw), "REG": same_size(reg_raw)}
    aligned, valid_all, info = align_bands(dn, ALIGN_REFERENCE_BAND)
    r0, r1, c0, c1 = largest_valid_rectangle(valid_all)
    mask = valid_all[r0:r1, c0:c1]
    out = {}
    for b, a in aligned.items():
        cropped = a[r0:r1, c0:c1].copy()
        cropped[~mask] = np.nan
        out[b] = cropped
    qc = None
    if want_qc:
        before = _false_colour(dn["NIR"][r0:r1, c0:c1], dn["RED"][r0:r1, c0:c1], dn["REG"][r0:r1, c0:c1])
        after = _false_colour(out["NIR"], out["RED"], out["REG"])
        qc = np.hstack([before, after])
        if qc.shape[1] > 1800:
            qc = cv2.resize(qc, None, fx=1800 / qc.shape[1], fy=1800 / qc.shape[1], interpolation=cv2.INTER_AREA)
    return {"nir": out["NIR"], "red": out["RED"], "reg": out["REG"], "valid": mask,
            "info": info, "rect": (r0, r1, c0, c1), "frac": mask.size / float(h * w), "qc": qc}


def to_float32(band: np.ndarray) -> np.ndarray:
    if band.dtype == np.uint8:
        return band.astype(np.float32) / 255.0
    if band.dtype == np.uint16:
        return band.astype(np.float32) / 65535.0
    return band.astype(np.float32)


def compute_ndvi(nir_raw: np.ndarray, red_raw: np.ndarray, cap_id: str, valid: Optional[np.ndarray] = None) -> np.ndarray:
    h, w = red_raw.shape[:2]
    nir_resized = cv2.resize(nir_raw, (w, h), interpolation=cv2.INTER_AREA) if nir_raw.shape[:2] != (h, w) else nir_raw

    nir = to_float32(nir_resized)
    red = to_float32(red_raw)

    denom = nir + red
    denom[denom == 0] = 1e-6
    ndvi = (nir - red) / denom
    ndvi_clipped = np.nan_to_num(np.clip(ndvi, -1.0, 1.0), nan=0.0)

    # Scale [-1.0, 1.0] to normalized range [0, 255]
    gray = ((ndvi_clipped + 1.0) * 127.5).astype(np.uint8)
    if valid is not None:
        gray[~valid] = 0
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    cv2.putText(bgr, f"NDVI | {cap_id}", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 230, 118), 2)
    return bgr


def compute_ndre(nir_raw: np.ndarray, reg_raw: np.ndarray, cap_id: str, valid: Optional[np.ndarray] = None) -> np.ndarray:
    h, w = reg_raw.shape[:2]
    nir_resized = cv2.resize(nir_raw, (w, h), interpolation=cv2.INTER_AREA) if nir_raw.shape[:2] != (h, w) else nir_raw

    nir = to_float32(nir_resized)
    reg = to_float32(reg_raw)

    denom = nir + reg
    denom[denom == 0] = 1e-6
    ndre = (nir - reg) / denom
    ndre_clipped = np.nan_to_num(np.clip(ndre, -1.0, 1.0), nan=0.0)

    # Scale [-1.0, 1.0] to normalized range [0, 255]
    gray = ((ndre_clipped + 1.0) * 127.5).astype(np.uint8)
    if valid is not None:
        gray[~valid] = 0
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    cv2.putText(bgr, f"NDRE | {cap_id}", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 171, 0), 2)
    return bgr


# ==============================================================================
# 6b. EXACT INCREMENTAL RGB MOSAIC (from incremental_rgb_mosaic.py)
# ==============================================================================
INC_CANVAS_SCALE = 0.5
INC_MAX_CANVAS_PX = 24_000_000
INC_SEAM_FEATHER_PX = 24
INC_EDGE_MARGIN = 0.02
INC_BLACK_CORNER_THRESH = 12
INC_FEATURES = 3000
INC_CONTRAST = 0.02
INC_RATIO = 0.75
INC_REPROJ_PX = 3.0
INC_MIN_INLIERS = 20
INC_MIN_INLIER_RATIO = 0.20
INC_K_NEIGHBOURS = 4
INC_GPS_GATE_FRAC = 0.6
INC_KEEP_FEATURES = 240
INC_RGB_GAIN_COMP = True
INC_WORK_WIDTH = 1000
INC_PREVIEW_MAX_DIM = 1400


def _inc_corners_of(w: int, h: int) -> np.ndarray:
    return np.float64([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)


_inc_edge_cache: Dict[Tuple[int, int], np.ndarray] = {}


def _inc_edge_mask(h: int, w: int) -> np.ndarray:
    key = (h, w)
    if key not in _inc_edge_cache:
        m = max(2, int(INC_EDGE_MARGIN * min(h, w)))
        v = np.full((h, w), 255, np.uint8)
        v[:m], v[-m:], v[:, :m], v[:, -m:] = 0, 0, 0, 0
        _inc_edge_cache[key] = v
    return _inc_edge_cache[key]


def inc_rgb_valid_mask(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    valid = _inc_edge_mask(h, w).copy()
    dark = (cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) < INC_BLACK_CORNER_THRESH).astype(np.uint8)
    if dark.any():
        flood = np.zeros((h + 2, w + 2), np.uint8)
        for x, y in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
            if dark[y, x] == 1:
                cv2.floodFill(dark, flood, (x, y), 2)
        vig = (dark == 2).astype(np.uint8)
        if vig.any():
            valid[cv2.dilate(vig, np.ones((9, 9), np.uint8)) > 0] = 0
    return valid


def inc_read_rgb(path: Path, target_w: int = INC_WORK_WIDTH) -> Optional[np.ndarray]:
    flag = cv2.IMREAD_COLOR
    try:
        with Image.open(path) as im:
            w0 = im.size[0]
        for f, fl in ((8, cv2.IMREAD_REDUCED_COLOR_8), (4, cv2.IMREAD_REDUCED_COLOR_4),
                      (2, cv2.IMREAD_REDUCED_COLOR_2)):
            if w0 / f >= target_w:
                flag = fl
                break
    except Exception:
        pass
    img = cv2.imread(str(path), flag | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        return None
    if img.shape[1] > target_w * 1.05:
        h = int(round(img.shape[0] * target_w / img.shape[1]))
        img = cv2.resize(img, (target_w, h), interpolation=cv2.INTER_AREA)
    return img


def inc_read_gps(path: Path) -> Optional[Tuple[float, float]]:
    try:
        with Image.open(path) as im:
            gps = im.getexif().get_ifd(0x8825)
        if gps and 2 in gps and 4 in gps:
            lat = parse_dms(gps[2], gps.get(1, "N"))
            lon = parse_dms(gps[4], gps.get(3, "E"))
            if lat is not None and lon is not None:
                return float(lat), float(lon)
    except Exception:
        pass
    return None


class IncrementalRgbCanvas:
    def __init__(self, channels: int = 3, dtype: Any = np.uint8, scale: Optional[float] = None):
        self.C, self.dtype = channels, dtype
        self.s = INC_CANVAS_SCALE if scale is None else float(scale)
        self.ox = 0.0
        self.oy = 0.0
        self.val: Optional[np.ndarray] = None
        self.dist: Optional[np.ndarray] = None
        self.bbox: Optional[Tuple[int, int, int, int]] = None
        self.last: Optional[Tuple[np.ndarray, Tuple[int, int]]] = None

    def _M(self, T: np.ndarray) -> np.ndarray:
        return np.array([[self.s, 0.0, self.ox], [0.0, self.s, self.oy], [0.0, 0.0, 1.0]], dtype=np.float64) @ T

    def _rescale(self, f: float):
        if self.val is None or self.dist is None:
            return
        H, W = self.val.shape[:2]
        nw, nh = max(1, int(W * f)), max(1, int(H * f))
        self.val = cv2.resize(self.val, (nw, nh), interpolation=cv2.INTER_AREA)
        self.dist = cv2.resize(self.dist, (nw, nh), interpolation=cv2.INTER_AREA) * f
        if self.val.ndim == 2:
            self.val = self.val[:, :, None]
        self.s *= f
        self.ox *= f
        self.oy *= f
        if self.bbox:
            self.bbox = tuple(int(v * f) for v in self.bbox)

    def _ensure(self, x0: int, y0: int, x1: int, y1: int):
        pad = 32
        if self.val is None or self.dist is None:
            W, H = x1 - x0 + 2 * pad, y1 - y0 + 2 * pad
            self.val = np.zeros((H, W, self.C), self.dtype)
            self.dist = np.zeros((H, W), np.float32)
            self.ox += pad - x0
            self.oy += pad - y0
            return
        H, W = self.val.shape[:2]
        left, top = max(0, pad - x0), max(0, pad - y0)
        right, bottom = max(0, x1 + pad - W), max(0, y1 + pad - H)
        if left or top or right or bottom:
            left += int(0.3 * W) if left else 0
            right += int(0.3 * W) if right else 0
            top += int(0.3 * H) if top else 0
            bottom += int(0.3 * H) if bottom else 0
            nv = np.zeros((H + top + bottom, W + left + right, self.C), self.dtype)
            nd = np.zeros(nv.shape[:2], np.float32)
            nv[top:top + H, left:left + W] = self.val
            nd[top:top + H, left:left + W] = self.dist
            self.val, self.dist = nv, nd
            self.ox += left
            self.oy += top
            if self.bbox:
                a, b, c, d = self.bbox
                self.bbox = (a + left, b + top, c + left, d + top)
        H, W = self.val.shape[:2]
        if H * W > INC_MAX_CANVAS_PX:
            self._rescale(math.sqrt(0.7 * INC_MAX_CANVAS_PX / (H * W)))

    def add(self, tile: np.ndarray, valid: np.ndarray, T: np.ndarray, gain: bool = INC_RGB_GAIN_COMP) -> bool:
        h, w = valid.shape
        q = None
        M = np.eye(3, dtype=np.float64)
        x0 = y0 = x1 = y1 = 0
        for _ in range(4):
            M = self._M(T)
            q = cv2.perspectiveTransform(_inc_corners_of(w, h), M).reshape(4, 2)
            x0, y0 = [int(v) for v in np.floor(q.min(0))]
            x1, y1 = [int(v) + 2 for v in np.ceil(q.max(0))]
            if x1 - x0 > 60000 or y1 - y0 > 60000:
                return False
            if self.val is not None:
                H, W = self.val.shape[:2]
                if x0 >= 0 and y0 >= 0 and x1 <= W and y1 <= H:
                    break
            self._ensure(x0, y0, x1, y1)
        if self.val is None or self.dist is None:
            return False
        H, W = self.val.shape[:2]
        rx0, ry0, rx1, ry1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if rx1 - rx0 < 4 or ry1 - ry0 < 4:
            return False
        Mroi = np.array([[1.0, 0.0, -rx0], [0.0, 1.0, -ry0], [0.0, 0.0, 1.0]], dtype=np.float64) @ M
        size = (rx1 - rx0, ry1 - ry0)
        wt = cv2.warpPerspective(tile, Mroi, size, flags=cv2.INTER_LINEAR)
        if wt.ndim == 2:
            wt = wt[:, :, None]
        wm = cv2.warpPerspective(valid, Mroi, size, flags=cv2.INTER_LINEAR) > 250
        nd = cv2.distanceTransform(wm.astype(np.uint8), cv2.DIST_L2, 3)
        old_v = self.val[ry0:ry1, rx0:rx1]
        old_d = self.dist[ry0:ry1, rx0:rx1]
        if gain:
            ov = (nd[::4, ::4] > 3) & (old_d[::4, ::4] > 3)
            if int(ov.sum()) > 400:
                a = old_v[::4, ::4][ov].astype(np.float32).mean(0)
                b = wt[::4, ::4][ov].astype(np.float32).mean(0)
                wt = np.clip(wt.astype(np.float32) * np.clip((a + 1.0) / (b + 1.0), 0.75, 1.33), 0, 255)
        alpha = np.clip((nd - old_d) / float(INC_SEAM_FEATHER_PX) + 0.5, 0.0, 1.0)
        alpha[old_d <= 0] = 1.0
        alpha[nd <= 0] = 0.0
        a3 = alpha[:, :, None]
        mix = old_v.astype(np.float32) * (1.0 - a3) + wt.astype(np.float32) * a3
        old_v[:] = np.clip(mix, 0, 255).astype(np.uint8) if self.dtype == np.uint8 else mix
        np.maximum(old_d, nd, out=old_d)
        b_box = (rx0, ry0, rx1, ry1)
        self.bbox = b_box if self.bbox is None else (
            min(self.bbox[0], b_box[0]),
            min(self.bbox[1], b_box[1]),
            max(self.bbox[2], b_box[2]),
            max(self.bbox[3], b_box[3]),
        )
        self.last = (T, (w, h))
        return True

    def preview(self, max_dim: int = INC_PREVIEW_MAX_DIM) -> Optional[np.ndarray]:
        if self.val is None or self.dist is None or self.bbox is None:
            return None
        x0, y0, x1, y1 = self.bbox
        v = self.val[y0:y1, x0:x1].copy()
        d = self.dist[y0:y1, x0:x1]
        v[d <= 0] = 0
        f = min(1.0, float(max_dim) / float(max(v.shape[0], v.shape[1])))
        if f < 1.0:
            v = cv2.resize(v, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            if v.ndim == 2:
                v = v[:, :, None]
        return np.ascontiguousarray(v)


@dataclass
class _IncTile:
    T: np.ndarray
    size: Tuple[int, int]
    xy: Any
    pts: Any
    des: Any
    reliable: bool


def _inc_fit_homography(pa: np.ndarray, pb: np.ndarray):
    if len(pa) < 8:
        return None, None
    H = mask = None
    try:
        H, mask = cv2.findHomography(pa, pb, cv2.USAC_MAGSAC, INC_REPROJ_PX, None, 5000, 0.999)
    except (cv2.error, AttributeError):
        pass
    if H is None or mask is None:
        try:
            H, mask = cv2.findHomography(pa, pb, cv2.RANSAC, INC_REPROJ_PX)
        except cv2.error:
            return None, None
    if H is None or mask is None:
        return None, None
    return H, mask.ravel().astype(bool)


def _inc_homography_is_sane(H: Optional[np.ndarray], w: int, h: int, area: Tuple[float, float] = (0.4, 2.5)) -> bool:
    if H is None or not np.all(np.isfinite(H)) or abs(H[2, 2]) < 1e-12:
        return False
    H = H / H[2, 2]
    if abs(H[2, 0]) * w > 0.3 or abs(H[2, 1]) * h > 0.3:
        return False
    quad = cv2.perspectiveTransform(_inc_corners_of(w, h), H).reshape(4, 2).astype(np.float32)
    ratio = cv2.contourArea(quad) / float(w * h)
    return area[0] < ratio < area[1] and cv2.isContourConvex(quad)


class IncrementalRgbStitcher:
    def __init__(self):
        self.tiles: List[_IncTile] = []
        self.placed = 0
        self.pairs: "queue.deque[Tuple[np.ndarray, np.ndarray]]" = queue.deque(maxlen=40)
        self.G: Optional[np.ndarray] = None
        self.det = cv2.SIFT_create(nfeatures=INC_FEATURES, contrastThreshold=INC_CONTRAST)
        self.matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=40))
        self.ratio = INC_RATIO

    def detect(self, gray: np.ndarray):
        kp, des = self.det.detectAndCompute(gray, None)
        if des is None or len(kp) < 30:
            return None, None
        return np.float32([k.pt for k in kp]), des

    def match(self, da, db):
        if da is None or db is None or len(da) < 2 or len(db) < 2:
            return np.empty(0, int), np.empty(0, int)
        qi, ti = [], []
        for p in self.matcher.knnMatch(da, db, k=2):
            if len(p) == 2 and p[0].distance < self.ratio * p[1].distance:
                qi.append(p[0].queryIdx)
                ti.append(p[0].trainIdx)
        return np.array(qi, int), np.array(ti, int)

    def _candidates(self, xy: Optional[np.ndarray]) -> List[int]:
        idx = [i for i, t in enumerate(self.tiles) if t.reliable and t.des is not None]
        if not idx:
            return []
        cands = [idx[-1]]
        if xy is not None:
            near = sorted((float(np.linalg.norm(self.tiles[i].xy - xy)), i) for i in idx
                          if self.tiles[i].xy is not None)
            cands += [i for _, i in near]
        else:
            cands += idx[::-1]
        return list(dict.fromkeys(cands))[:INC_K_NEIGHBOURS]

    def _gps_world(self, xy: np.ndarray) -> np.ndarray:
        assert self.G is not None
        return self.G[:, :2] @ xy + self.G[:, 2]

    def _update_gps_fit(self, size: Tuple[int, int]):
        if len(self.pairs) < 4:
            return
        src = np.float32([p[0] for p in self.pairs])
        dst = np.float32([p[1] for p in self.pairs])
        if float(np.ptp(src, axis=0).max()) < 2.0:
            return
        A, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
        if A is None:
            return
        rms = float(np.sqrt(np.mean(np.sum((src @ A[:, :2].T + A[:, 2] - dst) ** 2, axis=1))))
        self.G = A if rms < 0.25 * min(size) else None

    def _fallback(self, size: Tuple[int, int], xy: Optional[np.ndarray], why: str):
        w, h = size
        if self.G is not None and xy is not None and self.tiles:
            prev = self.tiles[-1].T
            A = (prev / prev[2, 2])[:2, :2]
            c_pred = self._gps_world(xy)
            T = np.eye(3, dtype=np.float64)
            T[:2, :2] = A
            T[:2, 2] = c_pred - A @ np.array([w / 2.0, h / 2.0])
            return T, f"gps-fallback ({why})", False
        return None, f"lost ({why})", False

    def _register(self, pts: np.ndarray, des: np.ndarray, size: Tuple[int, int], xy: Optional[np.ndarray]):
        w, h = size
        results = []
        for j in self._candidates(xy):
            t = self.tiles[j]
            qi, ti = self.match(des, t.des)
            if len(qi) < INC_MIN_INLIERS:
                continue
            H, inl = _inc_fit_homography(pts[qi], t.pts[ti])
            n = int(inl.sum()) if inl is not None else 0
            if H is None or n < INC_MIN_INLIERS or n / len(qi) < INC_MIN_INLIER_RATIO or not _inc_homography_is_sane(H, w, h):
                M, inl2 = cv2.estimateAffinePartial2D(pts[qi], t.pts[ti], method=cv2.RANSAC,
                                                      ransacReprojThreshold=INC_REPROJ_PX * 1.5)
                n = int(inl2.sum()) if inl2 is not None else 0
                if M is None or n < INC_MIN_INLIERS or n / len(qi) < INC_MIN_INLIER_RATIO:
                    continue
                H = np.vstack([M, [0.0, 0.0, 1.0]])
            results.append((n, j, H / H[2, 2]))
        if not results:
            return self._fallback(size, xy, "no match")
        results.sort(key=lambda r: -r[0])
        cs = [cv2.perspectiveTransform(_inc_corners_of(w, h), self.tiles[j].T @ H).reshape(4, 2) for n, j, H in results]
        agree = 0.02 * max(w, h)
        use = [(r[0], c) for r, c in zip(results, cs) if float(np.max(np.linalg.norm(c - cs[0], axis=1))) < agree]
        if len(use) == 1:
            T = self.tiles[results[0][1]].T @ results[0][2]
        else:
            avg = sum(n * c for n, c in use) / sum(n for n, _ in use)
            T = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), avg.astype(np.float32))
        T = T / T[2, 2]
        status = f"match {len(use)}/{len(results)} n={results[0][0]}"
        if self.G is not None and xy is not None:
            c = T @ np.array([w / 2.0, h / 2.0, 1.0])
            if float(np.linalg.norm(c[:2] / c[2] - self._gps_world(xy))) > INC_GPS_GATE_FRAC * min(w, h):
                return self._fallback(size, xy, "match rejected by GPS")
        return T, status, True

    def place(self, gray: np.ndarray, size: Tuple[int, int], xy: Optional[np.ndarray]):
        pts, des = self.detect(gray)
        if pts is None:
            return None, "no features"
        if not self.tiles:
            T, status, reliable = np.eye(3, dtype=np.float64), "first tile", True
        else:
            T, status, reliable = self._register(pts, des, size, xy)
            if T is None:
                return None, status
        self.tiles.append(_IncTile(T, size, xy, pts if reliable else None, des if reliable else None, reliable))
        if len(self.tiles) > INC_KEEP_FEATURES:
            old = self.tiles[-INC_KEEP_FEATURES - 1]
            old.pts = old.des = None
        if reliable and xy is not None:
            c = T @ np.array([size[0] / 2.0, size[1] / 2.0, 1.0])
            self.pairs.append((xy, c[:2] / c[2]))
            self._update_gps_fit(size)
        self.placed += 1
        return T, status

# ==============================================================================
def encode_jpeg(mat: np.ndarray, quality: int = JPEG_QUALITY) -> bytes:
    ret, buf = cv2.imencode(".jpg", mat, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ret else b""


# ==============================================================================
# 9. TRUE ORTHOMOSAIC PIPELINE (ported from the Colab pipeline)
#    GPS + IMU priors -> SIFT/FLANN/MAGSAC -> bundle adjustment -> sparse cloud
#    -> dense stereo -> DEM -> per-image orthorectification (incremental preview)
#    -> seams + multiband blending -> GeoTIFF
# ==============================================================================
ORTHO_CFG = SimpleNamespace(
    width=1280, dense_width=1280, ortho_width=2000,
    features=4000, contrast=0.02, ratio=0.75,
    fund_thresh=1.5, min_inliers=20, min_inlier_ratio=0.20, pairs_per_sector=2,
    max_pair_dist=None,
    focal_px_full=None, sensor_width_mm=4.8, dist=None,
    pitch_nadir=None,       # None = detect from the median pitch (0 / +90 / -90); or set a value
    skip_first=0, skip_last=0,   # captures NOT used in the final orthomosaic (e.g. turn-around frames)
    dense_stereo=True, pitch_sign=1.0, roll_sign=1.0, auto_yaw=True,
    sigma_xy=3.0, sigma_z=5.0, sigma_rot=math.radians(3.0),
    refine_focal=True, sigma_focal=0.03,
    refine_boresight=True, sigma_boresight=math.radians(10.0),
    ba_max_points=25000, ba_max_track=10, min_tri_deg=1.0,
    min_obs_image=30, reproj_px=3.0,
    dense_partners=2, dense_bh=(0.08, 0.7), dense_bh_target=0.25, dense_min_shared=30,
    sgbm_block=5, max_disp=400, dem_cell=None, dem_sigma=1.0,
    gsd=None, gsd_scale=1.0, occlusion=True, edge_margin=0.02,
    mask_unmeasured=True, unmeasured_cells=10, fill_gaps_m=0.6,
    blend="multiband", seam="dp", seam_scale=0.5, bands=5,
    max_pixels=150_000_000, gain=True, seed=0,
)
if IS_ARM:      # Raspberry Pi: smaller working sizes so the final orthomosaic fits in RAM
    ORTHO_CFG.width, ORTHO_CFG.features = 1000, 3000
    ORTHO_CFG.ortho_width, ORTHO_CFG.dense_width = 1600, 960
    ORTHO_CFG.ba_max_points, ORTHO_CFG.max_pixels, ORTHO_CFG.max_disp = 15000, 60_000_000, 320


def scaled_size(w_full, h_full, width):
    if w_full <= width:
        return int(w_full), int(h_full)
    return int(width), int(round(h_full * width / w_full))


def load_frame(path, width):
    img = cv2.imread(path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        print(f"[warning] Cannot read image: {path}")
        return None
    if img.shape[1] > width:
        h, w = img.shape[:2]
        img = cv2.resize(img, (width, int(round(h * width / w))), interpolation=cv2.INTER_AREA)
    return img


def utm_forward(lat_deg, lon_deg, zone):
    """Kruger series. Returns easting, northing, grid convergence (deg)."""
    lat_deg = np.asarray(lat_deg, float)
    lon_deg = np.asarray(lon_deg, float)
    a = 6378137.0
    f = 1 / 298.257223563
    k0 = 0.9996
    n = f / (2 - f)
    e = np.sqrt(f * (2 - f))
    A = a / (1 + n) * (1 + n ** 2 / 4 + n ** 4 / 64)
    alpha = (n / 2 - 2 * n ** 2 / 3 + 5 * n ** 3 / 16,
             13 * n ** 2 / 48 - 3 * n ** 3 / 5,
             61 * n ** 3 / 240)
    lon0 = np.radians((zone - 1) * 6 - 180 + 3)
    phi = np.radians(lat_deg)
    lam = np.radians(lon_deg) - lon0
    t = np.sinh(np.arctanh(np.sin(phi)) - e * np.arctanh(e * np.sin(phi)))
    xi_p = np.arctan2(t, np.cos(lam))
    eta_p = np.arctanh(np.sin(lam) / np.sqrt(1 + t ** 2))
    xi = xi_p.copy()
    eta = eta_p.copy()
    for j in (1, 2, 3):
        xi = xi + alpha[j - 1] * np.sin(2 * j * xi_p) * np.cosh(2 * j * eta_p)
        eta = eta + alpha[j - 1] * np.cos(2 * j * xi_p) * np.sinh(2 * j * eta_p)
    E = 500000.0 + k0 * A * eta
    N = k0 * A * xi
    N = np.where(lat_deg < 0, N + 10_000_000.0, N)
    gamma = np.degrees(np.arctan(np.tan(lam) * np.sin(phi)))
    return E, N, gamma


def utm_wkt(zone, north):
    cm = (zone - 1) * 6 - 180 + 3
    return (f'PROJCS["WGS 84 / UTM zone {zone}{"N" if north else "S"}",'
            'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],'
            'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],'
            'PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],'
            f'PARAMETER["central_meridian",{cm}],PARAMETER["scale_factor",0.9996],'
            f'PARAMETER["false_easting",500000],PARAMETER["false_northing",{0 if north else 10000000}],'
            'UNIT["metre",1]]')


@dataclass
class Cam:
    path: str
    name: str
    w: int
    h: int
    lat: float = np.nan
    lon: float = np.nan
    alt: float = np.nan
    yaw: float = np.nan
    pitch: float = np.nan
    roll: float = np.nan
    fn: float = np.nan          # focal length / image width


XMP_TAGS = [
    "drone-dji:GimbalYawDegree", "drone-dji:GimbalPitchDegree", "drone-dji:GimbalRollDegree",
    "drone-dji:FlightYawDegree", "drone-dji:FlightPitchDegree", "drone-dji:FlightRollDegree",
    "drone-dji:AbsoluteAltitude", "drone-dji:CalibratedFocalLength",
    "Camera:Yaw", "Camera:Pitch", "Camera:Roll",
]


def read_xmp_numbers(path):
    with open(path, "rb") as fh:
        blob = fh.read(300_000)
    out = {}
    for tag in XMP_TAGS:
        m = re.search(re.escape(tag).encode()
                      + rb"\s*(?:=\s*[\"']|>)\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)", blob)
        out[tag] = float(m.group(1)) if m else np.nan
    return out


def _dms(v, ref):
    d = float(v[0]) + float(v[1]) / 60.0 + float(v[2]) / 3600.0
    if isinstance(ref, bytes):
        ref = ref.decode(errors="ignore")
    return -d if str(ref).strip().upper().startswith(("S", "W")) else d


def read_camera_metadata(path, cfg):
    with Image.open(path) as im:
        w, h = im.size
        ex = im.getexif()
        gps = ex.get_ifd(0x8825)
        sub = ex.get_ifd(0x8769)
    cam = Cam(path=path, name=Path(path).name, w=w, h=h)

    if gps and 2 in gps and 4 in gps:
        cam.lat = _dms(gps[2], gps.get(1, "N"))
        cam.lon = _dms(gps[4], gps.get(3, "E"))
        if 6 in gps:
            ref = gps.get(5, 0)
            ref = ref[0] if isinstance(ref, (bytes, bytearray)) else ref
            cam.alt = float(gps[6]) * (-1.0 if ref == 1 else 1.0)

    xmp = read_xmp_numbers(path)
    if np.isnan(cam.alt):
        cam.alt = xmp["drone-dji:AbsoluteAltitude"]

    for tags in (("drone-dji:GimbalYawDegree", "drone-dji:GimbalPitchDegree", "drone-dji:GimbalRollDegree"),
                 ("Camera:Yaw", "Camera:Pitch", "Camera:Roll"),
                 ("drone-dji:FlightYawDegree", "drone-dji:FlightPitchDegree", "drone-dji:FlightRollDegree")):
        vals = [xmp[t] for t in tags]
        if not np.isnan(vals[0]) and not np.isnan(vals[1]):
            cam.yaw, cam.pitch = vals[0], vals[1]
            cam.roll = 0.0 if np.isnan(vals[2]) else vals[2]
            break

    f35 = sub.get(0xA405)
    fmm = sub.get(0x920A)
    if cfg.focal_px_full:
        cam.fn = cfg.focal_px_full / w
    elif not np.isnan(xmp["drone-dji:CalibratedFocalLength"]):
        cam.fn = xmp["drone-dji:CalibratedFocalLength"] / w
    elif f35:
        cam.fn = float(f35) * math.hypot(w, h) / 43.2666 / w
    elif fmm and cfg.sensor_width_mm:
        cam.fn = float(fmm) / cfg.sensor_width_mm
    elif fmm and sub.get(0xA20E) and sub.get(0xA210):
        unit_mm = {2: 25.4, 3: 10.0, 4: 1.0, 5: 0.001}.get(int(sub[0xA210]), None)
        pxdim = sub.get(0xA002) or w
        if unit_mm:
            px_per_mm = float(sub[0xA20E]) / unit_mm
            cam.fn = float(fmm) * px_per_mm * (w / float(pxdim)) / w
    return cam


def read_all_metadata(paths, cfg):
    cams = []
    for p in paths:
        try:
            cams.append(read_camera_metadata(p, cfg))
        except Exception as e:
            print(f"[warning] metadata failed for {Path(p).name}: {e}")
    ok = [c for c in cams if not (np.isnan(c.lat) or np.isnan(c.lon) or np.isnan(c.alt))]
    if len(ok) < len(cams):
        print(f"[warning] {len(cams) - len(ok)} images without complete GPS were skipped")
    if len(ok) < 3:
        raise RuntimeError("Need GPS (lat, lon, altitude) for at least 3 images.")
    fn = np.array([c.fn for c in ok])
    if np.all(np.isnan(fn)):
        raise RuntimeError("Focal length not found in EXIF/XMP. Set ORTHO_CFG.focal_px_full "
                           "or ORTHO_CFG.sensor_width_mm.")
    med = np.nanmedian(fn)
    for c in ok:
        if np.isnan(c.fn):
            c.fn = med
    n_ori = sum(not (np.isnan(c.yaw) or np.isnan(c.pitch)) for c in ok)
    print(f"[meta] {len(ok)} images with GPS, {n_ori} with IMU angles, "
          f"focal = {med:.3f} x width ({med * ok[0].w:.0f} px at full res)")
    return ok


def rot_cw_from_ypr(yaw, tilt, roll):
    """Camera->world rotations (N,3,3). World: x=East, y=North, z=Up (grid)."""
    psi, t, r = (np.radians(np.atleast_1d(a).astype(float)) for a in (yaw, tilt, roll))
    fwd = np.stack([np.sin(t) * np.sin(psi), np.sin(t) * np.cos(psi), -np.cos(t)], 1)
    x0 = np.stack([np.cos(psi), -np.sin(psi), np.zeros_like(psi)], 1)
    y0 = np.cross(fwd, x0)
    x = np.cos(r)[:, None] * x0 + np.sin(r)[:, None] * y0
    y = -np.sin(r)[:, None] * x0 + np.cos(r)[:, None] * y0
    return np.stack([x, y, fwd], axis=2)


@dataclass
class Frame:
    zone: int
    north: bool
    E0: float
    N0: float
    Z0: float
    C: np.ndarray
    gamma: np.ndarray
    yaw_true: np.ndarray
    tilt: np.ndarray
    roll: np.ndarray
    has_imu: np.ndarray

    @property
    def epsg(self):
        return (32600 if self.north else 32700) + self.zone


def build_frame(cams, cfg):
    lat = np.array([c.lat for c in cams])
    lon = np.array([c.lon for c in cams])
    alt = np.array([c.alt for c in cams])
    zone = int((np.median(lon) + 180) // 6) + 1
    E, N, gamma = utm_forward(lat, lon, zone)
    E0, N0, Z0 = np.round(np.median(E), -2), np.round(np.median(N), -2), np.round(np.median(alt))
    C = np.c_[E - E0, N - N0, alt - Z0]

    yaw = np.array([c.yaw for c in cams])
    pitch = np.array([c.pitch for c in cams])
    roll = np.array([c.roll for c in cams])
    has_imu = ~(np.isnan(yaw) | np.isnan(pitch))
    tilt = np.where(has_imu, cfg.pitch_sign * (pitch - cfg.pitch_nadir), 0.0)
    roll = np.where(has_imu, cfg.roll_sign * np.nan_to_num(roll), 0.0)

    if not has_imu.all():
        print(f"[warning] {int((~has_imu).sum())} images have no IMU angles: assuming nadir and "
              "taking yaw from the GPS track.")
        d = np.gradient(C[:, :2], axis=0)
        fallback = np.degrees(np.arctan2(d[:, 0], d[:, 1])) + np.asarray(gamma)
        yaw = np.where(has_imu, yaw, fallback)
    return Frame(zone, bool(lat.mean() >= 0), E0, N0, Z0, C, gamma, yaw, tilt, roll, has_imu)


def prior_rotations(frame, yaw_sign=1.0, yaw_offset=0.0):
    yaw_grid = yaw_sign * frame.yaw_true + yaw_offset - frame.gamma
    return rot_cw_from_ypr(yaw_grid, frame.tilt, frame.roll)


def load_cam_image(cam, width, cfg):
    img = load_frame(cam.path, width)
    if img is None:
        raise RuntimeError(f"Could not read {cam.path}")
    if cfg.dist is not None and np.any(cfg.dist):
        h, w = img.shape[:2]
        f = cam.fn * w
        K = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])
        img = cv2.undistort(img, K, cfg.dist)
    return img


class ImageCache:
    def __init__(self, cams, width, cfg, gray=False, maxsize=8):
        self.cams, self.width, self.cfg, self.gray, self.maxsize = cams, width, cfg, gray, maxsize
        self.store, self.order = {}, []

    def get(self, i):
        if i in self.store:
            return self.store[i]
        img = load_cam_image(self.cams[i], self.width, self.cfg)
        if self.gray:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        self.store[i] = img
        self.order.append(i)
        if len(self.order) > self.maxsize:
            self.store.pop(self.order.pop(0), None)
        return img


@dataclass
class Feat:
    pts: np.ndarray
    des: np.ndarray
    rgb: np.ndarray
    size: tuple


def extract_features(cams, cfg):
    sift = cv2.SIFT_create(nfeatures=cfg.features, contrastThreshold=cfg.contrast)
    feats = []
    for k, cam in enumerate(cams, 1):
        img = load_cam_image(cam, cfg.width, cfg)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kp, des = sift.detectAndCompute(gray, None)
        if des is None or len(kp) < 30:
            print(f"[-] {cam.name}: too few features")
            feats.append(None)
            continue
        pts = np.float32([q.pt for q in kp])
        ij = np.clip(np.round(pts).astype(int), 0, [img.shape[1] - 1, img.shape[0] - 1])
        rgb = img[ij[:, 1], ij[:, 0]][:, ::-1].copy()
        feats.append(Feat(pts, des, rgb, (img.shape[1], img.shape[0])))
        if k % 25 == 0 or k == len(cams):
            print(f"[features] {k}/{len(cams)}")
    return feats


def make_matcher():
    return cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))


def match(des_a, des_b, ratio):
    if des_a is None or des_b is None or len(des_a) < 2 or len(des_b) < 2:
        return np.empty(0, int), np.empty(0, int)
    knn = make_matcher().knnMatch(des_a, des_b, k=2)
    good = [p[0] for p in knn if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    return (np.array([m.queryIdx for m in good], dtype=int),
            np.array([m.trainIdx for m in good], dtype=int))


def verify_fundamental(pa, pb, thresh):
    """MAGSAC on the fundamental matrix (a homography is wrong for 3-D terrain)."""
    if len(pa) < 8:
        return None
    F = mask = None
    try:
        F, mask = cv2.findFundamentalMat(pa, pb, cv2.USAC_MAGSAC, thresh, 0.999, 10000)
    except (cv2.error, AttributeError):
        pass
    if F is None or mask is None:
        try:
            F, mask = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, thresh, 0.999)
        except cv2.error:
            return None
    if F is None or mask is None:
        return None
    return mask.ravel().astype(bool)


def select_pairs(C, per_sector=2, n_sectors=8, max_dist=None, seq=2):
    """GPS-based pair selection, neighbours picked per compass sector."""
    N = len(C)
    tree = cKDTree(C[:, :2])
    kq = min(N, 81)
    dist, idx = tree.query(C[:, :2], k=kq)
    pairs = set()
    for i in range(N):
        cnt = np.zeros(n_sectors, int)
        for d, j in zip(np.atleast_1d(dist[i])[1:], np.atleast_1d(idx[i])[1:]):
            if max_dist and d > max_dist:
                break
            ang = math.atan2(C[j, 0] - C[i, 0], C[j, 1] - C[i, 1]) % (2 * math.pi)
            s = int(ang / (2 * math.pi / n_sectors)) % n_sectors
            if cnt[s] < per_sector:
                cnt[s] += 1
                pairs.add((min(i, j), max(i, j)))
        for k in range(1, seq + 1):
            if i + k < N:
                pairs.add((i, i + k))
    return sorted(pairs)


@dataclass
class Pair:
    i: int
    j: int
    ki: np.ndarray
    kj: np.ndarray
    M: np.ndarray


def match_pairs(pairs, feats, cfg):
    out = []
    t0 = time.time()
    for n, (i, j) in enumerate(pairs, 1):
        fi, fj = feats[i], feats[j]
        if fi is None or fj is None:
            continue
        qi, ti = match(fi.des, fj.des, cfg.ratio)
        if len(qi) < 15:
            continue
        pa, pb = fi.pts[qi], fj.pts[ti]
        inl = verify_fundamental(pa, pb, cfg.fund_thresh)
        if inl is None:
            continue
        ni = int(inl.sum())
        if ni < cfg.min_inliers or ni / len(qi) < cfg.min_inlier_ratio:
            continue
        M, _ = cv2.estimateAffinePartial2D(pa[inl], pb[inl], method=cv2.RANSAC,
                                           ransacReprojThreshold=4.0)
        out.append(Pair(i, j, qi[inl], ti[inl], M))
        if n % 100 == 0:
            print(f"[match] {n}/{len(pairs)} pairs, {len(out)} verified ({time.time() - t0:.0f}s)")
    print(f"[match] verified {len(out)}/{len(pairs)} pairs")
    return out


def calibrate_yaw(pairs, feats, frame, min_inl=30):
    """Check IMU yaw sign/offset against the GPS track."""
    rows = []
    for p in pairs:
        if p.M is None or len(p.ki) < min_inl:
            continue
        wi, hi = feats[p.i].size
        wj, hj = feats[p.j].size
        q = p.M @ np.array([(wi - 1) / 2, (hi - 1) / 2, 1.0])
        v = q - np.array([(wj - 1) / 2, (hj - 1) / 2])
        if np.hypot(*v) < 15:
            continue
        rows.append((p.i, p.j, v[0], v[1]))
    if len(rows) < 10:
        print("[yaw] too few pairs for yaw calibration; using IMU as is")
        return 1.0, 0.0
    ii, jj = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    vm = np.array([[r[2], r[3]] for r in rows])
    wgt = np.minimum(np.hypot(vm[:, 0], vm[:, 1]), 100.0)
    ang_m = np.arctan2(vm[:, 1], vm[:, 0])
    d = frame.C[ii] - frame.C[jj]

    def cost(sign, off):
        R = prior_rotations(frame, sign, off)
        vp = np.stack([np.einsum("ni,ni->n", R[jj, :, 0], d),
                       np.einsum("ni,ni->n", R[jj, :, 1], d)], 1)
        err = ang_m - np.arctan2(vp[:, 1], vp[:, 0])
        return float(np.sum(wgt * (1 - np.cos(err))) / wgt.sum())

    base = cost(1.0, 0.0)
    best = (base, 1.0, 0.0)
    for sign in (1.0, -1.0):
        for off in np.arange(-180, 180, 1.0):
            c = cost(sign, off)
            if c < best[0]:
                best = (c, sign, off)
    print(f"[yaw] direction-consistency cost: as-is {base:.3f}, best {best[0]:.3f} "
          f"(sign {best[1]:+.0f}, offset {best[2]:+.0f} deg)")
    if base > 0.05 and best[0] < 0.5 * base:
        print("[yaw] IMU yaw disagrees with the GPS track -> applying the correction.")
        return best[1], best[2]
    return 1.0, 0.0


def build_tracks(pairs, feats, args):
    n_img = len(feats)
    sizes = [0 if f is None else len(f.pts) for f in feats]
    offs = np.concatenate([[0], np.cumsum(sizes)])
    a = np.concatenate([offs[p.i] + p.ki for p in pairs])
    b = np.concatenate([offs[p.j] + p.kj for p in pairs])
    total = int(offs[-1])
    g = coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(total, total))
    _, lab = connected_components(g, directed=False)

    nodes = np.unique(np.concatenate([a, b]))
    lab_n = lab[nodes]
    img_n = np.searchsorted(offs, nodes, side="right") - 1
    kp_n = nodes - offs[img_n]

    key = lab_n.astype(np.int64) * n_img + img_n
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    bad = np.unique(lab_n[cnt[inv] > 1])
    keep = ~np.isin(lab_n, bad)
    lab_n, img_n, kp_n = lab_n[keep], img_n[keep], kp_n[keep]

    _, trk = np.unique(lab_n, return_inverse=True)
    length = np.bincount(trk)
    ok = length[trk] >= 2
    trk, img_n, kp_n = trk[ok], img_n[ok], kp_n[ok]
    _, trk = np.unique(trk, return_inverse=True)
    length = np.bincount(trk)
    T = len(length)

    rng = np.random.default_rng(args.seed)
    cap = args.ba_max_points
    long_ids = np.flatnonzero(length >= 3)
    if len(long_ids) >= cap:
        chosen = rng.choice(long_ids, cap, replace=False)
    else:
        short_ids = np.flatnonzero(length == 2)
        extra = rng.choice(short_ids, min(len(short_ids), cap - len(long_ids)), replace=False)
        chosen = np.concatenate([long_ids, extra])
    sel = np.zeros(T, bool)
    sel[chosen] = True
    m = sel[trk]
    trk, img_n, kp_n = trk[m], img_n[m], kp_n[m]
    _, trk = np.unique(trk, return_inverse=True)

    uv = np.zeros((len(trk), 2))
    for i in np.unique(img_n):
        s = img_n == i
        uv[s] = feats[i].pts[kp_n[s]]
    print(f"[tracks] {trk.max() + 1} tracks, {len(trk)} observations "
          f"(mean length {len(trk) / (trk.max() + 1):.1f})")
    return img_n.astype(int), trk.astype(int), kp_n.astype(int), uv


def triangulate(obs_cam, obs_pt, uv, M, R_cw, C, f, cxy):
    xn = (uv[:, 0] - cxy[obs_cam, 0]) / f[obs_cam]
    yn = (uv[:, 1] - cxy[obs_cam, 1]) / f[obs_cam]
    d = np.stack([xn, yn, np.ones_like(xn)], 1)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    dw = np.einsum("oij,oj->oi", R_cw[obs_cam], d)
    Pm = np.eye(3)[None] - dw[:, :, None] * dw[:, None, :]
    A = np.zeros((M, 3, 3))
    for a in range(3):
        for b in range(3):
            A[:, a, b] = np.bincount(obs_pt, weights=Pm[:, a, b], minlength=M)
    Cc = C[obs_cam]
    rhs = np.einsum("oij,oj->oi", Pm, Cc)
    bvec = np.stack([np.bincount(obs_pt, weights=rhs[:, k], minlength=M) for k in range(3)], 1)
    cnt = np.bincount(obs_pt, minlength=M).astype(float)
    lam_min = np.linalg.eigvalsh(A)[:, 0] / np.maximum(cnt, 1)
    X = np.linalg.solve(A + 1e-9 * np.eye(3)[None], bvec[:, :, None])[:, :, 0]
    return X, np.sqrt(np.clip(lam_min, 0, 1))


def reprojection(R_wc, C, f, cxy, obs_cam, P_obs):
    Xc = np.einsum("oij,oj->oi", R_wc[obs_cam], P_obs - C[obs_cam])
    z = Xc[:, 2]
    zs = np.where(np.abs(z) < 1e-6, 1e-6, z)
    u = f[obs_cam] * Xc[:, 0] / zs + cxy[obs_cam, 0]
    v = f[obs_cam] * Xc[:, 1] / zs + cxy[obs_cam, 1]
    return u, v, z


def _scatter(idx, vals, n):
    v = vals.reshape(len(vals), -1)
    out = np.empty((n, v.shape[1]))
    for j in range(v.shape[1]):
        out[:, j] = np.bincount(idx, weights=v[:, j], minlength=n)
    return out.reshape((n,) + vals.shape[1:])


def _skew(v):
    K = np.zeros((len(v), 3, 3))
    K[:, 0, 1], K[:, 0, 2] = -v[:, 2], v[:, 1]
    K[:, 1, 0], K[:, 1, 2] = v[:, 2], -v[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -v[:, 1], v[:, 0]
    return K


def bundle_adjust(R_prior_wc, C_gps, f0, cxy, obs_cam, obs_pt, uv, P0, args,
                  f_scale, max_nfev, init=None):
    """Levenberg-Marquardt bundle adjustment with the Schur complement (points eliminated).
    R_wc = exp(d_i) exp(b) R_prior_i ,  C_i = C_gps_i + dC_i ,  f = f0 exp(s)."""
    N, M, O = len(C_gps), len(P0), len(obs_cam)
    rf, rb = bool(args.refine_focal), bool(args.refine_boresight)
    K = int(rf) + 3 * int(rb)
    k = float(f_scale)
    w_rot = 1.0 / args.sigma_rot
    w_C = 1.0 / np.array([args.sigma_xy, args.sigma_xy, args.sigma_z])
    w_q = np.concatenate([[1.0 / args.sigma_focal] if rf else [],
                          np.full(3, 1.0 / args.sigma_boresight) if rb else []])
    d = np.zeros((N, 3)); dC = np.zeros((N, 3)); q = np.zeros(K); P = np.array(P0, float)
    if init is not None:
        d, dC = np.array(init[0], float), np.array(init[1], float)
        q = np.array(init[2], float).reshape(-1)[:K] if K else np.zeros(0)
    nb = 6 * N + K
    foff = 6 * N

    def split(q):
        s = q[0] if rf else 0.0
        b = q[int(rf):int(rf) + 3] if rb else np.zeros(3)
        return s, b

    def evaluate(d, dC, q, P):
        s, b = split(q)
        Rd = Rot.from_rotvec(d).as_matrix()
        R = Rd @ (Rot.from_rotvec(b).as_matrix() @ R_prior_wc)
        C = C_gps + dC
        f = f0 * np.exp(s)
        Xc = np.einsum("oij,oj->oi", R[obs_cam], P[obs_pt] - C[obs_cam])
        ok = Xc[:, 2] > 1e-3
        z = np.where(ok, Xc[:, 2], 1.0)
        fo = f[obs_cam]
        r = np.stack([fo * Xc[:, 0] / z + cxy[obs_cam, 0] - uv[:, 0],
                      fo * Xc[:, 1] / z + cxy[obs_cam, 1] - uv[:, 1]], 1)
        r[~ok] = 10.0 * k
        return R, Rd, f, Xc, z, ok, r

    def cost_of(r, d, dC, q):
        n = np.linalg.norm(r, axis=1)
        rho = np.where(n <= k, n ** 2, 2 * k * n - k ** 2)
        return (rho.sum() + np.sum((dC * w_C) ** 2) + np.sum((d * w_rot) ** 2)
                + np.sum((q * w_q) ** 2))

    order = np.argsort(obs_pt, kind="stable")
    kp_cnt = np.bincount(obs_pt, minlength=M)
    kp_start = np.cumsum(kp_cnt) - kp_cnt
    ko = kp_cnt[obs_pt[order]]
    so = kp_start[obs_pt[order]]
    offs = np.cumsum(ko) - ko
    total = int(ko.sum())
    ia = np.repeat(np.arange(O), ko)
    ib = so[ia] + (np.arange(total) - offs[ia])
    ca, cb = obs_cam[order][ia], obs_cam[order][ib]
    ukeys, inv = np.unique(ca.astype(np.int64) * N + cb, return_inverse=True)
    ka, kb = ukeys // N, ukeys % N
    ii, jj = np.meshgrid(np.arange(6), np.arange(6), indexing="ij")
    pair_rows = (6 * ka[:, None] + ii.ravel()[None]).ravel()
    pair_cols = (6 * kb[:, None] + jj.ravel()[None]).ravel()
    diag_rows = (6 * np.arange(N)[:, None, None] + ii[None]).ravel()
    diag_cols = (6 * np.arange(N)[:, None, None] + jj[None]).ravel()
    cam_idx = (6 * np.arange(N)[:, None] + np.arange(6)[None])
    eye6, eye3 = np.eye(6), np.eye(3)

    R, Rd, f, Xc, z, ok, r = evaluate(d, dC, q, P)
    cost = cost_of(r, d, dC, q)
    cost_first = cost
    lam = 1e-4
    rel = 1.0
    it = 0
    for it in range(max_nfev):
        fo = f[obs_cam]
        iz = 1.0 / z
        Jp = np.zeros((O, 2, 3))
        Jp[:, 0, 0] = fo * iz; Jp[:, 1, 1] = fo * iz
        Jp[:, 0, 2] = -fo * Xc[:, 0] * iz ** 2; Jp[:, 1, 2] = -fo * Xc[:, 1] * iz ** 2
        JP = Jp @ R[obs_cam]
        Jc = np.concatenate([Jp @ (-_skew(Xc)), -JP], axis=2)
        if K:
            Js = np.zeros((O, 2, K))
            col = 0
            if rf:
                Js[:, 0, 0] = fo * Xc[:, 0] * iz; Js[:, 1, 0] = fo * Xc[:, 1] * iz
                col = 1
            if rb:
                Js[:, :, col:col + 3] = Jp @ (-_skew(Xc)) @ Rd[obs_cam]
        n = np.linalg.norm(r, axis=1)
        w = np.where(n <= k, 1.0, np.sqrt(k / np.maximum(n, 1e-12))) * ok
        Jc *= w[:, None, None]; JP *= w[:, None, None]
        rw = r * w[:, None]
        JcT = Jc.transpose(0, 2, 1)
        U = _scatter(obs_cam, JcT @ Jc, N)
        Wo = JcT @ JP
        V = _scatter(obs_pt, JP.transpose(0, 2, 1) @ JP, M)
        gc = _scatter(obs_cam, np.einsum("oji,oj->oi", Jc, rw), N)
        gp = _scatter(obs_pt, np.einsum("oji,oj->oi", JP, rw), M)
        U += np.einsum("i,ij->ij", np.concatenate([np.full(3, w_rot ** 2), w_C ** 2]), eye6)[None]
        gc[:, :3] += d * w_rot ** 2
        gc[:, 3:] += dC * w_C ** 2
        if K:
            Js *= w[:, None, None]
            Uss = np.einsum("ojk,ojl->kl", Js, Js) + np.diag(w_q ** 2)
            Ucs = _scatter(obs_cam, np.einsum("oji,ojk->oik", Jc, Js), N)
            Fp = _scatter(obs_pt, np.einsum("ojk,ojl->okl", Js, JP), M)
            gs = np.einsum("ojk,oj->k", Js, rw) + q * w_q ** 2

        step_ok = False
        for attempt in range(8):
            Vd = V + lam * np.einsum("pi,ij->pij", np.maximum(np.einsum("pii->pi", V), 1e-6), eye3)
            Vinv = np.linalg.inv(Vd)
            Ud = U + lam * np.einsum("ci,ij->cij", np.maximum(np.einsum("cii->ci", U), 1e-6), eye6)
            WV = Wo @ Vinv[obs_pt]
            acc = np.zeros((len(ukeys), 36))
            CH = 250_000
            WVs, Ws = WV[order], Wo[order]
            for c0 in range(0, total, CH):
                sl = slice(c0, min(total, c0 + CH))
                blk = np.einsum("pij,pkj->pik", WVs[ia[sl]], Ws[ib[sl]]).reshape(-1, 36)
                for j in range(36):
                    acc[:, j] += np.bincount(inv[sl], weights=blk[:, j], minlength=len(ukeys))
            R_rows, R_cols, R_vals = [pair_rows, diag_rows], [pair_cols, diag_cols], [-acc.ravel(), Ud.ravel()]
            rhs = np.zeros(nb)
            rhs[:6 * N] = (-gc + _scatter(obs_cam, np.einsum("oij,oj->oi", WV, gp[obs_pt]), N)).ravel()
            if K:
                FV = Fp @ Vinv
                cross = Ucs - _scatter(obs_cam, WV @ Fp[obs_pt].transpose(0, 2, 1), N)
                cr = np.broadcast_to(cam_idx[:, :, None], cross.shape).ravel()
                cc_ = np.broadcast_to(foff + np.arange(K)[None, None, :], cross.shape).ravel()
                R_rows += [cr, cc_]; R_cols += [cc_, cr]; R_vals += [cross.ravel(), cross.ravel()]
                Sss = Uss + lam * np.diag(np.maximum(np.diag(Uss), 1e-6)) - np.einsum("pkj,plj->kl", FV, Fp)
                kk, ll = np.meshgrid(np.arange(K), np.arange(K), indexing="ij")
                R_rows.append((foff + kk).ravel()); R_cols.append((foff + ll).ravel()); R_vals.append(Sss.ravel())
                rhs[foff:] = -gs + np.einsum("pkj,pj->k", FV, gp)
            S = coo_matrix((np.concatenate(R_vals), (np.concatenate(R_rows), np.concatenate(R_cols))),
                           shape=(nb, nb)).tocsc()
            try:
                db = spsolve(S, rhs)
            except Exception:
                db = np.full(nb, np.nan)
            if not np.all(np.isfinite(db)):
                lam *= 10; continue
            dcam = db[:6 * N].reshape(N, 6)
            dq = db[foff:] if K else np.zeros(0)
            tmp = gp + _scatter(obs_pt, np.einsum("oji,oj->oi", Wo, dcam[obs_cam]), M)
            if K:
                tmp = tmp + np.einsum("pkj,k->pj", Fp, dq)
            dP = -np.einsum("pij,pj->pi", Vinv, tmp)
            d_new = Rot.from_matrix(Rot.from_rotvec(dcam[:, :3]).as_matrix()
                                    @ Rot.from_rotvec(d).as_matrix()).as_rotvec()
            q_new = q + dq
            if rb:
                j0 = int(rf)
                q_new[j0:j0 + 3] = Rot.from_matrix(Rot.from_rotvec(dq[j0:j0 + 3]).as_matrix()
                                                   @ Rot.from_rotvec(q[j0:j0 + 3]).as_matrix()).as_rotvec()
            dC_new, P_new = dC + dcam[:, 3:], P + dP
            R2, Rd2, f2, Xc2, z2, ok2, r2 = evaluate(d_new, dC_new, q_new, P_new)
            c2 = cost_of(r2, d_new, dC_new, q_new)
            if c2 < cost:
                rel = (cost - c2) / max(cost, 1e-12)
                d, dC, q, P = d_new, dC_new, q_new, P_new
                R, Rd, f, Xc, z, ok, r = R2, Rd2, f2, Xc2, z2, ok2, r2
                cost = c2
                lam = max(lam / 3.0, 1e-9)
                step_ok = True
                break
            lam *= 4.0
        if not step_ok or rel < 1e-5:
            break

    s_fin, b_fin = split(q)
    R_wc = R
    err = np.hypot(r[:, 0], r[:, 1])
    err[~ok] = 1e6
    print(f"[BA] robust cost {cost_first:.4g} -> {cost:.4g} in {it + 1} iterations, "
          f"median reproj {np.median(err):.2f} px, focal x{np.exp(s_fin):.4f}"
          + (f", common rotation correction {np.degrees(np.linalg.norm(b_fin)):.2f} deg" if rb else ""))
    return dict(R_wc=R_wc, C=C_gps + dC, d=d.copy(), dC=dC.copy(), q=q.copy(),
                s=float(s_fin), b=b_fin.copy(), P=P.copy(), err=err)


def prune(obs_cam, obs_pt, keep, n_cam, n_pt, min_cam_obs):
    keep = keep.copy()
    for _ in range(4):
        pc = np.bincount(obs_pt[keep], minlength=n_pt)
        keep &= (pc >= 2)[obs_pt]
        cc = np.bincount(obs_cam[keep], minlength=n_cam)
        keep &= (cc >= min_cam_obs)[obs_cam]
    return keep


@dataclass
class Model:
    cams: list
    R_cw: np.ndarray
    C: np.ndarray
    fn: np.ndarray
    active: np.ndarray
    P: np.ndarray
    P_rgb: np.ndarray
    obs_cam: np.ndarray
    obs_pt: np.ndarray
    H: np.ndarray


def cap_track_length(obs_pt, cap, seed=0):
    rng = np.random.default_rng(seed)
    cnt = np.bincount(obs_pt)
    start = np.cumsum(cnt) - cnt
    order = np.lexsort((rng.random(len(obs_pt)), obs_pt))
    rank = np.empty(len(obs_pt), int)
    rank[order] = np.arange(len(obs_pt)) - start[obs_pt[order]]
    return rank < cap


def run_sfm(cams, feats, frame, R_prior_cw, tracks, args):
    N = len(cams)
    obs_cam, obs_pt, obs_kp, uv = tracks
    M = int(obs_pt.max()) + 1
    sizes = [feats[i].size if feats[i] is not None else (args.width, args.width) for i in range(N)]
    cxy = np.array([[(w - 1) / 2, (h - 1) / 2] for w, h in sizes])
    fn0 = np.array([c.fn for c in cams])
    f0 = fn0 * np.array([s[0] for s in sizes])
    R_prior_wc = np.transpose(R_prior_cw, (0, 2, 1))

    P0, tri = triangulate(obs_cam, obs_pt, uv, M, R_prior_cw, frame.C, f0, cxy)
    u, v, z = reprojection(R_prior_wc, frame.C, f0, cxy, obs_cam, P0[obs_pt])
    err0 = np.hypot(u - uv[:, 0], v - uv[:, 1])
    ang_ok = tri > math.sin(math.radians(args.min_tri_deg) / 2)
    good_pt = ang_ok & (np.bincount(obs_pt, weights=(z > 0), minlength=M)
                        == np.bincount(obs_pt, minlength=M))
    print(f"[sfm] prior-pose reprojection error: median {np.median(err0):.1f} px, "
          f"{int(good_pt.sum())}/{M} tie points with sufficient triangulation angle")
    keep = good_pt[obs_pt] & (err0 < 0.25 * max(s[0] for s in sizes))
    idx = np.flatnonzero(keep)
    keep[idx[~cap_track_length(obs_pt[idx], args.ba_max_track, args.seed)]] = False
    keep = prune(obs_cam, obs_pt, keep, N, M, args.min_obs_image)
    if keep.sum() < 200:
        raise RuntimeError("Too few usable tie points. Check image overlap, IMU conventions "
                           "(pitch_nadir, yaw) and focal length.")

    state = dict(oc=obs_cam[keep], op=obs_pt[keep], uv=uv[keep], kp=obs_kp[keep])
    P = P0.copy()
    d_all, dC_all = np.zeros((N, 3)), np.zeros((N, 3))
    K = int(bool(args.refine_focal)) + 3 * int(bool(args.refine_boresight))
    q_all = np.zeros(K)
    s_log, b_vec = 0.0, np.zeros(3)
    stages = [(6.0, 8.0, 30), (1.5, args.reproj_px, 30)]
    for stage, (f_scale, thr, nfev) in enumerate(stages):
        oc, op, ouv, okp = state["oc"], state["op"], state["uv"], state["kp"]
        cam_ids = np.unique(oc)
        cmap = -np.ones(N, int)
        cmap[cam_ids] = np.arange(len(cam_ids))
        pt_ids = np.unique(op)
        pmap = -np.ones(M, int)
        pmap[pt_ids] = np.arange(len(pt_ids))
        out = bundle_adjust(R_prior_wc[cam_ids], frame.C[cam_ids], f0[cam_ids], cxy[cam_ids],
                            cmap[oc], pmap[op], ouv, P[pt_ids], args, f_scale, nfev,
                            init=(d_all[cam_ids], dC_all[cam_ids], q_all))
        P[pt_ids] = out["P"]
        d_all[cam_ids], dC_all[cam_ids], q_all = out["d"], out["dC"], out["q"]
        s_log, b_vec = out["s"], out["b"]
        err = out["err"]
        print(f"[sfm] stage {stage + 1}: {len(cam_ids)} cameras, {len(pt_ids)} points, "
              f"{len(oc)} obs, median reproj {np.median(err):.2f} px")
        pk = prune(oc, op, err < thr, N, M, args.min_obs_image)
        state = dict(oc=oc[pk], op=op[pk], uv=ouv[pk], kp=okp[pk])
        if len(state["oc"]) < 200:
            raise RuntimeError("Bundle adjustment removed almost all observations.")

    oc, op, okp = state["oc"], state["op"], state["kp"]
    R_wc = Rot.from_rotvec(d_all).as_matrix() @ (Rot.from_rotvec(b_vec).as_matrix() @ R_prior_wc)
    Cg = frame.C + dC_all
    fn = fn0 * math.exp(s_log) if args.refine_focal else fn0.copy()
    alive = np.zeros(M, bool)
    alive[op] = True
    cand = np.flatnonzero(alive[obs_pt])
    f_px = fn * np.array([sz[0] for sz in sizes])
    u_, v_, z_ = reprojection(R_wc, Cg, f_px, cxy, obs_cam[cand], P[obs_pt[cand]])
    good_obs = (np.hypot(u_ - uv[cand, 0], v_ - uv[cand, 1]) < args.reproj_px) & (z_ > 0)
    keep_all = np.zeros(len(obs_cam), bool)
    keep_all[cand[good_obs]] = True
    keep_all = prune(obs_cam, obs_pt, keep_all, N, M, args.min_obs_image)
    oc, op, okp = obs_cam[keep_all], obs_pt[keep_all], obs_kp[keep_all]
    cam_used = np.unique(oc)
    active = np.zeros(N, bool)
    active[cam_used] = True
    pts_used = np.unique(op)
    pmap = -np.ones(M, int)
    pmap[pts_used] = np.arange(len(pts_used))
    P_final = P[pts_used]

    rgb = np.zeros((len(pts_used), 3), np.uint8)
    order = np.argsort(pmap[op], kind="stable")
    first_obs = order[np.r_[0, np.flatnonzero(np.diff(pmap[op][order])) + 1]]
    for i in np.unique(oc[first_obs]):
        sel = oc[first_obs] == i
        rgb[pmap[op][first_obs][sel]] = feats[i].rgb[okp[first_obs][sel]]

    R_cw = np.transpose(R_wc, (0, 2, 1))
    H = np.full(N, np.nan)
    for i in cam_used:
        H[i] = Cg[i, 2] - np.median(P_final[pmap[op[oc == i]], 2])
    shift = Cg - frame.C
    print(f"[sfm] active cameras {int(active.sum())}/{N}, sparse points {len(P_final)}")
    print(f"[sfm] GPS correction (mean abs, m): E {np.abs(shift[active, 0]).mean():.2f}  "
          f"N {np.abs(shift[active, 1]).mean():.2f}  Z {np.abs(shift[active, 2]).mean():.2f}")
    print(f"[sfm] focal scale vs. EXIF: x{fn[0] / fn0[0]:.4f}, "
          f"median camera height above surface: {np.nanmedian(H):.1f} m")
    return Model(cams, R_cw, Cg, fn, active, P_final, rgb, oc, pmap[op], H)


def border_points(w, h, n=14):
    xs = np.linspace(0, w - 1, n)
    ys = np.linspace(0, h - 1, n)
    pts = [(x, 0) for x in xs] + [(x, h - 1) for x in xs] + [(0, y) for y in ys] + [(w - 1, y) for y in ys]
    return np.array(pts, float)


def ground_hits(R_cw, C, f, w, h, z_plane):
    bp = border_points(w, h)
    d = np.stack([(bp[:, 0] - (w - 1) / 2) / f, (bp[:, 1] - (h - 1) / 2) / f, np.ones(len(bp))], 1)
    dw = d @ R_cw.T
    ok = dw[:, 2] < -0.05
    if not ok.any():
        return np.empty((0, 2))
    t = (z_plane - C[2]) / dw[ok, 2]
    return C[None, :2] + t[:, None] * dw[ok, :2]


@dataclass
class Grids:
    x0: float
    y1: float
    width_m: float
    height_m: float
    dem_cell: float
    gw: int
    gh: int
    gsd: float
    cw: int
    ch: int


def plan_grids(model, args):
    act = np.flatnonzero(model.active)
    zg = float(np.median(model.P[:, 2]))
    hits = []
    for i in act:
        w, h = scaled_size(model.cams[i].w, model.cams[i].h, args.ortho_width)
        hits.append(ground_hits(model.R_cw[i], model.C[i], model.fn[i] * w, w, h, zg))
    hits = np.vstack([hh for hh in hits if len(hh)])
    lo, hi = hits.min(0), hits.max(0)
    pad = 0.01 * (hi - lo).max()
    lo, hi = lo - pad, hi + pad

    wd = np.array([scaled_size(model.cams[i].w, model.cams[i].h, args.dense_width)[0] for i in act])
    wo = np.array([scaled_size(model.cams[i].w, model.cams[i].h, args.ortho_width)[0] for i in act])
    gsd_dense = np.median(model.H[act] / (model.fn[act] * wd))
    gsd_ortho = np.median(model.H[act] / (model.fn[act] * wo))
    dem_cell = args.dem_cell or 2.0 * gsd_dense
    gsd = args.gsd or args.gsd_scale * gsd_ortho
    W, Hh = hi[0] - lo[0], hi[1] - lo[1]
    if (W / gsd) * (Hh / gsd) > args.max_pixels:
        gsd = math.sqrt(W * Hh / args.max_pixels)
        print(f"[grid] canvas capped by max_pixels -> GSD {gsd * 100:.2f} cm/px")
    g = Grids(lo[0], hi[1], W, Hh, dem_cell, int(math.ceil(W / dem_cell)), int(math.ceil(Hh / dem_cell)),
              gsd, int(math.ceil(W / gsd)), int(math.ceil(Hh / gsd)))
    print(f"[grid] area {W:.0f} x {Hh:.0f} m | DEM cell {dem_cell * 100:.1f} cm "
          f"({g.gw} x {g.gh}) | ortho GSD {gsd * 100:.2f} cm/px ({g.cw} x {g.ch})")
    return g


def select_dense_pairs(model, args):
    N = len(model.cams)
    Mp = len(model.P)
    inc = coo_matrix((np.ones(len(model.obs_pt)), (model.obs_pt, model.obs_cam)),
                     shape=(Mp, N)).tocsr()
    S = (inc.T @ inc).tocoo()
    m = (S.row < S.col) & (S.data >= args.dense_min_shared)
    r, c, shared = S.row[m], S.col[m], S.data[m]
    B = np.linalg.norm(model.C[r] - model.C[c], axis=1)
    H = 0.5 * (model.H[r] + model.H[c])
    bh = B / H
    ok = (bh >= args.dense_bh[0]) & (bh <= args.dense_bh[1]) & model.active[r] & model.active[c]
    r, c, shared, bh = r[ok], c[ok], shared[ok], bh[ok]
    score = shared * np.exp(-0.5 * (np.log(bh / args.dense_bh_target) / 0.5) ** 2)
    cnt = np.zeros(N, int)
    chosen = []
    for k in np.argsort(-score):
        i, j = int(r[k]), int(c[k])
        if cnt[i] < args.dense_partners or cnt[j] < args.dense_partners:
            chosen.append((i, j))
            cnt[i] += 1
            cnt[j] += 1
    chosen.sort()
    print(f"[dense] {len(chosen)} stereo pairs selected")
    return chosen, inc.T.tocsr()


def stereo_points(i, j, model, shared, zrange, args, cache):
    Ri, Rj = model.R_cw[i], model.R_cw[j]
    Ci, Cj = model.C[i], model.C[j]
    b = Cj - Ci
    B = float(np.linalg.norm(b))
    if B < 1e-3:
        return None
    ex = b / B
    k = Ri[:, 2] + Rj[:, 2]
    k /= np.linalg.norm(k)
    ey = np.cross(k, ex)
    if np.linalg.norm(ey) < 1e-6:
        return None
    ey /= np.linalg.norm(ey)
    ez = np.cross(ex, ey)
    Rr = np.column_stack([ex, ey, ez])
    Rrw = Rr.T

    gi, gj = cache.get(i), cache.get(j)
    hi_, wi_ = gi.shape
    hj_, wj_ = gj.shape

    def Kmat(idx, w, h):
        f = model.fn[idx] * w
        return np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])

    Ki, Kj = Kmat(i, wi_, hi_), Kmat(j, wj_, hj_)
    f = 0.5 * (Ki[0, 0] + Kj[0, 0])
    K0 = np.array([[f, 0, 0], [0, f, 0], [0, 0, 1.0]])
    Hi0 = K0 @ Rrw @ Ri @ np.linalg.inv(Ki)
    Hj0 = K0 @ Rrw @ Rj @ np.linalg.inv(Kj)

    def corners(Hm, w, h):
        c = np.array([[0, 0, 1], [w - 1, 0, 1], [w - 1, h - 1, 1], [0, h - 1, 1]], float).T
        p = Hm @ c
        if np.any(p[2] <= 1e-6):
            return None
        return (p[:2] / p[2]).T

    qi, qj = corners(Hi0, wi_, hi_), corners(Hj0, wj_, hj_)
    if qi is None or qj is None:
        return None
    xmin = min(qi[:, 0].min(), qj[:, 0].min())
    xmax = max(qi[:, 0].max(), qj[:, 0].max())
    ymin = max(qi[:, 1].min(), qj[:, 1].min())
    ymax = min(qi[:, 1].max(), qj[:, 1].max())
    cw, ch = int(math.ceil(xmax - xmin)), int(math.ceil(ymax - ymin))
    lim = 4 * args.dense_width
    if ch < 64 or cw < 64 or cw > lim or ch > lim:
        return None
    T = np.array([[1, 0, -xmin], [0, 1, -ymin], [0, 0, 1.0]])
    Hi, Hj = T @ Hi0, T @ Hj0
    cxr, cyr = -xmin, -ymin

    bs = args.sgbm_block
    li = cv2.warpPerspective(gi, Hi, (cw, ch), flags=cv2.INTER_LINEAR)
    rj = cv2.warpPerspective(gj, Hj, (cw, ch), flags=cv2.INTER_LINEAR)
    mi = cv2.warpPerspective(np.full((hi_, wi_), 255, np.uint8), Hi, (cw, ch), flags=cv2.INTER_NEAREST)
    mi = cv2.erode(mi, np.ones((2 * bs + 1, 2 * bs + 1), np.uint8))

    Pw = model.P[shared]
    Xr = Rrw @ (Pw - Ci).T
    Z = Xr[2]
    okz = Z > 1.0
    if okz.sum() < 8:
        return None
    d = f * B / Z[okz]
    lo, hi = np.percentile(d, [1, 99])
    pad = max(8.0, 0.25 * (hi - lo))
    mind = max(0, int(math.floor(lo - pad)))
    maxd = int(math.ceil(hi + pad))
    numd = max(16, int(math.ceil((maxd - mind) / 16.0) * 16))
    if numd > args.max_disp:
        return None

    sgbm = cv2.StereoSGBM_create(
        minDisparity=mind, numDisparities=numd, blockSize=bs,
        P1=8 * bs * bs, P2=32 * bs * bs, disp12MaxDiff=1, uniquenessRatio=8,
        speckleWindowSize=100, speckleRange=2, preFilterCap=31,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    disp = sgbm.compute(li, rj)
    valid = (disp > (mind - 1) * 16) & (mi > 0)
    ys, xs = np.nonzero(valid)
    if len(xs) < 1000:
        return None
    dv = disp[ys, xs].astype(np.float64) / 16.0
    keep = dv > 0.5
    ys, xs, dv = ys[keep], xs[keep], dv[keep]
    Zc = f * B / dv
    Xc = (xs - cxr) * Zc / f
    Yc = (ys - cyr) * Zc / f
    pw = Ci[:, None] + Rr @ np.vstack([Xc, Yc, Zc])
    ok = (pw[2] > zrange[0]) & (pw[2] < zrange[1])
    return pw[:, ok].T.astype(np.float32)


class DemAccumulator:
    def __init__(self, grid, min_pts=2):
        self.g, self.min_pts = grid, min_pts
        self.cells, self.zs = [], []

    def add(self, pts):
        g = self.g
        ix = np.floor((pts[:, 0] - g.x0) / g.dem_cell).astype(np.int64)
        iy = np.floor((g.y1 - pts[:, 1]) / g.dem_cell).astype(np.int64)
        ok = (ix >= 0) & (ix < g.gw) & (iy >= 0) & (iy < g.gh)
        if not ok.any():
            return
        ix, iy, z = ix[ok], iy[ok], pts[ok, 2].astype(np.float64)
        bx0, by0 = ix.min(), iy.min()
        bw, bh = ix.max() - bx0 + 1, iy.max() - by0 + 1
        loc = (iy - by0) * bw + (ix - bx0)
        n = np.bincount(loc, minlength=bw * bh)
        s = np.bincount(loc, weights=z, minlength=bw * bh)
        nz = np.flatnonzero(n >= self.min_pts)
        if len(nz) == 0:
            return
        gy, gx = nz // bw + by0, nz % bw + bx0
        self.cells.append(gy * g.gw + gx)
        self.zs.append((s[nz] / n[nz]).astype(np.float32))

    def finalize(self):
        g = self.g
        dem = np.full((g.gh, g.gw), np.nan, np.float32)
        nobs = np.zeros((g.gh, g.gw), np.uint8)
        if not self.cells:
            return dem, nobs
        cells = np.concatenate(self.cells)
        z = np.concatenate(self.zs)
        order = np.lexsort((z, cells))
        cells, z = cells[order], z[order]
        starts = np.flatnonzero(np.r_[True, cells[1:] != cells[:-1]])
        counts = np.diff(np.r_[starts, len(cells)])
        med = z[starts + counts // 2]
        cid = cells[starts]
        dem.ravel()[cid] = med
        nobs.ravel()[cid] = np.minimum(counts, 255)
        return dem, nobs


def build_dem(model, grid, args, cfg_cache_width=None):
    if getattr(args, "dense_stereo", True):
        pairs, inc_cam = select_dense_pairs(model, args)
    else:
        pairs, inc_cam = [], None
    if not pairs:
        print("[dense] no suitable stereo pairs -> DEM from sparse points only")
    zr = (float(model.P[:, 2].min() - 10.0), float(model.P[:, 2].max() + 10.0))
    cache = ImageCache(model.cams, args.dense_width, args, gray=True, maxsize=6)
    acc = DemAccumulator(grid, min_pts=2)
    t0 = time.time()
    n_ok = 0
    for n, (i, j) in enumerate(pairs, 1):
        shared = np.intersect1d(inc_cam[i].indices, inc_cam[j].indices)
        if len(shared) < 8:
            continue
        pts = stereo_points(i, j, model, shared, zr, args, cache)
        if pts is not None and len(pts):
            acc.add(pts)
            n_ok += 1
        if n % 20 == 0 or n == len(pairs):
            print(f"[dense] {n}/{len(pairs)} pairs ({n_ok} ok, {time.time() - t0:.0f}s)")
    dem, nobs = acc.finalize()

    sp = DemAccumulator(grid, min_pts=1)
    sp.add(model.P.astype(np.float32))
    sdem, _ = sp.finalize()
    fill = np.isnan(dem) & ~np.isnan(sdem)
    dem[fill] = sdem[fill]
    observed = ~np.isnan(dem)
    if observed.sum() < 10:
        raise RuntimeError("DEM is empty. Check the stereo settings / overlap.")

    dist, (iy, ix) = ndimage.distance_transform_edt(~observed, return_indices=True)
    dem_f = dem[iy, ix].astype(np.float32)
    dem_f = cv2.medianBlur(dem_f, 3)
    if args.dem_sigma > 0:
        dem_f = ndimage.gaussian_filter(dem_f, args.dem_sigma).astype(np.float32)
    far = dist > 25
    far_ortho = dist > args.unmeasured_cells
    print(f"[dem] dense coverage {100 * np.mean(nobs > 0):.1f}% of cells, "
          f"surface range {np.nanmin(dem_f):.1f} .. {np.nanmax(dem_f):.1f} m (local frame)")
    return dem_f, observed, nobs, far, far_ortho


def make_ortho_tile(i, model, dem, grid, args, cache, zr, far=None):
    img = cache.get(i)
    h, w = img.shape[:2]
    f = model.fn[i] * w
    cx, cy = (w - 1) / 2, (h - 1) / 2
    R = model.R_cw[i].T
    C = model.C[i]

    h1 = ground_hits(model.R_cw[i], C, f, w, h, zr[0])
    h2 = ground_hits(model.R_cw[i], C, f, w, h, zr[1])
    if len(h1) == 0 or len(h2) == 0:
        return None
    hits = np.vstack([h1, h2])
    g = grid.gsd
    bx0 = max(0, int(math.floor((hits[:, 0].min() - grid.x0) / g)))
    bx1 = min(grid.cw, int(math.ceil((hits[:, 0].max() - grid.x0) / g)))
    by0 = max(0, int(math.floor((grid.y1 - hits[:, 1].max()) / g)))
    by1 = min(grid.ch, int(math.ceil((grid.y1 - hits[:, 1].min()) / g)))
    tw, th = bx1 - bx0, by1 - by0
    if tw < 8 or th < 8:
        return None

    s = g / grid.dem_cell
    Mdem = np.array([[s, 0, (bx0 + 0.5) * s - 0.5], [0, s, (by0 + 0.5) * s - 0.5]], np.float32)
    Z = cv2.warpAffine(dem, Mdem, (tw, th), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                       borderMode=cv2.BORDER_REPLICATE)
    dx = (grid.x0 + (bx0 + np.arange(tw) + 0.5) * g - C[0]).astype(np.float32)
    dy = (grid.y1 - (by0 + np.arange(th) + 0.5) * g - C[1]).astype(np.float32)
    dz = Z - np.float32(C[2])
    R = R.astype(np.float32)
    xc = R[0, 0] * dx[None, :] + R[0, 1] * dy[:, None] + R[0, 2] * dz
    yc = R[1, 0] * dx[None, :] + R[1, 1] * dy[:, None] + R[1, 2] * dz
    zc = R[2, 0] * dx[None, :] + R[2, 1] * dy[:, None] + R[2, 2] * dz

    front = zc > 1e-3
    zs = np.where(front, zc, 1.0)
    u = (f * xc / zs + cx).astype(np.float32)
    v = (f * yc / zs + cy).astype(np.float32)
    m = max(2.0, args.edge_margin * min(w, h))
    valid = front & (u >= m) & (u <= w - 1 - m) & (v >= m) & (v <= h - 1 - m)
    if far is not None and args.mask_unmeasured:
        farw = cv2.warpAffine(far, Mdem, (tw, th), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)
        valid &= farw == 0

    if args.occlusion and valid.any():
        bsz = 2
        zw_, zh_ = (w + bsz - 1) // bsz, (h + bsz - 1) // bsz
        iu = np.clip((u / bsz).astype(np.int32), 0, zw_ - 1)
        iv = np.clip((v / bsz).astype(np.int32), 0, zh_ - 1)
        idx = iv * zw_ + iu
        zb = np.full(zw_ * zh_, np.inf, np.float32)
        np.minimum.at(zb, idx[valid], zc[valid])
        zb = zb.reshape(zh_, zw_)
        zb = cv2.erode(zb, np.ones((3, 3), np.uint8))
        zlim = zb[iv, iu].astype(np.float64)
        zlim = np.where(zlim > 1e20, np.inf, zlim * 1.015 + 0.5)
        valid &= zc <= zlim

    u[~valid] = -1
    v[~valid] = -1
    tile = cv2.remap(img, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask = cv2.erode((valid * 255).astype(np.uint8), np.ones((3, 3), np.uint8))
    x, y, bw, bh = cv2.boundingRect(mask)
    if bw < 8 or bh < 8:
        return None
    return tile[y:y + bh, x:x + bw], mask[y:y + bh, x:x + bw], (bx0 + x, by0 + y)


def estimate_gains(imgs, masks, corners, scale=0.25, sigma_n=10.0, sigma_g=0.1):
    n = len(imgs)
    small_imgs = [cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32)
                  for img in imgs]
    small_masks = [cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST) > 0
                   for mask in masks]
    rects = [(int(round(x * scale)), int(round(y * scale))) for x, y in corners]
    observations = []
    for i in range(n):
        for j in range(i + 1, n):
            xs = max(rects[i][0], rects[j][0])
            ys = max(rects[i][1], rects[j][1])
            xe = min(rects[i][0] + small_imgs[i].shape[1], rects[j][0] + small_imgs[j].shape[1])
            ye = min(rects[i][1] + small_imgs[i].shape[0], rects[j][1] + small_imgs[j].shape[0])
            if xe <= xs or ye <= ys:
                continue
            ai = (slice(ys - rects[i][1], ye - rects[i][1]), slice(xs - rects[i][0], xe - rects[i][0]))
            aj = (slice(ys - rects[j][1], ye - rects[j][1]), slice(xs - rects[j][0], xe - rects[j][0]))
            overlap = small_masks[i][ai] & small_masks[j][aj]
            count = int(overlap.sum())
            if count < 200:
                continue
            mi = small_imgs[i][ai][overlap].mean(axis=0)
            mj = small_imgs[j][aj][overlap].mean(axis=0)
            observations.append((i, j, count, mi, mj))

    gains = np.ones((n, 3), dtype=np.float64)
    if not observations:
        return gains, 0.0, 0.0
    total = np.zeros(n)
    for i, j, count, _, _ in observations:
        total[i] += count
        total[j] += count
    for channel in range(3):
        A = np.zeros((len(observations) + n, n))
        rhs = np.zeros(len(observations) + n)
        for k, (i, j, count, mi, mj) in enumerate(observations):
            weight = np.sqrt(count) / sigma_n
            A[k, i] = weight * mi[channel]
            A[k, j] = -weight * mj[channel]
        for i in range(n):
            weight = np.sqrt(max(total[i], 1.0)) / sigma_g
            A[len(observations) + i, i] = weight
            rhs[len(observations) + i] = weight
        gains[:, channel] = np.linalg.lstsq(A, rhs, rcond=None)[0]
    gains = np.clip(gains, 0.5, 2.0)

    def mismatch(g):
        values = []
        for i, j, _, mi, mj in observations:
            numerator = g[i] * mi - g[j] * mj
            denominator = 0.5 * (g[i] * mi + g[j] * mj)
            values.append(numerator / np.maximum(np.abs(denominator), 1.0))
        return float(np.sqrt(np.mean(np.square(values))))

    return gains, mismatch(np.ones((n, 3))), mismatch(gains)


def distance_seams(masks, corners, cw, ch):
    best = np.full((ch, cw), -1.0, np.float32)
    labels = np.full((ch, cw), -1, np.int32)
    for k, (mask, (x0, y0)) in enumerate(zip(masks, corners)):
        distance = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 3)
        h, w = mask.shape
        reg_best = best[y0:y0 + h, x0:x0 + w]
        reg_labels = labels[y0:y0 + h, x0:x0 + w]
        update = (distance > reg_best) & (mask > 0)
        reg_best[update] = distance[update]
        reg_labels[update] = k
    result = []
    for k, (mask, (x0, y0)) in enumerate(zip(masks, corners)):
        local = labels[y0:y0 + mask.shape[0], x0:x0 + mask.shape[1]]
        result.append(((local == k) * 255).astype(np.uint8))
    return result


def blend_tiles(imgs, masks, corners, cw, ch, args):
    """Gain compensation + seam finding + multiband blending of ortho tiles."""
    if args.blend == "overwrite":
        mosaic = np.zeros((ch, cw, 3), np.uint8)
        cover = np.zeros((ch, cw), np.uint8)
        for img, mask, (x0, y0) in zip(imgs, masks, corners):
            x1, y1 = min(x0 + img.shape[1], cw), min(y0 + img.shape[0], ch)
            sl = (slice(0, y1 - y0), slice(0, x1 - x0))
            valid = mask[sl] > 0
            mosaic[y0:y1, x0:x1][valid] = img[sl][valid]
            cover[y0:y1, x0:x1][valid] = 255
        return mosaic, cover, None

    if args.gain:
        gains, before, after = estimate_gains(imgs, masks, corners)
        print(f"[blend] Exposure mismatch: {before * 100:.2f}% -> {after * 100:.2f}%")
        imgs = [np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)
                for img, gain in zip(imgs, gains)]

    seam_masks = [m.copy() for m in masks]
    if args.seam == "voronoi":
        distance_masks = distance_seams(masks, corners, cw, ch)
        seam_masks = [cv2.bitwise_and(cv2.dilate(dm, np.ones((3, 3), np.uint8)), mask)
                      for dm, mask in zip(distance_masks, masks)]
    elif args.seam in ("dp", "graphcut"):
        sf = args.seam_scale
        small_imgs = [cv2.resize(img, None, fx=sf, fy=sf, interpolation=cv2.INTER_AREA).astype(np.float32)
                      for img in imgs]
        small_masks = [cv2.resize(mask, None, fx=sf, fy=sf, interpolation=cv2.INTER_NEAREST)
                       for mask in masks]
        small_corners = [(int(round(x * sf)), int(round(y * sf))) for x, y in corners]
        finder = (cv2.detail_DpSeamFinder("COLOR_GRAD") if args.seam == "dp"
                  else cv2.detail_GraphCutSeamFinder("COST_COLOR_GRAD"))
        start = time.time()
        try:
            found = finder.find(small_imgs, small_corners, [cv2.UMat(m) for m in small_masks])
        except cv2.error as e:
            print(f"[warning] Seam finder failed: {e}\nFalling back to original tile masks.")
            found = None
        print(f"[blend] Seam finder runtime: {time.time() - start:.1f}s")
        if found is not None:
            for k, found_mask in enumerate(found):
                found_mask = found_mask.get() if isinstance(found_mask, cv2.UMat) else found_mask
                up = cv2.resize(found_mask, (masks[k].shape[1], masks[k].shape[0]),
                                interpolation=cv2.INTER_LINEAR)
                up = np.where(up > 127, 255, 0).astype(np.uint8)
                seam_masks[k] = cv2.bitwise_and(cv2.dilate(up, None), masks[k])

    blender = cv2.detail_MultiBandBlender(0, args.bands)
    blender.prepare((0, 0, cw, ch))
    for k, img in enumerate(imgs):
        blender.feed(img.astype(np.int16), seam_masks[k], corners[k])
    result, result_mask = blender.blend(None, None)
    mosaic = np.clip(result, 0, 255).astype(np.uint8)

    ds = min(1.0, 3000.0 / max(cw, ch))
    sw, sh = max(1, int(cw * ds)), max(1, int(ch * ds))
    labels = np.full((sh, sw), -1, np.int32)
    for k, (m, (x0, y0)) in enumerate(zip(seam_masks, corners)):
        ms = cv2.resize(m, (max(1, int(m.shape[1] * ds)), max(1, int(m.shape[0] * ds))),
                        interpolation=cv2.INTER_NEAREST)
        sx, sy = int(x0 * ds), int(y0 * ds)
        ex, ey = min(sx + ms.shape[1], sw), min(sy + ms.shape[0], sh)
        reg = labels[sy:ey, sx:ex]
        reg[ms[:ey - sy, :ex - sx] > 127] = k
    edge = cv2.Laplacian(labels.astype(np.float32), cv2.CV_32F) != 0
    debug = cv2.resize(mosaic, (sw, sh), interpolation=cv2.INTER_AREA)
    debug[cv2.dilate(edge.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = (0, 0, 255)
    return mosaic, result_mask, debug


def save_georaster(path, arr, x0_abs, y1_abs, res, frame, nodata=None):
    """arr: float32 (H,W) or uint8 BGRA (H,W,4). x0/y1 = absolute UTM of the top-left corner."""
    path = Path(path)
    try:
        import rasterio
        from rasterio.transform import from_origin
        from rasterio.enums import ColorInterp
        rgba = arr.ndim == 3
        count = 4 if rgba else 1
        profile = dict(driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=count,
                       dtype="uint8" if rgba else "float32", crs=f"EPSG:{frame.epsg}",
                       transform=from_origin(x0_abs, y1_abs, res, res), compress="deflate",
                       tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER")
        if nodata is not None:
            profile["nodata"] = nodata
        with rasterio.open(path, "w", **profile) as dst:
            if rgba:
                for b, src in enumerate((2, 1, 0, 3), 1):
                    dst.write(np.ascontiguousarray(arr[:, :, src]), b)
                try:
                    dst.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue,
                                       ColorInterp.alpha)
                except Exception:
                    pass
            else:
                dst.write(arr, 1)
        return path
    except ImportError:
        pass
    cv2.imwrite(str(path), arr)
    with open(path.with_suffix(".tfw"), "w") as fh:
        fh.write(f"{res}\n0\n0\n{-res}\n{x0_abs + res / 2}\n{y1_abs - res / 2}\n")
    with open(path.with_suffix(".prj"), "w") as fh:
        fh.write(utm_wkt(frame.zone, frame.north))
    print(f"[export] rasterio not installed: wrote {path.name} + .tfw/.prj instead "
          f"(pip install rasterio for a proper GeoTIFF)")
    return path


def write_ply(path, xyz_abs, rgb=None):
    n = len(xyz_abs)
    dt = [("x", "<f8"), ("y", "<f8"), ("z", "<f8")]
    if rgb is not None:
        dt += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    arr = np.empty(n, dtype=dt)
    arr["x"], arr["y"], arr["z"] = xyz_abs[:, 0], xyz_abs[:, 1], xyz_abs[:, 2]
    if rgb is not None:
        arr["red"], arr["green"], arr["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    header = ("ply\nformat binary_little_endian 1.0\n"
              "comment coordinates: UTM easting, northing, altitude (same datum as image GPS)\n"
              f"element vertex {n}\nproperty double x\nproperty double y\nproperty double z\n")
    if rgb is not None:
        header += "property uchar red\nproperty uchar green\nproperty uchar blue\n"
    header += "end_header\n"
    with open(path, "wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(arr.tobytes())


def hillshade(dem, cell, az=315.0, alt=45.0):
    gy, gx = np.gradient(dem.astype(np.float64), cell)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    azr, altr = np.radians(az), np.radians(alt)
    hs = (np.sin(altr) * np.cos(slope) + np.cos(altr) * np.sin(slope) * np.cos(azr - aspect))
    return np.clip(hs, 0, 1)


def make_incremental_preview_canvas(grid, max_dim=1600):
    scale = min(1.0, float(max_dim) / max(grid.cw, grid.ch))
    w = max(1, int(round(grid.cw * scale)))
    h = max(1, int(round(grid.ch * scale)))
    return np.zeros((h, w, 3), np.uint8), scale


def add_tile_to_incremental_preview(canvas, tile, mask, corner, scale):
    """Paste one newly orthorectified tile into the running preview (later images win in
    overlaps; the final output uses seams + multiband blending)."""
    x0, y0 = corner
    px0, py0 = int(round(x0 * scale)), int(round(y0 * scale))
    pw = max(1, int(round(tile.shape[1] * scale)))
    ph = max(1, int(round(tile.shape[0] * scale)))
    small = cv2.resize(tile, (pw, ph), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    smask = cv2.resize(mask, (pw, ph), interpolation=cv2.INTER_NEAREST) > 0
    cx0, cy0 = max(0, px0), max(0, py0)
    x1, y1 = min(canvas.shape[1], px0 + pw), min(canvas.shape[0], py0 + ph)
    if x1 <= cx0 or y1 <= cy0:
        return canvas
    sx0, sy0 = cx0 - px0, cy0 - py0
    dst = canvas[cy0:y1, cx0:x1]
    src = small[sy0:sy0 + (y1 - cy0), sx0:sx0 + (x1 - cx0)]
    m = smask[sy0:sy0 + (y1 - cy0), sx0:sx0 + (x1 - cx0)]
    dst[m] = src[m]
    return canvas


def run_orthomosaic(rgb_paths, out_dir, cfg=ORTHO_CFG, on_stage=None, on_preview=None,
                    preview_max_dim=1600, save_frames=True):
    """Run the whole pipeline on the RGB images (in acquisition order).

    on_stage(text)                        : called at every major step
    on_preview(canvas_bgr, n, total, name): called after every orthorectified image with the
                                            running (incremental) mosaic
    Returns a dict of output paths, or None on failure."""
    t_start = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def stage(text):
        print(f"[ORTHO] {text}")
        if on_stage:
            try:
                on_stage(text)
            except Exception as e:
                print(f"[ORTHO] stage hook error: {e}")

    for need in ("SIFT_create", "detail_MultiBandBlender", "detail_DpSeamFinder"):
        if not hasattr(cv2, need):
            raise RuntimeError(f"OpenCV lacks cv2.{need}. Install opencv-contrib-python.")

    paths = [str(p) for p in rgb_paths]
    sf, sl = int(getattr(cfg, "skip_first", 0) or 0), int(getattr(cfg, "skip_last", 0) or 0)
    if sf or sl:
        n0 = len(paths)
        paths = paths[sf:n0 - sl if sl else n0]
        print(f"[ortho] skipping first {sf} and last {sl} captures: {n0} -> {len(paths)} images used")
    if len(paths) < 3:
        raise RuntimeError("At least three RGB images are required.")
    stage(f"1/5 READING METADATA ({len(paths)} images)")
    cams = read_all_metadata(paths, cfg)
    cfg = resolve_pitch_nadir(cams, cfg)
    frame = build_frame(cams, cfg)
    print(f"[frame] UTM zone {frame.zone}{'N' if frame.north else 'S'} (EPSG:{frame.epsg}), "
          f"local origin E {frame.E0:.0f} N {frame.N0:.0f} Z {frame.Z0:.0f}")

    stage("1/5 FEATURES AND MATCHING")
    feats = extract_features(cams, cfg)
    if sum(f is not None for f in feats) < 3:
        raise RuntimeError("Too few images with usable features.")
    pairs = select_pairs(frame.C, cfg.pairs_per_sector, max_dist=cfg.max_pair_dist)
    pairs = [p for p in pairs if feats[p[0]] is not None and feats[p[1]] is not None]
    print(f"[pairs] {len(pairs)} candidate pairs from GPS neighbourhoods")
    verified = match_pairs(pairs, feats, cfg)
    if len(verified) < 2:
        raise RuntimeError("Too few verified image pairs. Check overlap / image order.")
    yaw_sign, yaw_off = (calibrate_yaw(verified, feats, frame) if cfg.auto_yaw else (1.0, 0.0))
    R_prior = prior_rotations(frame, yaw_sign, yaw_off)
    tracks = build_tracks(verified, feats, cfg)

    stage("2/5 BUNDLE ADJUSTMENT AND SPARSE POINT CLOUD")
    model = run_sfm(cams, feats, frame, R_prior, tracks, cfg)
    del feats
    origin = np.array([frame.E0, frame.N0, frame.Z0])
    write_ply(out_dir / "point_cloud_sparse.ply", model.P + origin, model.P_rgb)

    stage("3/5 DENSE STEREO AND DEM")
    grid = plan_grids(model, cfg)
    dem, observed, nobs, far, far_ortho = build_dem(model, grid, cfg)

    stage("4/5 ORTHORECTIFICATION (incremental)")
    zr = (float(dem.min()) - 1.0, float(dem.max()) + 1.0)
    far_u8 = far_ortho.astype(np.uint8)
    cache = ImageCache(cams, cfg.ortho_width, cfg, gray=False, maxsize=2)
    imgs, masks, corners, used = [], [], [], []
    act = np.flatnonzero(model.active)
    live_canvas, live_scale = make_incremental_preview_canvas(grid, preview_max_dim)
    frames_dir = out_dir / "incremental_frames"
    if save_frames:
        frames_dir.mkdir(parents=True, exist_ok=True)
    for n, i in enumerate(act, 1):
        res = make_ortho_tile(int(i), model, dem, grid, cfg, cache, zr, far_u8)
        if res is not None:
            tile, tile_mask, corner = res
            imgs.append(tile); masks.append(tile_mask); corners.append(corner); used.append(int(i))
            add_tile_to_incremental_preview(live_canvas, tile, tile_mask, corner, live_scale)
            if save_frames:
                cv2.imwrite(str(frames_dir / f"step_{len(used):04d}_{Path(cams[int(i)].name).stem}.jpg"),
                            live_canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if on_preview:
                try:
                    on_preview(live_canvas, n, len(act), cams[int(i)].name)
                except Exception as e:
                    print(f"[ORTHO] preview hook error: {e}")
        if n % 10 == 0 or n == len(act):
            print(f"[ortho] {n}/{len(act)} tiles processed; {len(used)} contributed")
    if not imgs:
        raise RuntimeError("No orthorectified tiles produced.")

    stage("5/5 SEAMS, BLENDING AND EXPORT")
    mosaic, cover, debug = blend_tiles(imgs, masks, corners, grid.cw, grid.ch, cfg)
    out = {}
    if debug is not None:
        out["seams"] = out_dir / "seams.png"
        cv2.imwrite(str(out["seams"]), debug)
    del imgs, masks

    ys, xs = np.nonzero(cover > 0)
    r0, r1, c0, c1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    mosaic = mosaic[r0:r1, c0:c1]
    alpha = (cover[r0:r1, c0:c1] > 0).astype(np.uint8) * 255
    if cfg.fill_gaps_m and cfg.fill_gaps_m > 0:
        kr = max(1, int(round(0.5 * cfg.fill_gaps_m / grid.gsd)))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kr + 1, 2 * kr + 1))
        closed = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, ker)
        gaps = ((closed > 0) & (alpha == 0)).astype(np.uint8) * 255
        if gaps.any():
            mosaic = cv2.inpaint(mosaic, gaps, 3, cv2.INPAINT_TELEA)
            alpha = np.maximum(alpha, gaps)
    mosaic[alpha == 0] = 0
    mx0 = grid.x0 + c0 * grid.gsd + frame.E0
    my1 = grid.y1 - r0 * grid.gsd + frame.N0

    out["orthomosaic"] = save_georaster(out_dir / "orthomosaic.tif", np.dstack([mosaic, alpha]),
                                        mx0, my1, grid.gsd, frame)

    dem_abs = (dem + frame.Z0).astype(np.float32)
    dem_abs[far] = -9999.0
    out["dem"] = save_georaster(out_dir / "dem.tif", dem_abs, grid.x0 + frame.E0, grid.y1 + frame.N0,
                                grid.dem_cell, frame, nodata=-9999.0)
    hs = hillshade(dem, grid.dem_cell)
    ref = dem[~far] if (~far).any() else dem
    zn = np.clip((dem - np.percentile(ref, 1)) / max(np.ptp(np.percentile(ref, [1, 99])), 1e-6), 0, 1)
    color = cv2.applyColorMap((zn * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    shaded = (color * (0.4 + 0.6 * hs[:, :, None])).astype(np.uint8)
    shaded[far] = 0
    sc = min(1.0, 3000.0 / max(shaded.shape[:2]))
    out["hillshade"] = out_dir / "dem_hillshade.png"
    cv2.imwrite(str(out["hillshade"]), cv2.resize(shaded, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA))

    gy, gx = np.nonzero(observed)
    stride = max(1, int(len(gy) / 15_000_000))
    gy, gx = gy[::stride], gx[::stride]
    X = grid.x0 + (gx + 0.5) * grid.dem_cell
    Y = grid.y1 - (gy + 0.5) * grid.dem_cell
    Zc = dem[gy, gx]
    pc = np.clip(((X - (mx0 - frame.E0)) / grid.gsd).astype(int), 0, mosaic.shape[1] - 1)
    pr = np.clip((((my1 - frame.N0) - Y) / grid.gsd).astype(int), 0, mosaic.shape[0] - 1)
    cols = mosaic[pr, pc][:, ::-1]
    out["dense_cloud"] = out_dir / "point_cloud_dense.ply"
    write_ply(out["dense_cloud"], np.c_[X + frame.E0, Y + frame.N0, Zc + frame.Z0], cols)
    out["sparse_cloud"] = out_dir / "point_cloud_sparse.ply"

    out["poses"] = out_dir / "camera_poses.csv"
    with open(out["poses"], "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["image", "used_in_mosaic", "easting", "northing", "altitude",
                     "dE_vs_gps", "dN_vs_gps", "dZ_vs_gps"] + [f"R_cw_{a}{b}" for a in range(3) for b in range(3)])
        for i, cam in enumerate(cams):
            d = model.C[i] - frame.C[i]
            wr.writerow([cam.name, int(i in used), model.C[i, 0] + frame.E0, model.C[i, 1] + frame.N0,
                         model.C[i, 2] + frame.Z0, *d, *model.R_cw[i].ravel()])

    pw = min(1600, mosaic.shape[1])
    ph = max(1, int(round(mosaic.shape[0] * pw / mosaic.shape[1])))
    preview = cv2.resize(mosaic, (pw, ph), interpolation=cv2.INTER_AREA)
    out["preview"] = out_dir / "orthomosaic_preview.jpg"
    cv2.imwrite(str(out["preview"]), preview, [cv2.IMWRITE_JPEG_QUALITY, 90])

    print(f"[ORTHO] Registered {len(used)}/{len(paths)} images | mosaic {mosaic.shape[1]} x "
          f"{mosaic.shape[0]} px at {grid.gsd * 100:.2f} cm/px | {(time.time() - t_start) / 60:.2f} min")
    return out
# ==============================================================================
# 9b. LIVE 2D INCREMENTAL MOSAIC (rolling re-solve of the same pipeline)
# ==============================================================================
def resolve_pitch_nadir(cams, cfg, verbose=True):
    """Pitch value that means 'straight down'. cfg.pitch_nadir = None -> detected from the
    median pitch of the images (0 for ~0, +90 / -90 otherwise), as in the Parrot script.
    Returns a cfg copy so the shared configuration is never mutated."""
    if cfg.pitch_nadir is not None:
        return cfg
    c = SimpleNamespace(**vars(cfg))
    pit = np.array([x.pitch for x in cams], float)
    if np.isfinite(pit).any():
        med = float(np.nanmedian(pit))
        c.pitch_nadir = 0.0 if abs(med) < 45.0 else (90.0 if med > 0 else -90.0)
        if verbose:
            print(f"[meta] median pitch {med:.1f} deg -> nadir pitch value set to {c.pitch_nadir:.0f}")
    else:
        c.pitch_nadir = -90.0
    return c


def make_live_cfg():
    """Lighter settings for the in-flight mosaic: smaller images, sparse surface instead of
    dense stereo, plain overwrite compositing (no gains / seams / multiband)."""
    c = SimpleNamespace(**vars(ORTHO_CFG))
    c.width, c.features, c.ortho_width = 960, 2500, 1000
    c.blend, c.gain, c.occlusion, c.dense_stereo = "overwrite", False, False, False
    c.ba_max_points, c.max_pixels, c.fill_gaps_m = 8000, 30_000_000, 0
    c.min_obs_image = 20
    return c


class LiveMosaicSolver(threading.Thread):
    """Rolling 2D incremental mosaic built with the SAME pipeline as the final orthomosaic:
    SIFT + FLANN + MAGSAC pair matching -> bundle adjustment (GPS + IMU priors) -> sparse
    surface -> orthorectification -> composite.  Features and verified pairs are cached, so
    every re-solve only pays for the new images.  Runs in its own thread: the capture loop
    just calls submit(path) and reads latest()."""

    def __init__(self, cfg, every=4, min_images=4, preview_dim=1600):
        super().__init__(daemon=True, name="LiveMosaic")
        self.cfg, self.every, self.min_images, self.preview_dim = cfg, max(1, every), min_images, preview_dim
        self.inbox: "queue.Queue[str]" = queue.Queue()
        self.stop_evt = threading.Event()
        self.lock = threading.Lock()
        self.cams: List[Cam] = []
        self.feats: List[Feat] = []
        self.pair_cache: Dict[Tuple[int, int], Optional[Pair]] = {}
        self.cache = ImageCache(self.cams, cfg.ortho_width, cfg, gray=False, maxsize=160)
        self.sift = cv2.SIFT_create(nfeatures=cfg.features, contrastThreshold=cfg.contrast)
        self.preview = None
        self.n_used = 0
        self.n_submitted = 0
        self.solve_s = 0.0
        self._since = 0

    def submit(self, path):
        with self.lock:
            self.n_submitted += 1
        self.inbox.put(str(path))

    def latest(self):
        """(preview BGR image or None, images in that mosaic, images submitted, last solve seconds)"""
        with self.lock:
            return self.preview, self.n_used, self.n_submitted, self.solve_s

    def stop(self, timeout=90.0):
        self.stop_evt.set()
        self.join(timeout=timeout)

    def _ingest(self, path):
        try:
            cam = read_camera_metadata(path, self.cfg)
            if np.isnan(cam.fn) and self.cams:
                cam.fn = self.cams[0].fn
            if np.isnan(cam.fn) or np.isnan(cam.lat) or np.isnan(cam.lon) or np.isnan(cam.alt):
                print(f"[LIVE-MOSAIC] {Path(path).name}: no GPS / focal length - not used")
                return
            img = load_cam_image(cam, self.cfg.width, self.cfg)
            kp, des = self.sift.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None)
            if des is None or len(kp) < 30:
                return
            pts = np.float32([q.pt for q in kp])
            ij = np.clip(np.round(pts).astype(int), 0, [img.shape[1] - 1, img.shape[0] - 1])
            self.feats.append(Feat(pts, des, img[ij[:, 1], ij[:, 0]][:, ::-1].copy(), (img.shape[1], img.shape[0])))
            self.cams.append(cam)
        except Exception as e:
            print(f"[LIVE-MOSAIC] ingest failed for {Path(path).name}: {e}")

    def run(self):
        while not self.stop_evt.is_set():
            try:
                path = self.inbox.get(timeout=0.5)
            except queue.Empty:
                continue
            self._ingest(path)
            self._since += 1
            if not self.inbox.empty():
                continue                       # drain the backlog before solving
            if self._since >= self.every and len(self.cams) >= self.min_images:
                self._since = 0
                try:
                    self._solve()
                except Exception as e:
                    print(f"[LIVE-MOSAIC] solve skipped ({e.__class__.__name__}: {e}) - keeping previous mosaic")

    def _solve(self):
        t0 = time.time()
        cams, feats = list(self.cams), list(self.feats)
        cfg = resolve_pitch_nadir(cams, self.cfg, verbose=False)
        frame = build_frame(cams, cfg)
        pairs = select_pairs(frame.C, cfg.pairs_per_sector, max_dist=cfg.max_pair_dist)
        todo = [p for p in pairs if p not in self.pair_cache]
        if todo:
            for p in todo:
                self.pair_cache[p] = None
            for pr in match_pairs(todo, feats, cfg):
                self.pair_cache[(pr.i, pr.j)] = pr
        verified = [p for p in self.pair_cache.values() if p is not None]
        if len(verified) < 2:
            return
        ys, yo = calibrate_yaw(verified, feats, frame) if cfg.auto_yaw else (1.0, 0.0)
        R_prior = prior_rotations(frame, ys, yo)
        tracks = build_tracks(verified, feats, cfg)
        model = run_sfm(cams, feats, frame, R_prior, tracks, cfg)
        grid = plan_grids(model, cfg)
        dem, observed, nobs, far, far_ortho = build_dem(model, grid, cfg)
        zr = (float(dem.min()) - 1.0, float(dem.max()) + 1.0)
        far_u8 = far_ortho.astype(np.uint8)
        imgs, masks, corners = [], [], []
        for i in np.flatnonzero(model.active):
            res = make_ortho_tile(int(i), model, dem, grid, cfg, self.cache, zr, far_u8)
            if res is not None:
                imgs.append(res[0]); masks.append(res[1]); corners.append(res[2])
        if not imgs:
            return
        mosaic, cover, _ = blend_tiles(imgs, masks, corners, grid.cw, grid.ch, cfg)
        ys_, xs_ = np.nonzero(cover > 0)
        mosaic = mosaic[ys_.min():ys_.max() + 1, xs_.min():xs_.max() + 1]
        sc = min(1.0, self.preview_dim / max(mosaic.shape[:2]))
        if sc < 1.0:
            mosaic = cv2.resize(mosaic, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        dt = time.time() - t0
        with self.lock:
            self.preview, self.n_used, self.solve_s = mosaic, len(imgs), dt
        print(f"[LIVE-MOSAIC] 2D mosaic re-solved: {len(imgs)}/{len(cams)} images in {dt:.1f}s")






# ==============================================================================
# ==============================================================================
# 10. MAIN CONTROLLER
# ==============================================================================
def captures_stable(bands: Dict[str, Path], settle_s: float = 1.5) -> bool:
    now = time.time()
    try:
        for p in bands.values():
            st = p.stat()
            if st.st_size == 0 or now - st.st_mtime < settle_s:
                return False
    except OSError:
        return False
    return True


def main():
    ap = argparse.ArgumentParser(description="Script 1: Local edge processing only (no SFTP, no Cloudflare)")
    ap.add_argument("--folder", default=str(LOCAL_FOLDER), help="folder the Sequoia captures are written to")
    ap.add_argument("--out-root", default=str(LOCAL_PROCESSED_ROOT), help="local root directory for timestamped processed folders")
    ap.add_argument("--kml", default="", help="KML file name inside weights&kml folder (queried in terminal if omitted)")
    ap.add_argument("--total", type=int, default=0, help="expected number of captures (sortie ends when reached)")
    ap.add_argument("--idle-timeout", type=float, default=30.0, help="sortie ends after this many seconds without a new capture")
    ap.add_argument("--cadence", type=float, default=0.0, help="minimum seconds per capture")
    ap.add_argument("--live-mosaic", choices=["pipeline", "sift"], default="sift")
    ap.add_argument("--live-every", type=int, default=4, help="re-solve the live mosaic every N new captures")
    ap.add_argument("--skip-first", type=int, default=0, help="captures at the start NOT used in the final orthomosaic")
    ap.add_argument("--skip-last", type=int, default=0, help="captures at the end NOT used in the final orthomosaic")
    ap.add_argument("--band-align", choices=["on", "off"], default="on")
    ap.add_argument("--capture-mode", choices=["auto", "rgb", "sequoia"], default="auto")
    ap.add_argument("--replay", action="store_true", help="dataset replay: finish as soon as all existing images are processed")
    ap.add_argument("--sensor-width-mm", type=float, default=0.0)
    ap.add_argument("--focal-px-full", type=float, default=0.0)
    ap.add_argument("--no-ortho", action="store_true", help="skip the orthomosaic pipeline")
    args, _ = ap.parse_known_args()
    if args.replay:
        args.idle_timeout = 0.0

    folder = Path(args.folder)
    out_root = Path(args.out_root)
    kml_file_path, active_kml = query_and_resolve_kml(args.kml)

    session = datetime.now().strftime("%d-%m-%y_%H-%M-%S")
    session_dir = out_root / session
    session_dir.mkdir(parents=True, exist_ok=True)

    dataset_has_multispectral: Optional[bool] = None
    local_subdirs = {
        k: session_dir / REMOTE_PROCESSED_SUBFOLDERS[k]
        for k in ("segmentation", "mosaic", "orthomosaic")
    }
    for d in local_subdirs.values():
        d.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print("  SCRIPT 1: LOCAL EDGE PROCESSING ONLY (NO SFTP, NO CLOUDFLARE)")
    print("=" * 80)
    print(f"Image folder    : {folder}")
    print(f"Session (TS)    : {session}")
    print(f"Local Save Path : {session_dir}")
    print(f"KML Geofence    : {kml_file_path.name} ({kml_file_path})")
    print("=" * 80 + "\n")

    if not folder.is_dir():
        print(f"[ERROR] Image folder not found: {folder}")
        return

    t_run_start = time.perf_counter()
    total_proc_s = 0.0
    yolo_model = load_yolo_model()
    inc_stitcher = IncrementalRgbStitcher()
    inc_canvas = IncrementalRgbCanvas(channels=3, dtype=np.uint8)
    inc_origin: Optional[Tuple[float, float]] = None
    inc_gps_misses = 0
    solver: Optional[LiveMosaicSolver] = None
    last_solver_used = 0
    cfg_done = False
    origin_gps = prev_gps = None
    rgb_paths: List[Path] = []
    capture_poses_map: Dict[str, Any] = {}
    flight_track: List[Dict[str, float]] = []
    latest_frames = {"rgb": b"", "seg": b"", "ndvi": b"", "ndre": b"", "ortho": b""}
    seen = set()
    idx = 0
    entered_kml = False
    kml_exit_count = 0
    last_activity = time.time()
    marker = [folder / "SORTIE_DONE", folder / "SORTIE_DONE.txt"]
    source = CaptureSource(folder, args.capture_mode)

    def write_json_atomic(path: Path, data: dict):
        tmp = Path(str(path) + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        for _ in range(5):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                time.sleep(0.05)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def write_bytes_atomic(path: Path, data: bytes):
        tmp = Path(str(path) + f".{os.getpid()}.tmp")
        tmp.write_bytes(data)
        for _ in range(5):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                time.sleep(0.05)
        path.write_bytes(data)

    def write_local_state(stage_text: str, status_text: str, pose_val: Dict[str, Any], is_tx: bool, is_proc: bool, ortho_done: bool):
        state_obj = {
            "session_timestamp": session,
            "session_dir": str(session_dir),
            "k": idx,
            "total": 0,
            "capture_id": capture_poses_map[list(capture_poses_map.keys())[-1]]["capture_id"] if capture_poses_map else "---",
            "pose": pose_val,
            "flight_track": flight_track[-300:],
            "is_transmitting": is_tx,
            "is_processing": is_proc,
            "orthomosaic_done": ortho_done,
            "transmission_status": status_text,
            "processing_stage": stage_text,
            "total_proc_seconds": round(total_proc_s, 3),
            "updated": datetime.now().isoformat(timespec="seconds"),
        }
        if dataset_has_multispectral is not None:
            state_obj["multispectral_available"] = dataset_has_multispectral
        write_json_atomic(session_dir / "live_state.json", state_obj)
        write_json_atomic(session_dir / "capture_poses.json", {
            "session": session,
            "current_step": idx,
            "poses": capture_poses_map,
        })
        try:
            out_root.mkdir(parents=True, exist_ok=True)
            write_bytes_atomic(out_root / "latest_session.txt", str(session_dir.resolve()).encode("utf-8"))
        except OSError:
            pass

    current_pose = {"lat": 17.4687, "lon": 78.4471, "alt": 549.0, "head": 0.0}
    write_local_state("WAITING FOR KML BOUNDARY", "STANDBY", current_pose, False, False, False)

    try:
        while True:
            caps = source.discover()
            pending = [(c, b) for c, b in caps if c not in seen]
            ready = [(c, b) for c, b in pending if captures_stable(b)]
            if not ready:
                if not pending:
                    if args.total and idx >= args.total:
                        break
                    if any(m.exists() for m in marker) and idx > 0:
                        break
                    if idx > 0 and time.time() - last_activity >= args.idle_timeout:
                        print(f"[SORTIE] No new capture for {args.idle_timeout:.0f}s -> sortie complete.")
                        break
                time.sleep(0.5)
                continue

            cap_id, bands = ready[0]
            seen.add(cap_id)
            last_activity = time.time()

            pose = extract_gps_pose(bands["RGB"], bands)
            if pose.get("lat") is not None and pose.get("lon") is not None:
                if prev_gps is not None:
                    pose["head"] = bearing(prev_gps["lat"], prev_gps["lon"], pose["lat"], pose["lon"])
                prev_gps = pose
                current_pose = pose

            in_boundary = check_drone_in_kml_boundary(pose.get("lat"), pose.get("lon"), active_kml)
            if not entered_kml:
                if not in_boundary:
                    print(f"[KML STANDBY] {cap_id} outside KML boundary -> skipping.")
                    continue
                entered_kml = True
                kml_exit_count = 0
                print(f"[KML ENTRY] Entered KML boundary at {cap_id}.")
            else:
                if not in_boundary:
                    kml_exit_count += 1
                    print(f"[KML TURNAROUND / STANDBY] {cap_id} outside KML boundary ({kml_exit_count} frames) -> skipping capture during turn.")
                    if kml_exit_count >= 15:
                        print(f"[KML EXIT] Exited KML boundary for {kml_exit_count} consecutive frames at {cap_id} -> stopping capture processing.")
                        break
                    continue
                else:
                    kml_exit_count = 0

            t_cap = time.perf_counter()
            rgb_inc = inc_read_rgb(bands["RGB"], INC_WORK_WIDTH)
            rgb_full = cv2.imread(str(bands["RGB"]), cv2.IMREAD_COLOR)
            if rgb_full is None or rgb_inc is None:
                continue

            idx += 1
            total_captures = args.total if args.total > 0 else idx
            rgb_paths.append(bands["RGB"])

            if pose.get("lat") is not None and pose.get("lon") is not None:
                flight_track.append({"lat": float(pose["lat"]), "lon": float(pose["lon"])})

            capture_poses_map[cap_id] = {
                "capture_id": cap_id,
                "step_index": idx,
                "filename": bands["RGB"].name,
                "lat": pose.get("lat"),
                "lon": pose.get("lon"),
                "alt": pose.get("alt"),
                "head": pose.get("head"),
            }

            h_orig, w_orig = rgb_full.shape[:2]
            h_work = int(round(h_orig * RGB_WORK_WIDTH / w_orig))
            rgb_work = cv2.resize(rgb_full, (RGB_WORK_WIDTH, h_work), interpolation=cv2.INTER_AREA)
            del rgb_full

            multispectral = all(b in bands for b in ("NIR", "RED", "REG"))
            if dataset_has_multispectral is None:
                dataset_has_multispectral = multispectral
            if multispectral:
                for mk in ("ndvi", "ndre"):
                    if mk not in local_subdirs:
                        local_subdirs[mk] = session_dir / REMOTE_PROCESSED_SUBFOLDERS[mk]
                        local_subdirs[mk].mkdir(parents=True, exist_ok=True)
            nir = tifffile.imread(bands["NIR"]) if multispectral else None
            red = tifffile.imread(bands["RED"]) if multispectral else None
            reg = tifffile.imread(bands["REG"]) if multispectral else None
            valid_idx = None
            if args.band_align == "on" and multispectral:
                try:
                    al = align_sequoia_bands(nir, red, reg, want_qc=False)
                    nir, red, reg, valid_idx = al["nir"], al["red"], al["reg"], al["valid"]
                except Exception:
                    valid_idx = None

            if pose.get("lat") is not None and pose.get("lon") is not None:
                if origin_gps is None:
                    origin_gps = (pose["lat"], pose["lon"])
                lat0, lon0 = origin_gps
                xy = np.array([(pose["lon"] - lon0) * 111320.0 * math.cos(math.radians(lat0)),
                               -(pose["lat"] - lat0) * 110540.0])
            else:
                xy = None

            if yolo_model:
                seg_img, _ = yolo_model.infer_and_draw(rgb_work, cap_id)
            else:
                seg_img = rgb_work.copy()
                cv2.putText(seg_img, f"SEGMENTATION | {cap_id}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 229, 255), 2)

            if multispectral:
                ndvi_img = compute_ndvi(nir, red, cap_id, valid_idx)
                ndre_img = compute_ndre(nir, reg, cap_id, valid_idx)
            else:
                ndvi_img, ndre_img = na_tile("NDVI", cap_id), na_tile("NDRE", cap_id)

            g_pair = inc_read_gps(bands["RGB"])
            if g_pair is None and pose.get("lat") is not None and pose.get("lon") is not None:
                g_pair = (float(pose["lat"]), float(pose["lon"]))
            if g_pair is not None:
                if inc_origin is None:
                    inc_origin = g_pair
                lat0_i, lon0_i = inc_origin
                inc_xy: Optional[np.ndarray] = np.array([
                    (g_pair[1] - lon0_i) * 111320.0 * math.cos(math.radians(lat0_i)),
                    -(g_pair[0] - lat0_i) * 110540.0,
                ])
            else:
                inc_gps_misses += 1
                inc_xy = None

            ih, iw = rgb_inc.shape[:2]
            T_inc, inc_status = inc_stitcher.place(cv2.cvtColor(rgb_inc, cv2.COLOR_BGR2GRAY), (iw, ih), inc_xy)
            if T_inc is not None:
                inc_canvas.add(rgb_inc, inc_rgb_valid_mask(rgb_inc), T_inc, gain=INC_RGB_GAIN_COMP)

            current_mosaic = inc_canvas.preview(MOSAIC_PREVIEW_MAX_DIM)
            if current_mosaic is None:
                current_mosaic = rgb_inc.copy()

            if not cfg_done:
                cfg_done = True
                if args.sensor_width_mm:
                    ORTHO_CFG.sensor_width_mm = args.sensor_width_mm
                elif source.mode == "rgb":
                    ORTHO_CFG.sensor_width_mm = None
                if args.focal_px_full:
                    ORTHO_CFG.focal_px_full = args.focal_px_full
                if args.live_mosaic == "pipeline" and HAS_SCIPY:
                    solver = LiveMosaicSolver(make_live_cfg(), every=args.live_every)
                    solver.start()

            if solver is not None:
                solver.submit(bands["RGB"])
                prev, n_used, _, _ = solver.latest()
                if prev is not None:
                    last_solver_used = max(last_solver_used, n_used)
                    current_mosaic = prev

            out_files = {
                "segmentation": (local_subdirs["segmentation"] / f"{cap_id}_SEG.JPG", seg_img),
                "mosaic": (local_subdirs["mosaic"] / f"{cap_id}_MOSAIC.JPG", current_mosaic),
            }
            if multispectral and "ndvi" in local_subdirs and "ndre" in local_subdirs:
                out_files["ndvi"] = (local_subdirs["ndvi"] / f"{cap_id}_NDVI.JPG", ndvi_img)
                out_files["ndre"] = (local_subdirs["ndre"] / f"{cap_id}_NDRE.JPG", ndre_img)
            for key, (fpath, mat) in out_files.items():
                jpg_b = encode_jpeg(mat)
                write_bytes_atomic(fpath, jpg_b)
                if key == "mosaic":
                    latest_frames["rgb"] = jpg_b
                elif key == "segmentation":
                    latest_frames["seg"] = jpg_b
                elif key == "ndvi":
                    latest_frames["ndvi"] = jpg_b
                elif key == "ndre":
                    latest_frames["ndre"] = jpg_b

            dt_cap = time.perf_counter() - t_cap
            total_proc_s += dt_cap
            mh, mw = current_mosaic.shape[:2]
            if max(mh, mw) > 1280:
                ms = 1280.0 / float(max(mh, mw))
                mosaic_web = cv2.resize(current_mosaic, (int(round(mw * ms)), int(round(mh * ms))), interpolation=cv2.INTER_AREA)
            else:
                mosaic_web = current_mosaic
            write_bytes_atomic(session_dir / "_latest_rgb.jpg", encode_jpeg(mosaic_web, quality=75) or latest_frames["rgb"])
            write_bytes_atomic(session_dir / "_latest_seg.jpg", latest_frames["seg"])
            if multispectral:
                write_bytes_atomic(session_dir / "_latest_ndvi.jpg", latest_frames["ndvi"])
                write_bytes_atomic(session_dir / "_latest_ndre.jpg", latest_frames["ndre"])
            write_local_state(
                f"Edge Captures (#{idx} live)",
                "LIVE", current_pose, True, False, False,
            )
            print(f"[PROC #{idx}] {cap_id} saved locally in {dt_cap:.2f}s")
            if args.cadence > 0 and dt_cap < args.cadence:
                time.sleep(args.cadence - dt_cap)

        if solver is not None:
            solver.stop()
            solver = None

        ortho_ok = False
        if not args.no_ortho and HAS_SCIPY and len(rgb_paths) >= 3:
            t_ortho = time.perf_counter()
            ORTHO_CFG.skip_first, ORTHO_CFG.skip_last = args.skip_first, args.skip_last
            write_local_state("ORTHOMOSAICING", "COMPLETED", current_pose, False, True, False)
            try:
                res = run_orthomosaic(rgb_paths, local_subdirs["orthomosaic"], ORTHO_CFG, save_frames=False)
                if res and res.get("preview") and Path(res["preview"]).is_file():
                    p_bytes = Path(res["preview"]).read_bytes()
                    write_bytes_atomic(local_subdirs["orthomosaic"] / "orthomosaic_preview.jpg", p_bytes)
                    write_bytes_atomic(session_dir / "_latest_ortho.jpg", p_bytes)
                    ortho_ok = True
            except Exception as ortho_err:
                print(f"[ORTHO WARNING] Orthomosaic failed ({ortho_err}) — continuing cleanly.")
            total_proc_s += (time.perf_counter() - t_ortho)

        elapsed_wall = time.perf_counter() - t_run_start
        write_local_state("LOCAL PROCESSING COMPLETE", "COMPLETED", current_pose, False, False, ortho_ok)
        try:
            st_p = session_dir / "live_state.json"
            if st_p.is_file():
                st_d = json.loads(st_p.read_text(encoding="utf-8"))
                st_d["script1_finished"] = True
                write_json_atomic(st_p, st_d)
            write_bytes_atomic(session_dir / "PROCESSING_DONE", datetime.now().isoformat(timespec="seconds").encode("utf-8"))
        except OSError:
            pass
        print("\n" + "=" * 80)
        print(f" [LATENCY - SCRIPT 1 PROCESSING ONLY] Session: {session}")
        print(f"   Captures processed   : {idx}")
        print(f"   Active compute time  : {total_proc_s:.2f}s")
        print(f"   Total wall time      : {elapsed_wall:.2f}s")
        print(f"   Saved locally at     : {session_dir}")
        print("=" * 80 + "\n")
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        if solver is not None:
            solver.stop(timeout=5.0)
        shutil.rmtree(STAGE_ROOT_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
