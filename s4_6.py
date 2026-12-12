r"""
================================================================================
SCRIPT 4 - 5-PANEL LOCAL DASHBOARD & CLOUDFLARE VIEWER (Standalone)
================================================================================
Watches Script 1's local processed session folder, validates JPEGs against
half-written reads, detects stalls/errors, and serves the 5-panel Leaflet +
telemetry dashboard on port 5000 (with optional Cloudflare Tunnel).
================================================================================
"""
import argparse
import io
import json
import logging
import math
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# 1. DIRECTORY & SFTP CONFIGURATION
# ==============================================================================
IS_WINDOWS = os.name == "nt"
# ARM (Raspberry Pi) gets lighter processing defaults; EDGE_LITE=1 / 0 forces it on / off.
IS_ARM = (os.environ.get("EDGE_LITE") == "1" if os.environ.get("EDGE_LITE") in ("0", "1")
          else platform.machine().lower() in ("aarch64", "arm64", "armv7l", "armv8l"))
_default_in = Path("/home/pi4b/PiProjects/crop_seg/Parrot Sequioa_NRSC")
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


REMOTE_PROCESSED_SUBFOLDERS = {
    "segmentation": "segmentation_output",
    "ndvi":         "ndvi_output",
    "ndre":         "ndre_output",
    "mosaic":       "mosaic_output",
    "orthomosaic":  "orthomosaic_output",
}
DASHBOARD_PORT = 5000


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
                # Skip KML point markers so only KML boundary and live flight path are shown
                pass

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

def natural_key(s: str) -> List[Any]:
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r"(\d+)", str(s))]


# 8. LOCAL DASHBOARD HUB
# ==============================================================================
MISSION_FILE = LOCAL_OUTPUT_DIR / "mission.json"       # shared with Script 3
RAW_PROGRESS_FILE = LOCAL_OUTPUT_DIR / "raw_progress.json"  # written by Script 3


class LaptopDashboardHub:
    def __init__(self):
        self.lock = threading.Lock()
        self.frames = {"rgb": b"", "seg": b"", "ndvi": b"", "ndre": b"", "ortho": b""}
        self.k = 0
        self.total = 0
        self.capture_id = "---"
        self.pose = {"lat": 17.4687, "lon": 78.4471, "alt": 549.0, "head": 0.0}
        self.flight_track: List[Dict[str, float]] = []
        self.fps = 0.0
        self.e2e_ms = 0.0
        self.version = 0
        self.is_transmitting = True        # processed products still being produced / sent
        self.is_processing = False         # ortho pipeline running
        self.orthomosaic_running = False
        self.orthomosaic_done = False
        self.processing_stage = "INITIALIZING PIPELINE"
        self.transmission_status = "LIVE"
        self.session_timestamp = datetime.now().strftime("%d-%m-%y_%H-%M-%S")
        self.queue_size = 0
        self.kml_exceeded = False
        self.ortho_stage = ""
        self.ortho_k = 0
        self.ortho_total = 0
        self.mosaic_label = ""
        self.kml_check = True
        self.multispectral_available = None
        self.stalled = False
        self.stall_seconds = 0
        self.script1_error = ""

    def update_capture(self, k, total, frames, pose, fps, e2e_ms=0.0, capture_id="---", queue_size=0):
        with self.lock:
            self.k, self.total, self.capture_id = k, total, capture_id
            self.frames.update(frames)
            if pose.get("lat") is not None and pose.get("lon") is not None:
                self.pose = pose
                self.flight_track.append({"lat": pose["lat"], "lon": pose["lon"]})
                if len(self.flight_track) > 300:
                    self.flight_track.pop(0)
            self.fps, self.e2e_ms, self.queue_size = fps, e2e_ms, queue_size
            kml_ok = (not self.kml_check) or check_drone_in_kml_boundary(pose.get("lat"), pose.get("lon"), load_active_kml())
            self.kml_exceeded = not kml_ok
            if self.kml_exceeded:
                self.is_transmitting = False
                self.transmission_status = "COMPLETED"
                self.processing_stage = "COMPLETED (Drone Exceeded KML Coordinates)"
            else:
                self.is_transmitting = True
                self.transmission_status = "LIVE"
                self.processing_stage = f"Edge Captures ({k}/{total})"
            self.is_processing = False
            self.orthomosaic_running = False
            self.version += 1

    def set_captures_done(self):
        with self.lock:
            self.is_transmitting = False
            self.transmission_status = "COMPLETED"
            if not self.is_processing:
                self.processing_stage = "Sortie complete - processed products transmitted."
            self.version += 1

    def set_orthomosaic_started(self):
        with self.lock:
            self.is_processing = True
            self.orthomosaic_running = True
            self.processing_stage = "ORTHOMOSAICING: starting"
            self.version += 1

    def set_ortho_progress(self, stage=None, k=None, total=None, preview_bytes=None):
        with self.lock:
            if stage:
                self.ortho_stage = stage
                self.processing_stage = f"ORTHOMOSAICING: {stage}"
            if k is not None:
                self.ortho_k = k
            if total is not None:
                self.ortho_total = total
            if preview_bytes:
                self.frames["ortho"] = preview_bytes
            self.version += 1

    def set_orthomosaic_complete(self, preview_bytes: bytes = b"", ok: bool = True):
        with self.lock:
            self.is_processing = False
            self.orthomosaic_running = False
            self.orthomosaic_done = ok
            self.transmission_status = "COMPLETED"
            self.processing_stage = "ALL PIPELINES COMPLETE" if ok else "ORTHOMOSAIC FAILED (see laptop console)"
            if preview_bytes:
                self.frames["ortho"] = preview_bytes
            self.version += 1

    def state_dict(self) -> Dict[str, Any]:
        """Caller must hold self.lock. Same schema is written to live_state.json."""
        return {
            "version": self.version, "k": self.k, "total": self.total, "capture_id": self.capture_id,
            "pose": self.pose, "flight_track": self.flight_track[-300:], "fps": round(self.fps, 1),
            "e2e_ms": round(self.e2e_ms, 1), "is_transmitting": self.is_transmitting,
            "is_processing": self.is_processing, "orthomosaic_running": self.orthomosaic_running,
            "orthomosaic_done": self.orthomosaic_done, "kml_exceeded": self.kml_exceeded,
            "transmission_status": self.transmission_status, "processing_stage": self.processing_stage,
            "ortho_stage": self.ortho_stage, "ortho_k": self.ortho_k, "ortho_total": self.ortho_total,
            "session_timestamp": self.session_timestamp, "timestamp": time.time(),
            "stalled": self.stalled, "stall_seconds": int(self.stall_seconds),
            "script1_error": self.script1_error,
            "multispectral_available": self.multispectral_available,
        }


laptop_hub = LaptopDashboardHub()


def read_json_quiet(path: Path) -> Optional[dict]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_json_atomic(path: Path, data: dict):
    tmp = Path(str(path) + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    for _ in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:      # Windows: a reader has the file open for a moment
            time.sleep(0.1)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>NRSC Ground Station Console (Edge Laptop)</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<link href="https://fonts.googleapis.com/css2?family=Chakra+Petch:wght@500;600;700&family=JetBrains+Mono:wght@400;500;700&display=swap" rel="stylesheet">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>

<style>
:root {
  --bg-dark: #070d14; --panel-bg: #0d1622; --border: #1e3347;
  --accent-cyan: #00e5ff; --accent-green: #00e676; --accent-amber: #ffab00;
  --accent-red: #ff1744; --accent-yellow: #ffeb3b; --text-main: #e8f4fc; --text-muted: #829cb2;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body {
  height: 100%; width: 100%; background: var(--bg-dark); color: var(--text-main);
  font-family: 'Chakra Petch', sans-serif; overflow: hidden; user-select: none;
}

/* TOP COMMAND BAR */
#top-bar {
  height: 52px; background: #0f1926; border-bottom: 1.5px solid var(--border);
  display: flex; align-items: center; justify-content: space-between; padding: 0 18px; z-index: 100;
}
.brand-box { display: flex; align-items: center; gap: 14px; }
.isro-logo {
  display: inline-block; flex-shrink: 0; background-color: #ffffff; background-repeat: no-repeat;
  background-position: center; background-size: contain; border-radius: 6px;
  background-image: url(data:image/png;base64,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);
}
.isro-hdr { width: 52px; height: 42px; padding: 2px; background-origin: content-box; }
.isro-btn { width: 28px; height: 22px; border-radius: 4px; margin-right: 8px; }
.brand-logo {
  width: 32px; height: 32px; border: 1.5px solid var(--accent-cyan); border-radius: 6px;
  display: grid; place-items: center; color: var(--accent-cyan); font-weight: 800; font-size: 16px;
}
.brand-title { font-size: 16px; font-weight: 700; letter-spacing: 1.5px; color: #fff; }
.brand-subtitle { font-size: 10.5px; color: var(--text-muted); font-family: 'JetBrains Mono', monospace; }
.header-center { display: flex; align-items: center; gap: 10px; }

/* TRANSMISSION BADGE: LIVE (RED PULSE) vs DONE (GREEN) */
.status-pill {
  display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 4px;
  font-size: 11px; font-weight: 700; font-family: 'JetBrains Mono', monospace; letter-spacing: 0.5px;
}
.status-pill.status-live {
  background: rgba(255, 23, 68, 0.15); border: 1.5px solid var(--accent-red); color: var(--accent-red);
}
.dot-live {
  width: 8px; height: 8px; border-radius: 50%; background: var(--accent-red); box-shadow: 0 0 8px var(--accent-red);
  animation: pulse-red 1s infinite alternate;
}
@keyframes pulse-red { 0% { opacity: 0.35; transform: scale(0.85); } 100% { opacity: 1; transform: scale(1.25); } }

.status-pill.status-done {
  background: rgba(0, 230, 118, 0.15); border: 1.5px solid var(--accent-green); color: var(--accent-green);
}
.dot-done {
  width: 8px; height: 8px; border-radius: 50%; background: var(--accent-green); box-shadow: 0 0 6px var(--accent-green);
}

/* PROCESSING BADGE: PROCESSING (AMBER SPIN) vs PROCESSED (GREEN) */
.status-pill.status-proc {
  background: rgba(255, 171, 0, 0.15); border: 1.5px solid var(--accent-amber); color: var(--accent-amber);
}
.proc-spin { display: inline-block; animation: spin-gear 2.5s linear infinite; }
@keyframes spin-gear { 100% { transform: rotate(360deg); } }

.badge-cap {
  color: var(--accent-cyan); background: rgba(0, 229, 255, 0.1); padding: 4px 12px;
  border-radius: 4px; border: 1px solid rgba(0, 229, 255, 0.35); font-family: 'JetBrains Mono', monospace; font-size: 12px; font-weight: 700;
}
.kml-btn {
  display: inline-flex; align-items: center; gap: 6px; background: rgba(0, 229, 255, 0.1);
  border: 1px solid rgba(0, 229, 255, 0.4); color: var(--accent-cyan); padding: 4px 10px;
  border-radius: 4px; font-size: 11px; font-weight: 700; cursor: pointer; font-family: 'Chakra Petch', sans-serif;
}
.kml-btn:hover { background: rgba(0, 229, 255, 0.2); }

/* 5-PANEL GRID LAYOUT: TOP ROW (MAP + MOSAIC), BOTTOM ROW (SEG + NDVI + NDRE) */
#grid-container {
  height: calc(100vh - 52px - 38px); width: 100%; padding: 8px 10px;
  display: grid;
  grid-template-columns: repeat(6, 1fr);
  grid-template-rows: 1.15fr 0.85fr;
  grid-template-areas:
    "map map map mosaic mosaic mosaic"
    "seg seg ndvi ndvi ndre ndre";
  gap: 8px;
}

.panel-card {
  background: var(--panel-bg); border: 1.5px solid var(--border); border-radius: 6px;
  display: flex; flex-direction: column; overflow: hidden; position: relative;
}
.panel-card:hover { border-color: rgba(0, 229, 255, 0.4); }

#panel-map { grid-area: map; }
#panel-mosaic { grid-area: mosaic; }
#panel-seg { grid-area: seg; }
#panel-ndvi { grid-area: ndvi; }
#panel-ndre { grid-area: ndre; }

.panel-header {
  height: 32px; min-height: 32px; background: rgba(10, 17, 26, 0.95);
  border-bottom: 1px solid var(--border); padding: 0 10px;
  display: flex; align-items: center; justify-content: space-between;
}
.panel-title { font-size: 12px; font-weight: 700; letter-spacing: 1px; color: var(--accent-cyan); text-transform: uppercase; }
.panel-badge { font-family: 'JetBrains Mono', monospace; font-size: 10.5px; color: var(--text-muted); }

.mosaic-tab-btn {
  background: rgba(14, 25, 38, 0.9); border: 1px solid var(--border); color: #fff;
  padding: 2px 7px; border-radius: 3px; font-size: 10px; font-weight: 700; cursor: pointer;
  font-family: 'Chakra Petch', sans-serif;
}
.mosaic-tab-btn.active { background: rgba(0, 229, 255, 0.2); border-color: var(--accent-cyan); color: var(--accent-cyan); }

.panel-body {
  flex: 1; position: relative; overflow: hidden; display: flex; align-items: center; justify-content: center; background: #03080e;
}
.panel-body img { max-width: 100%; max-height: 100%; width: 100%; height: 100%; object-fit: contain; display: block; }
.empty-state { text-align: center; color: var(--text-muted); font-size: 12px; line-height: 1.6; padding: 20px; }
.empty-state strong { color: var(--text-main); font-size: 13px; }

/* LEAFLET MAP */
#field-map { width: 100%; height: 100%; position: absolute; inset: 0; background: #04080d; }
.map-overlay {
  position: absolute; z-index: 500; left: 8px; bottom: 8px; background: rgba(8, 15, 23, 0.92);
  border: 1px solid var(--border); border-radius: 5px; padding: 5px 8px; font-family: 'JetBrains Mono', monospace;
  font-size: 10.5px; color: var(--text-main); pointer-events: none; line-height: 1.5;
}
.map-ctrl-box { position: absolute; z-index: 500; top: 8px; right: 8px; display: flex; gap: 6px; }
.map-action-btn {
  background: rgba(14, 25, 38, 0.92); border: 1px solid var(--border); color: #fff;
  padding: 4px 8px; border-radius: 4px; font-size: 10px; font-weight: 700; cursor: pointer;
  font-family: 'Chakra Petch', sans-serif;
}
.map-action-btn:hover { border-color: var(--accent-cyan); color: var(--accent-cyan); }

/* QUADCOPTER DRONE MARKER (4 ANIMATED SPINNING ROTORS) */
.drone-marker-wrap { background: transparent !important; border: none !important; }
.drone-rotator { width: 48px; height: 48px; display: flex; align-items: center; justify-content: center; transform-origin: center center; }
.drone-frame { position: relative; width: 42px; height: 42px; }
.drone-arm { position: absolute; top: 19px; left: 2px; width: 38px; height: 4px; background: #263849; border-radius: 2px; }
.arm-diag-1 { transform: rotate(45deg); } .arm-diag-2 { transform: rotate(-45deg); }
.drone-rotor { position: absolute; width: 18px; height: 18px; display: flex; align-items: center; justify-content: center; }
.rotor-fl { top: -2px; left: -2px; } .rotor-fr { top: -2px; right: -2px; }
.rotor-bl { bottom: -2px; left: -2px; } .rotor-br { bottom: -2px; right: -2px; }
.propeller-blur {
  width: 18px; height: 18px; border-radius: 50%; border: 1.5px dashed rgba(0, 229, 255, 0.9);
  background: radial-gradient(circle, rgba(0, 229, 255, 0.45) 0%, transparent 100%);
  animation: prop-spin 0.08s linear infinite;
}
@keyframes prop-spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
.drone-chassis {
  position: absolute; top: 10px; left: 12px; width: 18px; height: 22px;
  background: #0f1923; border: 1.5px solid var(--accent-cyan); border-radius: 6px;
  display: flex; flex-direction: column; align-items: center; justify-content: space-between; padding: 2px 0;
}
.nose-triangle { width: 0; height: 0; border-left: 4px solid transparent; border-right: 4px solid transparent; border-bottom: 6px solid var(--accent-amber); }
.beacon-light { width: 4px; height: 4px; background: var(--accent-green); border-radius: 50%; box-shadow: 0 0 6px var(--accent-green); animation: beacon-blink 0.7s infinite alternate; }
@keyframes beacon-blink { from { opacity: 0.2; } to { opacity: 1; } }

/* PAN-ZOOM CONTROLS FOR MOSAIC */
.zoom-controls { position: absolute; top: 6px; right: 6px; display: flex; gap: 4px; z-index: 10; }
.zoom-btn {
  width: 24px; height: 24px; background: rgba(14, 25, 38, 0.9); border: 1px solid var(--border);
  color: #fff; border-radius: 4px; font-size: 13px; font-weight: 700; cursor: pointer; display: grid; place-items: center;
}
.zoom-btn:hover { border-color: var(--accent-cyan); color: var(--accent-cyan); }
#mosaic-stage { transform-origin: 50% 50%; cursor: grab; width: 100%; height: 100%; display: flex; align-items: center; justify-content: center; }

/* FOOTER TELEMETRY STATUS BAR */
#telemetry-bar {
  height: 38px; background: #0f1926; border-top: 1.5px solid var(--border);
  display: flex; align-items: center; justify-content: space-around; padding: 0 14px;
  font-family: 'JetBrains Mono', monospace; font-size: 11.5px; z-index: 100;
}
.telem-cell { display: flex; align-items: center; gap: 8px; }
.telem-label { color: var(--text-muted); font-size: 10.5px; text-transform: uppercase; }
.telem-val { color: #fff; font-weight: 700; }
.telem-divider { width: 1px; height: 16px; background: var(--border); }
</style>
</head>
<body>

<!-- TOP COMMAND BAR -->
<header id="top-bar">
  <div class="brand-box">
    <span class="isro-logo isro-hdr" role="img" aria-label="ISRO"></span>
    <div>
      <div class="brand-title">NRSC UAV AGRICULTURE MONITORING</div>
      <div class="brand-subtitle">PARROT SEQUOIA · JETSON ORIN EDGE MISSION CONSOLE</div>
    </div>
  </div>
  <div class="header-center">
    <!-- Transmission Status: LIVE (Red) vs DONE (Green) -->
    <div class="status-pill status-live" id="hdr-transmission"><span class="dot-live"></span>LIVE</div>
    <!-- Processing Status: Hidden during capture transmission; shown ONLY when orthomosaic starts -->
    <div class="status-pill status-proc" id="hdr-processing" style="display: none;"><span class="proc-spin">⚙</span>PROCESSING</div>
    <div class="badge-cap" id="hdr-capture">Capture: ---</div>
  </div>
</header>

<!-- 5-PANEL MULTI-STREAM GRID -->
<main id="grid-container">
  <!-- 1. TOP-LEFT: LIVE FIELD MAP -->
  <section class="panel-card" id="panel-map">
    <div class="panel-header">
      <div class="panel-title">LIVE FIELD MAP</div>
      <div class="panel-badge" id="kml-badge">KML: Initializing...</div>
    </div>
    <div class="panel-body">
      <div id="field-map"></div>
      <div class="map-ctrl-box">
        <button class="map-action-btn" id="btn-fit-kml">Fit KML</button>
        <button class="map-action-btn" id="btn-recenter">Recenter Drone</button>
      </div>
      <div class="map-overlay" id="map-telem">LAT: --<br>LON: --<br>ALT: --<br>HEAD: --</div>
    </div>
  </section>

  <!-- 2. TOP-RIGHT: LIVE 2D RGB MOSAIC & TRUE ORTHOMOSAIC -->
  <section class="panel-card" id="panel-mosaic">
    <div class="panel-header">
      <div style="display:flex; align-items:center; gap:8px;">
        <div class="panel-title" id="mosaic-title">LIVE 2D RGB MOSAIC</div>
        <div id="mosaic-tabs" style="display:none; gap:4px;">
          <button class="mosaic-tab-btn active" id="tab-2d">2D Live</button>
          <button class="mosaic-tab-btn" id="tab-ortho">True Ortho</button>
        </div>
      </div>
      <div class="panel-badge" id="mosaic-status">Waiting for Mosaic</div>
    </div>
    <div class="panel-body" id="mosaicContainer">
      <div class="zoom-controls">
        <button class="zoom-btn" id="mosaic-zin" title="Zoom In">+</button>
        <button class="zoom-btn" id="mosaic-zout" title="Zoom Out">&minus;</button>
        <button class="zoom-btn" id="mosaic-zfit" title="Reset Fit">Fit</button>
      </div>
      <div id="mosaic-stage">
        <img id="img-mosaic" src="" alt="RGB Mosaic" style="display:none;">
        <div class="empty-state" id="mosaic-empty">
          <strong>Waiting for Stitched Mosaic...</strong><br>
          Updated live as captures arrive.
        </div>
      </div>
    </div>
  </section>

  <!-- 3. BOTTOM-LEFT: YOLOv8 SEGMENTATION -->
  <section class="panel-card" id="panel-seg">
    <div class="panel-header">
      <div class="panel-title">YOLO SEGMENTATION</div>
      <div class="panel-badge" id="seg-badge">YOLOv8-Seg</div>
    </div>
    <div class="panel-body">
      <img id="img-seg" src="" alt="YOLO Segmentation" style="display:none;">
      <div class="empty-state" id="seg-empty">
        <strong>Waiting for Segmentation Output...</strong><br>
        Processed on edge by Laptop.
      </div>
    </div>
  </section>

  <!-- 4. BOTTOM-CENTER: NDVI -->
  <section class="panel-card" id="panel-ndvi">
    <div class="panel-header">
      <div class="panel-title">NDVI</div>
      <div class="panel-badge">(NIR - RED) / (NIR + RED)</div>
    </div>
    <div class="panel-body">
      <img id="img-ndvi" src="" alt="NDVI" style="display:none;">
      <div class="empty-state" id="ndvi-empty">
        <strong>Waiting for NDVI Preview...</strong><br>
        Multi-spectral band calculation.
      </div>
    </div>
  </section>

  <!-- 5. BOTTOM-RIGHT: NDRE -->
  <section class="panel-card" id="panel-ndre">
    <div class="panel-header">
      <div class="panel-title">NDRE</div>
      <div class="panel-badge">(NIR - REG) / (NIR + REG)</div>
    </div>
    <div class="panel-body">
      <img id="img-ndre" src="" alt="NDRE" style="display:none;">
      <div class="empty-state" id="ndre-empty">
        <strong>Waiting for NDRE Preview...</strong><br>
        Parrot Sequoia RedEdge analysis.
      </div>
    </div>
  </section>
</main>

<!-- FOOTER TELEMETRY STATUS BAR -->
<footer id="telemetry-bar">
  <div class="telem-cell"><span class="telem-label">CAPTURE:</span><span class="telem-val" id="telem-cap">---</span></div>
  <div class="telem-divider"></div>
  <div class="telem-cell"><span class="telem-label">LAT:</span><span class="telem-val" id="telem-lat">--.------°</span></div>
  <div class="telem-divider"></div>
  <div class="telem-cell"><span class="telem-label">LON:</span><span class="telem-val" id="telem-lon">--.------°</span></div>
  <div class="telem-divider"></div>
  <div class="telem-cell"><span class="telem-label">ALT:</span><span class="telem-val" id="telem-alt">--.- m</span></div>
  <div class="telem-divider"></div>
  <div class="telem-cell"><span class="telem-label">HEADING:</span><span class="telem-val" id="telem-head">---°</span></div>
  <div class="telem-divider"></div>
  <div class="telem-cell"><span class="telem-label">EDGE FPS:</span><span class="telem-val" id="telem-fps">0.0</span></div>
  <div class="telem-divider"></div>
  <div class="telem-cell"><span class="telem-label">STATUS:</span><span class="telem-val" id="telem-sync">ONLINE</span></div>
  <div class="telem-divider"></div>
  <div class="telem-cell"><span class="telem-label">RAW UPLINK:</span><span class="telem-val" id="telem-raw">--</span></div>
</footer>

<script>
let currentVersion = -1;
let kmlLayerGroup = L.layerGroup();
let kmlBounds = null;
let activeMosaicView = '2d';
let cachedMosaicFiles = {};

// 1. LEAFLET SATELLITE FIELD MAP (With Deep Zoom Fallback to prevent "No map data available")
const googleSat = L.tileLayer('https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}', {
  maxZoom: 22, maxNativeZoom: 20, attribution: 'Google Satellite'
});

const esriSat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', {
  maxZoom: 22, maxNativeZoom: 18, attribution: 'Esri Satellite'
});

const osm = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
  maxZoom: 22, maxNativeZoom: 19, attribution: 'OpenStreetMap'
});

const map = L.map('field-map', {
  layers: [googleSat, kmlLayerGroup],
  attributionControl: false,
  zoomControl: false
}).setView([17.4687, 78.4471], 17);

L.control.layers({
  "Google Satellite": googleSat,
  "Esri Satellite": esriSat,
  "OpenStreetMap": osm
}, null, { position: 'topright' }).addTo(map);

L.control.zoom({ position: 'bottomright' }).addTo(map);

// Animated 4-Propeller Drone Icon
const droneIcon = L.divIcon({
  className: 'drone-marker-wrap',
  iconSize: [48, 48],
  iconAnchor: [24, 24],
  html: `
    <div class="drone-rotator" id="drone-rotor-wrap">
      <div class="drone-frame">
        <div class="drone-arm arm-diag-1"></div>
        <div class="drone-arm arm-diag-2"></div>
        <div class="drone-rotor rotor-fl"><div class="propeller-blur"></div></div>
        <div class="drone-rotor rotor-fr"><div class="propeller-blur"></div></div>
        <div class="drone-rotor rotor-bl"><div class="propeller-blur"></div></div>
        <div class="drone-rotor rotor-br"><div class="propeller-blur"></div></div>
        <div class="drone-chassis"><div class="nose-triangle"></div><div class="beacon-light"></div></div>
      </div>
    </div>
  `
});

let droneMarker = null;
const flightTrail = L.polyline([], { color: '#ffeb3b', weight: 2.8, opacity: 0.95 }).addTo(map);

document.getElementById('btn-recenter').addEventListener('click', () => {
  if (droneMarker) map.setView(droneMarker.getLatLng(), 18, { animate: true });
});

document.getElementById('btn-fit-kml').addEventListener('click', () => {
  if (kmlBounds) map.fitBounds(kmlBounds, { padding: [30, 30], animate: true });
});

// Load and Render KML Layer
async function loadKmlLayer() {
  try {
    const res = await fetch('/api/kml');
    const data = await res.json();
    kmlLayerGroup.clearLayers();

    if (data.loaded && data.geojson) {
      const geoLayer = L.geoJSON(data.geojson, {
        filter: function(feature) {
          // Strictly remove fake blue flight paths / planned grids from KML; only keep real survey boundary polygon!
          // The actual drone flight path is drawn live in yellow by flightTrail from real GPS metadata.
          if (feature.geometry && (feature.geometry.type === 'LineString' || feature.geometry.type === 'MultiLineString')) {
            return false;
          }
          if (feature.properties && (feature.properties.kind === 'flight_path' || feature.properties.name === 'Flight Track' || feature.properties.name === 'Planned Survey Grid')) {
            return false;
          }
          return true;
        },
        style: function(feature) {
          return { color: '#00e5ff', weight: 2.5, opacity: 0.95, fillColor: '#00e5ff', fillOpacity: 0.08, dashArray: '6, 4' };
        }
      });
      kmlLayerGroup.addLayer(geoLayer);
      kmlBounds = geoLayer.getBounds();
      map.fitBounds(kmlBounds, { padding: [30, 30] });

      const name = data.filename || 'Active';
      document.getElementById('kml-badge').textContent = `KML: ${name} (${data.feature_count} features)`;
    } else {
      document.getElementById('kml-badge').textContent = 'KML: None loaded';
    }
  } catch (err) {
    document.getElementById('kml-badge').textContent = 'KML: Load Error';
  }
}
loadKmlLayer();

// KML boundary loaded automatically from active KML file

// 2. PAN-ZOOM CONTROLS FOR MOSAIC STAGE
let mosaicScale = 1.0, mosaicPanX = 0, mosaicPanY = 0, isPanning = false, startX = 0, startY = 0;
const stage = document.getElementById('mosaic-stage');
function updateMosaicTransform() { stage.style.transform = `translate(${mosaicPanX}px, ${mosaicPanY}px) scale(${mosaicScale})`; }
document.getElementById('mosaic-zin').addEventListener('click', () => { mosaicScale = Math.min(mosaicScale * 1.3, 8.0); updateMosaicTransform(); });
document.getElementById('mosaic-zout').addEventListener('click', () => { mosaicScale = Math.max(mosaicScale / 1.3, 0.4); updateMosaicTransform(); });
document.getElementById('mosaic-zfit').addEventListener('click', () => { mosaicScale = 1.0; mosaicPanX = 0; mosaicPanY = 0; updateMosaicTransform(); });

const mosaicContainer = document.getElementById('mosaicContainer');
mosaicContainer.addEventListener('mousedown', (e) => {
  if (e.target.closest('.zoom-controls') || e.target.closest('.mosaic-tab-btn')) return;
  isPanning = true; startX = e.clientX - mosaicPanX; startY = e.clientY - mosaicPanY; stage.style.cursor = 'grabbing';
});
window.addEventListener('mousemove', (e) => {
  if (!isPanning) return;
  mosaicPanX = e.clientX - startX; mosaicPanY = e.clientY - startY; updateMosaicTransform();
});
window.addEventListener('mouseup', () => { isPanning = false; stage.style.cursor = 'grab'; });

// Mosaic Tab Switching
document.getElementById('tab-2d').addEventListener('click', () => {
  activeMosaicView = '2d';
  document.getElementById('tab-2d').classList.add('active');
  document.getElementById('tab-ortho').classList.remove('active');
  document.getElementById('mosaic-title').textContent = 'LIVE 2D RGB MOSAIC';
  updateImagePanel('img-mosaic', 'mosaic-empty', cachedMosaicFiles.mosaic);
});
document.getElementById('tab-ortho').addEventListener('click', () => {
  activeMosaicView = 'ortho';
  document.getElementById('tab-ortho').classList.add('active');
  document.getElementById('tab-2d').classList.remove('active');
  document.getElementById('mosaic-title').textContent = 'TRUE 3D ORTHOMOSAIC';
  updateImagePanel('img-mosaic', 'mosaic-empty', cachedMosaicFiles.ortho);
});

// 3. IMAGE UPDATE HELPER (smooth preloading, zero flicker)
const _panelState = {};
function updateImagePanel(imgId, emptyId, fileData) {
  const imgEl = document.getElementById(imgId);
  const emptyEl = document.getElementById(emptyId);
  if (!(fileData && fileData.url)) {
    if (!imgEl.getAttribute('src')) {
      imgEl.style.display = 'none';
      if (emptyEl) emptyEl.style.display = 'block';
    }
    return;
  }
  const st = _panelState[imgId] || (_panelState[imgId] = { loading: false, shownUrl: '', pendingUrl: '' });
  if (fileData.url === st.shownUrl) {
    imgEl.style.display = 'block';
    if (emptyEl) emptyEl.style.display = 'none';
    return;
  }
  st.pendingUrl = fileData.url;
  if (st.loading) return;
  function loadNext() {
    const targetUrl = st.pendingUrl;
    if (!targetUrl || targetUrl === st.shownUrl) { st.loading = false; return; }
    st.loading = true;
    const loader = new Image();
    loader.onload = () => {
      st.shownUrl = targetUrl;
      imgEl.src = targetUrl;
      imgEl.style.display = 'block';
      if (emptyEl) emptyEl.style.display = 'none';
      st.loading = false;
      if (st.pendingUrl !== st.shownUrl) loadNext();
    };
    loader.onerror = () => {
      st.loading = false;
      if (st.pendingUrl !== targetUrl) loadNext();
    };
    loader.src = targetUrl;
  }
  loadNext();
}

// 4. LIVE TELEMETRY & IMAGE POLLING (EDGE LAPTOP)
function updateRaw(s) {
  const el = document.getElementById('telem-raw'); if (!el) return;
  const r = s.raw_progress;
  if (!r) { el.textContent = 'WAITING'; el.style.color = '#829cb2'; return; }
  const pct = r.total_files ? Math.round(100 * r.files_done / r.total_files) : 0;
  el.textContent = r.done ? `DONE (${r.files_done}/${r.total_files})` : `${r.files_done}/${r.total_files} (${pct}%)`;
  el.style.color = r.done ? '#00e676' : '#ffab00';
}

async function pollState() {
  try {
    const res = await fetch('/api/state', { cache: 'no-store' });
    const s = await res.json();
    updateRaw(s);

    if (s.version !== currentVersion) {
      currentVersion = s.version;
      const isOutsideKml = (kmlBounds && s.pose && s.pose.lat != null && !kmlBounds.contains([s.pose.lat, s.pose.lon])) || s.kml_exceeded;
      const isCompleted = (!s.is_transmitting) || isOutsideKml || s.transmission_status === 'COMPLETED';
      document.getElementById('hdr-capture').textContent = `Capture: ${s.capture_id} (#${s.k})`;
      document.getElementById('telem-cap').textContent = isCompleted ? `${s.k} (DONE)` : `#${s.k} (LIVE)`;
      document.getElementById('telem-fps').textContent = `${(s.fps || 0).toFixed(1)} FPS`;
      document.getElementById('telem-sync').textContent = `${s.processing_stage || s.sftp_status}`;
      document.getElementById('telem-sync').style.color = s.stalled ? '#ff1744' : '#fff';

      const transEl = document.getElementById('hdr-transmission');
      if (s.stalled) {
        transEl.className = 'status-pill status-proc';
        transEl.innerHTML = '\u26A0 STALLED ' + (s.stall_seconds || 0) + 's';
      } else if (isCompleted) {
        transEl.className = 'status-pill status-done';
        transEl.innerHTML = '<span class="dot-done">✔</span>COMPLETED';
        if (isOutsideKml) {
          document.getElementById('telem-sync').textContent = 'COMPLETED (KML Limit Exceeded)';
        }
      } else {
        transEl.className = 'status-pill status-live';
        transEl.innerHTML = '<span class="dot-live"></span>LIVE';
      }

      // PROCESSING STATUS PILL:
      // STRICT REQUIREMENT: Only displayed when all capture transmissions are done AND
      // orthorectification + orthomosaic rendering is active or finished!
      const procEl = document.getElementById('hdr-processing');
      if (s.is_transmitting) {
        // HIDDEN during live capture transmission phase!
        procEl.style.display = 'none';
      } else {
        // Transmissions complete: show orthomosaic processing state
        if (s.orthomosaic_done) {
          procEl.style.display = 'inline-flex';
          procEl.className = 'status-pill status-done';
          procEl.innerHTML = '<span class="dot-done">✔</span>PROCESSED';
        } else if (s.is_processing || s.orthomosaic_running) {
          procEl.style.display = 'inline-flex';
          procEl.className = 'status-pill status-proc';
          procEl.innerHTML = '<span class="proc-spin">⚙</span>ORTHOMOSAICING';
        } else {
          procEl.style.display = 'none';
        }
      }

      const f = s.files || {};
      cachedMosaicFiles = f;
      if (activeMosaicView === '2d') {
        updateImagePanel('img-mosaic', 'mosaic-empty', f.mosaic);
      } else {
        updateImagePanel('img-mosaic', 'mosaic-empty', f.ortho);
      }

      updateImagePanel('img-seg', 'seg-empty', f.segmentation);
      updateImagePanel('img-ndvi', 'ndvi-empty', f.ndvi);
      updateImagePanel('img-ndre', 'ndre-empty', f.ndre);

      if (f.ortho && f.ortho.url) {
        document.getElementById('mosaic-tabs').style.display = 'flex';
        if (activeMosaicView === '2d' && !window.autoSwitchedToOrtho) {
          window.autoSwitchedToOrtho = true;
          document.getElementById('tab-ortho').click();
        }
      }

      if (f.mosaic) {
        document.getElementById('mosaic-status').textContent = `${f.mosaic.name}`;
      }

      if (activeMosaicView === 'ortho') {
        const incr = s.ortho_total > 0 && (s.ortho_stage || '').startsWith('4/5');
        document.getElementById('mosaic-status').textContent = s.orthomosaic_done ? 'Final orthomosaic'
          : (incr ? `Incremental ortho ${s.ortho_k}/${s.ortho_total}` : (s.ortho_stage || 'Orthomosaic'));
      }

      if (s.pose && s.pose.lat != null) {
        const lat = s.pose.lat, lon = s.pose.lon, alt = s.pose.alt || 0, head = s.pose.head || 0;
        document.getElementById('telem-lat').textContent = `${lat.toFixed(6)}° N`;
        document.getElementById('telem-lon').textContent = `${lon.toFixed(6)}° E`;
        document.getElementById('telem-alt').textContent = `${alt.toFixed(1)} m`;
        document.getElementById('telem-head').textContent = `${Math.round(head)}°`;
        document.getElementById('map-telem').innerHTML = `LAT: ${lat.toFixed(6)}°<br>LON: ${lon.toFixed(6)}°<br>ALT: ${alt.toFixed(1)} m<br>HEAD: ${Math.round(head)}°`;

        const pt = [lat, lon];
        if (!droneMarker) {
          droneMarker = L.marker(pt, { icon: droneIcon }).addTo(map);
          if (!kmlBounds) map.setView(pt, 18);
        } else {
          droneMarker.setLatLng(pt);
        }
        const rWrap = document.getElementById('drone-rotor-wrap');
        if (rWrap) rWrap.style.transform = `rotate(${head}deg)`;

        if (s.flight_track && s.flight_track.length > 0) {
          flightTrail.setLatLngs(s.flight_track.map(p => [p.lat, p.lon]));
        } else {
          flightTrail.addLatLng(pt);
        }
      }
    }
  } catch (err) {}
  setTimeout(pollState, 400);
}
pollState();
</script>
</body>
</html>"""



def start_laptop_web_server(hub: LaptopDashboardHub, port: int = DASHBOARD_PORT):
    from flask import Flask, Response, jsonify, request
    f_app = Flask("Laptop_Dashboard")

    @f_app.route("/")
    def index():
        return Response(DASHBOARD_HTML, mimetype="text/html")

    @f_app.route("/api/state")
    def state():
        with hub.lock:
            st = hub.state_dict()
            v = hub.version
            has_ortho = bool(hub.frames.get("ortho"))
        st["capture_id"] = f"Cap #{hub.k}" if hub.capture_id == "---" else hub.capture_id
        rp = read_json_quiet(RAW_PROGRESS_FILE)
        st["raw_progress"] = rp if rp and rp.get("session") == hub.session_timestamp else None
        st["queue_size"] = hub.queue_size
        st["sftp_status"] = f"SFTP QUEUE: {hub.queue_size} REMAINING" if hub.queue_size > 0 else "SFTP SYNCED"
        st["last_sync_time"] = datetime.now().strftime("%H:%M:%S")
        st["files"] = {
            "mosaic": {"name": hub.mosaic_label or "live_mosaic.jpg", "url": f"/frame/rgb?v={v}"},
            "ortho": {"name": "orthomosaic_preview.jpg", "url": f"/frame/ortho?v={v}"} if has_ortho else None,
            "segmentation": {"name": "segmentation.jpg", "url": f"/frame/seg?v={v}"},
            "ndvi": {"name": "ndvi_gray.jpg", "url": f"/frame/ndvi?v={v}"},
            "ndre": {"name": "ndre_gray.jpg", "url": f"/frame/ndre?v={v}"},
        }
        return jsonify(st)

    @f_app.route("/api/kml", methods=["GET", "POST"])
    def api_kml():
        global CURRENT_ACTIVE_KML
        if request.method == "POST":
            file = request.files.get("file")
            if not file or not file.filename:
                return jsonify({"success": False, "error": "No file uploaded"}), 400
            from werkzeug.utils import secure_filename
            safe = secure_filename(file.filename)
            if not safe or Path(safe).suffix.lower() not in ALLOWED_KML_EXTENSIONS:
                return jsonify({"success": False, "error": "Only .kml or .kmz files are accepted"}), 400
            save_path = STAGE_ROOT_DIR / safe
            file.save(str(save_path))
            try:
                parsed = parse_kml_data(save_path.read_bytes(), safe)
                CURRENT_ACTIVE_KML = parsed
                return jsonify({"success": True, "kml": parsed})
            except Exception as e:
                return jsonify({"success": False, "error": str(e)}), 400
        return jsonify(load_active_kml())

    @f_app.route("/frame/<name>")
    def frame_route(name):
        with hub.lock:
            data = hub.frames.get(name, b"")
        return Response(data, mimetype="image/jpeg", headers={"Cache-Control": "no-cache"})

    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    threading.Thread(target=lambda: f_app.run(host="0.0.0.0", port=port, debug=False, threaded=True),
                     daemon=True).start()


def start_cloudflare_tunnel(port: int = DASHBOARD_PORT) -> Optional[str]:
    exe = shutil.which("cloudflared") or shutil.which("cloudflared.exe")
    if not exe:
        candidates = [
            Path(r"C:\Sequoia_SFTP_Uploader\cloudflared.exe"),
            Path(__file__).resolve().parent / "cloudflared.exe",
            Path.home() / ".cloudflared" / "cloudflared.exe",
        ]
        exe = next((str(c) for c in candidates if c.is_file()), None)

    if not exe:
        print("[CLOUDFLARE] cloudflared binary not found. Running local web server.")
        return None

    try:
        cmd = [exe, "tunnel", "--url", f"http://127.0.0.1:{port}"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        tunnel_url = None
        start_time = time.time()
        for line in proc.stdout:
            match = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
            if match:
                tunnel_url = match.group(0)
                break
            if time.time() - start_time > 15:
                break
        return tunnel_url
    except Exception as e:
        print(f"[CLOUDFLARE] Error launching tunnel: {e}")
        return None



def get_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sk:
            sk.connect(("10.255.255.255", 1))
            return sk.getsockname()[0]
    except Exception:
        return "127.0.0.1"



def find_latest_local_session(out_root: Path) -> Optional[Path]:
    pointer = out_root / "latest_session.txt"
    if pointer.is_file():
        try:
            pointed = Path(pointer.read_text(encoding="utf-8").strip())
            if pointed.is_dir():
                return pointed
        except OSError:
            pass
    if not out_root.is_dir():
        return None
    dirs = [p for p in out_root.iterdir() if p.is_dir() and not p.name.startswith("_")]
    if not dirs:
        return None
    def _ts_key(p: Path):
        try:
            return datetime.strptime(p.name, "%d-%m-%y_%H-%M-%S")
        except ValueError:
            return datetime.fromtimestamp(p.stat().st_mtime)
    dirs.sort(key=_ts_key, reverse=True)
    return dirs[0]


def main():
    ap = argparse.ArgumentParser(description="Script 4: 5-panel dashboard + Cloudflare tunnel viewer")
    ap.add_argument("--out-root", default=str(LOCAL_PROCESSED_ROOT), help="root folder containing timestamped processed sessions")
    ap.add_argument("--session", default="", help="specific session timestamp folder name (default: newest)")
    ap.add_argument("--kml", default="", help="KML file name inside weights&kml folder")
    ap.add_argument("--port", type=int, default=DASHBOARD_PORT)
    ap.add_argument("--no-tunnel", action="store_true")
    args, _ = ap.parse_known_args()

    kml_file_path, active_kml = query_and_resolve_kml(args.kml)
    out_root = Path(args.out_root)
    session_dir = (out_root / args.session) if args.session else find_latest_local_session(out_root)

    def _newest_in_subdir(sub_name: str) -> Optional[Path]:
        sub_dir = session_dir / sub_name if session_dir else None
        if not sub_dir or not sub_dir.is_dir():
            return None
        imgs = [p for p in sub_dir.iterdir() if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        if not imgs:
            return None
        imgs.sort(key=lambda p: (p.stat().st_mtime_ns, natural_key(p.name)))
        return imgs[-1]

    STALL_AFTER_S = float(os.environ.get("DASH_STALL_SECONDS", "180"))

    def _jpeg_complete(b: bytes) -> bool:
        """A JPEG is only usable if it ends with the EOI marker (Script 1 writes in place,
        so a read can land on a half-written file)."""
        return len(b) > 1000 and b[:2] == b"\xff\xd8" and b.rstrip(b"\x00")[-2:] == b"\xff\xd9"

    def _num(v, default=0.0):
        try:
            f = float(v)
            return f if math.isfinite(f) else default
        except (TypeError, ValueError):
            return default

    def _clean_pose(p):
        """NaN is not valid JSON: one NaN GPS value makes res.json() fail in the browser on
        EVERY poll afterwards, which freezes the whole page."""
        if not isinstance(p, dict):
            return None
        out = {}
        for k_ in ("lat", "lon", "alt", "head"):
            v = p.get(k_)
            out[k_] = (float(v) if v is not None and math.isfinite(_num(v, float("nan"))) else None)
        return out

    lat_stats = {
        "t_run_start": time.perf_counter(),
        "t_first_cap": None,
        "t_last_cap": None,
        "last_k": 0,
        "last_cap_t": None,
        "sync_ms": [],
        "inter_cap_s": [],
        "script1_proc_s": 0.0,
        "session_name": "---",
        "reported": False,
    }
    lat_lock = threading.Lock()

    def print_latency_report(force: bool = False):
        with lat_lock:
            if lat_stats["reported"] and not force:
                return
            if lat_stats["last_k"] <= 0 and not force:
                return
            lat_stats["reported"] = True
            sess = lat_stats["session_name"]
            caps = lat_stats["last_k"]
            s1_s = lat_stats["script1_proc_s"]
            sync_ms = list(lat_stats["sync_ms"])
            inter_s = list(lat_stats["inter_cap_s"])
            wall_total = time.perf_counter() - lat_stats["t_run_start"]
            stream_span = (
                (lat_stats["t_last_cap"] - lat_stats["t_first_cap"])
                if (lat_stats["t_first_cap"] is not None and lat_stats["t_last_cap"] is not None)
                else 0.0
            )
        print("\n" + "=" * 80)
        print(f" [LATENCY - SCRIPT 4 LOCAL DASHBOARD] Session: {sess}")
        print(f"   Captures Displayed   : {caps}")
        print(f"   Stream Span (1st->N) : {stream_span:.2f}s | Viewer Wall Time: {wall_total:.2f}s")
        if s1_s > 0:
            print(f"   Script 1 Compute     : {s1_s:.2f}s")
        if sync_ms:
            avg_m = sum(sync_ms) / len(sync_ms)
            print(f"   Panel Sync/Read Time : Avg {avg_m:.1f} ms | Min {min(sync_ms):.1f} ms | Max {max(sync_ms):.1f} ms ({len(sync_ms)} updates)")
        if inter_s:
            avg_i = sum(inter_s) / len(inter_s)
            print(f"   Capture Interval     : Avg {avg_i:.2f}s | Min {min(inter_s):.2f}s | Max {max(inter_s):.2f}s")
        print("=" * 80 + "\n")

    def sync_from_local_session():
        nonlocal session_dir
        last_sig = None
        last_change = time.time()
        last_good: Dict[str, bytes] = {}
        while True:
            try:
                cur_dir = (out_root / args.session) if args.session else find_latest_local_session(out_root)
                if not (cur_dir and cur_dir.is_dir()):
                    time.sleep(0.5)
                    continue
                session_dir = cur_dir
                t_sync0 = time.perf_counter()
                st_data = read_json_quiet(session_dir / "live_state.json")
                if st_data is None:                       # half-written file: try again, keep what we show
                    time.sleep(0.15)
                    continue
                err_data = read_json_quiet(session_dir / "script1_error.json") or {}
                finished = bool(st_data.get("script1_finished")) or (session_dir / "PROCESSING_DONE").is_file()

                def _newest(sub):
                    try:
                        return _newest_in_subdir(sub)
                    except OSError:
                        return None

                def _read_best(alias: str, fallback: Optional[Path], key: str) -> bytes:
                    cands = []
                    for c in (session_dir / alias, fallback):
                        try:
                            if c and c.is_file():
                                cands.append((c.stat().st_mtime_ns, c))
                        except OSError:
                            pass
                    for _, c in sorted(cands, key=lambda x: x[0], reverse=True):
                        try:
                            data = c.read_bytes()
                        except OSError:
                            continue
                        if _jpeg_complete(data):
                            last_good[key] = data
                            return data
                    return last_good.get(key, b"")

                b_rgb = _read_best("_latest_rgb.jpg", _newest(REMOTE_PROCESSED_SUBFOLDERS["mosaic"]), "rgb")
                b_seg = _read_best("_latest_seg.jpg", _newest(REMOTE_PROCESSED_SUBFOLDERS["segmentation"]), "seg")
                b_ndvi = _read_best("_latest_ndvi.jpg", _newest(REMOTE_PROCESSED_SUBFOLDERS["ndvi"]), "ndvi")
                b_ndre = _read_best("_latest_ndre.jpg", _newest(REMOTE_PROCESSED_SUBFOLDERS["ndre"]), "ndre")
                b_ortho = _read_best("_latest_ortho.jpg", _newest(REMOTE_PROCESSED_SUBFOLDERS["orthomosaic"]), "ortho")

                sig = (str(session_dir), st_data.get("k"), st_data.get("capture_id"), st_data.get("processing_stage"),
                       st_data.get("updated"), st_data.get("is_transmitting"), st_data.get("orthomosaic_done"),
                       len(b_rgb), len(b_seg), len(b_ndvi), len(b_ndre), len(b_ortho), err_data.get("time"))
                now = time.time()
                if sig != last_sig:
                    last_change = now

                active = bool(st_data.get("is_transmitting") or st_data.get("is_processing"))
                stall_s = (now - last_change) if (active and not finished) else 0.0
                stalled = stall_s >= STALL_AFTER_S or bool(err_data.get("fatal"))
                stall_flag_changed = stalled != laptop_hub.stalled

                if sig != last_sig or stall_flag_changed:
                    last_sig = sig
                    with laptop_hub.lock:
                        laptop_hub.session_timestamp = session_dir.name
                        laptop_hub.k = int(_num(st_data.get("k", laptop_hub.k)))
                        laptop_hub.total = int(_num(st_data.get("total", laptop_hub.total)))
                        if "capture_id" in st_data:
                            laptop_hub.capture_id = str(st_data.get("capture_id", "---"))
                        pose = _clean_pose(st_data.get("pose"))
                        if pose:
                            laptop_hub.pose = pose
                        if isinstance(st_data.get("flight_track"), list):
                            laptop_hub.flight_track = [q for q in st_data["flight_track"][-300:]
                                                       if isinstance(q, dict) and math.isfinite(_num(q.get("lat"), float("nan")))
                                                       and math.isfinite(_num(q.get("lon"), float("nan")))]
                        laptop_hub.fps = _num(st_data.get("fps", 0.0))
                        laptop_hub.is_transmitting = bool(st_data.get("is_transmitting", True))
                        laptop_hub.is_processing = bool(st_data.get("is_processing", False))
                        laptop_hub.orthomosaic_done = bool(st_data.get("orthomosaic_done", False))
                        laptop_hub.transmission_status = str(st_data.get("transmission_status", "LIVE"))
                        stage = str(st_data.get("processing_stage", session_dir.name))
                        laptop_hub.stalled = stalled
                        laptop_hub.stall_seconds = stall_s
                        laptop_hub.script1_error = str(err_data.get("message", ""))[:200]
                        if "multispectral_available" in st_data:
                            laptop_hub.multispectral_available = bool(st_data["multispectral_available"])
                        if stalled:
                            why = laptop_hub.script1_error or "no new output from Script 1"
                            stage = f"PROCESSOR STALLED at capture {laptop_hub.k} - {why}"
                        laptop_hub.processing_stage = stage
                        for key, b in (("rgb", b_rgb), ("seg", b_seg), ("ndvi", b_ndvi), ("ndre", b_ndre), ("ortho", b_ortho)):
                            if b:
                                laptop_hub.frames[key] = b
                        laptop_hub.version += 1

                    sync_dt_ms = (time.perf_counter() - t_sync0) * 1000.0
                    t_now_perf = time.perf_counter()
                    cur_k = int(_num(st_data.get("k", 0)))
                    with lat_lock:
                        lat_stats["session_name"] = session_dir.name
                        lat_stats["sync_ms"].append(sync_dt_ms)
                        lat_stats["script1_proc_s"] = _num(st_data.get("total_proc_seconds", lat_stats["script1_proc_s"]))
                        if cur_k > lat_stats["last_k"]:
                            if lat_stats["t_first_cap"] is None:
                                lat_stats["t_first_cap"] = t_now_perf
                            if lat_stats["last_cap_t"] is not None:
                                lat_stats["inter_cap_s"].append(t_now_perf - lat_stats["last_cap_t"])
                            lat_stats["last_cap_t"] = t_now_perf
                            lat_stats["t_last_cap"] = t_now_perf
                            lat_stats["last_k"] = cur_k
                    if finished:
                        print_latency_report(force=False)
                elif stalled:
                    with laptop_hub.lock:                  # keep the "stalled for N s" counter ticking
                        laptop_hub.stall_seconds = stall_s
            except Exception as e:                         # NEVER let the sync thread die silently
                print(f"[DASH-SYNC] recovered from {e.__class__.__name__}: {e}")
            time.sleep(0.25)

    threading.Thread(target=sync_from_local_session, daemon=True, name="Local-Dashboard-Sync").start()
    start_laptop_web_server(laptop_hub, port=args.port)
    cf_url = None if args.no_tunnel else start_cloudflare_tunnel(port=args.port)

    print("\n" + "=" * 80)
    print("  SCRIPT 4: 5-PANEL DASHBOARD & CLOUDFLARE VIEWER")
    print("=" * 80)
    print(f"Watching Local Dir : {session_dir or out_root}")
    print(f"KML Geofence       : {kml_file_path.name}")
    print(f"Local URL          : http://localhost:{args.port}")
    print(f"LAN URL            : http://{get_lan_ip()}:{args.port}")
    if cf_url:
        print(f"Cloudflare URL     : {cf_url}")
    print("=" * 80 + "\n")

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nDashboard closed.")
    finally:
        print_latency_report(force=False)
        shutil.rmtree(STAGE_ROOT_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
