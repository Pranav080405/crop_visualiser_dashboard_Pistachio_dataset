r"""
================================================================================
SCRIPT 2 (NRSC LOCAL NETWORK - GROUND STATION DASHBOARD: SFTP RECEIVER)
================================================================================
Runs on your local NRSC network PC/server (http://<server-ip>:5001/ or http://localhost:5001/).

KEY FIXES:
  1. SESSION LOCKING:
     Discovers and permanently locks onto the newest active session folder.
     NEVER switches to other or random folders.
  2. ISOLATED SESSION CACHE:
     Downloads exclusively into a dedicated subfolder (pc_downloaded_outputs/<session>/)
     preventing any mixing of images from past runs.
  3. TANDEM PACING WITH SCRIPT 1:
     - Catches up rapidly on existing captures (e.g., 1 -> 17).
     - Once caught up, pauses and waits for fresh image uploads from Script 1
       (takes 1-2 min per image).
     - Displays newly arrived images in tandem at the exact same pace.
  4. DRONE COURSE STABILITY:
     Extracts real coordinates per capture from capture_poses.json / live_state.json.
     Includes jump-guard to keep the flight trail steady.
================================================================================
"""

import io
import os
import argparse
import re
import sys
import stat
import time
import math
import json
import socket
import logging
import getpass
import zipfile
import threading
import posixpath
import xml.etree.ElementTree as ET
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
from urllib.parse import quote

import paramiko
from flask import Flask, Response, jsonify, send_from_directory, request
from werkzeug.utils import secure_filename

# ==============================================================================
# 1. CONFIGURATION & DIRECTORIES
# ==============================================================================
IS_WINDOWS = os.name == "nt"
SFTP_HOST = os.environ.get("NRSC_SFTP_HOST", "ftp5.nrsc.gov.in")
SFTP_PORT = int(os.environ.get("NRSC_SFTP_PORT", "22"))
SFTP_USERNAME = "hrdpg_nrsc"
SFTP_PASSWORD = os.environ.get("NRSC_SFTP_PASSWORD", "")

REMOTE_PARENT = "Transmit_complete_data"
SFTP_DATASET_FOLDER = os.environ.get("NRSC_DATASET_FOLDER", "Parrot Sequioa_NRSC")

REMOTE_SUBFOLDERS = {
    "segmentation": "segmentation_output",
    "ndvi":         "ndvi_output",
    "ndre":         "ndre_output",
    "mosaic":       "mosaic_output",
    "orthomosaic":  "orthomosaic_output",
}

SYNC_POLL_INTERVAL_S = 2.0
CATCHUP_STEP_INTERVAL_S = float(os.environ.get("NRSC_STEP_INTERVAL", "1.5"))
CONNECT_TIMEOUT = 25
RECONNECT_SECONDS = 8
SFTP_IO_TIMEOUT = 30

DOWNLOAD_EXTS = (".jpg", ".jpeg", ".png")


def resolve_writable_dir(preferred: Path, fallback: Path) -> Path:
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        return preferred
    except (PermissionError, OSError):
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


_default_cache = Path(__file__).resolve().parent / "pc_downloaded_outputs"
LOCAL_CACHE_DIR = resolve_writable_dir(
    Path(os.environ.get("NRSC_CACHE_DIR", str(_default_cache))),
    _default_cache
)


def resolve_kml_dir() -> Path:
    script_dir = Path(__file__).resolve().parent
    cwd = Path.cwd()
    candidates = [
        cwd / "weights&kml",
        script_dir / "weights&kml",
        cwd / "NRSC_Live_Agri_Pipeline" / "dashboard" / "kml",
        script_dir / "NRSC_Live_Agri_Pipeline" / "dashboard" / "kml",
        cwd / "dashboard" / "kml",
        cwd / "kml",
        script_dir / "kml",
    ]
    for c in candidates:
        if c.is_dir():
            return c.resolve()
    fallback = cwd / "kml"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback.resolve()


KML_DIR = resolve_kml_dir()
ALLOWED_KML_EXTENSIONS = {".kml", ".kmz"}
KML_FILE_PATH: Optional[str] = os.environ.get("NRSC_KML_FILE", None)

DASHBOARD_HOST = "0.0.0.0"
DASHBOARD_PORT = int(os.environ.get("NRSC_DASHBOARD_PORT", "5001"))

logger = logging.getLogger("NRSC_PC_SERVER")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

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


# ==============================================================================
# 2. KML / KMZ PARSER & FLIGHT PATH
# ==============================================================================
def natural_key(s: str) -> List[Any]:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].split(":")[-1]


def parse_coordinate_text(value: Optional[str]) -> List[List[float]]:
    points: List[List[float]] = []
    for token in (value or "").replace("\n", " ").replace("\t", " ").split():
        parts = token.split(",")
        if len(parts) >= 2:
            try:
                lon, lat = float(parts[0]), float(parts[1])
                alt = float(parts[2]) if len(parts) > 2 and parts[2] else 549.0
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
                raise ValueError("No .kml file found in KMZ archive.")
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

    waypoints: List[List[float]] = []
    if flight_paths:
        for fp in flight_paths:
            waypoints.extend(fp)

    return {
        "loaded": len(features) > 0,
        "filename": filename,
        "feature_count": len(features),
        "waypoints": waypoints,
        "geojson": {"type": "FeatureCollection", "features": features}
    }


def calculate_bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    dlon = math.radians(lon2 - lon1)
    lat1_r, lat2_r = math.radians(lat1), math.radians(lat2)
    y = math.sin(dlon) * math.cos(lat2_r)
    x = math.cos(lat1_r) * math.sin(lat2_r) - math.sin(lat1_r) * math.cos(lat2_r) * math.cos(dlon)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def load_active_kml(explicit_path: Optional[str] = None) -> Dict[str, Any]:
    global KML_DIR, KML_FILE_PATH
    KML_DIR = resolve_kml_dir()

    if explicit_path and Path(explicit_path).is_file():
        try:
            return parse_kml_data(Path(explicit_path).read_bytes(), Path(explicit_path).name)
        except Exception:
            pass

    if KML_DIR.is_dir():
        candidates = [p for p in KML_DIR.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED_KML_EXTENSIONS]
        if candidates:
            preferred = next((p for p in candidates if "asdma" in p.name.lower() or "field" in p.name.lower()), None)
            target = preferred or max(candidates, key=lambda p: p.stat().st_mtime)
            try:
                return parse_kml_data(target.read_bytes(), target.name)
            except Exception:
                pass

    fallback_file = KML_DIR / "sample_farm_field.kml"
    fallback_file.write_text(DEFAULT_KML_CONTENT, encoding="utf-8")
    return parse_kml_data(fallback_file.read_bytes(), fallback_file.name)


# ==============================================================================
# 3. STATE HUB
# ==============================================================================
class ServerStateHub:
    def __init__(self):
        self.lock = threading.Lock()
        self.version = 0
        self.seq_tick = 0
        self.latest_files: Dict[str, Optional[Path]] = {
            "segmentation": None, "ndvi": None, "ndre": None, "mosaic": None, "orthomosaic": None
        }
        self.capture_id = "---"
        self.k = 0
        self.total = 0
        self.fps = 0.0
        self.e2e_ms = 0.0
        self.pose: Optional[Dict[str, float]] = None
        self.flight_track: List[Dict[str, float]] = []

        self.is_transmitting = True
        self.transmission_status = "LIVE"
        self.processing_stage = "CONNECTING TO SFTP..."
        self.orthomosaic_done = False
        self.sftp_status = "IDLE"
        self.last_sync_time = "Never"
        self.active_session_dir = "Pending Discovery"
        self.downloaded_count = 0
        self.kml_meta: Dict[str, Any] = {}
        self.pipeline_state = "IDLE"

        self.is_waiting_for_next = False
        self.next_expected_capture = 1
        self.script1_completed = False
        self.session_cache_dir: Optional[Path] = None
        self.is_multispectral: Optional[bool] = None  # None = unknown, True/False after first folder scan

    def set_session_cache_dir(self, cache_dir: Path):
        with self.lock:
            self.session_cache_dir = cache_dir

    def set_step_frame(self, step_idx: int, total_steps: int, cap_id: str,
                       frames_map: Dict[str, Optional[Path]],
                       pose: Optional[Dict[str, float]] = None,
                       finished_all: bool = False,
                       waiting_for_next: bool = False):
        with self.lock:
            self.seq_tick += 1
            self.k = step_idx
            self.total = 0
            self.capture_id = cap_id
            for cat in ("segmentation", "ndvi", "ndre", "mosaic", "orthomosaic"):
                if cat in frames_map and frames_map[cat] is not None:
                    self.latest_files[cat] = frames_map[cat]

            if pose and pose.get("lat") is not None and pose.get("lon") is not None:
                self.pose = pose
                if not self.flight_track:
                    self.flight_track.append({"lat": pose["lat"], "lon": pose["lon"]})
                else:
                    last = self.flight_track[-1]
                    if abs(last["lat"] - pose["lat"]) > 1e-7 or abs(last["lon"] - pose["lon"]) > 1e-7:
                        self.flight_track.append({"lat": pose["lat"], "lon": pose["lon"]})
                        if len(self.flight_track) > 600:
                            self.flight_track.pop(0)

            self.is_waiting_for_next = waiting_for_next
            self.next_expected_capture = step_idx + 1

            if finished_all:
                self.processing_stage = f"SORTIE COMPLETED ({step_idx} CAPTURES)"
                self.transmission_status = "COMPLETED"
                self.is_transmitting = False
                self.is_waiting_for_next = False
            elif waiting_for_next:
                self.processing_stage = f"IN TANDEM · WAITING FOR CAPTURE #{step_idx + 1} FROM SCRIPT 1"
                self.transmission_status = "LIVE"
                self.is_transmitting = True
            else:
                self.processing_stage = f"STREAMING CAPTURE #{step_idx}"
                self.transmission_status = "LIVE"
                self.is_transmitting = True

            self.version += 1

    def set_waiting_state(self, expected_cap: int):
        with self.lock:
            self.is_waiting_for_next = True
            self.next_expected_capture = expected_cap
            self.processing_stage = f"IN TANDEM · WAITING FOR CAPTURE {expected_cap} FROM SCRIPT 1"
            self.sftp_status = f"IN SYNC WITH SCRIPT 1 · WAITING FOR CAPTURE {expected_cap}..."
            self.version += 1

    def set_sftp_status(self, status: str):
        with self.lock:
            self.sftp_status = status
            self.last_sync_time = datetime.now().strftime("%H:%M:%S")
            self.version += 1

    def set_pipeline_state(self, state: str, status: str = ""):
        with self.lock:
            self.pipeline_state = state
            if status:
                self.sftp_status = status
            if state == "COMPLETED":
                self.transmission_status = "COMPLETED"
                self.is_transmitting = False
                self.is_waiting_for_next = False
            self.version += 1

    def get_snapshot(self) -> Dict[str, Any]:
        with self.lock:
            files_meta = {}
            for cat, path in self.latest_files.items():
                meta = None
                if path and path.exists():
                    try:
                        st = path.stat()
                        meta = {
                            "name": path.name,
                            "url": f"/files/{cat}/{quote(path.name)}?v={st.st_mtime_ns}_{self.seq_tick}",
                            "mtime": st.st_mtime_ns,
                            "size_kb": round(st.st_size / 1024.0, 1),
                        }
                    except OSError:
                        meta = None
                files_meta[cat] = meta
            files_meta["ortho"] = files_meta.get("orthomosaic")

            return {
                "version": self.version,
                "capture_id": self.capture_id,
                "k": self.k,
                "total": self.total,
                "pose": self.pose,
                "flight_track": self.flight_track,
                "fps": round(self.fps, 1),
                "e2e_ms": round(self.e2e_ms, 1),
                "is_transmitting": self.is_transmitting,
                "is_waiting_for_next": self.is_waiting_for_next,
                "next_expected_capture": self.next_expected_capture,
                "transmission_status": self.transmission_status,
                "processing_stage": self.processing_stage,
                "orthomosaic_done": self.orthomosaic_done,
                "pipeline_state": self.pipeline_state,
                "sftp_status": self.sftp_status,
                "last_sync_time": self.last_sync_time,
                "active_session": self.active_session_dir,
                "downloaded_count": self.downloaded_count,
                "kml_filename": self.kml_meta.get("filename"),
                "kml_loaded": self.kml_meta.get("loaded", False),
                "is_multispectral": self.is_multispectral,
                "files": files_meta,
            }


hub = ServerStateHub()
hub.kml_meta = load_active_kml()


# ==============================================================================
# 4. SFTP CONNECTOR & PERMANENT SESSION LOCK
# ==============================================================================
def connect_sftp(password: str) -> Tuple[paramiko.SSHClient, paramiko.SFTPClient]:
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(
        hostname=SFTP_HOST, port=SFTP_PORT, username=SFTP_USERNAME, password=password,
        timeout=CONNECT_TIMEOUT, banner_timeout=CONNECT_TIMEOUT, auth_timeout=CONNECT_TIMEOUT,
        look_for_keys=False, allow_agent=False
    )
    transport = ssh.get_transport()
    if transport is not None:
        transport.set_keepalive(20)
    sftp = ssh.open_sftp()
    sftp.get_channel().settimeout(SFTP_IO_TIMEOUT)
    return ssh, sftp


def resolve_remote_base(sftp: paramiko.SFTPClient) -> str:
    candidates = ["/upload/Transmit_complete_data", "Transmit_complete_data", "/Transmit_complete_data"]
    parent = "/upload/Transmit_complete_data"
    for c in candidates:
        try:
            sftp.stat(c)
            parent = c
            break
        except Exception:
            continue
    return parent


def _session_has_images(sftp: paramiko.SFTPClient, session_path: str) -> bool:
    for sub in ("mosaic_output", "segmentation_output"):
        try:
            for e in sftp.listdir_attr(posixpath.join(session_path, sub)):
                if not e.filename.startswith(".") and e.filename.lower().endswith(DOWNLOAD_EXTS):
                    return True
        except Exception:
            continue
    return False


def discover_active_processed_session(sftp: paramiko.SFTPClient, remote_base: str) -> Tuple[Optional[str], bool]:
    """Finds the newest session directory on SFTP that has images (or newest empty one if none have images yet)."""
    proc_root = posixpath.join(remote_base, "processed")
    candidate_roots = [
        proc_root,
        posixpath.join(remote_base, SFTP_DATASET_FOLDER, "processed") if SFTP_DATASET_FOLDER else "",
    ]

    all_sessions: List[Tuple[datetime, float, str]] = []

    for root in candidate_roots:
        if not root:
            continue
        try:
            entries = sftp.listdir_attr(root)
            for e in entries:
                if stat.S_ISDIR(e.st_mode) and not e.filename.startswith("."):
                    try:
                        started = datetime.strptime(e.filename, "%d-%m-%y_%H-%M-%S")
                    except ValueError:
                        started = datetime.min
                    all_sessions.append((started, e.st_mtime or 0, posixpath.join(root, e.filename)))
        except (FileNotFoundError, PermissionError):
            continue

    if not all_sessions:
        return None, False

    # Sort descending: newest session first, prefer one that already has images
    all_sessions.sort(key=lambda t: (t[0], t[1]), reverse=True)
    for _, _, cand in all_sessions:
        if _session_has_images(sftp, cand):
            logger.info(f"[SESSION LOCK] Permanently locked onto active session folder: {cand}")
            return cand, True

    # None have images yet — return newest without locking yet
    return all_sessions[0][2], False


def _is_connected(ssh_client: Optional[paramiko.SSHClient]) -> bool:
    try:
        transport = ssh_client.get_transport() if ssh_client is not None else None
        return bool(transport and transport.is_active())
    except Exception:
        return False


def _close_quietly(*clients) -> None:
    for c in clients:
        if c is not None:
            try:
                c.close()
            except Exception:
                pass


def _extract_cap_key(filename: str) -> str:
    stem = Path(filename).stem
    cleaned = re.sub(r"_(SEG|SEGMENTATION|NDVI|NDRE|MOSAIC|ORTHO|PREVIEW)$", "", stem, flags=re.IGNORECASE)
    return cleaned.lower()


def _build_sequential_captures(session_cache_dir: Path) -> List[Tuple[str, Dict[str, Optional[Path]]]]:
    """Builds list of captures strictly from this session's isolated directory."""
    groups: Dict[str, Dict[str, Optional[Path]]] = {}
    order_keys: Dict[str, List[Any]] = {}

    subdirs = {cat: session_cache_dir / REMOTE_SUBFOLDERS[cat] for cat in REMOTE_SUBFOLDERS}

    for cat in ("segmentation", "ndvi", "ndre", "mosaic"):
        sub_dir = subdirs[cat]
        if not sub_dir.exists():
            continue
        imgs = sorted(
            [p for p in sub_dir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")],
            key=lambda p: natural_key(p.name)
        )
        for idx_i, p in enumerate(imgs, 1):
            ck = _extract_cap_key(p.name) or f"cap_{idx_i:04d}"
            if ck not in groups:
                groups[ck] = {"segmentation": None, "ndvi": None, "ndre": None, "mosaic": None}
                order_keys[ck] = natural_key(ck)
            groups[ck][cat] = p

    ortho_dir = subdirs["orthomosaic"]
    ortho_imgs = [p for p in ortho_dir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")] if ortho_dir.exists() else []
    ortho_preview = next((p for p in ortho_imgs if "preview" in p.name.lower()), None)
    if ortho_preview is None and ortho_imgs:
        ortho_preview = max(ortho_imgs, key=lambda p: p.stat().st_mtime)

    sorted_caps = sorted(groups.keys(), key=lambda k: order_keys[k])
    result: List[Tuple[str, Dict[str, Optional[Path]]]] = []
    for ck in sorted_caps:
        entry = dict(groups[ck])
        # NOTE: Do NOT substitute a stale latest_mosaic here.
        # Each capture must show only its own capN_MOSAIC.JPG.
        # Filling a missing mosaic with the previous capture's file causes the
        # mosaic panel to freeze at that image while Script 1 is still live.
        # The hub.set_step_frame() logic preserves the last valid mosaic path
        # across polling cycles so the panel stays on the previous image
        # (not blank) until the next capture's mosaic file arrives.
        if ortho_preview is not None:
            entry["orthomosaic"] = ortho_preview
        if any(v is not None for v in entry.values()):
            result.append((ck, entry))

    # ── Multispectral detection ─────────────────────────────────────────────
    # Script 1 only uploads NDVI/NDRE files when NIR+RED+REG bands are present.
    # Detect this so the UI can show "RGB-only — no NIR bands" instead of
    # the endless "Waiting for NDVI/NDRE Preview..." spinner.
    ndvi_dir = subdirs.get("ndvi")
    ndre_dir = subdirs.get("ndre")
    seg_dir  = subdirs.get("segmentation")
    ndvi_has_files = bool(ndvi_dir and ndvi_dir.exists() and
                         any(p.suffix.lower() in (".jpg", ".jpeg", ".png")
                             for p in ndvi_dir.iterdir() if p.is_file()))
    ndre_has_files = bool(ndre_dir and ndre_dir.exists() and
                         any(p.suffix.lower() in (".jpg", ".jpeg", ".png")
                             for p in ndre_dir.iterdir() if p.is_file()))
    seg_has_files  = bool(seg_dir and seg_dir.exists() and
                         any(p.suffix.lower() in (".jpg", ".jpeg", ".png")
                             for p in seg_dir.iterdir() if p.is_file()))
    if ndvi_has_files or ndre_has_files:
        with hub.lock:
            hub.is_multispectral = True
    elif seg_has_files:
        # Segmentation files present but zero NDVI/NDRE → definitively RGB-only
        with hub.lock:
            hub.is_multispectral = False
    # ────────────────────────────────────────────────────────────────────────

    return result


def _sync_single_file(sftp_client: paramiko.SFTPClient, remote_path: str, local_path: Path,
                      expected_size: int, synced_sig: Dict[str, Tuple[int, int]]) -> bool:
    if local_path.exists() and local_path.stat().st_size == expected_size:
        return False

    tmp_file = local_path.with_name(local_path.name + ".part")
    try:
        sftp_client.get(remote_path, str(tmp_file))
        tmp_file.replace(local_path)
        synced_sig[remote_path] = (expected_size, int(time.time()))
        with hub.lock:
            hub.downloaded_count += 1
        return True
    except Exception as dl_err:
        tmp_file.unlink(missing_ok=True)
        return False


# ==============================================================================
# 5. SYNC THREAD (LOCKS SESSION & DOWNLOADS EXCLUSIVELY)
# ==============================================================================
def sftp_sync_worker_thread(password: str, stop_event: threading.Event,
                            session_dir_holder: List[Optional[str]],
                            first_capture_ready: threading.Event,
                            new_data_event: threading.Event):
    ssh_client = None
    sftp_client = None
    synced_sig: Dict[str, Tuple[int, int]] = {}

    while not stop_event.is_set():
        try:
            if sftp_client is None or not _is_connected(ssh_client):
                _close_quietly(sftp_client, ssh_client)
                sftp_client = ssh_client = None
                hub.set_sftp_status("CONNECTING TO SFTP...")
                ssh_client, sftp_client = connect_sftp(password)
                hub.set_sftp_status("ONLINE - CONNECTED")

            # 1. Session lock: permanently lock once the session has images
            if session_dir_holder[0] is None:
                remote_base = resolve_remote_base(sftp_client)
                cand_dir, has_imgs = discover_active_processed_session(sftp_client, remote_base)
                if cand_dir is None:
                    hub.set_sftp_status("WAITING FOR SCRIPT 1 PROCESSED FOLDER...")
                    stop_event.wait(2.0)
                    continue
                if has_imgs:
                    session_dir_holder[0] = cand_dir
                active_dir = cand_dir
            else:
                active_dir = session_dir_holder[0]
            with hub.lock:
                hub.active_session_dir = active_dir

            # 2. Dedicated session directory locally
            session_name = posixpath.basename(active_dir)
            session_cache_dir = LOCAL_CACHE_DIR / session_name
            subdirs = {cat: session_cache_dir / REMOTE_SUBFOLDERS[cat] for cat in REMOTE_SUBFOLDERS}
            for d in subdirs.values():
                d.mkdir(parents=True, exist_ok=True)
            hub.set_session_cache_dir(session_cache_dir)

            # 3. Download live_state.json and capture_poses.json
            try:
                state_tmp = session_cache_dir / "live_state.json.tmp"
                state_final = session_cache_dir / "live_state.json"
                sftp_client.get(posixpath.join(active_dir, "live_state.json"), str(state_tmp))
                state_tmp.replace(state_final)
                st_data = json.loads(state_final.read_text(encoding="utf-8"))
                with hub.lock:
                    is_done_flag = bool(st_data.get("script1_finished")) or (
                        st_data.get("transmission_status") == "COMPLETED"
                        and int(st_data.get("k", 0) or 0) > 0
                        and not st_data.get("is_processing", False)
                    )
                    if is_done_flag:
                        hub.script1_completed = True
                    if st_data.get("orthomosaic_done"):
                        hub.orthomosaic_done = True
            except Exception:
                pass

            try:
                sftp_client.stat(posixpath.join(active_dir, "PROCESSING_DONE"))
                with hub.lock:
                    hub.script1_completed = True
            except Exception:
                pass

            try:
                poses_tmp = session_cache_dir / "capture_poses.json.tmp"
                poses_final = session_cache_dir / "capture_poses.json"
                sftp_client.get(posixpath.join(active_dir, "capture_poses.json"), str(poses_tmp))
                poses_tmp.replace(poses_final)
            except Exception:
                pass

            # 4. Check for orthomosaic preview
            try:
                ortho_remote_path = posixpath.join(active_dir, REMOTE_SUBFOLDERS["orthomosaic"])
                for e in sftp_client.listdir_attr(ortho_remote_path):
                    if not e.filename.startswith(".") and e.filename.lower().endswith(DOWNLOAD_EXTS):
                        if "preview" in e.filename.lower() or e.filename.lower().endswith(".jpg"):
                            _sync_single_file(sftp_client, posixpath.join(ortho_remote_path, e.filename),
                                              subdirs["orthomosaic"] / e.filename, e.st_size, synced_sig)
                            with hub.lock:
                                hub.orthomosaic_done = True
            except Exception:
                pass

            # 5. List all categories and download capture-by-capture so mosaic & seg stay in sync
            new_download_count = 0
            per_cap_downloads: Dict[str, List[Tuple[str, str, Path, int]]] = {}
            for cat in ("mosaic", "segmentation", "ndvi", "ndre"):
                sub_remote_path = posixpath.join(active_dir, REMOTE_SUBFOLDERS[cat])
                try:
                    entries = sftp_client.listdir_attr(sub_remote_path)
                except Exception:
                    continue

                for e in entries:
                    if e.filename.startswith(".") or not e.filename.lower().endswith(DOWNLOAD_EXTS):
                        continue
                    ck = _extract_cap_key(e.filename) or e.filename.lower()
                    rem_p = posixpath.join(sub_remote_path, e.filename)
                    loc_p = subdirs[cat] / e.filename
                    if loc_p.exists() and loc_p.stat().st_size == e.st_size:
                        continue
                    per_cap_downloads.setdefault(ck, []).append((cat, rem_p, loc_p, e.st_size))

            for ck in sorted(per_cap_downloads.keys(), key=natural_key):
                if stop_event.is_set():
                    break
                cap_dl = 0
                for cat, rem_p, loc_p, sz in per_cap_downloads[ck]:
                    if stop_event.is_set():
                        break
                    if _sync_single_file(sftp_client, rem_p, loc_p, sz, synced_sig):
                        new_download_count += 1
                        cap_dl += 1
                        if not first_capture_ready.is_set():
                            first_capture_ready.set()
                if cap_dl > 0:
                    new_data_event.set()

            if not first_capture_ready.is_set():
                existing = _build_sequential_captures(session_cache_dir)
                if existing:
                    first_capture_ready.set()

            stop_event.wait(SYNC_POLL_INTERVAL_S)

        except (OSError, EOFError, paramiko.SSHException, paramiko.SFTPError) as net_err:
            hub.set_sftp_status(f"RECONNECTING ({net_err.__class__.__name__})")
            _close_quietly(sftp_client, ssh_client)
            sftp_client = ssh_client = None
            stop_event.wait(RECONNECT_SECONDS)
        except Exception as gen_err:
            logger.error(f"[SYNC ERROR] {gen_err}")
            hub.set_sftp_status(f"SYNC PAUSE: {gen_err}")
            stop_event.wait(3.0)

    _close_quietly(sftp_client, ssh_client)


# ==============================================================================
# 6. TANDEM PLAYBACK CONTROLLER
# ==============================================================================
def _resolve_pose_for_capture(cap_key: str, step_num: int, total_steps: int,
                              session_dir: Path, waypoints: List[List[float]],
                              last_valid_pose: Optional[Dict[str, float]]) -> Dict[str, float]:
    pose_pt = None

    # 1. Exact match from capture_poses.json uploaded by Script 1
    try:
        poses_file = session_dir / "capture_poses.json"
        if poses_file.is_file():
            sidecar = json.loads(poses_file.read_text(encoding="utf-8"))
            poses_dict = sidecar.get("poses", sidecar) if isinstance(sidecar, dict) else {}
            m = poses_dict.get(cap_key)
            if not m:
                for k, v in poses_dict.items():
                    if isinstance(v, dict) and (k.lower() == cap_key.lower() or _extract_cap_key(k) == _extract_cap_key(cap_key)):
                        m = v
                        break
            if m and m.get("lat") is not None and m.get("lon") is not None:
                pose_pt = {
                    "lat": round(float(m["lat"]), 6),
                    "lon": round(float(m["lon"]), 6),
                    "alt": round(float(m.get("alt", 549.0)), 1),
                    "head": round(float(m.get("head", 0.0)), 1),
                }
    except Exception:
        pass

    # 2. Match from live_state.json flight_track
    if pose_pt is None:
        try:
            state_file = session_dir / "live_state.json"
            if state_file.is_file():
                st_data = json.loads(state_file.read_text(encoding="utf-8"))
                track = st_data.get("flight_track", [])
                if track and len(track) >= step_num:
                    pt_obj = track[step_num - 1]
                    prev_obj = track[step_num - 2] if step_num >= 2 else pt_obj
                    hd = calculate_bearing(prev_obj["lat"], prev_obj["lon"], pt_obj["lat"], pt_obj["lon"]) if step_num >= 2 else 0.0
                    pose_pt = {
                        "lat": round(float(pt_obj["lat"]), 6),
                        "lon": round(float(pt_obj["lon"]), 6),
                        "alt": 549.0,
                        "head": round(hd, 1)
                    }
        except Exception:
            pass

    # 3. Fallback: Interpolate along survey waypoints
    if pose_pt is None and waypoints:
        if len(waypoints) == 1 or total_steps <= 1:
            pose_pt = {"lat": waypoints[0][1], "lon": waypoints[0][0], "alt": 549.0, "head": 0.0}
        else:
            t = max(0.0, min(1.0, (step_num - 1) / max(1, total_steps - 1)))
            idx = int(round(t * (len(waypoints) - 1)))
            p = waypoints[idx]
            nxt = waypoints[min(idx + 1, len(waypoints) - 1)]
            hd = calculate_bearing(p[1], p[0], nxt[1], nxt[0]) if idx < len(waypoints) - 1 else 0.0
            pose_pt = {"lat": round(p[1], 6), "lon": round(p[0], 6), "alt": round(p[2] if len(p) > 2 else 549.0, 1), "head": round(hd, 1)}

    # 4. Fallback to last valid pose with anti-drift protection
    if pose_pt is None:
        pose_pt = dict(last_valid_pose) if last_valid_pose else {"lat": 17.4687, "lon": 78.4471, "alt": 549.0, "head": 0.0}

    # Safety guard: prevent wild jumps
    if last_valid_pose and pose_pt:
        dlat = abs(pose_pt["lat"] - last_valid_pose["lat"])
        dlon = abs(pose_pt["lon"] - last_valid_pose["lon"])
        if dlat > 0.03 or dlon > 0.03:
            logger.warning(f"[JUMP GUARD] Held coordinate on {cap_key} to prevent map jump.")
            pose_pt = dict(last_valid_pose)

    return pose_pt


def sftp_sequential_worker(password: str, stop_event: threading.Event):
    logger.info("Tandem sequential playback engine started.")
    session_dir_holder: List[Optional[str]] = [None]
    first_capture_ready = threading.Event()
    new_data_event = threading.Event()

    sync_thread = threading.Thread(
        target=sftp_sync_worker_thread,
        args=(password, stop_event, session_dir_holder, first_capture_ready, new_data_event),
        daemon=True,
        name="SFTP-Sync-Thread"
    )
    sync_thread.start()

    waypoints = (hub.kml_meta or {}).get("waypoints", [])
    displayed_set: set = set()
    last_displayed_key: Optional[str] = None
    last_displayed_sig: Optional[Tuple[Any, ...]] = None
    partial_wait_since: Dict[str, float] = {}
    last_valid_pose = None

    # Wait for first capture
    wait_start = time.time()
    while not stop_event.is_set() and not first_capture_ready.is_set():
        hub.set_sftp_status("WAITING FOR SCRIPT 1 FIRST CAPTURE...")
        if time.time() - wait_start > 15.0:
            break
        stop_event.wait(0.3)

    while not stop_event.is_set():
        session_cache = hub.session_cache_dir
        if not session_cache or not session_cache.exists():
            stop_event.wait(0.5)
            continue

        seq_caps = _build_sequential_captures(session_cache)
        total_downloaded = len(seq_caps)

        if total_downloaded == 0:
            hub.set_sftp_status("SEARCHING SFTP SESSION FOLDER...")
            stop_event.wait(1.0)
            continue

        # Refresh currently displayed capture if a missing panel (e.g. seg / ortho) just arrived
        if last_displayed_key is not None:
            cur_match = next(((ck, fm) for ck, fm in seq_caps if ck == last_displayed_key), None)
            if cur_match is not None:
                _, cur_fm = cur_match
                cur_sig = tuple(str(cur_fm.get(c) or "") for c in ("mosaic", "segmentation", "ndvi", "ndre", "orthomosaic"))
                if cur_sig != last_displayed_sig:
                    last_displayed_sig = cur_sig
                    with hub.lock:
                        for cat in ("segmentation", "ndvi", "ndre", "mosaic", "orthomosaic"):
                            if cur_fm.get(cat) is not None:
                                hub.latest_files[cat] = cur_fm[cat]
                        hub.seq_tick += 1
                        hub.version += 1

        pending_caps = [(ck, fm) for ck, fm in seq_caps if ck not in displayed_set]

        # Case 1: Un-displayed captures exist (Catch-up or live advance)
        if pending_caps:
            cap_key, f_map = pending_caps[0]
            # Wait briefly (up to 2.0s) if this is the frontier capture and either mosaic or seg hasn't landed yet
            has_both = (f_map.get("mosaic") is not None and f_map.get("segmentation") is not None)
            if not has_both and len(pending_caps) == 1 and not hub.script1_completed:
                t_wait0 = partial_wait_since.setdefault(cap_key, time.time())
                if time.time() - t_wait0 < 2.0:
                    new_data_event.wait(timeout=0.3)
                    new_data_event.clear()
                    continue
            partial_wait_since.pop(cap_key, None)

            displayed_set.add(cap_key)
            step_num = len(displayed_set)
            last_displayed_key = cap_key
            last_displayed_sig = tuple(str(f_map.get(c) or "") for c in ("mosaic", "segmentation", "ndvi", "ndre", "orthomosaic"))

            pose_pt = _resolve_pose_for_capture(
                cap_key, step_num, step_num, session_cache, waypoints, last_valid_pose
            )
            last_valid_pose = pose_pt

            remaining = len(pending_caps) - 1
            with hub.lock:
                s1_done = hub.script1_completed
            is_last_in_session = bool(s1_done and remaining == 0)
            is_caught_up = bool(not is_last_in_session and remaining == 0)

            hub.set_step_frame(
                step_idx=step_num,
                total_steps=0,
                cap_id=cap_key,
                frames_map=f_map,
                pose=pose_pt,
                finished_all=is_last_in_session,
                waiting_for_next=is_caught_up,
            )

            if remaining > 0:
                # Catching up smoothly
                hub.set_sftp_status(f"CATCHING UP WITH SCRIPT 1 (#{step_num})")
                stop_event.wait(CATCHUP_STEP_INTERVAL_S)
            else:
                # Caught up with Script 1
                if is_last_in_session:
                    hub.set_sftp_status(f"COMPLETED ({step_num} DISPLAYED)")
                    hub.set_pipeline_state("COMPLETED", f"SORTIE COMPLETED ({step_num} CAPTURES)")
                else:
                    hub.set_waiting_state(step_num + 1)
                    logger.info(f"[TANDEM] Caught up to Capture #{step_num}. Waiting for Script 1 to upload Capture #{step_num + 1}...")

        # Case 2: Caught up to Script 1. Pause and wait for next fresh image upload
        else:
            with hub.lock:
                s1_done = hub.script1_completed
            if s1_done:
                hub.set_pipeline_state("COMPLETED", f"SORTIE COMPLETED ({len(displayed_set)} CAPTURES)")
                stop_event.wait(4.0)
            else:
                hub.set_waiting_state(len(displayed_set) + 1)
                # Wait for next fresh capture notification
                new_data_event.wait(timeout=2.0)
                new_data_event.clear()

    hub.set_pipeline_state("STOPPED", "STOPPED")
    logger.info("Sequential receiver stopped.")


class PipelineController:
    def __init__(self):
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self.password = ""

    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> Tuple[bool, str]:
        with self._lock:
            if self.running():
                return False, "Playback is already running."
            if not self.password:
                return False, "SFTP password is not configured."
            self._stop = threading.Event()
            hub.set_pipeline_state("RUNNING", "LOCKING SFTP SESSION...")
            self._thread = threading.Thread(
                target=sftp_sequential_worker,
                args=(self.password, self._stop),
                daemon=True,
                name="SFTP-Tandem-Worker"
            )
            self._thread.start()
            logger.info("[START] Tandem playback worker started.")
            return True, "Playback started."

    def stop(self) -> Tuple[bool, str]:
        with self._lock:
            if not self.running():
                return False, "Pipeline is not running."
            self._stop.set()
            return True, "Stopping..."


controller = PipelineController()


# ==============================================================================
# 7. FLASK WEB APPLICATION & 5-PANEL CONSOLE
# ==============================================================================
app = Flask("NRSC_Local_Network_Dashboard")
app.logger.setLevel(logging.WARNING)

DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>NRSC Ground Station Console (Local Network)</title>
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
.brand-title { font-size: 16px; font-weight: 700; letter-spacing: 1.5px; color: #fff; }
.brand-subtitle { font-size: 10.5px; color: var(--text-muted); font-family: 'JetBrains Mono', monospace; }
.header-center { display: flex; align-items: center; gap: 10px; }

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
.status-pill.status-proc {
  background: rgba(255, 171, 0, 0.15); border: 1.5px solid var(--accent-amber); color: var(--accent-amber);
}
.proc-spin { display: inline-block; animation: spin-gear 2.5s linear infinite; }
@keyframes spin-gear { 100% { transform: rotate(360deg); } }

.badge-cap {
  color: var(--accent-cyan); background: rgba(0, 229, 255, 0.1); padding: 4px 12px;
  border-radius: 4px; border: 1px solid rgba(0, 229, 255, 0.35); font-family: 'JetBrains Mono', monospace; font-size: 12px; font-weight: 700;
}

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

.zoom-controls { position: absolute; top: 6px; right: 6px; display: flex; gap: 4px; z-index: 10; }
.zoom-btn {
  width: 24px; height: 24px; background: rgba(14, 25, 38, 0.9); border: 1px solid var(--border);
  color: #fff; border-radius: 4px; font-size: 13px; font-weight: 700; cursor: pointer; display: grid; place-items: center;
}
.zoom-btn:hover { border-color: var(--accent-cyan); color: var(--accent-cyan); }
#mosaic-stage { transform-origin: 50% 50%; cursor: grab; width: 100%; height: 100%; display: flex; align-items: center; justify-content: center; }

#telemetry-bar {
  height: 38px; background: #0f1926; border-top: 1.5px solid var(--border);
  display: flex; align-items: center; justify-content: space-around; padding: 0 14px;
  font-family: 'JetBrains Mono', monospace; font-size: 11.5px; z-index: 100;
}
.telem-cell { display: flex; align-items: center; gap: 8px; }
.telem-label { color: var(--text-muted); font-size: 10.5px; text-transform: uppercase; }
.telem-val { color: #fff; font-weight: 700; }
.telem-divider { width: 1px; height: 16px; background: var(--border); }
.status-pill.status-idle { background: rgba(130,156,178,0.15); border: 1.5px solid var(--text-muted); color: var(--text-muted); }
.ctl-btn {
  display: inline-flex; align-items: center; padding: 4px 14px 4px 6px; border-radius: 4px; font-size: 12px; font-weight: 700; cursor: pointer;
  font-family: 'Chakra Petch', sans-serif; letter-spacing: 0.8px; border: 1.5px solid;
}
.ctl-start { background: rgba(0,230,118,0.15); border-color: var(--accent-green); color: var(--accent-green); }
.ctl-start:hover:not(:disabled) { background: rgba(0,230,118,0.3); }
.ctl-replay { background: rgba(0,229,255,0.15); border-color: var(--accent-cyan); color: var(--accent-cyan); }
.ctl-replay:hover:not(:disabled) { background: rgba(0,229,255,0.3); }
.ctl-stop { background: rgba(255,23,68,0.12); border-color: var(--accent-red); color: var(--accent-red); }
.ctl-stop:hover:not(:disabled) { background: rgba(255,23,68,0.25); }
.ctl-msg { font-family: 'JetBrains Mono', monospace; font-size: 10.5px; color: var(--accent-amber); max-width: 260px; }
</style>
</head>
<body>

<header id="top-bar">
  <div class="brand-box">
    <span class="isro-logo isro-hdr" role="img" aria-label="ISRO"></span>
    <div>
      <div class="brand-title">NRSC UAV AGRICULTURE MONITORING</div>
      <div class="brand-subtitle">PARROT SEQUOIA · GROUND STATION TANDEM CONSOLE</div>
    </div>
  </div>
  <div class="header-center">
    <div class="status-pill status-idle" id="hdr-transmission">STANDBY - PRESS START</div>
    <button class="ctl-btn ctl-start" id="btn-start"><span class="isro-logo isro-btn"></span>START</button>
    <button class="ctl-btn ctl-stop" id="btn-stop" style="display:none;">&#9632; STOP</button>
    <span class="ctl-msg" id="ctl-msg"></span>
    <div class="badge-cap" id="hdr-capture">Capture: ---</div>
  </div>
</header>

<main id="grid-container">
  <section class="panel-card" id="panel-map">
    <div class="panel-header">
      <div class="panel-title">LIVE FIELD MAP &amp; DRONE TRACK</div>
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

  <section class="panel-card" id="panel-mosaic">
    <div class="panel-header">
      <div style="display:flex; align-items:center; gap:8px;">
        <div class="panel-title" id="mosaic-title">LIVE 2D RGB MOSAIC</div>
        <div id="mosaic-tabs" style="display:none; gap:4px;">
          <button class="mosaic-tab-btn active" id="tab-2d">2D Live</button>
          <button class="mosaic-tab-btn" id="tab-ortho">True Ortho</button>
        </div>
      </div>
      <div class="panel-badge" id="mosaic-status">Waiting for Mosaic...</div>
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
          <strong>Connecting to SFTP Session...</strong><br>
          Streaming captures in tandem with Script 1.
        </div>
      </div>
    </div>
  </section>

  <section class="panel-card" id="panel-seg">
    <div class="panel-header">
      <div class="panel-title">YOLO SEGMENTATION</div>
      <div class="panel-badge" id="seg-badge">YOLOv8-Seg</div>
    </div>
    <div class="panel-body">
      <img id="img-seg" src="" alt="YOLO Segmentation" style="display:none;">
      <div class="empty-state" id="seg-empty">
        <strong>Waiting for Segmentation Output...</strong><br>
        Sequential capture feed from SFTP.
      </div>
    </div>
  </section>

  <section class="panel-card" id="panel-ndvi">
    <div class="panel-header">
      <div class="panel-title">NDVI</div>
      <div class="panel-badge">(NIR - RED) / (NIR + RED)</div>
    </div>
    <div class="panel-body">
      <img id="img-ndvi" src="" alt="NDVI" style="display:none;">
      <div class="empty-state" id="ndvi-empty">
        <span id="ndvi-empty-msg"><strong>Waiting for NDVI Preview...</strong><br>Sequential capture feed from SFTP.</span>
      </div>
    </div>
  </section>

  <section class="panel-card" id="panel-ndre">
    <div class="panel-header">
      <div class="panel-title">NDRE</div>
      <div class="panel-badge">(NIR - REG) / (NIR + REG)</div>
    </div>
    <div class="panel-body">
      <img id="img-ndre" src="" alt="NDRE" style="display:none;">
      <div class="empty-state" id="ndre-empty">
        <span id="ndre-empty-msg"><strong>Waiting for NDRE Preview...</strong><br>Sequential capture feed from SFTP.</span>
      </div>
    </div>
  </section>
</main>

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
  <div class="telem-cell"><span class="telem-label">MODE:</span><span class="telem-val" id="telem-mode">TANDEM SYNC</span></div>
  <div class="telem-divider"></div>
  <div class="telem-cell"><span class="telem-label">SFTP SYNC:</span><span class="telem-val" id="telem-sync">IDLE</span></div>
  <div class="telem-divider"></div>
  <div class="telem-cell"><span class="telem-label">RAW UPLINK:</span><span class="telem-val" id="telem-raw">INDEPENDENT</span></div>
</footer>

<script>
let currentVersion = -1;
let kmlLayerGroup = L.layerGroup();
let kmlBounds = null;
let activeMosaicView = '2d';
let cachedMosaicFiles = {};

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

async function loadKmlLayer() {
  try {
    const res = await fetch('/api/kml');
    const data = await res.json();
    kmlLayerGroup.clearLayers();
    if (data.loaded && data.geojson) {
      const geoLayer = L.geoJSON(data.geojson, {
        filter: function(feature) {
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

function updateControls(s) {
  const st = s.pipeline_state || 'IDLE';
  const bs = document.getElementById('btn-start'), bx = document.getElementById('btn-stop');
  if (st === 'RUNNING') {
    bs.style.display = 'none';
    bx.style.display = 'inline-flex';
  } else if (st === 'COMPLETED') {
    bs.style.display = 'inline-flex';
    bx.style.display = 'none';
    bs.className = 'ctl-btn ctl-replay';
    bs.innerHTML = '<span class="isro-logo isro-btn"></span>REPLAY';
  } else {
    bs.style.display = 'inline-flex';
    bx.style.display = 'none';
    bs.className = 'ctl-btn ctl-start';
    bs.innerHTML = '<span class="isro-logo isro-btn"></span>' + ((st === 'STOPPED') ? 'RESTART' : 'START');
  }
}

async function ctl(action) {
  const msg = document.getElementById('ctl-msg');
  try {
    const r = await fetch('/api/' + action, { method: 'POST' });
    const j = await r.json();
    msg.textContent = j.message || '';
    setTimeout(() => { if (msg.textContent === (j.message || '')) msg.textContent = ''; }, 6000);
  } catch (e) { msg.textContent = 'Server not reachable'; }
}
document.getElementById('btn-start').addEventListener('click', () => ctl('start'));
document.getElementById('btn-stop').addEventListener('click', () => ctl('stop'));

async function pollState() {
  try {
    const res = await fetch('/api/state', { cache: 'no-store' });
    const s = await res.json();
    updateControls(s);

    if (s.version !== currentVersion) {
      currentVersion = s.version;
      const isDone = (s.transmission_status === 'COMPLETED' || s.pipeline_state === 'COMPLETED');
      document.getElementById('hdr-capture').textContent = `Capture: ${s.capture_id} (#${s.k})`;
      document.getElementById('telem-cap').textContent = isDone ? `${s.k} (DONE)` : `#${s.k} (LIVE)`;
      document.getElementById('telem-sync').textContent = `${s.sftp_status || s.processing_stage}`;

      const transEl = document.getElementById('hdr-transmission');
      if (s.pipeline_state === 'IDLE') {
        transEl.className = 'status-pill status-idle';
        transEl.innerHTML = 'STANDBY - PRESS START';
      } else if (s.transmission_status === 'COMPLETED' || s.pipeline_state === 'COMPLETED') {
        transEl.className = 'status-pill status-done';
        transEl.innerHTML = '<span class="dot-done">✔</span>COMPLETED';
      } else if (s.is_waiting_for_next) {
        transEl.className = 'status-pill status-proc';
        transEl.innerHTML = `<span class="proc-spin">⏳</span>IN TANDEM (WAITING FOR SCRIPT 1)`;
      } else {
        transEl.className = 'status-pill status-live';
        transEl.innerHTML = '<span class="dot-live"></span>LIVE STREAM';
      }

      const modeEl = document.getElementById('telem-mode');
      if (modeEl) {
        modeEl.textContent = (s.transmission_status === 'COMPLETED') ? 'COMPLETED' : (s.is_waiting_for_next ? 'IN TANDEM' : 'CATCHING UP');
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

      // ── Multispectral awareness: update empty-state labels ───────────────
      {
        const isRunning = (s.pipeline_state === 'RUNNING');
        const isMS = s.is_multispectral;   // true / false / null (unknown yet)
        const ndviMsg = document.getElementById('ndvi-empty-msg');
        const ndreMsg = document.getElementById('ndre-empty-msg');
        if (ndviMsg) {
          if (isMS === false && isRunning) {
            ndviMsg.innerHTML = '<strong>NDVI Not Available</strong><br>RGB-only dataset — no NIR / RED bands detected by Script 1.<br><em>Multispectral capture required for NDVI.</em>';
          } else if (isMS === true && !f.ndvi) {
            ndviMsg.innerHTML = '<strong>Waiting for NDVI...</strong><br>Multispectral mode confirmed — downloading from SFTP.';
          } else {
            ndviMsg.innerHTML = '<strong>Waiting for NDVI Preview...</strong><br>Sequential capture feed from SFTP.';
          }
        }
        if (ndreMsg) {
          if (isMS === false && isRunning) {
            ndreMsg.innerHTML = '<strong>NDRE Not Available</strong><br>RGB-only dataset — no NIR / REG bands detected by Script 1.<br><em>Multispectral capture required for NDRE.</em>';
          } else if (isMS === true && !f.ndre) {
            ndreMsg.innerHTML = '<strong>Waiting for NDRE...</strong><br>Multispectral mode confirmed — downloading from SFTP.';
          } else {
            ndreMsg.innerHTML = '<strong>Waiting for NDRE Preview...</strong><br>Sequential capture feed from SFTP.';
          }
        }
      }
      // ─────────────────────────────────────────────────────────────────────

      if (f.ortho && f.ortho.url) {
        document.getElementById('mosaic-tabs').style.display = 'flex';
      }
      if (f.mosaic && activeMosaicView === '2d') {
        document.getElementById('mosaic-status').textContent = `${f.mosaic.name} (${f.mosaic.size_kb} KB)`;
      } else if (f.ortho && activeMosaicView === 'ortho') {
        document.getElementById('mosaic-status').textContent = `${f.ortho.name} (${f.ortho.size_kb} KB)`;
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

        const rotator = document.getElementById('drone-rotor-wrap');
        if (rotator) {
          rotator.style.transform = `rotate(${head}deg)`;
        }

        if (s.flight_track && s.flight_track.length > 0) {
          flightTrail.setLatLngs(s.flight_track.map(p => [p.lat, p.lon]));
        }
      }
    }
  } catch (err) {}
  setTimeout(pollState, 350);
}
pollState();
</script>
</body>
</html>"""


@app.route("/")
def home():
    return Response(DASHBOARD_HTML, mimetype="text/html")


@app.route("/api/state")
def api_state():
    resp = jsonify(hub.get_snapshot())
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp


@app.route("/api/start", methods=["POST"])
def api_start():
    ok, msg = controller.start()
    return jsonify({"success": ok, "message": msg}), (200 if ok else 409)


@app.route("/api/stop", methods=["POST"])
def api_stop():
    ok, msg = controller.stop()
    return jsonify({"success": ok, "message": msg}), (200 if ok else 409)


@app.route("/api/kml", methods=["GET", "POST"])
def api_kml():
    if request.method == "POST":
        file = request.files.get("file")
        if not file or not file.filename:
            return jsonify({"success": False, "error": "No file uploaded"}), 400
        safe_name = secure_filename(file.filename)
        if not safe_name or Path(safe_name).suffix.lower() not in ALLOWED_KML_EXTENSIONS:
            return jsonify({"success": False, "error": "Only .kml or .kmz files are accepted"}), 400
        save_path = KML_DIR / safe_name
        file.save(str(save_path))
        try:
            parsed = parse_kml_data(save_path.read_bytes(), safe_name)
            with hub.lock:
                hub.kml_meta = parsed
            return jsonify({"success": True, "kml": parsed})
        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 400

    with hub.lock:
        meta = hub.kml_meta
    return jsonify(meta)


@app.route("/files/<category>/<filename>")
def serve_output_file(category: str, filename: str):
    session_dir = hub.session_cache_dir
    if not session_dir or category not in REMOTE_SUBFOLDERS:
        return "Not found", 404
    folder = session_dir / REMOTE_SUBFOLDERS[category]
    return send_from_directory(
        folder, filename,
        mimetype="image/jpeg" if filename.lower().endswith((".jpg", ".jpeg")) else "image/png",
        max_age=0
    )


def get_lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
    except Exception:
        ip = "127.0.0.1"
    finally:
        s.close()
    return ip


def query_kml_in_terminal(kml_dir: Path) -> Path:
    kml_dir.mkdir(parents=True, exist_ok=True)
    kml_files = sorted(
        [p for p in kml_dir.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED_KML_EXTENSIONS],
        key=lambda p: natural_key(p.name)
    )

    if not kml_files:
        default_file = kml_dir / "sample_farm_field.kml"
        default_file.write_text(DEFAULT_KML_CONTENT, encoding="utf-8")
        kml_files = [default_file]

    print("\n" + "=" * 80)
    print("   KML SURVEY FIELD DISCOVERY")
    print("=" * 80)
    print(f"Target Directory : {kml_dir}")
    print("Available KML Survey Files:")
    for idx, f in enumerate(kml_files, 1):
        print(f"  [{idx}] {f.name}")
    print("=" * 80)

    default_name = kml_files[0].name
    selected_path: Optional[Path] = None

    if sys.stdin is not None and sys.stdin.isatty():
        try:
            prompt_text = f"Enter KML file name or number [default: {default_name}]: "
            choice = input(prompt_text).strip()
            if not choice:
                selected_path = kml_files[0]
            elif choice.isdigit() and 1 <= int(choice) <= len(kml_files):
                selected_path = kml_files[int(choice) - 1]
            else:
                match = next((p for p in kml_files if p.name.lower() == choice.lower()), None)
                if match is None:
                    match = next((p for p in kml_files if p.name.lower() == f"{choice.lower()}.kml"), None)
                selected_path = match or (Path(choice) if Path(choice).is_file() else kml_files[0])
        except (KeyboardInterrupt, EOFError):
            selected_path = kml_files[0]
    else:
        env_kml = os.environ.get("NRSC_KML_FILE")
        selected_path = Path(env_kml) if env_kml and Path(env_kml).is_file() else kml_files[0]

    return selected_path.resolve()


def main():
    parser = argparse.ArgumentParser(description="NRSC local network ground-station dashboard (Script 2 Tandem Fixed)")
    parser.add_argument("--autostart", action="store_true", default=True, help="auto-start playback upon launch")
    parser.add_argument("--no-autostart", dest="autostart", action="store_false", help="wait for manual START button")
    parser.add_argument("--kml", type=str, default="", help="path to KML file")
    parser.add_argument("--port", type=int, default=DASHBOARD_PORT, help="dashboard port (default 5001)")
    cli, _ = parser.parse_known_args()

    port = cli.port

    print("\n" + "=" * 80)
    print("   NRSC LOCAL NETWORK GROUND STATION (TANDEM SFTP RECEIVER)")
    print("=" * 80)
    print(f"Base Directory       : {REMOTE_PARENT}/processed/<session>")
    print(f"Local Download Cache : {LOCAL_CACHE_DIR}/<session_folder>")
    print(f"KML Search Folder    : {KML_DIR}")
    print(f"Catch-up Cadence     : {CATCHUP_STEP_INTERVAL_S}s per capture")
    print("=" * 80)

    if cli.kml and Path(cli.kml).is_file():
        selected_kml_path = Path(cli.kml).resolve()
    elif cli.kml and (KML_DIR / cli.kml).is_file():
        selected_kml_path = (KML_DIR / cli.kml).resolve()
    else:
        selected_kml_path = query_kml_in_terminal(KML_DIR)

    kml_parsed = parse_kml_data(selected_kml_path.read_bytes(), selected_kml_path.name)
    with hub.lock:
        hub.kml_meta = kml_parsed
    print(f"--> Loaded KML Survey File: {selected_kml_path.name} ({kml_parsed['feature_count']} features)")

    password = SFTP_PASSWORD
    if not password and sys.stdin is not None and sys.stdin.isatty():
        try:
            print("-" * 80)
            password = getpass.getpass(f"Enter SFTP password for '{SFTP_USERNAME}': ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nAborted.")
            sys.exit(0)
    if not password:
        logger.warning("No SFTP password configured. Set NRSC_SFTP_PASSWORD.")
    controller.password = password

    if cli.autostart and password:
        controller.start()

    lan_ip = get_lan_ip()
    print("\n" + "=" * 80)
    print(f"  NRSC LOCAL NETWORK DASHBOARD READY")
    print(f"  --> Local Viewing Link : http://localhost:{port}/")
    print(f"  --> NRSC LAN Link      : http://{lan_ip}:{port}/")
    print("=" * 80 + "\n")

    try:
        from waitress import serve
        serve(app, host=DASHBOARD_HOST, port=port, threads=8)
    except ImportError:
        app.run(host=DASHBOARD_HOST, port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
