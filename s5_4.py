r"""
================================================================================
SCRIPT 5 - PROCESSED OUTPUT SFTP UPLOADER (Standalone)
================================================================================
Continuously polls Script 1's local processed session folder and uploads all
processed images (segmentation, mosaic, NDVI, NDRE, orthomosaic) + telemetry
JSONs (live_state.json, capture_poses.json) to the NRSC SFTP server until
Script 1 finishes.
================================================================================
"""
import argparse
import getpass
import json
import os
import posixpath
import queue
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import paramiko

# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================
SFTP_HOST = os.environ.get("NRSC_SFTP_HOST", "ftp5.nrsc.gov.in")
SFTP_PORT = int(os.environ.get("NRSC_SFTP_PORT", "22"))
SFTP_USERNAME = "hrdpg_nrsc"
SFTP_PASSWORD = os.environ.get("NRSC_SFTP_PASSWORD", "")
SFTP_DATASET_FOLDER = os.environ.get("NRSC_DATASET_FOLDER", "")

CONNECT_TIMEOUT = 25
SOCKET_TIMEOUT = 15

_default_pi_proc = (
    Path("/home/pi4b/PiProjects/crop_seg/processed_local")
    if Path("/home/pi4b").exists()
    else Path(__file__).resolve().parent / "processed_local"
)
LOCAL_PROCESSED_ROOT = Path(os.environ.get("NRSC_LOCAL_PROCESSED_DIR", str(_default_pi_proc)))

REMOTE_PROCESSED_SUBFOLDERS = {
    "segmentation": "segmentation_output",
    "ndvi":         "ndvi_output",
    "ndre":         "ndre_output",
    "mosaic":       "mosaic_output",
    "orthomosaic":  "orthomosaic_output",
}


# ==============================================================================
# 2. HELPERS
# ==============================================================================
def natural_key(s: str) -> List[Any]:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]


def read_json_quiet(path: Path) -> Optional[dict]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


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


def _is_file_ready(fp: Path, settle_s: float = 0.15) -> bool:
    try:
        st = fp.stat()
        return st.st_size > 0 and (time.time() - st.st_mtime) >= settle_s
    except OSError:
        return False


def _is_script1_finished(session_dir: Optional[Path]) -> bool:
    if session_dir is None or not session_dir.is_dir():
        return False
    if (session_dir / "PROCESSING_DONE").is_file():
        return True
    st_data = read_json_quiet(session_dir / "live_state.json") or {}
    return bool(st_data.get("script1_finished"))


# ==============================================================================
# 3. SFTP CONNECTOR & PRIORITIZED BACKGROUND UPLOADER
# ==============================================================================
def connect_sftp(username: str, password: str) -> Tuple[paramiko.SSHClient, paramiko.SFTPClient]:
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(
        hostname=SFTP_HOST,
        port=SFTP_PORT,
        username=username,
        password=password,
        timeout=CONNECT_TIMEOUT,
        banner_timeout=CONNECT_TIMEOUT,
        auth_timeout=CONNECT_TIMEOUT,
    )
    sftp = ssh.open_sftp()
    sftp.get_channel().settimeout(SOCKET_TIMEOUT)
    return ssh, sftp


def create_remote_directory(sftp: paramiko.SFTPClient, remote_path: str):
    current = ""
    for part in remote_path.strip("/").split("/"):
        current += "/" + part
        try:
            sftp.stat(current)
        except IOError:
            sftp.mkdir(current)


def _resolve_remote_parent(sftp: paramiko.SFTPClient) -> str:
    for c in ("/upload/Transmit_complete_data", "Transmit_complete_data", "/Transmit_complete_data"):
        try:
            sftp.stat(c)
            return c
        except Exception:
            continue
    try:
        create_remote_directory(sftp, "/upload/Transmit_complete_data")
        return "/upload/Transmit_complete_data"
    except Exception:
        create_remote_directory(sftp, "Transmit_complete_data")
        return "Transmit_complete_data"


def resolve_remote_base(sftp: paramiko.SFTPClient) -> str:
    parent = _resolve_remote_parent(sftp)
    return posixpath.join(parent, SFTP_DATASET_FOLDER) if SFTP_DATASET_FOLDER else parent


class BackgroundSFTPUploader:
    """Multi-worker SFTP uploader with priority queue and atomic .part uploads."""

    def __init__(self, username: str, password: str, num_workers: int = 3):
        self.username = username
        self.password = password
        self.num_workers = num_workers
        self.queue: queue.PriorityQueue = queue.PriorityQueue()
        self.stop_event = threading.Event()
        self.threads: List[threading.Thread] = []
        self._lock = threading.Lock()
        self._seq = 0
        self._known_dirs = set()
        self._latest: Dict[str, int] = {}
        self._pending: Dict[str, int] = {}
        self._target_locks: Dict[str, threading.Lock] = {}
        self.transferred_count = 0
        self.failed_count = 0

    def start(self, known_dirs: Optional[Iterable[str]] = None):
        if known_dirs:
            self._known_dirs.update(known_dirs)
        for w in range(self.num_workers):
            t = threading.Thread(target=self._worker, name=f"SFTP-Worker-{w}", daemon=True)
            t.start()
            self.threads.append(t)

    def enqueue(
        self,
        local_path: Path,
        remote_target: str,
        priority: int = 1,
        group: str = "",
        latest_key: Optional[str] = None,
        on_done: Optional[Callable[[bool], None]] = None,
    ):
        with self._lock:
            self._seq += 1
            seq = self._seq
            if latest_key:
                self._latest[latest_key] = seq
            self._pending[group] = self._pending.get(group, 0) + 1
        self.queue.put((priority, seq, str(local_path), remote_target, group, latest_key, on_done))

    def pending(self, group: Optional[str] = None) -> int:
        with self._lock:
            return sum(self._pending.values()) if group is None else self._pending.get(group, 0)

    def wait_group(self, group: Optional[str] = None, timeout: Optional[float] = None) -> bool:
        t0 = time.time()
        while self.pending(group) > 0:
            if timeout is not None and time.time() - t0 > timeout:
                return False
            time.sleep(0.5)
        return True

    def _target_lock(self, remote: str) -> threading.Lock:
        with self._lock:
            return self._target_locks.setdefault(remote, threading.Lock())

    def _ensure_dir(self, sftp, remote_dir: str):
        with self._lock:
            known = remote_dir in self._known_dirs
        if known:
            return
        try:
            sftp.stat(remote_dir)
        except IOError:
            try:
                create_remote_directory(sftp, remote_dir)
            except IOError:
                sftp.stat(remote_dir)
        with self._lock:
            self._known_dirs.add(remote_dir)

    def _worker(self):
        ssh = sftp = None
        while not self.stop_event.is_set() or not self.queue.empty():
            try:
                priority, seq, local, remote, group, latest_key, on_done = self.queue.get(timeout=0.5)
            except queue.Empty:
                continue

            ok, skipped = False, False
            for attempt in range(1, 6):
                try:
                    if sftp is None:
                        ssh, sftp = connect_sftp(self.username, self.password)
                    with self._target_lock(remote):
                        if latest_key and self._latest.get(latest_key) != seq:
                            skipped = ok = True
                            break
                        if not Path(local).exists():
                            skipped = ok = True
                            break
                        self._ensure_dir(sftp, posixpath.dirname(remote))
                        tmp = remote + ".part"
                        sftp.put(local, tmp, confirm=False)
                        try:
                            sftp.posix_rename(tmp, remote)
                        except (IOError, AttributeError):
                            try:
                                sftp.remove(remote)
                            except IOError:
                                pass
                            sftp.rename(tmp, remote)
                    ok = True
                    break
                except Exception as e:
                    print(f"  [SFTP] {Path(local).name}: attempt {attempt} failed ({e.__class__.__name__}: {e})")
                    try:
                        if ssh:
                            ssh.close()
                    except Exception:
                        pass
                    ssh = sftp = None
                    time.sleep(min(10, 2 * attempt))

            if ok and not skipped and priority >= 1:
                try:
                    print(
                        f"  [SFTP TX] {Path(local).name} ({os.path.getsize(local) / 1024:.1f} KB) "
                        f"| {self.queue.qsize()} queued"
                    )
                except OSError:
                    pass

            with self._lock:
                self._pending[group] = max(0, self._pending.get(group, 1) - 1)
                if ok:
                    self.transferred_count += 1
                else:
                    self.failed_count += 1

            if on_done:
                try:
                    on_done(ok and not skipped)
                except Exception:
                    pass
            self.queue.task_done()

        try:
            if ssh:
                ssh.close()
        except Exception:
            pass

    def close(self, drain_timeout: float = 30.0):
        self.wait_group(None, timeout=drain_timeout)
        self.stop_event.set()
        for t in self.threads:
            t.join(timeout=3.0)


# ==============================================================================
# 4. MAIN POLLING & UPLOAD LOOP
# ==============================================================================
def main():
    ap = argparse.ArgumentParser(
        description="Script 5: Poll Pi processed folder and upload to SFTP until Script 1 finishes"
    )
    ap.add_argument("--out-root", default=str(LOCAL_PROCESSED_ROOT), help="root folder containing processed sessions")
    ap.add_argument("--session", default="", help="specific session timestamp folder name (default: newest)")
    ap.add_argument("--poll-interval", type=float, default=0.5, help="seconds between folder polls")
    ap.add_argument("--workers", type=int, default=3, help="parallel SFTP upload workers")
    args, _ = ap.parse_known_args()

    password = SFTP_PASSWORD
    if not password:
        try:
            password = getpass.getpass(f"Enter SFTP password for '{SFTP_USERNAME}': ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nAborted.")
            return

    out_root = Path(args.out_root)
    t_tx_start = time.perf_counter()

    session_dir: Optional[Path] = None
    while True:
        session_dir = (out_root / args.session) if args.session else find_latest_local_session(out_root)
        if session_dir and session_dir.is_dir():
            break
        print(f"[POLL] Waiting for Script 1 processed session folder under {out_root}...")
        time.sleep(max(0.5, args.poll_interval))

    session = session_dir.name
    ssh, sftp = connect_sftp(SFTP_USERNAME, password)
    base = resolve_remote_base(sftp)
    remote_proc = posixpath.join(base, "processed", session)
    create_remote_directory(sftp, remote_proc)

    present_subfolders = [
        sub for sub in REMOTE_PROCESSED_SUBFOLDERS.values()
        if (session_dir / sub).is_dir()
    ]
    if not present_subfolders:
        present_subfolders = [
            REMOTE_PROCESSED_SUBFOLDERS["segmentation"],
            REMOTE_PROCESSED_SUBFOLDERS["mosaic"],
            REMOTE_PROCESSED_SUBFOLDERS["orthomosaic"],
        ]

    for sub in present_subfolders:
        create_remote_directory(sftp, posixpath.join(remote_proc, sub))
    sftp.close()
    ssh.close()

    uploader = BackgroundSFTPUploader(SFTP_USERNAME, password, num_workers=max(1, args.workers))
    uploader.start(known_dirs=[remote_proc] + [posixpath.join(remote_proc, s) for s in present_subfolders])

    uploaded_sigs: Dict[str, Tuple[int, float]] = {}
    per_file_latencies: List[Dict[str, Any]] = []
    lat_lock = threading.Lock()
    queued_count = 0
    total_bytes = 0

    def _record_latency(fp_path: Path, fsize: int, t_enq: float, ok: bool):
        if not ok:
            return
        lat_s = max(1e-6, time.perf_counter() - t_enq)
        lat_ms = lat_s * 1000.0
        rate_mbps = (fsize * 8.0 / 1e6) / lat_s
        rate_mbs = (fsize / 1e6) / lat_s
        with lat_lock:
            per_file_latencies.append({
                "file": fp_path.name,
                "size_mb": round(fsize / 1e6, 2),
                "latency_s": round(lat_s, 3),
                "latency_ms": round(lat_ms, 0),
                "rate_mbps": round(rate_mbps, 2),
                "rate_mbytes_per_s": round(rate_mbs, 2),
            })
        print(
            f"  [LATENCY] {fp_path.name} | {fsize / 1e6:5.2f} MB | "
            f"{lat_ms:6.0f} ms ({lat_s:.3f}s) | {rate_mbps:6.2f} Mbps | {rate_mbs:5.2f} MB/s"
        )

    print(f"[SFTP POLL] Polling {session_dir} -> {remote_proc} until Script 1 finishes...")

    try:
        while True:
            s1_done = _is_script1_finished(session_dir)

            # Dynamically pick up newly created subfolders (e.g. ndvi_output / ndre_output on Capture 1)
            for sub in REMOTE_PROCESSED_SUBFOLDERS.values():
                if (session_dir / sub).is_dir() and sub not in present_subfolders:
                    present_subfolders.append(sub)

            for sub in present_subfolders:
                sub_local = session_dir / sub
                if sub_local.is_dir():
                    for fp in sorted(sub_local.iterdir(), key=lambda p: natural_key(p.name)):
                        if not fp.is_file() or fp.name.startswith(".") or fp.name.endswith(".tmp"):
                            continue
                        if not s1_done and not _is_file_ready(fp):
                            continue
                        try:
                            st = fp.stat()
                        except OSError:
                            continue
                        sig = (st.st_size, getattr(st, "st_mtime_ns", st.st_mtime))
                        rel_key = f"{sub}/{fp.name}"
                        if uploaded_sigs.get(rel_key) != sig:
                            uploaded_sigs[rel_key] = sig
                            total_bytes += st.st_size
                            t_enq = time.perf_counter()
                            f_sz = st.st_size
                            f_ref = fp
                            uploader.enqueue(
                                fp,
                                posixpath.join(remote_proc, sub, fp.name),
                                priority=1,
                                group="proc_img",
                                on_done=lambda ok, p=f_ref, sz=f_sz, t0=t_enq: _record_latency(p, sz, t0, ok),
                            )
                            queued_count += 1

            # Ensure all queued images (including orthomosaic_preview.jpg) finish before final live_state.json
            if s1_done:
                uploader.wait_group("proc_img")

            for meta_name, meta_prio in (("capture_poses.json", 0), ("live_state.json", 2)):
                mp = session_dir / meta_name
                if mp.is_file():
                    try:
                        st = mp.stat()
                    except OSError:
                        continue
                    sig = (st.st_size, getattr(st, "st_mtime_ns", st.st_mtime))
                    if uploaded_sigs.get(meta_name) != sig:
                        uploaded_sigs[meta_name] = sig
                        total_bytes += st.st_size
                        uploader.enqueue(
                            mp,
                            posixpath.join(remote_proc, meta_name),
                            priority=meta_prio,
                            group="proc_meta",
                            latest_key=meta_name,
                        )
                        queued_count += 1

            if s1_done:
                uploader.wait_group("proc_meta")
                break

            time.sleep(max(0.25, args.poll_interval))
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        uploader.close(drain_timeout=30.0)
        elapsed_tx = max(1e-6, time.perf_counter() - t_tx_start)
        eff_mbps = (total_bytes * 8.0 / 1e6) / elapsed_tx
        eff_mbs = (total_bytes / 1e6) / elapsed_tx
        print(f"[SFTP] Uploaded {uploader.transferred_count} file(s) (failed: {uploader.failed_count}) to {remote_proc}")
        print("\n" + "=" * 80)
        print(f" [SCRIPT 5 SFTP TRANSMISSION LATENCY REPORT] Session: {session}")
        print(f"   Destination     : {remote_proc}")
        print(f"   Files Uploaded  : {len(per_file_latencies)} / {queued_count} ({total_bytes / 1e6:.2f} MB total) | Workers: {args.workers}")
        print(f"   Wall Batch Time : {elapsed_tx:.3f} s (overall: {eff_mbps:.2f} Mbps / {eff_mbs:.2f} MB/s)")
        if per_file_latencies:
            lats = [x["latency_s"] for x in per_file_latencies]
            avg_l = sum(lats) / len(lats)
            print(f"   Per-File Time   : Avg {avg_l:.3f} s ({avg_l * 1000:.0f} ms) | Min {min(lats):.3f} s | Max {max(lats):.3f} s")
            print("-" * 80)
            print(f"   {'File Name':<42} | {'Size':>8} | {'Latency (ms / s)':<19} | {'Speed (Mbps | MB/s)'}")
            print("-" * 80)
            for rec in per_file_latencies:
                ms_str = f"{int(rec['latency_ms']):>5d} ms ({rec['latency_s']:.3f}s)"
                spd_str = f"{rec['rate_mbps']:>6.2f} Mbps | {rec['rate_mbytes_per_s']:>5.2f} MB/s"
                print(f"   {rec['file']:<42} | {rec['size_mb']:>5.2f} MB | {ms_str:<19} | {spd_str}")
        print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
