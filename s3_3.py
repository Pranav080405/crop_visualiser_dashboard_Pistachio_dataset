r"""
================================================================================
SCRIPT 3 - RAW IMAGE UPLOADER (Buffered captures -> NRSC SFTP server)
================================================================================
Sends every raw Sequoia file (RGB .JPG + REG/RED/NIR/GRE .TIF) or RGB-only image
from the buffered image folder to:
        <Transmit_complete_data>/raw/<session>/

  * Resumable: files already on the server with the same size are skipped.
  * Safe: each file goes to '<name>.part' and is renamed when complete.
  * Progress: raw_progress.json is written locally and uploaded to
    <Transmit_complete_data>/processed/<session>/raw_progress.json.

Usage:
    python script3_raw_uploader.py
    python script3_raw_uploader.py --session 23-11-26_16-00-00 --folder /path/to/images
    python script3_raw_uploader.py --workers 2 --max-mbps 8
================================================================================
"""
import argparse
import getpass
import json
import os
import posixpath
import queue
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import paramiko

# ==============================================================================
# CONFIGURATION
# ==============================================================================
SFTP_HOST = os.environ.get("NRSC_SFTP_HOST", "ftp5.nrsc.gov.in")
SFTP_PORT = int(os.environ.get("NRSC_SFTP_PORT", "22"))
SFTP_USERNAME = "hrdpg_nrsc"
SFTP_PASSWORD = os.environ.get("NRSC_SFTP_PASSWORD", "HrDp&#2025")

_default_in = Path("/home/pi4b/PiProjects/crop_seg/pistachio_dataset/images_nadir_RGB")
LOCAL_FOLDER = Path(os.environ.get("SEQUOIA_IMAGE_DIR", str(_default_in)))


def resolve_writable_dir(preferred: Path, fallback: Path) -> Path:
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        return preferred
    except (PermissionError, OSError):
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


_default_out = Path(__file__).resolve().parent / "Sequoia_Processed_Outputs"
LOCAL_OUTPUT_DIR = resolve_writable_dir(
    Path(os.environ.get("SEQUOIA_OUTPUT_DIR", str(_default_out))),
    _default_out,
)
MISSION_FILE = LOCAL_OUTPUT_DIR / "mission.json"
RAW_PROGRESS_FILE = LOCAL_OUTPUT_DIR / "raw_progress.json"

CONNECT_TIMEOUT = 25
SOCKET_TIMEOUT = 60
RAW_REGEX = re.compile(r"^.+_(RGB|REG|RED|NIR|GRE)\.(jpg|jpeg|tif|tiff)$", re.IGNORECASE)
RGB_ONLY_REGEX = re.compile(r"^.+\.(jpg|jpeg|png|tif|tiff)$", re.IGNORECASE)


def natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]


def connect_sftp(password: str):
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(
        hostname=SFTP_HOST,
        port=SFTP_PORT,
        username=SFTP_USERNAME,
        password=password,
        timeout=CONNECT_TIMEOUT,
        banner_timeout=CONNECT_TIMEOUT,
        auth_timeout=CONNECT_TIMEOUT,
        look_for_keys=False,
        allow_agent=False,
    )
    transport = ssh.get_transport()
    if transport is not None:
        transport.set_keepalive(20)
    sftp = ssh.open_sftp()
    sftp.get_channel().settimeout(SOCKET_TIMEOUT)
    return ssh, sftp


def create_remote_directory(sftp, remote_path: str):
    current = ""
    for part in remote_path.strip("/").split("/"):
        current += "/" + part
        try:
            sftp.stat(current)
        except IOError:
            try:
                sftp.mkdir(current)
            except IOError:
                sftp.stat(current)


def resolve_remote_base(sftp) -> str:
    """Resolve directly to Transmit_complete_data (no Parrot dataset subfolder)."""
    for c in ("/upload/Transmit_complete_data", "Transmit_complete_data", "/Transmit_complete_data"):
        try:
            sftp.stat(c)
            return c
        except Exception:
            continue
    create_remote_directory(sftp, "/upload/Transmit_complete_data")
    return "/upload/Transmit_complete_data"


def write_json_atomic(path: Path, data: dict):
    tmp = Path(str(path) + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    for _ in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.1)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


class RawUploader:
    def __init__(self, password: str, session: str, files: List[Path], workers: int, max_mbps: float):
        self.password = password
        self.session = session
        self.files = files
        self.workers = workers
        self.max_bps = (max_mbps * 1e6 / 8.0) if max_mbps > 0 else 0.0
        self.total_files = len(files)
        self.total_bytes = sum(f.stat().st_size for f in files)
        self.lock = threading.Lock()
        self.files_done = 0
        self.bytes_done = 0
        self.skipped = 0
        self.failed_files = 0
        self.inflight: Dict[str, int] = {}
        self.failed: List[str] = []
        self.per_image_latencies: List[Dict[str, Any]] = []
        self.t0 = time.time()
        self.t_wall_start = time.perf_counter()
        self.q: "queue.Queue[Path]" = queue.Queue()
        for f in files:
            self.q.put(f)

    def snapshot(self, done: bool) -> dict:
        with self.lock:
            sent = self.bytes_done + sum(self.inflight.values())
            el = max(1e-6, time.time() - self.t0)
            rate = sent / el / 1e6 * 8.0
            return {
                "session": self.session,
                "files_done": self.files_done,
                "total_files": self.total_files,
                "bytes_done": sent,
                "total_bytes": self.total_bytes,
                "skipped_existing": self.skipped,
                "failed_files": self.failed_files,
                "rate_mbps": round(rate, 2),
                "done": done,
                "updated": datetime.now().isoformat(timespec="seconds"),
            }

    def _upload_one(self, sftp, local: Path, remote: str, wid: int):
        size = local.stat().st_size
        try:
            if sftp.stat(remote).st_size == size:
                with self.lock:
                    self.files_done += 1
                    self.bytes_done += size
                    self.skipped += 1
                return
        except IOError:
            pass

        start = time.perf_counter()
        key = f"{wid}:{local.name}"

        def cb(sent, total):
            with self.lock:
                self.inflight[key] = sent
            if self.max_bps:
                per_worker = self.max_bps / self.workers
                ahead = sent / per_worker - (time.time() - start)
                if ahead > 0:
                    time.sleep(min(ahead, 2.0))

        tmp = remote + ".part"
        try:
            sftp.put(str(local), tmp, callback=cb, confirm=True)
            try:
                sftp.posix_rename(tmp, remote)
            except (IOError, AttributeError):
                try:
                    sftp.remove(remote)
                except IOError:
                    pass
                sftp.rename(tmp, remote)
        finally:
            with self.lock:
                self.inflight.pop(key, None)

        img_latency_s = max(1e-6, time.perf_counter() - start)
        img_latency_ms = img_latency_s * 1000.0
        img_mbps = (size * 8.0 / 1e6) / img_latency_s
        img_mbytes_per_s = (size / 1e6) / img_latency_s
        with self.lock:
            self.files_done += 1
            self.bytes_done += size
            self.per_image_latencies.append({
                "file": local.name,
                "size_mb": round(size / 1e6, 2),
                "latency_s": round(img_latency_s, 3),
                "latency_ms": round(img_latency_ms, 0),
                "rate_mbps": round(img_mbps, 2),
                "rate_mbytes_per_s": round(img_mbytes_per_s, 2),
                "worker": wid,
            })
        print(
            f"  [LATENCY] {local.name} | {size / 1e6:5.2f} MB | "
            f"{img_latency_ms:6.0f} ms ({img_latency_s:.3f}s) | "
            f"{img_mbps:6.2f} Mbps | {img_mbytes_per_s:5.2f} MB/s (W{wid})"
        )

    def _worker(self, wid: int, remote_dir: str):
        ssh = sftp = None
        while True:
            try:
                local = self.q.get_nowait()
            except queue.Empty:
                break
            ok = False
            for attempt in range(1, 7):
                try:
                    if sftp is None:
                        ssh, sftp = connect_sftp(self.password)
                    self._upload_one(sftp, local, posixpath.join(remote_dir, local.name), wid)
                    ok = True
                    break
                except Exception as e:
                    print(f"  [W{wid}] {local.name}: attempt {attempt} failed ({e.__class__.__name__}: {e})")
                    try:
                        if ssh:
                            ssh.close()
                    except Exception:
                        pass
                    ssh = sftp = None
                    time.sleep(min(30, 3 * attempt))
            if not ok:
                with self.lock:
                    self.failed_files += 1
                    self.failed.append(local.name)
        try:
            if ssh:
                ssh.close()
        except Exception:
            pass

    def run(self, remote_dir: str, remote_progress: str):
        threads = [
            threading.Thread(target=self._worker, args=(i, remote_dir), daemon=True)
            for i in range(self.workers)
        ]
        for t in threads:
            t.start()

        mon_ssh = mon_sftp = None
        last_print = 0.0
        while True:
            alive = any(t.is_alive() for t in threads)
            snap = self.snapshot(done=not alive and self.failed_files == 0)
            write_json_atomic(RAW_PROGRESS_FILE, snap)
            try:
                if mon_sftp is None:
                    mon_ssh, mon_sftp = connect_sftp(self.password)
                tmp = remote_progress + ".part"
                with mon_sftp.open(tmp, "w") as fh:
                    fh.write(json.dumps(snap))
                try:
                    mon_sftp.posix_rename(tmp, remote_progress)
                except (IOError, AttributeError):
                    try:
                        mon_sftp.remove(remote_progress)
                    except IOError:
                        pass
                    mon_sftp.rename(tmp, remote_progress)
            except Exception:
                try:
                    if mon_ssh:
                        mon_ssh.close()
                except Exception:
                    pass
                mon_ssh = mon_sftp = None

            if time.time() - last_print > 10 or not alive:
                pct = 100.0 * snap["bytes_done"] / max(1, snap["total_bytes"])
                print(
                    f"[RAW] {snap['files_done']}/{snap['total_files']} files | {pct:5.1f}% | "
                    f"{snap['bytes_done'] / 1e6:.0f}/{snap['total_bytes'] / 1e6:.0f} MB | "
                    f"{snap['rate_mbps']:.1f} Mbit/s | skipped {snap['skipped_existing']}"
                )
                last_print = time.time()

            if not alive:
                break
            time.sleep(4.0)

        try:
            if mon_ssh:
                mon_ssh.close()
        except Exception:
            pass
        return self.failed_files == 0


def main():
    ap = argparse.ArgumentParser(description="Script 3: Raw image SFTP uploader")
    ap.add_argument("--session", help="session folder name; skips timestamp generation")
    ap.add_argument("--folder", help="folder with the raw captures (default: from mission.json / config)")
    ap.add_argument("--workers", type=int, default=3, help="parallel SFTP connections (default 3)")
    ap.add_argument("--max-mbps", type=float, default=0.0, help="cap total throughput in Mbit/s (0 = unlimited)")
    args, _ = ap.parse_known_args()

    password = SFTP_PASSWORD
    if not password:
        try:
            password = getpass.getpass(f"Enter SFTP password for '{SFTP_USERNAME}': ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nAborted.")
            return 1

    try:
        if args.session:
            session = args.session
            folder = Path(args.folder or str(LOCAL_FOLDER))
        else:
            session = datetime.now().strftime("%d-%m-%y_%H-%M-%S")
            folder = Path(args.folder or str(LOCAL_FOLDER))
            if MISSION_FILE.is_file():
                try:
                    m_data = json.loads(MISSION_FILE.read_text(encoding="utf-8"))
                    if not args.folder and m_data.get("image_folder"):
                        folder = Path(m_data["image_folder"])
                except Exception:
                    pass
    except KeyboardInterrupt:
        print("\nAborted.")
        return 1

    raw_files = (
        sorted(
            (p for p in folder.iterdir() if p.is_file() and RAW_REGEX.match(p.name)),
            key=lambda p: natural_key(p.name),
        )
        if folder.is_dir()
        else []
    )
    if raw_files:
        files = raw_files
        has_ms = any(re.search(r"_(REG|RED|NIR|GRE)\.", p.name, re.IGNORECASE) for p in raw_files)
        dataset_kind = "Multispectral" if has_ms else "RGB"
    else:
        files = (
            sorted(
                (
                    p for p in folder.iterdir()
                    if p.is_file()
                    and not p.name.startswith(".")
                    and RGB_ONLY_REGEX.match(p.name)
                    and p.stat().st_size > 10_000
                ),
                key=lambda p: natural_key(p.name),
            )
            if folder.is_dir()
            else []
        )
        dataset_kind = "RGB-only"

    if not files:
        print(f"[ERROR] No dataset files found in {folder}")
        return 1

    print("=" * 80)
    print(
        f" RAW UPLOAD  session {session}\n"
        f" folder  {folder}\n"
        f" mode    {dataset_kind}\n"
        f" files   {len(files)} ({sum(f.stat().st_size for f in files) / 1e6:.0f} MB)  workers {args.workers}"
        + (f"  cap {args.max_mbps} Mbit/s" if args.max_mbps else "")
    )
    print("=" * 80)

    ssh, sftp = connect_sftp(password)
    base = resolve_remote_base(sftp)
    remote_dir = posixpath.join(base, "raw", session)
    remote_progress = posixpath.join(base, "processed", session, "raw_progress.json")
    create_remote_directory(sftp, remote_dir)
    create_remote_directory(sftp, posixpath.dirname(remote_progress))
    ssh.close()
    print(f"[SFTP] Uploading to {remote_dir}")

    up = RawUploader(password, session, files, max(1, args.workers), args.max_mbps)
    try:
        ok = up.run(remote_dir, remote_progress)
    except KeyboardInterrupt:
        print("\nInterrupted - run again to resume (finished files are skipped).")
        return 2

    if up.per_image_latencies:
        wall_batch_s = max(1e-6, time.perf_counter() - up.t_wall_start)
        uploaded_bytes = sum(x["size_mb"] * 1e6 for x in up.per_image_latencies)
        eff_mbps = (uploaded_bytes * 8.0 / 1e6) / wall_batch_s
        eff_mbytes_s = (uploaded_bytes / 1e6) / wall_batch_s
        lats = [x["latency_s"] for x in up.per_image_latencies]
        avg_l = sum(lats) / len(lats)
        print("\n" + "=" * 80)
        print(f" [RAW UPLOAD LATENCY REPORT] Session: {session}")
        print(f"   Destination     : {remote_dir}")
        print(f"   Files Uploaded  : {len(up.per_image_latencies)} / {len(files)} ({uploaded_bytes / 1e6:.2f} MB total) | Workers: {args.workers}")
        print(f"   Wall Batch Time : {wall_batch_s:.3f} s (overall: {eff_mbps:.2f} Mbps / {eff_mbytes_s:.2f} MB/s)")
        print(f"   Per-File Time   : Avg {avg_l:.3f} s ({avg_l * 1000:.0f} ms) | Min {min(lats):.3f} s | Max {max(lats):.3f} s")
        print("-" * 80)
        print(f"   {'File Name':<42} | {'Size':>8} | {'Latency (ms / s)':<19} | {'Speed (Mbps | MB/s)'}")
        print("-" * 80)
        for rec in up.per_image_latencies:
            ms_str = f"{int(rec['latency_ms']):>5d} ms ({rec['latency_s']:.3f}s)"
            spd_str = f"{rec['rate_mbps']:>6.2f} Mbps | {rec['rate_mbytes_per_s']:>5.2f} MB/s"
            print(f"   {rec['file']:<42} | {rec['size_mb']:>5.2f} MB | {ms_str:<19} | {spd_str}")
        print("=" * 80)

    if ok:
        print("\n[SUCCESS] All raw files are on the server.")
        return 0
    print(f"\n[INCOMPLETE] {up.failed_files} file(s) failed: {', '.join(up.failed[:10])}. Run again to retry.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
