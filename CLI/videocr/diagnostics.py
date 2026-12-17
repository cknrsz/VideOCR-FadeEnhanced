"""Structured diagnostic logging, run directory management, and safe retention cleanup."""
from __future__ import annotations

import atexit
import datetime
import json
import os
import platform
import shutil
import stat
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import IO, Any

try:
    import psutil  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover
    psutil = None

if os.name == 'nt':
    import msvcrt
else:  # pragma: no cover
    import fcntl

LOG_FORMAT_VERSION = '1.0.0'
SCHEMA_VERSION = 1
MANAGED_BY = 'videocr_diagnostics'
MANAGED_RUNS_SUBDIR = 'managed_runs'
RUN_MANIFEST_NAME = '.videocr_run.json'
ACTIVE_LOCK_NAME = 'active.lock'
CLEANUP_LOCK_NAME = '.cleanup.lock'
DEFAULT_RETENTION_COUNT = 3
VALID_LOG_LEVELS = ('off', 'basic', 'enhanced')

_GPU_INFO_CACHE: dict[str, Any] | None = None
_GPU_INFO_CHECKED = False


def _json_default(obj: Any) -> Any:
    if hasattr(obj, 'tolist'):
        return obj.tolist()
    if hasattr(obj, 'item'):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, set):
        return sorted(obj)
    if isinstance(obj, tuple):
        return list(obj)
    raise TypeError(f'Object of type {type(obj).__name__} is not JSON serializable')


def resolve_log_level(log_level: str | None, save_ocr_images: bool) -> str:
    """Resolve effective log level while preserving legacy save_ocr_images semantics."""
    if log_level is not None:
        normalized = log_level.strip().lower()
        if normalized not in VALID_LOG_LEVELS:
            raise ValueError(f"Invalid log_level '{log_level}'. Must be one of: {', '.join(VALID_LOG_LEVELS)}.")
        return normalized
    return 'enhanced' if save_ocr_images else 'off'


def _is_reparse_or_symlink(path: Path) -> bool:
    """Return True if path is a symlink, Windows junction, or any reparse point."""
    try:
        if path.is_symlink():
            return True
        st = os.lstat(path)
        if stat.S_ISLNK(st.st_mode):
            return True
        attrs = getattr(st, 'st_file_attributes', 0)
        reparse_flag = getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x0400)
        if attrs & reparse_flag:
            return True
    except OSError:
        return True
    return False


def _safe_rmtree_no_reparse(target: Path, allowed_root: Path) -> bool:
    """Remove a managed run directory without ever following symlinks or junctions."""
    try:
        resolved_root = allowed_root.resolve()
        if _is_reparse_or_symlink(allowed_root) or _is_reparse_or_symlink(target):
            return False
        if target.parent.resolve() != resolved_root:
            return False
        if not target.is_dir():
            return False

        # Walk bottom-up with followlinks=False so reparse points inside are never traversed.
        for current_root, dirs, files in os.walk(target, topdown=False, followlinks=False):
            root_path = Path(current_root)
            if _is_reparse_or_symlink(root_path):
                return False
            for fname in files:
                fpath = root_path / fname
                try:
                    os.unlink(fpath)
                except PermissionError:
                    try:
                        os.chmod(fpath, stat.S_IWRITE)
                        os.unlink(fpath)
                    except OSError:
                        pass
                except OSError:
                    pass
            for dname in dirs:
                dpath = root_path / dname
                if _is_reparse_or_symlink(dpath):
                    # Unlink junction/symlink itself if possible, never descend into it.
                    try:
                        os.rmdir(dpath)
                    except OSError:
                        try:
                            os.unlink(dpath)
                        except OSError:
                            pass
                else:
                    try:
                        os.rmdir(dpath)
                    except OSError:
                        pass
        os.rmdir(target)
        return not target.exists()
    except OSError:
        return False


class _FileLock:
    """Non-blocking cross-platform OS file lock for active-run and cleanup coordination."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fp: IO[bytes] | None = None

    def acquire(self, *, blocking: bool = False, timeout_sec: float = 0.0) -> bool:
        deadline = time.monotonic() + max(0.0, timeout_sec)
        while True:
            if self._try_acquire_once():
                return True
            if not blocking or time.monotonic() >= deadline:
                return False
            time.sleep(0.05)

    def _try_acquire_once(self) -> bool:
        fp: IO[bytes] | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fp = open(self.path, 'a+b')
            fp.seek(0, os.SEEK_END)
            if fp.tell() == 0:
                fp.write(b'1')
                fp.flush()
            fp.seek(0)
            if os.name == 'nt':
                msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)
            else:  # pragma: no cover
                fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._fp = fp
            return True
        except OSError:
            if fp is not None:
                try:
                    fp.close()
                except OSError:
                    pass
            return False

    def release(self) -> None:
        fp = self._fp
        self._fp = None
        if fp is None:
            return
        try:
            fp.seek(0)
            if os.name == 'nt':
                msvcrt.locking(fp.fileno(), msvcrt.LK_UNLCK, 1)
            else:  # pragma: no cover
                fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            fp.close()
        except OSError:
            pass


def _process_create_time(pid: int | None = None) -> float | None:
    if psutil is None:
        return None
    try:
        proc = psutil.Process(pid or os.getpid())
        return float(proc.create_time())
    except Exception:
        return None


def _is_pid_same_instance_alive(pid: int | None, expected_create_time: float | None) -> bool | None:
    """Return True if process is definitely alive, False if definitely dead, None if uncertain."""
    if not pid or pid <= 0:
        return None
    if pid == os.getpid():
        return True
    if psutil is not None:
        try:
            proc = psutil.Process(pid)
            if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
                return False
            if expected_create_time is not None:
                actual = float(proc.create_time())
                return abs(actual - expected_create_time) < 2.0
            return None
        except psutil.NoSuchProcess:
            return False
        except Exception:
            return None
    return None


def _read_git_head() -> str | None:
    try:
        root = Path(__file__).resolve().parents[2]
        head_file = root / '.git' / 'HEAD'
        if not head_file.is_file():
            return None
        content = head_file.read_text(encoding='utf-8', errors='replace').strip()
        if content.startswith('ref:'):
            ref_rel = content.split(':', 1)[1].strip()
            ref_path = root / '.git' / ref_rel
            if ref_path.is_file():
                return f'{ref_rel}:{ref_path.read_text(encoding="utf-8", errors="replace").strip()[:12]}'
        return content[:12]
    except OSError:
        return None


def _read_software_version() -> str:
    try:
        root = Path(__file__).resolve().parents[2]
        ver_file = root / '_version.py'
        if ver_file.is_file():
            for line in ver_file.read_text(encoding='utf-8', errors='replace').splitlines():
                if '__version__' in line and '=' in line:
                    return line.split('=', 1)[1].strip().strip('"\'')
    except OSError:
        pass
    return 'unknown'


def _get_gpu_info(use_gpu: bool, paddleocr_path: str) -> dict[str, Any]:
    global _GPU_INFO_CACHE, _GPU_INFO_CHECKED
    info: dict[str, Any] = {
        'requested_gpu': use_gpu,
        'paddle_build_folder': os.path.basename(os.path.dirname(paddleocr_path)) if paddleocr_path else None,
    }
    if not use_gpu:
        return info
    if _GPU_INFO_CHECKED:
        if _GPU_INFO_CACHE is not None:
            info.update(_GPU_INFO_CACHE)
        return info
    _GPU_INFO_CHECKED = True
    try:
        res = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,driver_version,compute_cap,memory.total', '--format=csv,noheader'],
            capture_output=True, text=True, timeout=2.0, encoding='utf-8', errors='replace', check=True,
        )
        gpus = [line.strip() for line in res.stdout.splitlines() if line.strip()]
        if gpus:
            _GPU_INFO_CACHE = {'nvidia_gpus': gpus}
            info.update(_GPU_INFO_CACHE)
    except Exception:
        _GPU_INFO_CACHE = {}
    return info


def _current_rss_bytes() -> int | None:
    if psutil is None:
        return None
    try:
        mem = psutil.Process().memory_info()
        return int(getattr(mem, 'peak_wset', mem.rss))
    except Exception:
        return None


class _JsonlStream:
    """Line-buffered streaming JSONL writer that degrades safely on any I/O failure."""

    def __init__(self, path: Path, on_error: Any) -> None:
        self.path = path
        self._on_error = on_error
        self._fp: IO[str] | None = None
        self._failed = False
        self.bytes_written = 0
        self.records_written = 0
        self._lock = threading.Lock()
        try:
            self._fp = open(path, 'a', encoding='utf-8', buffering=1, newline='\n')
        except OSError as exc:
            self._failed = True
            self._on_error(f'Failed to open diagnostic stream {path.name}: {exc}')

    def write(self, payload: dict[str, Any]) -> bool:
        if self._failed or self._fp is None:
            return False
        try:
            line = json.dumps(payload, ensure_ascii=False, default=_json_default) + '\n'
            with self._lock:
                if self._failed or self._fp is None:
                    return False
                self._fp.write(line)
                self.bytes_written += len(line.encode('utf-8'))
                self.records_written += 1
            return True
        except (OSError, TypeError, ValueError) as exc:
            self._failed = True
            self._close_quietly()
            self._on_error(f'Failed writing {self.path.name}: {exc}')
            return False

    def flush(self) -> None:
        if self._failed or self._fp is None:
            return
        try:
            with self._lock:
                if self._fp is not None:
                    self._fp.flush()
        except OSError as exc:
            self._failed = True
            self._close_quietly()
            self._on_error(f'Failed flushing {self.path.name}: {exc}')

    def _close_quietly(self) -> None:
        fp = self._fp
        self._fp = None
        if fp is not None:
            try:
                fp.close()
            except OSError:
                pass

    def close(self) -> None:
        with self._lock:
            self._close_quietly()


def inspect_managed_run(run_dir: Path, *, current_run_id: str | None = None) -> dict[str, Any] | None:
    """Validate ownership and active status of a candidate run directory.

    Returns metadata dict if directory is reliably owned by VideOCR diagnostics;
    returns None if directory is foreign, corrupted, or symlink/junction.
    """
    if not run_dir.is_dir() or _is_reparse_or_symlink(run_dir):
        return None
    manifest_path = run_dir / RUN_MANIFEST_NAME
    if not manifest_path.is_file() or _is_reparse_or_symlink(manifest_path):
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if not isinstance(manifest, dict):
        return None
    if manifest.get('managed_by') != MANAGED_BY or not isinstance(manifest.get('run_id'), str):
        return None
    if not isinstance(manifest.get('schema_version'), int):
        return None

    run_id = manifest['run_id']
    if current_run_id and run_id == current_run_id:
        return {'manifest': manifest, 'path': run_dir, 'ended': False, 'reason': 'current_run'}

    status = manifest.get('status')
    lock_path = run_dir / ACTIVE_LOCK_NAME
    if _is_reparse_or_symlink(lock_path):
        return {'manifest': manifest, 'path': run_dir, 'ended': False, 'reason': 'unsafe_lock_reparse'}

    probe = _FileLock(lock_path) if lock_path.exists() else None
    lock_held_by_other = False
    if probe is not None:
        if not probe.acquire(blocking=False):
            lock_held_by_other = True
        else:
            probe.release()

    if lock_held_by_other:
        return {'manifest': manifest, 'path': run_dir, 'ended': False, 'reason': 'active_lock_held'}

    if status in ('completed', 'failed', 'interrupted', 'abandoned'):
        return {'manifest': manifest, 'path': run_dir, 'ended': True, 'reason': f'status_{status}'}

    if status == 'running':
        # Only treat an unlocked 'running' entry as ended when process death is reliably confirmed.
        pid = manifest.get('pid')
        create_time = manifest.get('process_create_time')
        alive = _is_pid_same_instance_alive(pid, create_time)
        if alive is False and lock_path.exists():
            # Mark abandoned so future scans are immediate.
            try:
                manifest['status'] = 'abandoned'
                manifest['ended_at_iso'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                manifest['ended_at_epoch_ns'] = time.time_ns()
                manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
            except OSError:
                pass
            return {'manifest': manifest, 'path': run_dir, 'ended': True, 'reason': 'abandoned_dead_process'}
        return {'manifest': manifest, 'path': run_dir, 'ended': False, 'reason': 'running_or_unconfirmed'}

    return {'manifest': manifest, 'path': run_dir, 'ended': False, 'reason': 'unknown_status'}


def cleanup_managed_runs(
    log_root: str | Path,
    *,
    keep: int = DEFAULT_RETENTION_COUNT,
    current_run_id: str | None = None,
) -> dict[str, Any]:
    """Safely prune oldest ended runs under <log_root>/managed_runs, keeping the newest `keep`."""
    root = Path(log_root)
    managed_root = root / MANAGED_RUNS_SUBDIR
    report: dict[str, Any] = {
        'managed_root': str(managed_root),
        'kept_ended': [],
        'deleted': [],
        'skipped_active_or_unconfirmed': [],
        'errors': [],
    }
    if not managed_root.is_dir():
        return report
    if _is_reparse_or_symlink(root) or _is_reparse_or_symlink(managed_root):
        report['errors'].append('Refused cleanup: log root or managed_runs is a symlink/junction.')
        return report

    cleanup_lock = _FileLock(managed_root / CLEANUP_LOCK_NAME)
    if not cleanup_lock.acquire(blocking=True, timeout_sec=1.5):
        report['errors'].append('Cleanup skipped: another cleanup holds the lock.')
        return report

    try:
        ended: list[dict[str, Any]] = []
        for entry in list(managed_root.iterdir()):
            if entry.name == CLEANUP_LOCK_NAME:
                continue
            info = inspect_managed_run(entry, current_run_id=current_run_id)
            if info is None:
                # Foreign directory or file inside managed_runs: never touch.
                continue
            if info['ended']:
                ended.append(info)
            else:
                report['skipped_active_or_unconfirmed'].append({
                    'run_id': info['manifest'].get('run_id'),
                    'path': str(entry),
                    'reason': info['reason'],
                })

        ended.sort(
            key=lambda item: (
                int(item['manifest'].get('started_at_epoch_ns', 0)),
                int(item['manifest'].get('seq', 0)),
                str(item['manifest'].get('run_id', '')),
            ),
            reverse=True,
        )

        to_keep = ended[:max(0, keep)]
        to_delete = ended[max(0, keep):]
        report['kept_ended'] = [item['manifest'].get('run_id') for item in to_keep]

        for item in to_delete:
            candidate = item['path']
            run_id = item['manifest'].get('run_id')
            # Re-verify lock right before deletion to prevent TOCTOU with a starting/resuming check.
            recheck = inspect_managed_run(candidate, current_run_id=current_run_id)
            if recheck is None or not recheck['ended']:
                continue
            if _safe_rmtree_no_reparse(candidate, managed_root):
                report['deleted'].append({'run_id': run_id, 'path': str(candidate)})
            else:
                report['errors'].append(f'Failed to delete old run {run_id}')
    except OSError as exc:
        report['errors'].append(f'Cleanup scan error: {exc}')
    finally:
        cleanup_lock.release()
    return report


class DiagnosticLogger:
    """Manages one OCR task's diagnostic directory, streams, summary, and safe degradation."""

    def __init__(
        self,
        log_level: str,
        log_root: str | Path | None = None,
        *,
        managed_externally: bool = False,
        retention_count: int = DEFAULT_RETENTION_COUNT,
    ) -> None:
        self.log_level = resolve_log_level(log_level, False)
        self.enabled = self.log_level != 'off'
        self.is_basic = self.log_level == 'basic'
        self.is_enhanced = self.log_level == 'enhanced'
        self.managed_externally = managed_externally
        self.retention_count = retention_count

        self.run_id = ''
        self.log_root: Path | None = Path(log_root) if log_root else None
        self.run_dir: Path | None = None
        self.images_enabled = False
        self.degraded = False
        self.warnings: list[str] = []
        self.write_errors = 0

        self._started_ns = time.time_ns()
        self._started_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self._perf_start = time.perf_counter()
        self._lock_handle: _FileLock | None = None
        self._finalized = False
        self._write_ms = 0.0
        self._seq = 0
        self._id_lock = threading.Lock()
        self._id_counters: dict[str, int] = {}
        self._sub_ids: dict[int, str] = {}
        self._track_ids: dict[int, str] = {}

        self._events_stream: _JsonlStream | None = None
        self._subtitles_stream: _JsonlStream | None = None
        self._candidates_stream: _JsonlStream | None = None
        self._observations_stream: _JsonlStream | None = None
        self._ml_stream: _JsonlStream | None = None

        self.summary: dict[str, Any] = {
            'log_format_version': LOG_FORMAT_VERSION,
            'schema_version': SCHEMA_VERSION,
            'run_id': '',
            'log_level': self.log_level,
            'status': 'running',
            'started_at': self._started_iso,
            'ended_at': None,
            'software_version': _read_software_version(),
            'build_mode': 'compiled' if '__compiled__' in globals() else 'source',
            'git_head': _read_git_head(),
            'environment': {
                'os': platform.platform(),
                'python': sys.version.split()[0],
                'machine': platform.machine(),
                'cpu_count': os.cpu_count(),
                'pid': os.getpid(),
                'env_overrides': {
                    k: os.environ.get(k)
                    for k in ('VIDEOCR_REFINEMENT', 'VIDEOCR_VISIBILITY', 'VIDEOCR_HAYAI_HOME', 'VIDEOCR_LINE_MODE')
                    if os.environ.get(k) is not None
                },
            },
            'video': {},
            'models': {},
            'ml_boundary': {},
            'effective_config': {},
            'performance': {},
            'counts': {
                'frames_in_range': 0,
                'frames_sampled': 0,
                'frames_passed_change_gate': 0,
                'frames_empty_detection': 0,
                'frames_tight_ssim_filtered': 0,
                'raw_recognitions': 0,
                'initial_cues': 0,
                'merge_checks': 0,
                'merges_accepted': 0,
                'merges_rejected': 0,
                'split_events': 0,
                'deleted_events': 0,
                'refined_tracks': 0,
                'final_subtitles': 0,
            },
            'export': {},
            'warnings': self.warnings,
            'logging_health': {},
        }

        if self.enabled:
            self._initialize_storage()

    def _warn(self, message: str) -> None:
        self.write_errors += 1
        if len(self.warnings) < 50:
            self.warnings.append(message)
        if not self.degraded:
            self.degraded = True
            print(f'Warning: Diagnostic logging degraded ({message}). OCR will continue normally.', flush=True)

    def _initialize_storage(self) -> None:
        if self.log_root is None:
            self.log_root = Path('ocr_logs')
        try:
            if self.log_root.exists() and _is_reparse_or_symlink(self.log_root):
                raise OSError(f'Log root is a symlink/junction: {self.log_root}')
            managed_root = self.log_root / MANAGED_RUNS_SUBDIR
            managed_root.mkdir(parents=True, exist_ok=True)
            if _is_reparse_or_symlink(managed_root):
                raise OSError(f'Managed runs directory is a symlink/junction: {managed_root}')

            stamp = datetime.datetime.now().strftime('%Y%m%dT%H%M%S')
            short = uuid.uuid4().hex[:8]
            self.run_id = f'run_{stamp}_{short}'
            self.summary['run_id'] = self.run_id
            run_dir = managed_root / self.run_id
            run_dir.mkdir(parents=True, exist_ok=False)
            self.run_dir = run_dir

            lock = _FileLock(run_dir / ACTIVE_LOCK_NAME)
            if not lock.acquire(blocking=False):
                raise OSError('Could not acquire active run lock')
            self._lock_handle = lock

            manifest = {
                'schema_version': SCHEMA_VERSION,
                'log_format_version': LOG_FORMAT_VERSION,
                'managed_by': MANAGED_BY,
                'run_id': self.run_id,
                'log_level': self.log_level,
                'status': 'running',
                'started_at_iso': self._started_iso,
                'started_at_epoch_ns': self._started_ns,
                'ended_at_iso': None,
                'ended_at_epoch_ns': None,
                'seq': os.getpid(),
                'pid': os.getpid(),
                'ppid': os.getppid() if hasattr(os, 'getppid') else None,
                'process_create_time': _process_create_time(),
                'host': platform.node(),
            }
            (run_dir / RUN_MANIFEST_NAME).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
            self._write_summary_file()

            self._events_stream = _JsonlStream(run_dir / 'events.jsonl', self._warn)
            self._subtitles_stream = _JsonlStream(run_dir / 'subtitles.jsonl', self._warn)
            self._candidates_stream = _JsonlStream(run_dir / 'refinement_candidates.jsonl', self._warn)
            if self.is_enhanced:
                self._observations_stream = _JsonlStream(run_dir / 'observations.jsonl', self._warn)
                self.images_enabled = True

            atexit.register(self._atexit_finalize)
        except OSError as exc:
            self.run_dir = None
            self.images_enabled = False
            self._warn(str(exc))

    def _atexit_finalize(self) -> None:
        if not self._finalized:
            self.finalize(status='interrupted', error='Process exited before finalizing diagnostic session.')

    def next_id(self, prefix: str) -> str:
        with self._id_lock:
            n = self._id_counters.get(prefix, 0) + 1
            self._id_counters[prefix] = n
            return f'{prefix}-{n:05d}'

    def bind_subtitle_id(self, sub: Any, prefix: str = 'cue') -> str:
        key = id(sub)
        sid = self._sub_ids.get(key)
        if sid is None:
            sid = self.next_id(prefix)
            self._sub_ids[key] = sid
        return sid

    def get_subtitle_id(self, sub: Any) -> str | None:
        return self._sub_ids.get(id(sub))

    def bind_track_id(self, track: Any, zone: int) -> str:
        key = id(track)
        tid = self._track_ids.get(key)
        if tid is None:
            tid = self.next_id(f'z{zone}-trk')
            self._track_ids[key] = tid
        return tid

    def get_track_id(self, track: Any) -> str | None:
        return self._track_ids.get(id(track))

    def set_environment_and_config(
        self,
        *,
        video_props: dict[str, Any],
        models: dict[str, Any],
        effective_config: dict[str, Any],
        use_gpu: bool = False,
        paddleocr_path: str = '',
    ) -> None:
        if not self.enabled:
            return
        t0 = time.perf_counter()
        self.summary['environment']['gpu'] = _get_gpu_info(use_gpu, paddleocr_path)
        self.summary['video'].update(video_props)
        self.summary['models'].update(models)
        self.summary['effective_config'].update(effective_config)
        self._write_summary_file()
        self._write_ms += (time.perf_counter() - t0) * 1000

    def update_video_runtime(self, updates: dict[str, Any]) -> None:
        if not self.enabled:
            return
        self.summary['video'].update(updates)

    def update_performance(self, updates: dict[str, Any]) -> None:
        if not self.enabled:
            return
        self.summary['performance'].update(updates)

    def update_counts(self, updates: dict[str, Any]) -> None:
        if not self.enabled:
            return
        self.summary['counts'].update(updates)

    def set_export_summary(self, export_info: dict[str, Any]) -> None:
        if not self.enabled:
            return
        self.summary['export'].update(export_info)

    def set_ml_boundary_summary(self, ml_info: dict[str, Any]) -> None:
        if not self.enabled:
            return
        self.summary['ml_boundary'].update(ml_info)

    def log_event(self, stage: str, event_name: str, **data: Any) -> None:
        if not self.enabled or self._events_stream is None:
            return
        t0 = time.perf_counter()
        with self._id_lock:
            self._seq += 1
            seq = self._seq
        self._events_stream.write({
            'seq': seq,
            'ts': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'elapsed_ms': round((t0 - self._perf_start) * 1000, 3),
            'stage': stage,
            'event': event_name,
            **data,
        })
        self._write_ms += (time.perf_counter() - t0) * 1000

    def log_subtitle_record(self, record_type: str, **data: Any) -> None:
        if not self.enabled or self._subtitles_stream is None:
            return
        t0 = time.perf_counter()
        if record_type == 'cue_initial':
            self.summary['counts']['initial_cues'] += 1
        elif record_type == 'merge_decision':
            self.summary['counts']['merge_checks'] += 1
            if data.get('accepted'):
                self.summary['counts']['merges_accepted'] += 1
            else:
                self.summary['counts']['merges_rejected'] += 1
        elif record_type == 'split_event':
            self.summary['counts']['split_events'] += 1
        elif record_type == 'deleted_event':
            self.summary['counts']['deleted_events'] += 1
        elif record_type == 'track_lifecycle':
            self.summary['counts']['refined_tracks'] += 1
        elif record_type == 'exported_subtitle':
            self.summary['counts']['final_subtitles'] += 1
        self._subtitles_stream.write({'record_type': record_type, **data})
        self._write_ms += (time.perf_counter() - t0) * 1000

    def log_candidate_record(self, record_type: str, **data: Any) -> None:
        if not self.enabled or self._candidates_stream is None:
            return
        t0 = time.perf_counter()
        self._candidates_stream.write({'record_type': record_type, **data})
        self._write_ms += (time.perf_counter() - t0) * 1000

    def log_observation(self, record_type: str, **data: Any) -> None:
        if not self.is_enhanced or self._observations_stream is None:
            return
        t0 = time.perf_counter()
        self._observations_stream.write({'record_type': record_type, **data})
        self._write_ms += (time.perf_counter() - t0) * 1000

    def log_ml_endpoint_packet(self, payload: dict[str, Any]) -> None:
        """Optionally write an ML endpoint feature/inference diagnostic record (lazy stream)."""
        if not self.enabled or self.run_dir is None:
            return
        if self._ml_stream is None:
            self._ml_stream = _JsonlStream(self.run_dir / 'ml_endpoints.jsonl', self._warn)
        t0 = time.perf_counter()
        self._ml_stream.write({'record_type': 'ml_endpoint', **payload})
        self._write_ms += (time.perf_counter() - t0) * 1000

    def _write_summary_file(self) -> None:
        if self.run_dir is None:
            return
        try:
            tmp_path = self.run_dir / 'run_summary.json.tmp'
            target_path = self.run_dir / 'run_summary.json'
            tmp_path.write_text(
                json.dumps(self.summary, ensure_ascii=False, indent=2, default=_json_default),
                encoding='utf-8',
            )
            os.replace(tmp_path, target_path)
        except OSError as exc:
            self._warn(f'Failed writing run_summary.json: {exc}')

    def finalize(self, *, status: str = 'completed', error: str | None = None) -> dict[str, Any] | None:
        if self._finalized:
            return None
        self._finalized = True
        try:
            atexit.unregister(self._atexit_finalize)
        except Exception:
            pass
        if not self.enabled:
            return None

        ended_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        ended_ns = time.time_ns()
        self.summary['status'] = status
        self.summary['ended_at'] = ended_iso
        if error:
            self.summary['error'] = error
        self.summary['performance'].setdefault('total_wall_ms', round((time.perf_counter() - self._perf_start) * 1000, 3))
        rss = _current_rss_bytes()
        if rss is not None:
            self.summary['performance']['peak_rss_bytes'] = rss

        stream_stats = {}
        stream_pairs: list[tuple[str, _JsonlStream | None]] = [
            ('events', self._events_stream),
            ('subtitles', self._subtitles_stream),
            ('refinement_candidates', self._candidates_stream),
            ('observations', self._observations_stream),
        ]
        if self._ml_stream is not None:
            stream_pairs.append(('ml_endpoints', self._ml_stream))
        for name, stream in stream_pairs:
            if stream is not None:
                stream.flush()
                stream_stats[name] = {
                    'records': stream.records_written,
                    'bytes': stream.bytes_written,
                    'failed': stream._failed,
                }
                stream.close()

        self.summary['logging_health'] = {
            'degraded': self.degraded,
            'write_errors': self.write_errors,
            'log_write_ms': round(self._write_ms, 3),
            'streams': stream_stats,
        }
        self._write_summary_file()

        if self.run_dir is not None:
            manifest_path = self.run_dir / RUN_MANIFEST_NAME
            try:
                manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
                manifest['status'] = status
                manifest['ended_at_iso'] = ended_iso
                manifest['ended_at_epoch_ns'] = ended_ns
                if error:
                    manifest['error'] = error
                manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
            except OSError as exc:
                self._warn(f'Failed updating {RUN_MANIFEST_NAME}: {exc}')

        if self._lock_handle is not None:
            self._lock_handle.release()
            self._lock_handle = None

        cleanup_report = None
        if self.log_root is not None and self.run_dir is not None:
            cleanup_report = cleanup_managed_runs(
                self.log_root,
                keep=self.retention_count,
                current_run_id=None,
            )
            if cleanup_report.get('errors'):
                for err in cleanup_report['errors']:
                    self.warnings.append(f'cleanup: {err}')
                self._write_summary_file()

        return cleanup_report
