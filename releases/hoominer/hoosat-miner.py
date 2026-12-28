"""Hoosat Miner launcher - a Tkinter front end for hoominer.

* Exposes every hoominer command line option (see src/config.c).
* Saves named profiles (pool, wallet, devices, tuning) and switches between them.
* Captures the miner's console output into a Log tab, optionally also into daily log files.
* Polls the miner HTTP API (GET http://127.0.0.1:<api-port>/gpu) for live statistics.
* Watchdog: restarts the miner when the hashrate stalls, no shares arrive, or on a schedule.
* Follows the light or dark theme and accent color of the OS, also when it changes while running.
* Picks up a miner left running by a launcher that crashed (Windows), instead of starting a second one.

Launcher command line:
    --start            start mining right away
    --minimized        start with the window minimized
    --profile NAME     load the saved profile NAME
"""

import argparse
import collections
import csv
import hashlib
import json
import os
import queue
import re
import shlex
import socket
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
import urllib.error
import urllib.request
import zipfile
from datetime import datetime
from tkinter import filedialog, messagebox, simpledialog, ttk

try:
    import winreg  # Windows only: "launch at sign-in"
except ImportError:  # pragma: no cover - non-Windows
    winreg = None


HOOMINER_VERSION = "0.7.0"
DOWNLOAD_URL = f"https://github.com/Hoosat-Oy/hoominer/releases/download/{HOOMINER_VERSION}/hoominer-{HOOMINER_VERSION}-windows.zip"

MINER_EXE = "hoominer.exe" if os.name == "nt" else "hoominer"

APP_TITLE = "Hoosat Miner"
STATS_POLL_SECONDS = 2.0
HISTORY_SECONDS = 6 * 3600
HISTORY_POINTS = int(HISTORY_SECONDS / STATS_POLL_SECONDS)
LOG_MAX_LINES = 5000
RESTART_DELAY_MS = 5000
PLANNED_RESTART_DELAY_MS = 2000
MIN_RUNTIME_FOR_RESTART = 15     # seconds; quicker exits are treated as config errors
RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
RUN_VALUE = "HoosatMiner"

# Matches what src/config.c accepts (prefixes are case sensitive there).
STRATUM_RE = re.compile(r"^stratum\+(tcp|ssl|tls)://([^\s:/]+):(\d{1,5})(/\S*)?$")
BARE_HOST_PORT_RE = re.compile(r"^[^\s:/]+:\d{1,5}$")
LIST_GPUS_RE = re.compile(r"\|\s*(.+?)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|")
OPENCL_NAME_RE = re.compile(r"kernel for (.+?) \(PCI-BUS-ID: (\d+)\)")
ERROR_LINE_RE = re.compile(r"error|fail|invalid|disabling", re.IGNORECASE)
WORKER_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")

CHART_WINDOWS = {"5 minutes": 300, "15 minutes": 900, "1 hour": 3600, "6 hours": HISTORY_SECONDS}
AUTOTUNE_MODES = ("auto", "off", "force")
NO_CUDA_ALGORITHMS = ("hoohashv2",)  # --algorithm values without a CUDA kernel
CPU_PRIORITIES = ("normal", "below-normal", "low", "idle")
INTENSITY_STEP = 5                # slider granularity, percent
INTENSITY_APPLY_DELAY_MS = 400    # wait for the slider to settle before telling the miner

# Miner defaults (src/config.c parse_args); flags equal to the default are not passed.
DEFAULT_SETTINGS = {
    # Pool and devices
    "algorithm": "hoohash",
    "stratum_urls": [],
    "user": "",
    "worker": "",
    "password": "x",
    "failback_minutes": 0,
    "use_cpu": True,
    "use_gpu": True,
    "use_opencl": True,
    "use_cuda": True,
    "cpu_threads": 0,
    "cpu_priority": "normal",
    "cpu_intensity": 100,
    "gpu_intensity": 100,
    "gpu_ids": "",
    # Advanced
    "opencl_o": 2,
    "gpu_work_multiplier": 1,
    "gpu_batch_ms": 50,
    "gpu_autotune": "auto",
    "gpu_tune_file": "",
    "opencl_reset_interval": 0,
    "disable_opencl_cache": False,
    "hoohash_exact": False,
    "opencl_build_options": "",
    "opencl_kernel": "",
    "api_enabled": True,
    "api_port": 8042,
    "api_remote": False,
    "stats_interval": 10,
    "debug": False,
    "extra_args": "",
    "benchmark_seconds": 20,
    "benchmark_verify": 4096,
    # Launcher (not part of profiles)
    "auto_restart": True,
    "watchdog_enabled": True,
    "watchdog_minutes": 5,
    "no_share_minutes": 0,
    "restart_hours": 0,
    "start_on_launch": False,
    "start_minimized": False,
    "log_to_file": False,
}
LAUNCHER_KEYS = {"auto_restart", "watchdog_enabled", "watchdog_minutes", "no_share_minutes",
                 "restart_hours", "start_on_launch", "start_minimized", "log_to_file"}
PROFILE_KEYS = [k for k in DEFAULT_SETTINGS if k not in LAUNCHER_KEYS]

# Colors for each OS theme. "window" to "accent" style the widgets, the rest is
# drawn by the launcher itself.
PALETTES = {
    "light": {
        "window": "#f3f3f3", "field": "#ffffff", "field_disabled": "#f0f0f0", "button": "#fdfdfd",
        "button_active": "#e6eef7", "border": "#bfbfbf", "text": "#191919", "text_muted": "#666666",
        "text_disabled": "#6d6d6d", "accent": "#257de0",
        "chart_surface": "#ffffff", "chart_line": "#257de0", "chart_grid": "#ebebeb",
        "chart_reference": "#9c9c9c", "hover_border": "#cccccc",
        "log_surface": "#fbfbfb", "log_error": "#c62828", "log_gui": "#1757ac",
        "log_match": "#ffe58a", "log_current": "#ffb74d",
        "ok": "#2e7d32", "warn": "#b26a00", "bad": "#c62828",
    },
    "dark": {
        "window": "#202326", "field": "#141618", "field_disabled": "#1b1e20", "button": "#2f3337",
        "button_active": "#3b4147", "border": "#4b5157", "text": "#f2f2f2", "text_muted": "#a1a9b1",
        "text_disabled": "#8a9198", "accent": "#3d8ee6",
        "chart_surface": "#141618", "chart_line": "#5aa9f5", "chart_grid": "#2b2f33",
        "chart_reference": "#7d858c", "hover_border": "#4b5157",
        "log_surface": "#141618", "log_error": "#ff8a80", "log_gui": "#82b8f5",
        "log_match": "#665200", "log_current": "#9a5b00",
        "ok": "#7bd17f", "warn": "#f0b355", "bad": "#ff8a80",
    },
}
# How often to look for a changed OS theme. Linux starts a helper program for it.
THEME_POLL_SECONDS = 2.0 if os.name == "nt" else 10.0


# ---------------------------------------------------------------------------
# Paths, download and extraction
# ---------------------------------------------------------------------------

def _app_dir() -> str:
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def _get_cache_dir() -> str:
    cache_dir = os.path.join(_app_dir(), f"hoominer-{HOOMINER_VERSION}")
    os.makedirs(cache_dir, exist_ok=True)
    return cache_dir


def _get_settings_file() -> str:
    return os.path.join(_app_dir(), "hoosat-miner-settings.json")


def _get_log_dir() -> str:
    return os.path.join(_app_dir(), "logs")


def _sha1_file(file_path: str) -> str:
    digest = hashlib.sha1()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _maybe_verify_zip(zip_path: str) -> None:
    """Verify zip SHA1 if a matching .sha1sum file is present next to this script."""
    sha1_path = os.path.join(_app_dir(), f"hoominer-{HOOMINER_VERSION}-windows.zip.sha1sum")
    if not os.path.exists(sha1_path):
        return
    expected = None
    with open(sha1_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line:
                expected = line.split()[0]  # Typical format: <sha1>  <filename>
                break
    if expected and _sha1_file(zip_path).lower() != expected.lower():
        raise RuntimeError("Downloaded zip failed SHA1 verification. Delete the cached zip and try again.")


def _download_if_needed(download_url: str, zip_path: str) -> None:
    if os.path.exists(zip_path) and os.path.getsize(zip_path) > 0:
        return
    partial = zip_path + ".part"
    urllib.request.urlretrieve(download_url, partial)
    os.replace(partial, zip_path)  # an interrupted download never looks complete
    _maybe_verify_zip(zip_path)


def _extract_if_needed(zip_path: str, extract_dir: str) -> None:
    marker = os.path.join(extract_dir, ".extracted")
    if os.path.exists(marker):
        return
    os.makedirs(extract_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extract_dir)
    with open(marker, "w", encoding="utf-8") as f:
        f.write("ok")


def _find_exe(search_root: str, exe_name: str) -> str:
    for root_dir, _, files in os.walk(search_root):
        for name in files:
            if name.lower() == exe_name.lower():
                return os.path.join(root_dir, name)
    raise FileNotFoundError(f"{exe_name} not found under: {search_root}")


def local_miner_exe() -> str | None:
    """The miner that is already on disk (local build or extracted release), without downloading."""
    local_exe = os.path.join(_app_dir(), MINER_EXE)
    if os.path.isfile(local_exe):
        return local_exe
    extract_dir = os.path.join(_app_dir(), f"hoominer-{HOOMINER_VERSION}", "extracted")
    if os.path.isdir(extract_dir):
        try:
            return _find_exe(extract_dir, "hoominer.exe")
        except FileNotFoundError:
            return None
    return None


def resolve_miner_exe() -> str:
    """Prefer the miner next to this launcher (e.g. copied there by windows-clean-build.bat);
    only fall back to the downloaded release otherwise (Windows only)."""
    local_exe = os.path.join(_app_dir(), MINER_EXE)
    if os.path.isfile(local_exe):
        return local_exe
    if os.name != "nt":
        raise FileNotFoundError(f"{MINER_EXE} not found in {_app_dir()}. Keep this launcher in the miner's folder.")
    cache_dir = _get_cache_dir()
    zip_path = os.path.join(cache_dir, f"hoominer-{HOOMINER_VERSION}-windows.zip")
    extract_dir = os.path.join(cache_dir, "extracted")
    _download_if_needed(DOWNLOAD_URL, zip_path)
    _extract_if_needed(zip_path, extract_dir)
    return _find_exe(extract_dir, "hoominer.exe")


# ---------------------------------------------------------------------------
# Launch at sign-in (Windows, HKCU Run key)
# ---------------------------------------------------------------------------

def _launcher_command() -> str:
    if getattr(sys, "frozen", False):
        return subprocess.list2cmdline([sys.executable])
    exe = sys.executable
    pythonw = os.path.join(os.path.dirname(exe), "pythonw.exe")
    if os.path.isfile(pythonw):
        exe = pythonw  # no console window at sign-in
    return subprocess.list2cmdline([exe, os.path.abspath(__file__)])


def autostart_supported() -> bool:
    return winreg is not None


def autostart_enabled() -> bool:
    if winreg is None:
        return False
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
            winreg.QueryValueEx(key, RUN_VALUE)
            return True
    except OSError:
        return False


def set_autostart(enabled: bool) -> None:
    if winreg is None:
        raise OSError("Launch at sign-in is only supported on Windows.")
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
        if enabled:
            winreg.SetValueEx(key, RUN_VALUE, 0, winreg.REG_SZ, _launcher_command())
        else:
            try:
                winreg.DeleteValue(key, RUN_VALUE)
            except FileNotFoundError:
                pass


# ---------------------------------------------------------------------------
# Command building and formatting helpers
# ---------------------------------------------------------------------------

def build_command(miner_exe: str, s: dict, mode: str = "mining", bench_json: str | None = None) -> list[str]:
    """mode: 'mining', 'benchmark' or 'list'."""
    d = DEFAULT_SETTINGS
    cmd = [miner_exe, "--algorithm", s["algorithm"]]

    if mode == "mining":
        cmd.append("--stratum")
        cmd.extend(s["stratum_urls"])
        cmd.extend(["--user", s["user"], "--password", s["password"] or "x"])
        if s["worker"]:
            cmd.extend(["--worker", s["worker"]])
        if s["failback_minutes"] > 0 and len(s["stratum_urls"]) > 1:
            cmd.extend(["--failback", str(s["failback_minutes"])])

    if mode != "list":
        if not s["use_cpu"]:
            cmd.append("--disable-cpu")
        else:
            if s["cpu_threads"] > 0:
                cmd.extend(["--cpu-threads", str(s["cpu_threads"])])
            if s["cpu_priority"] != d["cpu_priority"]:
                cmd.extend(["--cpu-priority", s["cpu_priority"]])
            if mode == "mining" and s["cpu_intensity"] < 100:
                cmd.extend(["--cpu-intensity", str(s["cpu_intensity"])])

    if not s["use_gpu"] and mode != "list":
        cmd.append("--disable-gpu")
    else:
        if not s["use_opencl"]:
            cmd.append("--disable-opencl")
        if not s["use_cuda"]:
            cmd.append("--disable-cuda")
        if s["gpu_ids"] and mode != "list":
            cmd.extend(["--gpu-ids", s["gpu_ids"]])
        if mode == "mining" and s["gpu_intensity"] < 100:
            cmd.extend(["--gpu-intensity", str(s["gpu_intensity"])])
        if s["opencl_o"] != d["opencl_o"]:
            cmd.extend(["--opencl-o", str(s["opencl_o"])])
        if s["gpu_work_multiplier"] != d["gpu_work_multiplier"]:
            cmd.extend(["--gpu-work-multiplier", str(s["gpu_work_multiplier"])])
        if s["gpu_batch_ms"] != d["gpu_batch_ms"]:
            cmd.extend(["--gpu-batch-ms", str(s["gpu_batch_ms"])])
        if s["gpu_autotune"] != d["gpu_autotune"] and mode != "list":
            cmd.extend(["--gpu-autotune", s["gpu_autotune"]])
        if s["gpu_tune_file"]:
            cmd.extend(["--gpu-tune-file", s["gpu_tune_file"]])
        if s["opencl_reset_interval"] > 0 and mode == "mining":
            cmd.extend(["--opencl-reset-interval", str(s["opencl_reset_interval"])])
        if s["disable_opencl_cache"]:
            cmd.append("--disable-opencl-cache")
        if s["hoohash_exact"] and s["algorithm"] in ("hoohash", "pepepow") and mode != "list":
            cmd.append("--hoohash-exact")
        if s["opencl_build_options"]:
            cmd.extend(["--opencl-build-options", s["opencl_build_options"]])
        if s["opencl_kernel"]:
            cmd.extend(["--opencl-kernel", s["opencl_kernel"]])

    if mode == "list":
        cmd.extend(["--list-gpus", "--api-disabled"])
    elif mode == "mining":
        if not s["api_enabled"]:
            cmd.append("--api-disabled")
        else:
            if s["api_port"] != d["api_port"]:
                cmd.extend(["--api-port", str(s["api_port"])])
            if not s["api_remote"]:
                cmd.extend(["--api-bind", "127.0.0.1"])
        if s["stats_interval"] != d["stats_interval"]:
            cmd.extend(["--stats-interval", str(s["stats_interval"])])

    if s["debug"]:
        cmd.append("--debug")
    if mode == "benchmark":
        cmd.extend(["--benchmark", str(max(1, s["benchmark_seconds"]))])
        if s["benchmark_verify"] != d["benchmark_verify"]:
            cmd.extend(["--benchmark-verify", str(max(0, s["benchmark_verify"]))])
        if bench_json:
            cmd.extend(["--benchmark-json", bench_json])
    if s["extra_args"].strip():
        cmd.extend(shlex.split(s["extra_args"]))
    return cmd


def format_hashrate(h: float) -> str:
    for unit, div in (("TH/s", 1e12), ("GH/s", 1e9), ("MH/s", 1e6), ("kH/s", 1e3)):
        if h >= div:
            return f"{h / div:.2f} {unit}"
    return f"{h:.0f} H/s"


def format_duration(seconds: float) -> str:
    seconds = int(max(0, seconds))
    days, rem = divmod(seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    if days:
        return f"{days}d {hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_ago(seconds: float) -> str:
    seconds = int(max(0, seconds))
    if seconds < 5:
        return "just now"
    if seconds < 60:
        return f"{seconds} s ago"
    if seconds < 3600:
        return f"{seconds // 60} min ago"
    return f"{format_duration(seconds)} ago"


def format_difficulty(d: float) -> str:
    if d <= 0:
        return "–"
    for unit, div in (("T", 1e12), ("G", 1e9), ("M", 1e6), ("k", 1e3)):
        if d >= div:
            return f"{d / div:.2f} {unit}"
    return f"{d:.4g}"


def port_in_use(port: int) -> bool:
    """True if something already listens on the local API port."""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.3):
            return True
    except OSError:
        return False


def find_free_port(start: int) -> int | None:
    for port in range(start + 1, min(start + 100, 65535) + 1):
        if not port_in_use(port):
            return port
    return None


def _query_miner_processes() -> list[tuple[int, int, str, str]]:
    """Running hoominer processes as (pid, parent pid, executable path, command line). Windows only."""
    if os.name != "nt":
        return []
    ps = ("[Console]::OutputEncoding = [Text.Encoding]::UTF8; "
          "Get-CimInstance Win32_Process -Filter \"Name='hoominer.exe'\" | ForEach-Object { "
          "\"$($_.ProcessId)`t$($_.ParentProcessId)`t$($_.ExecutablePath)`t$($_.CommandLine)\" }")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True,
                             timeout=15, creationflags=_no_window_flags()).stdout.decode("utf-8", errors="replace")
    except Exception:
        return []
    procs = []
    for line in out.splitlines():
        fields = line.strip().split("\t", 3)
        if len(fields) == 4 and fields[0].isdigit() and fields[1].isdigit():
            procs.append((int(fields[0]), int(fields[1]), fields[2], fields[3]))
    return procs


def list_miner_processes() -> list[tuple[int, str]]:
    """Running hoominer processes as (pid, executable path). Windows only."""
    return [(pid, path) for pid, _ppid, path, _cmdline in _query_miner_processes()]


# ---------------------------------------------------------------------------
# Picking up a miner left running by a launcher that crashed (Windows)
# ---------------------------------------------------------------------------

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    _k32.CloseHandle.restype = wintypes.BOOL
    _k32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    _k32.WaitForSingleObject.restype = wintypes.DWORD
    _k32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    _k32.GetExitCodeProcess.restype = wintypes.BOOL
    _k32.TerminateProcess.argtypes = (wintypes.HANDLE, wintypes.UINT)
    _k32.TerminateProcess.restype = wintypes.BOOL
    _k32.GetProcessTimes.argtypes = (wintypes.HANDLE,) + (ctypes.POINTER(wintypes.FILETIME),) * 4
    _k32.GetProcessTimes.restype = wintypes.BOOL
    _k32.LocalFree.argtypes = (ctypes.c_void_p,)
    _k32.LocalFree.restype = ctypes.c_void_p
    _shell32 = ctypes.WinDLL("shell32")
    _shell32.CommandLineToArgvW.argtypes = (wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_int))
    _shell32.CommandLineToArgvW.restype = ctypes.POINTER(wintypes.LPWSTR)

_PROCESS_TERMINATE = 0x0001
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_SYNCHRONIZE = 0x00100000
_WAIT_OBJECT_0 = 0
_WAIT_TIMEOUT = 0x102
_INFINITE = 0xFFFFFFFF
_ERROR_ACCESS_DENIED = 5
_FILETIME_UNIX_EPOCH = 116444736000000000  # 1970-01-01 in 100 ns ticks since 1601


def _process_created(handle) -> float | None:
    """Creation time of a process as a Unix timestamp."""
    times = [wintypes.FILETIME() for _ in range(4)]
    if not _k32.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
        return None
    ticks = (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
    return (ticks - _FILETIME_UNIX_EPOCH) / 1e7


def _process_alive_since(pid: int, before: float | None) -> bool:
    """True if process `pid` runs and was created no later than `before`
    (a later creation time means the PID was reused by another program)."""
    handle = _k32.OpenProcess(_SYNCHRONIZE | _PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return ctypes.get_last_error() == _ERROR_ACCESS_DENIED  # exists, just not ours to open
    try:
        if _k32.WaitForSingleObject(handle, 0) == _WAIT_OBJECT_0:
            return False
        created = _process_created(handle)
        return created is None or before is None or created <= before
    finally:
        _k32.CloseHandle(handle)


def _split_cmdline(cmdline: str) -> list[str]:
    argc = ctypes.c_int()
    argv = _shell32.CommandLineToArgvW(cmdline, ctypes.byref(argc))
    if not argv:
        return []
    try:
        return [argv[i] for i in range(argc.value)]
    finally:
        _k32.LocalFree(ctypes.cast(argv, ctypes.c_void_p))


def _miner_api_port(args: list[str]) -> int | None:
    """The API port a hoominer command line uses (src/config.c), None when the API is off."""
    if "--api-disabled" in args:
        return None
    port = DEFAULT_SETTINGS["api_port"]
    for i, arg in enumerate(args[:-1]):
        if arg == "--api-port" and args[i + 1].isdigit():
            port = int(args[i + 1])
    return port


class AdoptedProcess:
    """A running hoominer this launcher did not start, driven through a process handle.
    Offers the parts of subprocess.Popen the GUI uses: pid, poll, wait, terminate, kill."""

    def __init__(self, pid: int, handle, cmdline: str, args: list[str], created: float | None) -> None:
        self.pid = pid
        self.cmdline = cmdline
        self.args = args
        self.created = created
        self.api_port = _miner_api_port(args)
        self.returncode: int | None = None
        self._handle = handle

    def poll(self) -> int | None:
        if self.returncode is None and self._handle:
            if _k32.WaitForSingleObject(self._handle, 0) == _WAIT_OBJECT_0:
                code = wintypes.DWORD()
                _k32.GetExitCodeProcess(self._handle, ctypes.byref(code))
                self.returncode = code.value
        return self.returncode

    def wait(self, timeout: float | None = None) -> int | None:
        if self.poll() is None:
            ms = _INFINITE if timeout is None else max(0, int(timeout * 1000))
            if _k32.WaitForSingleObject(self._handle, ms) == _WAIT_TIMEOUT:
                raise subprocess.TimeoutExpired(self.cmdline, timeout)
        return self.poll()

    def terminate(self) -> None:
        if self.poll() is None:
            _k32.TerminateProcess(self._handle, 1)

    kill = terminate

    def close(self) -> None:
        if self._handle:
            _k32.CloseHandle(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


def find_orphaned_miners() -> list[AdoptedProcess]:
    """Mining hoominer processes from this launcher's folder whose parent process is gone,
    i.e. left running when the launcher that started them crashed or was killed. Newest first.
    The caller owns the returned handles. Windows only."""
    if os.name != "nt":
        return []
    app_dir = os.path.normcase(os.path.abspath(_app_dir())) + os.sep
    found = []
    for pid, ppid, path, cmdline in _query_miner_processes():
        if not path or not cmdline or pid == os.getpid():
            continue
        if not os.path.normcase(os.path.abspath(path)).startswith(app_dir):
            continue  # some other copy of hoominer
        args = _split_cmdline(cmdline)[1:]
        if "--benchmark" in args or "--list-gpus" in args:
            continue  # not a mining run; it ends by itself
        handle = _k32.OpenProcess(_PROCESS_TERMINATE | _SYNCHRONIZE | _PROCESS_QUERY_LIMITED_INFORMATION,
                                  False, pid)
        if not handle:
            continue  # gone already, or not ours to control
        proc = AdoptedProcess(pid, handle, cmdline, args, _process_created(handle))
        if proc.poll() is not None or _process_alive_since(ppid, proc.created):
            proc.close()  # exited, or its launcher (or a console) still owns it
            continue
        found.append(proc)
    found.sort(key=lambda p: p.created or 0, reverse=True)
    return found


def test_pool(url: str) -> str:
    """TCP connect to a stratum URL and report the round trip."""
    m = STRATUM_RE.match(url)
    if not m:
        return f"{url}\n    invalid URL"
    host, port = m.group(2), int(m.group(3))
    started = time.perf_counter()
    try:
        with socket.create_connection((host, port), timeout=5):
            ms = (time.perf_counter() - started) * 1000
        return f"{url}\n    reachable, connect time {ms:.0f} ms"
    except socket.gaierror:
        return f"{url}\n    host name could not be resolved"
    except OSError as e:
        return f"{url}\n    not reachable: {e.strerror or e}"


def nice_ceiling(value: float) -> float:
    """Round up to 1/2/2.5/5 x 10^n so axis labels stay readable."""
    if value <= 0:
        return 1.0
    exp = 10 ** int(f"{value:e}".split("e")[1])
    for m in (1, 2, 2.5, 5, 10):
        if value <= m * exp:
            return m * exp
    return 10 * exp


def _no_window_flags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def _child_env() -> dict[str, str] | None:
    """Environment for programs started from here. The frozen Linux launcher runs with
    LD_LIBRARY_PATH set to its own bundled libraries, which other programs must not load."""
    if os.name == "nt" or not getattr(sys, "frozen", False):
        return None  # inherit
    env = dict(os.environ)
    original = env.pop("LD_LIBRARY_PATH_ORIG", None)
    env.pop("LD_LIBRARY_PATH", None)
    if original:
        env["LD_LIBRARY_PATH"] = original
    return env


# ---------------------------------------------------------------------------
# OS theme (light or dark, accent color)
# ---------------------------------------------------------------------------

def _luminance(color: str) -> float:
    """Perceived brightness of "#rrggbb", 0 to 1."""
    red, green, blue = (int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return 0.299 * red + 0.587 * green + 0.114 * blue


def _run_query(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, timeout=2, text=True, env=_child_env(),
                              stdin=subprocess.DEVNULL).stdout
    except (OSError, subprocess.SubprocessError, UnicodeDecodeError):
        return ""  # not installed, or no desktop session


def _windows_theme() -> tuple[str, str | None]:
    def read(key: str, name: str) -> int | None:
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as k:
                return int(winreg.QueryValueEx(k, name)[0])
        except (OSError, ValueError, TypeError):
            return None  # Windows versions without a dark mode
    light = read(r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize", "AppsUseLightTheme")
    accent = read(r"Software\Microsoft\Windows\DWM", "AccentColor")  # 0xAABBGGRR
    color = None
    if accent is not None:
        color = f"#{accent & 0xff:02x}{accent >> 8 & 0xff:02x}{accent >> 16 & 0xff:02x}"
    return "dark" if light == 0 else "light", color


def _linux_theme() -> tuple[str, str | None]:
    # The desktop portal: GNOME, KDE and most others.
    out = _run_query("gdbus", "call", "--session", "--timeout", "2", "--dest", "org.freedesktop.portal.Desktop",
                     "--object-path", "/org/freedesktop/portal/desktop",
                     "--method", "org.freedesktop.portal.Settings.ReadAll", "['org.freedesktop.appearance']")
    accent = None
    m = re.search(r"'accent-color': <\(([\d.]+), ([\d.]+), ([\d.]+)\)>", out)
    if m and all(0 <= float(v) <= 1 for v in m.groups()):  # out of range means "not set"
        accent = "#" + "".join(f"{round(float(v) * 255):02x}" for v in m.groups())
    m = re.search(r"'color-scheme': <uint32 (\d)>", out)
    if m and m.group(1) in "12":
        return "dark" if m.group(1) == "1" else "light", accent
    # Older desktops (Ubuntu 20.04): KDE's window color, or the name of the GTK theme.
    if "KDE" in os.environ.get("XDG_CURRENT_DESKTOP", ""):
        config = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
        try:
            with open(os.path.join(config, "kdeglobals"), encoding="utf-8", errors="replace") as f:
                m = re.search(r"^\[Colors:Window\]\n(?:[^\[].*\n|\n)*?BackgroundNormal=(\d+),(\d+),(\d+)", f.read(), re.M)
        except OSError:
            m = None
        if m:
            window = "#" + "".join(f"{min(int(v), 255):02x}" for v in m.groups())
            return "dark" if _luminance(window) < 0.5 else "light", accent
    gtk_theme = os.environ.get("GTK_THEME") or _run_query("gsettings", "get", "org.gnome.desktop.interface", "gtk-theme")
    return "dark" if "dark" in gtk_theme.lower() else "light", accent


def detect_os_theme() -> tuple[str, str | None]:
    """("light" or "dark", accent color or None) as set in the OS."""
    if os.name == "nt":
        return _windows_theme()
    return _linux_theme()


def _open_path(path: str) -> None:
    if os.name == "nt":
        os.startfile(path)  # noqa: S606 - opens a folder in Explorer
    else:
        subprocess.Popen(["xdg-open", path], env=_child_env())


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------

class MinerGUI:
    def __init__(self, root: tk.Tk, args: argparse.Namespace) -> None:
        self.root = root
        self.args = args
        self.events: queue.Queue = queue.Queue()

        self.proc: subprocess.Popen | AdoptedProcess | None = None
        self.proc_mode = ""              # 'mining' | 'benchmark'
        self.proc_started_at = 0.0
        self.state = "idle"              # idle | starting | running | restarting
        self.user_stopped = False
        self.planned_restart = False
        self.restart_job: str | None = None
        self.bench_json_path: str | None = None

        self.poll_port: int | None = None
        self.poll_stop = threading.Event()
        self.api_ok = False
        self.api_error = ""
        self.api_failed = False

        self.history: collections.deque = collections.deque(maxlen=HISTORY_POINTS)
        self.device_labels: list[str] = []
        self.device_names: dict[str, str] = {}     # bus id -> device name
        self.last_share_time: float | None = None
        self.hash_sum = 0.0
        self.hash_samples = 0
        self.session_started = 0.0
        self.base_counts = [0, 0, 0]     # accepted, pool rejected, stale from earlier miner runs this session
        self.cur_counts = [0, 0, 0]      # same for the running miner
        self.restart_count = 0
        self.seen_hashrate = False
        self.zero_since: float | None = None
        self.pool_connected = False
        self.chart_points: list[tuple[float, float, float, float]] = []
        self.loading = False
        self.closing = False

        self.profiles: dict[str, dict] = {}
        self._profile_shown = ""
        self.window_geometry = ""
        self.log_file = None
        self.log_file_date = ""

        self.inputs: list[tk.Widget] = []
        self.readonly_combos: list[ttk.Combobox] = []

        self._build_vars()
        self._build_ui()
        self._load_settings()
        self._update_preview()

        self._apply_theme(*self.theme)  # now that all widgets exist
        threading.Thread(target=self._poll_loop, daemon=True).start()
        threading.Thread(target=self._theme_loop, daemon=True).start()
        self.root.after(150, self._pump)
        self.root.after(1000, self._tick)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.bind("<F5>", lambda _e: self.on_start_stop())
        self.root.bind("<Control-f>", self._focus_log_search)

        if args.minimized or self.v["start_minimized"].get():
            self.root.after(50, self.root.iconify)
        # Pick up a miner left running by a launcher that crashed before starting another one.
        start = bool(args.start or self.v["start_on_launch"].get())
        threading.Thread(target=lambda: self.events.put(("orphans", (find_orphaned_miners(), start))),
                         daemon=True).start()

    # -- variables ---------------------------------------------------------

    def _build_vars(self) -> None:
        self.v: dict[str, tk.Variable] = {}
        for name, default in DEFAULT_SETTINGS.items():
            if name == "stratum_urls":
                continue
            if isinstance(default, bool):
                self.v[name] = tk.BooleanVar(value=default)
            else:
                self.v[name] = tk.StringVar(value=str(default))
        for name, var in self.v.items():
            var.trace_add("write", lambda *_a, n=name: self._on_var_change(n))

        self.status_var = tk.StringVar(value="Idle")
        self.summary_var = tk.StringVar(value="")
        self.preview_var = tk.StringVar()
        self.autoscroll_var = tk.BooleanVar(value=True)
        self.series_var = tk.StringVar(value="Total")
        self.window_var = tk.StringVar(value="1 hour")
        self.profile_var = tk.StringVar(value="")
        self.autostart_var = tk.BooleanVar(value=autostart_enabled())
        self.log_search_var = tk.StringVar()
        self.tile_vars = {k: tk.StringVar(value="–") for k in
                          ("hashrate", "average", "accepted", "rejected", "shares_h",
                           "uptime", "last_share", "difficulty", "pool", "api")}
        self.intensity_text = {k: tk.StringVar(value="100%") for k in ("cpu_intensity", "gpu_intensity")}
        self.intensity_job: str | None = None
        for key in self.intensity_text:
            # Not gated by self.loading: the label must follow profile loads too.
            self.v[key].trace_add("write", lambda *_a, k=key: self.intensity_text[k].set(f"{self._int(k)}%"))

    def _int(self, name: str) -> int:
        try:
            # float() first: sliders write values such as "37.5" into their variable.
            return int(round(float(str(self.v[name].get()).strip() or 0)))
        except (ValueError, tk.TclError):
            return DEFAULT_SETTINGS[name]

    # -- intensity ---------------------------------------------------------

    def _on_intensity_drag(self, key: str, value: str) -> None:
        """Snap the slider to INTENSITY_STEP; the variable trace takes it from there."""
        try:
            v = int(round(float(value) / INTENSITY_STEP) * INTENSITY_STEP)
        except ValueError:
            return
        v = max(INTENSITY_STEP, min(100, v))
        if self.v[key].get() != str(v):
            self.v[key].set(str(v))

    def _schedule_intensity_apply(self) -> None:
        if self.intensity_job:
            self.root.after_cancel(self.intensity_job)
        self.intensity_job = self.root.after(INTENSITY_APPLY_DELAY_MS, self._apply_intensity)

    def _apply_intensity(self) -> None:
        """Send the slider values to the running miner; new runs get them on the command line."""
        self.intensity_job = None
        if self.state != "running" or self.proc_mode != "mining":
            return
        cpu, gpu = self._int("cpu_intensity"), self._int("gpu_intensity")
        port = self.poll_port
        if not port:
            self.log(f"Intensity CPU {cpu}% / GPU {gpu}% applies when the miner restarts "
                     "(the API is off, so it cannot be changed while running).")
            return

        def work() -> None:
            req = urllib.request.Request(f"http://127.0.0.1:{port}/intensity?cpu={cpu}&gpu={gpu}",
                                         data=b"", method="POST")
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            try:
                with opener.open(req, timeout=3) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                self.events.put(("intensity", (True, f"CPU {data.get('cpu_intensity')}% / "
                                                     f"GPU {data.get('gpu_intensity')}%")))
            except urllib.error.HTTPError as e:
                hint = " (this hoominer is too old to change it while running)" if e.code in (404, 405) else ""
                self.events.put(("intensity", (False, f"HTTP {e.code}{hint}")))
            except Exception as e:
                self.events.put(("intensity", (False, str(e))))
        threading.Thread(target=work, daemon=True).start()

    def _on_intensity_result(self, ok: bool, detail: str) -> None:
        if ok:
            self.log(f"Intensity set to {detail}.")
        else:
            self.log(f"Could not change the intensity while running: {detail}. It applies on the next start.")

    def _stratum_urls(self) -> list[str]:
        raw = self.stratum_text.get("1.0", "end")
        return [u for u in re.split(r"[\s,]+", raw) if u]

    def collect_settings(self) -> dict:
        s = {}
        for name, default in DEFAULT_SETTINGS.items():
            if name == "stratum_urls":
                s[name] = self._stratum_urls()
            elif isinstance(default, bool):
                s[name] = bool(self.v[name].get())
            elif isinstance(default, int):
                s[name] = self._int(name)
            else:
                s[name] = str(self.v[name].get()).strip()
        s["password"] = s["password"] or "x"
        if s["gpu_autotune"] not in AUTOTUNE_MODES:
            s["gpu_autotune"] = DEFAULT_SETTINGS["gpu_autotune"]
        if s["cpu_priority"] not in CPU_PRIORITIES:
            s["cpu_priority"] = DEFAULT_SETTINGS["cpu_priority"]
        for key in ("cpu_intensity", "gpu_intensity"):
            s[key] = max(1, min(100, s[key]))
        return s

    # -- layout ------------------------------------------------------------

    def _build_ui(self) -> None:
        root = self.root
        root.title(f"{APP_TITLE} {HOOMINER_VERSION}")
        root.minsize(860, 700)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)

        base = tkfont.nametofont("TkDefaultFont")
        self.font_tile = base.copy()
        self.font_tile.configure(size=max(13, base.cget("size") + 5), weight="bold")
        self.font_small = base.copy()
        self.font_small.configure(size=max(7, base.cget("size") - 1))
        self._apply_theme(*detect_os_theme())
        root.bind_class("Toplevel", "<Map>", lambda e: self._theme_title_bar(e.widget), add="+")

        main = ttk.Frame(root, padding=10)
        main.grid(row=0, column=0, sticky="nsew")
        main.columnconfigure(0, weight=1)
        main.rowconfigure(0, weight=1)

        self.notebook = ttk.Notebook(main)
        self.notebook.grid(row=0, column=0, sticky="nsew")

        self.tab_pool = ttk.Frame(self.notebook, padding=10)
        self.tab_adv = ttk.Frame(self.notebook, padding=10)
        self.tab_launcher = ttk.Frame(self.notebook, padding=10)
        self.tab_stats = ttk.Frame(self.notebook, padding=10)
        self.tab_log = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(self.tab_pool, text="Pool & Devices")
        self.notebook.add(self.tab_adv, text="Advanced")
        self.notebook.add(self.tab_launcher, text="Launcher")
        self.notebook.add(self.tab_stats, text="Statistics")
        self.notebook.add(self.tab_log, text="Log")

        self._build_pool_tab()
        self._build_advanced_tab()
        self._build_launcher_tab()
        self._build_stats_tab()
        self._build_log_tab()

        footer = ttk.Frame(main)
        footer.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        footer.columnconfigure(1, weight=1)
        self.status_label = ttk.Label(footer, textvariable=self.status_var, width=36)
        self.status_label.grid(row=0, column=0, sticky="w")
        ttk.Label(footer, textvariable=self.summary_var).grid(row=0, column=1, sticky="w", padx=(8, 8))
        self.progress = ttk.Progressbar(footer, mode="indeterminate", length=120)
        self.progress.grid(row=0, column=2, sticky="e", padx=(0, 10))
        self.progress.grid_remove()
        self.start_button = ttk.Button(footer, text="Start Mining", command=self.on_start_stop, width=16)
        self.start_button.grid(row=0, column=3, sticky="e")

    # -- OS theme ----------------------------------------------------------

    def _apply_theme(self, mode: str, accent: str | None) -> None:
        """Color everything for the OS theme. Called at startup and when the OS setting changes."""
        self.theme = (mode, accent)
        self.colors = c = dict(PALETTES[mode])
        # An accent too close to the background would make selections invisible.
        if accent and abs(_luminance(accent) - _luminance(c["field"])) > 0.15:
            c["accent"] = accent
        c["accent_text"] = "#000000" if _luminance(c["accent"]) > 0.6 else "#ffffff"

        style = ttk.Style()
        native = False
        if mode == "light":
            try:
                style.theme_use("vista")  # the native Windows look, which has no dark version
                native = True
            except tk.TclError:
                pass
        if native:
            c.update(window="SystemButtonFace", button_active="SystemButtonFace", field="SystemWindow",
                     text="SystemWindowText", accent="SystemHighlight", accent_text="SystemHighlightText")
        else:
            style.theme_use("clam")
            self._style_clam(style, c)
        # Styles belong to the ttk theme in use, so these are set again after each change.
        style.configure("Hint.TLabel", foreground=c["text_muted"], font=self.font_small)
        style.configure("Tile.TLabel", font=self.font_tile)
        style.configure("TileCaption.TLabel", foreground=c["text_muted"])
        style.configure("Ok.TLabel", foreground=c["ok"])
        style.configure("Warn.TLabel", foreground=c["warn"])
        style.configure("Bad.TLabel", foreground=c["bad"])
        self._theme_classic_widgets(c, native)

    @staticmethod
    def _style_clam(style: ttk.Style, c: dict[str, str]) -> None:
        style.configure(".", background=c["window"], foreground=c["text"], fieldbackground=c["field"],
                        troughcolor=c["field"], bordercolor=c["border"], lightcolor=c["window"],
                        darkcolor=c["window"], insertcolor=c["text"], arrowcolor=c["text"], focuscolor=c["accent"],
                        selectbackground=c["accent"], selectforeground=c["accent_text"])
        style.map(".", foreground=[("disabled", c["text_disabled"])], background=[("disabled", c["window"])],
                  arrowcolor=[("disabled", c["text_disabled"])])
        for name in ("TButton", "TMenubutton"):
            style.configure(name, background=c["button"], lightcolor=c["button"], darkcolor=c["button"], padding=3)
            shades = [("disabled", c["window"]), ("active", c["button_active"])]
            style.map(name, background=shades, lightcolor=shades, darkcolor=shades,
                      bordercolor=[("focus", c["accent"])])
        for name in ("TEntry", "TCombobox", "TSpinbox"):
            fields = [("disabled", c["field_disabled"]), ("readonly", c["field"])]
            style.configure(name, background=c["button"], lightcolor=c["field"], darkcolor=c["field"])
            style.map(name, fieldbackground=fields, background=[("disabled", c["window"]), ("active", c["button_active"])],
                      foreground=[("disabled", c["text_disabled"])], bordercolor=[("focus", c["accent"])],
                      lightcolor=[("disabled", c["field_disabled"])], darkcolor=[("disabled", c["field_disabled"])])
        # A read-only combobox would otherwise show its value as selected text.
        style.map("TCombobox", selectbackground=[("readonly", c["field"]), ("disabled", c["field_disabled"])],
                  selectforeground=[("disabled", c["text_disabled"]), ("readonly", c["text"])])
        # clam marks a checked box with an X, which reads as "off": use the default theme's check mark.
        if "Check.indicator" not in style.element_names():
            style.element_create("Check.indicator", "from", "default", "Checkbutton.indicator")
        style.layout("TCheckbutton", [("Checkbutton.padding", {"sticky": "nswe", "children": [
            ("Check.indicator", {"side": "left", "sticky": ""}),
            ("Checkbutton.focus", {"side": "left", "sticky": "w", "children": [
                ("Checkbutton.label", {"sticky": "nswe"})]})]})])
        style.configure("TCheckbutton", indicatormargin=(0, 0, 6, 0))
        for name in ("TCheckbutton", "TRadiobutton"):
            style.configure(name, indicatorbackground=c["field"], indicatorforeground=c["accent_text"],
                            upperbordercolor=c["border"], lowerbordercolor=c["border"])
            style.map(name, background=[("active", c["window"])],
                      indicatorbackground=[("disabled", c["field_disabled"]), ("selected", c["accent"])],
                      indicatorforeground=[("disabled", c["text_disabled"]), ("selected", c["accent_text"])])
        style.configure("TNotebook.Tab", background=c["window"], padding=(8, 2))
        style.map("TNotebook.Tab", background=[("selected", c["button"]), ("active", c["button_active"])],
                  lightcolor=[("selected", c["accent"])])
        style.configure("TLabelframe", labeloutside=False, labelmargins=(8, 0, 8, 0))
        style.configure("TScale", background=c["accent"], lightcolor=c["accent"], darkcolor=c["accent"], gripcount=0)
        style.map("TScale", background=[("disabled", c["border"]), ("active", c["accent"])])
        style.configure("TProgressbar", background=c["accent"], lightcolor=c["accent"], darkcolor=c["accent"])
        style.configure("TScrollbar", background=c["button"], lightcolor=c["button"], darkcolor=c["button"])
        style.map("TScrollbar", background=[("disabled", c["window"]), ("active", c["button_active"])])
        style.configure("Treeview", background=c["field"], lightcolor=c["field"], darkcolor=c["field"])
        style.map("Treeview", background=[("selected", c["accent"])], foreground=[("selected", c["accent_text"])])
        style.configure("Treeview.Heading", background=c["button"], lightcolor=c["button"], darkcolor=c["button"])
        style.map("Treeview.Heading", background=[("active", c["button_active"])])

    def _theme_classic_widgets(self, c: dict[str, str], native: bool) -> None:
        """Plain Tk widgets do not use ttk styles: color the ones that exist and the defaults for new ones."""
        root = self.root
        field = {"background": c["field"], "foreground": c["text"], "selectBackground": c["accent"],
                 "selectForeground": c["accent_text"]}
        window = {"background": c["window"], "foreground": c["text"]}
        defaults = {
            "Toplevel": {"background": c["window"]}, "Dialog": {"background": c["window"]},
            "Frame": {"background": c["window"]}, "Label": window,
            "Button": {**window, "activeBackground": c["button_active"], "activeForeground": c["text"],
                       "highlightBackground": c["window"]},
            "Entry": {**field, "insertBackground": c["text"], "highlightBackground": c["window"]},
            "TCombobox*Listbox": field,
        }
        for widget, options in defaults.items():
            for option, value in options.items():
                root.option_add(f"*{widget}.{option}", value)

        def visit(widget: tk.Misc) -> None:
            if isinstance(widget, (tk.Tk, tk.Toplevel)):
                widget.configure(background=c["window"])
                self._theme_title_bar(widget)
            elif isinstance(widget, ttk.Combobox):
                popdown = root.tk.call("ttk::combobox::PopdownWindow", widget)
                root.tk.call(f"{popdown}.f.l", "configure", *(
                    part for option, value in field.items() for part in (f"-{option.lower()}", value)))
            elif isinstance(widget, tk.Text):
                widget.configure(insertbackground=c["text"], selectbackground=c["accent"],
                                 selectforeground=c["accent_text"], highlightbackground=c["border"],
                                 highlightcolor=c["accent"], highlightthickness=0 if native else 1,
                                 relief="sunken" if native else "flat")
            for child in widget.winfo_children():
                visit(child)
        visit(root)
        # At startup the widgets below do not exist yet; they are colored when they are built.
        if hasattr(self, "stratum_text"):
            self._color_text_input(self.stratum_text)
        if hasattr(self, "log_text"):
            self._color_log()
        if hasattr(self, "chart"):
            self.chart.configure(background=c["chart_surface"])
            self._draw_chart()

    def _color_text_input(self, widget: tk.Text) -> None:
        enabled = str(widget.cget("state")) == "normal"
        widget.configure(background=self.colors["field" if enabled else "field_disabled"],
                         foreground=self.colors["text" if enabled else "text_disabled"])

    def _color_log(self) -> None:
        c = self.colors
        self.log_text.configure(background=c["log_surface"], foreground=c["text"])
        self.log_text.tag_configure("error", foreground=c["log_error"])
        self.log_text.tag_configure("gui", foreground=c["log_gui"])
        self.log_text.tag_configure("match", background=c["log_match"])
        self.log_text.tag_configure("current", background=c["log_current"])

    def _theme_title_bar(self, window: tk.Misc) -> None:
        """Windows draws the title bar itself and has to be told to make it dark."""
        if os.name != "nt" or not isinstance(window, (tk.Tk, tk.Toplevel)):
            return
        try:
            window.update_idletasks()
            handle = ctypes.windll.user32.GetParent(wintypes.HWND(window.winfo_id()))
            dark = ctypes.c_int(self.theme[0] == "dark")
            # DWMWA_USE_IMMERSIVE_DARK_MODE; fails harmlessly before Windows 10 20H1
            ctypes.windll.dwmapi.DwmSetWindowAttribute(wintypes.HWND(handle), 20, ctypes.byref(dark),
                                                       ctypes.sizeof(dark))
        except (OSError, AttributeError, tk.TclError):
            pass

    def _theme_loop(self) -> None:
        """Background thread: report a changed OS theme to the GUI thread."""
        known = self.theme
        while not self.poll_stop.wait(THEME_POLL_SECONDS):
            theme = detect_os_theme()
            if theme != known:
                known = theme
                self.events.put(("theme", theme))

    def _reg(self, widget: tk.Widget, readonly_combo: bool = False) -> tk.Widget:
        """Register an input so it gets disabled while the miner runs."""
        self.inputs.append(widget)
        if readonly_combo:
            self.readonly_combos.append(widget)
        return widget

    def _hint(self, parent, text: str, **grid) -> None:
        ttk.Label(parent, text=text, style="Hint.TLabel").grid(**grid)

    def _build_pool_tab(self) -> None:
        tab = self.tab_pool
        tab.columnconfigure(0, weight=1)

        prof = ttk.Frame(tab)
        prof.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        ttk.Label(prof, text="Profile").pack(side="left")
        self.profile_combo = self._reg(ttk.Combobox(prof, textvariable=self.profile_var, state="readonly",
                                                    width=28), readonly_combo=True)
        self.profile_combo.pack(side="left", padx=(6, 6))
        self.profile_combo.bind("<<ComboboxSelected>>", self._on_profile_selected)
        self._reg(ttk.Button(prof, text="Save as…", command=self._profile_save_as)).pack(side="left")
        self._reg(ttk.Button(prof, text="Rename…", command=self._profile_rename)).pack(side="left", padx=(6, 0))
        self._reg(ttk.Button(prof, text="Delete", command=self._profile_delete)).pack(side="left", padx=(6, 0))
        ttk.Label(prof, text="Edits are kept in the selected profile.",
                  style="Hint.TLabel").pack(side="left", padx=(10, 0))

        conn = ttk.LabelFrame(tab, text="Connection", padding=10)
        conn.grid(row=1, column=0, sticky="ew")
        conn.columnconfigure(1, weight=1)

        ttk.Label(conn, text="Stratum URL(s)").grid(row=0, column=0, sticky="nw", padx=(0, 10))
        urls = ttk.Frame(conn)
        urls.grid(row=0, column=1, columnspan=3, sticky="ew")
        urls.columnconfigure(0, weight=1)
        self.stratum_text = self._reg(tk.Text(urls, height=3, width=60, wrap="none", undo=True,
                                              font=tkfont.nametofont("TkDefaultFont")))
        self.stratum_text.grid(row=0, column=0, sticky="ew")
        self.stratum_text.bind("<<Modified>>", self._on_stratum_modified)
        self.test_button = self._reg(ttk.Button(urls, text="Test", command=self.on_test_pools, width=8))
        self.test_button.grid(row=0, column=1, sticky="n", padx=(6, 0))
        self._hint(conn, "One per line; the first is primary, the rest are failover pools. "
                         "Use stratum+tcp:// or stratum+ssl:// with host:port.",
                   row=1, column=1, columnspan=3, sticky="w", pady=(2, 8))

        ttk.Label(conn, text="Wallet / user").grid(row=2, column=0, sticky="w", padx=(0, 10))
        self._reg(ttk.Entry(conn, textvariable=self.v["user"])).grid(row=2, column=1, columnspan=3, sticky="ew")
        self._hint(conn, "Your Hoosat address (hoosat:…).", row=3, column=1, columnspan=3, sticky="w", pady=(2, 8))

        ttk.Label(conn, text="Worker name").grid(row=4, column=0, sticky="w", padx=(0, 10))
        self._reg(ttk.Entry(conn, textvariable=self.v["worker"], width=24)).grid(row=4, column=1, sticky="w")
        ttk.Label(conn, text="Password").grid(row=4, column=2, sticky="e", padx=(16, 6))
        self._reg(ttk.Entry(conn, textvariable=self.v["password"], width=16)).grid(row=4, column=3, sticky="w")
        self._hint(conn, "Optional; sent as <wallet>.<worker> so the pool can tell your rigs apart. "
                         "Password is usually \"x\".",
                   row=5, column=1, columnspan=3, sticky="w", pady=(2, 8))

        ttk.Label(conn, text="Failback").grid(row=6, column=0, sticky="w", padx=(0, 10))
        fb = ttk.Frame(conn)
        fb.grid(row=6, column=1, columnspan=3, sticky="w")
        self._reg(ttk.Spinbox(fb, from_=0, to=1440, width=6, textvariable=self.v["failback_minutes"])).pack(
            side="left")
        ttk.Label(fb, text="minutes on a failover pool before trying the primary again (0 = stay)",
                  style="Hint.TLabel").pack(side="left", padx=(6, 0))

        algo = ttk.LabelFrame(tab, text="Algorithm", padding=10)
        algo.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        self._reg(ttk.Radiobutton(algo, text="Hoohash (Hoosat)", variable=self.v["algorithm"],
                                  value="hoohash")).grid(row=0, column=0, sticky="w", padx=(0, 20))
        self._reg(ttk.Radiobutton(algo, text="Pepepow", variable=self.v["algorithm"],
                                  value="pepepow")).grid(row=0, column=1, sticky="w", padx=(0, 20))
        self._reg(ttk.Radiobutton(algo, text="Hoohash v2 proposal (OpenCL and CPU only)",
                                  variable=self.v["algorithm"], value="hoohashv2")).grid(row=0, column=2, sticky="w")

        dev = ttk.LabelFrame(tab, text="Devices", padding=10)
        dev.grid(row=3, column=0, sticky="ew", pady=(10, 0))
        dev.columnconfigure(6, weight=1)
        self._reg(ttk.Checkbutton(dev, text="Mine with CPU", variable=self.v["use_cpu"])).grid(
            row=0, column=0, sticky="w")
        ttk.Label(dev, text="Threads").grid(row=0, column=1, sticky="e", padx=(20, 4))
        self.cpu_threads_spin = self._reg(ttk.Spinbox(dev, from_=0, to=1024, width=6,
                                                      textvariable=self.v["cpu_threads"]))
        self.cpu_threads_spin.grid(row=0, column=2, sticky="w")
        ttk.Label(dev, text=f"0 = all ({os.cpu_count() or '?'})", style="Hint.TLabel").grid(
            row=0, column=3, sticky="w", padx=(6, 0))
        ttk.Label(dev, text="Priority").grid(row=0, column=4, sticky="e", padx=(20, 4))
        self.cpu_priority_combo = self._reg(ttk.Combobox(dev, values=CPU_PRIORITIES, width=12, state="readonly",
                                                         textvariable=self.v["cpu_priority"]), readonly_combo=True)
        self.cpu_priority_combo.grid(row=0, column=5, sticky="w")
        self._hint(dev, "low / idle keep the PC responsive", row=0, column=6, sticky="w", padx=(6, 0))

        self._reg(ttk.Checkbutton(dev, text="Mine with GPU", variable=self.v["use_gpu"])).grid(
            row=1, column=0, sticky="w", pady=(8, 0))
        self.opencl_check = self._reg(ttk.Checkbutton(dev, text="OpenCL (AMD / Intel / NVIDIA)",
                                                      variable=self.v["use_opencl"]))
        self.opencl_check.grid(row=2, column=0, columnspan=7, sticky="w", padx=(20, 0))
        self.cuda_check = self._reg(ttk.Checkbutton(dev, text="CUDA (NVIDIA, not Hoohash v2)",
                                                    variable=self.v["use_cuda"]))
        self.cuda_check.grid(row=3, column=0, columnspan=7, sticky="w", padx=(20, 0))

        ids = ttk.Frame(dev)
        ids.grid(row=4, column=0, columnspan=7, sticky="ew", padx=(20, 0), pady=(6, 0))
        ids.columnconfigure(1, weight=1)
        ttk.Label(ids, text="GPU bus IDs").grid(row=0, column=0, sticky="w", padx=(0, 6))
        self.gpu_ids_entry = self._reg(ttk.Entry(ids, textvariable=self.v["gpu_ids"]))
        self.gpu_ids_entry.grid(row=0, column=1, sticky="ew")
        self.detect_button = self._reg(ttk.Button(ids, text="Detect GPUs…", command=self.on_detect_gpus))
        self.detect_button.grid(row=0, column=2, sticky="e", padx=(6, 0))
        self._hint(ids, "Comma separated, e.g. 1,3. Leave empty to use all GPUs.",
                   row=1, column=1, sticky="w", pady=(2, 0))

        inten = ttk.LabelFrame(tab, text="Intensity", padding=10)
        inten.grid(row=4, column=0, sticky="ew", pady=(10, 0))
        self._build_intensity_controls(inten)
        self._hint(inten, "Share of the time each device mines; the rest it idles, which lowers power, heat "
                          "and fan noise. Changes apply right away, also while mining.",
                   row=1, column=0, columnspan=6, sticky="w", pady=(4, 0))

    def _build_intensity_controls(self, parent) -> None:
        """CPU and GPU intensity sliders; several copies can share the same variables."""
        for col, (key, label) in enumerate((("cpu_intensity", "CPU"), ("gpu_intensity", "GPU"))):
            ttk.Label(parent, text=label).grid(row=0, column=col * 3, sticky="w", padx=(0 if col == 0 else 24, 6))
            ttk.Scale(parent, from_=INTENSITY_STEP, to=100, orient="horizontal", length=180,
                      variable=self.v[key], command=lambda val, k=key: self._on_intensity_drag(k, val)).grid(
                row=0, column=col * 3 + 1, sticky="w")
            ttk.Label(parent, textvariable=self.intensity_text[key], width=5).grid(
                row=0, column=col * 3 + 2, sticky="w", padx=(6, 0))

    def _build_advanced_tab(self) -> None:
        tab = self.tab_adv
        tab.columnconfigure(0, weight=1, uniform="adv")
        tab.columnconfigure(1, weight=1, uniform="adv")

        def spin_row(parent, row, label, var, lo, hi, hint):
            ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=2)
            self._reg(ttk.Spinbox(parent, from_=lo, to=hi, width=8, textvariable=self.v[var])).grid(
                row=row, column=1, sticky="w", padx=(6, 6), pady=2)
            ttk.Label(parent, text=hint, style="Hint.TLabel").grid(row=row, column=2, sticky="w", pady=2)

        def file_row(parent, row, label, var, title, types):
            ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=2)
            frame = ttk.Frame(parent)
            frame.grid(row=row, column=1, columnspan=2, sticky="ew", padx=(6, 0), pady=2)
            frame.columnconfigure(0, weight=1)
            self._reg(ttk.Entry(frame, textvariable=self.v[var])).grid(row=0, column=0, sticky="ew")

            def browse() -> None:
                path = filedialog.askopenfilename(title=title, filetypes=types)
                if path:
                    self.v[var].set(path)
            self._reg(ttk.Button(frame, text="…", width=3, command=browse)).grid(row=0, column=1, padx=(4, 0))

        gpu = ttk.LabelFrame(tab, text="GPU tuning", padding=10)
        gpu.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        gpu.columnconfigure(2, weight=1)
        spin_row(gpu, 0, "Batch target (ms)", "gpu_batch_ms", 0, 10000, "default 50, 0 = off")
        spin_row(gpu, 1, "Work multiplier", "gpu_work_multiplier", 1, 1024, "initial batch size")
        ttk.Label(gpu, text="Auto-tune").grid(row=2, column=0, sticky="w", pady=2)
        self._reg(ttk.Combobox(gpu, values=AUTOTUNE_MODES, width=8, state="readonly",
                               textvariable=self.v["gpu_autotune"]), readonly_combo=True).grid(
            row=2, column=1, sticky="w", padx=(6, 6), pady=2)
        self._hint(gpu, "auto = tune once per GPU/driver", row=2, column=2, sticky="w")
        file_row(gpu, 3, "Tune cache file", "gpu_tune_file", "Auto-tune cache",
                 (("JSON files", "*.json"), ("All files", "*.*")))
        self._hint(gpu, f"Empty = hoominer-tune.json next to {MINER_EXE}", row=4, column=1, columnspan=2,
                   sticky="w", padx=(6, 0))
        self._reg(ttk.Checkbutton(gpu, text="Exact FP64 kernel (Hoohash / Pepepow, --hoohash-exact)",
                                  variable=self.v["hoohash_exact"])).grid(
            row=5, column=0, columnspan=3, sticky="w", pady=(6, 0))
        self._hint(gpu, "Off (default): fast fixed-point kernel, about 2.3x faster.\n"
                        "About 1 hash in 6000 is wrong and only loses that nonce:\n"
                        "every GPU hit is re-checked on the CPU before it is sent.",
                   row=6, column=0, columnspan=3, sticky="w")

        ocl = ttk.LabelFrame(tab, text="OpenCL", padding=10)
        ocl.grid(row=0, column=1, sticky="nsew", padx=(5, 0))
        ocl.columnconfigure(2, weight=1)
        ttk.Label(ocl, text="Optimization (-O)").grid(row=0, column=0, sticky="w", pady=2)
        self._reg(ttk.Combobox(ocl, values=("0", "1", "2", "3"), width=6, state="readonly",
                               textvariable=self.v["opencl_o"]), readonly_combo=True).grid(
            row=0, column=1, sticky="w", padx=(6, 6), pady=2)
        self._hint(ocl, "default 2", row=0, column=2, sticky="w")
        spin_row(ocl, 1, "Reset interval (s)", "opencl_reset_interval", 0, 864000, "0 = never")
        self._reg(ttk.Checkbutton(ocl, text="Disable driver kernel cache",
                                  variable=self.v["disable_opencl_cache"])).grid(
            row=2, column=0, columnspan=3, sticky="w", pady=(4, 2))
        ttk.Label(ocl, text="Build options").grid(row=3, column=0, sticky="w", pady=2)
        self._reg(ttk.Entry(ocl, textvariable=self.v["opencl_build_options"])).grid(
            row=3, column=1, columnspan=2, sticky="ew", padx=(6, 0), pady=2)
        file_row(ocl, 4, "Kernel source", "opencl_kernel", "OpenCL kernel source",
                 (("OpenCL sources", "*.cl"), ("All files", "*.*")))

        api = ttk.LabelFrame(tab, text="API (used for statistics)", padding=10)
        api.grid(row=1, column=0, sticky="nsew", padx=(0, 5), pady=(10, 0))
        api.columnconfigure(2, weight=1)
        self._reg(ttk.Checkbutton(api, text="Enable API", variable=self.v["api_enabled"])).grid(
            row=0, column=0, columnspan=3, sticky="w")
        spin_row(api, 1, "Port", "api_port", 1, 65535, "default 8042")
        self._reg(ttk.Checkbutton(api, text="Allow access from other computers",
                                  variable=self.v["api_remote"])).grid(row=2, column=0, columnspan=3, sticky="w")
        self._hint(api, "Off = this PC only. Without the API the Statistics tab stays empty.",
                   row=3, column=0, columnspan=3, sticky="w", pady=(4, 0))

        misc = ttk.LabelFrame(tab, text="Miner output", padding=10)
        misc.grid(row=1, column=1, sticky="nsew", padx=(5, 0), pady=(10, 0))
        misc.columnconfigure(2, weight=1)
        self._reg(ttk.Checkbutton(misc, text="Debug output (--debug)", variable=self.v["debug"])).grid(
            row=0, column=0, columnspan=3, sticky="w")
        spin_row(misc, 1, "Hashrate table every (s)", "stats_interval", 1, 3600, "default 10")
        ttk.Label(misc, text="Extra arguments").grid(row=2, column=0, sticky="w", pady=(6, 0))
        self._reg(ttk.Entry(misc, textvariable=self.v["extra_args"])).grid(
            row=2, column=1, columnspan=2, sticky="ew", padx=(6, 0), pady=(6, 0))

        bench = ttk.LabelFrame(tab, text="Benchmark (offline, no pool needed)", padding=10)
        bench.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        bench.columnconfigure(5, weight=1)
        ttk.Label(bench, text="Seconds per device").grid(row=0, column=0, sticky="w")
        self._reg(ttk.Spinbox(bench, from_=1, to=3600, width=7, textvariable=self.v["benchmark_seconds"])).grid(
            row=0, column=1, sticky="w", padx=(6, 16))
        ttk.Label(bench, text="Nonces verified").grid(row=0, column=2, sticky="w")
        self._reg(ttk.Spinbox(bench, from_=0, to=1000000, increment=1024, width=9,
                              textvariable=self.v["benchmark_verify"])).grid(row=0, column=3, sticky="w",
                                                                              padx=(6, 16))
        self.bench_button = self._reg(ttk.Button(bench, text="Run Benchmark", command=self.on_benchmark))
        self.bench_button.grid(row=0, column=4, sticky="w")
        self._hint(bench, "Checks each GPU against the CPU reference (0 = skip) and measures the hashrate. "
                          "Results open in a window when it finishes.",
                   row=1, column=0, columnspan=6, sticky="w", pady=(4, 0))

        prev = ttk.LabelFrame(tab, text="Command line", padding=10)
        prev.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        prev.columnconfigure(0, weight=1)
        ttk.Entry(prev, textvariable=self.preview_var, state="readonly").grid(row=0, column=0, sticky="ew")
        ttk.Button(prev, text="Copy", command=self._copy_preview).grid(row=0, column=1, padx=(6, 0))
        self._reg(ttk.Button(prev, text="Reset to defaults", command=self._reset_defaults)).grid(
            row=0, column=2, padx=(6, 0))

    def _build_launcher_tab(self) -> None:
        """Launcher options apply immediately, also while the miner runs."""
        tab = self.tab_launcher
        tab.columnconfigure(0, weight=1)

        start = ttk.LabelFrame(tab, text="Startup", padding=10)
        start.grid(row=0, column=0, sticky="ew")
        self.autostart_check = ttk.Checkbutton(start, text="Open the launcher when I sign in to Windows",
                                               variable=self.autostart_var, command=self._on_autostart_toggle)
        self.autostart_check.grid(row=0, column=0, sticky="w")
        if not autostart_supported():
            self.autostart_check.configure(state="disabled")
        ttk.Checkbutton(start, text="Start mining when the launcher opens",
                        variable=self.v["start_on_launch"]).grid(row=1, column=0, sticky="w")
        ttk.Checkbutton(start, text="Start minimized", variable=self.v["start_minimized"]).grid(
            row=2, column=0, sticky="w")
        self._hint(start, "Together these turn a PC into an unattended rig that resumes after a reboot.",
                   row=3, column=0, sticky="w", pady=(4, 0))

        rs = ttk.LabelFrame(tab, text="Restarts and watchdog", padding=10)
        rs.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        rs.columnconfigure(3, weight=1)
        ttk.Checkbutton(rs, text="Restart the miner if it exits", variable=self.v["auto_restart"]).grid(
            row=0, column=0, columnspan=4, sticky="w")

        def row(r, check_var, before, var, lo, hi, after):
            if check_var:
                ttk.Checkbutton(rs, text=before, variable=self.v[check_var]).grid(row=r, column=0, sticky="w",
                                                                                 pady=2)
            else:
                ttk.Label(rs, text=before).grid(row=r, column=0, sticky="w", pady=2)
            ttk.Spinbox(rs, from_=lo, to=hi, width=6, textvariable=self.v[var]).grid(
                row=r, column=1, sticky="w", padx=(6, 6), pady=2)
            ttk.Label(rs, text=after, style="Hint.TLabel").grid(row=r, column=2, columnspan=2, sticky="w")

        row(1, "watchdog_enabled", "Restart if the hashrate stays at zero for", "watchdog_minutes", 1, 1440,
            "minutes while connected to the pool (catches hung GPUs)")
        row(2, None, "Restart if no share is accepted for", "no_share_minutes", 0, 1440,
            "minutes while connected (0 = off)")
        row(3, None, "Restart every", "restart_hours", 0, 720, "hours (0 = off)")

        logs = ttk.LabelFrame(tab, text="Logging", padding=10)
        logs.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        logs.columnconfigure(1, weight=1)
        ttk.Checkbutton(logs, text="Also write the log to a daily file in the logs folder",
                        variable=self.v["log_to_file"]).grid(row=0, column=0, sticky="w")
        ttk.Button(logs, text="Open logs folder", command=self._open_logs_folder).grid(row=0, column=2, sticky="e")

        tools = ttk.LabelFrame(tab, text="Tools", padding=10)
        tools.grid(row=3, column=0, sticky="ew", pady=(10, 0))
        ttk.Button(tools, text="Open miner folder", command=self._open_miner_folder).pack(side="left")
        self.clear_tune_button = self._reg(ttk.Button(tools, text="Clear auto-tune cache…",
                                                      command=self._clear_tune_cache))
        self.clear_tune_button.pack(side="left", padx=(6, 0))
        ttk.Label(tools, text="Shortcuts: F5 start/stop, Ctrl+F search the log.",
                  style="Hint.TLabel").pack(side="left", padx=(12, 0))

    def _build_stats_tab(self) -> None:
        tab = self.tab_stats
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(2, weight=3)
        tab.rowconfigure(3, weight=2)

        tiles = ttk.Frame(tab)
        tiles.grid(row=0, column=0, sticky="ew")
        layout = ((("hashrate", "Hashrate"), ("average", "Session average"), ("accepted", "Accepted"),
                   ("rejected", "Rejected / stale"), ("shares_h", "Shares per hour")),
                  (("uptime", "Miner uptime"), ("last_share", "Last share"), ("difficulty", "Difficulty"),
                   ("pool", "Pool")))
        self.tile_labels: dict[str, ttk.Label] = {}
        for r, row in enumerate(layout):
            for c, (key, caption) in enumerate(row):
                tiles.columnconfigure(c, weight=1, uniform="tiles")
                cell = ttk.Frame(tiles, padding=(4, 0 if r == 0 else 8, 4, 0))
                cell.grid(row=r, column=c, columnspan=2 if key == "pool" else 1, sticky="w")
                ttk.Label(cell, text=caption, style="TileCaption.TLabel").grid(row=0, column=0, sticky="w")
                style = "TLabel" if key == "pool" else "Tile.TLabel"
                label = ttk.Label(cell, textvariable=self.tile_vars[key], style=style)
                label.grid(row=1, column=0, sticky="w")
                self.tile_labels[key] = label

        inten = ttk.Frame(tab)
        inten.grid(row=1, column=0, sticky="w", pady=(10, 0), padx=(4, 0))
        ttk.Label(inten, text="Intensity", style="TileCaption.TLabel").grid(row=0, column=0, padx=(0, 12))
        box = ttk.Frame(inten)
        box.grid(row=0, column=1)
        self._build_intensity_controls(box)

        chart_frame = ttk.LabelFrame(tab, text="Hashrate history", padding=6)
        chart_frame.grid(row=2, column=0, sticky="nsew", pady=(10, 0))
        chart_frame.columnconfigure(0, weight=1)
        chart_frame.rowconfigure(1, weight=1)
        bar = ttk.Frame(chart_frame)
        bar.grid(row=0, column=0, sticky="ew")
        ttk.Label(bar, text="Series").pack(side="left")
        self.series_combo = ttk.Combobox(bar, textvariable=self.series_var, values=("Total",),
                                         state="readonly", width=30)
        self.series_combo.pack(side="left", padx=(6, 12))
        self.series_combo.bind("<<ComboboxSelected>>", lambda _e: self._draw_chart())
        ttk.Label(bar, text="Window").pack(side="left")
        window_combo = ttk.Combobox(bar, textvariable=self.window_var, values=list(CHART_WINDOWS),
                                    state="readonly", width=11)
        window_combo.pack(side="left", padx=(6, 0))
        window_combo.bind("<<ComboboxSelected>>", lambda _e: self._draw_chart())
        ttk.Button(bar, text="Export CSV…", command=self._export_csv).pack(side="right")
        ttk.Label(bar, textvariable=self.tile_vars["api"], style="Hint.TLabel").pack(side="right", padx=(0, 10))
        self.chart = tk.Canvas(chart_frame, highlightthickness=0, height=200)
        self.chart.grid(row=1, column=0, sticky="nsew", pady=(6, 0))
        self.chart.bind("<Configure>", lambda _e: self._draw_chart())
        self.chart.bind("<Motion>", self._on_chart_motion)
        self.chart.bind("<Leave>", lambda _e: self.chart.delete("hover"))

        table_frame = ttk.LabelFrame(tab, text="Devices", padding=6)
        table_frame.grid(row=3, column=0, sticky="nsew", pady=(10, 0))
        table_frame.columnconfigure(0, weight=1)
        table_frame.rowconfigure(0, weight=1)
        columns = ("device", "bus", "hashrate", "share", "accepted", "stale", "rejected", "rej_pct")
        headings = ("Device", "Bus ID", "Hashrate", "% of total", "Accepted", "Stale", "Rejected", "Reject %")
        widths = (230, 60, 100, 80, 75, 60, 70, 70)
        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings", height=5)
        for col, head, width in zip(columns, headings, widths):
            self.tree.heading(col, text=head)
            self.tree.column(col, width=width, anchor="w" if col == "device" else "e", stretch=col == "device")
        self.tree.grid(row=0, column=0, sticky="nsew")
        sb = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=sb.set)

    def _build_log_tab(self) -> None:
        tab = self.tab_log
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(1, weight=1)

        search = ttk.Frame(tab)
        search.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        search.columnconfigure(1, weight=1)
        ttk.Label(search, text="Find").grid(row=0, column=0, sticky="w", padx=(0, 6))
        self.log_search_entry = ttk.Entry(search, textvariable=self.log_search_var)
        self.log_search_entry.grid(row=0, column=1, sticky="ew")
        self.log_search_entry.bind("<Return>", lambda _e: self._log_find(forward=True))
        self.log_search_entry.bind("<Shift-Return>", lambda _e: self._log_find(forward=False))
        self.log_search_entry.bind("<Escape>", lambda _e: self.log_search_var.set(""))
        self.log_search_var.trace_add("write", lambda *_a: self._log_highlight())
        ttk.Button(search, text="Previous", command=lambda: self._log_find(forward=False)).grid(
            row=0, column=2, padx=(6, 0))
        ttk.Button(search, text="Next", command=lambda: self._log_find(forward=True)).grid(
            row=0, column=3, padx=(6, 0))
        self.log_match_var = tk.StringVar()
        ttk.Label(search, textvariable=self.log_match_var, style="Hint.TLabel", width=14).grid(
            row=0, column=4, padx=(8, 0))

        mono = tkfont.nametofont("TkFixedFont")
        self.log_text = tk.Text(tab, wrap="none", state="disabled", font=mono)
        self.log_text.grid(row=1, column=0, sticky="nsew")
        self._color_log()
        ys = ttk.Scrollbar(tab, orient="vertical", command=self.log_text.yview)
        ys.grid(row=1, column=1, sticky="ns")
        xs = ttk.Scrollbar(tab, orient="horizontal", command=self.log_text.xview)
        xs.grid(row=2, column=0, sticky="ew")
        self.log_text.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        bar = ttk.Frame(tab)
        bar.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        ttk.Checkbutton(bar, text="Auto-scroll", variable=self.autoscroll_var).pack(side="left")
        ttk.Button(bar, text="Save log…", command=self._save_log).pack(side="right")
        ttk.Button(bar, text="Copy all", command=self._copy_log).pack(side="right", padx=(0, 6))
        ttk.Button(bar, text="Clear", command=self._clear_log).pack(side="right", padx=(0, 6))

    # -- settings persistence ---------------------------------------------

    def _apply_settings(self, s: dict, keys=None) -> None:
        self.loading = True
        try:
            for name in keys or DEFAULT_SETTINGS:
                default = DEFAULT_SETTINGS[name]
                value = s.get(name, default)
                if name == "stratum_urls":
                    if isinstance(value, str):
                        value = [value]
                    self.stratum_text.delete("1.0", "end")
                    self.stratum_text.insert("1.0", "\n".join(value))
                    self.stratum_text.edit_modified(False)
                elif isinstance(default, bool):
                    self.v[name].set(bool(value))
                else:
                    self.v[name].set(str(value))
        finally:
            self.loading = False
        self._update_dependent_states()
        self._update_preview()

    def _load_settings(self) -> None:
        path = _get_settings_file()
        raw: dict = {}
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
            except Exception as e:
                self.log(f"Could not read settings: {e}")

        s = dict(DEFAULT_SETTINGS)
        s.update({k: v for k, v in raw.items() if k in DEFAULT_SETTINGS})
        # Migrate settings written by older launcher versions.
        if "stratum_urls" not in raw and raw.get("stratum"):
            s["stratum_urls"] = [raw["stratum"]]
        if "user" not in raw and raw.get("wallet"):
            s["user"] = raw["wallet"]
        if raw.get("device_mode") == "cpu" and "use_gpu" not in raw:
            s["use_gpu"] = False
        if raw.get("device_mode") == "gpu" and "use_cpu" not in raw:
            s["use_cpu"] = False
        if raw.get("disable_cuda") and "use_cuda" not in raw:
            s["use_cuda"] = False
        if isinstance(s["stratum_urls"], str):
            s["stratum_urls"] = [s["stratum_urls"]]

        profiles = raw.get("profiles")
        self.profiles = {str(k): v for k, v in profiles.items() if isinstance(v, dict)} \
            if isinstance(profiles, dict) else {}
        active = raw.get("profile", "")
        if self.args.profile:
            if self.args.profile in self.profiles:
                active = self.args.profile
            else:
                self.root.after(100, lambda: self.log(f"Profile \"{self.args.profile}\" not found."))
        if active in self.profiles:
            s.update({k: v for k, v in self.profiles[active].items() if k in PROFILE_KEYS})
        else:
            active = ""
        self.window_geometry = raw.get("window_geometry", "")
        m = re.fullmatch(r"(\d+)x(\d+)([+-]-?\d+)([+-]-?\d+)", self.window_geometry or "")
        if m:
            w, h, x, y = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
            geometry = f"{w}x{h}"
            # Restore the position only if the title bar is still on screen (a monitor may be gone).
            if 0 <= x < self.root.winfo_vrootwidth() - 100 and 0 <= y < self.root.winfo_vrootheight() - 50:
                geometry += f"+{x}+{y}"
            self.root.geometry(geometry)
        self._apply_settings(s)
        self._refresh_profiles(active)

    def _save_settings(self) -> None:
        s = self.collect_settings()
        active = self.profile_var.get()
        if active in self.profiles:
            self.profiles[active] = {k: s[k] for k in PROFILE_KEYS}
        data = dict(s)
        data["profile"] = active if active in self.profiles else ""
        data["profiles"] = self.profiles
        if self.root.state() == "normal" and self.root.winfo_ismapped() and self.root.winfo_width() > 100:
            self.window_geometry = self.root.geometry()
        data["window_geometry"] = self.window_geometry
        path = _get_settings_file()
        try:
            with open(path + ".tmp", "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            os.replace(path + ".tmp", path)  # never leave a half-written settings file
        except Exception as e:
            self.log(f"Could not save settings: {e}")

    def _reset_defaults(self) -> None:
        if not messagebox.askyesno(APP_TITLE, "Reset all advanced options to the miner defaults?\n\n"
                                              "Pool, wallet and device selection are kept."):
            return
        s = self.collect_settings()
        keep = {"stratum_urls", "user", "worker", "password", "failback_minutes", "algorithm", "use_cpu",
                "use_gpu", "use_opencl", "use_cuda", "cpu_threads", "cpu_priority", "gpu_ids",
                "cpu_intensity", "gpu_intensity"} | LAUNCHER_KEYS
        s.update({k: v for k, v in DEFAULT_SETTINGS.items() if k not in keep})
        self._apply_settings(s)

    # -- profiles ----------------------------------------------------------

    def _refresh_profiles(self, active: str) -> None:
        names = sorted(self.profiles, key=str.lower)
        self.profile_combo.configure(values=names)
        self.profile_var.set(active if active in self.profiles else "")
        self._profile_shown = self.profile_var.get()
        self._update_title()

    def _update_title(self) -> None:
        active = self.profile_var.get()
        suffix = f" – {active}" if active else ""
        self.root.title(f"{APP_TITLE} {HOOMINER_VERSION}{suffix}")

    def _ask_profile_name(self, title: str, initial: str = "") -> str | None:
        name = simpledialog.askstring(APP_TITLE, title, initialvalue=initial, parent=self.root)
        if name is None:
            return None
        name = name.strip()
        if not name:
            return None
        return name

    def _profile_save_as(self) -> None:
        name = self._ask_profile_name("Save the current settings as profile:", self.profile_var.get())
        if not name:
            return
        if name in self.profiles and name != self.profile_var.get():
            if not messagebox.askyesno(APP_TITLE, f"Profile \"{name}\" exists. Overwrite it?"):
                return
        s = self.collect_settings()
        self.profiles[name] = {k: s[k] for k in PROFILE_KEYS}
        self._refresh_profiles(name)
        self._save_settings()
        self.log(f"Saved profile \"{name}\".")

    def _profile_rename(self) -> None:
        old = self.profile_var.get()
        if not old:
            messagebox.showinfo(APP_TITLE, "Select a profile first.")
            return
        new = self._ask_profile_name(f"Rename profile \"{old}\" to:", old)
        if not new or new == old:
            return
        if new in self.profiles:
            messagebox.showerror(APP_TITLE, f"Profile \"{new}\" already exists.")
            return
        self.profiles[new] = self.profiles.pop(old)
        self._refresh_profiles(new)
        self._save_settings()

    def _profile_delete(self) -> None:
        name = self.profile_var.get()
        if not name:
            messagebox.showinfo(APP_TITLE, "Select a profile first.")
            return
        if not messagebox.askyesno(APP_TITLE, f"Delete profile \"{name}\"?\n\n"
                                              "The settings on screen stay as they are."):
            return
        self.profiles.pop(name, None)
        self._refresh_profiles("")
        self._save_settings()

    def _on_profile_selected(self, _event=None) -> None:
        new = self.profile_var.get()
        if new not in self.profiles:
            return
        # Keep edits made to the previous profile before switching.
        old = self._profile_shown
        if old in self.profiles and old != new:
            s = self.collect_settings()
            self.profiles[old] = {k: s[k] for k in PROFILE_KEYS}
        s = self.collect_settings()
        s.update({k: v for k, v in self.profiles[new].items() if k in PROFILE_KEYS})
        self._apply_settings(s, PROFILE_KEYS)
        self._profile_shown = new
        self._update_title()
        self.log(f"Loaded profile \"{new}\".")

    # -- reactive UI -------------------------------------------------------

    def _on_var_change(self, name: str) -> None:
        if self.loading:
            return
        if name == "algorithm" and self.v["algorithm"].get() in NO_CUDA_ALGORITHMS:
            self.v["use_cuda"].set(False)  # no CUDA kernel for this algorithm
        if name in ("use_cpu", "use_gpu", "use_opencl", "use_cuda", "algorithm"):
            self._update_dependent_states()
        if name == "log_to_file" and not self.v["log_to_file"].get():
            self._close_log_file()
        if name in ("cpu_intensity", "gpu_intensity"):
            self._schedule_intensity_apply()
        if name not in LAUNCHER_KEYS:
            self._update_preview()

    def _on_stratum_modified(self, _event=None) -> None:
        if self.stratum_text.edit_modified():
            self.stratum_text.edit_modified(False)
            self._update_preview()

    def _update_dependent_states(self) -> None:
        if self.state != "idle":
            return
        gpu = bool(self.v["use_gpu"].get())
        for w in (self.opencl_check, self.cuda_check, self.gpu_ids_entry, self.detect_button):
            w.configure(state="normal" if gpu else "disabled")
        if self.v["algorithm"].get() in NO_CUDA_ALGORITHMS:
            self.cuda_check.configure(state="disabled")
        cpu = bool(self.v["use_cpu"].get())
        self.cpu_threads_spin.configure(state="normal" if cpu else "disabled")
        self.cpu_priority_combo.configure(state="readonly" if cpu else "disabled")

    def _update_preview(self) -> None:
        try:
            cmd = build_command(MINER_EXE, self.collect_settings())
            self.preview_var.set(subprocess.list2cmdline(cmd))
        except ValueError as e:
            self.preview_var.set(f"Invalid extra arguments: {e}")

    def _copy_preview(self) -> None:
        self.root.clipboard_clear()
        self.root.clipboard_append(self.preview_var.get())

    def _set_inputs_enabled(self, enabled: bool) -> None:
        for w in self.inputs:
            try:
                if w in self.readonly_combos:
                    w.configure(state="readonly" if enabled else "disabled")
                elif isinstance(w, tk.Text):  # plain Tk widget: no themed disabled look
                    w.configure(state="normal" if enabled else "disabled")
                    self._color_text_input(w)
                else:
                    w.configure(state="normal" if enabled else "disabled")
            except tk.TclError:
                pass
        if enabled:
            self._update_dependent_states()

    def _set_state(self, state: str, status: str | None = None) -> None:
        self.state = state
        if status is not None:
            self.status_var.set(status)
        idle = state == "idle"
        self._set_inputs_enabled(idle)
        if state == "starting":
            self.progress.grid()
            self.progress.start(10)
        else:
            self.progress.stop()
            self.progress.grid_remove()
        if idle:
            self.start_button.configure(text="Start Mining", state="normal")
        elif state == "starting":
            self.start_button.configure(text="Starting…", state="disabled")
        elif state == "restarting":
            self.start_button.configure(text="Cancel Restart", state="normal")
        else:
            label = "Stop Benchmark" if self.proc_mode == "benchmark" else "Stop Mining"
            self.start_button.configure(text=label, state="normal")

    def _on_autostart_toggle(self) -> None:
        want = bool(self.autostart_var.get())
        try:
            set_autostart(want)
            self.log("The launcher now opens at sign-in." if want else "The launcher no longer opens at sign-in.")
        except OSError as e:
            self.autostart_var.set(autostart_enabled())
            messagebox.showerror(APP_TITLE, f"Could not change the sign-in setting:\n\n{e}")

    # -- logging -----------------------------------------------------------

    def log(self, message: str) -> None:
        """Log a GUI message (main thread only)."""
        self._append_log([(f"[GUI {datetime.now():%H:%M:%S}] {message}", "gui")])

    def _append_log(self, lines: list[tuple[str, str | None]]) -> None:
        self.log_text.configure(state="normal")
        for text, tag in lines:
            self.log_text.insert("end", text + "\n", tag or ())
        line_count = int(self.log_text.index("end-1c").split(".")[0])
        if line_count > LOG_MAX_LINES:
            self.log_text.delete("1.0", f"{line_count - LOG_MAX_LINES}.0")
        self.log_text.configure(state="disabled")
        if self.autoscroll_var.get():
            self.log_text.see("end")
        if self.log_search_var.get():
            self._log_highlight(lines_only=len(lines))
        if self.v["log_to_file"].get():
            self._write_log_file(lines)

    def _write_log_file(self, lines: list[tuple[str, str | None]]) -> None:
        today = datetime.now().strftime("%Y-%m-%d")
        try:
            if self.log_file is None or self.log_file_date != today:
                self._close_log_file()
                os.makedirs(_get_log_dir(), exist_ok=True)
                self.log_file = open(os.path.join(_get_log_dir(), f"hoominer-{today}.log"), "a",
                                     encoding="utf-8")
                self.log_file_date = today
            self.log_file.write("".join(text + "\n" for text, _tag in lines))
            self.log_file.flush()
        except OSError as e:
            self._close_log_file()
            self.v["log_to_file"].set(False)
            messagebox.showerror(APP_TITLE, f"Could not write the log file; file logging is turned off.\n\n{e}")

    def _close_log_file(self) -> None:
        if self.log_file is not None:
            try:
                self.log_file.close()
            except OSError:
                pass
            self.log_file = None

    def _clear_log(self) -> None:
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")
        self.log_match_var.set("")

    def _copy_log(self) -> None:
        self.root.clipboard_clear()
        self.root.clipboard_append(self.log_text.get("1.0", "end-1c"))

    def _save_log(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Save miner log", defaultextension=".txt",
            initialfile=f"hoominer-{datetime.now():%Y%m%d-%H%M%S}.log",
            filetypes=(("Log files", "*.log *.txt"), ("All files", "*.*")))
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.log_text.get("1.0", "end-1c"))

    def _focus_log_search(self, _event=None) -> None:
        self.notebook.select(self.tab_log)
        self.log_search_entry.focus_set()
        self.log_search_entry.select_range(0, "end")

    def _log_highlight(self, lines_only: int = 0) -> None:
        """Mark every match. With lines_only, only rescan the last few appended lines."""
        t = self.log_text
        query = self.log_search_var.get()
        start = "1.0"
        if lines_only:
            start = f"end-{lines_only + 1}l linestart"
        else:
            t.tag_remove("match", "1.0", "end")
            t.tag_remove("current", "1.0", "end")
        if not query:
            self.log_match_var.set("")
            return
        count_var = tk.IntVar()
        pos = start
        while True:
            pos = t.search(query, pos, stopindex="end", nocase=True, count=count_var)
            if not pos or count_var.get() == 0:
                break
            end = f"{pos}+{count_var.get()}c"
            t.tag_add("match", pos, end)
            pos = end
        total = len(t.tag_ranges("match")) // 2
        self.log_match_var.set(f"{total} match{'es' if total != 1 else ''}")

    def _log_find(self, forward: bool = True) -> None:
        t = self.log_text
        query = self.log_search_var.get()
        if not query:
            return
        current = t.tag_ranges("current")
        if forward:
            start = current[1] if current else "1.0"
            pos = t.search(query, start, stopindex="end", nocase=True) or \
                t.search(query, "1.0", stopindex="end", nocase=True)
        else:
            start = current[0] if current else "end"
            pos = t.search(query, start, stopindex="1.0", nocase=True, backwards=True) or \
                t.search(query, "end", stopindex="1.0", nocase=True, backwards=True)
        if not pos:
            self.log_match_var.set("no matches")
            return
        t.tag_remove("current", "1.0", "end")
        t.tag_add("current", pos, f"{pos}+{len(query)}c")
        self.autoscroll_var.set(False)  # otherwise new lines scroll the match away
        t.see(pos)

    def _handle_miner_line(self, line: str) -> tuple[str, str | None]:
        m = OPENCL_NAME_RE.search(line)
        if m:
            self.device_names[m.group(2)] = m.group(1).strip()
        if "Failed to start API" in line and self.proc is not None and self.proc_mode == "mining":
            # Our miner has no API; whatever answers on the port belongs to another process.
            self.api_failed = True
            self.poll_port = None
            self.tile_vars["api"].set("API failed to start (port in use?)")
        return line, ("error" if ERROR_LINE_RE.search(line) else None)

    # -- process management ------------------------------------------------

    def _normalize_urls(self) -> None:
        """Add the missing stratum+tcp:// to bare host:port entries."""
        urls = self._stratum_urls()
        fixed = [f"stratum+tcp://{u}" if BARE_HOST_PORT_RE.match(u) else u for u in urls]
        if fixed != urls:
            self.stratum_text.delete("1.0", "end")
            self.stratum_text.insert("1.0", "\n".join(fixed))
            self.log("Added stratum+tcp:// to pool addresses without a protocol.")

    def _validate(self, s: dict, mode: str) -> bool:
        if mode == "mining":
            if not s["stratum_urls"]:
                messagebox.showerror(APP_TITLE, "Enter at least one stratum URL.")
                return False
            bad = [u for u in s["stratum_urls"]
                   if not STRATUM_RE.match(u) or not 1 <= int(STRATUM_RE.match(u).group(3)) <= 65535]
            if bad:
                messagebox.showerror(APP_TITLE, "Invalid stratum URL(s):\n\n" + "\n".join(bad) +
                                     "\n\nExpected stratum+tcp://host:port (or stratum+ssl:// / stratum+tls://).")
                return False
            if len(s["stratum_urls"]) > 16:
                messagebox.showerror(APP_TITLE, "The miner accepts at most 16 stratum URLs.")
                return False
            if not s["user"]:
                messagebox.showerror(APP_TITLE, "Enter your wallet address / pool user.")
                return False
            if s["worker"] and not WORKER_RE.match(s["worker"]):
                messagebox.showerror(APP_TITLE, "Worker names may only use letters, digits, - and _ "
                                                "(at most 64 characters).")
                return False
            wallet = s["user"].split(".")[0]
            if s["algorithm"] == "hoohash" and not wallet.startswith("hoosat:"):
                if not messagebox.askyesno(APP_TITLE, "The wallet does not look like a Hoosat address "
                                                      "(hoosat:…).\n\nStart anyway?"):
                    return False
            if s["worker"] and "." in s["user"]:
                if not messagebox.askyesno(APP_TITLE, "The wallet already ends in .<worker> and a worker name "
                                                      "is set as well, so the pool would see two.\n\n"
                                                      "Start anyway?"):
                    return False
        if not s["use_cpu"] and not (s["use_gpu"] and (s["use_opencl"] or s["use_cuda"])):
            messagebox.showerror(APP_TITLE, "All devices are disabled. Enable CPU or at least one GPU backend.")
            return False
        if s["gpu_ids"] and not re.fullmatch(r"\d+(\s*,\s*\d+)*", s["gpu_ids"]):
            messagebox.showerror(APP_TITLE, "GPU bus IDs must be numbers separated by commas, e.g. 1,3.")
            return False
        for key, label in (("opencl_kernel", "OpenCL kernel source"),):
            if s[key] and not os.path.isfile(s[key]):
                messagebox.showerror(APP_TITLE, f"{label} not found:\n\n{s[key]}")
                return False
        try:
            build_command(MINER_EXE, s, mode)
        except ValueError as e:
            messagebox.showerror(APP_TITLE, f"Could not parse extra arguments: {e}")
            return False
        return True

    def on_start_stop(self) -> None:
        if self.state == "idle":
            self.start_process("mining")
        elif self.state == "restarting":
            self._cancel_restart()
            self._set_state("idle", "Stopped")
        elif self.state == "running":
            self.stop_process()

    def on_benchmark(self) -> None:
        if self.state == "idle":
            self.start_process("benchmark")

    def _start_on_launch(self) -> None:
        if self.state != "idle":
            return
        s = self.collect_settings()
        if not s["stratum_urls"] or not s["user"]:
            self.log("Not starting automatically: pool or wallet is missing.")
            return
        self.log("Starting automatically.")
        self.start_process("mining")

    def start_process(self, mode: str, auto: bool = False) -> None:
        if not auto and mode == "mining":
            if self._adopt_orphan(find_orphaned_miners()):
                return
            self._normalize_urls()
        s = self.collect_settings()
        s["gpu_ids"] = re.sub(r"\s+", "", s["gpu_ids"])
        if not auto:
            if not self._validate(s, mode):
                return
            self._save_settings()
            if not self._check_other_miners():
                return
            if mode == "mining":
                self._reset_stats()
        if mode == "mining" and s["api_enabled"] and port_in_use(s["api_port"]):
            free = find_free_port(s["api_port"])
            if free is None:
                self.log(f"API port {s['api_port']} is in use and no free port was found; statistics disabled.")
                s["api_enabled"] = False
            else:
                self.log(f"API port {s['api_port']} is already in use by another program; "
                         f"using port {free} for this run.")
                s["api_port"] = free
        bench_json = None
        if mode == "benchmark":
            bench_json = os.path.join(tempfile.gettempdir(), f"hoominer-benchmark-{os.getpid()}.json")
            try:
                os.remove(bench_json)
            except OSError:
                pass
        self.bench_json_path = bench_json
        self.proc_mode = mode
        self.user_stopped = False
        self.planned_restart = False
        self._set_state("starting", "Downloading / starting…")
        threading.Thread(target=self._start_worker, args=(s, mode, bench_json), daemon=True).start()

    def _check_other_miners(self) -> bool:
        """Warn about hoominer processes this GUI did not start. Returns False to abort."""
        others = list_miner_processes()
        if not others:
            return True
        listing = "\n".join(f"  PID {pid}: {path or 'unknown path'}" for pid, path in others)
        answer = messagebox.askyesnocancel(
            APP_TITLE,
            f"{len(others)} other hoominer process(es) are already running:\n\n{listing}\n\n"
            "They compete for the same CPU/GPU, and one may be holding the API port, "
            "which makes the statistics show its numbers instead of yours.\n\n"
            "Yes = stop them and continue\nNo = continue anyway\nCancel = do not start")
        if answer is None:
            return False
        if answer:
            for pid, _path in others:
                result = subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True,
                                        creationflags=_no_window_flags())
                ok = result.returncode == 0
                self.log(f"{'Stopped' if ok else 'Could not stop'} hoominer PID {pid}.")
            time.sleep(0.5)  # let the OS release the API port
        return True

    def _start_worker(self, s: dict, mode: str, bench_json: str | None) -> None:
        try:
            exe = resolve_miner_exe()
            cmd = build_command(exe, s, mode, bench_json)
            proc = subprocess.Popen(
                cmd, cwd=os.path.dirname(exe), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, env=_child_env(), creationflags=_no_window_flags())
        except Exception as e:
            self.events.put(("start_failed", str(e)))
            return
        if self.closing:  # window was closed while the miner was starting
            proc.terminate()
            return
        threading.Thread(target=self._reader, args=(proc,), daemon=True).start()
        self.events.put(("started", (proc, cmd, s)))

    def _reader(self, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        for raw in iter(proc.stdout.readline, b""):
            self.events.put(("line", raw.decode("utf-8", errors="replace").rstrip("\r\n")))
        proc.stdout.close()

    def _terminate(self, proc: subprocess.Popen) -> None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    def stop_process(self) -> None:
        self.user_stopped = True
        self._cancel_restart()
        proc = self.proc
        if proc and proc.poll() is None:
            self.log("Stopping miner…")
            self._terminate(proc)
        # Exit handling continues in _pump once poll() reports the exit code.

    def _restart_miner(self, reason: str) -> None:
        """Planned restart by the watchdog or schedule; runs regardless of 'restart if it exits'."""
        proc = self.proc
        if not proc or proc.poll() is not None or self.planned_restart:
            return
        self.log(f"{reason} Restarting the miner.")
        self.planned_restart = True
        self._terminate(proc)

    def _cancel_restart(self) -> None:
        if self.restart_job:
            self.root.after_cancel(self.restart_job)
            self.restart_job = None

    def _on_started(self, proc: subprocess.Popen, cmd: list[str], s: dict) -> None:
        self.log(f"Started (PID {proc.pid}): {subprocess.list2cmdline(cmd)}")
        self._track(proc, time.time(), s["api_port"] if s["api_enabled"] else None)

    def _track(self, proc, started_at: float, api_port: int | None) -> None:
        """Make `proc` the miner this launcher runs, watches and stops."""
        self.proc = proc
        self.proc_started_at = started_at
        self.api_failed = False
        self.seen_hashrate = False
        self.zero_since = None
        self.pool_connected = False
        if self.proc_mode == "mining":
            self._set_state("running", "Mining")
            self.poll_port = api_port
            self.tile_vars["api"].set(f"API on port {api_port}" if api_port else "API disabled")
        else:
            self._set_state("running", "Benchmarking…")
            self.notebook.select(self.tab_log)

    def _adopt_orphan(self, procs: list[AdoptedProcess]) -> bool:
        """Take over the newest miner a crashed launcher left running. Returns True if one was adopted."""
        if self.state != "idle" or not procs:
            for p in procs:
                p.close()
            return False
        proc = procs[0]
        for p in procs[1:]:
            self.log(f"Another hoominer left running by an earlier launcher is still running (PID {p.pid}).")
            p.close()
        self._reset_stats()
        self.proc_mode = "mining"
        self.user_stopped = False
        self.planned_restart = False
        self.bench_json_path = None
        started = proc.created or time.time()
        self.log(f"Picked up the miner left running by an earlier launcher (PID {proc.pid}, running since "
                 f"{datetime.fromtimestamp(started):%Y-%m-%d %H:%M:%S}): {proc.cmdline}")
        self.log("Its console output went to that launcher, so this log shows no miner output until the "
                 "miner restarts. Statistics, intensity, stop and the watchdog work as usual.")
        self._track(proc, started, proc.api_port)
        return True

    def _on_orphans(self, procs: list[AdoptedProcess], start: bool) -> None:
        if not self._adopt_orphan(procs) and start:
            self._start_on_launch()

    def _on_exit(self, code: int) -> None:
        runtime = time.time() - self.proc_started_at
        mode = self.proc_mode
        self.proc = None
        self.poll_port = None
        self.pool_connected = False
        for i in range(3):  # keep this run's shares in the session totals
            self.base_counts[i] += self.cur_counts[i]
        self.cur_counts = [0, 0, 0]
        self.log(f"Miner exited with code {code} after {format_duration(runtime)}.")

        if self.user_stopped:
            self._set_state("idle", "Stopped")
            return
        if mode == "benchmark":
            self._set_state("idle", "Benchmark finished" if code == 0 else f"Benchmark failed (code {code})")
            self._show_benchmark_results(code)
            return
        if self.planned_restart:
            self.planned_restart = False
            self.restart_count += 1
            self._set_state("restarting", "Restarting…")
            self.restart_job = self.root.after(PLANNED_RESTART_DELAY_MS, self._auto_restart)
            return
        if self.v["auto_restart"].get() and runtime >= MIN_RUNTIME_FOR_RESTART:
            self.restart_count += 1
            self._set_state("restarting", f"Miner exited, restarting in {RESTART_DELAY_MS // 1000} s…")
            self.restart_job = self.root.after(RESTART_DELAY_MS, self._auto_restart)
            return
        self._set_state("idle", f"Miner exited (code {code})")
        self.notebook.select(self.tab_log)
        if runtime < MIN_RUNTIME_FOR_RESTART:
            messagebox.showwarning(APP_TITLE, "The miner exited right after starting. "
                                              "Check the Log tab for the reason.")

    def _auto_restart(self) -> None:
        self.restart_job = None
        if self.state == "restarting":
            self.state = "idle"
            self.log("Restarting miner…")
            self.start_process("mining", auto=True)

    # -- watchdog ----------------------------------------------------------

    def _check_watchdog(self) -> None:
        if self.state != "running" or self.proc_mode != "mining" or self.planned_restart or not self.proc:
            return
        now = time.time()
        if self.v["watchdog_enabled"].get() and self.zero_since:
            minutes = max(1, self._int("watchdog_minutes"))
            if now - self.zero_since >= minutes * 60:
                self._restart_miner(f"Watchdog: no hashrate for {minutes} min.")
                return
        no_share = self._int("no_share_minutes")
        if no_share > 0 and self.pool_connected:
            since = max(self.last_share_time or 0, self.proc_started_at)
            if now - since >= no_share * 60:
                self._restart_miner(f"Watchdog: no accepted share for {no_share} min.")
                return
        hours = self._int("restart_hours")
        if hours > 0 and now - self.proc_started_at >= hours * 3600:
            self._restart_miner(f"Scheduled restart after {hours} h.")

    # -- GPU detection -----------------------------------------------------

    def on_detect_gpus(self) -> None:
        s = self.collect_settings()
        if not s["use_opencl"] and not s["use_cuda"]:
            messagebox.showerror(APP_TITLE, "Enable OpenCL or CUDA to detect GPUs.")
            return
        self._set_state("starting", "Detecting GPUs…")
        self.start_button.configure(text="Start Mining")
        threading.Thread(target=self._detect_worker, args=(s,), daemon=True).start()

    def _detect_worker(self, s: dict) -> None:
        try:
            exe = resolve_miner_exe()
            cmd = build_command(exe, s, "list")
            result = subprocess.run(cmd, cwd=os.path.dirname(exe), capture_output=True, timeout=180,
                                    stdin=subprocess.DEVNULL, env=_child_env(), creationflags=_no_window_flags())
            output = (result.stdout + result.stderr).decode("utf-8", errors="replace")
            self.events.put(("gpus", (cmd, output)))
        except Exception as e:
            self.events.put(("gpus_failed", str(e)))

    def _on_gpus(self, cmd: list[str], output: str) -> None:
        self._set_state("idle", "Idle")
        self.log(f"Ran: {subprocess.list2cmdline(cmd)}")
        self._append_log([self._handle_miner_line(line) for line in output.splitlines()])
        gpus: dict[str, str] = {}
        for line in output.splitlines():
            m = LIST_GPUS_RE.search(line)
            if m and m.group(3) not in gpus:
                gpus[m.group(3)] = m.group(1).strip()
        self.device_names.update(gpus)
        if not gpus:
            messagebox.showinfo(APP_TITLE, "No GPUs were found. See the Log tab for the miner output.")
            return
        self._show_gpu_picker(gpus)

    def _show_gpu_picker(self, gpus: dict[str, str]) -> None:
        current = {g.strip() for g in self.v["gpu_ids"].get().split(",") if g.strip()}
        win = tk.Toplevel(self.root)
        win.title("Select GPUs")
        win.transient(self.root)
        win.resizable(False, False)
        frame = ttk.Frame(win, padding=12)
        frame.grid(row=0, column=0, sticky="nsew")
        ttk.Label(frame, text="Choose the GPUs to mine with:").grid(row=0, column=0, sticky="w", pady=(0, 6))
        checks: dict[str, tk.BooleanVar] = {}
        for i, (bus, name) in enumerate(sorted(gpus.items(), key=lambda kv: int(kv[0]))):
            var = tk.BooleanVar(value=not current or bus in current)
            checks[bus] = var
            ttk.Checkbutton(frame, text=f"{name}  (bus {bus})", variable=var).grid(row=i + 1, column=0, sticky="w")

        def apply() -> None:
            selected = [bus for bus, var in checks.items() if var.get()]
            if not selected:
                messagebox.showerror(APP_TITLE, "Select at least one GPU.", parent=win)
                return
            self.v["gpu_ids"].set("" if len(selected) == len(checks) else ",".join(selected))
            win.destroy()

        buttons = ttk.Frame(frame)
        buttons.grid(row=len(gpus) + 1, column=0, sticky="e", pady=(10, 0))
        ttk.Button(buttons, text="OK", command=apply).pack(side="left")
        ttk.Button(buttons, text="Cancel", command=win.destroy).pack(side="left", padx=(6, 0))
        win.grab_set()

    # -- pool test ---------------------------------------------------------

    def on_test_pools(self) -> None:
        self._normalize_urls()
        urls = self._stratum_urls()
        if not urls:
            messagebox.showerror(APP_TITLE, "Enter at least one stratum URL.")
            return
        self.test_button.configure(state="disabled", text="Testing…")

        def work() -> None:
            self.events.put(("pool_test", [test_pool(u) for u in urls]))
        threading.Thread(target=work, daemon=True).start()

    def _on_pool_test(self, results: list[str]) -> None:
        self.test_button.configure(state="normal" if self.state == "idle" else "disabled", text="Test")
        for r in results:
            self.log("Pool test: " + r.replace("\n    ", ": "))
        messagebox.showinfo(APP_TITLE, "Connection test (TCP connect only):\n\n" + "\n\n".join(results))

    # -- benchmark results -------------------------------------------------

    def _show_benchmark_results(self, code: int) -> None:
        path, self.bench_json_path = self.bench_json_path, None
        if not path or not os.path.exists(path):
            if code != 0:
                messagebox.showwarning(APP_TITLE, "The benchmark failed. Check the Log tab for the reason.")
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            self.log(f"Could not read benchmark results: {e}")
            return
        finally:
            try:
                os.remove(path)
            except OSError:
                pass

        win = tk.Toplevel(self.root)
        win.title("Benchmark results")
        win.transient(self.root)
        frame = ttk.Frame(win, padding=12)
        frame.grid(row=0, column=0, sticky="nsew")
        win.columnconfigure(0, weight=1)
        win.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(1, weight=1)
        failures = int(data.get("failures", 0) or 0)
        summary = (f"{data.get('algorithm', '?')}, {data.get('seconds_per_device', '?')} s per device, "
                   f"auto-tune {data.get('gpu_autotune', '?')}.  ")
        summary += "All devices passed." if failures == 0 else f"{failures} device(s) FAILED verification."
        ttk.Label(frame, text=summary, style="Ok.TLabel" if failures == 0 else "Bad.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 8))
        columns = ("device", "backend", "bus", "verified", "hashrate", "batch", "note")
        headings = ("Device", "Backend", "Bus", "Verified", "Hashrate", "Batch", "Notes")
        widths = (200, 70, 50, 90, 100, 80, 260)
        tree = ttk.Treeview(frame, columns=columns, show="headings", height=max(2, len(data.get("devices", []))))
        for col, head, width in zip(columns, headings, widths):
            tree.heading(col, text=head)
            tree.column(col, width=width, anchor="w" if col in ("device", "note", "backend") else "e",
                        stretch=col == "note")
        total = 0.0
        for d in data.get("devices", []):
            verified = d.get("verified")
            checks = d.get("checks", 0)
            vtext = "skipped" if verified is None else (f"yes ({checks})" if verified else "NO")
            rate = float(d.get("hashrate") or 0)
            total += rate
            note = d.get("error") or d.get("kernel_options") or ""
            if not d.get("error") and d.get("fast_kernel"):
                fast = (f"fast kernel: {d.get('hashes_wrong', 0)} of {d.get('hashes_compared', 0)} "
                        "hashes differ")
                note = f"{fast}; {note}" if note else fast
            bus = d.get("bus")
            batch = d.get("batch") or 0
            tree.insert("", "end", values=(d.get("name", "?"), d.get("backend", "?"),
                                           bus if isinstance(bus, int) and bus >= 0 else "–",
                                           vtext, format_hashrate(rate), batch if batch > 0 else "–", note))
        tree.grid(row=1, column=0, sticky="nsew")
        ttk.Label(frame, text=f"Total: {format_hashrate(total)}", style="Tile.TLabel").grid(
            row=2, column=0, sticky="w", pady=(8, 0))
        ttk.Button(frame, text="Close", command=win.destroy).grid(row=2, column=0, sticky="e", pady=(8, 0))

    # -- tools -------------------------------------------------------------

    def _open_logs_folder(self) -> None:
        os.makedirs(_get_log_dir(), exist_ok=True)
        _open_path(_get_log_dir())

    def _open_miner_folder(self) -> None:
        exe = local_miner_exe()
        _open_path(os.path.dirname(exe) if exe else _app_dir())

    def _clear_tune_cache(self) -> None:
        custom = self.v["gpu_tune_file"].get().strip()
        exe = local_miner_exe()
        path = custom or (os.path.join(os.path.dirname(exe), "hoominer-tune.json") if exe else "")
        if not path or not os.path.exists(path):
            messagebox.showinfo(APP_TITLE, "There is no auto-tune cache yet.")
            return
        if not messagebox.askyesno(APP_TITLE, f"Delete the auto-tune cache?\n\n{path}\n\n"
                                              "Every GPU is tuned again (1-3 minutes) on the next start."):
            return
        try:
            os.remove(path)
            self.log(f"Deleted the auto-tune cache {path}.")
        except OSError as e:
            messagebox.showerror(APP_TITLE, f"Could not delete the cache:\n\n{e}")

    # -- statistics --------------------------------------------------------

    def _poll_loop(self) -> None:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        while not self.poll_stop.is_set():
            port = self.poll_port
            if port:
                try:
                    with opener.open(f"http://127.0.0.1:{port}/gpu", timeout=1.5) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    self.events.put(("stats", (port, data)))
                except Exception as e:
                    self.events.put(("stats_error", (port, str(e))))
            self.poll_stop.wait(STATS_POLL_SECONDS)

    def _reset_stats(self) -> None:
        self.history.clear()
        self.last_share_time = None
        self.hash_sum = 0.0
        self.hash_samples = 0
        self.api_ok = False
        self.session_started = time.time()
        self.base_counts = [0, 0, 0]
        self.cur_counts = [0, 0, 0]
        self.restart_count = 0
        for var in self.tile_vars.values():
            var.set("–")
        self.tile_vars["api"].set("")
        self.tile_labels["pool"].configure(style="TLabel")
        self.summary_var.set("")
        self.tree.delete(*self.tree.get_children())
        self._draw_chart()

    def _device_label(self, index: int, busids: list, names: list) -> tuple[str, str]:
        bus = busids[index] if index < len(busids) else None
        if bus == "cpu":
            return "CPU", "–"
        name = names[index] if index < len(names) and names[index] else None
        if bus is None:
            return name or f"Device {index}", "?"
        return name or self.device_names.get(str(bus), "GPU"), str(bus)

    def _on_stats(self, data: dict) -> None:
        if self.state != "running" or self.proc_mode != "mining" or self.api_failed:
            return
        self.api_ok = True
        hashes = [float(h) for h in data.get("hash", [])]
        shares = data.get("shares", {}) or {}
        accepted = [int(x) for x in shares.get("accepted", [])]
        rejected = [int(x) for x in shares.get("rejected", [])]      # stale + pool rejected
        stale = [int(x) for x in shares.get("stale", [])]            # newer miners only
        busids = data.get("busid", [])
        names = data.get("names", [])
        pool = data.get("pool") if isinstance(data.get("pool"), dict) else None
        total = sum(hashes)
        acc_total, rej_total, stale_total = sum(accepted), sum(rejected), sum(stale)
        now = time.time()

        self.history.append((now, total, hashes))
        if total > 0:
            self.hash_sum += total
            self.hash_samples += 1
            self.seen_hashrate = True

        # Watchdog input: only count zero hashrate while the pool connection is up.
        self.pool_connected = bool(pool["connected"]) if pool else True
        if total > 0 or not self.pool_connected or not self.seen_hashrate:
            self.zero_since = None
        elif self.zero_since is None:
            self.zero_since = now

        if acc_total > self.cur_counts[0]:
            self.last_share_time = now
        self.cur_counts = [acc_total, rej_total - stale_total, stale_total]

        sess_acc = self.base_counts[0] + acc_total
        sess_rej = self.base_counts[1] + rej_total - stale_total
        sess_stale = self.base_counts[2] + stale_total
        sess_bad = sess_rej + sess_stale
        reject_pct = 100.0 * sess_bad / (sess_acc + sess_bad) if sess_acc + sess_bad else 0.0
        hours = (now - self.session_started) / 3600 if self.session_started else 0
        self.tile_vars["hashrate"].set(format_hashrate(total))
        self.tile_vars["average"].set(format_hashrate(self.hash_sum / self.hash_samples) if self.hash_samples else "–")
        self.tile_vars["accepted"].set(str(sess_acc))
        self.tile_vars["rejected"].set(f"{sess_rej} / {sess_stale}" + (f" ({reject_pct:.1f}%)" if sess_bad else ""))
        self.tile_vars["shares_h"].set(f"{sess_acc / hours:.1f}" if hours > 0.05 else "–")
        version = data.get("miner_version")
        self.tile_vars["api"].set(f"API connected, miner v{version}" if version else "API connected")

        if pool:
            self.tile_vars["difficulty"].set(format_difficulty(float(pool.get("difficulty") or 0)))
            url = pool.get("url") or "–"
            host = re.sub(r"^stratum\+\w+://", "", url)
            if pool.get("devfee"):
                state, style = "dev fee (1%)", "Warn.TLabel"
            elif pool.get("connected"):
                state, style = f"connected {format_duration(pool.get('connected_seconds', 0))}", "Ok.TLabel"
            else:
                state, style = "disconnected", "Bad.TLabel"
            count = int(pool.get("count") or 1)
            idx = int(pool.get("index", -1))
            which = f"  (pool {idx + 1} of {count})" if count > 1 and idx >= 0 else ""
            self.tile_vars["pool"].set(f"{host}{which}\n{state}")
            self.tile_labels["pool"].configure(style=style)
        else:
            self.tile_vars["pool"].set("needs a newer miner")

        restarts = f"  ·  restarts {self.restart_count}" if self.restart_count else ""
        self.summary_var.set(f"{format_hashrate(total)}  ·  A {sess_acc} / R {sess_rej} / S {sess_stale}{restarts}")

        labels = []
        self.tree.delete(*self.tree.get_children())
        for i, h in enumerate(hashes):
            name, bus = self._device_label(i, busids, names)
            labels.append(f"{i}: {name}" + (f" (bus {bus})" if bus not in ("–", "?") else ""))
            a = accepted[i] if i < len(accepted) else 0
            r = rejected[i] if i < len(rejected) else 0
            st = stale[i] if i < len(stale) else 0
            self.tree.insert("", "end", values=(
                name, bus, format_hashrate(h),
                f"{100.0 * h / total:.1f}%" if total else "–",
                a, st if stale else "–", r - st, f"{100.0 * r / (a + r):.1f}%" if a + r else "–"))
        if labels != self.device_labels:
            self.device_labels = labels
            self.series_combo.configure(values=["Total"] + labels)
            if self.series_var.get() not in ["Total"] + labels:
                self.series_var.set("Total")
        self._draw_chart()

    def _on_stats_error(self, error: str) -> None:
        if self.state != "running" or self.proc_mode != "mining" or self.api_failed:
            return
        startup = time.time() - self.proc_started_at < 30
        self.tile_vars["api"].set("API: waiting for the miner…" if startup and not self.api_ok else "API unreachable")
        self.api_error = error
        if self.seen_hashrate and self.zero_since is None:
            self.zero_since = time.time()  # an API that stops answering usually means a hung miner

    def _tick(self) -> None:
        try:
            if self.state == "running":
                self.tile_vars["uptime"].set(format_duration(time.time() - self.proc_started_at))
                if self.last_share_time:
                    self.tile_vars["last_share"].set(format_ago(time.time() - self.last_share_time))
                elif self.proc_mode == "mining":
                    self.tile_vars["last_share"].set("none yet")
                self._check_watchdog()
        finally:
            self.root.after(1000, self._tick)

    def _export_csv(self) -> None:
        if not self.history:
            messagebox.showinfo(APP_TITLE, "There is no hashrate history yet.")
            return
        path = filedialog.asksaveasfilename(
            title="Export hashrate history", defaultextension=".csv",
            initialfile=f"hoominer-hashrate-{datetime.now():%Y%m%d-%H%M%S}.csv",
            filetypes=(("CSV files", "*.csv"), ("All files", "*.*")))
        if not path:
            return
        width = max(len(hs) for _, _, hs in self.history)
        labels = self.device_labels + [f"device {i}" for i in range(len(self.device_labels), width)]
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["time", "total_hs"] + [f"{lab} hs" for lab in labels[:width]])
            for t, total, hs in self.history:
                w.writerow([datetime.fromtimestamp(t).isoformat(timespec="seconds"), round(total)] +
                           [round(h) for h in hs] + [""] * (width - len(hs)))
        self.log(f"Exported {len(self.history)} samples to {path}.")

    # -- chart -------------------------------------------------------------

    def _series(self) -> list[tuple[float, float]]:
        sel = self.series_var.get()
        window = CHART_WINDOWS.get(self.window_var.get(), 3600)
        cutoff = time.time() - window
        if sel == "Total" or sel not in self.device_labels:
            return [(t, total) for t, total, _ in self.history if t >= cutoff]
        idx = self.device_labels.index(sel)
        return [(t, hs[idx] if idx < len(hs) else 0.0) for t, _, hs in self.history if t >= cutoff]

    @staticmethod
    def _downsample(points: list[tuple[float, float]], buckets: int) -> list[tuple[float, float]]:
        """Average consecutive samples so at most `buckets` points are drawn."""
        if len(points) <= buckets or buckets < 2:
            return points
        step = len(points) / buckets
        out = []
        for b in range(buckets):
            chunk = points[int(b * step):int((b + 1) * step)] or [points[min(int(b * step), len(points) - 1)]]
            out.append((sum(t for t, _ in chunk) / len(chunk), sum(v for _, v in chunk) / len(chunk)))
        return out

    def _draw_chart(self) -> None:
        c = self.chart
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if w < 50 or h < 50:
            return
        left, right, top, bottom = 72, 16, 12, 24
        pw, ph = w - left - right, h - top - bottom
        raw = self._series()
        self.chart_points = []
        if len(raw) < 2:
            c.create_text(w / 2, h / 2, text="Waiting for statistics from the miner API…",
                          fill=self.colors["text_muted"])
            return
        points = self._downsample(raw, max(2, pw // 2))
        average = sum(v for _, v in raw) / len(raw)

        ymax = nice_ceiling(max(v for _, v in points) * 1.1)
        for i in range(5):
            y = top + ph - ph * i / 4
            c.create_line(left, y, left + pw, y, fill=self.colors["chart_grid"])
            c.create_text(left - 8, y, text=format_hashrate(ymax * i / 4), anchor="e",
                          fill=self.colors["text_muted"], font=self.font_small)

        t0, t1 = points[0][0], points[-1][0]
        span = max(t1 - t0, 1e-6)
        for frac, anchor in ((0, "nw"), (0.5, "n"), (1, "ne")):
            t = t0 + span * frac
            c.create_text(left + pw * frac, top + ph + 6, text=datetime.fromtimestamp(t).strftime("%H:%M:%S"),
                          anchor=anchor, fill=self.colors["text_muted"], font=self.font_small)

        if average > 0:
            ya = top + ph - ph * (average / ymax)
            c.create_line(left, ya, left + pw, ya, fill=self.colors["chart_reference"], dash=(4, 3))
            c.create_text(left + 4, ya - 2, text=f"avg {format_hashrate(average)}", anchor="sw",
                          fill=self.colors["text_muted"], font=self.font_small)

        coords = []
        for t, v in points:
            x = left + pw * (t - t0) / span
            y = top + ph - ph * (v / ymax)
            coords.extend((x, y))
            self.chart_points.append((x, y, t, v))
        c.create_line(*coords, fill=self.colors["chart_line"], width=2, capstyle="round", joinstyle="round")
        x, y = coords[-2], coords[-1]
        c.create_oval(x - 5, y - 5, x + 5, y + 5, fill=self.colors["chart_line"], outline=self.colors["chart_surface"], width=2)

    def _on_chart_motion(self, event) -> None:
        c = self.chart
        c.delete("hover")
        if not self.chart_points:
            return
        x, y, t, v = min(self.chart_points, key=lambda p: abs(p[0] - event.x))
        c.create_line(x, 12, x, c.winfo_height() - 24, fill=self.colors["chart_reference"], dash=(2, 2), tags="hover")
        c.create_oval(x - 5, y - 5, x + 5, y + 5, fill=self.colors["chart_line"], outline=self.colors["chart_surface"], width=2, tags="hover")
        label = f"{datetime.fromtimestamp(t):%H:%M:%S}   {format_hashrate(v)}"
        text = c.create_text(0, 0, text=label, anchor="nw", fill=self.colors["text"], tags="hover")
        x1, y1, x2, y2 = c.bbox(text)
        tw, th = x2 - x1, y2 - y1
        tx = x + 12 if x + 12 + tw + 12 < c.winfo_width() else x - 12 - tw
        ty = max(4, min(y - th - 12, c.winfo_height() - th - 8))
        c.coords(text, tx, ty)
        bg = c.create_rectangle(tx - 6, ty - 4, tx + tw + 6, ty + th + 4, fill=self.colors["chart_surface"],
                                outline=self.colors["hover_border"], tags="hover")
        c.tag_raise(text, bg)

    # -- event pump --------------------------------------------------------

    def _pump(self) -> None:
        lines: list[tuple[str, str | None]] = []
        try:
            self._drain_events(lines)
        except Exception as e:  # never let one bad event stop the pump
            self.log(f"Internal error: {e!r}")
        finally:
            self.root.after(150, self._pump)

    def _drain_events(self, lines: list) -> None:
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "line":
                    lines.append(self._handle_miner_line(payload))
                    continue
                if lines:
                    self._append_log(lines)
                    lines = []
                if kind == "started":
                    self._on_started(*payload)
                elif kind == "start_failed":
                    self._set_state("idle", "Idle")
                    self.log(f"Failed to start miner: {payload}")
                    messagebox.showerror(APP_TITLE, f"Failed to download or run hoominer:\n\n{payload}")
                elif kind == "stats" and payload[0] == self.poll_port:
                    self._on_stats(payload[1])
                elif kind == "stats_error" and payload[0] == self.poll_port:
                    self._on_stats_error(payload[1])
                elif kind == "gpus":
                    self._on_gpus(*payload)
                elif kind == "gpus_failed":
                    self._set_state("idle", "Idle")
                    messagebox.showerror(APP_TITLE, f"GPU detection failed:\n\n{payload}")
                elif kind == "pool_test":
                    self._on_pool_test(payload)
                elif kind == "intensity":
                    self._on_intensity_result(*payload)
                elif kind == "theme":
                    self._apply_theme(*payload)
                elif kind == "orphans":
                    self._on_orphans(*payload)
        except queue.Empty:
            pass
        if lines:
            self._append_log(lines)

        if self.proc is not None:
            code = self.proc.poll()
            if code is not None:
                self._on_exit(code)

    def _on_close(self) -> None:
        if self.proc and self.proc.poll() is None:
            if not messagebox.askokcancel(APP_TITLE, "The miner is still running. Stop it and exit?"):
                return
            self.stop_process()
        self.closing = True
        self._cancel_restart()
        self._save_settings()
        self._close_log_file()
        self.poll_stop.set()
        self.root.destroy()


def parse_launcher_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"{APP_TITLE} launcher")
    parser.add_argument("--start", action="store_true", help="start mining right away")
    parser.add_argument("--minimized", action="store_true", help="start with the window minimized")
    parser.add_argument("--profile", default="", help="load this saved profile")
    args, _unknown = parser.parse_known_args(argv)
    return args


def main() -> None:
    args = parse_launcher_args(sys.argv[1:])
    root = tk.Tk()
    MinerGUI(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
