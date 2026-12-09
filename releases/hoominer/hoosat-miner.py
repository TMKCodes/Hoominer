"""Hoosat Miner launcher - a Tkinter front end for hoominer.

* Exposes every hoominer command line option (see src/config.c).
* Captures the miner's console output into a Log tab.
* Polls the miner HTTP API (GET http://127.0.0.1:<api-port>/gpu) for live statistics.
"""

import collections
import hashlib
import json
import os
import queue
import re
import shlex
import socket
import subprocess
import sys
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
import urllib.request
import zipfile
from datetime import datetime
from tkinter import filedialog, messagebox, ttk


HOOMINER_VERSION = "0.4.1"
DOWNLOAD_URL = f"https://github.com/Hoosat-Oy/hoominer/releases/download/{HOOMINER_VERSION}/hoominer-{HOOMINER_VERSION}-windows.zip"

APP_TITLE = "Hoosat Miner"
STATS_POLL_SECONDS = 2.0
HISTORY_POINTS = 1800            # 1 hour of samples at 2 s
LOG_MAX_LINES = 5000
RESTART_DELAY_MS = 5000
MIN_RUNTIME_FOR_RESTART = 15     # seconds; quicker exits are treated as config errors

# Matches what src/config.c accepts (prefixes are case sensitive there).
STRATUM_RE = re.compile(r"^stratum\+(tcp|ssl|tls)://[^\s:/]+:(\d{1,5})(/\S*)?$")
LIST_GPUS_RE = re.compile(r"\|\s*(.+?)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|")
OPENCL_NAME_RE = re.compile(r"kernel for (.+?) \(PCI-BUS-ID: (\d+)\)")
ERROR_LINE_RE = re.compile(r"error|fail|invalid|disabling", re.IGNORECASE)

# Miner defaults (src/config.c parse_args); flags equal to the default are not passed.
DEFAULT_SETTINGS = {
    "algorithm": "hoohash",
    "stratum_urls": [],
    "user": "",
    "password": "x",
    "use_cpu": True,
    "use_gpu": True,
    "use_opencl": True,
    "use_cuda": True,
    "cpu_threads": 0,
    "gpu_ids": "",
    "opencl_o": 2,
    "gpu_work_multiplier": 1,
    "gpu_batch_ms": 50,
    "opencl_reset_interval": 0,
    "disable_opencl_cache": False,
    "opencl_build_options": "",
    "api_enabled": True,
    "api_port": 8042,
    "debug": False,
    "extra_args": "",
    "auto_restart": True,
    "benchmark_seconds": 20,
}

# Chart styling: single series, light surface.
CHART_SURFACE = "#ffffff"
CHART_LINE = "#257de0"
CHART_GRID = "#ebebeb"
CHART_TEXT = "#191919"
CHART_TEXT_MUTED = "#666666"
LOG_ERROR_COLOR = "#c62828"
LOG_GUI_COLOR = "#1757ac"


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
    urllib.request.urlretrieve(download_url, zip_path)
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


def resolve_miner_exe() -> str:
    """Prefer a locally built hoominer.exe next to this launcher (e.g. copied there by
    windows-clean-build.bat); only fall back to the downloaded release otherwise."""
    local_exe = os.path.join(_app_dir(), "hoominer.exe")
    if os.path.isfile(local_exe):
        return local_exe
    cache_dir = _get_cache_dir()
    zip_path = os.path.join(cache_dir, f"hoominer-{HOOMINER_VERSION}-windows.zip")
    extract_dir = os.path.join(cache_dir, "extracted")
    _download_if_needed(DOWNLOAD_URL, zip_path)
    _extract_if_needed(zip_path, extract_dir)
    return _find_exe(extract_dir, "hoominer.exe")


# ---------------------------------------------------------------------------
# Command building and formatting helpers
# ---------------------------------------------------------------------------

def build_command(miner_exe: str, s: dict, mode: str = "mining") -> list[str]:
    """mode: 'mining', 'benchmark' or 'list'."""
    cmd = [miner_exe, "--algorithm", s["algorithm"]]

    if mode == "mining":
        cmd.append("--stratum")
        cmd.extend(s["stratum_urls"])
        cmd.extend(["--user", s["user"], "--password", s["password"] or "x"])

    if mode != "list":
        if not s["use_cpu"]:
            cmd.append("--disable-cpu")
        elif s["cpu_threads"] > 0:
            cmd.extend(["--cpu-threads", str(s["cpu_threads"])])

    if not s["use_gpu"] and mode != "list":
        cmd.append("--disable-gpu")
    else:
        if not s["use_opencl"]:
            cmd.append("--disable-opencl")
        if not s["use_cuda"]:
            cmd.append("--disable-cuda")
        if s["gpu_ids"] and mode != "list":
            cmd.extend(["--gpu-ids", s["gpu_ids"]])
        if s["opencl_o"] != DEFAULT_SETTINGS["opencl_o"]:
            cmd.extend(["--opencl-o", str(s["opencl_o"])])
        if s["gpu_work_multiplier"] != DEFAULT_SETTINGS["gpu_work_multiplier"]:
            cmd.extend(["--gpu-work-multiplier", str(s["gpu_work_multiplier"])])
        if s["gpu_batch_ms"] != DEFAULT_SETTINGS["gpu_batch_ms"]:
            cmd.extend(["--gpu-batch-ms", str(s["gpu_batch_ms"])])
        if s["opencl_reset_interval"] > 0:
            cmd.extend(["--opencl-reset-interval", str(s["opencl_reset_interval"])])
        if s["disable_opencl_cache"]:
            cmd.append("--disable-opencl-cache")
        if s["opencl_build_options"]:
            cmd.extend(["--opencl-build-options", s["opencl_build_options"]])

    if mode == "list":
        cmd.extend(["--list-gpus", "--api-disabled"])
    elif not s["api_enabled"]:
        cmd.append("--api-disabled")
    elif s["api_port"] != DEFAULT_SETTINGS["api_port"]:
        cmd.extend(["--api-port", str(s["api_port"])])

    if s["debug"]:
        cmd.append("--debug")
    if mode == "benchmark":
        cmd.extend(["--benchmark", str(max(1, s["benchmark_seconds"]))])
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


def list_miner_processes() -> list[tuple[int, str]]:
    """Running hoominer processes as (pid, executable path). Windows only."""
    if os.name != "nt":
        return []
    ps = ("Get-CimInstance Win32_Process -Filter \"Name='hoominer.exe'\" | "
          "ForEach-Object { \"$($_.ProcessId)|$($_.ExecutablePath)\" }")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True,
                             timeout=15, creationflags=_no_window_flags()).stdout.decode(errors="replace")
    except Exception:
        return []
    procs = []
    for line in out.splitlines():
        pid, _, path = line.strip().partition("|")
        if pid.isdigit():
            procs.append((int(pid), path))
    return procs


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


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------

class MinerGUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.events: queue.Queue = queue.Queue()

        self.proc: subprocess.Popen | None = None
        self.proc_mode = ""              # 'mining' | 'benchmark'
        self.proc_started_at = 0.0
        self.state = "idle"              # idle | starting | running | restarting
        self.user_stopped = False
        self.restart_job: str | None = None

        self.poll_port: int | None = None
        self.poll_stop = threading.Event()
        self.api_ok = False
        self.api_error = ""
        self.api_failed = False

        self.history: collections.deque = collections.deque(maxlen=HISTORY_POINTS)
        self.device_labels: list[str] = []
        self.device_names: dict[str, str] = {}     # bus id -> device name
        self.last_accepted_total = 0
        self.last_share_time: float | None = None
        self.hash_sum = 0.0
        self.hash_samples = 0
        self.chart_points: list[tuple[float, float, float, float]] = []
        self.loading = False
        self.closing = False

        self.inputs: list[tk.Widget] = []
        self.readonly_combos: list[ttk.Combobox] = []

        self._build_vars()
        self._build_ui()
        self._load_settings()
        self._update_preview()

        threading.Thread(target=self._poll_loop, daemon=True).start()
        self.root.after(150, self._pump)
        self.root.after(1000, self._tick)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # -- variables ---------------------------------------------------------

    def _build_vars(self) -> None:
        d = DEFAULT_SETTINGS
        self.v = {
            "algorithm": tk.StringVar(value=d["algorithm"]),
            "user": tk.StringVar(value=d["user"]),
            "password": tk.StringVar(value=d["password"]),
            "use_cpu": tk.BooleanVar(value=d["use_cpu"]),
            "use_gpu": tk.BooleanVar(value=d["use_gpu"]),
            "use_opencl": tk.BooleanVar(value=d["use_opencl"]),
            "use_cuda": tk.BooleanVar(value=d["use_cuda"]),
            "cpu_threads": tk.StringVar(value=str(d["cpu_threads"])),
            "gpu_ids": tk.StringVar(value=d["gpu_ids"]),
            "opencl_o": tk.StringVar(value=str(d["opencl_o"])),
            "gpu_work_multiplier": tk.StringVar(value=str(d["gpu_work_multiplier"])),
            "gpu_batch_ms": tk.StringVar(value=str(d["gpu_batch_ms"])),
            "opencl_reset_interval": tk.StringVar(value=str(d["opencl_reset_interval"])),
            "disable_opencl_cache": tk.BooleanVar(value=d["disable_opencl_cache"]),
            "opencl_build_options": tk.StringVar(value=d["opencl_build_options"]),
            "api_enabled": tk.BooleanVar(value=d["api_enabled"]),
            "api_port": tk.StringVar(value=str(d["api_port"])),
            "debug": tk.BooleanVar(value=d["debug"]),
            "extra_args": tk.StringVar(value=d["extra_args"]),
            "auto_restart": tk.BooleanVar(value=d["auto_restart"]),
            "benchmark_seconds": tk.StringVar(value=str(d["benchmark_seconds"])),
        }
        for name, var in self.v.items():
            var.trace_add("write", lambda *_a, n=name: self._on_var_change(n))

        self.status_var = tk.StringVar(value="Idle")
        self.summary_var = tk.StringVar(value="")
        self.preview_var = tk.StringVar()
        self.autoscroll_var = tk.BooleanVar(value=True)
        self.series_var = tk.StringVar(value="Total")
        self.tile_vars = {k: tk.StringVar(value="–") for k in
                          ("hashrate", "average", "accepted", "rejected", "uptime", "last_share", "api")}

    def _int(self, name: str) -> int:
        try:
            return int(str(self.v[name].get()).strip() or 0)
        except (ValueError, tk.TclError):
            return DEFAULT_SETTINGS[name]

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
        return s

    # -- layout ------------------------------------------------------------

    def _build_ui(self) -> None:
        root = self.root
        root.title(f"{APP_TITLE} {HOOMINER_VERSION}")
        root.minsize(780, 640)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)

        style = ttk.Style()
        try:
            style.theme_use("vista")
        except tk.TclError:
            pass
        base = tkfont.nametofont("TkDefaultFont")
        self.font_tile = base.copy()
        self.font_tile.configure(size=max(13, base.cget("size") + 6), weight="bold")
        self.font_small = base.copy()
        self.font_small.configure(size=max(7, base.cget("size") - 1))
        style.configure("Hint.TLabel", foreground=CHART_TEXT_MUTED, font=self.font_small)
        style.configure("Tile.TLabel", font=self.font_tile)
        style.configure("TileCaption.TLabel", foreground=CHART_TEXT_MUTED)

        main = ttk.Frame(root, padding=10)
        main.grid(row=0, column=0, sticky="nsew")
        main.columnconfigure(0, weight=1)
        main.rowconfigure(0, weight=1)

        self.notebook = ttk.Notebook(main)
        self.notebook.grid(row=0, column=0, sticky="nsew")

        self.tab_pool = ttk.Frame(self.notebook, padding=10)
        self.tab_adv = ttk.Frame(self.notebook, padding=10)
        self.tab_stats = ttk.Frame(self.notebook, padding=10)
        self.tab_log = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(self.tab_pool, text="Pool & Devices")
        self.notebook.add(self.tab_adv, text="Advanced")
        self.notebook.add(self.tab_stats, text="Statistics")
        self.notebook.add(self.tab_log, text="Log")

        self._build_pool_tab()
        self._build_advanced_tab()
        self._build_stats_tab()
        self._build_log_tab()

        footer = ttk.Frame(main)
        footer.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        footer.columnconfigure(1, weight=1)
        ttk.Label(footer, textvariable=self.status_var, width=34).grid(row=0, column=0, sticky="w")
        ttk.Label(footer, textvariable=self.summary_var).grid(row=0, column=1, sticky="w", padx=(8, 8))
        self.progress = ttk.Progressbar(footer, mode="indeterminate", length=120)
        self.progress.grid(row=0, column=2, sticky="e", padx=(0, 10))
        self.progress.grid_remove()
        self.start_button = ttk.Button(footer, text="Start Mining", command=self.on_start_stop, width=16)
        self.start_button.grid(row=0, column=3, sticky="e")

    def _reg(self, widget: tk.Widget, readonly_combo: bool = False) -> tk.Widget:
        """Register an input so it gets disabled while the miner runs."""
        self.inputs.append(widget)
        if readonly_combo:
            self.readonly_combos.append(widget)
        return widget

    def _build_pool_tab(self) -> None:
        tab = self.tab_pool
        tab.columnconfigure(0, weight=1)

        conn = ttk.LabelFrame(tab, text="Connection", padding=10)
        conn.grid(row=0, column=0, sticky="ew")
        conn.columnconfigure(1, weight=1)

        ttk.Label(conn, text="Stratum URL(s)").grid(row=0, column=0, sticky="nw", padx=(0, 10))
        self.stratum_text = self._reg(tk.Text(conn, height=3, width=60, wrap="none", undo=True,
                                              font=tkfont.nametofont("TkDefaultFont")))
        self.stratum_text.grid(row=0, column=1, sticky="ew")
        self.stratum_text.bind("<<Modified>>", self._on_stratum_modified)
        ttk.Label(conn, text="One per line; the first is primary, the rest are failover pools. "
                             "Use stratum+tcp:// or stratum+ssl:// with host:port.",
                  style="Hint.TLabel").grid(row=1, column=1, sticky="w", pady=(2, 8))

        ttk.Label(conn, text="Wallet / user").grid(row=2, column=0, sticky="w", padx=(0, 10))
        self._reg(ttk.Entry(conn, textvariable=self.v["user"])).grid(row=2, column=1, sticky="ew")
        ttk.Label(conn, text="Hoosat deposit address, optionally followed by .workername if your pool supports it.",
                  style="Hint.TLabel").grid(row=3, column=1, sticky="w", pady=(2, 8))

        ttk.Label(conn, text="Password").grid(row=4, column=0, sticky="w", padx=(0, 10))
        self._reg(ttk.Entry(conn, textvariable=self.v["password"], width=24)).grid(row=4, column=1, sticky="w")
        ttk.Label(conn, text="Usually \"x\"; some pools read extra parameters from it.",
                  style="Hint.TLabel").grid(row=5, column=1, sticky="w", pady=(2, 0))

        algo = ttk.LabelFrame(tab, text="Algorithm", padding=10)
        algo.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        self._reg(ttk.Radiobutton(algo, text="Hoohash (Hoosat)", variable=self.v["algorithm"],
                                  value="hoohash")).grid(row=0, column=0, sticky="w", padx=(0, 20))
        self._reg(ttk.Radiobutton(algo, text="Pepepow (OpenCL and CPU only)", variable=self.v["algorithm"],
                                  value="pepepow")).grid(row=0, column=1, sticky="w")

        dev = ttk.LabelFrame(tab, text="Devices", padding=10)
        dev.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        dev.columnconfigure(3, weight=1)
        self._reg(ttk.Checkbutton(dev, text="Mine with CPU", variable=self.v["use_cpu"])).grid(
            row=0, column=0, sticky="w")
        ttk.Label(dev, text="Threads").grid(row=0, column=1, sticky="e", padx=(20, 4))
        self.cpu_threads_spin = self._reg(ttk.Spinbox(dev, from_=0, to=1024, width=6,
                                                      textvariable=self.v["cpu_threads"]))
        self.cpu_threads_spin.grid(row=0, column=2, sticky="w")
        ttk.Label(dev, text="0 = automatic", style="Hint.TLabel").grid(row=0, column=3, sticky="w", padx=(6, 0))

        self._reg(ttk.Checkbutton(dev, text="Mine with GPU", variable=self.v["use_gpu"])).grid(
            row=1, column=0, sticky="w", pady=(8, 0))
        self.opencl_check = self._reg(ttk.Checkbutton(dev, text="OpenCL (AMD / Intel / NVIDIA)",
                                                      variable=self.v["use_opencl"]))
        self.opencl_check.grid(row=2, column=0, columnspan=4, sticky="w", padx=(20, 0))
        self.cuda_check = self._reg(ttk.Checkbutton(dev, text="CUDA (NVIDIA, Hoohash only)",
                                                    variable=self.v["use_cuda"]))
        self.cuda_check.grid(row=3, column=0, columnspan=4, sticky="w", padx=(20, 0))

        ids = ttk.Frame(dev)
        ids.grid(row=4, column=0, columnspan=4, sticky="ew", padx=(20, 0), pady=(6, 0))
        ids.columnconfigure(1, weight=1)
        ttk.Label(ids, text="GPU bus IDs").grid(row=0, column=0, sticky="w", padx=(0, 6))
        self.gpu_ids_entry = self._reg(ttk.Entry(ids, textvariable=self.v["gpu_ids"]))
        self.gpu_ids_entry.grid(row=0, column=1, sticky="ew")
        self.detect_button = self._reg(ttk.Button(ids, text="Detect GPUs…", command=self.on_detect_gpus))
        self.detect_button.grid(row=0, column=2, sticky="e", padx=(6, 0))
        ttk.Label(ids, text="Comma separated, e.g. 1,3. Leave empty to use all GPUs.",
                  style="Hint.TLabel").grid(row=1, column=1, sticky="w", pady=(2, 0))

    def _build_advanced_tab(self) -> None:
        tab = self.tab_adv
        tab.columnconfigure(0, weight=1, uniform="adv")
        tab.columnconfigure(1, weight=1, uniform="adv")

        def spin_row(parent, row, label, var, lo, hi, hint):
            ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=2)
            self._reg(ttk.Spinbox(parent, from_=lo, to=hi, width=8, textvariable=self.v[var])).grid(
                row=row, column=1, sticky="w", padx=(6, 6), pady=2)
            ttk.Label(parent, text=hint, style="Hint.TLabel").grid(row=row, column=2, sticky="w", pady=2)

        gpu = ttk.LabelFrame(tab, text="GPU tuning", padding=10)
        gpu.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        spin_row(gpu, 0, "Batch target (ms)", "gpu_batch_ms", 0, 10000, "default 50, 0 = off")
        spin_row(gpu, 1, "Work multiplier", "gpu_work_multiplier", 1, 1024, "initial batch size, default 1")

        ocl = ttk.LabelFrame(tab, text="OpenCL", padding=10)
        ocl.grid(row=0, column=1, sticky="nsew", padx=(5, 0))
        ocl.columnconfigure(2, weight=1)
        ttk.Label(ocl, text="Optimization (-O)").grid(row=0, column=0, sticky="w", pady=2)
        self._reg(ttk.Combobox(ocl, values=("0", "1", "2", "3"), width=6, state="readonly",
                               textvariable=self.v["opencl_o"]), readonly_combo=True).grid(
            row=0, column=1, sticky="w", padx=(6, 6), pady=2)
        ttk.Label(ocl, text="default 2", style="Hint.TLabel").grid(row=0, column=2, sticky="w")
        spin_row(ocl, 1, "Reset interval (s)", "opencl_reset_interval", 0, 864000, "0 = never")
        self._reg(ttk.Checkbutton(ocl, text="Disable driver kernel cache",
                                  variable=self.v["disable_opencl_cache"])).grid(
            row=2, column=0, columnspan=3, sticky="w", pady=(4, 2))
        ttk.Label(ocl, text="Build options").grid(row=3, column=0, sticky="w", pady=2)
        self._reg(ttk.Entry(ocl, textvariable=self.v["opencl_build_options"])).grid(
            row=3, column=1, columnspan=2, sticky="ew", padx=(6, 0), pady=2)

        api = ttk.LabelFrame(tab, text="API (used for statistics)", padding=10)
        api.grid(row=1, column=0, sticky="nsew", padx=(0, 5), pady=(10, 0))
        self._reg(ttk.Checkbutton(api, text="Enable API", variable=self.v["api_enabled"])).grid(
            row=0, column=0, columnspan=3, sticky="w")
        spin_row(api, 1, "Port", "api_port", 1, 65535, "default 8042")
        ttk.Label(api, text="Without the API the Statistics tab stays empty.",
                  style="Hint.TLabel").grid(row=2, column=0, columnspan=3, sticky="w", pady=(4, 0))

        misc = ttk.LabelFrame(tab, text="Behaviour", padding=10)
        misc.grid(row=1, column=1, sticky="nsew", padx=(5, 0), pady=(10, 0))
        misc.columnconfigure(1, weight=1)
        self._reg(ttk.Checkbutton(misc, text="Debug output (--debug)", variable=self.v["debug"])).grid(
            row=0, column=0, columnspan=2, sticky="w")
        self._reg(ttk.Checkbutton(misc, text="Restart miner automatically if it exits",
                                  variable=self.v["auto_restart"])).grid(row=1, column=0, columnspan=2, sticky="w")
        ttk.Label(misc, text="Extra arguments").grid(row=2, column=0, sticky="w", pady=(6, 0))
        self._reg(ttk.Entry(misc, textvariable=self.v["extra_args"])).grid(
            row=2, column=1, sticky="ew", padx=(6, 0), pady=(6, 0))

        bench = ttk.LabelFrame(tab, text="Benchmark (offline, Hoohash only)", padding=10)
        bench.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        bench.columnconfigure(3, weight=1)
        ttk.Label(bench, text="Seconds per device").grid(row=0, column=0, sticky="w")
        self._reg(ttk.Spinbox(bench, from_=1, to=3600, width=8, textvariable=self.v["benchmark_seconds"])).grid(
            row=0, column=1, sticky="w", padx=(6, 12))
        self.bench_button = self._reg(ttk.Button(bench, text="Run Benchmark", command=self.on_benchmark))
        self.bench_button.grid(row=0, column=2, sticky="w")
        ttk.Label(bench, text="Checks each GPU against the CPU reference and measures hashrate. "
                              "Results appear in the Log tab.",
                  style="Hint.TLabel").grid(row=1, column=0, columnspan=4, sticky="w", pady=(4, 0))

        prev = ttk.LabelFrame(tab, text="Command line", padding=10)
        prev.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        prev.columnconfigure(0, weight=1)
        ttk.Entry(prev, textvariable=self.preview_var, state="readonly").grid(row=0, column=0, sticky="ew")
        ttk.Button(prev, text="Copy", command=self._copy_preview).grid(row=0, column=1, padx=(6, 0))
        self._reg(ttk.Button(prev, text="Reset to defaults", command=self._reset_defaults)).grid(
            row=0, column=2, padx=(6, 0))

    def _build_stats_tab(self) -> None:
        tab = self.tab_stats
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(1, weight=3)
        tab.rowconfigure(2, weight=2)

        tiles = ttk.Frame(tab)
        tiles.grid(row=0, column=0, sticky="ew")
        captions = (("hashrate", "Hashrate"), ("average", "Average"), ("accepted", "Accepted"),
                    ("rejected", "Rejected"), ("uptime", "Uptime"), ("last_share", "Last share"),
                    ("api", "API"))
        for i, (key, caption) in enumerate(captions):
            tiles.columnconfigure(i, weight=1)
            cell = ttk.Frame(tiles, padding=(4, 0))
            cell.grid(row=0, column=i, sticky="w")
            ttk.Label(cell, text=caption, style="TileCaption.TLabel").grid(row=0, column=0, sticky="w")
            style = "Tile.TLabel" if key != "api" else "TLabel"
            ttk.Label(cell, textvariable=self.tile_vars[key], style=style).grid(row=1, column=0, sticky="w")

        chart_frame = ttk.LabelFrame(tab, text="Hashrate history", padding=6)
        chart_frame.grid(row=1, column=0, sticky="nsew", pady=(10, 0))
        chart_frame.columnconfigure(0, weight=1)
        chart_frame.rowconfigure(1, weight=1)
        bar = ttk.Frame(chart_frame)
        bar.grid(row=0, column=0, sticky="ew")
        ttk.Label(bar, text="Series").pack(side="left")
        self.series_combo = ttk.Combobox(bar, textvariable=self.series_var, values=("Total",),
                                         state="readonly", width=32)
        self.series_combo.pack(side="left", padx=(6, 0))
        self.series_combo.bind("<<ComboboxSelected>>", lambda _e: self._draw_chart())
        ttk.Label(bar, text="Last hour, sampled every 2 s from the miner API", style="Hint.TLabel").pack(
            side="right")
        self.chart = tk.Canvas(chart_frame, background=CHART_SURFACE, highlightthickness=0, height=200)
        self.chart.grid(row=1, column=0, sticky="nsew", pady=(6, 0))
        self.chart.bind("<Configure>", lambda _e: self._draw_chart())
        self.chart.bind("<Motion>", self._on_chart_motion)
        self.chart.bind("<Leave>", lambda _e: self.chart.delete("hover"))

        table_frame = ttk.LabelFrame(tab, text="Devices", padding=6)
        table_frame.grid(row=2, column=0, sticky="nsew", pady=(10, 0))
        table_frame.columnconfigure(0, weight=1)
        table_frame.rowconfigure(0, weight=1)
        columns = ("device", "bus", "hashrate", "share", "accepted", "rejected", "rej_pct")
        headings = ("Device", "Bus ID", "Hashrate", "% of total", "Accepted", "Rejected", "Reject %")
        widths = (240, 60, 110, 80, 80, 80, 70)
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
        tab.rowconfigure(0, weight=1)
        mono = tkfont.nametofont("TkFixedFont")
        self.log_text = tk.Text(tab, wrap="none", state="disabled", font=mono, background="#fbfbfb")
        self.log_text.grid(row=0, column=0, sticky="nsew")
        self.log_text.tag_configure("error", foreground=LOG_ERROR_COLOR)
        self.log_text.tag_configure("gui", foreground=LOG_GUI_COLOR)
        ys = ttk.Scrollbar(tab, orient="vertical", command=self.log_text.yview)
        ys.grid(row=0, column=1, sticky="ns")
        xs = ttk.Scrollbar(tab, orient="horizontal", command=self.log_text.xview)
        xs.grid(row=1, column=0, sticky="ew")
        self.log_text.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        bar = ttk.Frame(tab)
        bar.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        ttk.Checkbutton(bar, text="Auto-scroll", variable=self.autoscroll_var).pack(side="left")
        ttk.Button(bar, text="Save log…", command=self._save_log).pack(side="right")
        ttk.Button(bar, text="Clear", command=self._clear_log).pack(side="right", padx=(0, 6))

    # -- settings persistence ---------------------------------------------

    def _apply_settings(self, s: dict) -> None:
        self.loading = True
        try:
            for name, default in DEFAULT_SETTINGS.items():
                value = s.get(name, default)
                if name == "stratum_urls":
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
        if not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except Exception as e:
            self.log(f"Could not read settings: {e}")
            return

        s = dict(DEFAULT_SETTINGS)
        s.update({k: v for k, v in raw.items() if k in DEFAULT_SETTINGS})
        # Migrate settings written by the previous launcher version.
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
        self._apply_settings(s)

    def _save_settings(self) -> None:
        try:
            with open(_get_settings_file(), "w", encoding="utf-8") as f:
                json.dump(self.collect_settings(), f, indent=2)
        except Exception as e:
            self.log(f"Could not save settings: {e}")

    def _reset_defaults(self) -> None:
        if not messagebox.askyesno(APP_TITLE, "Reset all advanced options to the miner defaults?\n\n"
                                              "Pool, wallet and device selection are kept."):
            return
        s = self.collect_settings()
        keep = {"stratum_urls", "user", "password", "algorithm", "use_cpu", "use_gpu", "use_opencl",
                "use_cuda", "cpu_threads", "gpu_ids"}
        s.update({k: v for k, v in DEFAULT_SETTINGS.items() if k not in keep})
        self._apply_settings(s)

    # -- reactive UI -------------------------------------------------------

    def _on_var_change(self, name: str) -> None:
        if self.loading:
            return
        if name == "algorithm" and self.v["algorithm"].get() == "pepepow":
            self.v["use_cuda"].set(False)  # pepepow has no CUDA kernel
        if name in ("use_cpu", "use_gpu", "use_opencl", "use_cuda", "algorithm"):
            self._update_dependent_states()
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
        if self.v["algorithm"].get() == "pepepow":
            self.cuda_check.configure(state="disabled")
        self.cpu_threads_spin.configure(state="normal" if self.v["use_cpu"].get() else "disabled")

    def _update_preview(self) -> None:
        try:
            cmd = build_command("hoominer.exe", self.collect_settings())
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

    def _clear_log(self) -> None:
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def _save_log(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Save miner log", defaultextension=".txt",
            initialfile=f"hoominer-{datetime.now():%Y%m%d-%H%M%S}.log",
            filetypes=(("Log files", "*.log *.txt"), ("All files", "*.*")))
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.log_text.get("1.0", "end-1c"))

    def _handle_miner_line(self, line: str) -> tuple[str, str | None]:
        m = OPENCL_NAME_RE.search(line)
        if m:
            self.device_names[m.group(2)] = m.group(1).strip()
        if "Failed to start API" in line and self.proc is not None and self.proc_mode == "mining":
            # Our miner has no API; whatever answers on the port belongs to another process.
            self.api_failed = True
            self.poll_port = None
            self.tile_vars["api"].set("Failed to start\n(port in use?)")
        return line, ("error" if ERROR_LINE_RE.search(line) else None)

    # -- process management ------------------------------------------------

    def _validate(self, s: dict, mode: str) -> bool:
        if mode == "mining":
            if not s["stratum_urls"]:
                messagebox.showerror(APP_TITLE, "Enter at least one stratum URL.")
                return False
            bad = [u for u in s["stratum_urls"] if not STRATUM_RE.match(u) or not 1 <= int(STRATUM_RE.match(u).group(2)) <= 65535]
            if bad:
                messagebox.showerror(APP_TITLE, "Invalid stratum URL(s):\n\n" + "\n".join(bad) +
                                     "\n\nExpected stratum+tcp://host:port (or stratum+ssl:// / stratum+tls://).")
                return False
            if not s["user"]:
                messagebox.showerror(APP_TITLE, "Enter your wallet address / pool user.")
                return False
        if not s["use_cpu"] and not (s["use_gpu"] and (s["use_opencl"] or s["use_cuda"])):
            messagebox.showerror(APP_TITLE, "All devices are disabled. Enable CPU or at least one GPU backend.")
            return False
        if s["gpu_ids"] and not re.fullmatch(r"\d+(\s*,\s*\d+)*", s["gpu_ids"]):
            messagebox.showerror(APP_TITLE, "GPU bus IDs must be numbers separated by commas, e.g. 1,3.")
            return False
        try:
            build_command("hoominer.exe", s, mode)
        except ValueError as e:
            messagebox.showerror(APP_TITLE, f"Could not parse extra arguments: {e}")
            return False
        if mode == "benchmark" and s["algorithm"] != "hoohash":
            if not messagebox.askyesno(APP_TITLE, "The benchmark only supports Hoohash. Run it anyway?"):
                return False
        return True

    def on_start_stop(self) -> None:
        if self.state == "idle":
            self.start_process("mining")
        elif self.state == "restarting":
            self._cancel_restart()
            self._set_state("idle", "Stopped")
        else:
            self.stop_process()

    def on_benchmark(self) -> None:
        if self.state == "idle":
            self.start_process("benchmark")

    def start_process(self, mode: str, auto: bool = False) -> None:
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
        self.proc_mode = mode
        self.user_stopped = False
        self._set_state("starting", "Downloading / starting…")
        threading.Thread(target=self._start_worker, args=(s, mode), daemon=True).start()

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

    def _start_worker(self, s: dict, mode: str) -> None:
        try:
            exe = resolve_miner_exe()
            cmd = build_command(exe, s, mode)
            proc = subprocess.Popen(
                cmd, cwd=os.path.dirname(exe), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, creationflags=_no_window_flags())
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

    def stop_process(self) -> None:
        self.user_stopped = True
        self._cancel_restart()
        proc = self.proc
        if proc and proc.poll() is None:
            self.log("Stopping miner…")
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        # Exit handling continues in _pump once poll() reports the exit code.

    def _cancel_restart(self) -> None:
        if self.restart_job:
            self.root.after_cancel(self.restart_job)
            self.restart_job = None

    def _on_started(self, proc: subprocess.Popen, cmd: list[str], s: dict) -> None:
        self.proc = proc
        self.proc_started_at = time.time()
        self.api_failed = False
        self.log(f"Started (PID {proc.pid}): {subprocess.list2cmdline(cmd)}")
        if self.proc_mode == "mining":
            self._set_state("running", "Mining")
            self.poll_port = s["api_port"] if s["api_enabled"] else None
            if s["api_enabled"]:
                self.tile_vars["api"].set(f"Port {s['api_port']}")
            else:
                self.tile_vars["api"].set("Disabled")
        else:
            self._set_state("running", "Benchmarking…")
            self.notebook.select(self.tab_log)

    def _on_exit(self, code: int) -> None:
        runtime = time.time() - self.proc_started_at
        mode = self.proc_mode
        self.proc = None
        self.poll_port = None
        self.log(f"Miner exited with code {code} after {format_duration(runtime)}.")

        if self.user_stopped:
            self._set_state("idle", "Stopped")
            return
        if mode == "benchmark":
            self._set_state("idle", "Benchmark finished" if code == 0 else f"Benchmark failed (code {code})")
            return
        if self.v["auto_restart"].get() and runtime >= MIN_RUNTIME_FOR_RESTART:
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
                                    stdin=subprocess.DEVNULL, creationflags=_no_window_flags())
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
        self.last_accepted_total = 0
        self.last_share_time = None
        self.hash_sum = 0.0
        self.hash_samples = 0
        self.api_ok = False
        for var in self.tile_vars.values():
            var.set("–")
        self.summary_var.set("")
        self.tree.delete(*self.tree.get_children())
        self._draw_chart()

    def _device_label(self, index: int, busids: list) -> tuple[str, str]:
        bus = busids[index] if index < len(busids) else None
        if bus == "cpu":
            return "CPU", "–"
        if bus is None:
            return f"Device {index}", "?"
        return self.device_names.get(str(bus), "GPU"), str(bus)

    def _on_stats(self, data: dict) -> None:
        if self.state != "running" or self.proc_mode != "mining" or self.api_failed:
            return
        self.api_ok = True
        hashes = [float(h) for h in data.get("hash", [])]
        shares = data.get("shares", {}) or {}
        accepted = [int(x) for x in shares.get("accepted", [])]
        rejected = [int(x) for x in shares.get("rejected", [])]
        busids = data.get("busid", [])
        total = sum(hashes)
        acc_total, rej_total = sum(accepted), sum(rejected)
        now = time.time()

        self.history.append((now, total, hashes))
        if total > 0:
            self.hash_sum += total
            self.hash_samples += 1
        if acc_total < self.last_accepted_total:   # miner restarted, counters reset
            self.last_accepted_total = 0
        if acc_total > self.last_accepted_total:
            self.last_share_time = now
        self.last_accepted_total = acc_total

        reject_pct = 100.0 * rej_total / (acc_total + rej_total) if acc_total + rej_total else 0.0
        self.tile_vars["hashrate"].set(format_hashrate(total))
        self.tile_vars["average"].set(format_hashrate(self.hash_sum / self.hash_samples) if self.hash_samples else "–")
        self.tile_vars["accepted"].set(str(acc_total))
        self.tile_vars["rejected"].set(f"{rej_total} ({reject_pct:.1f}%)")
        version = data.get("miner_version")
        self.tile_vars["api"].set(f"Connected\nv{version}" if version else "Connected")
        self.summary_var.set(f"{format_hashrate(total)}  ·  A {acc_total} / R {rej_total}")

        labels = []
        self.tree.delete(*self.tree.get_children())
        for i, h in enumerate(hashes):
            name, bus = self._device_label(i, busids)
            labels.append(f"{i}: {name}" + (f" (bus {bus})" if bus not in ("–", "?") else ""))
            a = accepted[i] if i < len(accepted) else 0
            r = rejected[i] if i < len(rejected) else 0
            self.tree.insert("", "end", values=(
                name, bus, format_hashrate(h),
                f"{100.0 * h / total:.1f}%" if total else "–",
                a, r, f"{100.0 * r / (a + r):.1f}%" if a + r else "–"))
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
        self.tile_vars["api"].set("Waiting…" if startup and not self.api_ok else "Unreachable")
        self.api_error = error

    def _tick(self) -> None:
        if self.state == "running":
            self.tile_vars["uptime"].set(format_duration(time.time() - self.proc_started_at))
            if self.last_share_time:
                self.tile_vars["last_share"].set(format_ago(time.time() - self.last_share_time))
            elif self.proc_mode == "mining":
                self.tile_vars["last_share"].set("none yet")
        self.root.after(1000, self._tick)

    # -- chart -------------------------------------------------------------

    def _series(self) -> list[tuple[float, float]]:
        sel = self.series_var.get()
        if sel == "Total" or sel not in self.device_labels:
            return [(t, total) for t, total, _ in self.history]
        idx = self.device_labels.index(sel)
        return [(t, hs[idx] if idx < len(hs) else 0.0) for t, _, hs in self.history]

    def _draw_chart(self) -> None:
        c = self.chart
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if w < 50 or h < 50:
            return
        left, right, top, bottom = 72, 16, 12, 24
        pw, ph = w - left - right, h - top - bottom
        points = self._series()
        self.chart_points = []
        if len(points) < 2:
            c.create_text(w / 2, h / 2, text="Waiting for statistics from the miner API…",
                          fill=CHART_TEXT_MUTED)
            return

        ymax = nice_ceiling(max(v for _, v in points) * 1.1)
        for i in range(5):
            y = top + ph - ph * i / 4
            c.create_line(left, y, left + pw, y, fill=CHART_GRID)
            c.create_text(left - 8, y, text=format_hashrate(ymax * i / 4), anchor="e",
                          fill=CHART_TEXT_MUTED, font=self.font_small)

        t0, t1 = points[0][0], points[-1][0]
        span = max(t1 - t0, 1e-6)
        for frac, anchor in ((0, "nw"), (0.5, "n"), (1, "ne")):
            t = t0 + span * frac
            c.create_text(left + pw * frac, top + ph + 6, text=datetime.fromtimestamp(t).strftime("%H:%M:%S"),
                          anchor=anchor, fill=CHART_TEXT_MUTED, font=self.font_small)

        coords = []
        for t, v in points:
            x = left + pw * (t - t0) / span
            y = top + ph - ph * (v / ymax)
            coords.extend((x, y))
            self.chart_points.append((x, y, t, v))
        c.create_line(*coords, fill=CHART_LINE, width=2, capstyle="round", joinstyle="round")
        x, y = coords[-2], coords[-1]
        c.create_oval(x - 5, y - 5, x + 5, y + 5, fill=CHART_LINE, outline=CHART_SURFACE, width=2)

    def _on_chart_motion(self, event) -> None:
        c = self.chart
        c.delete("hover")
        if not self.chart_points:
            return
        x, y, t, v = min(self.chart_points, key=lambda p: abs(p[0] - event.x))
        c.create_line(x, 12, x, c.winfo_height() - 24, fill="#9c9c9c", dash=(2, 2), tags="hover")
        c.create_oval(x - 5, y - 5, x + 5, y + 5, fill=CHART_LINE, outline=CHART_SURFACE, width=2, tags="hover")
        label = f"{datetime.fromtimestamp(t):%H:%M:%S}   {format_hashrate(v)}"
        text = c.create_text(0, 0, text=label, anchor="nw", fill=CHART_TEXT, tags="hover")
        x1, y1, x2, y2 = c.bbox(text)
        tw, th = x2 - x1, y2 - y1
        tx = x + 12 if x + 12 + tw + 12 < c.winfo_width() else x - 12 - tw
        ty = max(4, min(y - th - 12, c.winfo_height() - th - 8))
        c.coords(text, tx, ty)
        bg = c.create_rectangle(tx - 6, ty - 4, tx + tw + 6, ty + th + 4, fill=CHART_SURFACE,
                                outline="#cccccc", tags="hover")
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
        self.poll_stop.set()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    MinerGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
