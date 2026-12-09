#!/usr/bin/env python3
"""
Hoominer verify + benchmark loop with a persistent hashrate history.

Every run:
  1. (optional, --build) regenerates src/hoohash_cl_data.inc from the kernel and
     rebuilds the miner incrementally,
  2. runs `hoominer --benchmark`, which checks each GPU against the CPU reference
     (several jobs, nonce ranges and targets) before measuring hashrate,
  3. appends the result to bench/history.jsonl, keeps a copy of the kernel that
     produced it in bench/kernels/<sha>.cl, and compares against the previous
     run and the best run on the same machine and device.

By default the OpenCL kernel is loaded from algorithms/GPU/OpenCL/Hoohash/Hoohash.cl
at runtime (--opencl-kernel), so a kernel edit needs no rebuild:

    python tools/bench.py -l "unroll matrix loop"     # edit Hoohash.cl, run, repeat
    python tools/bench.py --build -l "host change"    # after changing C/CUDA code
    python tools/bench.py --history                   # what we have tried so far
    python tools/bench.py --best                      # restore the fastest kernel

Exit code: 0 ok, 2 a GPU failed verification, 1 any other failure.
"""

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "bench"
HISTORY = BENCH_DIR / "history.jsonl"
KERNELS = BENCH_DIR / "kernels"
LAST_LOG = BENCH_DIR / "last-run.log"
LAST_JSON = BENCH_DIR / "last-run.json"
KERNEL = ROOT / "algorithms" / "GPU" / "OpenCL" / "Hoohash" / "Hoohash.cl"
KERNEL_INC = ROOT / "src" / "hoohash_cl_data.inc"
IS_WINDOWS = os.name == "nt"


# --------------------------------------------------------------------------- helpers

def fmt_rate(hs):
    if hs is None:
        return "-"
    for div, unit in ((1e9, "GH/s"), (1e6, "MH/s"), (1e3, "kH/s")):
        if hs >= div:
            return f"{hs / div:.2f} {unit}"
    return f"{hs:.0f} H/s"


def fmt_delta(new, old):
    if not old:
        return "-"
    pct = (new - old) / old * 100.0
    return f"{pct:+.1f}%"


def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def git_info():
    return {
        "commit": git("rev-parse", "--short", "HEAD"),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
    }


def sha12(data):
    # Line endings normalised: the same kernel gets the same id on Windows and Linux.
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()[:12]


def load_history():
    if not HISTORY.exists():
        return []
    runs = []
    with HISTORY.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                runs.append(json.loads(line))
    return runs


def run_algorithm(run):
    return run.get("algorithm") or "hoohash"  # runs before PEPEPOW support are Hoohash


def device_key(run, dev):
    # Results are only comparable on the same machine, device and algorithm.
    return f"{run.get('host', '')}|{dev['name']}|{run_algorithm(run)}"


def default_miner():
    exe = "hoominer.exe" if IS_WINDOWS else "hoominer"
    for p in (ROOT / "build" / "Release" / exe, ROOT / "build" / exe, ROOT / "releases" / "hoominer" / exe):
        if p.exists():
            return p
    return ROOT / "build" / ("Release" if IS_WINDOWS else "") / exe


# --------------------------------------------------------------------------- build

def write_kernel_inc(kernel_path):
    """Same output as `xxd -i Hoohash.cl` on an LF checkout, without needing xxd.
    Line endings are normalised so a Windows (CRLF) checkout embeds the same bytes."""
    data = kernel_path.read_bytes().replace(b"\r\n", b"\n")
    lines = ["unsigned char Hoohash_cl[] = {"]
    for i in range(0, len(data), 12):
        chunk = ", ".join(f"0x{b:02x}" for b in data[i:i + 12])
        lines.append(f"  {chunk}{',' if i + 12 < len(data) else ''}")
    lines.append("};")
    lines.append(f"unsigned int Hoohash_cl_len = {len(data)};")
    text = "\n".join(lines) + "\n"
    old = KERNEL_INC.read_text(encoding="ascii") if KERNEL_INC.exists() else ""
    if old.replace("\r\n", "\n") != text:  # leave the file alone when unchanged: no needless rebuild
        KERNEL_INC.write_text(text, encoding="ascii", newline="\n")
        print(f"Regenerated {KERNEL_INC}")


def build(kernel_path):
    write_kernel_inc(kernel_path)
    if IS_WINDOWS or (ROOT / "build" / "CMakeCache.txt").exists():
        cmd = ["cmake", "--build", str(ROOT / "build"), "--config", "Release"]
    else:
        cmd = ["make", f"-j{os.cpu_count() or 4}"]
    print("Building:", " ".join(cmd))
    if subprocess.run(cmd, cwd=ROOT).returncode != 0:
        sys.exit("Build failed.")


# --------------------------------------------------------------------------- run

def run_miner(miner, seconds, kernel_path, include_cpu, autotune, extra):
    if LAST_JSON.exists():
        LAST_JSON.unlink()
    cmd = [str(miner), "--benchmark", str(seconds), "--benchmark-json", str(LAST_JSON), "--api-disabled"]
    if kernel_path:
        cmd += ["--opencl-kernel", str(kernel_path)]
    if not include_cpu:
        cmd.append("--disable-cpu")
    cmd += ["--gpu-autotune", autotune]
    cmd += extra
    print("Running:", " ".join(cmd), flush=True)

    with LAST_LOG.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, cwd=miner.parent, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors="replace")
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        proc.wait()

    if not LAST_JSON.exists():
        print(f"\nThe miner exited with code {proc.returncode} without writing results. Log: {LAST_LOG}")
        return None, proc.returncode
    return json.loads(LAST_JSON.read_text(encoding="utf-8")), proc.returncode


def merge_runs(results):
    """Median hashrate per device over repeated runs; a device fails if any run failed."""
    merged = []
    for i, dev in enumerate(results[0]["devices"]):
        samples = [r["devices"][i] for r in results if i < len(r["devices"]) and r["devices"][i]["name"] == dev["name"]]
        rates = [s["hashrate"] for s in samples]
        verified = dev["verified"]
        if verified is not None:
            verified = all(s["verified"] for s in samples) and len(samples) == len(results)
        errors = [s["error"] for s in samples if s.get("error")]
        merged.append({
            "backend": dev["backend"],
            "name": dev["name"],
            "bus": dev["bus"],
            "verified": verified,
            "checks": dev["checks"],
            "hashrate": statistics.median(rates) if rates else 0.0,
            "samples": rates,
            "batch": dev["batch"],
            "local": dev["local"],
            "kernel_options": dev.get("kernel_options"),
            "nl_batch_wg": dev.get("nl_batch_wg"),
            "error": errors[0] if errors else None,
        })
    return merged


# --------------------------------------------------------------------------- reporting

def best_and_previous(history, key):
    prev = best = None
    for run in history:
        if run.get("status") != "ok":
            continue
        for dev in run["devices"]:
            if device_key(run, dev) == key and dev.get("verified") is not False:
                prev = (run, dev)
                if best is None or dev["hashrate"] > best[1]["hashrate"]:
                    best = (run, dev)
    return prev, best


def print_comparison(record, history):
    print("\n" + "=" * 100)
    label = f"  \"{record['label']}\"" if record.get("label") else ""
    g = record["git"]
    print(f"Run #{record['id']}  {g['commit']}{'+dirty' if g['dirty'] else ''}  kernel {record['kernel']['sha']}{label}")
    print(f"{'Device':<44} {'Hashrate':>12}  {'vs previous':>22}  {'vs best':>30}")
    for dev in record["devices"]:
        if dev["verified"] is False:
            print(f"{dev['name']:<44} {'FAILED':>12}  {dev.get('error') or ''}")
            continue
        prev, best = best_and_previous(history, device_key(record, dev))
        rate = dev["hashrate"]
        p = f"{fmt_delta(rate, prev[1]['hashrate'])} ({fmt_rate(prev[1]['hashrate'])})" if prev else "first run"
        if best and rate > best[1]["hashrate"]:
            b = f"NEW BEST (was {fmt_rate(best[1]['hashrate'])})"
        elif best:
            b = f"{fmt_delta(rate, best[1]['hashrate'])} ({fmt_rate(best[1]['hashrate'])} #{best[0]['id']})"
        else:
            b = "-"
        spread = ""
        if len(dev.get("samples", [])) > 1:
            spread = f"  [{', '.join(fmt_rate(s) for s in dev['samples'])}]"
        print(f"{dev['name']:<44} {fmt_rate(rate):>12}  {p:>22}  {b:>30}{spread}")
    print("=" * 100)


def print_history(history, limit, host_only):
    host = platform.node()
    runs = [r for r in history if not host_only or r.get("host") == host]
    if not runs:
        print("No runs recorded yet.")
        return
    best = {}
    for run in runs:
        for dev in run["devices"]:
            if run.get("status") == "ok" and dev.get("verified") is not False:
                k = device_key(run, dev)
                best[k] = max(best.get(k, 0.0), dev["hashrate"])
    print(f"{'#':>4}  {'date':<16}  {'commit':<14} {'kernel':<12}  {'device':<34} {'hashrate':>12}  label")
    for run in runs[-limit:]:
        g = run["git"]
        commit = g["commit"] + ("+" if g["dirty"] else "")
        when = run["time"][:16].replace("T", " ")
        for dev in run["devices"]:
            if dev.get("verified") is False:
                rate = "FAILED"
            else:
                rate = fmt_rate(dev["hashrate"])
                if dev["hashrate"] >= best.get(device_key(run, dev), float("inf")):
                    rate += " *"
            name = dev["name"] + ("" if run_algorithm(run) == "hoohash" else f" [{run_algorithm(run)}]")
            name = name if len(name) <= 34 else name[:31] + "..."
            print(f"{run['id']:>4}  {when:<16}  {commit:<14} {run['kernel']['sha']:<12}  {name:<34} {rate:>12}  {run.get('label', '')}")
    print("(* = best for that device on that machine; + after the commit = uncommitted changes)")


def restore_best(history, target):
    host = platform.node()
    best = None
    for run in history:
        if run.get("host") != host or run.get("status") != "ok" or run_algorithm(run) != "hoohash":
            continue
        for dev in run["devices"]:
            if dev["backend"] != "cpu" and dev.get("verified") and (best is None or dev["hashrate"] > best[1]["hashrate"]):
                best = (run, dev)
    if not best:
        sys.exit("No verified GPU run recorded on this machine.")
    run, dev = best
    src = KERNELS / f"{run['kernel']['sha']}.cl"
    if not src.exists():
        sys.exit(f"Kernel copy {src} is missing.")
    shutil.copyfile(src, target)
    print(f"Restored kernel {run['kernel']['sha']} from run #{run['id']} ({fmt_rate(dev['hashrate'])} on {dev['name']}, "
          f"\"{run.get('label', '')}\") to {target}")


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Verify and benchmark hoominer, keeping a hashrate history.",
                                 epilog="Arguments after -- go to the miner, e.g. -- --gpu-ids 3 --opencl-build-options \"-cl-fast-relaxed-math\"")
    ap.add_argument("-s", "--seconds", type=int, default=20, help="measured seconds per device (default 20)")
    ap.add_argument("-l", "--label", default="", help="what changed in this run, shown in the history")
    ap.add_argument("-n", "--runs", type=int, default=1, help="repeat the benchmark and record the median (default 1)")
    ap.add_argument("--build", action="store_true", help="regenerate the embedded kernel and rebuild the miner first")
    ap.add_argument("--embedded", action="store_true", help="benchmark the kernel built into the binary instead of loading the .cl file")
    ap.add_argument("--kernel", type=Path, default=KERNEL, help="OpenCL kernel file (default: %(default)s)")
    ap.add_argument("--miner", type=Path, help="miner binary (default: the build output)")
    ap.add_argument("--cpu", action="store_true", help="also benchmark the CPU (off by default)")
    ap.add_argument("--no-save", action="store_true", help="do not record this run")
    ap.add_argument("--autotune", choices=("off", "auto", "force"), default="off",
                    help="the miner's --gpu-autotune (default off: measure the kernel's own settings)")
    ap.add_argument("--history", nargs="?", const=30, type=int, metavar="N", help="show the last N runs (default 30) and exit")
    ap.add_argument("--all-hosts", action="store_true", help="with --history: include runs from other machines")
    ap.add_argument("--best", action="store_true", help="copy the fastest verified kernel on this machine back over --kernel and exit")
    args, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]

    history = load_history()
    if args.history is not None:
        print_history(history, args.history, not args.all_hosts)
        return 0
    if args.best:
        restore_best(history, args.kernel.resolve())
        return 0

    kernel_path = args.kernel.resolve()
    if not kernel_path.exists():
        sys.exit(f"Kernel {kernel_path} not found.")
    BENCH_DIR.mkdir(exist_ok=True)
    if args.build:
        build(kernel_path)
    miner = (args.miner or default_miner()).resolve()
    if not miner.exists():
        sys.exit(f"Miner {miner} not found. Build it first (or pass --build / --miner).")

    kernel_bytes = kernel_path.read_bytes()
    results, exit_code = [], 0
    for i in range(max(1, args.runs)):
        if args.runs > 1:
            print(f"\n--- run {i + 1}/{args.runs} ---")
        res, code = run_miner(miner, args.seconds, None if args.embedded else kernel_path, args.cpu, args.autotune, extra)
        if res is None:
            return 1
        results.append(res)
        exit_code = exit_code or code
        if code == 2:
            break  # verification failed: no point repeating

    devices = merge_runs(results)
    gpus = [d for d in devices if d["backend"] != "cpu"]
    if not gpus and not args.cpu:
        print(f"\nNo GPU was benchmarked. If the kernel failed to build, the error is in {LAST_LOG}.")
        return 1
    failed = any(d["verified"] is False for d in devices)

    record = {
        "id": (history[-1]["id"] + 1) if history else 1,
        "time": dt.datetime.now().isoformat(timespec="seconds"),
        "label": args.label,
        "algorithm": results[0].get("algorithm") or "hoohash",
        "status": "fail" if failed else "ok",
        "host": platform.node(),
        "git": git_info(),
        "kernel": {
            "source": "embedded" if args.embedded else "file",
            "path": kernel_path.relative_to(ROOT).as_posix() if kernel_path.is_relative_to(ROOT) else kernel_path.as_posix(),
            "sha": sha12(kernel_bytes),
        },
        "seconds": args.seconds,
        "runs": len(results),
        "miner_args": extra,
        "settings": {k: results[0].get(k) for k in ("opencl_build_options", "opencl_optimization_level", "gpu_batch_ms", "gpu_autotune")},
        "devices": devices,
    }

    print_comparison(record, history)
    if args.embedded and git("status", "--porcelain", str(KERNEL_INC.relative_to(ROOT)), str(kernel_path)):
        print("Note: --embedded measures the kernel inside the binary; it matches the .cl file only if you rebuilt with --build.")

    if not args.no_save:
        KERNELS.mkdir(exist_ok=True)
        copy = KERNELS / f"{record['kernel']['sha']}.cl"
        if not copy.exists():
            copy.write_bytes(kernel_bytes)
        with HISTORY.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        print(f"Recorded as run #{record['id']} in {HISTORY.relative_to(ROOT)}"
              + (" (FAILED runs are kept but never count as best)" if failed else ""))

    if failed:
        return 2
    return 1 if exit_code not in (0, 2) else 0


if __name__ == "__main__":
    sys.exit(main())
