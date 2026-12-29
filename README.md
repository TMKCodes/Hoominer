# Hoominer

Hoominer is the reference miner for the Hoohash algorithm (and PEPEPOW). It mines on CPUs, OpenCL GPUs (AMD, Intel and NVIDIA) and CUDA GPUs (NVIDIA). Licensed under GPLv2.

Binary releases are available at https://github.com/HoosatNetwork/hoominer/releases

## Quick start

```sh
hoominer --stratum stratum+tcp://<pool-host>:<port> --user <wallet-address>
```

Pass several URLs after `--stratum` to set backup pools: `--stratum stratum+tcp://a:5555 stratum+ssl://b:5556`. Use `stratum+ssl://` or `stratum+tls://` for TLS.

Before mining on new hardware or a new driver, run the benchmark once:

```sh
hoominer --benchmark          # 20 s per device
hoominer --benchmark 60 --disable-cpu
```

The benchmark runs offline. It checks every GPU's hashes against the CPU reference implementation, then measures hashrate per device. If a GPU fails the check, its shares would be rejected by the pool: update the driver or exclude that GPU with `--gpu-ids`. The exit code is 2 when any device fails.

## Options

| Option | Description |
| --- | --- |
| `--stratum <url> [url ...]` | Pool URLs, tried in order. |
| `--user <user>` | Stratum username, usually the wallet address. |
| `--pass <password>` | Stratum password (also `--password`). |
| `--worker <name>` | Worker name, sent to the pool as `<user>.<name>`. Not used for the developer fee. |
| `--failback <minutes>` | While mining on a backup pool, go back to the first pool after this many minutes (default 0 = stay on the backup). If the first pool is still down, the miner continues with the backups. |
| `--algorithm <name>` | `hoohash` (default), `hoohashv2` or `pepepow`. `hoohashv2` is the [Hoohash v2 proposal](https://github.com/TMKCodes/hoohash/tree/HoohashV2) (OpenCL GPUs and CPU, no CUDA), mainly for benchmarking it against `hoohash`. |
| `--disable-cpu`, `--disable-gpu`, `--disable-opencl`, `--disable-cuda` | Turn off a backend. |
| `--cpu-threads <n>` | Number of CPU mining threads (default: all cores). |
| `--cpu-intensity <percent>`, `--gpu-intensity <percent>` | Mine this share of the time, 1-100 (default 100). After each GPU batch (or about 50 ms of CPU hashing) the device idles for the rest, which lowers power, heat and fan noise; the hashrate drops in proportion. Can be changed while mining, see `POST /intensity` below. |
| `--cpu-priority <level>` | Scheduling priority of the CPU mining threads: `normal` (default), `below-normal`, `low` or `idle`. Lower levels keep the computer responsive; GPU feeder threads are not affected. |
| `--list-gpus` | List GPUs with their PCI bus IDs. |
| `--gpu-ids <id,id,...>` | Mine only on these PCI bus IDs. |
| `--benchmark [seconds]` | Verify GPUs and measure hashrate offline for the selected `--algorithm`. |
| `--benchmark-verify <n>` | With `--benchmark`: nonces checked one by one against the CPU per GPU (default 4096, `0` = off). |
| `--benchmark-json <file>` | With `--benchmark`: also write the results to `<file>` as JSON. |
| `--opencl-kernel <file>` | Compile the OpenCL kernel from `<file>` instead of the copy built into the binary. |
| `--hoohash-exact` | GPU Hoohash and PEPEPOW (OpenCL and CUDA) with the reference's exact FP64 matrix step (about 2.3x slower). By default the GPUs use a fixed-point approximation: about 1 hash in 6000 comes out wrong and only loses that nonce, because every GPU hit is re-checked on the CPU before it is submitted. |
| `--gpu-autotune <mode>` | OpenCL Hoohash kernel settings per GPU: `auto` (default) tunes once per GPU model, driver and kernel and then reuses the result, `off` uses the built-in defaults, `force` tunes again. |
| `--gpu-tune-file <file>` | Where the auto-tuner keeps its results (default `hoominer-tune.json` next to the executable). |
| `--gpu-batch-ms <ms>` | Target duration of one GPU kernel launch. The batch size is tuned automatically to reach it (default 50, `0` = off). Lower values react to new jobs faster; higher values cost less overhead. Launches get shorter than this when jobs arrive quickly or the target is easy. |
| `--gpu-work-multiplier <n>` | Starting GPU batch size multiplier. |
| `--opencl-o <level>` | OpenCL compiler optimization level. |
| `--disable-opencl-cache` | Ask the driver not to cache compiled OpenCL kernels. |
| `--opencl-reset-interval <s>` | Recreate the OpenCL context every N seconds (default 0 = never). A workaround for unstable drivers. |
| `--api-port <port>` | HTTP API port (default 8042). |
| `--api-bind <address>` | IPv4 address the API listens on, e.g. `127.0.0.1` for this computer only (default: all interfaces). |
| `--api-disabled` | Turn off the HTTP API. |
| `--stats-interval <s>` | Seconds between console hashrate tables (default 10). |
| `--debug` | Verbose output and hash self-tests at startup. |
| `--version` | Print the version and exit. |

## Behaviour

- **Devices.** A GPU that cannot mine, for example one without double precision support, a failed kernel build or a missing CUDA kernel, is skipped with a message. The remaining devices keep mining.
- **CUDA kernels.** For each NVIDIA GPU the miner loads `cubins/hoohash_sm_XY.cubin` for its exact compute capability. If there is none, it tries an older cubin of the same major version, then `cubins/hoohash.ptx`, which the driver compiles on first start.
- **Connection.** When the pool drops or cannot be reached, the miner moves on to the next configured pool. After every pool has failed in a row, it waits 2, 4, 8 … up to 60 seconds between rounds. It never exits on its own.
- **Developer fee.** 1% of mining time goes to the developer: Hoohash to `hoosat:qzemxtcz54tvjcd5pwvh8d494997k762md4t8q9aw3kxjy4qjtmtsqtdlw3gh`, PEPEPOW to `PQiPkLJF4qe3DEPK71HCvt1D6gQNi24GFf`. After every 198 minutes of mining, the miner reconnects to the same pool with that address for 2 minutes, then switches back. The console shows `Developer fee:` lines when it switches. Shares found during these 2 minutes are counted in the statistics.
- **One submission per job.** Each job from the pool gets at most one submission, counted over all devices, so the miner never floods a network with sibling blocks. After that the devices wait for the next job. On fast networks and easy targets the GPU launches get shorter by themselves, so that as many jobs as possible are solved. With PEPEPOW and other pools that send new jobs rarely, this means one share per job and idle devices until the next job.
- **GPU auto-tuning.** At the first start on a new GPU model, driver or miner version, each OpenCL GPU spends 1-3 minutes finding its fastest kernel settings for the selected algorithm (work-group size, register cap, linear steps between nonlinear phases) before it starts mining. Every candidate is checked against the CPU reference before it is timed, the winner must beat the defaults by 1% in a second measurement, and it then passes the same verification as `--benchmark`. The result is saved to `hoominer-tune.json`, so later starts only rebuild and quick-check it. Identical GPUs share one tuning run; Hoohash, Hoohash v2 and PEPEPOW are tuned separately. Settings you pass with `--opencl-build-options -D...` are never changed.
- **Statistics.** Every 10 seconds (`--stats-interval`) the console shows per-device hashrate (10-second average), accepted, stale and rejected shares, a total row and uptime.

## HTTP API

`GET http://127.0.0.1:8042/gpu` returns JSON:

- `busid`: devices, `"cpu"` first when CPU mining is enabled.
- `hash`: hashrate per device in H/s.
- `shares.accepted`, `shares.rejected`: share counts per device (`rejected` includes stale shares).
- `shares.stale`, `shares.pool_rejected`: the two parts of `rejected`.
- `names`: device names, in the same order as `busid`.
- `total_hashrate`, `algorithm`, `user`: sum of `hash`, mined algorithm, pool login.
- `pool`: the current connection: `url`, `index` and `count` (position in the `--stratum` list), `connected`, `connected_seconds`, `difficulty`, `devfee` (true while the developer fee is mined) and `reconnects`.
- `cpu_intensity`, `gpu_intensity`: current intensity in percent.
- `miner_version`, `uptime`: miner version and uptime in seconds.

`POST http://127.0.0.1:8042/intensity?cpu=50&gpu=75` changes the intensity while mining; either argument can be left out. It is only accepted from the computer the miner runs on. `GET /intensity` returns the current values.

The HiveOS and MMP scripts in `releases/hoominer` and the desktop GUI `hoosat-miner.py` read this endpoint.

## Making the GPU kernels faster

`tools/bench.py` runs the verify + benchmark loop and keeps a hashrate history in `bench/history.jsonl`:

```sh
python tools/bench.py -l "baseline"                  # verify, measure 20 s, record
# edit algorithms/GPU/OpenCL/Hoohash/Hoohash.cl
python tools/bench.py -l "unroll inner loop"         # no rebuild needed
python tools/bench.py --build -l "host-side change"  # after editing C/CUDA code
python tools/bench.py --history                      # all attempts, best marked with *
python tools/bench.py --best                         # put the fastest verified kernel back
```

- The kernel is loaded from `Hoohash.cl` at runtime (`--opencl-kernel`), so a kernel edit is one command away from a number. `--build` also regenerates `src/hoohash_cl_data.inc`, so the binary ships the same kernel.
- Before measuring, every GPU is checked against the CPU reference: several jobs, nonce ranges and targets, one nonce on every lane position of a full work-group, then `--benchmark-verify` nonces one at a time (a contiguous range plus random 64-bit nonces). A kernel that is fast but wrong for even 1 hash in a few thousand fails here, and the run is recorded as FAILED, never as a best.
- Each run is compared with the previous and the best verified run on the same machine and device. A copy of every kernel measured is kept in `bench/kernels/<sha>.cl`, so any result can be reproduced.
- bench.py runs the miner with `--gpu-autotune off`, so it measures the kernel's own settings; `--autotune auto|force` measures with the tuner.
- `-n 3` repeats the run and records the median. `-s` sets the measured seconds (a short warm-up is not counted). Arguments after `--` go to the miner, for example `-- --opencl-build-options "-cl-mad-enable"`.
- `-- --algorithm pepepow` benchmarks the PEPEPOW kernel and `-- --algorithm hoohashv2` the Hoohash v2 proposal (the same kernel file built with `-DHOOHASH_V2=1`); their histories are kept apart from Hoohash's. `--best` restores Hoohash runs only.
- The exit code is 2 when a GPU fails verification and 1 on any other error.

## Building

- **Windows:** run `windows-clean-build.bat`. It needs Visual Studio 2022, vcpkg and the CUDA toolkit.
- **Linux:** run `git submodule update --init`, then `./linux-deps.sh` to find missing dependencies (made for Ubuntu 20.04; `--install` installs them with apt, `--cuda` includes the CUDA compiler), then `make`; the miner is `build/hoominer`. It needs gcc, make, cmake, autoconf, automake, libtool, gettext, texinfo and the development files of OpenSSL, GMP, libpciaccess and OpenCL (Arch: `base-devel cmake openssl gmp libpciaccess opencl-headers ocl-icd`). BLAKE3, libmicrohttpd and json-c are taken from `/usr/local/lib` if installed there, otherwise built from the submodules into `build-deps`. With `nvcc` in the `PATH`, `/usr/local/cuda*` or `/opt/cuda` the build includes CUDA (run `make cubins` for its kernels); without it (or with `make CUDA=0`) it mines on OpenCL GPUs and the CPU. `linux-clean-build.sh` pulls, rebuilds everything and packs `releases/hoominer.tar.gz`.
- **Linux releases, in Docker:** run `./docker-build.sh` (or `./docker-build.sh cuda11.8` / `cuda12.9` for one of them). It needs only Docker, no GPU or CUDA toolkit. Each build goes to `build-docker/<name>` and is packed as `releases/hoominer-<version>-linux-<name>.tar.gz`. Users unpack that and run `./hoominer`, or `./hoominer-gui` for the desktop launcher; they do not need Docker or Python. Keep the files together: the miner loads its CUDA kernels from `cubins`.
  - `cuda11.8`: glibc 2.31 (Ubuntu 20.04) or newer, NVIDIA drivers from 450, kernels for Kepler (`sm_35`) to RTX 40 (`sm_89`). For older cards and drivers.
  - `cuda12.9`: glibc 2.17 (CentOS 7) or newer, NVIDIA drivers from 525, kernels for Maxwell (`sm_50`) to RTX 50 (`sm_120`) and newer.

  Both also mine with OpenCL and the CPU, and need `libOpenCL.so.1` (Ubuntu: `ocl-icd-libopencl1`) and the GPU's driver.
- **Windows release:** run `powershell -ExecutionPolicy Bypass -File windows-package.ps1 -Build`. It writes `releases/hoominer-<version>-windows.zip` and its `.sha1sum` and `.sha256sum` files. The zip holds the miner and its DLLs, the VC++ runtime, the CUDA kernels and the GUI as `hoominer-gui.exe`. The script also needs Python, because it builds the GUI with PyInstaller.
- **CUDA kernels:** run `algorithms/GPU/CUDA/compile.sh`. It writes the cubins and the PTX fallback to `releases/hoominer/cubins`.

The OpenCL kernel `algorithms/GPU/OpenCL/Hoohash/Hoohash.cl` is embedded into the binary as `src/hoohash_cl_data.inc` (`xxd -i`). Regenerate it after editing the kernel. `linux-clean-build.sh` does this automatically; on Windows run `xxd -i Hoohash.cl > ../../../../src/hoohash_cl_data.inc` from the kernel's folder (Git Bash has `xxd`). Then run `--benchmark` to confirm the GPU hashes still match the CPU reference.
