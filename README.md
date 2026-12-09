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
| `--algorithm <name>` | `hoohash` (default) or `pepepow`. |
| `--disable-cpu`, `--disable-gpu`, `--disable-opencl`, `--disable-cuda` | Turn off a backend. |
| `--cpu-threads <n>` | Number of CPU mining threads (default: all cores). |
| `--list-gpus` | List GPUs with their PCI bus IDs. |
| `--gpu-ids <id,id,...>` | Mine only on these PCI bus IDs. |
| `--benchmark [seconds]` | Verify GPUs and measure hashrate offline (Hoohash only). |
| `--gpu-batch-ms <ms>` | Target duration of one GPU kernel launch. The batch size is tuned automatically to reach it (default 50, `0` = off). Lower values react to new jobs faster; higher values cost less overhead. |
| `--gpu-work-multiplier <n>` | Starting GPU batch size multiplier. |
| `--opencl-o <level>` | OpenCL compiler optimization level. |
| `--disable-opencl-cache` | Ask the driver not to cache compiled OpenCL kernels. |
| `--opencl-reset-interval <s>` | Recreate the OpenCL context every N seconds (default 0 = never). A workaround for unstable drivers. |
| `--api-port <port>` | HTTP API port (default 8042). |
| `--api-disabled` | Turn off the HTTP API. |
| `--debug` | Verbose output and hash self-tests at startup. |

## Behaviour

- **Devices.** A GPU that cannot mine, for example one without double precision support, a failed kernel build or a missing CUDA kernel, is skipped with a message. The remaining devices keep mining.
- **CUDA kernels.** For each NVIDIA GPU the miner loads `cubins/hoohash_sm_XY.cubin` for its exact compute capability. If there is none, it tries an older cubin of the same major version, then `cubins/hoohash.ptx`, which the driver compiles on first start.
- **Connection.** When the pool drops or cannot be reached, the miner moves on to the next configured pool. After every pool has failed in a row, it waits 2, 4, 8 … up to 60 seconds between rounds. It never exits on its own.
- **Statistics.** Every 10 seconds the console shows per-device hashrate (10-second average), accepted, stale and rejected shares, a total row and uptime.

## HTTP API

`GET http://127.0.0.1:8042/gpu` returns JSON:

- `busid`: devices, `"cpu"` first when CPU mining is enabled.
- `hash`: hashrate per device in H/s.
- `shares.accepted`, `shares.rejected`: share counts per device.
- `miner_version`, `uptime`: miner version and uptime in seconds.

The HiveOS and MMP scripts in `releases/hoominer` and the desktop GUI `hoosat-miner.py` read this endpoint.

## Building

- **Windows:** run `windows-clean-build.bat`. It needs Visual Studio 2022, vcpkg and the CUDA toolkit.
- **Linux:** run `linux-clean-build.sh`.
- **CUDA kernels:** run `algorithms/GPU/CUDA/compile.sh`. It writes the cubins and the PTX fallback to `releases/hoominer/cubins`.

The OpenCL kernel `algorithms/GPU/OpenCL/Hoohash/Hoohash.cl` is embedded into the binary as `src/hoohash_cl_data.inc` (`xxd -i`). Regenerate it after editing the kernel. `linux-clean-build.sh` does this automatically; on Windows run `xxd -i Hoohash.cl > ../../../../src/hoohash_cl_data.inc` from the kernel's folder (Git Bash has `xxd`). Then run `--benchmark` to confirm the GPU hashes still match the CPU reference.
