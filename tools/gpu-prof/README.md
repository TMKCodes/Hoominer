# GPU profiling helpers (OpenCL Hoohash)

Tools used alongside `tools/bench.py` to find out *why* a kernel is fast or slow.
None of them verify hashes: numbers from here are for profiling only. A result counts
only after `tools/bench.py` has verified it against the CPU reference.

Setup (keeps your global Python clean):

```sh
python -m venv .venv-prof
.venv-prof/Scripts/python -m pip install pyopencl numpy     # Linux: .venv-prof/bin/python
```

| Script | What it does |
|---|---|
| `ktime.py kernel.cl ["-DHOOHASH_RDNA=1"] [--local N] [--nlb N]` | Times `Hoohash_hash` for 5 s on a synthetic job and prints MH/s. `--nlb` sets the `NL_BATCH_WG` kernel argument (0 = the compiled value); pass `--local 1024` to match the miner on RDNA. Use it for quick A/B and `-D` sweeps, including deliberately wrong variants (e.g. a branch made unreachable) to see what a part of the kernel costs. It reads ~3% above the miner's number. |
| `kinfo.py kernel.cl [build options] [--save-bin]` | VGPR/SGPR count, scratch (private) bytes and LDS per kernel, from the compiled code object. |
| `isa.py kernel.cl outdir` | Full gfx ISA via the AMD driver's `-save-temps`, e.g. to see the linear loop's instructions and `s_waitcnt`s. |
| `sincos_eq.py` | Checks on the GPU that `sin`/`cos` equal `sincos` bit for bit (used for experiment 5). Pattern for proving any "same function, different call" rewrite exact. |
| `sim.py` | CPU simulation of the matrix chain on random jobs: nonlinear steps per hash, function mix, run lengths. Writes `chain_steps.pkl` (regenerable, not committed). |
| `sched2.py [L=MH/s ...]` | Fits "linear iteration vs nonlinear phase" costs to an NL_BATCH sweep from `ktime.py`, then predicts other schedules (m hash states per lane). |
| `sched3.py` | Same model for the work-group-wide nonlinear queue (experiment 8). |
| `commit_exp.sh "<notes row>" "<subject>" "<body>"` | After a verified, faster run: `bench.py --build --embedded --no-save -s 5`, append the row to `bench/NOTES.md`, commit kernel + `.inc` + history + kernels + notes on the current branch. |

Note: `ktime.py` waits after each launch; queueing launches without waiting piles up
thousands of them and looks like a hang.
