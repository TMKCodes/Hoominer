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
| `ab.py [-a A.cl] [-b B.cl] [-n 4] [-o "-DHOOHASH_RDNA=1"] [--local 1024] [--nlb N]` | A/B screen: runs `ktime.py` alternately on A (default: the kernel at git `HEAD`) and B (default: the working-tree kernel) for N rounds, prints each round, both medians, B/A and how many rounds B won. Alternating spreads drift and outside GPU load over both; an outlier round on one side (e.g. 8.4 vs the usual 8.7) means outside load, so re-run rather than trust the median. Defaults match the miner on RDNA (1024 items). |
| `phase.py kernel.cl ["-DHOOHASH_RDNA=1"] [--local 1024] [--nlb N] [-s 5] [--keep copy.cl]` | Phase profile of the work-group path. Builds a profiling copy (the kernel file is untouched): cuts `Pepepow_hash`, adds `__global ulong *hprof` as the last argument of `Hoohash_hash` (after `nl_batch_wg`) and passes it to the matrix step, reads `s_memtime` at each phase boundary of the batch loop, and has lane 0 of each wave `atom_add` its per-phase totals once per hash. Prints clocks per batch per wave for linear / queue / barrier-1 wait / eval / barrier-2 wait / apply and the batches per wave. The copy also makes the loop exit uniform (`readfirstlane(nA)`) so the accumulators stay in SGPRs: the marks then cost ~2% (8.52 vs 8.70 MH/s), instead of ~28% with the accumulators in VGPRs. It finds its insertion points by regex on the batch loop and stops with "anchor not found" if the loop changed shape; update the anchors then. Clocks are wall time per wave; 16 waves share a SIMD, so compare kernels with it rather than reading a phase as SIMD cost. |
| `commit_exp.sh "<notes row>" "<subject>" "<body>"` | After a verified, faster run: `bench.py --build --embedded --no-save -s 5`, append the row to `bench/NOTES.md`, commit kernel + `.inc` + history + kernels + notes on the current branch. |

Note: `ktime.py` waits after each launch; queueing launches without waiting piles up
thousands of them and looks like a hang.
