# GPU kernel optimisation notes (OpenCL Hoohash, RX 6600 XT / gfx1032)

One line per experiment: idea -> result (rate, % vs best at the time) -> why.
Check this list before trying an idea, so dead ends are not repeated.

## Facts about the algorithm worth remembering

- Per hash: a serial chain of 4096 steps (64 rows x 64 columns). Each step is
  either the cheap linear path (`acc += mat*1e-4*v`) or, when
  `frac(acc/1024) <= 0.02`, the expensive nonlinear path (fp64 sin/cos/exp/sqrt
  on arguments up to ~6e16, so with full argument reduction).
- About 2% of steps per lane take the nonlinear path, but a 32-wide wave runs it
  whenever *any* lane needs it: 1-0.98^32 ~ 48% of the steps.
- `acc` is always >= 0 and non-decreasing within a row (every term is >= 0), so
  `x - floor(x)` is exact and the same as `fract(x)` here.
- Only `(ulong)product[i]` mod 256 (summed in pairs) reaches the final BLAKE3.
- RDNA2 fp64 runs at 1/16 of the fp32 rate: every fp64 op on the hot path counts.
- Measured (scratch timing harness + CPU simulation of the chain, run #4 kernel): ~133 nonlinear steps per hash
  (3.3%), often in runs (mean 1.7): a High step adds ~1e-5 and a v=0 step adds exactly 0, so the next step is
  nonlinear again. A wave runs ~2x more nonlinear phases than a lane needs (270 vs 133 at NL_BATCH 32).
- Cost model fitted to an NL_BATCH sweep (16..128): one nonlinear phase ~ 51 linear iterations. The kernel
  with the nonlinear code present but never taken runs 17 MH/s, so ~85% of the time is the nonlinear phase.

## Experiments

| # | idea | result | why |
|---|------|--------|-----|
| 0 | baseline (f4d5acc) | 969 kH/s | - |
| 1 | Lanes advance through the chain on their own; the linear step loops until a lane needs the nonlinear step (max NL_BATCH=64 iterations), then the nonlinear step runs once for every waiting lane | 1.99 MH/s, +105% (run #2; #3 after rebuild 1.98) | The wave used to run the fp64 transcendental code whenever any lane needed it (~48% of steps). Now each lane waits until most of the wave needs it, so the wave runs it ~80-100 times per hash, not ~2000. Exact: same operations in the same order per lane, only the scheduling changed. |
| 2 | Exact integer test for `TransformFactor(acc) <= 0.02`: `acc mod 1024 <= 0x147AE147AE147B * 2^-48`, read from the mantissa/exponent bits in 48-bit fixed point | 2.48 MH/s, +25% (run #4; #5 embedded rebuild 2.46) | Removes fp64 mul+floor+sub+cmp (1/16 rate) from every one of the ~7000 linear iteration-times per hash; only the fp64 mul and add are left. Exact by construction (x/1024 and y-floor(y) are exact, so it is an exact real comparison); verified. |
| 3 | NL_BATCH 64 -> 32 (harness sweep: 8 1.88, 16 2.47, 24 2.69, 32 2.79, 48 2.67, 64 2.58, 96 2.24, 128 2.02 MH/s) | 2.71 MH/s, +9.3% (run #6) | Fewer idle linear iterations per hash (8.3k vs 12.8k) for a few more nonlinear phases (270 vs 228); the fitted model puts the optimum at 32. |
| 4 | End of row: `(ulong)acc` read from the mantissa/exponent bits instead of the fp64->u64 conversion | 2.88 MH/s, +6.2% (run #7) | The conversion is ~5 fp64 ops in a branch the wave takes whenever any lane is at a row end (~40% of iterations, since lanes sit at different k). Exact: truncation of a finite 0 <= x < 2^64 is a shift of the mantissa; only the low byte is used. |
| 5 | Medium and Intermediate share one `sincos` (one call site) | 3.54 MH/s, +23.1% (run #8) | A nonlinear phase used to run the Medium sincos and then the Intermediate sin, each with full Payne-Hanek reduction of ~1e16 arguments. Exact: OCML sin and sincos are the same reduction + kernels; a GPU check of 1.7e8 arguments (nonlinear input range, small, log-uniform, signed) found 0 bit mismatches; verified. |
| 6 | Nonlinear steps with v == 0 stay in the linear loop | 3.72 MH/s, +5.0% (run #9) | ~6% of nonlinear steps have v == 0; they add ForComplex(nonceMod)*0*1234 = +0 (finite, >= 0 for nonceMod in [0,255]), the same as mat_scaled*0, so the lane does not wait for a nonlinear phase. Also breaks some consecutive-nonlinear runs (acc unchanged keeps nl true). Exact by that argument; verified. |
| 7 | Prefetch `mat_scaled[k+1]` one step ahead in the linear loop | 3.76 MH/s, +1.2% (run #10, -n 3: 3.74/3.76/3.77) | ISA (-save-temps) showed both linear-loop loads followed by s_waitcnt vmcnt(0). Small gain: 8 waves/SIMD already hide most of the latency. Building the nibble double from bits instead of the NIBBLE_VALUE load was slower (harness 3.78 vs 3.87), and (double)nib conversion slower too (3.58 vs 3.80): the loop is instruction-bound, not load-bound. |
| 8 | Work-group-wide nonlinear phase: lanes queue their ForComplex input in LDS, bucketed by function (Medium / Intermediate / High); the whole work-group evaluates the queue densely packed; NL_BATCH_WG linear steps between phases (harness sweep, retested with no other GPU load: 8 4.02, 12 4.54, 16 4.89, 20 4.81, 24 4.76, 32 4.50 MH/s) | 4.81 MH/s, +28.0% (run #11, -n 3: 4.79/4.81/4.83) | A wave used to run all three function paths for ~15 waiting lanes per phase; now waves get full lanes of mostly one function, and waves with nothing queued cost nothing. Two barriers per batch; ~9.9 KB LDS. Work-groups above 256 fall back to the per-lane path. Exact: ForComplex runs unchanged on the same input, only the lane doing it changes; verified (incl. the 1-lane single-nonce check). |
| 9 | Drop the unreachable NaN/inf retry loop in ForComplex (inputs are finite, every nonlinear function returns finite values, rounds stays 1.0) | 4.83 MH/s, +0.4% (runs #13, #14 -n 3: 4.84/4.83/4.81) | Neutral (harness 4.889 vs 4.896): the loop was never taken, so the second inlined ComplexNonLinear copy only cost code size; VGPRs/scratch unchanged. Kept as a simplification. Exact by proof (see comment). |
| 10 | WG path reads the nibble from LDS: hash words H[i] stored per lane as hw[8][256] uint (8 KB, bank-conflict-free: lane = bank), nibble = (hw[(k>>3)&7][lid] >> (28-4(k&7))) & 15 | 5.14 MH/s, +6.3% (run #15; harness 4.87 -> 5.18) | The 4-way 64-bit word select compiled to a divergent switch (v_cmpx/s_cbranch + exec juggling) in every linear iteration. A branch-free masked select was no faster (harness 4.88), so the cost is the select itself; one ds_read_b32 + shift replaces it and frees the 8 VGPRs of w0..w3. Exact: same nibble. |
| 11 | 6 NL buckets: function x (argument is x/a division or not), sincos buckets adjacent, division buckets adjacent | 4.99 MH/s, -3.0% (run #16; harness 5.02 vs 5.18) - reverted | Slower: computing t2 in the queue stage costs ~4 more fp64 ops per queueing wave, the 6-way bucket finder adds ALU, and 5 bucket boundaries instead of 2 make more mixed and partly filled waves. The division (~10 fp64 ops) is too small a share of a ForComplex call to pay for that. Also: NL_BATCH_WG re-sweep after #10 (harness: 12 4.79, 16 5.18, 20 5.11, 24 5.06, 28 4.78) - 16 stays best. |
| 12 | 32-bit hoohash_nl_needed: top 32 bits of r via one funnel shift (amd_bitalign) of the mantissa, low 26 bits only for the tie (valid as acc < 2^23: <= 64 terms of <= 76200) | 5.09 MH/s, -1.0% (run #17; harness 5.17 vs 5.18; plain C funnel compiled to v_lshrrev_b64 + more ops, 5.13) - reverted | No gain: the test was ~10 VALU and is ~7 now, but the loop is not bound by it. Profiling note: the 'nl test returns false' variant (19.1 vs 15.0 MH/s linear-only) overstates the test's cost because it also removes the loop exit; don't trust that split. |
| 13 | Nibble value from a 16-double table in LDS instead of the NIBBLE_VALUE constant (global_load) in the linear loop | 5.21 MH/s, +1.4% (run #19, -n 3: 5.23/5.21/4.95; harness 5.14 -> 5.27). Run #18 FAILED: the table was filled with if (lid < 16), and the single-nonce check runs 1-lane work-groups, so only nv[0] was set; fixed with a strided fill | Removes a vector-memory load + s_waitcnt from every linear iteration (LDS latency is lower and it does not share vmcnt with the mat_scaled prefetch). Building the double from bits (clz + shifts) was slower again (harness 5.02): extra VALU still costs. Exact: same values. |
| 14 | Wave vote (amdgcn ballot builtin, works in this driver): all lanes stay in the linear loop, the wave leaves it once fewer than NL_MIN_GO lanes can step and some lane waits for the nonlinear step | 4.90 MH/s, -6.0% (run #20, NL_MIN_GO 4) - reverted. Harness: G=1 (uniform loop only) 5.17, G=4 4.94, G=8 4.78, G=4/L=24 4.71, G=12/L=32 4.10 vs 5.28 | Leaving early means more batches (two barriers, queue + apply stages) for the lanes that still had linear work; a batch costs more than the idle iterations it saves. The uniform-branch loop itself was no cheaper than the per-lane break. Pitfall hit first: breaking with go-lanes left but no lane waiting for NL livelocks the work-group. Also: CPU schedule model (scratch) puts the eval waves at ~89% of the 133/32 floor (4.7 wave-evals per hash, fill 0.84), and 2-3 nonlinear rounds per batch only cut linear iterations 5% for +22% rounds - not tried on GPU. |
| 15 | Cap Hoohash_hash at 80 VGPRs with __attribute__((amdgpu_num_vgpr(80))) (AMD only, -DHOOHASH_MAX_VGPR=0 turns it off) | 5.42 MH/s, +4.0% (run #21, -n 3: 5.50/5.42/5.24; harness 5.28 -> 5.57) | Uncapped the kernel used 124 VGPRs: 8 waves/SIMD, and a work-group at a barrier leaves few waves to hide latency. At 80: 12 waves/SIMD. The compiler spills 107 VGPRs, but the spill code is almost all in BLAKE3 and the per-lane fallback (once per hash); ~9 spill ops in the work-group loop. Sweep: 64 5.33, 72-80 5.57, 84-88 5.48, 96 5.50. Exact: codegen only. |
| 16 | 768-lane work-groups on AMD: kernel declares amdgpu_flat_work_group_size(1, 768) (HOOHASH_WG_MAX 768, ~53 KB LDS); host takes CL_KERNEL_WORK_GROUP_SIZE as the local size instead of the device default 256 | 6.07 MH/s, +11.9% (run #22, -n 3: 6.07/3.19/6.15; repeat #23: 5.83/5.78/5.99 on a busier GPU). Harness: 128 3.59, 256 5.52, 384 6.09, 512 6.25, 640 6.03, 768 6.36 | A bigger work-group puts more lanes in each nonlinear round, so the eval waves are fuller and fewer are mixed; smaller groups were far worse (64: 2.76). 1024 needs > 64 KB LDS. The 3.19 run was the batch autotuner halving after slow launches (outside GPU load; similar outliers at 256 in #19/#21). Note: launching this kernel at 256 lanes is now slow (4.0, LDS sized for 768), so the host change is required. Non-AMD keeps 256. Exact: scheduling only. |
| 17 | NL results written back in place (each lane remembers its queue slot from atomic_inc; res[] and own[] dropped, LDS -10.5 KB at 768), which lets 1024-lane work-groups fit (56 KB); 1024 at a 64-VGPR cap. Tuning gated to RDNA: the host adds -DHOOHASH_RDNA=1 for gfx10xx-gfx12xx (compiler defines no target macro); GCN/CDNA and other vendors keep 256 lanes, no VGPR cap | 6.32 MH/s, +4.1% (run #24, -n 3: 6.40/6.32/6.16; #25 with the RDNA gate: 6.43/6.17/6.31). Harness: in-place alone at 768 6.35 vs 6.36 (neutral); 1024/80 5.46, 1024/64 6.66, 1024/56 6.66, 1024/48 6.53, 896/64 6.64, 768/64 6.30, 512/64 6.36 | Bigger groups again fill the eval waves better; 1024 needs 16 waves/SIMD (<= 64 VGPRs) to fit two groups per WGP, so at 80 VGPRs it lost occupancy. Only measured on gfx1032: the RDNA gate keeps the earlier 256-lane, uncapped settings on wave64 GCN/CDNA where the register file, LDS per CU and fp64 rate differ. Exact: scheduling only. |
| 18 | NL_BATCH_WG 16 -> 14 on RDNA (1024-item work-groups); 256-item builds keep 16 | 6.47 MH/s, +2.4% (run #26, -n 3: 6.52/6.44/6.47). Harness sweep at 1024: 10 6.54, 12 6.65, 14 6.74, 16 6.67, 20 6.24; repeat A/B 14 vs 16: 6.74/6.75 vs 6.67/6.65 | With 4x the lanes per work-group the queue fills faster, so a shorter linear phase loses less fill and saves idle linear iterations. Exact: scheduling only. |
| 19 | Bucket hint from one fp64 mul (input * 1.25e-7) and the fraction bits read as integers, instead of the exact transformFactorOne (mul, floor, sub, 2 fp64 compares) in the queue stage | 6.58 MH/s, +1.7% (run #27, -n 3: 6.64/6.53/6.58; harness 6.74 -> 6.88) | The queue stage runs in sparse waves (a few lanes per wave queue an entry) that pay every fp64 op in full; 3 fewer slow ops per wave per batch. Exact: the bucket only picks the evaluating lane; ForComplex recomputes t1/t2 exactly, so a misbucketed entry near 0.33/0.66 costs time, not correctness. |
| 20 | ForComplex(x) * v * 1234 done by the evaluating lane (dense eval waves) instead of the owner after the barrier; nibble queued as uchar nib[3][N] (+3 KB LDS, 59 KB) | 6.57 MH/s, -0.2% (run #28, -n 3: 6.67/6.57/6.57; harness 6.88 -> 6.97) - reverted | Equal in the miner: 2 fp64 muls per sparse wave per batch were too small to see, and the extra LDS byte read/write and LDS footprint ate the rest. Not worth it alone; could be bundled with a future change that moves more of the queue stage into the dense stage. |
| 21 | Row-end trunc as one right shift (acc < 2^23 < 2^53), dropping the divergent shift-direction if/else | 6.61 MH/s, -0.9% (run #30, -n 3: 6.63/6.09/6.61; baseline re-check #29 6.67; harness A/B ~+0.5%) - reverted | Within noise: the row-end branch is a small share of a linear iteration, and the compiler's if/else was mostly scalar exec juggling. |
| 22 | Linear term from a host table T[16k+v] = (mat[k]*1e-4)*v, v = 0..15 (512 KB global, replaces the 32 KB matrix_scaled buffer); the next step's nibble (LDS) and table entry are loaded one step ahead; LDS nibble-value table dropped | 7.27 MH/s, +9.0% (run #31, -n 3: 7.27/7.27/7.26; harness 6.71 -> 7.35) | Removes the fp64 mul (16 cycles of a ~58-cycle wave iteration) and the dependent nv LDS read from every linear iteration. At 256 items in an earlier harness screen it was only +2%; at 1024 items with 16 waves/SIMD the extra load latency is hidden. Exact: the host does the same two IEEE multiplies as the reference (no fast-math flags), so T equals ms*v bit for bit. |
| 23 | Harness re-sweeps after #22: NL_BATCH_WG 12 7.27/7.29, 14 7.36/7.40, 16 7.30/7.26, 18 6.98/6.91, 20 6.93/6.80; VGPR cap 48 6.88, 56 7.35, 64 7.40; 512 items 6.95 | no change (harness only) | 14 / 64 VGPRs / 1024 items stay best. |
| 24 | Work-group nonce pool (lanes that finish take the next nonce from an LDS counter; lean fixed-size BLAKE3; refill every R batches; pool size from a new kernel arg). Sim: lanes need 369 batches on average, but the slowest of 1024 needs ~452 (lane efficiency 0.815) | harness: pool 1 7.08, 2 6.76, 4 6.15, 8 5.62 vs 7.42 (head) - not benched (needs a host change), reverted | Divergent refills: a wave runs BLAKE3 at nearly every refill point. Even with the refill hashing made trivial (wrong variant), pool 4 was 6.41 vs pool 1 7.32: lanes spread over all 4096 steps lose the table's locality (the 512 KB T table stays in L0/L1 only while a work-group's lanes move through k together). The tail is cheaper than the sim suggests: finished waves skip work and the other work-group on the WGP takes the SIMD. |
| 25 | Prefetch nibble and table entry two steps ahead instead of one | harness 6.99 vs 7.40 (-5.5%) - reverted | Not latency-bound at one step; the extra live registers cost more under the 64-VGPR cap. |
| 26 | Waves with no eval duty take more linear steps (NL_BATCH_WG2) for non-waiting lanes during the nonlinear evaluation | harness: 4 6.77, 8 6.39, 14 6.09, 20 5.83 vs 7.42 - reverted | Lanes that hit an NL step in the extra phase then idle through the next main linear phase, so wave-iterations go up; and the SIMDs are not idle during eval (the other work-group fills them). The kernel is VALU-bound overall. |
| 27 | Linear-loop VALU diet (ISA-guided): LDS hash words stored nibble-reversed so the nibble is __builtin_amdgcn_ubfe(word, k << 2, 4) (no NOT/AND; v_bfe uses 5 offset bits); table load issued after the add (no register-shuffle v_movs); row end: floor(acc) low byte from one funnel shift ((M >> 30) >> (1045 - E), valid as acc < 2^23), bytes collected in a 32-bit cur with a branch-free odd/even select and shifted into 8 result words every 4 row pairs (rare branch) | 7.50 MH/s, +3.1% (run #32, -n 3: 7.53/7.50/7.47; harness 7.42 -> 7.53; nibble part alone +0.85%) | The kernel is VALU-bound: the linear iteration was ~30 VALU + the fp64 add, plus a 3-level divergent row-end branch in ~39% of iterations (~20 VALU + exec juggling). Now ~27 VALU and a flat ~12-VALU row end. Exact: same nibbles, same bytes (proof of the trunc bound in the kernel comment). |
| 28 | 32-bit nl test (funnel shift of the mantissa, tie on the low 26 bits) after #27, as an if (compiler if-converts it) or as a boolean expression; also the 64-bit test without the min(.., 63) clamp | harness: if 7.14, bool 7.41, no-clamp 7.51 vs 7.53 - reverted | The 64-bit shift and compare are cheaper than assumed; the 32-bit forms need more ops (same finding as #12). |
| 29 | Queue stage reuses the loop's nibble instead of re-reading it from LDS; lane 0 resets the other parity's counters (was a strided loop that reloads lid from scratch each batch) | harness: both 7.47 vs 7.53 (-0.7%); counter reset alone 7.54 vs 7.52 (+0.3%, noise) - reverted | Keeping nib live past the loop costs a register under the 64-VGPR cap. |
| 30 | NL_BATCH_WG 14 -> 13 on RDNA (re-sweep after #27: 12 7.46, 13 7.63, 14 7.31-7.53, 15 7.43, 16 7.42; A/B 13 vs 14 +0.6%) | 7.53 MH/s, +0.5% (run #33, -n 3: 7.53/7.51/7.56) | A cheaper linear iteration moves the optimum slightly; marginal. |
| 31 | Reverted small exact changes stacked (asked for): #21 trunc right shift (now only the per-lane path), #28 nl test without the 63 clamp, #29 lane-0 counter reset; with #29's nibble reuse as well | 7.58 MH/s, +0.6% (run #34, -n 3: 7.63/7.58/7.56); harness +0.15% (7.63 vs 7.61), with the nibble reuse -0.8% | The neutral items do not add up to a real gain: the total is within run-to-run noise. Kept as harmless simplifications; the nibble reuse stays out. |
| - | Session start: baseline at 87f41bf (after the auto-tuner and Pepepow work) | 7.60 MH/s (run #38, -n 3: 7.60/7.48/7.62); harness 7.62 | Reference for this session. ktime.py already built the 512 KB table (fixed in 4360240). Profile (harness, wrong variants): ForComplex replaced by a constant 14.04, no nonlinear steps at all 27.07 vs 7.62, same spill count, so the eval stage is ~45% of the time, not 23%. Cost probes in the linear loop (inline-asm no-ops): +1 v_add_f64 6.97 (-8.6%), +16 v_add_nc_u32 6.96 (-8.7%), +4 v_add_nc_u32 7.50 (-1.7%): one fp64 op costs as much as 16 integer ops. |
| 32 | Linear loop on K = k << 9: LDS offset K & 0x7000, nibble offset K >> 7, table byte offset K >> 2, row-end/odd/flush tests on (k + 1) (one counter copy), per-lane end bound Kend = min(K + batch << 9, 4096 << 9) instead of the scalar counter + end test | harness 7.603 vs 7.606 (+0.03%, 4 rounds) - candidate 01 | ISA: 27 -> 23 VALU per step and no scalar loop counter, but no gain: removing integer work from the step does not help, though adding asm no-ops hurts (they also serialise the schedule). Kept as a candidate. |
| 33 | ComplexNonLinear: t1 / t2 / a = 1 + t2 and the 5 compares from y's bits with integer ops (P = m << (e + 9) is t1 * 2^64 exactly, t2 * 2^64 = P << 1, a = integer RNE round), y < 2^-9 in a rare branch; x - a as x + (-a) so the add/sub branches share one add; PI/2 tests as bit compares | harness 7.615 vs 7.726, 7.620 vs 7.726 (+1.40%, 7 clean rounds all +1.2..1.6%) - candidate 02 | Removes ~13 fp64 ops (2 ldexp, 2 floor, 3 add, 5-7 compares) from every eval wave, in exchange for ~25 integer ops. Just under the 1.5% bench bar. VGPR spills 123 -> 140 (3 reloads per batch in the work-group loop). Exact by the proof in the kernel comment; a CPU model matched the reference on 2e6 inputs (realistic x, y next to every threshold, ties, tiny y). |
| 34 | x / a and 1 / sqrt(\|arg\| + 1) as the compiler's own rcp/rsq + fma sequences without div_scale x2, div_fixup, the sqrt 2^-767 scaling (compare, 2 ldexp) and the class test (AMD only) | 7.77 MH/s, +2.3% (run #39, -n 3: 7.77/7.77/7.74; harness 7.606 -> 7.733, +1.67%). Pepepow verify passes too (5 s screen 7.48 -> 7.65) | Those steps only handle zero, denormal, huge-ratio and inf operands: per the RDNA ISA definitions they are identities for x in {+0} or [2.3e-4, 2^57), a in [1.75, 2] and s = \|arg\| + 1 in [1, 2^59), so the remaining ops are the same operations on the same values (proof in the kernel). Saves 3 fp64 ops in nearly every eval wave (some lane has t2 >= 0.75) and 7 more in High waves. No register change. |
| 35 | Division segments: the queue stores entries whose ForComplex divides (hint: t1 fraction bits 1/4 and 1/8 set, i.e. t2 >= 0.75) from the top of each function array, eval order M \| M/div \| I/div \| I \| H \| H/div, so ~3/4 of eval waves skip the 8-op division | harness -1.35% with a wrong hint bit (divisions not grouped), -0.55% with the right one (7.763 vs 7.720) - reverted | Grouping removes the division from most waves but not from the slowest wave of a batch, and the barrier waits for that one: the eval phase behaves like the longest ForComplex chain, not like total fp64 work. #33/#34 helped because they shorten every wave. Probe (wrong variant): the queue stage's mat[k] read from the table row already in cache was no faster (7.71 vs 7.75), so that load's latency is not a cost either. |
| 36 | Speculate the step after a High step: a ForComplex input depends only on k, v, hashMod and nonceMod, not on acc, and after a High step (adds <= 15 * 1234 / sqrt(\|arg\| + 1)) the next step is nonlinear with P = 0.94 (= P(v != 0); 0.02-0.04 after M / I). A lane that queues a High entry also queues step k + 1's (nibble != 0) and applies it after step k iff the exact nl test says so. Spec M / I entries fill their bucket from the top (bucket M holds <= lanes with an M entry + lanes with an H entry <= work-group size, same for I), spec H goes to a new sph[n/4] (2 KB, overflow drops the speculation); eval order M \| specM \| specI \| I \| H \| specH. Host LDS formulas updated (58n + 64) | 7.89 MH/s, +1.5% (run #40, -n 3: 7.75/7.89/7.89; harness 7.752 -> 7.872, +1.55%). Pepepow verify passes (5 s screen 7.82) | CPU schedule simulation (chain_steps.pkl, 1024 lanes, batch 13): 463 -> 405 batches (-12.4%), linear wave-iterations -11.2%, ForComplex calls +1.6%; two-deep speculation would be -14.6%. The measured gain is far smaller, so batches and linear iterations are not where most of the time goes. Spills 123 -> 135. Exact: the value used is ForComplex of the same input the next batch would queue, and it is used exactly when that step is nonlinear. |
| 37 | Candidate 01 (exp. 32, linear loop on K = k << 9) re-screened on top of #36 | 8.06 MH/s, +2.1% (run #41, -n 3: 7.96/8.06/8.06; harness 7.890 -> 8.034, +1.81%; it was +0.03% before #36). Pepepow verify passes | Phase profile (s_memtime at each phase boundary, see below): linear loop 9542 -> 8981 clk per batch per wave, barrier-1 wait 5668 -> 5085. On the old head the same 4 VALU per step did not show; the code around the loop changed with #36 (spills, schedule), so a neutral candidate can turn positive later: re-screen candidates after each commit. |
| 38 | Candidate 02 (exp. 33, ComplexNonLinear t1/t2/a from y's bits) re-screened on top of #37 | 8.14 MH/s, +1.1% (run #42, -n 3: 8.17/8.14/8.08; harness 8.027 -> 8.178, +1.88%; was +1.40% / +1.21% on the two earlier heads). Pepepow verify passes | Now also lowers spills (135 -> 130 VGPRs spilled). Exact by the proof in the kernel comment (CPU model: 2e6 inputs). |
| 39 | Queue / apply stages: v as (double)nib (one fp64 conversion) instead of the NIBBLE_VALUE constant load, in the queue and the speculative apply | harness 8.169 vs 8.044 (-1.53%) - reverted | Phase profile of #36 (9be9e99 vs ac96ed2): batches 469 -> 408 and linear clocks -18% as simulated, but apply 690 -> 1593 clk per batch, queue +36%, barrier-1 wait +20%, so the total only fell 4%. The constant load was not the cost: a wave32 fp64 op takes 16 cycles however few lanes are active, and every wave runs the queue / apply code each batch. |
| 40 | The step term (ForComplex(input) * v) * 1234 computed by the evaluating lane right after ForComplex (dense waves); each entry's nibble stored as uchar nb[] (+3.3 KB); entries in one flat ent[3n + n/4] array; the owner's apply is one add (and v is no longer live across the eval). LDS 62.8 KB at 1024 (two work-groups still fit a WGP); host / tuner LDS formulas updated | 8.44 MH/s, +3.7% (run #43, -n 3: 8.44/8.45/8.40; harness 8.180 -> 8.444, +3.22%). Pepepow verify passes (5 s screen 8.51) | #20 (same idea before #36) was neutral; with speculation every wave paid up to 4 fp64 muls per batch in the sparse apply stage, now ~2 per dense eval wave. Exact: the same two multiplies in the same order on the same values. |
| 41 | NL_BATCH_WG re-sweep after #40 (12 / 13 / 14) | harness 8.25 / 8.45 / 8.25 - 13 stays (harness only) | Still a sharp optimum at 13. Phase profile of #40 (clk per batch per wave): linear 8994, queue 1705, barrier-1 wait 4912, eval 2565, barrier-2 wait 5029, apply 945; 408.5 batches per wave. The barrier waits are the eval of the slowest waves seen from the others. |
| 42 | Queue stage: step k + 1's input and bucket hint computed alongside step k's (one dependency chain of independent loads and fp64 ops instead of a second chain behind the `b == 2` test); queued only if step k's entry is High, as before | harness 8.444 vs 8.431 (-0.16%, 4 rounds) - candidate 03 | Almost every wave has a High lane, so the second chain ran anyway; overlapping the two chains saves latency, not instructions, and the queue is only ~6% of the batch. |
| 43 | Linear loop: at a row end only save the row sum (rs = acc; acc = 0) and fold it into the result bytes (product bits, odd/even select, flush every 8 rows) once after the loop; the loop also stops before the next row's end so a lane passes at most one row end per loop | harness 8.444 vs 8.399 (-0.53%, 4 rounds) - reverted | A wave meets some lane's row end in ~40% of iterations, but the fold was a short divergent branch; the saved row sum and flag are 3 more live registers across the loop (no spill change) and the fold after the loop costs every wave each batch. |
| 44 | Linear loop: no clamp on the prefetch index (Kn = K + 512 instead of min(K + 512, 4095 << 9)); the host table gets one zero row after it (cache_matrix_scaled 64*64*16 + 16 doubles, buffer size follows sizeof), so the prefetch at the last step reads LDS word 0 and the padding row, values never used. ktime.py pads the same way | harness 8.445 vs 8.491 (+0.54%, 4 rounds, all positive) - candidate 04 | One VALU per linear step, about what the cycle model predicts (~0.8%). Pepepow shares the buffer and only reads indices < 4096 * 16, so the padding is invisible to it; launches and nonce coverage are unchanged. |
| 45 | Linear-loop nl test (hoohash_nl_needed23) in 6 VALU instead of 9: shift the mantissa by e + 2 instead of e - 4, so the reduction mod 2^58 becomes the natural 64-bit wrap and the compare is against C << 6; s = max(ebits, 1021) + 3 (the shift uses the low 6 bits) also covers e < 4 and x < 0.25, so the separate e < 4 compare and both masks go | 8.58 MH/s, +1.6% (run #44, -n 3: 8.58/8.58/8.62; harness 8.450 -> 8.630, +2.14%, 4 rounds all positive). Pepepow verify passes (5 s screen 8.68) | Proof in the kernel comment (valid for 0 <= x < 2^62); CPU check against TransformFactor(x) <= 0.02 on 4.25e6 inputs incl. +-40 ulps around every 1024k + {0, 20, 20.48, 21} below 2^23: no mismatch. 3 VALU per linear step is ~2% by the cycle model, as measured. Not the 32-bit test of #12: still a full 64-bit compare. |
| 46 | Linear loop at 1024 items: the hash-word LDS address as ((K & 0x7000) \| lid << 2) from &q->hw[0][0] (lid << 2 < 4096 has no bit in 0x7000): one v_and_or, and the array's constant offset goes into the ds_read immediate (offset:26624), instead of v_and + v_add with a per-lane base | harness 8.631 vs 8.669 (+0.45%, 4 rounds, all positive) - candidate 05 | 1 VALU per linear step as intended (ISA checked), but spills 133 -> 136 (lid << 2 is one more live value). |
| 47 | Candidate stack on f7af85d: 03 + 04 + 05 (spills 133 -> 136), ablated to 04 + 05 | harness: all three +0.89%, 04 + 05 +0.87%, 04 alone +0.54% (4 rounds each, all rounds positive). 04 + 05: 8.68 MH/s, +1.2% (run #45, --build, -n 3: 8.69/8.68/8.67) - committed. Pepepow verify passes (5 s screen 8.79) | 03 adds nothing on top (dropped, still listed). 04 and 05 each remove one VALU from the linear step; together they clear the +1% stack bar. Host change: the table buffer is 128 bytes longer (zero row), which Pepepow never reads; launches, hash count and nonce coverage are unchanged. |
| 48 | Lazy row-end fold (next idea "acc copy"): fold the finished row at the start of a row's first step (k & 63 == 0; at k = 0 a no-op since all state is 0; row 63 once after the batch loop) instead of at the end of its last step, so the add writes acc directly. Variants: loop counter K + K1 (20 VALU), loop counter K1 = (k + 1) << 9 (19 VALU, the 2 acc v_mov gone but the table load is issued at the top of the iteration, just before its use), and the load moved before the fold (scalar-base load back, but t = t_n costs 2 v_mov and an s_waitcnt in the same iteration, 21 VALU) | harness -0.84% (K1 variant), -1.16% (load first), 4 rounds each - reverted | The fold branch now sits between the prefetch and the fp64 add, and the nl test depends on the add right away: the 2 v_mov saved are worth less than the exposed latency. Not a candidate (< -0.5%). |
| 49 | Not built (analysis): integer bucket hint and one counter for the row-end and batch-end tests | - | Hint: x < 2^57, so y / 8 = x * 1.25e-7 reaches 2^34 and the bucket needs frac(y / 8) to ~1/16, i.e. > 40 bits of the product: >= 4 quarter-rate 32-bit multiplies, no cheaper than the one fp64 multiply. One counter: stopping the loop at a row end is #43's shape (-0.53%). |
| 50 | Candidate stack on 24dd6c8: #48 (K1 variant) + candidate 03 | harness -0.89% (4 rounds); ablated: 03 alone +0.12%; 03 alone benched 8.69 MH/s, +0.2% (run #46, -n 3: 8.70/8.69/8.68) | Stack neutral: nothing committed, 03 stays a candidate. |
| - | Session start: baseline at feabd85 | 8.71 MH/s (run #47, -n 3: 8.61/8.71/8.72); harness 8.70 | Reference for this round. Tools: tools/gpu-prof/ab.py (A/B screen) and phase.py (phase profiler) are now committed. Phase profile at feabd85 (clk per batch per wave, marks cost ~2%): linear 8737, queue 1821, barrier-1 wait 4153, eval 2653, barrier-2 wait 5209, apply 917; 407.5 batches per wave. |
| 51 | Counters read after barrier 1 via readfirstlane (they are equal in every lane), so the batch-loop exit and the eval bounds are scalar: all seven counters, or only nA (loop exit) | harness: all seven -1.55% (4 rounds, all negative; SGPR spills 4 -> 15), nA only -0.26% (0/4 rounds positive) - nA-only form is candidate 06 | Scalar eval bounds need more SGPRs than the kernel has (107, already spilling), and the loop control was not a cost. The profiler copy keeps the nA readfirstlane: it lets the phase accumulators live in SGPRs (marks cost 2% instead of 28%). |
| 52 | nl test shift count s = sub_sat(ebits, 1021) (one v_sub_nc_u32 clamp) instead of max(ebits, 1021) + 3: equal mod 64 for every exponent field (1024 = 0 mod 64; checked for all 2048), and the shift uses only the low 6 bits | harness +1.64% (4 rounds, two noisy A rounds), re-screen +0.57% (3/4 positive) - candidate 07 | 18 -> 17 VALU per linear step (ISA checked), about the expected ~0.5%. |
| 53 | acc copy: the linear loop's nl test computes the shifted mantissa, then an empty asm volatile("" : "+v"(r)), so the test cannot be sunk below the row-end branch and the pre-reset sum is dead after it | harness -0.14% (1/4 rounds positive, that one a noisy A round) - candidate 08 | ISA: the fp64 add now writes acc directly (both acc v_movs gone), but one v_mov comes back to pair lo with the rebuilt high word for the 64-bit shift: 18 -> 17 VALU, no measurable gain alone. Spills unchanged. |
| 54 | Linear loop on K = k << 7 (the table byte offset itself) instead of k << 9; at 1024 items the LDS hash words are 1 KB apart (lane part (lid & 255) << 2 \| (lid >> 8) << 13, no bit in 0x1C00, lanes of a wave on consecutive words), so the LDS word is K & 0x1C00, the nibble offset K >> 5 and the table address one v_lshl_or of nib and K | harness +0.47% (4/4 rounds positive) - candidate 09 | Removes the K >> 2 from every linear step (18 -> 17 VALU, ISA checked); spills and LDS unchanged. Other work-group sizes keep the old layout (stride HOOHASH_WG_MAX). |
| 55 | Candidate stack on feabd85: 07 + 08 + 09 (linear step 18 -> 15 VALU, spills unchanged), ablated to 07 + 09 | harness: 07 + 08 + 09 +0.89%, 07 + 09 +0.97% (4/4 rounds positive each). Bench 07 + 09: run #48 hit outside GPU load (8.60/7.21/8.11, verify OK), rerun #49 8.72 MH/s, +0.1% (-n 3: 8.72/8.72/8.78) | Stack neutral: below the +1% bar, nothing committed. 08 adds nothing on top of 07 + 09. The harness gain (~1%) shrinks in the miner; the three VALU cuts stay candidates for the next stack. |
| 56 | Dense queue: the queue stage is integer-only (a lane that needs the nonlinear step appends a 64-bit descriptor hashMod << 32 \| nonceMod << 22 \| k << 10 \| lid to an unsorted u[]); after a new barrier, lanes j < nU compute input = (mat[k] * hashMod) * v + nonceMod, the bucket hint and the speculative k + 1 entry (after a High entry), pick the slots and write them back into u[j] for the owner; eval and apply as before (3 barriers). To fit u[] (8 KB) the buckets are compacted: region A holds Medium from the bottom and Intermediate from the top (own M + I entries plus speculative M + I entries <= M + I + H own <= work-group size, so the ends never meet; speculative entries share the own counters), region B High, then the 256 speculative High entries. LDS 62.8 -> 61.8 KB (58n + 9 ceil(n/4) + 64; host and tuner formulas updated). hashMod / nonceMod no longer live in the owner's registers | 9.05 MH/s, +3.9% (run #50, --build, -n 3: 9.02/9.05/9.05; harness 8.694 -> 8.991, +3.42%, 4/4 rounds). Pepepow verify passes (5 s screen 9.03) | Probe first: 4 extra fp64 adds in the queue stage cost -3.9% (harness), i.e. ~1% per fp64 op that every wave runs; the queue had 8. Phase profile (clk per batch per wave, head -> this): queue 1816 -> 715, new dense pass 866, linear 8713 -> 7875 (less fp64 from other waves competing), barrier waits 9376 -> 9732, total 23472 -> 22518. Exact: the same three IEEE operations on the same values (u32 -> double conversions are exact), FP_CONTRACT is off; only the lane doing them changes. Spills 136 -> 135. Host change: LDS size formula only; launches, hash count and nonce coverage are unchanged. |
| 57 | Wave priority (s_setprio): eval (and dense pass) waves at priority 3 as the batch's critical path; eval only at priority 1; or the inverse, priority 1 during the linear phase | harness: dense + eval prio 3 -4.83%, eval prio 1 -5.35% (all rounds negative) - dead end; linear prio 1 +0.29% (3/3 rounds) - candidate 10 | Favouring the eval waves starves the other work-group's linear phase, which then reaches its barriers late: the critical-path view is wrong when two work-groups share each SIMD. Favouring linear waves is about neutral. Also re-screened 07 + 09 (09 ported: HNIB_OF follows the 1 KB word layout) on 4ce935f: +0.80% (4/4 rounds), still below the stack bar. |
| 58 | Row-end floor byte without the exponent branch: p = (M >> 30) >> (1045 - max(E, 1014)); for E < 1023 the shift is 23..31 and M >> 30 < 2^23, so p = 0 as before (acc = 0 included) | harness +0.26% (4/4 rounds) - candidate 11. NL_BATCH_WG re-sweep on 4ce935f first (11 8.93/8.91, 12 8.87/8.86, 13 9.01/9.01, 14 8.77/8.74, 15 8.48/8.48): 13 stays | The row-end body loses a divergent level (v_and, v_mov 0, v_cmpx, exec restore) for one v_max; some lane is at a row end in ~40% of wave iterations. CPU check of p against floor(acc) & 0xFF on 341k values (every exponent, multiples of 2048 +- 1e-9, 0, denormals): no mismatch. |
| 59 | Candidate stack on 4ce935f: 07 (nl shift sub_sat) + 09 (linear loop on k << 7, 1 KB hash-word stride, ported to the dense queue: HNIB_OF follows the layout) + 10 (linear phase at wave priority 1, AMD-guarded) + 11 (branch-free row-end floor); spills 135 -> 137 | 9.16 MH/s, +1.2% (runs #51 9.15/9.18/7.48 and #52 8.59/9.19/9.16, -n 3 each; the low runs are outside GPU load; harness 9.011 -> 9.188, +1.96%, 4/4 rounds) - committed. Pepepow verify passes (5 s screen 9.26); also verified -DHOOHASH_RDNA=0 (256 items, generic layout: 7.52) and -DHOOHASH_WG_MAX=512 (8.71) | The four together screen at twice their sum (0.80 for 07 + 09, +0.29, +0.26): the linear step is now 15 VALU plus a cheaper row end, and the priority keeps those waves issuing. Exact: 07 / 11 by the proofs in the kernel (11: CPU check on 341k values), 09 / 10 scheduling and addressing only. |
| - | Candidate 03 (exp. 42, parallel speculative chain in the queue stage) dropped: after #56 that chain runs in the dense pass, so the patch no longer applies. Committed candidate patches removed from bench/candidates. | - | - |
| 60 | Lean BLAKE3 for the fixed-size inputs: b3_compress_words (16 state words as scalars, message in a constant-indexed array, 7 rounds unrolled, the spec's message permutation between rounds) replaces the generic hasher for the Hoohash first pass (80 bytes: block 0 = header, timestamp, 24 zero bytes with CHUNK_START; block 1 = 8 zero bytes and the nonce, block_len 16, CHUNK_END \| ROOT) and for the final 32-byte hash in both matrix-step versions (one block, CHUNK_START \| CHUNK_END \| ROOT). Pepepow's first pass still uses the generic hasher | 9.48 MH/s, +3.5% (run #54, -n 3: 9.48/9.46/9.53; #53 hit outside load: 7.71/9.20/9.46; harness 9.154 -> 9.494, +3.72%, 4/4 rounds). Pepepow verify passes (5 s screen 9.27); also verified -DHOOHASH_WG_PATH=0 (4.35) and -DHOOHASH_RDNA=0 (7.83) | Probe first: replacing the first-pass BLAKE3 by a cheap mix (wrong variant) was +3.6% and cut spills 137 -> 36; both passes +4.0%. The generic hasher's byte buffers and state structs lived in scratch under the 64-VGPR cap; spills are now 6 VGPRs (private segment 448 -> 28 bytes), and the spill reloads inside the batch loop (e.g. lid before the eval loop) are gone. Exact: the same BLAKE3 compression function on the same words (one chunk, counter 0, zero padding, standard flags); verified by all CPU checks. |

## Where the time goes (after run #27, harness)

- Profile by deliberately wrong variants (ktime.py): ForComplex math ~48%, queue/barrier/apply overhead ~18%,
  linear loop ~34% (at run #15; shares similar after). The eval waves are ~89% of the 133/32 floor in a CPU
  schedule model (4.7 wave-evaluations per hash, fill 0.84), so scheduling cannot shrink the ForComplex share
  much more: a Medium/Intermediate wave is ~140 fp64 ops, 66 of them OCML's Payne-Hanek reduction. Faster math
  there would have to match OCML bit for bit (the other miner most likely uses non-exact math).
- Linear loop: ~58 SIMD-cycles per wave-iteration, 32 of them the fp64 mul + add; ~66% lane efficiency
  (lanes idle waiting for the wave). Ending the phase earlier (#14) or a shorter batch costs more batches.
- Occupancy and work-group size mattered most this session: 80 VGPRs (#15), 768 (#16), 1024 + 64 VGPRs (#17).
- Harness-only screens (no bench entry): `#pragma unroll 2` on the linear loop 6.88 vs 6.90 (the compiler did not
  unroll); host table T[k][v] = mat_scaled[k]*v (512 KB global) at 256 items: 5.13 without, 5.39 with a one-step
  prefetch vs 5.28 (+2%, needs a host buffer change; not retested at 1024).

## Candidates (exact, -0.5..+1.5% alone; patches in bench/candidates, stack them before finishing)

| # | patch | harness alone | saves |
|---|-------|---------------|-------|
| 06 | 06-uniform-loop-exit.patch (exp. 51) | -0.26% (on feabd85) | batch-loop exit in SGPRs |
| 08 | 08-nl-test-pinned.patch (exp. 53) | -0.14% (on feabd85) | 1 VALU per linear step (acc copy) |

Committed from the stack (#47, run #45): 04 (no prefetch clamp, exp. 44) and 05 (LDS address via v_and_or, exp. 46).
Committed from the stack (#59, run #52): 07 (nl shift sub_sat, exp. 52), 09 (linear loop on k << 7, exp. 54), 10 (linear prio, exp. 57), 11 (branch-free row-end floor, exp. 58).

## Tunables and gates (audit for the auto-tuner, after run #35)

Every tunable is exact for any value in its range: it changes scheduling or code generation, never the
arithmetic of a hash. Out-of-range values are now `#error`s in the kernel.

| Setting | Where | Range | Exact? / assumption |
|---|---|---|---|
| `HOOHASH_WG_MAX` | kernel (host passes it) | 1..1024 | Exact. LDS = 58*n + 9*ceil(n/4) + 64 bytes (after #56; 61.8 KB at 1024) must fit `CL_DEVICE_LOCAL_MEM_SIZE`, otherwise the build or launch fails (the device is skipped, no wrong hashes). Work-groups above it take the per-work-item path. |
| `HOOHASH_WG_LIMIT` | kernel | 1..1024 | Exact. Size declared with `amdgpu_flat_work_group_size` (default `HOOHASH_WG_MAX`); the host also caps the local size to it. Only needed to reach the fallback on AMD. |
| `HOOHASH_WG_PATH` | kernel | 0/1 | Exact. 0 compiles out the work-group path (no LDS). |
| `NL_BATCH_WG` | kernel | >= 1 | Exact. 0 would hang: lanes that do not need the nonlinear step never advance. |
| `NL_BATCH` | kernel | >= 1 | Exact; same hang at 0. Per-work-item path only (both kernels). |
| `HOOHASH_MAX_VGPR` | kernel | 0 = off, > 0 | Exact (register allocation only). AMD only. |
| `HOOHASH_RDNA` | host, kernel | 0/1 | Exact: only selects defaults (1024 / 64 VGPRs / 13). Ignored unless `__AMDGCN__`. |
| local size | host | 1..limit | Exact for any size; the host caps it at `min(CL_KERNEL_WORK_GROUP_SIZE, limit)` and halves on `CL_INVALID_WORK_GROUP_SIZE`. Below `HOOHASH_WG_MAX` it wastes LDS (slower), above it means the fallback path. |
| global size | host (`mining_autotune_batch`) | multiple of local | Exact. |

Gates:
- `__AMDGCN__`/`__AMDGPU__`: kernel attributes (VGPR cap, flat work-group size), RDNA defaults, and `HNIB`
  via `__builtin_amdgcn_ubfe`. The generic `HNIB` relies on OpenCL masking shift counts to 5 bits (spec
  behaviour), so both forms are exact.
- Host: device name `gfx1xxx` (7+ chars) means RDNA. NVIDIA gets no `-O` flag. Pepepow on NVIDIA without
  user options has the rounding/FP_CONTRACT pragmas stripped, which allows FMA contraction (a pre-existing
  correctness risk for Pepepow only, not Hoohash).
- `PAL`: never defined by the host. If it were, nonce ids would come from the `local_size` argument, which must
  equal the real local size (it does).
- Not tunable, but device-dependent: the GPU must match the CPU reference's libm. `sin` == `sincos` (#5) was
  proven only for AMD's OCML. On another vendor only the bench verify proves the hashes. Build flags such as
  `-cl-fast-relaxed-math`, `-cl-mad-enable` or `-cl-unsafe-math-optimizations` break exactness, so a tuner
  must only emit the `-D` options above.

Fixed in this audit:
- Non-AMD devices never ran the work-group path: nothing declared the kernel's limit, so the driver reported
  `CL_KERNEL_WORK_GROUP_SIZE` up to 1024, above `HOOHASH_WG_MAX` 256, and every launch took the slow
  per-work-item path. The host now passes `-DHOOHASH_WG_MAX` (RDNA 1024, else 256, halved until the LDS
  fits) and caps the local size to it. Not measurable on this card (AMD always had the attribute).
- `NL_BATCH` was shared by Pepepow and the Hoohash fallback. Pepepow now uses the same matrix step (see
  "Pepepow on the work-group path"), so the options apply to both kernels and each is tuned separately.
- Host-chosen options are added only when building `Hoohash_hash` or `Pepepow_hash`; the build options buffer grew to
  1 KB and a build fails cleanly if they do not fit.

Verification sweep (bench, `-s 5`, `-O2` plus the options; one 5 s run each, so rates are a screen only,
the batch autotuner's outliers included). All passed the full verify (4117 checks):

| Options | MH/s |
|---|---|
| `HOOHASH_RDNA=0` (generic: 256 items, no cap, NL_BATCH_WG 16) | 5.90 |
| `WG_MAX` 256 / 512 / 768 / 1000 / 1024 | 5.93 / 7.09 / 7.05 / 7.54 / 7.53 |
| `MAX_VGPR` 0 / 48 / 56 / 64 / 80 | 6.47 / 6.71 / 7.50 / 7.55 / 6.37 |
| `NL_BATCH_WG` 10..20 | 7.28, 7.42, 7.48, 7.64, 7.52, 7.44, 7.42, 7.17, 6.53, 6.02, 7.12 |
| `NL_BATCH_WG=1` | 2.10 |
| `WG_MAX=256 WG_LIMIT=512` (local 512: fallback path) | 4.30 |
| `WG_MAX=256 WG_LIMIT=1024 MAX_VGPR=0` (local 1024: fallback) | 3.29 |
| `WG_PATH=0` (fallback for every launch and the single-nonce check) | 4.22 |
| `WG_PATH=0 NL_BATCH=1` / `WG_PATH=0 NL_BATCH=64 RDNA=0` | 0.93 / 3.33 |
| `WG_MAX=100 RDNA=0` (not a multiple of the wave size) | 3.04 |

Coverage gap (closed by the lane check below): the single-nonce check launches 1-item work-groups, so it
exercises lane 0 of the work-group path only, and a batch launch reports only its winner. Test with
deliberately wrong kernels: lanes >= 512 wrong was caught by the 1/256-target batch check, but one wrong
lane (777 of 1024) passed every check.

Lane check (`bench_verify_lanes`, in `--benchmark` and the tuner): the CPU hashes 4 x local nonces and finds
one, m, that is the minimum within local - 1 nonces on both sides; one-work-group launches starting at
m - local + 1 .. m with the target at m's hash must all report m with the CPU's hash, so m is computed on
every lane position, and a wrong hash below the target in any other lane is reported instead. Catches the
one-wrong-lane kernel (reported on lane 329, where lane 777's wrong hash won). `--benchmark` sweeps all
1024 positions on job 0 and every 16th on job 1 (+1089 checks, ~5 s); the tuner's quick check every 32nd.

## Auto-tuner (`--gpu-autotune`, default auto)

Per GPU model + driver + kernel source + user build options (cache key; result in `hoominer-tune.json`):
build variants, quick-check each against the CPU (batch checks, 33 lane positions, 32 single nonces), time
1 s each (median of ~40 ms launches), then: work-group size (VGPR cap 64 on AMD) and the per-work-item path ->
VGPR caps 0 / 80 for the best two sizes (AMD) -> NL_BATCH_WG descent (+-2, +-1) on the best three builds ->
VGPR cap +-8 steps (AMD). The winner must beat the untuned default by 1% in 3 interleaved 1.5 s rounds, then
pass the full `--benchmark` verify. Macros in `--opencl-build-options` are never changed. bench.py passes
`--gpu-autotune off` (kernel experiments measure fixed settings).

- NL_BATCH_WG is now a kernel argument (0 = compiled default), so the batch search needs no rebuilds
  (a build is ~6 s on this driver). A/B, scratch harness at 1024 items: constant 7.554, argument 7.543 MH/s
  (5 alternating 2 s runs each; ranges overlap).
- gfx1032 result (105 s, 13 builds, none failed the check): the defaults are best. Best other build in the
  1 s screen was 1024 items / 56 VGPRs (7.60 vs 7.57), which lost the confirmation (-1.2%), so nothing
  changed. Screens: 256 items 6.16, 512 6.96, 768 6.99 (80 VGPRs 6.99, uncapped 5.92), 1024 uncapped 6.61,
  1024/80 6.44, 1024/48 6.71, per-work-item path 4.17; NL_BATCH_WG 11-15 at 1024: 7.42-7.57, 13 best.
- With `-DHOOHASH_WG_MAX=512` fixed by the user: only VGPR cap and batch were searched (55 s), default kept.
- Not measured: any other GPU. The search space and start points come from this card; on a GPU where a
  different size wins, the log shows every screen, which is what the next round of tuning should look at.

Open: one sweep run (`NL_BATCH_WG=10`) verified and measured, but the miner then exited with an
unexpected code (no crash event logged); 7 reruns exited cleanly. Looks like a rare fault on the shutdown
path, not in the kernel.

## Pepepow on the work-group path (after run #36)

Pepepow's matrix step is the same as Hoohash's (only the header, nonce placement and BLAKE3 stages differ), but
`Pepepow_hash` still ran the old per-work-item step: no LDS queue, no host table, no kernel attributes. Now both
kernels expand one macro (`HOOHASH_MATRIX_STEP`): the work-group path when the local size fits
`HOOHASH_WG_MAX`, else the per-work-item path. `Pepepow_hash` takes `nl_batch_wg` as its last argument
(argument 7; the host sets it only if the kernel has it, so an old kernel file still runs). `PEPEPOW_NL_BATCH`
is gone. Pepepow's ISA is no longer independent of the Hoohash options; the CPU check proves it instead.

- `--benchmark --algorithm pepepow` now works: CPU reference `pepepow_hash_cpu`, 80-byte headers, the same
  batch, lane and single-nonce checks (5206 checks). A kernel with one wrong lane fails it.
- gfx1032, bench `-s 20`: per-work-item path (`-DHOOHASH_WG_PATH=0`, equivalent to the old kernel) 3.91,
  work-group path 7.18 MH/s (+84%).
- Tuner (Pepepow cache entry, kernel name in the key): 1024 items / 56 VGPRs, NL_BATCH_WG 13, +1.3% in the
  confirmation, 107 s. A/B, bench `-s 10 -n 3`, alternating: default 7.48 / 7.36, 56 VGPRs 7.52 / 7.59
  (medians; one 6.64 outlier in a 56 run). So 56 VGPRs is ~1.5-2% better for Pepepow, unlike Hoohash where
  it lost the confirmation. The compiled RDNA default stays 64; the tuner applies 56 per GPU.
- Run #37: first Pepepow history entry, tuner off, 7.48 MH/s.

## Ideas not yet tried (most promising first)

- After run #45 (8.68 MH/s), linear step ~19 VALU + 1 fp64 add; each VALU there is still worth ~0.5-0.8%:
  - acc copy: the compiler sinks the nl test below the row-end branch, so the pre-zero sum and acc are both
    live and every step pays 2 v_mov. A lazy fold removes them but lost (#48): any fix must keep the prefetch
    a whole iteration ahead and the fp64 add off the branch merge.
  - Tried or ruled out: one counter for row end + batch end (#43, #49), integer bucket hint (#49).
- Target: another miner reaches ~10 MH/s on this card, ~1.3x above run #34 (7.58).
- Profile after #31 (harness, wrong variants): ForComplex math ~23%; the rest is the linear loop (~26 integer
  VALU + one fp64 add per wave-iteration, ~67% lane efficiency) and the queue/barrier/apply stages. The kernel
  is VALU-bound: making idle SIMD time useful (#26) or relaxing latency (#25) lost.
- Two steps per loop iteration (shared loop control and LDS address, ds_read2 on a 9-word layout with word 0
  repeated): estimated ~8% of the linear iteration, ~4% overall; the second step needs predication.
- Lane refill (#24) only makes sense with a k-local table or none: the 512 KB T table relies on a work-group's
  lanes moving through k together.
- Two hash chains per lane: when one waits for the nonlinear phase, the lane steps the other, attacking the ~66%
  linear-loop efficiency without more batches. Big rewrite; register pressure is the risk (now capped at 64).
- Move more of the queue stage (input = mat*hashMod*v + nonceMod, 3 fp64) into dense waves: needs a two-pass
  queue (unsorted append, then a dense pass computes input + bucket) and a third barrier. #20 (moving just the
  apply muls) was neutral alone, so bundle them.
- Reduce real register pressure (BLAKE3 code: byte arrays, unrolled rounds) so the 64-VGPR cap spills less, or
  try 1024 items at 56 VGPRs again after that.
- Lanes that finish their hash early idle until the work-group is done (worse at 1024 items); refilling them needs
  host nonce accounting. Simulation said ~+4% at 256.
- Retune on other GPUs: the RDNA gate (-DHOOHASH_RDNA=1 from the host for gfx10xx-12xx) applies 1024 items,
  64 VGPRs and NL_BATCH_WG 13, all measured only on gfx1032. GCN/CDNA keep 256, no cap, NL_BATCH_WG 16.
  The auto-tuner (see above) now searches these per GPU; results from other GPUs are still missing.
- Dead ends so far: building the nibble double from bits or converting (double)nib (slower than a table
  lookup, retested in #13), NL_BATCH far from 32 in the per-lane path, NL_BATCH_WG below 12 or above 16, a
  branch-free masked word select (#10), 6 buckets by division (#11), 32-bit nl test (#12), wave-vote early exit
  of the linear phase (#14), work-groups below 256 (128: 3.59, 64: 2.76 MH/s), several NL rounds per batch (model:
  only -5% linear iterations for +22% rounds).
