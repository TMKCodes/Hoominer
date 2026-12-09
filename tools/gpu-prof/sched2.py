# Fits the cost model (one linear iteration vs one nonlinear phase) to an NL_BATCH sweep of the
# per-lane kernel, then predicts m hash states per lane. Run sim.py first.
# usage: sched2.py [L=MH/s ...]   e.g. sched2.py 16=3.565 24=3.751 32=3.799 40=3.622 48=3.452
import os, sys, pickle, random, numpy as np
seqs = pickle.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'chain_steps.pkl'), 'rb'))
sets = [set(k for k,_ in s) for s in seqs]
def wave(m, L, W=32, hashes_per_lane=None):
    # each lane owns m hash slots; slot is refilled with a new hash when done (steady state)
    # count linear iterations and NL phases until total completed hashes >= target
    lanes = [[[random.choice(sets), 0] for _ in range(m)] for _ in range(W)]
    cur = [0]*W
    lin = ph = 0; done = 0
    target = 40 * W
    def blocked(st): return st[1] in st[0]
    while done < target:
        it = 0
        while it < L:
            moved = False
            for i in range(W):
                st = lanes[i]
                # pick current slot if not blocked, else another non-blocked slot
                c = cur[i]
                if blocked(st[c]):
                    for j in range(m):
                        if not blocked(st[j]): c = j; break
                    cur[i] = c
                if not blocked(st[c]):
                    st[c][1] += 1; moved = True
                    if st[c][1] == 4096:
                        done += 1; st[c][0] = random.choice(sets); st[c][1] = 0
            if not moved: break
            it += 1
        lin += it
        anyb = False
        for i in range(W):
            st = lanes[i]
            for j in [cur[i]] + list(range(m)):
                if blocked(st[j]):
                    st[j][1] += 1; anyb = True
                    if st[j][1] == 4096:
                        done += 1; st[j][0] = random.choice(sets); st[j][1] = 0
                    break
        if anyb: ph += 1
    return lin / (target / W), ph / (target / W)
random.seed(3)
meas = {16:3.565, 24:3.751, 32:3.799, 40:3.622, 48:3.452}  # run #9 kernel, ktime.py sweep
if len(sys.argv) > 1:
    meas = {int(a.split('=')[0]): float(a.split('=')[1]) for a in sys.argv[1:]}
rows = []
for L in sorted(meas):
    l, p = wave(1, L)
    rows.append((L, l, p, 1/meas[L]))
    print("m=1 L=%d lin %.0f ph %.0f" % (L, l, p))
A = np.array([[r[1], r[2]] for r in rows]); b = np.array([r[3] for r in rows])
x = np.linalg.lstsq(A, b, rcond=None)[0]
print("lin %.3e  phase %.3e  ratio %.1f" % (x[0], x[1], x[1]/x[0]))
for r in rows: print("  L=%d pred %.2f meas %.2f MH/s" % (r[0], 1/(np.array(r[1:3])@x), 1/r[3]))
for m in (2, 3):
    for L in (16, 32, 48, 64):
        l, p = wave(m, L)
        print("m=%d L=%d lin %.0f ph %.0f -> pred %.2f MH/s (same per-op costs)" % (m, L, l, p, 1/(l*x[0] + p*x[1])))
print("ideal (no idle): lin 3963 ph 127 -> %.2f MH/s" % (1/(3963*x[0] + 127*x[1])))
