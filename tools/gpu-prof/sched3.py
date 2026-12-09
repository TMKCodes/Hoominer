# Simulates the work-group-wide nonlinear phase (LDS queue bucketed by function) against the
# per-wave batch, in linear-iteration units. Function costs below are guesses. Run sim.py first.
import os, pickle, random, math
seqs = pickle.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'chain_steps.pkl'), 'rb'))
maps = [dict(s) for s in seqs]           # k -> type for v>0 nonlinear steps
cA, cS, cE, cH = 3.0, 7.0, 3.0, 3.8      # guessed split of the 16.8 full-phase cost
FULL = cA + cS + cE + cH
def tcost(types):
    c = cA
    if 'M' in types or 'I' in types: c += cS
    if 'M' in types: c += cE
    if 'H' in types: c += cH
    return c
def sim(W, L, compact, refill, bar=2.0, hashes=None):
    lanes = [[random.choice(maps), 0] for _ in range(W)]
    done = 0; cost = 0.0; target = hashes or W * 12
    active = [True]*W
    while (done < target) if refill else any(active):
        # linear phase per wave
        for w in range(W // 32):
            idx = range(w*32, w*32+32)
            for it in range(L):
                moved = False
                for i in idx:
                    if not active[i]: continue
                    m, k = lanes[i]
                    if k not in m:
                        lanes[i][1] += 1; moved = True
                        if lanes[i][1] == 4096:
                            done += 1
                            if refill: lanes[i] = [random.choice(maps), 0]
                            else: active[i] = False
                if not moved: break
                cost += 1
        # nonlinear phase
        items = [(lanes[i][0][lanes[i][1]], i) for i in range(W) if active[i] and lanes[i][1] in lanes[i][0]]
        if compact:
            items.sort(key=lambda t: 'MIH'.index(t[0]))
            for j in range(0, len(items), 32):
                cost += tcost(set(t for t, _ in items[j:j+32]))
            cost += bar * (W // 32)
        else:
            for w in range(W // 32):
                ts = set(t for t, i in items if w*32 <= i < w*32+32)
                if ts: cost += FULL
        for t, i in items:
            lanes[i][1] += 1
            if lanes[i][1] == 4096:
                done += 1
                if refill: lanes[i] = [random.choice(maps), 0]
                else: active[i] = False
    n = target if refill else W
    return cost / n * 32     # wave-iteration units per 32 hashes, i.e. per-hash cost in lane units
random.seed(2)
base = sim(32, 32, False, False)
print("current (W=32, L=32, per-wave phases): %.0f  -> 1.00x" % base)
for refill in (False, True):
    for L in (4, 8, 12, 16, 24, 32):
        c = sim(256, L, True, refill)
        print("WG-compact refill=%s L=%2d: %.0f -> %.2fx" % (refill, L, c, base / c))
