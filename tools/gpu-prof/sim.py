# CPU simulation of the Hoohash matrix chain (same arithmetic as algorithms/hoohash) on random
# matrices/hashes: nonlinear steps per hash, function mix, run lengths. Writes chain_steps.pkl
# (per hash: list of (k, type) for nonlinear steps with v > 0) for sched2.py / sched3.py.
import math, random, collections, os, pickle
random.seed(5)
mat = [random.getrandbits(32) / 4294967295.0 * 1e6 for _ in range(4096)]
ms = [m * 0.0001 for m in mat]
def tf(x): return x/1024.0 - math.floor(x/1024.0)
stats = collections.Counter(); nlcounts=[]; gaps=collections.Counter(); runs=collections.Counter()
seqs=[]
for h in range(int(__import__("sys").argv[1]) if len(__import__("sys").argv) > 1 else 400):
    hb = [random.getrandbits(8) for _ in range(32)]
    vec = []
    for b in hb: vec += [b >> 4, b & 15]
    H = [int.from_bytes(bytes(hb[4*i:4*i+4]),'big') for i in range(8)]
    hm = 0
    for x in H: hm ^= x
    hashMod = float(hm); nonceMod = float(random.getrandbits(8))
    sw = 0.0; nl=0; seq=[]; last=-1; run=0
    for i in range(64):
        acc = 0.0
        for j in range(64):
            k=i*64+j
            if sw <= 0.02:
                v=vec[j]
                x = mat[k]*hashMod*v + nonceMod
                t1 = (x*0.000001)/8.0 - math.floor((x*0.000001)/8.0)
                t2 = (x*0.000001)/4.0 - math.floor((x*0.000001)/4.0)
                a = 1+t2
                arg = x+a if t2<0.25 else x-a if t2<0.5 else x*a if t2<0.75 else x/a
                if t1 < 0.33: typ='M'; c = math.exp(math.sin(arg)+math.cos(arg))
                elif t1 < 0.66: typ='I'; c = math.sin(arg)**2
                else: typ='H'; c = 1/math.sqrt(abs(arg)+1)
                stats[typ]+=1; stats["v0" if v==0 else "v>0"]+=1
                acc += c*v*1234; nl+=1
                if v: seq.append((k,typ))
                if last==k-1: run+=1
                else:
                    if run: runs[run]+=1
                    run=1
                last=k
            else:
                acc += ms[k]*vec[j]
            sw = tf(acc)
    runs[run]+=1
    nlcounts.append(nl); seqs.append(seq)
print("NL per hash: mean %.1f min %d max %d" % (sum(nlcounts)/len(nlcounts), min(nlcounts), max(nlcounts)))
print("types", dict(stats))
tot=sum(runs.values()); print("run-length of consecutive NL steps:", sorted(runs.items())[:12], "mean", sum(k*v for k,v in runs.items())/tot)
pickle.dump(seqs, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'chain_steps.pkl'), 'wb'))
