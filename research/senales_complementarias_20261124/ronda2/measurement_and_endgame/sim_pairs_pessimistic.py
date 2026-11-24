# Joint simulation of two finals on the SAME private draw (Kaggle scores a team by the better of its two selected
# submissions). Each list draws once whether each source's candidate is correct; finals differ only in which sources
# they use and where they insert them. Scratch only.
import numpy as np

rng = np.random.default_rng(7)
NPRIV, W = 275, 0.35
shape = np.zeros(26)
shape[2] = 95; shape[3:6] = 132 / 3; shape[6:11] = 64 / 5; shape[11:26] = 51 / 15
shape /= shape.sum()
priors = {"A_free": (0.36, 0.005, "deep"), "C_R10b": (0.345, 0.055, "r10b"), "D_shallow": (0.30, 0.12, "r2")}

# sources: name -> (fraction of weak lists where it fires, hit prob among absent lists, n candidates)
SRC = {"gen": (0.25, 0.025, 1), "fam": (0.15, 0.015, 3), "deep": (1.0, 0.002, 5)}

def apply(r, inserts):
    """r: answer rank per list (99 = absent). inserts: list of (rank k, hitmask) applied in order; returns RR sum."""
    r = r.copy()
    for k, fire, hit in inserts:
        m = fire & (r >= k) & (r <= 25)
        r[m] += 1
        r[r == 26] = 99
        h = fire & hit & (r == 99)
        r[h] = k
    return np.where(r <= 25, 1.0 / np.maximum(r, 1), 0.0).sum()

def finals_for(policy, fires, hits):
    ins = []
    for src, k in policy:
        f, hp, nc = SRC[src]
        for j in range(nc):
            ins.append((k + j, fires[src], hits[src][j]))
    return ins

PAIRS = {
    "nested: F1=gen@2 | F2=gen@2+fam@3-5": ([("gen", 2)], [("gen", 2), ("fam", 3)]),
    "hedged: F1=gen@2+fam@3-5 | F2=gen@3+fam@4-6+deep@11-15": ([("gen", 2), ("fam", 3)], [("gen", 3), ("fam", 4), ("deep", 11)]),
    "same-code replicate: gen@2+fam@3-5 twice (no rerun noise modeled)": ([("gen", 2), ("fam", 3)], [("gen", 2), ("fam", 3)]),
    "single best guess (rank3 robust): gen@3+fam@4-6+deep@11-15 twice": ([("gen", 3), ("fam", 4), ("deep", 11)], [("gen", 3), ("fam", 4), ("deep", 11)]),
}

def run(prior, sims=20000):
    p1, pt, sh = priors[prior]
    res = {k: [] for k in PAIRS}
    for _ in range(sims):
        n = rng.binomial(NPRIV, W)
        cls = rng.choice(3, size=n, p=[p1, pt, 1 - p1 - pt])
        r = np.full(n, 99)
        r[cls == 0] = 1
        nt = int((cls == 1).sum())
        if sh == "deep":
            r[cls == 1] = rng.integers(15, 26, size=nt)
        elif sh == "r2":
            r[cls == 1] = 2
        else:
            r[cls == 1] = rng.choice(np.arange(26), size=nt, p=shape)
        base = np.where(r <= 25, 1.0 / r, 0.0).sum()
        fires = {s: rng.random(n) < SRC[s][0] for s in SRC}
        hits = {s: [rng.random(n) < SRC[s][1] for _ in range(SRC[s][2])] for s in SRC}
        for name, (a, b) in PAIRS.items():
            d1 = (apply(r, finals_for(a, fires, hits)) - base) / NPRIV
            d2 = (apply(r, finals_for(b, fires, hits)) - base) / NPRIV
            res[name].append((d1, d2))
    return {k: np.array(v) for k, v in res.items()}

mix = {}
for pr in priors:
    out = run(pr, sims=6000)
    print(f"== prior {pr}")
    for name, arr in out.items():
        d1, d2 = arr[:, 0], arr[:, 1]
        mx = np.maximum(d1, d2)
        print(f"  {name:70s} P(F1>0)={np.mean(d1>1e-12):.2f} P(F2>0)={np.mean(d2>1e-12):.2f} "
              f"P(max>0)={np.mean(mx>1e-12):.2f} P(max<0)={np.mean(mx<-1e-12):.2f} E[max]={mx.mean():+.4f}")
        mix.setdefault(name, []).append(mx)
print("== equal mixture of the three tail priors")
for name, lst in mix.items():
    mx = np.concatenate(lst)
    print(f"  {name:70s} P(max>0)={np.mean(mx>1e-12):.2f} P(max=0)={np.mean(np.abs(mx)<=1e-12):.2f} P(max<0)={np.mean(mx<-1e-12):.2f} E[max]={mx.mean():+.4f}")
