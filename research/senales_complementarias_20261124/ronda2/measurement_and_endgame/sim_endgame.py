# Monte Carlo for the measurement_and_endgame ideator (read-only scratch; no project files touched).
# Questions:
#  (1) What does the 0.509 author's reversal probe (weak group 0.127 -> 0.006) imply about the weak-group tail,
#      given that 1311/1312 lists of this pipeline family have 25 entries (R10b final lists)?
#  (2) For a GEN-like rank-2 insertion in the weak group, and for deep-rank "lottery" insertions, what are
#      P(delta_private > 0), P(= 0), P(< 0) and E[delta]; and how often does one public pair read it right?
#  (3) Which insertion rank maximizes expected value under each reversal-consistent tail prior?
import numpy as np

rng = np.random.default_rng(20261124)

# ---------- (1) reversal arithmetic ----------
O_lo, O_hi = 0.1265, 0.1275     # weak-group score, displayed 0.127
R_lo, R_hi = 0.0055, 0.0065     # reversed, displayed 0.006
NPUB = 125
print("== (1) reversal probe, 25-entry lists")
print(f"pure rank-1 would give R/O = 0.0400; observed R/O in [{R_lo/O_hi:.4f}, {R_hi/O_lo:.4f}] (point {0.006/0.127:.4f})")
O_units = 0.127 * NPUB
R_units = 0.006 * NPUB
excess = R_units - O_units / 25.0
exc_lo = R_lo * NPUB - O_hi * NPUB / 25.0
exc_hi = R_hi * NPUB - O_lo * NPUB / 25.0
print(f"excess reversed RR units over pure rank-1: point {excess:.3f}, range [{exc_lo:.3f}, {exc_hi:.3f}]")
# R10b tail-rank shape (ranks 2..25) from headroom.md: rank2 95, 3-5 132, 6-10 64, 11-25 51 (n=342)
shape = np.zeros(26)
shape[2] = 95
shape[3:6] = 132 / 3
shape[6:11] = 64 / 5
shape[11:26] = 51 / 15
shape = shape / shape.sum()
ranks = np.arange(26)
def per_answer(r):
    # contribution of one tail answer at rank r to (reversed - original/25)
    return 1.0 / (26 - r) - (1.0 / r) / 25.0
for name, dist in [("rank 2 only", {2: 1.0}), ("rank 5 only", {5: 1.0}), ("rank 10 only", {10: 1.0}),
                   ("rank 20 only", {20: 1.0}), ("R10b shape", {int(r): shape[r] for r in range(2, 26)})]:
    e = sum(p * per_answer(r) for r, p in dist.items())
    v = sum(p * (1.0 / r) for r, p in dist.items())
    shift2 = sum(p * (1.0 / r - 1.0 / (r + 1)) for r, p in dist.items())
    n = excess / e
    nlo, nhi = exc_lo / e, exc_hi / e
    print(f"  tail at {name:12s}: n_tail(public) {n:4.1f} [{nlo:4.1f},{nhi:4.1f}]  tail value T_w {n*v/NPUB:.4f} "
          f"[{nlo*v/NPUB:.4f},{nhi*v/NPUB:.4f}]  shift cost of rank-2 insert in ALL weak lists {n*shift2/NPUB:.4f}")

# ---------- (2) private-split Monte Carlo ----------
NPRIV = 275
W_SHARE = 0.35          # weak-group share of molecules (assumption; visible test is not representative)
priors = {
    # P(rank1), P(tail), P(absent), tail shape; all give weak MRR ~0.36 (0.127*125/44)
    "A_free(author)": (0.36, 0.005, None),
    "C_R10b_shape":   (0.345, 0.055, shape),
    "D_shallow_r2":   (0.30, 0.12, "r2"),
}
def draw_tail_rank(n, sh):
    if sh is None:
        return rng.integers(15, 26, size=n)          # deep tail
    if isinstance(sh, str):
        return np.full(n, 2)
    return rng.choice(ranks, size=n, p=sh)

def simulate(nmol, prior, layer, sims=40000):
    p1, pt, sh = priors[prior]
    pa = 1.0 - p1 - pt
    out = np.zeros(sims)
    nw = rng.binomial(nmol, W_SHARE, size=sims)
    for s in range(sims):
        n = nw[s]
        cls = rng.choice(3, size=n, p=[p1, pt, pa])   # 0 rank1, 1 tail, 2 absent
        r = np.zeros(n, dtype=int)
        r[cls == 0] = 1
        nt = (cls == 1).sum()
        r[cls == 1] = draw_tail_rank(nt, sh)
        r[cls == 2] = 99
        d = 0.0
        for kind, k, frac, h, K in layer:
            touch = rng.random(n) < frac
            if kind == "insert":            # K new candidates starting at rank k, each hit prob h on absent lists
                for j in range(K):
                    kk = k + j
                    hit = touch & (r == 99) & (rng.random(n) < h)
                    # shifts for answers at rank >= kk
                    sh_m = touch & (r >= kk) & (r <= 25)
                    old = r[sh_m]
                    new = old + 1
                    d += np.sum(np.where(new <= 25, 1.0 / new, 0.0) - 1.0 / old)
                    r[sh_m] = new
                    r[r == 26] = 99
                    d += hit.sum() * (1.0 / kk)
                    r[hit] = kk
        out[s] = d / max(nmol, 1)
    return out

def summarize(x, label):
    gt, eq, lt = (x > 1e-12).mean(), (np.abs(x) <= 1e-12).mean(), (x < -1e-12).mean()
    return f"{label:44s} E={x.mean():+.4f}  P(>0)={gt:.2f} P(=0)={eq:.2f} P(<0)={lt:.2f}"

layers = {
    "GEN v1: rank2, 25% of weak lists, h=2.5%": [("insert", 2, 0.25, 0.025, 1)],
    "GEN v1: rank2, 25% of weak lists, h=5%":   [("insert", 2, 0.25, 0.05, 1)],
    "GEN at rank6, 25%, h=2.5%":                [("insert", 6, 0.25, 0.025, 1)],
    "Lottery: 5 cands ranks 11-15, all weak, h=0.6% each": [("insert", 11, 1.0, 0.006, 5)],
    "GEN v1 (h=2.5%) + lottery":                [("insert", 2, 0.25, 0.025, 1), ("insert", 11, 1.0, 0.006, 5)],
    "Multi-source rank2-4, 40% lists, h=2% each": [("insert", 2, 0.40, 0.02, 3)],
}
print("\n== (2) private split (275 molecules, weak share 0.35); delta in score units")
for pr in priors:
    print(f"-- prior {pr}")
    for lab, lay in layers.items():
        x = simulate(NPRIV, pr, lay, sims=12000)
        print("  " + summarize(x, lab))

print("\n== (2b) public read (125 molecules) of GEN v1 rank2 25% h=2.5% / 5%: chance a single pair reads > 0 or >= +0.004")
for pr in priors:
    for h in (0.025, 0.05):
        x = simulate(NPUB, pr, [("insert", 2, 0.25, h, 1)], sims=12000)
        print(f"  {pr:16s} h={h:.3f}: P(pub>0)={(x>1e-12).mean():.2f} P(pub>=0.004)={(x>=0.0039).mean():.2f} "
              f"P(pub<0)={(x<-1e-12).mean():.2f} E={x.mean():+.4f}")

print("\n== (3) best insertion rank for a single-source insert (all weak lists), expected private delta x1000")
for pr in priors:
    row = []
    for h in (0.01, 0.025, 0.05, 0.10):
        vals = []
        for k in (2, 3, 4, 6, 10):
            x = simulate(NPRIV, pr, [("insert", k, 1.0, h, 1)], sims=3000)
            vals.append((x.mean(), k))
        best = max(vals)
        row.append(f"h={h:.3f}: k*={best[1]} (" + ", ".join(f"k{k}:{1000*m:+.2f}" for m, k in vals) + ")")
    print(f"-- {pr}\n   " + "\n   ".join(row))
