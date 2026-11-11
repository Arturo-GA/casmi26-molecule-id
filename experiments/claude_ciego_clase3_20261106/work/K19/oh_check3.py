import json, numpy as np, pandas as pd, collections
exec(open('oh_check2.py').read().split("targets = ")[0])
Wt = np.asarray(np.load(D / 'w.npy', mmap_mode='r')[rows]) ** 2
def show(sel, n=6):
    for x in np.flatnonzero(sel)[:n]:
        m = M[x]; w = Wt[x] / Wt[x].max(); o = np.argsort(-w)
        print('   ', C[x], ids.loc[int(ident[rows[x]]), 'smiles'][:90])
        print('      ', ' '.join(f"{m[j]:.2f}:{w[j]:.2f}" for j in o if m[j] > 0))
h229 = (np.abs(M-229.1587)<=0.004).any(axis=1); h297 = (np.abs(M-297.2207)<=0.004).any(axis=1)
print('3OH|12 with 229&297:'); show(h229 & h297 & (C=='3OH|12'), 5)
print('3OH|7 with 229.1587:'); show(h229 & (C=='3OH|7'), 4)
