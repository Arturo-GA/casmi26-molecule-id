import json, itertools
pk = json.load(open(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/packets/K04.json"))["spectra"][0]["peaks"]
M = {"C":12.0,"H":1.00782503207,"N":14.0030740048,"O":15.99491461956}
e = 0.00054857990946
def cands(mz, tol_ppm=6, maxN=3, maxO=6):
    out=[]
    for c in range(1, 40):
        for n in range(0, maxN+1):
            for o in range(0, maxO+1):
                rest = mz + e - c*12 - n*M["N"] - o*M["O"]
                h = round(rest / M["H"])
                if h < 0: continue
                m = c*12 + h*M["H"] + n*M["N"] + o*M["O"] - e
                ppm = (mz-m)/m*1e6
                if abs(ppm) <= tol_ppm:
                    rdbe = c - h/2 + n/2 + 1
                    if rdbe < 0 or (rdbe*2) % 2 != 1: continue
                    out.append((abs(ppm), f"C{c}H{h}" + (f"N{n}" if n else "") + (f"O{o}" if o else ""), round(ppm,1), rdbe))
    return sorted(out)[:4]
mzs = [p[0] for p in pk]
for mz, it in pk:
    # 13C partner?
    part = [q for q in pk if abs(q[0]-(mz+1.003355))<0.003]
    c = cands(mz)
    s = "; ".join(f"{f}({p:+})" for _, f, p, r in c)
    print(f"{mz:10.5f} {it:7.4f} {'13C+' if part else '    '} {s}")
