import json, numpy as np, pandas as pd, collections
from pathlib import Path
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog("rdApp.*")
d = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
man = json.loads((d/"manifest.json").read_text())
inv_add = {v:k for k,v in man["adducts"].items()}
ids = pd.read_parquet(d/"identities.parquet")
df = pd.read_pickle(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K04/bile_conj.pkl")
ident = np.asarray(np.load(d/"ident.npy", mmap_mode="r")); mode = np.asarray(np.load(d/"mode.npy", mmap_mode="r"))
mz = np.load(d/"mz.npy", mmap_mode="r"); w = np.load(d/"w.npy", mmap_mode="r"); add = np.asarray(np.load(d/"adduct.npy", mmap_mode="r"))
q = json.load(open(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/packets/K04.json"))["spectra"][0]["peaks"]
excl = [123.0918,124.0953,144.0654,116.0708,98.0605,226.1067,198.0755,252.1335,234.1234,223.1461,224.147,107.0604,86.0968,128.1069]
Q = [(m,i) for m,i in q if 100 < m < 380 and all(abs(m-e)>0.004 for e in excl)]
qm = np.array([m for m,_ in Q]); qi = np.sqrt(np.array([i for _,i in Q])); qi/=np.linalg.norm(qi)
# core classification by SMARTS on steroid ring positions
pats = {
 "3oxo12OH": "CC(CCC=O)C1CCC2C3CCC4CC(=O)CCC4(C)C3CC([OH])C12C",
 "12oxo3OH": "CC(CCC=O)C1CCC2C3CCC4CC([OH])CCC4(C)C3CC(=O)C12C",
 "7oxo3OH":  "CC(CCC=O)C1CCC2C3C(=O)CC4CC([OH])CCC4(C)C3CCC12C",
 "3oxo7OH":  "CC(CCC=O)C1CCC2C3C([OH])CC4CC(=O)CCC4(C)C3CCC12C",
 "6oxo3OH":  "CC(CCC=O)C1CCC2C3CC(=O)C4CC([OH])CCC4(C)C3CCC12C",
 "3oxo6OH":  "CC(CCC=O)C1CCC2C3CC([OH])C4CC(=O)CCC4(C)C3CCC12C",
 "CA_3_7_12": "CC(CCC=O)C1CCC2C3C([OH])CC4CC([OH])CCC4(C)C3CC([OH])C12C",
 "DCA_3_12": "CC(CCC=O)C1CCC2C3CCC4CC([OH])CCC4(C)C3CC([OH])C12C",
 "CDCA_3_7": "CC(CCC=O)C1CCC2C3C([OH])CC4CC([OH])CCC4(C)C3CCC12C",
 "3oxo": "CC(CCC=O)C1CCC2C3CCC4CC(=O)CCC4(C)C3CCC12C",
}
pats = {k: Chem.MolFromSmarts(v) for k,v in pats.items()}
res = collections.defaultdict(list)
for _, r in df.iterrows():
    m = Chem.MolFromSmiles(r.smiles)
    cls = [k for k,p in pats.items() if m.HasSubstructMatch(p)]
    if not cls: continue
    # most specific: prefer non-"3oxo" if multiple
    cl = sorted(cls, key=lambda k: k=="3oxo")[0]
    rows = [k for k in np.flatnonzero(ident == r.idx) if mode[k]==1]
    for k in rows:
        cm = np.asarray(mz[k], float); cw = np.asarray(w[k], np.float32).astype(float)
        sel = (cm>100)&(cm<380)
        cm, cw = cm[sel], cw[sel]
        if len(cm)<3: continue
        cw = cw/np.linalg.norm(cw)
        s = 0.0; used=set()
        for a,b in zip(qm, qi):
            j = np.flatnonzero(np.abs(cm-a)<0.01)
            if len(j): s += b*cw[j].max()
        res[cl].append((s, r.kind, inv_add.get(int(add[k]),'?'), r.smiles))
for cl, lst in res.items():
    lst.sort(key=lambda t:-t[0])
    sc = [x[0] for x in lst]
    print(f"{cl:10s} n={len(lst):3d} max={max(sc):.3f} median={np.median(sc):.3f} top3={[round(x,3) for x in sc[:3]]}")
    for x in lst[:2]:
        print("     ", round(x[0],3), x[1], x[2], x[3])
