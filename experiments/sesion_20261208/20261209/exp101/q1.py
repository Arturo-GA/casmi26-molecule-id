"""EXP101 Q-1 (offline proxy of a class-3 panel): queries whose truth T sits in the 0.532 list before VT and is a
one-step derivative of another candidate P of that list (formula difference in a table of common one-step transforms
and Tanimoto(T, P) >= 0.5). Masking: T is removed from the pipeline list and handed to the VT channel instead, with
channel score s_T = (fz_T - window mean) / window sd + median route prior of that molecule's VT candidates (fz_T is the
VT scorer's own value for T, kept in tower_fz). The VT channel is NOT re-run (that would mean running the public
pipeline code on this PC): this is a proxy for where T would land under each merge rule. Control: the same queries
unmasked (T stays in the pipeline list). Metrics: recall of T in ranks 1 / <=8 / <=25 and MRR, per rule."""
import json, re, sys
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, r'C:\Users\MSI\AppData\Local\Temp\claude\s\265657665645\scratchpad')
import vt_core  # noqa: E402
import p7  # noqa: E402

W = ROOT / 'exp100/out/w_base'
R = json.loads((W / 'vt_lists.json').read_text())
sub = pd.read_csv(W / 'submission_before_vt.csv', dtype=str, keep_default_na=False)
lm = pd.read_parquet(W / 'frozen_candidate_evidence.parquet', columns=['molecule_id', 'library_max']).groupby('molecule_id').library_max.max().to_dict()
pr = dict(pd.read_csv(W / 'submission_pre_apex_extlib.csv', dtype=str, keep_default_na=False).values)
cur = dict(pd.read_csv(W / 'submission_pre_uniq.csv', dtype=str, keep_default_na=False).values)
te = pd.read_parquet(ROOT / 'exp98/in607/blind/casmi_blind_panel.parquet', columns=['molecule_id', 'ionization_mode'])
po = te.assign(p=te.ionization_mode.astype(str).str.lower().str.startswith('pos')).groupby('molecule_id').p.all().to_dict()
rest = {str(m) for m, x in zip(sub.molecule_id, sub.smiles) if not lm.get(m, 0.0) >= 0.825 and pr.get(m, x).split(';')[0] == cur.get(m, x).split(';')[0] and bool(po.get(m, False))}

TF = ['O', 'CH2', 'H2', 'C2H2O', 'C6H10O5', 'C6H8O6', 'SO3', 'H2O', 'CO2', 'NH', 'CO', 'C5H8', 'C2H4', 'CH2O', 'NH3', 'O2', 'CH4', 'C4H6O5', 'C3H2O3', 'C9H6O2', 'C7H4O']


def fdict(f):
    d = Counter()
    for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', f or ''):
        d[el] += int(n) if n else 1
    return d


TFD = [fdict(t) for t in TF]


def one_step(fa, fb):
    a, b = fdict(fa), fdict(fb)
    diff = {k: a[k] - b[k] for k in set(a) | set(b) if a[k] != b[k]}
    for t in TFD:
        if diff == dict(t) or diff == {k: -v for k, v in t.items()}:
            return True
    return False


def info(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None, None
    return CalcMolFormula(m), AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048)


BASE = {'mode': 'score', 'c': 1.0, 'c1': 1.5, 'pmin': 1, 'kmax': 1, 'fill': [3, 8], 'cmp1': True}
RULES = {'base': (BASE, True), 'c05': (dict(BASE, c=0.5, c1=1.0), True), 'c0': (dict(BASE, c=0.0, c1=0.5), True),
         'k2': (dict(BASE, kmax=2), True), 'fill12': (dict(BASE, fill=[3, 12]), True), 'all': (BASE, False),
         'c05_all': (dict(BASE, c=0.5, c1=1.0), False), 'c1lo': (dict(BASE, c1=0.5), True)}

ALL = True   # every query whose truth is in the list: "if T were missing from the pool and the VT tier produced it"
elig = []
for m, x in zip(sub.molecule_id, sub.smiles):
    if m not in p7.LAB or str(m) not in R:
        continue
    d = R[str(m)]; L = [t for t in x.split(';') if t][:25]
    t = p7.LAB[m][0]; K = [p7.mk(s) for s in L]
    if t not in K or len(d.get('tower_keys') or []) != len(L) or not d['smiles']:
        continue
    i = K.index(t)
    if d['tower_fz'][i] is None:
        continue
    ft, fpt = info(L[i])
    if ft is None:
        continue
    par = ALL   # the pipeline lists are isomer lists (one formula), so a one-step parent is never in the same list
    for j, s in ([] if ALL else enumerate(L)):
        if j == i:
            continue
        fj, fpj = info(s)
        if fj and one_step(ft, fj) and DataStructs.TanimotoSimilarity(fpt, fpj) >= 0.5:
            par = True; break
    if par:
        elig.append((m, i, L, d))
print('eligible (truth = one-step derivative of another list member):', len(elig), Counter(p7.LAB[m][1] for m, *_ in elig),
      '| in VT stratum:', sum(str(m) not in rest for m, *_ in elig), flush=True)


def place(rule, use_strat, L, d, m, masked, i):
    if use_strat and str(m) in rest:
        return [x for j, x in enumerate(L) if not (masked and j == i)]
    if not masked:
        return vt_core.merge(L, d, rule)
    dd = dict(d)
    L2 = [x for j, x in enumerate(L) if j != i]
    dd['tower_keys'] = [k for j, k in enumerate(d['tower_keys']) if j != i]
    dd['tower_fz'] = [f for j, f in enumerate(d['tower_fz']) if j != i]
    sT = (d['tower_fz'][i] - d['fz_mean']) / (d['fz_sd'] or 1.0) + float(np.median(d['prior']))
    tk = d['tower_keys'][i]
    sm, ks, ss = list(d['smiles']), list(d['keys']), list(d['s'])
    pos = next((j for j, v in enumerate(ss) if sT > v), len(ss))
    sm.insert(pos, L[i]); ks.insert(pos, tk); ss.insert(pos, sT)
    dd['smiles'], dd['keys'], dd['s'] = sm[:50], ks[:50], ss[:50]
    return vt_core.merge(L2, dd, rule)


rng = np.random.default_rng(7)
rows = {}
for name, (rule, st) in RULES.items():
    for masked in (True, False):
        rr = []
        for m, i, L, d in elig:
            out = place(rule, st, L, d, m, masked, i)
            rr.append(p7.rr([p7.mk(s) for s in out], p7.LAB[m][0]))
        rr = np.array(rr); rows[(name, masked)] = rr
for name in RULES:
    for masked in (True, False):
        rr = rows[(name, masked)]; d0 = rr - rows[('base', masked)]
        print(f"{name:8s} {'masked ' if masked else 'control'} MRR {rr.mean():.4f} top1 {(rr == 1).mean():.3f} top8 {(rr >= 1/8).mean():.3f} "
              f"top25 {(rr > 0).mean():.3f} | d vs base {d0.mean():+.4f} {p7.ci(d0, rng)}", flush=True)
