"""EXP100 G-1 (mzLogic-style tie-break) on the local 0.531 lists: 294 replays (rypar, ciead, myco) + 250 Enveda NP.

Hypothesis: when the head is close, the candidate whose maximum common substructure (MCS) with the spectral analogs
explains the peaks the query shares with those analogs is the right one (mzLogic, Anal. Chem. 2024).
For each query: the analog channel's own neighbours (analog_core.neighbours: edit-path mass shifts, modified cosine,
TOP_NEIGHBOURS=12) in the NP-free training library (exp95/lib.pkl). For rank-1 and rank-2 candidates c and each
neighbour n: MCS(c, n) with rdFMCS (2 s per pair, ring matches ring); shared peaks = query peaks matched to an unshifted
neighbour peak (0.02 Da); explained = shared peaks whose m/z matches a fragment of c (1 acyclic cut or 2 cuts in one
ring, +-2 H, as [frag+H]+ / [frag-H]-, 0.01 Da) whose atoms all lie inside c's MCS match.
G1(c) = sum_n cos_n * explained/shared / sum_n cos_n over neighbours with >= 2 shared peaks.
Trigger (close head): |ICE(r1) - ICE(r2)| < 0.05 (frozen evidence). Swap r1/r2 when G1(r2) > G1(r1) + 0.10 and
both have >= 2 usable neighbours.
Control: the same with donor spectra (another query of the same panel group, nearest precursor, shifted).
Adopt: >= +3 net first places on the 294 with bootstrap 95% CI > 0, and 0 first places lost on the 250.
Output: exp100/g1.json, exp100/g1_rows.csv."""
import json, os, pickle, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'baseline/kaggle_v1/source_decoded'))
sys.path.insert(0, str(ROOT / 'exp09/runtime'))
import analog_core as ac  # noqa: E402
from metric_key import metric_key  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import rdFMCS  # noqa: E402
RDLogger.DisableLog('rdApp.*')

H, PROTON = 1.007825, 1.007276
SETS = {'rypar': ('exp03/panel', 'exp03/base531/results', 'replay_ranked.csv'),
        'ciead': ('exp03/panel/ciead', 'exp03/base531/ciead/results', 'replay_ranked.csv'),
        'myco': ('exp07/myco_panel', 'exp07/base531/results', 'replay_ranked.csv'),
        'np250': ('exp92', 'exp92/np_out', 'submission_base0531.csv')}
BLIND = {'rypar': 'exp03/panel/blind', 'ciead': 'exp03/panel/ciead/blind', 'myco': 'exp07/myco_panel/blind',
         'np250': 'exp92/np_input/blind'}
LIB = None


def mkey(s):
    try:
        return metric_key(s)
    except Exception:  # noqa: BLE001
        return None


def qspecs_of(df):
    out = {}
    for r in df.itertuples(index=False):
        m, i = ac.top_peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
        if len(m) >= 3:
            out.setdefault(r.molecule_id, []).append((r.adduct, float(r.precursor_mz), m, i))
    return out


def frags(mol, allowed):
    """masses of fragments made only of atoms in `allowed` (1 acyclic cut, or 2 cuts in the same ring)."""
    n = mol.GetNumAtoms()
    am = np.array([a.GetMass() - 0 for a in mol.GetAtoms()])
    from rdkit.Chem.Descriptors import ExactMolWt  # noqa: F401
    em = np.array([Chem.GetPeriodicTable().GetMostCommonIsotopeMass(a.GetSymbol()) + a.GetTotalNumHs() * H
                   for a in mol.GetAtoms()])
    del am
    adj = [[] for _ in range(n)]
    for b in mol.GetBonds():
        adj[b.GetBeginAtomIdx()].append((b.GetEndAtomIdx(), b.GetIdx()))
        adj[b.GetEndAtomIdx()].append((b.GetBeginAtomIdx(), b.GetIdx()))

    def comps(cut):
        seen, out = set(), []
        for s in range(n):
            if s in seen:
                continue
            st, c = [s], []
            seen.add(s)
            while st:
                u = st.pop(); c.append(u)
                for v, bi in adj[u]:
                    if bi not in cut and v not in seen:
                        seen.add(v); st.append(v)
            out.append(c)
        return out
    cuts = [{b.GetIdx()} for b in mol.GetBonds() if not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE]
    ri = mol.GetRingInfo()
    for ring in ri.BondRings():
        if len(ring) > 8:
            continue
        for i in range(len(ring)):
            for j in range(i + 2, len(ring)):
                cuts.append({ring[i], ring[j]})
    out = set()
    for cut in cuts:
        cs = comps(cut)
        if len(cs) < 2:
            continue
        for c in cs:
            if len(c) >= 2 and all(a in allowed for a in c):
                out.add(round(float(em[c].sum()), 4))
    return np.array(sorted(out))


def explained(cmol, nmol, qpk, npk, mode):
    """fraction of shared (unshifted) peaks explained by fragments of c inside MCS(c, n); None if < 2 shared."""
    sh = [m for m in qpk if np.min(np.abs(npk - m)) <= ac.FRAG_TOL]
    if len(sh) < 2:
        return None
    r = rdFMCS.FindMCS([cmol, nmol], timeout=2, ringMatchesRingOnly=True, completeRingsOnly=True,
                       atomCompare=rdFMCS.AtomCompare.CompareElements, bondCompare=rdFMCS.BondCompare.CompareOrder)
    if not r.smartsString or r.numAtoms < 3:
        return 0.0
    patt = Chem.MolFromSmarts(r.smartsString)
    match = cmol.GetSubstructMatch(patt)
    if not match:
        return 0.0
    fm = frags(cmol, set(match))
    if not len(fm):
        return 0.0
    ions = np.concatenate([fm + k * H + (PROTON if mode > 0 else -PROTON) for k in (-2, -1, 0, 1, 2)])
    ions.sort()
    hit = 0
    for m in sh:
        j = np.searchsorted(ions, m)
        d = min(abs(ions[j] - m) if j < len(ions) else 9, abs(ions[j - 1] - m) if j > 0 else 9)
        hit += d <= 0.01
    return hit / len(sh)


def g1_score(smi, nbs, qs):
    cm = Chem.MolFromSmiles(smi)
    if cm is None:
        return None, 0
    qpk = np.unique(np.concatenate([q[2] for q in qs]))
    mode = 1 if qs[0][0].endswith('+') else -1
    num = den = 0.0
    used = 0
    for s, sc, nm, d, nsmi, npk in nbs:
        nmol = Chem.MolFromSmiles(nsmi)
        if nmol is None:
            continue
        e = explained(cm, nmol, qpk, npk, mode)
        if e is None:
            continue
        num += sc * e; den += sc; used += 1
    return (num / den if den else None), used


def init():
    global LIB
    LIB = pickle.loads((ROOT / 'exp95/lib.pkl').read_bytes())
    LIB.by_adduct  # noqa: B018  (built lazily in some versions)


def work(job):
    mid, arm, qs, c1, c2 = job
    t = time.time()
    nb = ac.neighbours(LIB, qs)
    nbs = []
    for s, sc, nm, d in nb:
        rows = np.where(LIB.struct == s)[0][:3]
        npk = np.unique(np.concatenate([LIB.peaks(r)[0] for r in rows])) if len(rows) else np.array([])
        nbs.append((s, sc, nm, d, LIB.structs.smiles[s], npk))
    g1, u1 = g1_score(c1, nbs, qs)
    g2, u2 = g1_score(c2, nbs, qs)
    return dict(mid=mid, arm=arm, n_nb=len(nbs), g1=g1, g2=g2, used1=u1, used2=u2, sec=round(time.time() - t, 1))


def main():
    lim = int(os.environ.get('G1_LIMIT', '100000'))
    jobs, meta = [], {}
    for name, (lab_dir, res_dir, lst) in SETS.items():
        lab = {r['molecule_id']: r['truth_metric_key'] for r in json.loads((ROOT / lab_dir / 'labels.json').read_bytes())}
        L = pd.read_csv(ROOT / res_dir / lst, dtype=str, keep_default_na=False).set_index('molecule_id').smiles
        ev = pd.read_parquet(ROOT / res_dir / 'frozen_candidate_evidence.parquet', columns=['molecule_id', 'metric_key', 'ice'])
        ice = {(m, k): v for m, k, v in ev.itertuples(index=False)}
        panel = pd.read_parquet(ROOT / BLIND[name] / 'casmi_blind_panel.parquet')
        qs = qspecs_of(panel)
        pm = panel.groupby('molecule_id').precursor_mz.first().astype(float)
        for mid in sorted(lab)[:lim]:
            if mid not in L.index or mid not in qs:
                continue
            ss = L[mid].split(';')
            if len(ss) < 2:
                continue
            k1, k2 = mkey(ss[0]), mkey(ss[1])
            i1, i2 = ice.get((mid, k1)), ice.get((mid, k2))
            gap = abs(i1 - i2) if i1 is not None and i2 is not None and np.isfinite(i1) and np.isfinite(i2) else None
            meta[mid] = dict(set=name, group='np250' if name == 'np250' else 'p294', truth=lab[mid], k1=k1, k2=k2,
                             ice_gap=gap)
            dn = min((x for x in qs if x != mid), key=lambda x: abs(pm[x] - pm[mid]))
            dp = pm[mid] - pm[dn]
            dq = [(a, p + dp, m + dp, i) for a, p, m, i in qs[dn]]
            jobs.append((mid, 'actual', qs[mid], ss[0], ss[1]))
            jobs.append((mid, 'donor', dq, ss[0], ss[1]))
    print('jobs', len(jobs), flush=True)
    rows, t0 = [], time.time()
    with Pool(14, initializer=init) as p:
        for i, r in enumerate(p.imap_unordered(work, jobs, chunksize=2)):
            rows.append({**meta[r['mid']], **r})
            if i % 50 == 0:
                print(i, round(time.time() - t0), flush=True)
    X = pd.DataFrame(rows)
    X.to_csv(HERE / 'g1_rows.csv', index=False)
    res = {}
    rng = np.random.default_rng(9001)
    for gap_thr in (0.05, None):
        for (g, arm), x in X.groupby(['group', 'arm']):
            trig = x if gap_thr is None else x[x.ice_gap.notna() & (x.ice_gap < gap_thr)]
            ok = trig[(trig.used1 >= 2) & (trig.used2 >= 2) & trig.g1.notna() & trig.g2.notna()]
            sw = ok[ok.g2 > ok.g1 + 0.10]
            gain = int((sw.k2 == sw.truth).sum()); loss = int((sw.k1 == sw.truth).sum())
            d = np.zeros(len(x)); d[:gain] = 1; d[gain:gain + loss] = -1
            bs = [d[rng.integers(0, len(d), len(d))].sum() for _ in range(2000)]
            res[f'{g}/{arm}/gap{gap_thr}'] = dict(n=len(x), triggered=len(trig), usable=len(ok), swaps=len(sw),
                                                   gained=gain, lost=loss, net=gain - loss,
                                                   ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    (HERE / 'g1.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
