"""EXTLIB-MB: arreglo de la masa de MassBank en la fuente B de ExtLib (ver PROTOCOL.txt).

Replica la decision de la capa ExtLib de la base 0,509 (ishan/cell_29) con la fuente B sola, en tres brazos: B0 tal cual
(exact_mass), B1 masa monoisotopica del SMILES, B2 progenitor estandarizado. Ejemplos NP + auditoria en enveda-180."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / 'a2_diez_aductos_20261124'))
import common as C  # noqa: E402
import gates as G  # noqa: E402

T0 = time.time()
RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', HERE / 'results'))
RUN_DIR.mkdir(parents=True, exist_ok=True)
SEED = int(os.environ.get('CASMI_SEED', '0'))
MB = C.ROOT / '.cache/r80_polarity/recovery_v1/mounts/casmi-2026-spectral-library-massbankharmonized/spectra.parquet'
TAU, TIER2, K_PEAKS = 0.80, 0.72, 4
ARMS = ('B0', 'B1', 'B2')
PEAK_COLS = ['ingest_lib', 'inchikey14', 'normalized_smiles', 'adduct', 'ionization_mode', 'precursor_mz', 'ms2_mzs',
             'ms2_normalized_intensities']


def log(msg):
    print(f'[{time.time() - T0:7.1f}s] {msg}', flush=True)


def ik14(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return None
    try:
        return Chem.MolToInchiKey(m)[:14]
    except Exception:
        return None


def cosine(qm, qi, rm, ri, tol=0.015):
    """cell_29 calc_cosine."""
    if len(qm) == 0 or len(rm) == 0:
        return 0.0, 0
    qa, ra = np.sqrt(qi), np.sqrt(ri)
    qa, ra = qa / (np.linalg.norm(qa) + 1e-12), ra / (np.linalg.norm(ra) + 1e-12)
    j0, j1 = np.searchsorted(rm, qm - tol, 'left'), np.searchsorted(rm, qm + tol, 'right')
    pairs = [(qa[i] * ra[j], i, j) for i in range(len(qm)) for j in range(j0[i], j1[i])]
    if not pairs:
        return 0.0, 0
    pairs.sort(reverse=True)
    ui, uj, s, n = set(), set(), 0.0, 0
    for p, i, j in pairs:
        if i in ui or j in uj:
            continue
        ui.add(i); uj.add(j); s += p; n += 1
    return float(s), n


def load_refs():
    mb = pd.read_parquet(MB, columns=['smiles', 'exact_mass', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset'])
    mb = mb[(~mb.is_casmi_subset.astype(bool)) & mb.smiles.notna()].reset_index(drop=True)
    mz, it = [], []
    keep = []
    for i, (a, b) in enumerate(zip(mb.mzs, mb.intensities)):
        a, b = np.asarray(a, float), np.asarray(b, float)
        ok = (a > 0) & (b > 0)
        if ok.sum() < 3:
            continue
        o = np.argsort(a[ok])
        mz.append(a[ok][o]); it.append(b[ok][o]); keep.append(i)
    mb = mb.loc[keep].drop(columns=['mzs', 'intensities']).reset_index(drop=True)
    mb['mz'], mb['it'] = mz, it
    mb['mode'] = np.where(mb.ion_mode.astype(str).str.lower().str.contains('pos'), 1, -1)
    lfc, unc = rdMolStandardize.LargestFragmentChooser(), rdMolStandardize.Uncharger()
    info = {}
    for s in mb.smiles.unique():
        m = Chem.MolFromSmiles(s)
        if m is None:
            info[s] = (np.nan, None, np.nan, None, None)
            continue
        full_mass, full_key = Descriptors.ExactMolWt(m), ik14(s)
        try:
            p = unc.uncharge(lfc.choose(m))
            ps = Chem.MolToSmiles(p)
            pm, pk = Descriptors.ExactMolWt(p), Chem.MolToInchiKey(p)[:14]
        except Exception:
            ps, pm, pk = None, np.nan, None
        info[s] = (full_mass, full_key, pm, ps, pk)
    mb['full_mass'] = mb.smiles.map(lambda s: info[s][0])
    mb['full_key'] = mb.smiles.map(lambda s: info[s][1])
    mb['parent_mass'] = mb.smiles.map(lambda s: info[s][2])
    mb['parent_smiles'] = mb.smiles.map(lambda s: info[s][3])
    mb['parent_key'] = mb.smiles.map(lambda s: info[s][4])
    arms = {}
    spec = {'B0': ('exact_mass', 'smiles', 'full_mass', 'full_key'),
            'B1': ('full_mass', 'smiles', 'full_mass', 'full_key'),
            'B2': ('parent_mass', 'parent_smiles', 'parent_mass', 'parent_key')}
    for arm, (pcol, scol, vcol, kcol) in spec.items():
        d = mb[mb[pcol].notna() & mb[scol].notna()].copy()
        d['prec'] = d[pcol].astype(float) + G.MB_PROTON * d['mode']
        per_mode = {}
        for mode in (1, -1):
            dd = d[d['mode'] == mode].sort_values('prec', kind='stable')
            per_mode[mode] = dict(P=dd.prec.to_numpy(float), mz=list(dd.mz), it=list(dd.it), smi=dd[scol].to_numpy(),
                                  vmass=dd[vcol].to_numpy(float), key=dd[kcol].to_numpy())
        arms[arm] = per_mode
    log(f'MassBank B: {len(mb)} filas utilizables, exact_mass distinta de la del SMILES (>0,01 Da) en '
        f'{int(((mb.exact_mass.astype(float) - mb.full_mass).abs() > 0.01).sum())}')
    return arms, len(mb)


def load_queries(df):
    d = C.with_convention(df, 'hidden')
    mols = {}
    for key, g in d.groupby('inchikey14', sort=False):
        qs = []
        for _, s in g.iterrows():
            m, it = np.asarray(s.ms2_mzs, float), np.asarray(s.ms2_normalized_intensities, float)
            ok = (m > 0) & (it > 0) & (m <= s.prec + 0.5)
            o = np.argsort(m[ok])
            qs.append(dict(mode=1 if s.pos else -1, prec=float(s.prec), mz=m[ok][o], it=it[ok][o]))
        mols[key] = dict(queries=qs, M_veto=G.veto_mass(g), truth_key=ik14(g.normalized_smiles.iloc[0]),
                         truth_k14_col=key, adducts='|'.join(sorted(set(g.adduct))))
    return mols


def decide(mol, arm):
    best = (0.0, 0, None, None, np.nan)
    reach = False
    for q in mol['queries']:
        R = arm[q['mode']]
        tol = q['prec'] * 10e-6 + 0.002
        lo, hi = np.searchsorted(R['P'], q['prec'] - tol, 'left'), np.searchsorted(R['P'], q['prec'] + tol, 'right')
        for j in range(lo, hi):
            if R['key'][j] == mol['truth_key']:
                reach = True
            c, n = cosine(q['mz'], q['it'], R['mz'][j], R['it'][j])
            if n >= K_PEAKS and c > best[0]:
                best = (c, n, R['smi'][j], R['key'][j], R['vmass'][j])
    c, n, smi, key, vm = best
    out = dict(best_cos=round(c, 4), matched=n, match_key=key, reachable=reach, action='none', tier=0, correct=False)
    if smi is not None and c >= min(TAU, TIER2):
        if G.veto_rejects(vm, mol['M_veto']) if np.isfinite(vm) else False:
            out['action'] = 'blocked'
        else:
            out['action'] = 'promote'
            out['tier'] = 1 if c >= TAU else 2
            out['correct'] = key is not None and key == mol['truth_key']
    return out


def run_panel(mols, arms, name):
    rows = []
    for k, mol in mols.items():
        for a in ARMS:
            r = decide(mol, arms[a])
            r.update(inchikey14=k, arm=a, adducts=mol['adducts'])
            rows.append(r)
    df = pd.DataFrame(rows)
    log(f'{name}: {len(mols)} moleculas')
    return df


def summarize(df):
    out = {}
    for a, g in df.groupby('arm'):
        p = g[g.action == 'promote']
        out[a] = dict(molecules=int(len(g)), reachable=int(g.reachable.sum()), promotions=int(len(p)),
                      correct_tier1=int((p.correct & (p.tier == 1)).sum()), correct_tier2=int((p.correct & (p.tier == 2)).sum()),
                      wrong_tier1=int((~p.correct & (p.tier == 1)).sum()), wrong_tier2=int((~p.correct & (p.tier == 2)).sum()),
                      blocked=int((g.action == 'blocked').sum()))
    return out


def changes(df, a, b='B0'):
    x = df[df.arm == b].set_index('inchikey14')
    y = df[df.arm == a].set_index('inchikey14')
    j = x.join(y, lsuffix='_0', rsuffix='_1')
    k0, k1 = j.match_key_0.fillna(''), j.match_key_1.fillna('')     # NaN != NaN would list every unmatched molecule
    ch = j[(j.action_0 != j.action_1) | ((k0 != k1) & (j.action_0 == 'promote')) | (j.tier_0 != j.tier_1)]
    cols = ['adducts_0', 'action_0', 'tier_0', 'correct_0', 'best_cos_0', 'action_1', 'tier_1', 'correct_1', 'best_cos_1']
    return ch[cols].reset_index().to_dict(orient='records')


def main():
    log(f'semilla {SEED}; salida {RUN_DIR}')
    arms, n_refs = load_refs()
    npx = pq.read_table(C.ROOT / 'data/train.parquet', columns=PEAK_COLS,
                        filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas()
    npx = C._finish(npx)
    mol_np = load_queries(npx)
    res_np = run_panel(mol_np, arms, 'ejemplos NP')
    keys = pq.read_table(C.ROOT / 'data/train.parquet', columns=['ingest_lib', 'inchikey14'],
                         filters=[('ingest_lib', '=', 'enveda-180')]).to_pandas().inchikey14.drop_duplicates()
    sample = set(keys.sample(2000, random_state=SEED))
    e = pq.read_table(C.ROOT / 'data/train.parquet', columns=PEAK_COLS,
                      filters=[('ingest_lib', '=', 'enveda-180'), ('inchikey14', 'in', sorted(sample))]).to_pandas()
    e = C._finish(e)
    mol_e = load_queries(e)
    res_e = run_panel(mol_e, arms, 'enveda-180 (auditoria)')
    s_np, s_e = summarize(res_np), summarize(res_e)
    dec = {}
    for a in ('B1', 'B2'):
        dc = (s_np[a]['correct_tier1'] + s_np[a]['correct_tier2']) - (s_np['B0']['correct_tier1'] + s_np['B0']['correct_tier2'])
        dw = (s_np[a]['wrong_tier1'] + s_np[a]['wrong_tier2']) - (s_np['B0']['wrong_tier1'] + s_np['B0']['wrong_tier2'])
        ew = ((s_e[a]['wrong_tier1'] + s_e[a]['wrong_tier2']) - (s_e['B0']['wrong_tier1'] + s_e['B0']['wrong_tier2'])) / len(mol_e) * 100
        dec[a] = dict(np_delta_correct=int(dc), np_delta_wrong=int(dw), e180_delta_wrong_per_100=round(ew, 3),
                      passes=bool(dc >= 1 and dw <= dc and ew <= 0.5))
    passing = [a for a in ('B1', 'B2') if dec[a]['passes']]
    if len(passing) == 2:
        sc = {a: dec[a]['np_delta_correct'] - dec[a]['np_delta_wrong'] for a in passing}
        chosen = 'B1' if sc['B1'] >= sc['B2'] else 'B2'
    else:
        chosen = passing[0] if passing else None
    metrics = dict(np_examples=s_np, enveda180_audit=s_e, decision=dec, chosen=chosen,
                   np_changes_B1=changes(res_np, 'B1'), np_changes_B2=changes(res_np, 'B2'),
                   e180_changes_B1=changes(res_e, 'B1'), e180_changes_B2=changes(res_e, 'B2'),
                   massbank_rows=n_refs, e180_molecules=len(mol_e), seed=SEED, seconds=round(time.time() - T0, 1))
    res_np.to_csv(RUN_DIR / 'np_decisions.csv', index=False)
    res_e.to_csv(RUN_DIR / 'e180_decisions.csv', index=False)
    (RUN_DIR / 'metrics.json').write_text(json.dumps(metrics, indent=1, ensure_ascii=False, default=str), encoding='utf-8')
    log('NP: ' + json.dumps(s_np))
    log('e180: ' + json.dumps(s_e))
    log('decision: ' + json.dumps(dec) + f' elegido: {chosen}')


if __name__ == '__main__':
    main()
