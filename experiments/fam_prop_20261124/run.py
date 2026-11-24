"""FAM-PROP: in-test family propagation with realistic (library-identified) parents. Question, data, metrics and the
pre-registered gate are in PROTOCOL.txt (written before this script ran).

    .venv/Scripts/python.exe tools/run_experiment.py fam_prop_20261124 --tag realistic
Read-only: data/train.parquet, Codex's R10b panel (experiments/r10b_external_np_0501, read-only) and the private R10b
list table of GEN-INSERT. Writes metrics.json, np_examples.csv and r10b_audit.csv into the run folder.
"""
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdChemReactions

RDLogger.DisableLog('rdApp.*')
SEED = int(os.environ.get('CASMI_SEED', '0'))
RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', Path(__file__).parent / 'results'))
RUN_DIR.mkdir(parents=True, exist_ok=True)
ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / 'data' / 'train.parquet'
RP = ROOT / 'experiments' / 'r10b_external_np_0501'
RO = RP / 'outputs' / 'raw0501_runpod_l40s_fp16_empty_pool_v2'
GI = ROOT / 'experiments' / 'gen_insert_20261123'
T0 = time.time()

LIB_PPM, LIB_COS, LIB_MIN = 10.0, 0.80, 4          # parent identification (as the external-library overlay)
EDGE_COS, EDGE_MIN, EDGE_PPM = 0.70, 6, 5.0         # test-to-test edges
PROD_PPM = 5.0                                      # products vs the target's neutral mass
TOL = 0.01                                          # Da, peak matching

H2O = 18.010565
AD = {'[M+H]+': 1.007276, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823, '[M+K]+': 38.963158,
      '[M-H2O+H]+': 1.007276 - H2O, '[M-2H2O+H]+': 1.007276 - 2 * H2O,
      '[M-H]-': -1.007276, '[M+CH2O2-H]-': 46.005479 - 1.007276, '[M+Cl]-': 34.969402, '[M-H2O-H]-': -1.007276 - H2O}
DELTAS = {'O': 15.994915, 'CH2': 14.015650, 'CH2O': 30.010565, 'hexose': 162.052824, 'deoxyhexose': 146.057909,
          'pentose': 132.042259, 'glucuronide': 176.032088, 'acetyl': 42.010565, 'H2': 2.015650}

HEX, DHEX, PEN, GLA = 'C1OC(CO)C(O)C(O)C1O', 'C1OC(C)C(O)C(O)C1O', 'C1OCC(O)C(O)C1O', 'C1OC(C(=O)O)C(O)C(O)C1O'
SM = {
    'hydroxylation_ar': '[cH:1]>>[c:1]O', 'hydroxylation_al': '[CX4;!H0:1]>>[C:1]O', 'O_methylation': '[OX2H1:1]>>[O:1]C',
    'N_methylation': '[NX3;H1,H2;!$(NC=O):1]>>[N:1]C', 'methoxylation_ar': '[cH:1]>>[c:1]OC', 'O_hexosylation': f'[OX2H1:1]>>[O:1]{HEX}',
    'O_deoxyhexosylation': f'[OX2H1:1]>>[O:1]{DHEX}', 'O_pentosylation': f'[OX2H1:1]>>[O:1]{PEN}', 'O_glucuronidation': f'[OX2H1:1]>>[O:1]{GLA}',
    'O_acetylation': '[OX2H1:1]>>[O:1]C(C)=O', 'hydrogenation': '[C:1]=[C:2]>>[C:1][C:2]',
    'dehydroxylation_ar': '[c:1]-[OX2H1]>>[c:1]', 'dehydroxylation_al': '[CX4:1]-[OX2H1]>>[C:1]', 'O_demethylation': '[O:1]-[CH3]>>[O:1]',
    'N_demethylation': '[N:1]-[CH3]>>[N:1]', 'demethoxylation_ar': '[c:1]-[OX2]-[CH3]>>[c:1]',
    'O_dehexosylation': '[O:1]-[CH1]1-[O]-[CH1](-[CH2]-[OH])-[CH1](-[OH])-[CH1](-[OH])-[CH1]1-[OH]>>[O:1]',
    'O_dedeoxyhexosylation': '[O:1]-[CH1]1-[O]-[CH1](-[CH3])-[CH1](-[OH])-[CH1](-[OH])-[CH1]1-[OH]>>[O:1]',
    'O_depentosylation': '[O:1]-[CH1]1-[O]-[CH2]-[CH1](-[OH])-[CH1](-[OH])-[CH1]1-[OH]>>[O:1]',
    'O_deglucuronidation': '[O:1]-[CH1]1-[O]-[CH1](-C(=O)-[OH])-[CH1](-[OH])-[CH1](-[OH])-[CH1]1-[OH]>>[O:1]',
    'O_deacetylation': '[O:1]-C(=O)-[CH3]>>[O:1]',
}
RX = {k: rdChemReactions.ReactionFromSmarts(v) for k, v in SM.items()}
for r in RX.values():
    r.Initialize()


def ik14(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    return Chem.MolToInchiKey(m)[:14] if m is not None else None


_E = {}


def edits(smi):
    """All one-step products of the edit table: ik14 -> (edit, monoisotopic mass)."""
    if smi in _E:
        return _E[smi]
    out = {}
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is not None:
        for name, r in RX.items():
            try:
                prods = r.RunReactants((m,), maxProducts=400)
            except Exception:
                continue
            for p in prods:
                x = p[0]
                try:
                    Chem.SanitizeMol(x)
                    k = Chem.MolToInchiKey(x)[:14]
                    if k and k not in out:
                        out[k] = (name, Descriptors.ExactMolWt(x))
                except Exception:
                    pass
    _E[smi] = out
    return out


def peaks(mz, it, top=150):
    mz, it = np.asarray(mz, float), np.sqrt(np.clip(np.asarray(it, float), 0, None))
    if len(mz) == 0:
        return None
    o = np.argsort(-it)[:top]
    mz, it = mz[o], it[o]
    n = np.linalg.norm(it)
    return (mz, it / n) if n > 0 else None


def match(A, B, shift=None):
    """Cosine with one-to-one greedy matching (optionally also precursor-shifted: modified cosine). -> (score, n)."""
    (ma, ia), (mb, ib) = A, B
    cand = []
    for s in ((0.0,) if shift is None or abs(shift) <= TOL else (0.0, shift)):
        d = np.abs(ma[:, None] - (mb[None, :] + s))
        ii, jj = np.nonzero(d <= TOL)
        cand += [(ia[x] * ib[y], x, y) for x, y in zip(ii, jj)]
    cand.sort(reverse=True)
    ua, ub, tot = set(), set(), 0.0
    for v, x, y in cand:
        if x in ua or y in ub:
            continue
        ua.add(x); ub.add(y); tot += v
    return tot, len(ua)


def merged(g):
    """One spectrum per polarity: union of all spectra, 0.01 Da bins, max sqrt intensity, top 150; plus the median precursor."""
    out = {}
    for pol, gg in g.groupby('pol'):
        mz = np.concatenate([np.asarray(x, float) for x in gg.ms2_mzs])
        it = np.concatenate([np.asarray(x, float) for x in gg.ms2_normalized_intensities])
        if len(mz) == 0:
            continue
        df = pd.DataFrame({'b': np.round(mz, 2), 'mz': mz, 'i': it}).sort_values('i', ascending=False).drop_duplicates('b')
        p = peaks(df.mz.values, df.i.values)
        if p is not None:
            out[pol] = (p, float(gg.precursor_mz.median()))
    return out


def neutral_masses(df):
    d = df[df.adduct.isin(AD)].copy()
    d['neutral'] = d.precursor_mz - d.adduct.map(AD)
    return d.groupby('mol').neutral.median().to_dict()


def edges(mols, spec, mass):
    """A -> B edges: exact edit delta (either sign) within EDGE_PPM, modified cosine >= EDGE_COS with >= EDGE_MIN peaks."""
    out = []
    ms = np.array([mass.get(m, np.nan) for m in mols])
    dl = np.array(list(DELTAS.values()))
    for i, a in enumerate(mols):
        if np.isnan(ms[i]):
            continue
        for j, b in enumerate(mols):
            if i == j or np.isnan(ms[j]):
                continue
            d = abs(ms[j] - ms[i])
            if not (np.abs(d - dl) <= ms[j] * EDGE_PPM * 1e-6).any():
                continue
            best = (0.0, 0)
            for pol in spec.get(a, {}):
                if pol in spec.get(b, {}):
                    (pa, pra), (pb, prb) = spec[a][pol], spec[b][pol]
                    best = max(best, match(pa, pb, shift=pra - prb))
            if best[0] >= EDGE_COS and best[1] >= EDGE_MIN:
                out.append((a, b, best[0], best[1]))
    return out


def products(parent, target_mass):
    if not parent:
        return {}
    pk = ik14(parent)
    return {k: v[0] for k, v in edits(parent).items() if k != pk and abs(v[1] - target_mass) <= target_mass * PROD_PPM * 1e-6}


def err_rr(hit, n):
    if not hit or n == 0:
        return 0.0
    if n <= 4:
        return float(np.mean([1.0 / r for r in range(2, 2 + n)]))
    return (4.0 / n) * float(np.mean([1.0 / r for r in range(2, 6)]))


def propagate(mols, E, parent_of, truth, mass, in_list=None):
    """Union of products per target; returns one row per target that has at least one edge with a parent."""
    rows = []
    by_b = {}
    for a, b, c, n in E:
        if parent_of.get(a):
            by_b.setdefault(b, []).append((a, c, n))
    for b, src in by_b.items():
        cands = {}
        for a, c, n in src:
            for k, e in products(parent_of[a], mass[b]).items():
                if in_list is not None and k in in_list.get(b, set()):
                    continue
                cands.setdefault(k, e)
        hit = truth.get(b) in cands
        rows.append(dict(mol=b, n_edges=len(src), best_cos=max(c for _, c, _ in src), set_size=len(cands), hit=bool(hit),
                         edit=cands.get(truth.get(b)), err=err_rr(hit, len(cands))))
    return pd.DataFrame(rows, columns=['mol', 'n_edges', 'best_cos', 'set_size', 'hit', 'edit', 'err'])


def summarize(df, n_total):
    fired = df[df.set_size > 0]
    hits = fired[fired.hit]
    small = hits[hits.set_size <= 4]
    return dict(targets_with_edge=int(len(df)), fired=int(len(fired)), hits=int(len(hits)), hits_set_le4=int(len(small)),
                precision=round(float(len(hits) / len(fired)), 4) if len(fired) else None,
                sum_expected_rr=round(float(fired.err.sum()), 3), expected_rr_per_molecule=round(float(fired.err.sum() / n_total), 5),
                set_size_median=float(fired.set_size.median()) if len(fired) else None,
                hit_set_sizes=sorted(int(x) for x in hits.set_size), edits=dict(Counter(hits.edit.dropna())))


def main():
    metrics = dict(params=dict(LIB_PPM=LIB_PPM, LIB_COS=LIB_COS, LIB_MIN=LIB_MIN, EDGE_COS=EDGE_COS, EDGE_MIN=EDGE_MIN, EDGE_PPM=EDGE_PPM, PROD_PPM=PROD_PPM, TOL=TOL))
    # ---------------- NP examples
    cols = ['ingest_lib', 'inchikey14', 'normalized_smiles', 'ionization_mode', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
    q = pq.read_table(TRAIN, columns=cols, filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas()
    q['mol'], q['pol'] = q.inchikey14, q.ionization_mode
    mols = sorted(q.mol.unique())
    truth = {m: m for m in mols}
    smiles = q.drop_duplicates('mol').set_index('mol').normalized_smiles.to_dict()
    print('np examples', len(mols), 'spectra', len(q), flush=True)

    # library candidates: same adduct, precursor within LIB_PPM, every train source except the NP examples
    pf = pq.ParquetFile(TRAIN)
    light = pf.read(columns=['ingest_lib', 'inchikey14', 'normalized_smiles', 'adduct', 'precursor_mz']).to_pandas()
    light['row'] = np.arange(len(light))
    lib = light[light.ingest_lib != 'enveda-np-examples']
    need, pairs = set(), []
    for ad, g in lib.groupby('adduct'):
        qq = q[q.adduct == ad]
        if qq.empty:
            continue
        g = g.sort_values('precursor_mz')
        pm = g.precursor_mz.values
        for qi, r in qq.iterrows():
            lo, hi = np.searchsorted(pm, [r.precursor_mz * (1 - LIB_PPM * 1e-6), r.precursor_mz * (1 + LIB_PPM * 1e-6)])
            rows = g.row.values[lo:hi]
            need.update(rows.tolist())
            pairs += [(qi, int(x)) for x in rows]
    print('library pairs', len(pairs), 'library spectra to read', len(need), f'{time.time() - T0:.0f}s', flush=True)
    need = np.array(sorted(need))
    spec_lib = {}
    off = 0
    for rg in range(pf.num_row_groups):
        n = pf.metadata.row_group(rg).num_rows
        sel = need[(need >= off) & (need < off + n)]
        if len(sel):
            t = pf.read_row_group(rg, columns=['ms2_mzs', 'ms2_normalized_intensities']).take(pa_idx(sel - off))
            mzs, its = t.column(0).to_pylist(), t.column(1).to_pylist()
            for k, row in enumerate(sel):
                spec_lib[int(row)] = peaks(mzs[k], its[k])
        off += n
    qspec = {qi: peaks(r.ms2_mzs, r.ms2_normalized_intensities) for qi, r in q.iterrows()}
    best = {}
    for qi, row in pairs:
        A, B = qspec.get(qi), spec_lib.get(row)
        if A is None or B is None:
            continue
        c, n = match(A, B)
        if c >= LIB_COS and n >= LIB_MIN:
            m = q.at[qi, 'mol']
            if m not in best or c > best[m][0]:
                best[m] = (c, row)
    parent_real = {m: light.at[row, 'normalized_smiles'] for m, (c, row) in best.items()}
    correct = sum(light.at[row, 'inchikey14'] == m for m, (c, row) in best.items())
    print('identified parents', len(parent_real), 'correct', correct, f'{time.time() - T0:.0f}s', flush=True)
    metrics['np_parents'] = dict(identified=len(parent_real), correct=int(correct), of=len(mols))

    spec = {m: merged(g) for m, g in q.groupby('mol')}
    mass = neutral_masses(q)
    E = edges(mols, spec, mass)
    print('edges', len(E), f'{time.time() - T0:.0f}s', flush=True)
    metrics['np_edges'] = dict(edges=len(E), targets=len({b for _, b, _, _ in E}))
    out = {}
    for name, par in (('realistic', parent_real), ('oracle', smiles)):
        df = propagate(mols, E, par, truth, mass)
        df.to_csv(RUN_DIR / f'np_examples_{name}.csv', index=False)
        out[name] = summarize(df, len(mols))
        print(name, out[name], flush=True)
    metrics['np'] = out
    g = out['realistic']
    metrics['gate_np'] = dict(hits_set_le4=g['hits_set_le4'], precision=g['precision'],
                              passes=bool(g['hits_set_le4'] >= 10 and (g['precision'] or 0) >= 0.20))

    # ---------------- R10b false-fire audit (real 0.501 lists; confident parents)
    lab = pd.DataFrame(json.load(open(RP / 'panel' / 'labels' / 'all_labels.json', encoding='utf-8'))).set_index('molecule_id')
    L = pd.read_parquet(GI / 'private' / 'lists_R.parquet').sort_values(['molecule_id', 'pos'])
    lists = {m: g for m, g in L.groupby('molecule_id')}
    rq = pd.read_parquet(RP / 'panel' / 'inference' / 'queries.parquet')
    rq['mol'] = rq.molecule_id
    rq['pol'] = np.where(rq.adduct.str.endswith('+'), 'positive', 'negative')
    ev = pd.read_parquet(RO / 'final_candidate_evidence.parquet', columns=['molecule_id', 'library_max'])
    lm = ev.groupby('molecule_id').library_max.max().to_dict()
    pre = dict(pd.read_csv(RO / 'submission_pre_apex_extlib.csv', dtype=str, keep_default_na=False).values)
    rmols = sorted(lists)
    conf = {}
    for m in rmols:
        lead = lists[m].smiles.iloc[0]
        if lm.get(m, 0.0) >= 0.85 or pre.get(m, lead).split(';')[0] != lead:
            conf[m] = lead
    rtruth = {m: lab.loc[m, 'key'] for m in rmols}
    in_list = {m: set(lists[m].ik14) for m in rmols}
    rspec = {m: merged(g) for m, g in rq.groupby('mol')}
    rmass = neutral_masses(rq)
    RE = edges(rmols, rspec, rmass)
    rdf = propagate(rmols, RE, conf, rtruth, rmass, in_list=in_list)
    rdf.to_csv(RUN_DIR / 'r10b_audit.csv', index=False)
    fired = int((rdf.set_size > 0).sum()) if len(rdf) else 0
    metrics['r10b'] = dict(lists=len(rmols), confident_parents=len(conf), edges=len(RE), fired=fired,
                           fires_per_100=round(100.0 * fired / len(rmols), 3), hits=int(rdf.hit.sum()) if len(rdf) else 0,
                           passes=bool(100.0 * fired / len(rmols) <= 1.0))
    print('r10b', metrics['r10b'], flush=True)
    metrics['passes_all'] = bool(metrics['gate_np']['passes'] and metrics['r10b']['passes'])
    metrics['seconds'] = round(time.time() - T0, 1)
    (RUN_DIR / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(json.dumps(metrics, indent=1))


def pa_idx(a):
    import pyarrow as pa
    return pa.array(np.asarray(a, dtype=np.int64))


if __name__ == '__main__':
    main()
