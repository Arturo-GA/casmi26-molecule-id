"""Independent check of the R35 mass conversion, window coverage and pool composition.

What it verifies, without reading any R35 result:
 A) R35's adduct shift table (from r35 inputs/query_manifest.json) against an own monoisotopic table.
 B) R35's stored neutral masses (inputs/{panel}_observed.npz) against an own recomputation from
    precursor_mz + adduct index, i.e. the adduct index -> adduct string mapping as well.
 C) ppm error of every view's implied neutral mass against the TRUE identity mass of the query
    (R32 training_identities.mass), per adduct, and the resulting per-query window coverage at
    10/20/30 ppm -- an independent prediction of R35's window-coverage metric.
 D) float32 vs float64 precursor: does the admitted/rejected decision change for any query.
 E) Pool composition: representations and distinct connectivity labels inside each query's union
    window over an own union catalogue (train accepted rows with RDKit mass/formula + COCONUT
    accepted rows with published mass/formula), split into same-true-formula and other-formula.
 F) Views beyond 20 ppm: explained by a 13C isotope precursor or by another admitted adduct.

Needs train_rejected.parquet / coconut_rejected.parquet from audit_coconut_structures.py.
usage: python -I audit_window_recovery.py [project_root]
writes: counts_window_recovery.json   (single thread, ~4 min: RDKit over 276k train structures)
"""
import os
for _n in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_n] = '1'
import sys, json, re, time, collections
from pathlib import Path
import numpy as np, pandas as pd
import pyarrow as pa, pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

pa.set_cpu_count(1); pa.set_io_thread_count(1); RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1]
R32 = ROOT / 'experiments/r32_representation_foundation'
R34 = ROOT / 'experiments/r34_structural_finetuning'
R35 = ROOT / 'experiments/r35_open_retrieval'
E00 = ROOT / 'experiments/b0_e00_metric_key/results/metric_keys.parquet'
COCO = ROOT / 'data/external/coconut/coconut_structures.parquet'

MONO = {'C': 12.0, 'H': 1.00782503223, 'N': 14.00307400443, 'O': 15.99491461957, 'Na': 22.989769282,
        'K': 38.9637064864, 'Cl': 34.968852682}
ELECTRON = 0.000548579909065
C13 = 1.00335483507
PROTON = MONO['H'] - ELECTRON
WATER = 2 * MONO['H'] + MONO['O']
# Own shift table: m/z(adduct) - M, for the ten monomeric singly charged adducts of the contract.
MINE = {'[M+H]+': PROTON,
        '[M+NH4]+': MONO['N'] + 4 * MONO['H'] - ELECTRON,
        '[M-H2O+H]+': PROTON - WATER,
        '[M-2H2O+H]+': PROTON - 2 * WATER,
        '[M+Na]+': MONO['Na'] - ELECTRON,
        '[M+K]+': MONO['K'] - ELECTRON,
        '[M-H]-': -PROTON,
        '[M-H2O-H]-': -PROTON - WATER,
        '[M+CH2O2-H]-': MONO['C'] + 2 * MONO['H'] + 2 * MONO['O'] - PROTON,
        '[M+Cl]-': MONO['Cl'] + ELECTRON}


def pct(x, ps=(50, 90, 95, 99, 100)):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if not len(x):
        return None
    return {f'p{p}': float(np.percentile(x, p)) for p in ps}


def main():
    t0 = time.time()
    out = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), r35_results_read=False, sealed_read=False)
    contract = json.loads((R32 / 'target_contract.json').read_text(encoding='utf-8-sig'))
    adducts = contract['adducts']
    manifest = json.loads((R35 / 'inputs/query_manifest.json').read_text(encoding='utf-8-sig'))
    r35_shifts = manifest['adduct_shifts']
    out['A_shift_table'] = {a: dict(r35=r35_shifts[a], mine=MINE[a], diff_da=r35_shifts[a] - MINE[a]) for a in adducts}
    out['A_max_abs_diff_da'] = max(abs(v['diff_da']) for v in out['A_shift_table'].values())
    out['A_note'] = ('both tables subtract one electron mass per single charge; a table that forgot the electron '
                     'would differ by 5.49e-4 Da (1.1 ppm at 500 m/z, 0.5 ppm at 1000)')

    meta = pq.read_table(R32 / 'data/training_identities.parquet', columns=['molecule_index', 'key', 'formula', 'mass'],
                         use_threads=False).to_pandas()
    obs_meta = pq.read_table(R32 / 'data/packed_metadata.parquet', columns=['precursor_mz', 'adduct', 'molecule_index'],
                             use_threads=False).to_pandas()
    shift_vec = np.array([MINE[a] for a in adducts], float)

    # ---------- union catalogue of masses/formulas (own build, not R35's SQLite) ----------
    e = pq.read_table(E00, columns=['normalized_smiles', 'metric_key'], use_threads=False).to_pandas()
    rej = set(pd.read_parquet(HERE / 'train_rejected.parquet').normalized_smiles)
    keep = ~e.normalized_smiles.isin(rej)
    tsmi = e.loc[keep, 'normalized_smiles'].tolist(); tkey = e.loc[keep, 'metric_key'].tolist()
    tmass = np.empty(len(tsmi)); tform = [None] * len(tsmi)
    tstart = time.time()
    for i, s in enumerate(tsmi):
        m = Chem.MolFromSmiles(s); Chem.RemoveStereochemistry(m)
        tmass[i] = rdMolDescriptors.CalcExactMolWt(m); tform[i] = rdMolDescriptors.CalcMolFormula(m)
        if (i + 1) % 50000 == 0:
            print(json.dumps(dict(stage='train_masses', done=i + 1, total=len(tsmi), seconds=round(time.time() - tstart, 1))), flush=True)
    coco = pq.read_table(COCO, columns=['exact_mass', 'formula', 'inchikey'], use_threads=False).to_pandas()
    crej = set(pd.read_parquet(HERE / 'coconut_rejected.parquet').row.to_numpy().tolist())
    cmask = np.ones(len(coco), bool)
    cmask[list(crej)] = False
    cmass = coco.exact_mass.to_numpy(float)[cmask]
    cform = coco.formula.fillna('').astype(str).to_numpy()[cmask]
    ckey = coco.inchikey.fillna('').astype(str).str[:14].to_numpy()[cmask]
    out['E_catalogue'] = dict(train_representations=len(tsmi), coconut_representations=int(cmask.sum()),
                              total_representations=len(tsmi) + int(cmask.sum()),
                              train_identity_label='metric_key (tautomer-canonical InChIKey14)',
                              coconut_identity_label='stored InChIKey first block (no tautomer canonicalisation here)',
                              identity_label_note='distinct-label counts are an UPPER bound on R35 identities: a COCONUT tautomer whose metric key equals a train key counts twice here',
                              coconut_mass_source='published exact_mass column (checked earlier: 13 of 738823 rows differ from RDKit by >1 mDa)')
    mass_all = np.concatenate([tmass, cmass])
    form_all = np.concatenate([np.asarray(tform, dtype=object), cform.astype(object)])
    lab_all = np.concatenate([np.asarray(tkey, dtype=object), ckey.astype(object)])
    order = np.argsort(mass_all, kind='stable')
    mass_sorted = mass_all[order]; form_sorted = form_all[order]; lab_sorted = lab_all[order]
    print(json.dumps(dict(stage='catalogue_ready', representations=len(mass_sorted), seconds=round(time.time() - t0, 1))), flush=True)

    # Hill-order formula string of the true identity, normalised the way RDKit prints it (no charge suffix here).
    for panel in ('development', 'internal'):
        pairs = np.load(R34 / f'inputs/{panel}_pairs.npy', allow_pickle=False)
        ids = np.load(R34 / f'inputs/{panel}_ids.npy', allow_pickle=False)
        roster = meta.iloc[ids]
        prec = obs_meta.precursor_mz.to_numpy(float)[pairs]
        ad = obs_meta.adduct.to_numpy(np.int64)[pairs]
        own_neutral = prec - shift_vec[ad]
        stored = np.load(R35 / f'inputs/{panel}_observed.npz', allow_pickle=False)
        res = dict(queries=int(len(ids)))
        res['B_max_abs_precursor_diff_da'] = float(np.max(np.abs(stored['precursor'] - prec)))
        res['B_max_abs_neutral_diff_da'] = float(np.max(np.abs(stored['neutral'] - own_neutral)))
        res['B_adduct_index_identical'] = bool(np.array_equal(stored['adduct'], ad))
        res['B_note'] = 'agreement here also validates the adduct index -> adduct string mapping used by R35'
        # owner check: both views belong to the query identity
        res['B_views_owned_by_query_identity'] = bool(np.array_equal(obs_meta.molecule_index.to_numpy()[pairs],
                                                                     np.repeat(roster.molecule_index.to_numpy()[:, None], 2, axis=1)))
        true_mass = roster.mass.to_numpy(float)[:, None]
        ppm = (own_neutral - true_mass) / prec * 1e6
        res['C_view_ppm_signed'] = pct(ppm.ravel(), (1, 5, 50, 95, 99))
        res['C_view_abs_ppm'] = pct(np.abs(ppm).ravel())
        for tol in (10, 20, 30):
            ok_view = np.abs(ppm) <= tol
            res[f'C_coverage_{tol}ppm'] = dict(views_in_window=int(ok_view.sum()), views=int(ok_view.size),
                                               queries_with_at_least_one_view=int(ok_view.any(1).sum()),
                                               queries_with_both_views=int(ok_view.all(1).sum()),
                                               queries_lost=int((~ok_view.any(1)).sum()),
                                               predicted_window_coverage=float(ok_view.any(1).mean()))
        per_ad = {}
        for j, a in enumerate(adducts):
            sel = ad == j
            if sel.sum() == 0:
                continue
            p = ppm[sel]
            per_ad[a] = dict(views=int(sel.sum()), abs_ppm=pct(np.abs(p), (50, 95, 100)),
                             over_20ppm=int((np.abs(p) > 20).sum()), median_signed_ppm=float(np.median(p)))
        res['C_by_adduct'] = per_ad
        # D) float32 precursor
        prec32 = prec.astype(np.float32).astype(np.float64)
        ppm32 = (prec32 - shift_vec[ad] - true_mass) / prec32 * 1e6
        res['D_float32'] = dict(max_abs_ppm_shift=float(np.max(np.abs(ppm32 - ppm))),
                                decision_changes={str(t): int(((np.abs(ppm) <= t) != (np.abs(ppm32) <= t)).sum()) for t in (1, 2, 5, 10, 20, 30)},
                                note='float32 rounding of the precursor only; R35 reads float64 from parquet and stores float64')
        # F) views beyond 20 ppm
        far = np.abs(ppm) > 20
        iso = np.abs((own_neutral - C13 - true_mass) / prec * 1e6) <= 20
        alt = np.zeros_like(far)
        for a2, s2 in MINE.items():
            alt |= np.abs((prec - s2 - true_mass) / prec * 1e6) <= 20
        res['F_views_over_20ppm'] = dict(views=int(far.sum()),
                                         explained_by_13C_precursor=int((far & iso).sum()),
                                         explained_by_another_admitted_adduct=int((far & alt).sum()),
                                         unexplained=int((far & ~iso & ~alt).sum()),
                                         max_abs_ppm=float(np.max(np.abs(ppm))) if far.any() else None)
        res['F_view_disagreement_over_20ppm_queries'] = int((np.abs(own_neutral[:, 0] - own_neutral[:, 1]) / prec.mean(1) * 1e6 > 20).sum())
        # E) pool composition at each tolerance (union over the two views, representations deduplicated)
        tf = roster.formula.to_numpy().astype(str)
        pools = {}
        for tol in (10, 20, 30):
            reps = np.zeros(len(ids), np.int64); labs = np.zeros(len(ids), np.int64)
            same_reps = np.zeros(len(ids), np.int64); same_labs = np.zeros(len(ids), np.int64)
            hit = np.zeros(len(ids), bool)
            for q in range(len(ids)):
                sel = []
                for v in range(2):
                    d = prec[q, v] * tol * 1e-6
                    lo = np.searchsorted(mass_sorted, own_neutral[q, v] - d, 'left')
                    hi = np.searchsorted(mass_sorted, own_neutral[q, v] + d, 'right')
                    sel.append(np.arange(lo, hi))
                ix = np.unique(np.concatenate(sel))
                reps[q] = len(ix)
                if len(ix):
                    lb = lab_sorted[ix]; fm = form_sorted[ix]
                    labs[q] = len(set(lb.tolist()))
                    same = fm == tf[q]
                    same_reps[q] = int(same.sum()); same_labs[q] = len(set(lb[same].tolist()))
                    hit[q] = roster.key.to_numpy()[q] in set(lb.tolist())
            pools[str(tol)] = dict(representations=pct(reps, (50, 90, 99, 100)) | dict(mean=float(reps.mean()), empty=int((reps == 0).sum())),
                                   distinct_labels=pct(labs, (50, 90, 99, 100)) | dict(mean=float(labs.mean())),
                                   same_formula_labels=pct(same_labs, (50, 90, 99, 100)) | dict(mean=float(same_labs.mean()), zero=int((same_labs == 0).sum())),
                                   other_formula_label_share=float(1 - same_labs.sum() / max(labs.sum(), 1)),
                                   queries_whose_true_label_is_in_window=int(hit.sum()),
                                   note='labels = train metric_key or COCONUT stored InChIKey14; same_formula uses the true identity formula, a diagnostic never given to the retriever')
            print(json.dumps(dict(stage='pool', panel=panel, ppm=tol, median_reps=pools[str(tol)]['representations']['p50'],
                                  seconds=round(time.time() - t0, 1))), flush=True)
        res['E_pool'] = pools
        out[panel] = res
    out['seconds'] = round(time.time() - t0, 1)
    (HERE / 'counts_window_recovery.json').write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding='utf8')
    print(json.dumps({k: out[k] for k in ('A_max_abs_diff_da',)} |
                     {p: {k: out[p][k] for k in ('B_max_abs_neutral_diff_da', 'B_adduct_index_identical', 'C_view_abs_ppm',
                                                 'C_coverage_10ppm', 'C_coverage_20ppm', 'C_coverage_30ppm', 'F_views_over_20ppm')}
                      for p in ('development', 'internal')}, indent=1, default=float))


if __name__ == '__main__':
    main()
