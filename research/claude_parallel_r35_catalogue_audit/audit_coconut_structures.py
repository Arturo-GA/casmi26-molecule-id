"""Structure audit of the two public catalogue sources used by R35 (independent re-implementation).

Sources: data/external/coconut/coconut_structures.parquet (canonical_smiles, exact_mass, inchikey)
         experiments/b0_e00_metric_key/results/metric_keys.parquet (normalized_smiles, inchikey14, plain_key, metric_key)
For every row: parse, strip stereo, domain filters as R35 catalogue.parse_structure (single component,
neutral, no radicals, 3..100 heavy atoms, C present and elements in H/B/C/N/O/F/Si/P/S/Cl/Se/Br/I),
stereo-stripped canonical SMILES (the R35 representation id), RDKit exact mass vs published exact_mass,
stored InChIKey connectivity block. No metric_key (tautomer canonicalisation) is computed here: too slow.
No query identities, no R35 outputs. Single thread; ~8-10 min for the full COCONUT file.

usage: python -I audit_coconut_structures.py [project_root] [--limit N]
writes: counts_coconut_structures.json, coconut_rejected.parquet, train_rejected.parquet
"""
import os
for _n in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_n] = '1'
import sys, json, time, hashlib, collections
from pathlib import Path
import numpy as np, pandas as pd
import pyarrow as pa, pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
import rdkit

pa.set_cpu_count(1); pa.set_io_thread_count(1); RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
args = [a for a in sys.argv[1:] if not a.startswith('--')]
ROOT = Path(args[0]).resolve() if args else HERE.parents[1]
LIMIT = int(sys.argv[sys.argv.index('--limit') + 1]) if '--limit' in sys.argv else None
COCO = ROOT / 'data/external/coconut/coconut_structures.parquet'
E00 = ROOT / 'experiments/b0_e00_metric_key/results/metric_keys.parquet'
ELEMENTS = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 53}
ORDER = ('multiple_components', 'charge_or_radical', 'heavy_atoms_outside_3_100', 'outside_organic_elements')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def classify(text):
    m = Chem.MolFromSmiles(text) if isinstance(text, str) and text else None
    if m is None:
        return None, ['parse_failure'], None
    Chem.RemoveStereochemistry(m)
    reasons = []
    if len(Chem.GetMolFrags(m)) != 1:
        reasons.append('multiple_components')
    if Chem.GetFormalCharge(m) != 0 or any(a.GetNumRadicalElectrons() for a in m.GetAtoms()):
        reasons.append('charge_or_radical')
    heavy = m.GetNumHeavyAtoms()
    if not 3 <= heavy <= 100:
        reasons.append('heavy_atoms_outside_3_100')
    zs = {a.GetAtomicNum() for a in m.GetAtoms()}
    if 6 not in zs or not zs <= ELEMENTS:
        reasons.append('outside_organic_elements')
    return m, reasons, heavy


def first_reason(reasons):
    for r in ORDER:
        if r in reasons:
            return r
    return reasons[0] if reasons else None


def run_source(name, smiles, extra):
    t0 = time.time(); counters = collections.Counter(); all_reasons = collections.Counter()
    strip = [None] * len(smiles); heavy = np.zeros(len(smiles), np.int16); mass = np.full(len(smiles), np.nan)
    rejected = []
    for i, s in enumerate(smiles):
        m, reasons, h = classify(s)
        if m is None:
            counters['parse_failure'] += 1; rejected.append((i, 'parse_failure', ';'.join(reasons))); continue
        heavy[i] = h
        mass[i] = rdMolDescriptors.CalcExactMolWt(m)
        if reasons:
            counters[first_reason(reasons)] += 1
            for r in reasons:
                all_reasons[r] += 1
            rejected.append((i, first_reason(reasons), ';'.join(reasons)))
        else:
            counters['accepted'] += 1
            strip[i] = Chem.MolToSmiles(m)
        if (i + 1) % 50000 == 0:
            print(json.dumps(dict(source=name, done=i + 1, total=len(smiles), seconds=round(time.time() - t0, 1), **counters)), flush=True)
    return dict(counters=dict(counters), all_reasons=dict(all_reasons), seconds=round(time.time() - t0, 1)), strip, heavy, mass, rejected


def main():
    out = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), rdkit=rdkit.__version__, limit=LIMIT,
               files={str(p.relative_to(ROOT)): dict(bytes=p.stat().st_size, sha256=sha(p)) for p in (COCO, E00)})
    # ---------------- COCONUT ----------------
    t = pq.read_table(COCO, use_threads=False)
    if LIMIT:
        t = t.slice(0, LIMIT)
    coco = t.to_pandas(); del t
    out['coconut'] = dict(rows=len(coco), columns=list(coco.columns),
                         identifier_unique=int(coco.identifier.nunique()), identifier_null=int(coco.identifier.isna().sum()),
                         smiles_null=int(coco.canonical_smiles.isna().sum()), inchikey_null=int(coco.inchikey.isna().sum()),
                         exact_mass_nonfinite=int((~np.isfinite(coco.exact_mass.to_numpy(float))).sum()),
                         exact_mass_nonpositive=int((coco.exact_mass.to_numpy(float) <= 0).sum()),
                         annotation_level_counts={str(k): int(v) for k, v in coco.annotation_level.value_counts(dropna=False).items()},
                         smiles_with_dot=int(coco.canonical_smiles.fillna('').str.contains('.', regex=False).sum()),
                         smiles_with_stereo_marks=int(coco.canonical_smiles.fillna('').str.contains(r'[@/\\]', regex=True).sum()),
                         smiles_with_isotope_bracket=int(coco.canonical_smiles.fillna('').str.contains(r'\[\d', regex=True).sum()))
    ik = coco.inchikey.fillna('').astype(str)
    ik14 = ik.str[:14]
    out['coconut']['inchikey_len_counts'] = {str(k): int(v) for k, v in ik.str.len().value_counts().head(5).items()}
    out['coconut']['ik14_unique'] = int(ik14[ik14.str.len() == 14].nunique())
    vc = ik14[ik14.str.len() == 14].value_counts()
    out['coconut']['ik14_with_multiple_rows'] = int((vc > 1).sum())
    out['coconut']['ik14_multiplicity_hist'] = {str(k): int(v) for k, v in vc.value_counts().sort_index().head(10).items()}
    stats, strip, heavy, mass, rejected = run_source('coconut', coco.canonical_smiles.tolist(), None)
    out['coconut'].update(stats)
    pub = coco.exact_mass.to_numpy(float)
    ok = np.isfinite(mass) & np.isfinite(pub)
    delta = (mass - pub)[ok]
    ppm = delta / pub[ok] * 1e6
    out['coconut']['mass_check'] = dict(n=int(ok.sum()), abs_delta_over_1mDa=int((np.abs(delta) > 0.001).sum()),
                                        abs_delta_over_0p1mDa=int((np.abs(delta) > 0.0001).sum()),
                                        abs_ppm_over_1=int((np.abs(ppm) > 1).sum()), abs_ppm_over_5=int((np.abs(ppm) > 5).sum()),
                                        max_abs_delta_da=float(np.abs(delta).max()) if len(delta) else None,
                                        median_delta_da=float(np.median(delta)) if len(delta) else None,
                                        note='RDKit CalcExactMolWt(stereo-stripped mol) minus published exact_mass; all parsed rows, accepted or not')
    acc = np.array([s is not None for s in strip])
    out['coconut']['accepted_rows'] = int(acc.sum())
    sset = pd.Series([s for s in strip if s is not None])
    out['coconut']['accepted_unique_stripped_smiles'] = int(sset.nunique())
    out['coconut']['accepted_duplicate_stripped_smiles_rows'] = int(len(sset) - sset.nunique())
    out['coconut']['accepted_ik14_unique'] = int(ik14[acc].nunique())
    out['coconut']['accepted_heavy_atoms'] = {f'p{p}': int(np.percentile(heavy[acc], p)) for p in (1, 5, 50, 95, 99)}
    out['coconut']['accepted_mass'] = {f'p{p}': float(np.percentile(mass[acc], p)) for p in (1, 5, 50, 95, 99)}
    out['coconut']['accepted_mass_bins'] = {k: int(v) for k, v in zip(['<100', '100-200', '200-400', '400-600', '600-800', '800-1000', '1000-1500', '>1500'],
                                                                   np.histogram(mass[acc], bins=[-1, 100, 200, 400, 600, 800, 1000, 1500, 1e9])[0])}
    pd.DataFrame(rejected, columns=['row', 'first_reason', 'all_reasons']).assign(identifier=lambda d: coco.identifier.to_numpy()[d.row.to_numpy()]) \
        .to_parquet(HERE / 'coconut_rejected.parquet', index=False)
    coco_strip = set(sset.tolist()); coco_ik14 = set(ik14[acc].tolist()); coco_ik14_all = set(ik14[ik14.str.len() == 14].tolist())
    del coco, sset
    # ---------------- train (E00 cache) ----------------
    e = pq.read_table(E00, use_threads=False).to_pandas()
    out['train_cache'] = dict(rows=len(e), unique_normalized_smiles=int(e.normalized_smiles.nunique()),
                              unique_inchikey14=int(e.inchikey14.nunique()), unique_plain_key=int(e.plain_key.nunique()),
                              unique_metric_key=int(e.metric_key.nunique()), metric_key_null=int(e.metric_key.isna().sum()),
                              plain_key_null=int(e.plain_key.isna().sum()),
                              metric_key_ne_inchikey14=int((e.metric_key != e.inchikey14).sum()),
                              plain_key_ne_inchikey14=int((e.plain_key != e.inchikey14).sum()),
                              smiles_with_dot=int(e.normalized_smiles.str.contains('.', regex=False).sum()))
    stats, strip, heavy, mass, rejected = run_source('train', e.normalized_smiles.tolist(), None)
    out['train_cache'].update(stats)
    e['strip'] = strip; e['accepted'] = [s is not None for s in strip]; e['heavy'] = heavy; e['mass'] = mass
    acc = e.accepted.to_numpy()
    out['train_cache']['accepted_rows'] = int(acc.sum())
    out['train_cache']['accepted_unique_stripped_smiles'] = int(e.loc[acc, 'strip'].nunique())
    out['train_cache']['accepted_unique_metric_key'] = int(e.loc[acc, 'metric_key'].nunique())
    out['train_cache']['metric_keys_lost_entirely_by_filters'] = int(len(set(e.metric_key.dropna()) - set(e.loc[acc, 'metric_key'].dropna())))
    g = e.loc[acc].groupby('metric_key').strip.nunique()
    out['train_cache']['reps_per_metric_key_hist'] = {str(k): int(v) for k, v in g.value_counts().sort_index().items()}
    out['train_cache']['metric_keys_with_multiple_reps'] = int((g > 1).sum())
    # same stripped SMILES, different metric key? (would break the R35 assert)
    g2 = e.loc[acc].groupby('strip').metric_key.nunique()
    out['train_cache']['stripped_smiles_with_multiple_metric_keys'] = int((g2 > 1).sum())
    out['train_cache']['accepted_heavy_atoms'] = {f'p{p}': int(np.percentile(heavy[acc], p)) for p in (1, 5, 50, 95, 99)}
    out['train_cache']['accepted_mass'] = {f'p{p}': float(np.percentile(mass[acc], p)) for p in (1, 5, 50, 95, 99)}
    rej = e.loc[~acc, ['normalized_smiles', 'inchikey14', 'metric_key']].copy()
    rej['reason'] = [r[1] for r in rejected]; rej['all_reasons'] = [r[2] for r in rejected]
    rej.to_parquet(HERE / 'train_rejected.parquet', index=False)
    # ---------------- overlap train x COCONUT ----------------
    tr_strip = set(e.loc[acc, 'strip'].tolist())
    shared_strip = tr_strip & coco_strip
    out['overlap'] = dict(shared_stripped_smiles=len(shared_strip),
                          train_metric_keys_with_shared_representation=int(e.loc[acc & e.strip.isin(shared_strip), 'metric_key'].nunique()),
                          train_inchikey14_in_coconut_ik14_accepted=int(e.loc[acc, 'inchikey14'].isin(coco_ik14).sum()),
                          train_metric_keys_with_inchikey14_in_coconut_accepted=int(e.loc[acc & e.inchikey14.isin(coco_ik14), 'metric_key'].nunique()),
                          train_metric_keys_with_inchikey14_in_coconut_any=int(e.loc[e.inchikey14.isin(coco_ik14_all), 'metric_key'].nunique()),
                          train_plain_key_in_coconut_ik14_accepted=int(e.loc[acc, 'plain_key'].isin(coco_ik14).sum()),
                          note='inchikey14 match = connectivity-level lower bound of identity overlap; stripped SMILES match = exact R35 shared representation')
    out['seconds_total'] = round(time.time() - time.mktime(time.strptime(out['utc'], '%Y-%m-%dT%H:%M:%SZ')) + time.timezone, 1)
    (HERE / 'counts_coconut_structures.json').write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding='utf8')
    print(json.dumps(dict(coconut=out['coconut']['counters'], coconut_mass=out['coconut']['mass_check'], train=out['train_cache']['counters'],
                          overlap=out['overlap']), indent=1, default=float))


if __name__ == '__main__':
    main()
