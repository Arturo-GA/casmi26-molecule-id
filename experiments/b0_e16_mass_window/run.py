"""E16: error de masa del precursor, recall de la ventana de candidatos y sesgo por libreria."""
import json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault('NUMBA_CACHE_DIR', str(ROOT / '.numba_cache'))
sys.path.insert(0, str(ROOT / 'kaggle'))
import casmi26_retrieval as R  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem.Descriptors import ExactMolWt  # noqa: E402

RDLogger.DisableLog('rdApp.*')
RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', Path(__file__).parent / 'results'))
OUT = Path(__file__).parent / 'results'
WINDOWS = [5, 7, 8.5, 10, 12, 20, 30]
SHIFTS = [0.0, 1.4, -1.4]
TEST_ADDUCTS = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+',
                '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-']
T0 = time.time()


def main():
    OUT.mkdir(exist_ok=True)
    df = pq.read_table(ROOT / 'data/train.parquet',
                       columns=['normalized_smiles', 'ingest_lib', 'adduct', 'precursor_mz', 'ionization_mode']).to_pandas()
    for c in ['normalized_smiles', 'ingest_lib', 'adduct', 'ionization_mode']:
        df[c] = df[c].astype('category')
    print(f'filas: {len(df):,}  ({time.time() - T0:.0f} s)', flush=True)

    exact = {}
    for s in df.normalized_smiles.cat.categories:
        m = Chem.MolFromSmiles(s)
        exact[s] = ExactMolWt(m) if m is not None else np.nan
    df['exact'] = df.normalized_smiles.map(exact).astype(float)
    nm = np.full(len(df), np.nan)
    prec = df.precursor_mz.to_numpy(float)
    for name in df.adduct.cat.categories:
        if name in R.ADDUCTS:
            n, z, delta = R.ADDUCTS[name]
            m = (df.adduct == name).to_numpy()
            nm[m] = (prec[m] * z - delta) / n
    df['neutral'] = nm
    df['ppm'] = (df.neutral - df.exact) / df.exact * 1e6
    known = df[np.isfinite(df.ppm)]
    print(f'filas con aducto reconocido: {len(known):,} ({len(known) / len(df):.4f})', flush=True)

    metrics = {'rows': len(df), 'rows_known_adduct': len(known)}
    bad = known.ppm.abs() > 10
    metrics['rows_over_10ppm_fraction'] = round(float(bad.mean()), 5)
    metrics['rows_over_10ppm_by_library'] = {k: round(float(v), 5) for k, v in bad.groupby(known.ingest_lib, observed=True).mean().items()}
    by_add = pd.DataFrame({'n': known.groupby('adduct', observed=True).size(), 'bad': bad.groupby(known.adduct, observed=True).mean()})
    metrics['rows_over_10ppm_by_adduct'] = {k: {'n': int(r.n), 'fraction': round(float(r.bad), 5), 'in_test': k in TEST_ADDUCTS}
                                            for k, r in by_add.sort_values('n', ascending=False).head(25).iterrows()}
    near = known[known.ppm.abs() < 20]
    metrics['median_ppm_by_library_mode'] = {f'{lib}|{mode}': {'n': int(len(g)), 'median_ppm': round(float(g.ppm.median()), 3),
                                                              'iqr_ppm': round(float(g.ppm.quantile(.75) - g.ppm.quantile(.25)), 3)}
                                             for (lib, mode), g in near.groupby(['ingest_lib', 'ionization_mode'], observed=True)}

    # consultas al estilo del test: estructura x libreria, aductos del test, mediana de masa neutra
    t = known[known.adduct.isin(TEST_ADDUCTS)]
    q = t.groupby(['ingest_lib', 'normalized_smiles'], observed=True).agg(neutral=('neutral', 'median'), exact=('exact', 'first'),
                                                                          n=('neutral', 'size')).reset_index()
    q['ppm'] = (q.neutral - q.exact) / q.exact * 1e6
    recall = {}
    for lib, g in q.groupby('ingest_lib', observed=True):
        recall[lib] = {'queries': int(len(g))}
        for sh in SHIFTS:
            err = (g.ppm - sh).abs()
            recall[lib][f'shift_{sh:+.1f}'] = {str(w): round(float((err <= w).mean()), 4) for w in WINDOWS}
    metrics['window_recall_by_library'] = recall

    # costo: candidatos del pool por ventana para enveda-np-examples
    keys = pd.read_parquet(ROOT / 'experiments/b0_e00_metric_key/results/metric_keys.parquet')
    keys['exact'] = keys.normalized_smiles.map(exact)
    train_mass = keys.drop_duplicates('metric_key').exact.to_numpy()
    plain = set(keys.inchikey14) | set(keys.plain_key.dropna())
    coco = pd.read_parquet(ROOT / 'data/external/coconut/coconut_structures.parquet', columns=['exact_mass', 'inchikey']).dropna()
    coco['k14'] = coco.inchikey.str.slice(0, 14)
    coco = coco[~coco.k14.isin(plain)].drop_duplicates('k14')
    pool = np.sort(np.concatenate([train_mass[np.isfinite(train_mass)], coco.exact_mass.to_numpy(float)]))
    np_q = q[q.ingest_lib == 'enveda-np-examples'].neutral.to_numpy()
    metrics['pool_size'] = int(len(pool))
    metrics['candidates_in_window_np_examples'] = {
        str(w): {'median': float(np.median(c)), 'mean': round(float(np.mean(c)), 1), 'p90': float(np.percentile(c, 90))}
        for w in WINDOWS
        for c in [np.searchsorted(pool, np_q * (1 + w * 1e-6), 'right') - np.searchsorted(pool, np_q * (1 - w * 1e-6), 'left')]}
    metrics['elapsed_seconds'] = round(time.time() - T0, 1)
    text = json.dumps(metrics, indent=2)
    for d in (RUN_DIR, OUT):
        (d / 'metrics.json').write_text(text, encoding='utf-8')
    print(f"filas > 10 ppm: {metrics['rows_over_10ppm_fraction']}  por libreria: {metrics['rows_over_10ppm_by_library']}")
    print('aductos (n, fraccion > 10 ppm, en test):')
    for k, v in metrics['rows_over_10ppm_by_adduct'].items():
        print(f"  {k:18s} {v['n']:9d} {v['fraction']:.4f} {'test' if v['in_test'] else ''}")
    print('sesgo (mediana ppm, IQR) por libreria|modo:')
    for k, v in metrics['median_ppm_by_library_mode'].items():
        print(f"  {k:32s} n={v['n']:8d} mediana={v['median_ppm']:+.3f} iqr={v['iqr_ppm']:.3f}")
    print('recall de la ventana por libreria (ppm: ' + ', '.join(str(w) for w in WINDOWS) + ')')
    for lib, v in recall.items():
        for sh in SHIFTS:
            print(f"  {lib:20s} n={v['queries']:7d} shift {sh:+.1f}: " + '  '.join(f'{x:.4f}' for x in v[f'shift_{sh:+.1f}'].values()))
    print(f"pool {metrics['pool_size']:,}; candidatos np-examples por ventana: {metrics['candidates_in_window_np_examples']}")


if __name__ == '__main__':
    main()
