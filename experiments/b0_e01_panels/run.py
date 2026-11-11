"""E01: paneles C1, C2 e ISO por libreria de origen con el motor exp_000 (LB 0.230)."""
import json, os, random, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault('NUMBA_CACHE_DIR', str(ROOT / '.numba_cache'))
sys.path.insert(0, str(ROOT / 'kaggle'))
import casmi26_retrieval as R  # noqa: E402
from rdkit import Chem, DataStructs, RDLogger  # noqa: E402
from rdkit.Chem import rdFingerprintGenerator  # noqa: E402
from rdkit.Chem.Descriptors import ExactMolWt  # noqa: E402
from rdkit.Chem.rdMolDescriptors import CalcMolFormula  # noqa: E402

RDLogger.DisableLog('rdApp.*')
CFG = R.CFG
SEED = int(os.environ.get('CASMI_SEED', '0'))
PARAMS = json.loads(os.environ.get('CASMI_PARAMS', '{}'))
RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', Path(__file__).parent / 'results'))
OUT = Path(__file__).parent / 'results'
N_PANEL = int(PARAMS.get('n', 250))
ONLY = PARAMS.get('panels')
LEAK_N = int(PARAMS.get('leak_n', 30))
MAX_QUERY_PPM = PARAMS.get('max_query_ppm')  # None = sin filtrar (corrida base)
MAX_SPECTRA = 16
A_LB, B_LB = 0.162, (0.22, 0.27)
TEST_ADDUCTS = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+',
                '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-']
PANELS = {'enveda-np-examples': ['enveda-np-examples'], 'gnps': ['gnps'], 'riken': ['riken'],
          'mona+msdial': ['mona', 'msdial'], 'massbank': ['massbank'], 'enveda-180': ['enveda-180']}
T0 = time.time()


def log(msg):
    print(f'[{time.time() - T0:7.0f}s] {msg}', flush=True)


def encoded(table, name):
    col = table.column(name).combine_chunks().dictionary_encode()
    return col.indices.to_numpy(zero_copy_only=False).astype(np.int64), col.dictionary.to_pylist()


def load():
    cols = ['normalized_smiles', 'ingest_lib', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
    table = pq.read_table(ROOT / 'data/train.parquet', columns=cols)
    log(f'train.parquet: {table.num_rows:,} espectros')
    off, mz = R._list_col(table, 'ms2_mzs')
    _, it = R._list_col(table, 'ms2_normalized_intensities')
    mz, it = mz.astype(np.float32), it.astype(np.float32)
    prec = table.column('precursor_mz').to_numpy(zero_copy_only=False).astype(np.float64)
    smi_id, smi_names = encoded(table, 'normalized_smiles')
    lib_id, lib_names = encoded(table, 'ingest_lib')
    add_id, add_names = encoded(table, 'adduct')
    del table

    nm = np.full(len(prec), np.nan)
    for i, name in enumerate(add_names):
        if name in R.ADDUCTS:
            n, z, delta = R.ADDUCTS[name]
            m = add_id == i
            nm[m] = (prec[m] * z - delta) / n
    test_adduct = np.isin(add_id, [i for i, a in enumerate(add_names) if a in TEST_ADDUCTS])

    ok = np.isfinite(nm) & (np.diff(off) > 0)
    order = np.argsort(np.where(ok, nm, np.inf), kind='mergesort')
    order = order[ok[order]]
    lengths = (off[1:] - off[:-1])[order]
    new_off = np.zeros(len(order) + 1, np.int64)
    np.cumsum(lengths, out=new_off[1:])
    src = np.repeat(off[:-1][order] - new_off[:-1], lengths) + np.arange(new_off[-1])
    sel_mz, sel_it = mz[src], it[src]
    del mz, it, src
    log('limpiando espectros de libreria...')
    lib_off, lib_mz, lib_w = R.clean_library(new_off, sel_mz, sel_it, CFG.INT_FLOOR, CFG.MAX_PEAKS,
                                             CFG.INT_POWER, CFG.ENT_WEIGHT)
    del sel_mz, sel_it

    # identidad: clave de la metrica de E00
    keys = pd.read_parquet(ROOT / 'experiments/b0_e00_metric_key/results/metric_keys.parquet')
    mk = dict(zip(keys.normalized_smiles, keys.metric_key))
    train_plain = set(keys.inchikey14) | set(keys.plain_key.dropna())
    smi_key = [mk.get(s) or 'UNKEYED:' + s for s in smi_names]

    # pool: una estructura por clave (train) + COCONUT
    pool_key, pool_smiles, pool_mass, seen = [], [], [], {}
    for s, k in zip(smi_names, smi_key):
        if k in seen:
            continue
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        seen[k] = len(pool_key)
        pool_key.append(k); pool_smiles.append(s); pool_mass.append(ExactMolWt(mol))
    n_train = len(pool_key)
    coco = pd.read_parquet(ROOT / 'data/external/coconut/coconut_structures.parquet',
                           columns=['canonical_smiles', 'exact_mass', 'inchikey']).dropna()
    for k, s, m in zip(coco.inchikey.str.slice(0, 14), coco.canonical_smiles, coco.exact_mass):
        if k in seen or k in train_plain:
            continue
        seen[k] = len(pool_key)
        pool_key.append(k); pool_smiles.append(s); pool_mass.append(float(m))
    log(f'pool: {n_train:,} de train + {len(pool_key) - n_train:,} de COCONUT')
    porder = np.argsort(np.asarray(pool_mass))
    rank_of = np.empty(len(porder), np.int64)
    rank_of[porder] = np.arange(len(porder))
    pool = dict(key=np.asarray(pool_key, dtype=object)[porder], smiles=np.asarray(pool_smiles, dtype=object)[porder],
                mass=np.asarray(pool_mass)[porder])

    smi_pool = np.array([rank_of[seen[k]] if k in seen else -1 for k in smi_key], np.int64)
    # error del precursor frente a la masa exacta de la estructura (limpieza al estilo del test, ver E16)
    smi_exact = np.array([pool_mass[seen[k]] if k in seen else np.nan for k in smi_key])
    row_exact = smi_exact[smi_id[order]]
    ppm = np.abs(nm[order] - row_exact) / row_exact * 1e6
    lib = dict(off=lib_off, mz=lib_mz, w=lib_w, mass=nm[order], pool=smi_pool[smi_id[order]], ppm=ppm,
               lib=lib_id[order].astype(np.int16), test_adduct=test_adduct[order], lib_names=lib_names)
    log(f'libreria: {len(order):,} espectros, {lib_mz.shape[0]:,} picos')
    return lib, pool


class Cache:
    def __init__(self, pool):
        self.pool = pool
        self.gen = rdFingerprintGenerator.GetMorganGenerator(radius=CFG.FP_RADIUS, fpSize=CFG.FP_BITS)
        self.fp, self.formula = {}, {}

    def get(self, idx):
        if idx not in self.fp:
            mol = Chem.MolFromSmiles(self.pool['smiles'][idx])
            self.fp[idx] = self.gen.GetFingerprint(mol) if mol is not None else None
            self.formula[idx] = CalcMolFormula(mol) if mol is not None else None
        return self.fp[idx]

    def form(self, idx):
        self.get(idx)
        return self.formula[idx]


def rank(sims, alo, qm, lib, pool, cache):
    """Igual que R.rank_query a partir de similitudes ya enmascaradas; devuelve el orden completo."""
    tol = qm * CFG.PPM_WIN * 1e-6
    lo, hi = R.mass_window(pool['mass'], qm, tol)
    if hi - lo == 0:
        tol = qm * CFG.PPM_FALLBACK * 1e-6
        lo, hi = R.mass_window(pool['mass'], qm, tol)
    cands = np.arange(lo, hi)

    n_keep = min(len(sims), CFG.N_ANALOG * 20)
    top = np.argpartition(-sims, n_keep - 1)[:n_keep] if 0 < n_keep < len(sims) else np.arange(len(sims))
    best = {}
    for k in top:
        s = float(sims[k])
        if s <= 0.0:
            continue
        p = int(lib['pool'][alo + k])
        if p >= 0 and s > best.get(p, 0.0):
            best[p] = s
    analogs = sorted(best.items(), key=lambda kv: -kv[1])[:CFG.N_ANALOG]

    dlo, dhi = R.mass_window(lib['mass'], qm, tol)
    direct = {}
    for i in range(dlo, dhi):
        k = i - alo
        if 0 <= k < len(sims):
            p, s = int(lib['pool'][i]), float(sims[k])
            if p >= 0 and s > direct.get(p, 0.0):
                direct[p] = s

    cand_fps, cand_ok = [], []
    for c in cands:
        fp = cache.get(int(c))
        if fp is not None:
            cand_fps.append(fp); cand_ok.append(int(c))
    scores = np.zeros(len(cand_ok))
    if cand_fps:
        for p, sim in analogs:
            fp_a = cache.get(p)
            if fp_a is not None:
                np.maximum(scores, (sim ** CFG.SIM_POWER) * np.asarray(DataStructs.BulkTanimotoSimilarity(fp_a, cand_fps)), out=scores)
    ranked = [cand_ok[i] for i in np.argsort(-scores, kind='stable')]
    anchors = [p for p, s in sorted(direct.items(), key=lambda kv: -kv[1]) if s >= CFG.DIRECT_HI]
    if anchors:
        aset = set(anchors)
        ranked = anchors + [i for i in ranked if i not in aset]
    return ranked, len(cands), (analogs[0][1] if analogs else 0.0), (max(direct.values()) if direct else 0.0)


def evaluate(ranked, true_idx, cache):
    pos = ranked.index(true_idx) + 1 if true_idx in ranked else 0
    f = cache.form(true_idx)
    iso = [i for i in ranked if cache.form(i) == f]
    iso_pos = iso.index(true_idx) + 1 if true_idx in iso else 0
    winner_same_formula = bool(ranked) and cache.form(ranked[0]) == f
    return pos, iso_pos, len(iso), winner_same_formula


def summarize(rows, rng):
    rr = np.array([1.0 / r['rank'] if 0 < r['rank'] <= CFG.TOPN else 0.0 for r in rows])
    iso = np.array([1.0 / r['iso_rank'] if 0 < r['iso_rank'] <= CFG.TOPN else 0.0 for r in rows])
    boots = [rr[rng.integers(0, len(rr), len(rr))].mean() for _ in range(1000)]
    ranks = [r['rank'] for r in rows]
    wrong = [r for r in rows if r['rank'] != 1]
    return {
        'n': len(rows), 'mrr25': round(float(rr.mean()), 4),
        'mrr25_ci95': [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
        'hit1': round(float(np.mean([x == 1 for x in ranks])), 4),
        'in_mass_window': round(float(np.mean([x > 0 for x in ranks])), 4),
        'rank_buckets': {'1': sum(x == 1 for x in ranks), '2': sum(x == 2 for x in ranks), '3': sum(x == 3 for x in ranks),
                         '4-25': sum(4 <= x <= 25 for x in ranks), '>25': sum(x > 25 for x in ranks), 'ausente': sum(x == 0 for x in ranks)},
        'iso_mrr25': round(float(iso.mean()), 4),
        'iso_candidates_median': float(np.median([r['n_iso'] for r in rows])),
        'candidates_median': float(np.median([r['n_cand'] for r in rows])),
        'errors_with_same_formula_winner': round(float(np.mean([r['winner_same_formula'] for r in wrong])), 4) if wrong else None,
    }


def main():
    OUT.mkdir(exist_ok=True)
    lib, pool = load()
    cache = Cache(pool)
    rng_py = random.Random(SEED)
    rng = np.random.default_rng(SEED)
    lib_index = {n: i for i, n in enumerate(lib['lib_names'])}
    # librerias en las que cada estructura tiene espectros (mascara de bits)
    libs_of = np.zeros(len(pool['key']), np.int64)
    valid = lib['pool'] >= 0
    np.bitwise_or.at(libs_of, lib['pool'][valid], np.left_shift(1, lib['lib'][valid].astype(np.int64)))

    per_query, metrics = [], {'seed': SEED, 'n_per_panel': N_PANEL, 'max_query_ppm': MAX_QUERY_PPM, 'engine': 'kaggle/casmi26_retrieval.py (exp_000, LB 0.230)'}
    for panel, sources in PANELS.items():
        if ONLY and panel not in ONLY:
            continue
        src_ids = [lib_index[s] for s in sources if s in lib_index]
        src_mask = np.isin(lib['lib'], src_ids)
        src_bits = sum(1 << i for i in src_ids)
        ok = src_mask & lib['test_adduct'] & valid & (np.diff(lib['off']) > 0)
        if MAX_QUERY_PPM is not None:
            ok &= lib['ppm'] <= MAX_QUERY_PPM
        rows_ok = np.flatnonzero(ok)
        structs = sorted(set(lib['pool'][rows_ok].tolist()))
        chosen = structs if len(structs) <= N_PANEL else sorted(rng_py.sample(structs, N_PANEL))
        by_struct = {}
        for r in rows_ok:
            by_struct.setdefault(int(lib['pool'][r]), []).append(int(r))
        log(f'panel {panel}: {len(structs):,} estructuras elegibles, {len(chosen)} en el panel')

        rows = {'C1': [], 'C2': [], 'LEAK': []}
        t_panel = time.time()
        for n, true_idx in enumerate(chosen, 1):
            q_rows = by_struct[true_idx]
            if len(q_rows) > MAX_SPECTRA:
                q_rows = sorted(rng_py.sample(q_rows, MAX_SPECTRA))
            qmz = np.concatenate([lib['mz'][lib['off'][r]:lib['off'][r + 1]] for r in q_rows])
            qw = np.concatenate([lib['w'][lib['off'][r]:lib['off'][r + 1]] for r in q_rows])
            qmz, qw = R.merge_peaks(qmz, qw, CFG.MZ_TOL)
            qm = float(np.median(lib['mass'][q_rows]))
            alo, ahi = R.mass_window(lib['mass'], qm, CFG.ANALOG_WIN)
            sims = R.search_shifted(qmz, qw, alo, ahi, lib['off'], lib['mz'], lib['w'], CFG.MZ_TOL, lib['mass'], qm)
            modes = {'C2': lib['pool'][alo:ahi] == true_idx}
            if libs_of[true_idx] & ~src_bits:
                modes['C1'] = src_mask[alo:ahi]
            if n <= LEAK_N:
                modes['LEAK'] = None
            for mode, mask in modes.items():
                s = sims.copy()
                if mask is not None:
                    s[mask] = 0.0
                ranked, n_cand, best_analog, best_direct = rank(s, alo, qm, lib, pool, cache)
                pos, iso_pos, n_iso, wsf = evaluate(ranked, true_idx, cache)
                row = dict(panel=panel, mode=mode, key=pool['key'][true_idx], rank=pos, iso_rank=iso_pos, n_iso=n_iso,
                           n_cand=n_cand, n_spectra=len(q_rows), mass=round(qm, 4), best_analog=round(best_analog, 4),
                           best_direct=round(best_direct, 4), winner_same_formula=wsf)
                rows[mode].append(row); per_query.append(row)
            if n % 25 == 0 or n == len(chosen):
                per = (time.time() - t_panel) / n
                log(f'  {n}/{len(chosen)}  {per:.1f} s/consulta  restan {(len(chosen) - n) * per / 60:.0f} min')

        metrics[panel] = {m: summarize(r, rng) for m, r in rows.items() if r}
        metrics[panel]['eligible_structures'] = len(structs)
        c1, c2 = metrics[panel].get('C1', {}).get('mrr25'), metrics[panel]['C2']['mrr25']
        if c1 is not None:
            metrics[panel]['lb_pred'] = [round(A_LB * c1 + b * c2, 4) for b in B_LB]
        log(f'  {panel}: ' + '  '.join(f"{m} {metrics[panel][m]['mrr25']:.3f} (n={metrics[panel][m]['n']})" for m in rows if rows[m])
            + f"  ISO {metrics[panel]['C2']['iso_mrr25']:.3f}  LB_pred {metrics[panel].get('lb_pred')}")
        for d in (RUN_DIR, OUT):
            (d / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
            (d / 'per_query.json').write_text(json.dumps(per_query), encoding='utf-8')
    metrics['elapsed_seconds'] = round(time.time() - T0, 1)
    for d in (RUN_DIR, OUT):
        (d / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    log('listo')


if __name__ == '__main__':
    main()
