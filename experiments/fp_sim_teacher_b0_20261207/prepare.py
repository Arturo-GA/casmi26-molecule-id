"""B0 (linea B), preparacion local en CPU: paneles, reserva por andamio y espectros reales y simulados para el pod.

    .venv\\Scripts\\python.exe -X utf8 experiments\\fp_sim_teacher_b0_20261207\\prepare.py [--workers 6]

Sigue PROTOCOL.txt (4.1-4.5 y la adenda A: espectros simulados crudos de ICEBERG en lugar del consenso). Solo lee la
cache de sigbench (espectros de train.parquet), train_structs, el panel limpio de la linea A, la libreria
datasets/casmi26-parent-sim y las predicciones crudas de ICEBERG de las que se construyo (fuentes de BUILD.json, en el
mismo orden que submissions/parent_channel_probe/build_parent_lib.py). No toca esas carpetas.
Escribe:
  private/panels.parquet          molecule_id, panel, sid, ik14, smiles, formula, heavy, best_tani_lib, scaffold (local)
  payload/real_slim.parquet       espectros reales de entrenamiento y validacion (enveda-180, aductos de MIST, 128 picos)
  payload/sim_slim.parquet        espectros simulados (3 energias por estructura, 64 picos); lib = sim_ms / sim_plus
  payload/sim_parity_full.parquet y sim_parity_top.parquet   2.000 espectros simulados con todos sus picos y recortados
  payload/panel_spectra.parquet   espectros [M+H]+ de los paneles, sin identidades
  payload/panel_formulas.parquet  molecule_id, tag, formula
  payload/panel_fp_check.npy      huellas Morgan-4096 empaquetadas de los paneles (solo para buscar duplicados en MassSpecGym)
  payload/len_train_smiles.txt    30.000 estructuras de entrenamiento para el modelo de longitud de FRIGID
  results/prepare.json            conteos de paneles, reserva y exclusiones
Las etapas lentas guardan su resultado en prep_cache/ y no se repiten si ya existe.
"""
import argparse
import hashlib
import json
import re
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdFingerprintGenerator
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / 'experiments'
SB = EXP / 'sigbench_20261202' / 'data'
LIB = ROOT / 'datasets' / 'casmi26-parent-sim'
P1_FILE = EXP / 'parent_anchor_e2e_20261206' / 'p2_queries.parquet'
POOLSIM = EXP / 'parent_anchor_pool_sim_20261206'
PAY, PRIV, CACHE, RES = HERE / 'payload', HERE / 'private', HERE / 'prep_cache', HERE / 'results'

SEED, N_DRAW, N_PANEL = 20261207, 20000, 300
ADDUCTS = ('[M+H]+', '[M+Na]+', '[M+K]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+')
HPLUS, LIB_E180, LIB_NPX = '[M+H]+', 0, 9
PROTON = 1.007276
KEEP_REAL, KEEP_SIM, FLOOR_SIM = 128, 64, 0.001
MAX_SCAF_GROUP, TANI_SIB = 1000, 0.7
ALLOWED = {'C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I', 'B', 'Si', 'Se', 'As'}
MAX_SUBSETS = 4e6
N_LEN, N_PARITY = 30000, 2000
RX = re.compile(r'([A-Z][a-z]?)(\d*)')
T0 = time.time()
_G = {}


def log(msg):
    print(f'[{time.time() - T0:7.1f}s] {msg}', flush=True)


def H(s):
    return int(hashlib.blake2b(s.encode(), digest_size=8).hexdigest(), 16)


def jsonable(o):
    """Claves de dict a texto (json no admite intervalos de pandas ni enteros de numpy como claves)."""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    return o


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- trabajadores (nivel de modulo: Windows usa spawn)
def scaf_key(args):
    smi, key = args
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return key
    try:
        s = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
    except Exception:
        s = ''
    return s or key


def mol_info(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return None, False, 0
    f = CalcMolFormula(m).replace('+', '').replace('-', '')
    c = {}
    for el, n in RX.findall(f):
        c[el] = c.get(el, 0) + (int(n) if n else 1)
    nsub = float(np.prod([v + 1 for v in c.values()]))
    return f, bool(set(c) <= ALLOWED and nsub <= MAX_SUBSETS), int(m.GetNumHeavyAtoms())


def _init_lib(smiles):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        fps.append(gen.GetFingerprint(m) if m is not None else DataStructs.ExplicitBitVect(2048))
    _G['lib'] = fps
    _G['gen'] = gen


def lib_sims(smi):
    """mejor Tanimoto con la libreria e indices de la libreria con Tanimoto >= 0,7"""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return float('nan'), []
    s = np.asarray(DataStructs.BulkTanimotoSimilarity(_G['gen'].GetFingerprint(m), _G['lib']))
    return float(s.max()), np.flatnonzero(s >= TANI_SIB).tolist()


# ---------------------------------------------------------------- utilidades de espectros
def clean(mz, it, prec, keep, floor=0.0):
    mz = np.asarray(mz, np.float64)
    it = np.asarray(it, np.float64)
    ok = (mz <= prec + 1.0) & (it > 0) & np.isfinite(mz) & np.isfinite(it)
    mz, it = mz[ok], it[ok]
    if not len(mz):
        return None
    it = it / it.max()
    if floor > 0:
        k = it >= floor
        mz, it = mz[k], it[k]
    o = np.argsort(-it, kind='stable')[:keep]
    return mz[o].astype(np.float32), it[o].astype(np.float32)


def list_col(chunks, dtype):
    lens = np.fromiter((len(c) for c in chunks), np.int64, len(chunks))
    off = np.zeros(len(chunks) + 1, np.int32)
    np.cumsum(lens, out=off[1:])
    vals = np.concatenate(chunks).astype(dtype) if len(chunks) else np.zeros(0, dtype)
    return pa.ListArray.from_arrays(pa.array(off, pa.int32()), pa.array(vals))


SLIM_SCHEMA = pa.schema([('row', pa.int64()), ('lib', pa.string()), ('ik14', pa.string()), ('smiles', pa.string()), ('adduct', pa.string()),
                         ('precursor', pa.float64()), ('ce', pa.string()), ('fold', pa.string()), ('mz', pa.list_(pa.float32())),
                         ('it', pa.list_(pa.float32()))])


def slim_table(cols, mz, it):
    return pa.table({**{k: pa.array(v) for k, v in cols.items()}, 'mz': list_col(mz, np.float32), 'it': list_col(it, np.float32)}).cast(SLIM_SCHEMA)


def write_slim(path, cols, mz, it):
    t = slim_table(cols, mz, it)
    pq.write_table(t, path, compression='zstd')
    return int(len(t))


def new_cols():
    return dict(row=[], lib=[], ik14=[], smiles=[], adduct=[], precursor=[], ce=[], fold=[])


def cached(name, fn):
    p = CACHE / name
    if p.exists():
        log(f'cache: {name}')
        return pd.read_parquet(p)
    d = fn()
    d.to_parquet(p, index=False)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    for d in (PAY, PRIV, CACHE, RES):
        d.mkdir(exist_ok=True)
    rep = {}

    # 1) espectros reales y estructuras de train
    meta = pd.read_parquet(SB / 'work' / 'spec_meta.parquet', columns=['adduct', 'precursor_mz', 'sid', 'lib', 'mode', 'collision_energy_orig_units'])
    ts = pd.read_parquet(SB / 'aux' / 'train_structs.parquet', columns=['inchikey14', 'smiles', 'sid'])
    assert (ts.sid.values == np.arange(len(ts))).all()
    keys, smiles = ts.inchikey14.values, ts.smiles.values
    sid_m, lib_m, add_m, mode_m = meta.sid.values, meta.lib.values, meta.adduct.values, meta['mode'].values
    libs = meta.groupby('sid').lib.agg(lambda v: frozenset(int(x) for x in v))
    only0 = set(libs.index[libs.apply(lambda s: s == frozenset([LIB_E180]))].tolist())
    has_h0 = set(sid_m[(add_m == HPLUS) & (lib_m == LIB_E180) & (mode_m == 1)].tolist())
    has_h9 = set(sid_m[(add_m == HPLUS) & (lib_m == LIB_NPX) & (mode_m == 1)].tolist())
    cand = np.array(sorted(s for s in only0 if s in has_h0 and s >= 0))
    log(f'espectros {len(meta):,}; estructuras {len(ts):,}; solo enveda-180 con [M+H]+ {len(cand):,}; np-examples con [M+H]+ {len(has_h9)}')

    # 2) andamios de todas las estructuras de train (vacio -> la propia clave, como mist_ft)
    with Pool(a.workers) as pool:
        tsc = cached('train_scaf.parquet', lambda: pd.DataFrame({'sid': ts.sid.values, 'scaf': pool.map(scaf_key, list(zip(smiles, keys)), chunksize=2000)}))
    scaf = tsc.scaf.values
    group = pd.Series(scaf).value_counts()
    log(f'andamios de train: {len(group):,} distintos; mayor grupo {int(group.iloc[0]):,}')

    # 3) elegibilidad (formula representable por MIST y FRIGID; subconjuntos <= 4e6)
    p1 = pd.read_parquet(P1_FILE)
    p1_sids = np.array(sorted(p1.query_sid.tolist()))
    p3_sids = np.array(sorted(s for s in has_h9 if s >= 0))
    need = np.unique(np.concatenate([cand, p1_sids, p3_sids]))
    with Pool(a.workers) as pool:
        mi = cached('mol_info.parquet', lambda: pd.DataFrame([dict(sid=int(s), formula=f, ok=ok, heavy=h) for s, (f, ok, h) in
                                                             zip(need, pool.map(mol_info, [smiles[s] for s in need], chunksize=1000))]))
    mi = mi.set_index('sid')
    rep['p1_elegibles'] = int(mi.loc[p1_sids].ok.sum())

    # 4) libreria simulada: estructuras con consenso, andamios
    par = pd.read_parquet(LIB / 'parents.parquet', columns=['pool_row', 'key', 'mass', 'con_consenso'])
    lib_smiles_all = json.loads((LIB / 'par_smiles.json').read_text(encoding='utf-8'))
    lib_mass_all = np.load(LIB / 'par_mass.npy')
    assert len(lib_smiles_all) == len(par) == len(lib_mass_all)
    L = np.flatnonzero(par.con_consenso.values)
    lib_smiles = [lib_smiles_all[i] for i in L]
    lib_keys = par.key.values[L]
    with Pool(a.workers) as pool:
        lsc = cached('lib_scaf.parquet', lambda: pd.DataFrame({'li': L, 'scaf': pool.map(scaf_key, list(zip(lib_smiles, lib_keys)), chunksize=2000)}))
    assert (lsc.li.values == L).all()
    lib_scaf = lsc.scaf.values
    log(f'libreria con consenso: {len(L):,}')

    # 5) sorteo de 20.000 candidatas a P1b/P2 y su mejor Tanimoto con la libreria
    p1set = set(p1_sids.tolist())
    elig = np.array([s for s in cand if s not in p1set and bool(mi.at[s, 'ok']) and group[scaf[s]] <= MAX_SCAF_GROUP])
    rng = np.random.default_rng(SEED)
    draw = np.sort(rng.choice(elig, size=N_DRAW, replace=False))
    rep['sorteo'] = dict(candidatas=int(len(cand)), elegibles=int(len(elig)), sorteadas=int(len(draw)))
    log(f'sorteo: {len(draw):,} de {len(elig):,} elegibles')

    def run_draw():
        with Pool(a.workers, initializer=_init_lib, initargs=(lib_smiles,)) as pool:
            res = pool.map(lib_sims, [smiles[s] for s in draw], chunksize=50)
        return pd.DataFrame({'sid': draw, 'best': [r[0] for r in res], 'n_ge07': [len(r[1]) for r in res]})
    dr = cached('draw_best.parquet', run_draw)
    assert (dr.sid.values == draw).all()
    best = dr.best.values
    rep['sorteo']['mejor_tanimoto_tramos'] = {k: int(v) for k, v in pd.cut(pd.Series(best), [0, .3, .4, .5, .6, .7, .8, 1.01], right=False).value_counts().sort_index().items()}

    pool_b = draw[(best >= 0.5) & (best < 0.7)]
    pool_g = draw[best < 0.4]
    p1b_sids = np.sort(rng.choice(pool_b, size=N_PANEL, replace=False))
    p2_sids = np.sort(rng.choice(pool_g, size=N_PANEL, replace=False))
    rep['sorteo'].update(tramo_05_07=int(len(pool_b)), tramo_lt04=int(len(pool_g)))
    log(f'P1b de {len(pool_b):,}; P2 de {len(pool_g):,}')

    # 6) P3 elegibles; tabla de paneles
    p3_ok = np.array([s for s in p3_sids if bool(mi.at[s, 'ok'])])
    rep['p3'] = dict(con_MH=int(len(p3_sids)), elegibles=int(len(p3_ok)))
    rows = []
    for name, sids in (('P1', p1_sids), ('P1b', p1b_sids), ('P2', p2_sids), ('P3', p3_ok)):
        for k, s in enumerate(sids):
            rows.append(dict(molecule_id=f'{name}_{k:03d}', panel=name, sid=int(s), ik14=keys[s], smiles=smiles[s], formula=mi.at[s, 'formula'],
                             formula_ok=bool(mi.at[s, 'ok']), heavy=int(mi.at[s, 'heavy']), scaffold=scaf[s]))
    panels = pd.DataFrame(rows)
    assert panels.ik14.is_unique and panels.sid.is_unique

    # 7) vecinos de la libreria (>= 0,7) y mejor Tanimoto de los paneles
    def run_nb():
        with Pool(a.workers, initializer=_init_lib, initargs=(lib_smiles,)) as pool:
            res = pool.map(lib_sims, panels.smiles.tolist(), chunksize=10)
        return pd.DataFrame({'molecule_id': panels.molecule_id, 'best': [r[0] for r in res], 'nb': [json.dumps(r[1]) for r in res]})
    nb = cached('panel_neighbors.parquet', run_nb)
    assert (nb.molecule_id.values == panels.molecule_id.values).all()
    panels['best_tani_lib'] = nb.best.values
    panels['n_lib_ge07'] = [len(json.loads(x)) for x in nb.nb]

    # 8) exclusiones de la libreria
    dec = panels.panel.isin(['P1', 'P1b', 'P2']).values
    sib_idx = set()
    for x in nb.nb.values[dec]:
        sib_idx.update(json.loads(x))
    dec_scaf = set(panels.scaffold.values[dec])
    all_keys = set(panels.ik14)
    same_key = np.isin(lib_keys, list(all_keys))
    by_scaf = np.isin(lib_scaf, list(dec_scaf))
    by_tani = np.zeros(len(L), bool)
    by_tani[list(sib_idx)] = True
    ms_ok = ~(same_key | by_scaf | by_tani)
    plus_ok = ~same_key
    rep['libreria'] = dict(con_consenso=int(len(L)), misma_clave_que_un_panel=int(same_key.sum()), mismo_andamio_que_P1_P1b_P2=int(by_scaf.sum()),
                           tanimoto_ge07_con_P1_P1b_P2=int(by_tani.sum()), MS=int(ms_ok.sum()), MS_plus=int(plus_ok.sum()))
    log(f"libreria: {rep['libreria']}")

    # 9) reserva por andamio y validacion (2 % de los andamios restantes)
    reserved = set(panels.scaffold)
    panel_sids = set(panels.sid)
    real_rows = np.flatnonzero((lib_m == LIB_E180) & (mode_m == 1) & np.isin(add_m, ADDUCTS) & (sid_m >= 0))
    rs = sid_m[real_rows]
    keep_mol = np.array([(s not in panel_sids) and (scaf[s] not in reserved) for s in rs])
    dropped_res = np.unique(rs[~keep_mol])
    real_rows, rs = real_rows[keep_mol], rs[keep_mol]
    fold_of = {s: ('val' if H(scaf[s]) % 1000 < 20 else 'train') for s in np.unique(rs)}
    rep['reserva'] = dict(andamios_reservados=len(reserved), estructuras_fuera_por_reserva=int(len(dropped_res)),
                          estructuras_reales=int(len(fold_of)), estructuras_val=int(sum(v == 'val' for v in fold_of.values())))
    tr_sc = {scaf[s] for s, f in fold_of.items()}
    assert not (tr_sc & reserved) and not (set(fold_of) & panel_sids)
    log(f"reserva: {rep['reserva']}")

    # 10) espectros reales (enveda-180, positivos, aductos de MIST, <= precursor + 1, 128 picos mas intensos)
    off = np.load(SB / 'work' / 'spec_off.npy', mmap_mode='r')
    MZ = np.load(SB / 'work' / 'spec_mz.npy', mmap_mode='r')
    IT = np.load(SB / 'work' / 'spec_it.npy', mmap_mode='r')
    prec_m = meta.precursor_mz.values
    ce_m = meta.collision_energy_orig_units.astype(str).values
    cols = new_cols()
    mzs, its = [], []
    for r, s in zip(real_rows, rs):
        c = clean(MZ[off[r]:off[r + 1]], IT[off[r]:off[r + 1]], prec_m[r], KEEP_REAL)
        if c is None:
            continue
        cols['row'].append(int(r)); cols['lib'].append('enveda-180'); cols['ik14'].append(keys[s]); cols['smiles'].append(smiles[s])
        cols['adduct'].append(add_m[r]); cols['precursor'].append(float(prec_m[r])); cols['ce'].append(ce_m[r]); cols['fold'].append(fold_of[s])
        mzs.append(c[0]); its.append(c[1])
    n_real = write_slim(PAY / 'real_slim.parquet', cols, mzs, its)
    fr = pd.Series(cols['fold'])
    rep['reales'] = dict(espectros=n_real, por_pliegue=fr.value_counts().to_dict(), aductos=pd.Series(cols['adduct']).value_counts().to_dict(),
                         picos_media=float(np.mean([len(x) for x in mzs])))
    del mzs, its, cols
    log(f"reales: {rep['reales']}")

    # 11) espectros de los paneles ([M+H]+ de su libreria) y formulas
    lib_of_panel = {'P1': LIB_E180, 'P1b': LIB_E180, 'P2': LIB_E180, 'P3': LIB_NPX}
    sp_cols = dict(molecule_id=[], spectrum_id=[], adduct=[], precursor_mz=[])
    pm, pi = [], []
    pidx = np.flatnonzero(np.isin(sid_m, panels.sid.values))
    by_sid = {}
    for k in pidx:
        by_sid.setdefault(int(sid_m[k]), []).append(int(k))
    for r in panels.itertuples(index=False):
        for k in by_sid.get(r.sid, []):
            if add_m[k] != HPLUS or mode_m[k] != 1 or lib_m[k] != lib_of_panel[r.panel]:
                continue
            c = clean(MZ[off[k]:off[k + 1]], IT[off[k]:off[k + 1]], prec_m[k], KEEP_REAL)
            if c is None:
                continue
            sp_cols['molecule_id'].append(r.molecule_id); sp_cols['spectrum_id'].append(f'{r.molecule_id}_{len(pm)}')
            sp_cols['adduct'].append(HPLUS); sp_cols['precursor_mz'].append(float(prec_m[k]))
            pm.append(c[0]); pi.append(c[1])
    t = pa.table({**{k: pa.array(v) for k, v in sp_cols.items()}, 'ms2_mzs': list_col(pm, np.float64), 'ms2_normalized_intensities': list_col(pi, np.float64)})
    pq.write_table(t, PAY / 'panel_spectra.parquet', compression='zstd')
    nsp = pd.Series(sp_cols['molecule_id']).value_counts()
    panels['n_spectra'] = panels.molecule_id.map(nsp).fillna(0).astype(int)
    assert (panels.n_spectra > 0).all(), 'panel molecule without [M+H]+ spectra'
    panels.to_parquet(PRIV / 'panels.parquet', index=False)
    pd.DataFrame({'molecule_id': panels.molecule_id, 'tag': 'true', 'formula': panels.formula}).to_parquet(PAY / 'panel_formulas.parquet', index=False)
    fpk = np.zeros((len(panels), 512), np.uint8)
    for i, s in enumerate(panels.smiles):
        b = np.zeros(4096, np.uint8)
        b[list(AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=4096).GetOnBits())] = 1
        fpk[i] = np.packbits(b, bitorder='little')
    np.save(PAY / 'panel_fp_check.npy', fpk)
    rep['paneles'] = {p: dict(n=int(len(d)), espectros=int(d.n_spectra.sum()), mejor_tanimoto_mediana=float(d.best_tani_lib.median()),
                              atomos_pesados_mediana=float(d.heavy.median()), con_vecina_ge07=int((d.n_lib_ge07 > 0).sum()))
                      for p, d in panels.groupby('panel', sort=False)}
    log(f"paneles: {rep['paneles']}")

    # 12) espectros simulados crudos: misma fuente y orden que build_parent_lib (primera fuente con 3 energias y >= 3 bins)
    want = {s: i for i, s in enumerate(lib_smiles_all)}
    srcs = [d for d in sorted((POOLSIM / 'runpod' / 'output').glob('part_*')) if (d / 'OK').exists()]
    srcs += [EXP / 'parent_evidence_g1b_20261206' / 'runpod' / 'output_v1', EXP / 'parent_anchor_e2e_20261206' / 'runpod2' / 'output_parents',
             EXP / 'parent_evidence_g1_20261205' / 'runpod' / 'output_v1']
    pos_in_L = {int(i): k for k, i in enumerate(L)}
    status = np.zeros(len(lib_smiles_all), bool)
    rng_par = np.random.default_rng(SEED + 1)
    par_full, par_top, par_cols = [], [], new_cols()
    used, lib_count, n_sim, n_peaks, sim_struct = {}, {}, 0, 0, set()
    writer = pq.ParquetWriter(PAY / 'sim_slim.parquet', SLIM_SCHEMA, compression='zstd')
    for d in srcs:
        sm = json.loads((d / 'g1_smiles.json').read_bytes())
        z = np.load(d / 'g1_pred.npz')
        zoff, zmz, zit, full = z['off'], z['mz'], z['it'], z['have'].all(1)
        n = 0
        cols, smz, sit = new_cols(), [], []
        for j, s in enumerate(sm):
            i = want.get(s)
            if i is None or status[i] or not full[j]:
                continue
            prec = float(lib_mass_all[i] + PROTON)
            specs = [(zmz[zoff[j * 3 + t]:zoff[j * 3 + t + 1]], zit[zoff[j * 3 + t]:zoff[j * 3 + t + 1]]) for t in range(3)]
            bins = set()
            for mz_, it_ in specs:
                ok = (mz_ < prec - 1.5) & (it_ > 0)
                bins.update(np.round(mz_[ok] / 0.01).astype(np.int64).tolist())
            if len(bins) < 3:                                   # ps_consensus devolveria None: la build siguio buscando
                continue
            status[i] = True
            n += 1
            k = pos_in_L.get(i)
            if k is None or not plus_ok[k]:
                continue
            tag = 'sim_ms' if ms_ok[k] else 'sim_plus'
            for t, (mz_, it_) in enumerate(specs):
                c = clean(mz_, it_, prec, KEEP_SIM, FLOOR_SIM)
                if c is None:
                    continue
                vals = (('row', int(i) * 3 + t), ('lib', tag), ('ik14', lib_keys[k]), ('smiles', lib_smiles_all[i]), ('adduct', HPLUS),
                        ('precursor', prec), ('ce', ('20', '40', '60')[t]), ('fold', 'train'))
                for kk, vv in vals:
                    cols[kk].append(vv)
                smz.append(c[0]); sit.append(c[1])
                lib_count[tag] = lib_count.get(tag, 0) + 1
                sim_struct.add(lib_keys[k])
                n_peaks += len(c[0])
                if tag == 'sim_ms' and len(par_full) < N_PARITY and rng_par.random() < 0.0025:
                    for kk, vv in vals:
                        par_cols[kk].append(vv)
                    par_full.append(clean(mz_, it_, prec, 10 ** 6, FLOOR_SIM)); par_top.append(c)
        if smz:
            writer.write_table(slim_table(cols, smz, sit))
            n_sim += len(smz)
        used[str(d.relative_to(EXP)).replace('\\', '/')] = n
        log(f'{d.relative_to(EXP)}: {n:,} estructuras asignadas; {len(smz):,} espectros escritos')
        del z, zoff, zmz, zit, cols, smz, sit
    writer.close()
    got = set(np.flatnonzero(status).tolist())
    assert got == set(L.tolist()), f'asignacion distinta de con_consenso: {len(got ^ set(L.tolist()))} diferencias'
    write_slim(PAY / 'sim_parity_full.parquet', par_cols, [x[0] for x in par_full], [x[1] for x in par_full])
    write_slim(PAY / 'sim_parity_top.parquet', par_cols, [x[0] for x in par_top], [x[1] for x in par_top])
    rep['simulados'] = dict(espectros=n_sim, por_brazo=lib_count, estructuras=len(sim_struct), picos_media=n_peaks / max(n_sim, 1), fuentes=used,
                            paridad=len(par_full))
    log(f"simulados: {rep['simulados']}")

    # 13) estructuras para el modelo de longitud de FRIGID (solo del pliegue de entrenamiento)
    tr = sorted(s for s, f in fold_of.items() if f == 'train')
    pick = np.random.default_rng(SEED + 2).choice(tr, size=min(N_LEN, len(tr)), replace=False)
    (PAY / 'len_train_smiles.txt').write_text('\n'.join(smiles[s] for s in np.sort(pick)) + '\n', encoding='utf-8')

    files = sorted(p.name for p in PAY.iterdir() if p.is_file() and p.name != 'MANIFEST.json')
    rep['payload_sha256'] = {f: sha(PAY / f) for f in files}
    rep['payload_bytes'] = {f: (PAY / f).stat().st_size for f in files}
    rep['parametros'] = dict(seed=SEED, n_draw=N_DRAW, n_panel=N_PANEL, adducts=ADDUCTS, keep_real=KEEP_REAL, keep_sim=KEEP_SIM, floor_sim=FLOOR_SIM,
                             max_scaf_group=MAX_SCAF_GROUP, tani_sib=TANI_SIB, allowed=sorted(ALLOWED), max_subsets=MAX_SUBSETS)
    rep['segundos'] = round(time.time() - T0, 1)
    (PAY / 'MANIFEST.json').write_text(json.dumps(dict(sha256=rep['payload_sha256'], bytes=rep['payload_bytes']), indent=1), encoding='utf-8')
    (RES / 'prepare.json').write_text(json.dumps(jsonable(rep), indent=1, ensure_ascii=False, default=str), encoding='utf-8')
    log('PREPARE_DONE')


if __name__ == '__main__':
    main()
