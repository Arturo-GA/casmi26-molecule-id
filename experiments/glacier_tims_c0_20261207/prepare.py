"""C0 (linea C), preparacion local en CPU (PROTOCOL 4 y 6): reserva, unidades de entrenamiento y validacion,
candidatas de los paneles y de la eleccion A/AC, entradas del runner y senuelos de la etapa contrastiva.

    .venv\\Scripts\\python.exe -I -X utf8 experiments\\glacier_tims_c0_20261207\\prepare.py [--workers 6]

Solo lee la cache de sigbench (espectros del train oficial), train_structs, pool_meta y los paneles de la linea B con
sus andamios (private/panels.parquet, prep_cache/train_scaf.parquet); no escribe en esas carpetas. No entrena ni mira
resultados de ningun modelo.
Escribe:
  payload/train_spectra.parquet  un espectro de una energia por fila (identidades de la reserva): unit, order, split,
                                 smiles, formula, ik14, adduct (nombre de ms-pred), ce, precursor, mz, it
  payload/runner_val.json        500 moleculas de validacion, items [M+H]+ y [M-H]- (ISO-cerca), para elegir A o AC
  payload/runner_decide.json     P1, P1b y P2 en [M+H]+ y [M-H]- (ISO-cerca): lo que decide
  payload/runner_other.json      P3 en [M+H]+ y [M-H]-; todos los paneles en [M+Na]+ y [M+CHO2]- (ISO-cerca)
  payload/runner_wide.json       P1 + P1b en [M+H]+ y [M-H]- (ISO-amplio)
  payload/decoys.parquet         estructuras del pool admitidas como senuelos de la etapa contrastiva
  private/cands.parquet          una fila por (item, candidata): verdadera, clave, origen, Tanimoto con la verdadera
  private/items.parquet          una fila por item: conjunto, panel, molecula, aducto, espectros, atomos pesados
  results/prepare.json           conteos y exclusiones
Los items del runner no llevan identidades: mid = conjunto|numero|aducto y las candidatas van en orden barajado.
"""
import argparse
import hashlib
import json
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SB = ROOT / 'experiments' / 'sigbench_20261202' / 'data'
LB = ROOT / 'experiments' / 'fp_sim_teacher_b0_20261207'
PAY, PRIV, RES = HERE / 'payload', HERE / 'private', HERE / 'results'

SEED = 20261207
TEST = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+',
        '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-']
# aductos de enveda-180 en el test -> nombre de ms-pred (common/chem_utils.py ion2onehot_pos)
MSPRED = {'[M+H]+': '[M+H]+', '[M-H]-': '[M-H]-', '[M+CH2O2-H]-': '[M+CHO2]-', '[M+Na]+': '[M+Na]+',
          '[M+NH4]+': '[M+NH4]+', '[M+Cl]-': '[M+Cl]-', '[M+K]+': '[M+K]+'}
TAG = {'[M+H]+': 'MH', '[M-H]-': 'MmH', '[M+Na]+': 'MNa', '[M+CH2O2-H]-': 'MFA'}
LIB_E180, LIB_NPX = 0, 9
TANI_SIB, VAL_SHARE, N_VAL_SEL = 0.7, 0.02, 500
N_NEAR, N_WIDE, MIN_CANDS = 19, 49, 4
VALID = {'C', 'N', 'P', 'O', 'S', 'Si', 'I', 'H', 'Cl', 'F', 'Br', 'B', 'Se', 'Fe', 'Co', 'As', 'Na', 'K'}
T0 = time.time()
_G = {}


def log(msg):
    print(f'[{time.time() - T0:7.1f}s] {msg}', flush=True)


def hseed(*parts):
    return int(hashlib.sha256('|'.join(str(p) for p in (SEED,) + parts).encode()).hexdigest()[:16], 16)


def mol_ok(smi):
    """Reglas del runner (canon: atomos de VALID_ELEMENTS, <= 100 pesados) mas: un solo fragmento y carga neta 0."""
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None
    if m is None:
        return None, 'parse'
    if any(a.GetSymbol() not in VALID for a in m.GetAtoms()):
        return None, 'element'
    if len(Chem.GetMolFrags(m)) != 1:
        return None, 'fragments'
    if Chem.GetFormalCharge(m) != 0:
        return None, 'charge'
    if m.GetNumHeavyAtoms() > 100:
        return None, 'heavy>100'
    return m, ''


def scaf_of_mol(m, key):
    """= prep_cache/train_scaf.parquet de la linea B (MurckoScaffoldSmiles; sin anillos -> la propia clave)."""
    try:
        s = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
    except Exception:
        s = ''
    return s or key


# ------------------------------------------------------------------ trabajadores (nivel de modulo: Windows usa spawn)
def _init_panel(bins):
    _G['panel'] = [DataStructs.ExplicitBitVect(b) for b in bins]
    _G['gen'] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def pool_info(args):
    """estructura del pool -> (valida, motivo, pesados, andamio, max Tanimoto con los paneles)"""
    smi, key = args
    m, why = mol_ok(smi)
    if m is None:
        return False, why, 0, '', 0.0
    t = max(DataStructs.BulkTanimotoSimilarity(_G['gen'].GetFingerprint(m), _G['panel']))
    return True, '', int(m.GetNumHeavyAtoms()), scaf_of_mol(m, key), float(t)


def ident_info(smi):
    m, why = mol_ok(smi)
    return (why or 'ok'), (int(m.GetNumHeavyAtoms()) if m is not None else 0)


def canon(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None
    return Chem.MolToSmiles(m) if m is not None else ''


# ------------------------------------------------------------------ utilidades
def list_col(chunks, dtype):
    lens = np.fromiter((len(c) for c in chunks), np.int64, len(chunks))
    off = np.zeros(len(chunks) + 1, np.int64)
    np.cumsum(lens, out=off[1:])
    vals = np.concatenate(chunks).astype(dtype) if len(chunks) else np.zeros(0, dtype)
    return pa.LargeListArray.from_arrays(pa.array(off, pa.int64()), pa.array(vals))


def jdump(path, obj):
    path.write_text(json.dumps(obj, separators=(',', ':'), allow_nan=False), encoding='utf-8')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    for d in (PAY, PRIV, RES):
        d.mkdir(exist_ok=True)
    rep = dict(seed=SEED)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    # 1) datos
    meta = pd.read_parquet(SB / 'work' / 'spec_meta.parquet',
                           columns=['sid', 'lib', 'adduct', 'mode', 'ce_mean', 'ce_n', 'precursor_mz', 'instr'])
    ts = pd.read_parquet(SB / 'aux' / 'train_structs.parquet', columns=['sid', 'key', 'smiles', 'formula', 'n_heavy'])
    assert (ts.sid.values == np.arange(len(ts))).all()
    p = pd.read_parquet(LB / 'private' / 'panels.parquet')
    tsc = pd.read_parquet(LB / 'prep_cache' / 'train_scaf.parquet')
    pool = pd.read_parquet(SB / 'aux' / 'pool_meta.parquet', columns=['key', 'smiles', 'formula', 'src'])
    off = np.load(SB / 'work' / 'spec_off.npy', mmap_mode='r')
    MZ = np.load(SB / 'work' / 'spec_mz.npy', mmap_mode='r')
    IT = np.load(SB / 'work' / 'spec_it.npy', mmap_mode='r')
    assert len(off) == len(meta) + 1
    smi_of = dict(zip(ts.sid.values, ts.smiles.values))
    key_of = dict(zip(ts.sid.values, ts.key.values))
    form_of = dict(zip(ts.sid.values, ts.formula.values))
    scaf_of = dict(zip(tsc.sid.values, tsc.scaf.values))
    log(f'datos: {len(meta)} espectros, {len(ts)} estructuras, {len(p)} moleculas de paneles, pool {len(pool)}')

    # 2) reserva sin hermanos (PROTOCOL 4.4; la misma regla que census.py / census_train.py)
    e = meta[(meta.lib == LIB_E180) & meta.adduct.isin(TEST)]
    e_sids = np.array(sorted(set(e.sid)))
    panel_sids = set(p.sid.astype(int))
    pscaf = {scaf_of.get(s) for s in panel_sids} - {None, ''}
    by_scaf = np.array([scaf_of.get(int(s)) in pscaf for s in e_sids])
    p_mols = [Chem.MolFromSmiles(s) for s in p.smiles]
    assert all(m is not None for m in p_mols)
    p_fps = [gen.GetFingerprint(m) for m in p_mols]
    e_fp = []
    for s in e_sids:
        m = Chem.MolFromSmiles(smi_of.get(int(s), '')) if isinstance(smi_of.get(int(s)), str) else None
        e_fp.append(gen.GetFingerprint(m) if m is not None else None)
    idx = np.array([i for i, f in enumerate(e_fp) if f is not None])
    fps = [e_fp[i] for i in idx]
    near = np.zeros(len(e_sids), bool)
    for f in p_fps:
        sims = np.array(DataStructs.BulkTanimotoSimilarity(f, fps))
        near[idx[sims >= TANI_SIB]] = True
    out = np.isin(e_sids, list(panel_sids)) | by_scaf | near
    keep = set(int(s) for s in e_sids[~out])
    k = e[e.sid.isin(keep)]
    rep['reserve'] = dict(identities=len(keep), spectra=int(len(k)), excluded=int(out.sum()))
    assert len(keep) == 168123 and len(k) == 763540, rep['reserve']           # = census_train.json
    log(f"reserva: {rep['reserve']}")

    # 3) identidades validas para GLACIER (reglas del runner + un fragmento + carga 0)
    ks = sorted(keep)
    with Pool(a.workers) as pw:
        info = pw.map(ident_info, [smi_of[s] for s in ks], chunksize=500)
    why = pd.Series([w for w, _ in info], index=ks)
    heavy_of = {s: h for s, (_, h) in zip(ks, info)}
    valid_ids = set(why.index[why == 'ok'])
    rep['identities_invalid'] = why[why != 'ok'].value_counts().astype(int).to_dict()
    log(f"identidades validas {len(valid_ids)}; fuera {rep['identities_invalid']}")

    # 4) validacion: 2 % de los andamios de la reserva (semilla 20261207)
    rng = np.random.default_rng(SEED)
    scaf_k = {s: (scaf_of.get(s) or f'sid{s}') for s in ks}
    uniq = np.array(sorted(set(scaf_k.values())))
    n_val_sc = int(round(VAL_SHARE * len(uniq)))
    val_sc = set(uniq[rng.permutation(len(uniq))[:n_val_sc]].tolist())
    is_val = {s: scaf_k[s] in val_sc for s in ks}
    rep['validation'] = dict(scaffolds_total=int(len(uniq)), scaffolds_val=n_val_sc,
                             identities_val=int(sum(is_val[s] for s in valid_ids)),
                             identities_train=int(sum(not is_val[s] for s in valid_ids)))
    log(f"validacion: {rep['validation']}")

    # 5) unidades (identidad, aducto) con espectros de una energia; orden fijo: todas las identidades (validacion y
    #    entrenamiento mezcladas) barajadas con la semilla, todas sus unidades; asi los primeros N tienen ~2 % de validacion
    single = k[(k.ce_n == 1) & k.sid.isin(valid_ids)].copy()
    single['add_ms'] = single.adduct.map(MSPRED)
    assert single.add_ms.notna().all(), single.adduct[single.add_ms.isna()].unique()
    ids_val = np.array(sorted({s for s in single.sid.unique() if is_val[int(s)]}))
    ids_tr = np.array(sorted({s for s in single.sid.unique() if not is_val[int(s)]}))
    all_ids = np.array(sorted(set(int(s) for s in single.sid.unique())))
    order_ids = all_ids[rng.permutation(len(all_ids))]
    rank = {int(s): i for i, s in enumerate(order_ids)}
    units = single.groupby(['sid', 'add_ms']).size().reset_index(name='n')
    units['r'] = units.sid.map(rank)
    units = units.sort_values(['r', 'add_ms']).reset_index(drop=True)
    units['order'] = np.arange(len(units))
    units['unit'] = [f'u{i:06d}' for i in units.order]
    units['split'] = np.where([is_val[int(s)] for s in units.sid], 'val', 'train')
    rep['units'] = dict(total=int(len(units)), by_adduct=units.add_ms.value_counts().astype(int).to_dict(),
                        val=int((units.split == 'val').sum()),
                        val_share_first={n_: float((units.split.values[:n_] == 'val').mean()) for n_ in (1000, 20000, 60000)},
                        identities=int(units.sid.nunique()))
    log(f"unidades: {rep['units']}")

    # 6) espectros de entrenamiento -> payload/train_spectra.parquet (picos limpios de la cache, float32, maximo 1)
    # la fila de spec_meta es la fila de la cache de picos; se guarda ANTES del merge, que reinicia el indice (en la
    # primera corrida se guardo despues y cada espectro quedo con la fila de otro: check_contracts 3 lo detecto)
    single['row'] = single.index.values
    single = single.merge(units[['sid', 'add_ms', 'unit', 'order', 'split']], on=['sid', 'add_ms'], validate='many_to_one')
    assert (single.sid.values == meta.sid.values[single.row.values]).all()
    assert np.array_equal(single.precursor_mz.values, meta.precursor_mz.values[single.row.values])
    single = single.sort_values(['order', 'ce_mean', 'row']).reset_index(drop=True)
    mzs, its, npk = [], [], []
    for r in single.row.values:
        mz = np.asarray(MZ[off[r]:off[r + 1]], np.float32)
        it = np.asarray(IT[off[r]:off[r + 1]], np.float32)
        mzs.append(mz); its.append(it); npk.append(len(mz))
    npk = np.array(npk)
    good = npk > 0
    above = np.array([bool(len(x)) and float(x.max()) > p_ + 2.0 for x, p_ in zip(mzs, single.precursor_mz.values)])
    sids = single.sid.values.astype(int)
    tbl = pa.table({
        'unit': pa.array(single.unit.values), 'order': pa.array(single.order.values.astype(np.int64)),
        'split': pa.array(single.split.values), 'smiles': pa.array([smi_of[s] for s in sids]),
        'formula': pa.array([form_of[s] for s in sids]), 'ik14': pa.array([key_of[s] for s in sids]),
        'adduct': pa.array(single.add_ms.values), 'ce': pa.array(single.ce_mean.values.astype(np.float64)),
        'precursor': pa.array(single.precursor_mz.values.astype(np.float64)),
        'mz': list_col(mzs, np.float32), 'it': list_col(its, np.float32)}).filter(pa.array(good))
    pq.write_table(tbl, PAY / 'train_spectra.parquet', compression='zstd')
    rep['train_spectra'] = dict(rows=int(tbl.num_rows), empty_dropped=int((~good).sum()),
                                peaks_q05_50_95=np.percentile(npk[good], [5, 50, 95]).tolist(),
                                ce=single.ce_mean[good].round(1).value_counts().astype(int).to_dict(),
                                it_max_ok=bool(all(abs(float(x.max()) - 1.0) < 1e-4 for x, g in zip(its, good) if g)),
                                rows_with_peak_above_prec_plus2=int(above[good].sum()))
    del mzs, its
    log(f"espectros de entrenamiento: {rep['train_spectra']}")

    # 7) pool: estructuras unicas, validez, andamio y parecido con los paneles (para candidatas y senuelos)
    train_forms = set(form_of[int(s)] for s in ids_tr)
    pu = pool.drop_duplicates('key').reset_index(drop=True)
    p_valid = p.copy()
    p_valid['mol_ok'] = [mol_ok(s)[1] or 'ok' for s in p.smiles]
    val_pool_ids = [int(s) for s in ids_val]                 # candidatos de validacion se toman de aqui
    need_forms = set(p.formula) | set(form_of[s] for s in val_pool_ids) | train_forms
    pu = pu[pu.formula.isin(need_forms)].reset_index(drop=True)
    bins = [f.ToBinary() for f in p_fps]
    with Pool(a.workers, initializer=_init_panel, initargs=(bins,)) as pw:
        pinfo = pw.map(pool_info, list(zip(pu.smiles.values, pu.key.values)), chunksize=2000)
    pu['ok'] = [x[0] for x in pinfo]
    pu['why'] = [x[1] for x in pinfo]
    pu['heavy'] = [x[2] for x in pinfo]
    pu['scaf'] = [x[3] for x in pinfo]
    pu['tani_panel'] = [x[4] for x in pinfo]
    rep['pool'] = dict(unique_keys_needed_formulas=int(len(pu)), invalid=pu.why[~pu.ok].value_counts().astype(int).to_dict())
    log(f"pool: {rep['pool']}")
    pv = pu[pu.ok]
    by_form = {f: g for f, g in pv.groupby('formula')}

    def candidates(smi, keys, form, mid):
        """ISO-cerca (verdadera + 19 del pool de mayor Tanimoto) e ISO-amplio (verdadera + 49 al azar).
        Fuera las estructuras que son la verdadera o se repiten entre si aunque la clave del pool sea otra: claves dadas
        (panel, train_structs), InChIKey14 de RDKit o SMILES canonico iguales (la primera corrida dejo en P3 la verdadera
        como rival con otra clave). Devuelve tambien cuantas se saltaron por eso."""
        tm = Chem.MolFromSmiles(smi)
        t_ik, t_can = Chem.MolToInchiKey(tm)[:14], Chem.MolToSmiles(tm)
        g = by_form.get(form)
        g = g[~g.key.isin(set(keys) | {t_ik})] if g is not None else pv.iloc[:0]
        mols = [Chem.MolFromSmiles(s) for s in g.smiles]
        sims = np.array(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(tm), [gen.GetFingerprint(m) for m in mols])) \
            if len(g) else np.zeros(0)

        def take(idx, n):
            seen_ik, seen_can, out_i, dup = {t_ik} - {''}, {t_can}, [], 0
            for i in idx:
                ik, can = Chem.MolToInchiKey(mols[i])[:14], Chem.MolToSmiles(mols[i])
                if (ik and ik in seen_ik) or can in seen_can:
                    dup += 1
                    continue
                if ik:
                    seen_ik.add(ik)
                seen_can.add(can)
                out_i.append(int(i))
                if len(out_i) == n:
                    break
            return out_i, dup

        o = np.lexsort((g.key.values, -sims)) if len(g) else np.zeros(0, int)
        ni, nd = take(o, N_NEAR)
        near = g.iloc[ni].assign(tani=sims[ni])
        wi, wd = take(np.random.default_rng(hseed('wide', mid)).permutation(len(g)), N_WIDE)
        wi = sorted(wi)
        wide = g.iloc[wi].assign(tani=sims[wi])
        return near, wide, nd + wd

    # 8) espectros por (identidad, aducto, libreria) para los items del runner (todos: de una energia y fusionados)
    rows_by = {}
    want = meta[meta.sid.isin(panel_sids | set(int(s) for s in ids_val)) & meta.adduct.isin(list(TAG)) & meta.lib.isin([LIB_E180, LIB_NPX])]
    for r, s, ad, lib in zip(want.index.values, want.sid.values, want.adduct.values, want.lib.values):
        rows_by.setdefault((int(s), ad, int(lib)), []).append(int(r))
    prec_m, ce_m, cen_m, mode_m = meta.precursor_mz.values, meta.ce_mean.values, meta.ce_n.values, meta['mode'].values

    def spectra(sid, ad, lib):
        out_, n_single = [], 0
        for r in rows_by.get((sid, ad, lib), []):
            mz = np.asarray(MZ[off[r]:off[r + 1]], np.float64)
            it = np.asarray(IT[off[r]:off[r + 1]], np.float64)
            if not len(mz):
                continue
            out_.append(dict(mz=[round(float(x), 6) for x in mz], it=[round(float(x), 6) for x in it],
                             prec=round(float(prec_m[r]), 6), adduct=MSPRED[ad], mode=int(mode_m[r]), instr='QTOF',
                             instrument='timsTOF', ce=(float(ce_m[r]) if np.isfinite(ce_m[r]) else None)))
            n_single += int(cen_m[r] == 1)
        return out_, n_single

    items, cand_rows, runner = [], [], {k_: [] for k_ in ('val', 'decide', 'other', 'wide')}

    def add_item(sset, panel, molid, sid, ad, lib, smi, key, form, cands_df, heavy, nmol):
        sp, n_single = spectra(sid, ad, lib)
        if not sp:
            return False
        mid = f'{sset}|{nmol:04d}|{TAG[ad]}'
        cl = [(smi, key, True, 0, 1.0)] + [(r.smiles, r.key, False, int(r.src), float(r.tani)) for r in cands_df.itertuples()]
        o = np.random.default_rng(hseed('order', mid)).permutation(len(cl))
        cl = [cl[i] for i in o]
        runner[sset].append(dict(mid=mid, cands=[c[0] for c in cl], spectra=sp))
        items.append(dict(mid=mid, set=sset, panel=panel, molecule_id=molid, sid=sid, adduct=ad, lib=lib, heavy=heavy,
                          n_cands=len(cl), n_spectra=len(sp), n_single=n_single, formula=form, ik14=key))
        for c in cl:
            cand_rows.append(dict(mid=mid, cand=c[0], cand_key=c[1], is_truth=c[2], cand_src=c[3], tani_truth=c[4]))
        return True

    # 9) eleccion A/AC: 500 moleculas de validacion con [M+H]+ o [M-H]- y al menos 4 candidatas ISO-cerca
    elig = []
    for s in sorted(int(x) for x in ids_val):
        if not any((s, ad, LIB_E180) in rows_by for ad in ('[M+H]+', '[M-H]-')):
            continue
        g = by_form.get(form_of[s])
        n_other = 0 if g is None else int((g.key != key_of[s]).sum())
        if min(n_other, N_NEAR) + 1 >= MIN_CANDS:
            elig.append(s)
    sel = sorted(rng.choice(np.array(elig), size=min(N_VAL_SEL, len(elig)), replace=False).tolist())
    dup_skipped, val_lt4 = Counter(), 0
    for n, s in enumerate(sel):
        near, _, nd = candidates(smi_of[s], [key_of[s]], form_of[s], f'V{s}')
        dup_skipped['val'] += nd
        if len(near) + 1 < MIN_CANDS:
            val_lt4 += 1
            continue
        for ad in ('[M+H]+', '[M-H]-'):
            add_item('val', 'V', f'V_{n:03d}', s, ad, LIB_E180, smi_of[s], key_of[s], form_of[s], near, heavy_of[s], n)
    val_forms = set(form_of[s] for s in sel)
    rep['val_selection'] = dict(eligible=len(elig), selected=len(sel), lt4_after_dedup=val_lt4,
                                items={ad: sum(1 for it in items if it['set'] == 'val' and it['adduct'] == ad) for ad in ('[M+H]+', '[M-H]-')})
    log(f"eleccion A/AC: {rep['val_selection']}")

    # 10) paneles
    lib_of = {'P1': LIB_E180, 'P1b': LIB_E180, 'P2': LIB_E180, 'P3': LIB_NPX}
    rep['panels'] = {}
    nmol = 0
    for r in p_valid.itertuples(index=False):
        st = rep['panels'].setdefault(r.panel, dict(molecules=0, invalid_truth=0, lt4_near=0, items={}))
        st['molecules'] += 1
        nmol += 1
        if r.mol_ok != 'ok':
            st['invalid_truth'] += 1
            continue
        heavy = int(Chem.MolFromSmiles(r.smiles).GetNumHeavyAtoms())
        near, wide, nd = candidates(r.smiles, [r.ik14, key_of[int(r.sid)]], r.formula, r.molecule_id)
        dup_skipped[r.panel] += nd
        if len(near) + 1 < MIN_CANDS:
            st['lt4_near'] += 1
            continue
        lib = lib_of[r.panel]
        for ad in TAG:
            sset = 'decide' if (r.panel != 'P3' and ad in ('[M+H]+', '[M-H]-')) else 'other'
            if add_item(sset, r.panel, r.molecule_id, int(r.sid), ad, lib, r.smiles, r.ik14, r.formula, near, heavy, nmol):
                st['items'][TAG[ad]] = st['items'].get(TAG[ad], 0) + 1
            if r.panel in ('P1', 'P1b') and ad in ('[M+H]+', '[M-H]-'):
                add_item('wide', r.panel, r.molecule_id, int(r.sid), ad, lib, r.smiles, r.ik14, r.formula, wide, heavy, nmol)
    rep['candidates_skipped_as_duplicates'] = dict(dup_skipped)
    log(f"paneles: {rep['panels']}; candidatas saltadas por repetir la verdadera u otra candidata: {dict(dup_skipped)}")

    for sset, lst in runner.items():
        jdump(PAY / f'runner_{sset}.json', lst)
    it_df = pd.DataFrame(items)
    cd = pd.DataFrame(cand_rows)
    # para el veto de la adenda A 12.1: primera unidad de entrenamiento (orden, pliegue train) de cada candidata,
    # buscada por clave o por SMILES canonico (una misma estructura puede tener otra clave en el pool); -1 si ninguna
    tr_min = units[units.split == 'train'].groupby('sid').order.min()
    key_min, can_min = {}, {}
    with Pool(a.workers) as pw:
        tr_can = pw.map(canon, [smi_of[int(s)] for s in tr_min.index], chunksize=1000)
    for s, o_, c_ in zip(tr_min.index, tr_min.values, tr_can):
        k_ = key_of[int(s)]
        key_min[k_] = min(int(o_), key_min.get(k_, int(o_)))
        if c_:
            can_min[c_] = min(int(o_), can_min.get(c_, int(o_)))
    cd_can = [canon(x) for x in cd.cand]
    cd['cand_train_min_order'] = [min([v for v in (key_min.get(k_), can_min.get(c_)) if v is not None], default=-1)
                                  for k_, c_ in zip(cd.cand_key, cd_can)]
    cd['cand_in_train_units'] = cd.cand_train_min_order >= 0
    rep['rivals_train_match'] = dict(by_key=int(cd.cand_key.isin(set(key_min)).sum()),
                                     by_key_or_smiles=int(cd.cand_in_train_units.sum()),
                                     truths_flagged=int(cd[cd.is_truth].cand_in_train_units.sum()))
    it_df.to_parquet(PRIV / 'items.parquet', index=False)
    cd.to_parquet(PRIV / 'cands.parquet', index=False)
    rep['runner'] = {sset: dict(items=len(lst), predictions_upper=int(sum(len(x['cands']) * len({(s_['adduct'], round((s_['ce'] or -5) / 5) * 5) for s_ in x['spectra']}) for x in lst)))
                     for sset, lst in runner.items()}
    rep['rivals_in_train_units'] = dict(
        share_all=float(cd[~cd.is_truth].cand_in_train_units.mean()),
        by_set=cd[~cd.is_truth].merge(it_df[['mid', 'set']], on='mid').groupby('set').cand_in_train_units.mean().round(4).to_dict())
    log(f"runner: {rep['runner']}; rivales que son identidades de entrenamiento: {rep['rivals_in_train_units']}")

    # 11) senuelos de la etapa contrastiva: pool valido con formula de entrenamiento, sin paneles ni sus hermanos
    #     (clave, andamio, Tanimoto >= 0,7), sin identidades de validacion y sin NINGUNA estructura de una formula de
    #     panel o de las 500 de validacion (asi ninguna rival de esas listas puede aprender a 'parecer senuelo')
    val_keys = set(key_of[int(s)] for s in ids_val)
    panel_keys, panel_forms = set(p.ik14), set(p.formula)
    d = pv[pv.formula.isin(train_forms)]
    n0 = len(d)
    excl = dict(panel_key=int(d.key.isin(panel_keys).sum()), val_key=int(d.key.isin(val_keys).sum()),
                panel_scaffold=int(d.scaf.isin(pscaf).sum()), tanimoto_ge_07=int((d.tani_panel >= TANI_SIB).sum()),
                panel_or_val500_formula=int(d.formula.isin(panel_forms | val_forms).sum()))
    d = d[~d.key.isin(panel_keys | val_keys) & ~d.scaf.isin(pscaf) & (d.tani_panel < TANI_SIB) & ~d.formula.isin(panel_forms | val_forms)]
    d[['smiles', 'key', 'formula']].rename(columns={'key': 'ik14'}).to_parquet(PAY / 'decoys.parquet', index=False)
    tr_units = units[units.split == 'train']
    covered = tr_units.sid.map(lambda s: form_of[int(s)]).isin(set(d.formula))
    rep['decoys'] = dict(candidates_with_train_formula=int(n0), excluded_overlapping=excl, kept=int(len(d)),
                         formulas=int(d.formula.nunique()), train_units_with_decoys=float(covered.mean()))
    log(f"senuelos: {rep['decoys']}")

    rep['seconds'] = round(time.time() - T0, 1)
    rep['files'] = {f.name: f.stat().st_size for f in sorted(PAY.glob('*')) if f.is_file() and f.suffix in ('.parquet', '.json')}
    (RES / 'prepare.json').write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str), encoding='utf-8')
    log('escrito results/prepare.json')


if __name__ == '__main__':
    main()
