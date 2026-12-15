"""C0: contratos del payload antes de subirlo al pod (PROTOCOL 4-6 y adenda A).

    .venv\\Scripts\\python.exe -I -X utf8 experiments\\glacier_tims_c0_20261207\\check_contracts.py

Comprueba, sin entrenar ni puntuar nada:
  1. reserva: ninguna identidad de entrenamiento es de un panel, comparte andamio con uno o tiene Tanimoto >= 0,7 con
     alguno (recalculado sobre las estructuras del payload);
  2. validacion y entrenamiento disjuntos por andamio; validacion ~2 % de las unidades y del prefijo de cualquier N;
  3. espectros de entrenamiento: 7 aductos con nombre de ms-pred, energia 20/40/60, picos finitos, maximo 1,
     m/z <= precursor + 2, filas de una unidad contiguas y orden = rango de la unidad;
  3b. alineacion: 3.000 filas al azar son, pico por pico, espectros de la cache de sigbench de su estructura, aducto,
     energia y precursor (agregado tras la primera corrida, que emparejo filas desplazadas);
  4. entradas del runner: mid unico sin identidades, >= 4 candidatas unicas (tambien por SMILES canonico e InChIKey14
     de RDKit), una sola verdadera (private/cands),
     un aducto y un modo por item, aductos de ms-pred cubiertos por el runner (o su copia negativa), instrumento QTOF,
     la verdadera no siempre en la misma posicion; division pos/neg completa; verdad de validacion coherente;
  5. senuelos: sin claves de paneles ni de validacion, sin formulas de paneles ni de las 500, sin andamios de paneles,
     Tanimoto < 0,7 con los paneles (recalculado), todos con formula de alguna identidad de entrenamiento;
  6. paneles fuera del entrenamiento tambien por SMILES; ninguna candidata de panel es senuelo;
  7. checkpoint Z y runner del paquete = los verificados (results/package.json); copia negativa = runner + diff.
Escribe results/check_contracts.json; sale con codigo 1 si algo falla.
"""
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog('rdApp.*')
T0 = time.time()
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LB = ROOT / 'experiments' / 'fp_sim_teacher_b0_20261207'
PAY, PRIV = HERE / 'payload', HERE / 'private'
MSP_ADD = {'[M+H]+', '[M-H]-', '[M+CHO2]-', '[M+Na]+', '[M+NH4]+', '[M+Cl]-', '[M+K]+'}
COV = {1: {'[M+H]+', '[M+Na]+'}, -1: {'[M-H]-', '[M+CHO2]-'}}
res = {}


def check(name, ok, **info):
    res[name] = dict(ok=bool(ok), **info)
    print(f"[{time.time() - T0:6.1f}s] {'PASS' if ok else 'FAIL'} {name} {json.dumps(info, default=str)[:300]}", flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
p = pd.read_parquet(LB / 'private' / 'panels.parquet')
tsc = pd.read_parquet(LB / 'prep_cache' / 'train_scaf.parquet')
scaf_of = dict(zip(tsc.sid.values, tsc.scaf.values))
pscaf = {scaf_of.get(int(s)) for s in p.sid} - {None, ''}
p_fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in p.smiles]

# 3. espectros de entrenamiento
t = pq.read_table(PAY / 'train_spectra.parquet')
m = t.drop(['mz', 'it']).to_pandas()
mzc, itc = t['mz'].combine_chunks(), t['it'].combine_chunks()
off = np.asarray(mzc.offsets)
mzv, itv = np.asarray(mzc.values), np.asarray(itc.values)
seg_max = np.maximum.reduceat(itv, off[:-1]) if len(itv) else np.zeros(0)
seg_mzmax = np.maximum.reduceat(mzv, off[:-1])
u = m.unit.values
starts = np.flatnonzero(np.r_[True, u[1:] != u[:-1]])
order_ok = bool((np.diff(m.order.values) >= 0).all() and len(set(u[starts])) == len(starts)
                and (m.groupby('unit').order.nunique() == 1).all() and m.order.max() + 1 == len(starts))
above = int((seg_mzmax > m.precursor.values + 2.0 + 1e-3).sum())
check('3_train_spectra', set(m.adduct) <= MSP_ADD and set(m.ce.round(3)) <= {20.0, 40.0, 60.0}
      and np.isfinite(mzv).all() and np.isfinite(itv).all() and (np.diff(off) > 0).all()
      and np.allclose(seg_max, 1.0, atol=1e-4) and above == 0 and order_ok,
      rows=len(m), units=len(starts), adducts=m.adduct.value_counts().to_dict(), order_contiguous=order_ok,
      rows_with_peak_above_prec_plus2=above)

# 3b. alineacion: cada fila muestreada es, pico por pico, un espectro de la cache de sigbench de la misma estructura,
#     aducto, energia y precursor (la primera corrida de prepare.py emparejo filas desplazadas)
SB = ROOT / 'experiments' / 'sigbench_20261202' / 'data'
REV = {'[M+H]+': '[M+H]+', '[M-H]-': '[M-H]-', '[M+CHO2]-': '[M+CH2O2-H]-', '[M+Na]+': '[M+Na]+',
       '[M+NH4]+': '[M+NH4]+', '[M+Cl]-': '[M+Cl]-', '[M+K]+': '[M+K]+'}
ts = pd.read_parquet(SB / 'aux' / 'train_structs.parquet', columns=['sid', 'key', 'smiles'])
sid_of = dict(zip(zip(ts.smiles.values, ts.key.values), ts.sid.values))
samp = np.sort(np.random.default_rng(7).choice(len(m), size=min(3000, len(m)), replace=False))
need = {int(sid_of[(m.smiles.values[i], m.ik14.values[i])]) for i in samp}
smeta = pd.read_parquet(SB / 'work' / 'spec_meta.parquet', columns=['sid', 'lib', 'adduct', 'ce_mean', 'ce_n', 'precursor_mz'])
coff = np.load(SB / 'work' / 'spec_off.npy', mmap_mode='r')
cmz = np.load(SB / 'work' / 'spec_mz.npy', mmap_mode='r')
cit = np.load(SB / 'work' / 'spec_it.npy', mmap_mode='r')
sm = smeta[smeta.sid.isin(need) & (smeta.lib == 0) & (smeta.ce_n == 1)]
rows_of = {}
for r, s_, ad_, ce_, pr_ in zip(sm.index.values, sm.sid.values, sm.adduct.values, sm.ce_mean.values, sm.precursor_mz.values):
    rows_of.setdefault((int(s_), ad_, float(ce_), float(pr_)), []).append(int(r))
miss = []
for i in samp:
    s_ = int(sid_of[(m.smiles.values[i], m.ik14.values[i])])
    a_, b_ = off[i], off[i + 1]
    pm, pi = mzv[a_:b_], itv[a_:b_]
    hit = False
    for r in rows_of.get((s_, REV[m.adduct.values[i]], float(m.ce.values[i]), float(m.precursor.values[i])), []):
        cm_ = np.asarray(cmz[coff[r]:coff[r + 1]], np.float32)
        ci_ = np.asarray(cit[coff[r]:coff[r + 1]], np.float32)
        if len(cm_) == len(pm) and np.array_equal(cm_, pm) and np.array_equal(ci_, pi):
            hit = True
            break
    if not hit:
        miss.append(int(i))
check('3b_alignment_vs_cache', not miss, sampled=len(samp), unmatched=len(miss), first_unmatched=miss[:5])

# 1. reserva
ids = m.drop_duplicates('ik14')[['ik14', 'smiles', 'split']]
tr_keys = set(ids.ik14)
fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in ids.smiles]
maxt = np.zeros(len(fps))
for f in p_fps:
    maxt = np.maximum(maxt, np.array(DataStructs.BulkTanimotoSimilarity(f, fps)))


def scaf(smi, key):
    mol = Chem.MolFromSmiles(smi)
    try:
        s = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    except Exception:
        s = ''
    return s or key


tr_scaf = [scaf(s, k) for s, k in zip(ids.smiles, ids.ik14)]
check('1_reserve', not (tr_keys & set(p.ik14)) and not (set(tr_scaf) & pscaf) and float(maxt.max()) < 0.7
      and not (set(ids.smiles) & set(p.smiles)),
      identities=len(ids), max_tanimoto_to_panels=round(float(maxt.max()), 4), shared_scaffolds=len(set(tr_scaf) & pscaf))

# 2. validacion
ids = ids.assign(scaf=tr_scaf)
sv = set(ids.scaf[ids.split == 'val'])
st = set(ids.scaf[ids.split == 'train'])
uu = m.drop_duplicates('unit')
share = float((uu.split == 'val').mean())
pref = {n: float((uu.split.values[:n] == 'val').mean()) for n in (5000, 30000, 100000)}
check('2_validation', not (sv & st) and 0.015 < share < 0.025 and all(0.01 < v < 0.03 for v in pref.values()),
      val_units=int((uu.split == 'val').sum()), share=round(share, 4), prefix_share=pref, shared_scaffolds=len(sv & st))

# 4. entradas del runner
cd = pd.read_parquet(PRIV / 'cands.parquet')
it = pd.read_parquet(PRIV / 'items.parquet')
truth_of = cd[cd.is_truth].groupby('mid').cand.agg(list)
pos_hist = Counter()
bad = []
seen = set()
_ident = {}


def ident(smi):
    """(SMILES canonico, InChIKey14 de RDKit) con cache: dos candidatas de una lista no pueden ser la misma estructura."""
    if smi not in _ident:
        mol = Chem.MolFromSmiles(smi)
        _ident[smi] = (Chem.MolToSmiles(mol), Chem.MolToInchiKey(mol)[:14]) if mol is not None else (None, None)
    return _ident[smi]
for sset in ('val', 'decide', 'other', 'wide'):
    full = json.loads((PAY / f'runner_{sset}.json').read_text(encoding='utf-8'))
    parts = {mm: json.loads((PAY / f'runner_{sset}_{mm}.json').read_text(encoding='utf-8')) for mm in ('pos', 'neg')}
    if sorted(x['mid'] for x in full) != sorted(x['mid'] for v in parts.values() for x in v):
        bad.append(f'{sset}: pos/neg split incomplete')
    for x in full:
        mid = x['mid']
        if mid in seen or not mid.startswith(sset + '|') or set(x) != {'mid', 'cands', 'spectra'}:
            bad.append(f'{mid}: id/fields')
        seen.add(mid)
        c = x['cands']
        tl = truth_of.get(mid, [])
        if len(c) < 4 or len(set(c)) != len(c) or len(tl) != 1 or tl[0] not in c:
            bad.append(f'{mid}: candidates')
            continue
        idn = [ident(s) for s in c]
        iks = [k_ for _, k_ in idn if k_]
        if any(cs is None for cs, _ in idn) or len({cs for cs, _ in idn}) != len(c) or len(set(iks)) != len(iks):
            bad.append(f'{mid}: repeated structure among candidates')
            continue
        pos_hist[(sset, c.index(tl[0]) == 0)] += 1
        ad = {s['adduct'] for s in x['spectra']}
        md = {s['mode'] for s in x['spectra']}
        if len(ad) != 1 or len(md) != 1 or not ad <= COV[md.pop()] or {s['instr'] for s in x['spectra']} != {'QTOF'}:
            bad.append(f'{mid}: spectra')
        for s in x['spectra']:
            if len(s['mz']) != len(s['it']) or not len(s['mz']) or max(s['it']) <= 0:
                bad.append(f'{mid}: peaks')
vt = json.loads((PAY / 'val_truth.json').read_text(encoding='utf-8'))
vt_ok = all(truth_of.get(k, [None])[0] == v for k, v in vt.items()) and set(vt) == set(it.mid[it.set == 'val'])
first_share = {s: round(pos_hist[(s, True)] / max(1, pos_hist[(s, True)] + pos_hist[(s, False)]), 3) for s in ('val', 'decide', 'other', 'wide')}
check('4_runner_inputs', not bad and vt_ok and all(v < 0.2 for v in first_share.values()) and seen == set(it.mid),
      items=len(seen), problems=bad[:5], truth_first_share=first_share, val_truth_ok=vt_ok)

# 5. senuelos
d = pd.read_parquet(PAY / 'decoys.parquet')
val_keys = set(m.ik14[m.split == 'val'])
it_forms = set(it.formula[it.set == 'val']) | set(p.formula)
d_fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in d.smiles]
dmax = np.zeros(len(d_fps))
for f in p_fps:
    dmax = np.maximum(dmax, np.array(DataStructs.BulkTanimotoSimilarity(f, d_fps)))
d_scaf = [scaf(s, k) for s, k in zip(d.smiles, d.ik14)]
tr_forms = set(m.formula[m.split == 'train'])
check('5_decoys', not (set(d.ik14) & set(p.ik14)) and not (set(d.ik14) & val_keys) and not (set(d.formula) & it_forms)
      and not (set(d_scaf) & pscaf) and float(dmax.max()) < 0.7 and set(d.formula) <= tr_forms and d.ik14.is_unique,
      decoys=len(d), formulas=int(d.formula.nunique()), max_tanimoto_to_panels=round(float(dmax.max()), 4))

# 6. candidatas de paneles y validacion nunca son senuelos ni identidades de panel en el entrenamiento
ck = set(cd.cand_key)
check('6_no_overlap', not (ck & set(d.ik14)) and not (set(p.ik14) & tr_keys),
      candidate_keys=len(ck), candidates_that_are_decoys=len(ck & set(d.ik14)))

# 7. paquete y copia negativa
pk = json.loads((HERE / 'results' / 'package.json').read_text(encoding='utf-8'))
z = PAY / 'casmi26-glacier' / 'ckpt' / 'glacier.pt'
rn = PAY / 'casmi26-glacier' / 'gl_runner.py'
neg = HERE / 'pod' / 'gl_runner_neg.py'
diff = (HERE / 'results' / 'gl_runner_neg.diff').read_text(encoding='utf-8')
d_lines = [ln for ln in diff.splitlines() if ln[:1] in '+-' and not ln.startswith(('+++', '---'))]
# el manifiesto del paquete lista dataset-metadata.json, que la descarga de Kaggle no incluye (no es codigo ni pesos)
check('7_package', sha(z) == pk['glacier_pt']['sha256'] and sha(rn) == pk['runner_sha256'] and pk['summary']['bad'] == 0
      and set(pk['missing']) <= {'dataset-metadata.json'} and not pk['extra'] and len(d_lines) == 4 and neg.exists(),
      glacier_pt=sha(z)[:16], runner=sha(rn)[:16], diff_lines=len(d_lines), missing=pk['missing'])

files = sorted(f for f in PAY.glob('*') if f.is_file())
res['payload_sha256'] = {f.name: sha(f) for f in files}
res['seconds'] = round(time.time() - T0, 1)
ok = all(v['ok'] for k, v in res.items() if isinstance(v, dict) and 'ok' in v)
res['all_pass'] = ok
(HERE / 'results' / 'check_contracts.json').write_text(json.dumps(res, indent=1, default=str), encoding='utf-8')
print('ALL PASS' if ok else 'SOME CHECK FAILED', flush=True)
sys.exit(0 if ok else 1)
