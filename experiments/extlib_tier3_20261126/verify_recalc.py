"""E2 / EXTLIB-T3: recalculo independiente de las cifras clave de runs/20261126T020840Z_main (verificacion, no es una
corrida nueva de la regla: no cambia regla, rejilla, particion ni criterio).

    .venv/Scripts/python.exe -I -B -X utf8 experiments/extlib_tier3_20261126/verify_recalc.py

Escrito el 26-nov-2026 (continuacion de la tarea E2). No importa common_t3.py ni run.py: reimplementa la carga de
MassBank B1, el coseno voraz de cell_29 (con numpy y lexsort en lugar de la lista de tuplas), la ventana de precursor,
el veto de masa, los niveles A/B de E180X, la guarda UNIQ, la particion por hash, la insercion en el puesto 3, el MRR y el
equilibrio del puesto 3. Solo usa tools/metric_key.py (la clave oficial de la metrica, lectura) para las identidades.
Compara con metrics.json y con las tablas por molecula de la corrida. Escribe verify_recalc.json y verify_recalc.log en
esta carpeta. CPU, un hilo, sin GPU, sin Kaggle, sin pesos de modelos.
"""
import os

for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[_v] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import Descriptors  # noqa: E402

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import metric_key as MK  # noqa: E402  (oficial; -B: sin bytecode)

RUN = HERE / 'runs/20261126T020840Z_main'
R10B = ROOT / 'experiments/r10b_external_np_0501'
OUT = R10B / 'outputs/raw0501_runpod_l40s_fp16_empty_pool_v2'
MB = ROOT / '.cache/r80_polarity/recovery_v1/mounts/casmi-2026-spectral-library-massbankharmonized/spectra.parquet'
TRAIN = ROOT / 'data/train.parquet'
POOL_META = ROOT / 'experiments/g0_remaining_catalogues_20261116/data/assets/casmi26-v2-pool/pool_meta.parquet'
NAT = ROOT / 'experiments/g0_remaining_catalogues_20261116/data/np/natural_products.parquet'
GRID = (0.60, 0.62, 0.64, 0.66, 0.68, 0.70)
UPPER, LIB, KMIN, H = 0.72, 0.90, 4, 1.007276
ELEC = 0.00054858
# masas de los aductos (neutra = precursor + desplazamiento); valores estandar escritos de nuevo
ADDUCT_SHIFT = {'[M+H]+': -H, '[M+NH4]+': -18.033823, '[M-H2O+H]+': -H + 18.010565, '[M-2H2O+H]+': -H + 2 * 18.010565,
                '[M+Na]+': -22.989218, '[M+K]+': -38.963158, '[M-H]-': H, '[M-H2O-H]-': H + 18.010565,
                '[M+CH2O2-H]-': -44.998201, '[M+Cl]-': -34.969402}
T0 = time.time()
LOG = []


def say(msg):
    line = f'[{time.time() - T0:6.1f}s] {msg}'
    print(line, flush=True)
    LOG.append(line)


def pol(x):
    return 1 if 'pos' in str(x).lower() else -1


def ik14(smi):
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return None
    try:
        return Chem.MolToInchiKey(m)[:14] or None
    except Exception:
        return None


# ------------------------------------------------------------------ coseno (misma regla que cell_29, otra implementacion)
def greedy_cos(qm, qi, rm, ri, tol=0.015):
    if qm.size == 0 or rm.size == 0:
        return 0.0, 0
    qa = np.sqrt(qi)
    qa = qa / (np.linalg.norm(qa) + 1e-12)
    ra = np.sqrt(ri)
    ra = ra / (np.linalg.norm(ra) + 1e-12)
    ii, jj = np.nonzero((rm[None, :] >= qm[:, None] - tol) & (rm[None, :] <= qm[:, None] + tol))
    if ii.size == 0:
        return 0.0, 0
    p = qa[ii] * ra[jj]
    order = np.lexsort((-jj, -ii, -p))          # como sorted(tuplas (p, i, j), reverse=True)
    ui = np.zeros(qm.size, bool)
    uj = np.zeros(rm.size, bool)
    s, n = 0.0, 0
    for k in order:
        i, j = ii[k], jj[k]
        if ui[i] or uj[j]:
            continue
        ui[i] = uj[j] = True
        s += p[k]
        n += 1
    return float(s), n


def clean(mz, it, prec):
    m = np.asarray(mz, dtype=np.float64)
    i = np.asarray(it, dtype=np.float64)
    k = (m > 0) & (i > 0) & (m <= prec + 0.5)
    m, i = m[k], i[k]
    o = np.argsort(m)
    return m[o], i[o]


def load_refs():
    mb = pd.read_parquet(MB, columns=['smiles', 'inchikey', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset'])
    mb = mb[(~mb.is_casmi_subset.astype(bool)) & mb.smiles.notna()]
    wcache = {}
    rows = {1: [], -1: []}
    for s, ik, ion, mz, it in zip(mb.smiles, mb.inchikey, mb.ion_mode, mb.mzs, mb.intensities):
        s = str(s)
        if s not in wcache:
            m = Chem.MolFromSmiles(s)
            wcache[s] = Descriptors.ExactMolWt(m) if m is not None else None
        w = wcache[s]
        if w is None:
            continue
        a = np.asarray(mz, dtype=np.float64)
        b = np.asarray(it, dtype=np.float64)
        k = (a > 0) & (b > 0)
        a, b = a[k], b[k]
        if a.size < 3:
            continue
        o = np.argsort(a)
        md = pol(ion)
        rows[md].append((w + H * md, a[o], b[o], s, w, str(ik)[:14] if isinstance(ik, str) else None))
    refs = {}
    for md, rr in rows.items():
        o = np.argsort(np.array([x[0] for x in rr]), kind='stable')
        rr = [rr[i] for i in o]
        refs[md] = dict(P=np.array([x[0] for x in rr]), mz=[x[1] for x in rr], it=[x[2] for x in rr],
                        smi=[x[3] for x in rr], w=np.array([x[4] for x in rr]), ik=[x[5] for x in rr])
    return refs, {md: len(r['P']) for md, r in refs.items()}


def best_of(specs, refs, truth_plain):
    """specs: list of (mode, prec, mz, it) in file order -> best (cos, n, mode, j), reachable."""
    best = (0.0, 0, None, None)
    reach = False
    for md, prec, qm, qi in specs:
        R = refs[md]
        tol = prec * 10e-6 + 0.002
        for j in np.nonzero((R['P'] >= prec - tol) & (R['P'] <= prec + tol))[0]:
            if truth_plain is not None and R['ik'][j] == truth_plain:
                reach = True
            c, n = greedy_cos(qm, qi, R['mz'][j], R['it'][j])
            if n >= KMIN and c > best[0]:
                best = (c, n, md, j)
    return best, reach


def neutral_mass(adducts, precs):
    v = [p + ADDUCT_SHIFT[a] for a, p in zip(adducts, precs) if a in ADDUCT_SHIFT and p > 0]
    return float(np.median(v)) if v else None


def mass_ok(w, M):
    if M is None or w is None or not np.isfinite(M):
        return True
    return abs(w - M) <= max(0.003, 10e-6 * M)


def molecule_record(specs, adducts, precs, refs, truth_plain, tier_a, tier_b):
    (c, n, md, j), reach = best_of(specs, refs, truth_plain)
    rec = dict(best=c, n=n, reach=reach)
    if md is None:
        rec.update(smi=None, veto=False, g1=False, mkey=None)
    else:
        smi = refs[md]['smi'][j]
        e = ik14(smi)
        rec.update(smi=smi, veto=mass_ok(refs[md]['w'][j], neutral_mass(adducts, precs)),
                   g1=bool(e is not None and (e in tier_a or e in tier_b)), mkey=MK.metric_key(smi) if c >= 0.5 else None)
    return rec


def e180x():
    t = pq.read_table(TRAIN, columns=['ingest_lib', 'inchikey14']).to_pandas().drop_duplicates()
    e = set(t.inchikey14[t.ingest_lib == 'enveda-180'].dropna())
    o = set(t.inchikey14[~t.ingest_lib.isin(['enveda-180', 'enveda-np-examples'])].dropna())
    pm = pd.read_parquet(POOL_META, columns=['key', 'src'])
    nat = set(pm.key[pm.src >= 2])
    names = pq.read_schema(NAT).names
    npd = pd.read_parquet(NAT, columns=[c for c in ('ik14', 'scorer_key') if c in names])
    for c in npd.columns:
        nat |= set(npd[c].dropna())
    return e - nat, (o - e) - nat


# ------------------------------------------------------------------ R10b
def r10b(refs, tier_a, tier_b):
    lab = {d['molecule_id']: d for d in json.load(open(R10B / 'panel/labels/all_labels.json', encoding='utf-8'))}
    ev = pd.read_parquet(OUT / 'final_candidate_evidence.parquet', columns=['molecule_id', 'smiles', 'metric_key', 'final_rank', 'library_max'])
    sub = pd.read_csv(OUT / 'submission.csv', dtype=str, keep_default_na=False)
    pre = dict(pd.read_csv(OUT / 'submission_pre_apex_extlib.csv', dtype=str, keep_default_na=False).values)
    apr = dict(pd.read_csv(OUT / 'submission_pre_aprior.csv', dtype=str, keep_default_na=False).values)
    # listas: orden de final_rank en la evidencia, comprobado contra el orden de submission.csv
    by_rank = {m: list(g.sort_values('final_rank').metric_key) for m, g in ev.groupby('molecule_id')}
    kk = {(a, b): c for a, b, c in zip(ev.molecule_id, ev.smiles, ev.metric_key)}
    lists = {m: [kk[(m, s)] for s in L.split(';')] for m, L in sub.values}
    order_mismatch = sum(lists[m] != by_rank.get(m) for m in lists)
    lm = ev.groupby('molecule_id').library_max.max()
    leaders = Counter(L[0] for L in lists.values())
    q = pd.read_parquet(R10B / 'panel/inference/queries.parquet')
    recs = {}
    for mid, g in q.groupby('molecule_id', sort=False):
        specs, ads, precs = [], [], []
        for mz, it, ion, p, a in zip(g.ms2_mzs, g.ms2_normalized_intensities, g.ionization_mode, g.precursor_mz, g.adduct):
            p = float(p)
            m_, i_ = clean(mz, it, p)
            specs.append((pol(ion), p, m_, i_))
            ads.append(str(a)); precs.append(p)
        L = lab[mid]
        rec = molecule_record(specs, ads, precs, refs, L['plain_key'], tier_a, tier_b)
        keys = lists[mid]
        lmv = lm.get(mid, np.nan)
        lmv = 0.0 if lmv is None or not np.isfinite(lmv) else float(lmv)
        truth = L['key']
        tr = next((i for i, x in enumerate(keys[:25], 1) if x is not None and x == truth), None)
        rec.update(half=int(hashlib.sha256(('E2-T3-20261126|' + truth).encode()).hexdigest(), 16) % 2, np=L['np_status'] == 'natural_product',
                   truth=truth, rank=tr, keys=keys, n_spec=len(specs),
                   dom=bool(rec['best'] < UPPER and lmv < LIB and pre[mid].split(';')[:2] == apr[mid].split(';')[:2]),
                   g2=bool(rec['mkey'] is not None and leaders[rec['mkey']] - int(keys[0] == rec['mkey']) > 0))
        recs[mid] = rec
    return recs, order_mismatch, int(len(q))


def rank3(keys, k):
    if len(keys) < 2 or k in keys[:3]:
        return keys, 'null'
    if k in keys[3:]:
        rest = [x for x in keys[2:] if x != k] if keys.count(k) == 1 else None
        if rest is None:                          # clave repetida en la lista: quitar solo la primera aparicion desde 4
            s = keys.index(k, 3)
            rest = keys[2:s] + keys[s + 1:]
        return keys[:2] + [k] + rest, 'move'
    return (keys[:2] + [k] + keys[2:])[:25], 'insert'


def rrank(keys, t):
    for i, x in enumerate(keys[:25], 1):
        if x is not None and x == t:
            return 1.0 / i
    return 0.0


def fires(r, c, guards):
    return bool(r['dom'] and c <= r['best'] < UPPER and r['veto'] and r['mkey'] is not None and not (guards and (r['g1'] or r['g2'])))


def r10b_summary(recs, c, guards, sel):
    out = dict(decisions=0, null=0, effective=0, inserted=0, moved=0, new_correct=0, wrong=0, wrong_with_cost=0, delta_mrr_sum=0.0)
    for r in recs:
        if not sel(r) or not fires(r, c, guards):
            continue
        out['decisions'] += 1
        new, a = rank3(r['keys'], r['mkey'])
        if a == 'null':
            out['null'] += 1
            continue
        out['effective'] += 1
        out['inserted' if a == 'insert' else 'moved'] += 1
        ok = r['mkey'] == r['truth']
        out['new_correct' if ok else 'wrong'] += 1
        out['wrong_with_cost'] += int((not ok) and r['rank'] is not None and 3 <= r['rank'] <= 25)
        out['delta_mrr_sum'] += rrank(new, r['truth']) - rrank(r['keys'], r['truth'])
    return out


def breakeven(ranks):
    ranks = list(ranks)
    cost = [(1 / r - 1 / (r + 1)) if (r is not None and 3 <= r <= 24) else (1 / 25 if r == 25 else 0.0) for r in ranks]
    gain = [1 / 3 if r is None else 1 / 3 - 1 / r for r in ranks if r is None or r >= 4]
    C, G = float(np.mean(cost)), float(np.mean(gain))
    return dict(C=C, G=G, p_star=C / (C + G), lists=len(ranks), lists_gain=len(gain))


# ------------------------------------------------------------------ paneles de train (convencion oculta)
def train_panel(filters, refs, tier_a, tier_b):
    d = pq.read_table(TRAIN, columns=['inchikey14', 'normalized_smiles', 'adduct', 'ionization_mode', 'precursor_mz', 'ms2_mzs',
                                      'ms2_normalized_intensities'], filters=filters).to_pandas()
    recs = {}
    for k, g in d.groupby('inchikey14', sort=False):
        specs, ads, precs = [], [], []
        for mz, it, ion, p, a in zip(g.ms2_mzs, g.ms2_normalized_intensities, g.ionization_mode, g.precursor_mz, g.adduct):
            p = float(p) - (ELEC if str(ion) == 'positive' else 0.0)
            m_, i_ = clean(mz, it, p)
            specs.append((pol(ion), p, m_, i_))
            ads.append(str(a)); precs.append(p)
        rec = molecule_record(specs, ads, precs, refs, k, tier_a, tier_b)
        rec['truth'] = MK.metric_key(g.normalized_smiles.iloc[0]) if rec['best'] >= 0.5 else None
        rec['dom'] = rec['best'] < UPPER
        rec['g2'] = False
        recs[k] = rec
    return recs, len(d)


def train_summary(recs, c, guards):
    dec = [r for r in recs.values() if fires(r, c, guards)]
    ok = sum(r['mkey'] == r['truth'] for r in dec)
    return dict(decisions=len(dec), correct=ok, wrong=len(dec) - ok, wrong_per_100=(len(dec) - ok) / len(recs) * 100)


# ------------------------------------------------------------------ main
def main():
    stamp = datetime.now(timezone.utc)
    M = json.load(open(RUN / 'metrics.json', encoding='utf-8'))
    checks = []

    def check(name, mine, theirs, tol=1e-9):
        if isinstance(mine, float) or isinstance(theirs, float):
            ok = mine is not None and theirs is not None and abs(float(mine) - float(theirs)) <= tol
        else:
            ok = mine == theirs
        checks.append(dict(check=name, ok=bool(ok), mine=mine, run=theirs))
        if not ok:
            say(f'  DIFERENCIA {name}: mio {mine} / corrida {theirs}')
        return ok

    refs, nref = load_refs()
    say(f'MassBank B1 (propio): {nref} referencias por modo (+1/-1)')
    check('MassBank B1 refs', nref[1] + nref[-1], M['massbank']['refs'])
    tier_a, tier_b = e180x()
    say(f'E180X (propio): nivel A {len(tier_a)}, nivel B {len(tier_b)}')
    check('E180X tier A', len(tier_a), M['e180x_sets']['tier_a'])
    check('E180X tier B', len(tier_b), M['e180x_sets']['tier_b'])
    # ---- R10b
    recs, mism, nspec = r10b(refs, tier_a, tier_b)
    R = list(recs.values())
    say(f'R10b: {len(R)} listas, {nspec} espectros; orden submission.csv vs final_rank distinto en {mism}')
    check('R10b listas', len(R), 1312)
    check('R10b espectros (protocolo: 2.081)', nspec, 2081)
    check('R10b orden submission.csv == final_rank', mism, 0)
    halves = Counter(r['half'] for r in R)
    np_halves = Counter(r['half'] for r in R if r['np'])
    say(f'mitades {dict(halves)}; estrato NP por mitad {dict(np_halves)}')
    check('mitad ELECCION', halves[0], 639)
    check('mitad CONFIRMACION', halves[1], 673)
    check('NP en ELECCION (protocolo 113)', np_halves[0], 113)
    check('NP en CONFIRMACION (protocolo 109)', np_halves[1], 109)
    # ---- per-molecule comparison with the run tables
    t10 = pd.read_csv(RUN / 'r10b_molecules.csv').set_index('molecule_id')
    dcos = max(abs(r['best'] - t10.loc[m, 'best_cos']) for m, r in recs.items())
    tr_diff = int(sum((r['rank'] if r['rank'] is not None else -1) != (int(t10.loc[m, 'truth_rank']) if np.isfinite(t10.loc[m, 'truth_rank']) else -1)
                      for m, r in recs.items()))
    half_diff = int(sum(int(r['half']) != int(t10.loc[m, 'half']) for m, r in recs.items()))
    dom_diff = int(sum(r['dom'] != bool(t10.loc[m, 'in_domain']) for m, r in recs.items()))
    say(f'R10b por molecula: |coseno mio - corrida| max {dcos:.2e}; puesto de la verdad distinto en {tr_diff}; mitad distinta en {half_diff}; dominio distinto en {dom_diff}')
    check('R10b coseno por molecula (max dif)', float(dcos), 0.0, tol=1e-9)
    check('R10b puesto de la verdad por molecula (distintos)', tr_diff, 0)
    check('R10b dominio por molecula (distintos)', dom_diff, 0)
    # ---- equilibrium
    eq = {}
    for h, sel in (('selection', lambda r: r['half'] == 0), ('confirmation', lambda r: r['half'] == 1), ('all', lambda r: True)):
        eq[h] = breakeven(r['rank'] for r in R if sel(r))
        for k in ('C', 'G', 'p_star', 'lists', 'lists_gain'):
            check(f'equilibrio {h} {k}', eq[h][k], M['equilibrium'][h][k], tol=1e-12)
    say('equilibrio del puesto 3 (propio): ' + json.dumps({h: {k: round(v, 6) if isinstance(v, float) else v for k, v in d.items()} for h, d in eq.items()}))
    # ---- grid on R10b
    sels = {'selection': lambda r: r['half'] == 0, 'confirmation': lambda r: r['half'] == 1, 'all': lambda r: True,
            'np_stratum_all': lambda r: r['np'], 'np_stratum_confirmation': lambda r: r['np'] and r['half'] == 1}
    grid = {}
    for variant, guards in (('principal', True), ('sin_guardas', False)):
        for c in GRID:
            row = {h: r10b_summary(R, c, guards, s) for h, s in sels.items()}
            grid[f'{variant}|{c:.2f}'] = row
            for h in sels:
                for k, v in row[h].items():
                    check(f'{variant}|{c:.2f} {h} {k}', v, M['grid'][f'{variant}|{c:.2f}'][h][k], tol=1e-12)
    sel_scores = [(grid[f'principal|{c:.2f}']['selection']['delta_mrr_sum'], c) for c in GRID]
    best = max(v for v, _ in sel_scores)
    c_star = max(c for v, c in sel_scores if v == best) if best > 0 else None
    say(f'eleccion del corte (propia): {[(c, round(v, 6)) for v, c in sel_scores]} -> c* = {c_star}')
    check('c* (corte elegido)', c_star, M['c_star'])
    conf_new = {c: grid[f'principal|{c:.2f}']['confirmation']['new_correct'] for c in GRID}
    say(f'nuevas correctas en CONFIRMACION por corte (regla principal): {conf_new} -> la condicion 1 (>= 4) falla en todo corte: {all(v < 4 for v in conf_new.values())}')
    # ---- band census R10b
    inband = [r for r in R if 0.60 <= r['best'] < UPPER]
    b = dict(best_in_band=len(inband), in_band_correct_structure=sum(r['mkey'] == r['truth'] for r in inband),
             reachable=sum(r['reach'] for r in R), best_ge_072=sum(r['best'] >= UPPER for r in R))
    for k, v in b.items():
        check(f'tramo R10b {k}', v, M['band_census']['r10b'][k])
    reach = [r for r in R if r['reach']]
    reach_read = dict(reachable=len(reach), best_ge_072_correct=sum(r['best'] >= UPPER and r['mkey'] == r['truth'] for r in reach),
                      in_band=sum(0.60 <= r['best'] < UPPER for r in reach),
                      in_band_correct=sum(0.60 <= r['best'] < UPPER and r['mkey'] == r['truth'] for r in reach),
                      below_060_with_match=sum(0 < r['best'] < 0.60 for r in reach), no_match_4_peaks=sum(r['n'] == 0 for r in reach),
                      truth_rank_1_3=sum(r['rank'] is not None and r['rank'] <= 3 for r in reach))
    say(f'R10b tramo (propio): {b}; verdades alcanzables en MassBank B1: {reach_read}')
    # ---- NP examples and enveda-180
    npr, nsp = train_panel([('ingest_lib', '=', 'enveda-np-examples')], refs, tier_a, tier_b)
    say(f'ejemplos NP: {len(npr)} moleculas, {nsp} espectros')
    ek = pq.read_table(TRAIN, columns=['ingest_lib', 'inchikey14'], filters=[('ingest_lib', '=', 'enveda-180')]).to_pandas().inchikey14.drop_duplicates()
    samp = sorted(set(ek.sample(2000, random_state=0)))
    er, esp = train_panel([('ingest_lib', '=', 'enveda-180'), ('inchikey14', 'in', samp)], refs, tier_a, tier_b)
    say(f'enveda-180: {len(er)} moleculas, {esp} espectros')
    check('NP moleculas', len(npr), 250)
    check('NP espectros', nsp, 1184)
    check('enveda-180 moleculas', len(er), 2000)
    check('enveda-180 espectros', esp, 12496)
    tnp = pd.read_csv(RUN / 'np_molecules.csv').set_index('inchikey14')
    te = pd.read_csv(RUN / 'e180_molecules.csv').set_index('inchikey14')
    check('NP coseno por molecula (max dif)', float(max(abs(r['best'] - tnp.loc[k, 'best_cos']) for k, r in npr.items())), 0.0)
    check('enveda-180 coseno por molecula (max dif)', float(max(abs(r['best'] - te.loc[k, 'best_cos']) for k, r in er.items())), 0.0)
    trows = {}
    for variant, guards in (('principal', True), ('sin_guardas', False)):
        for c in GRID:
            a = train_summary(npr, c, guards)
            e = train_summary(er, c, guards)
            trows[f'{variant}|{c:.2f}'] = dict(np_examples=a, enveda180=e)
            for k in ('decisions', 'correct', 'wrong'):
                check(f'{variant}|{c:.2f} np_examples {k}', a[k], M['grid'][f'{variant}|{c:.2f}']['np_examples'][k])
                check(f'{variant}|{c:.2f} enveda180 {k}', e[k], M['grid'][f'{variant}|{c:.2f}']['enveda180'][k])
            check(f'{variant}|{c:.2f} enveda180 wrong_per_100', e['wrong_per_100'], M['grid'][f'{variant}|{c:.2f}']['enveda180']['wrong_per_100'], tol=1e-12)
    for name, rr_, key in (('np_examples', npr, 'np_examples'), ('enveda180', er, 'enveda180')):
        ib = [r for r in rr_.values() if 0.60 <= r['best'] < UPPER]
        bb = dict(best_in_band=len(ib), in_band_correct_structure=sum(r['mkey'] is not None and r['mkey'] == r['truth'] for r in ib),
                  reachable=sum(r['reach'] for r in rr_.values()), best_ge_072=sum(r['best'] >= UPPER for r in rr_.values()))
        say(f'tramo {name} (propio): {bb}')
        for k, v in bb.items():
            check(f'tramo {name} {k}', v, M['band_census'][key][k])
    p6 = trows['principal|0.60']
    say(f"corte 0,60 (propio): NP dec {p6['np_examples']['decisions']} ok {p6['np_examples']['correct']}; enveda-180 dec {p6['enveda180']['decisions']} "
        f"falsos/100 {p6['enveda180']['wrong_per_100']:.2f}; R10b ELECCION {grid['principal|0.60']['selection']}; CONFIRMACION {grid['principal|0.60']['confirmation']}")
    n_ok = sum(c['ok'] for c in checks)
    say(f'{n_ok}/{len(checks)} comprobaciones coinciden con la corrida ({time.time() - T0:.1f} s)')
    out = dict(script='verify_recalc.py', run_checked=RUN.name, start_utc=stamp.isoformat(timespec='seconds'),
               seconds=round(time.time() - T0, 1), passed=n_ok, total=len(checks),
               equilibrium=eq, selection_scores=sel_scores, c_star=c_star, confirmation_new_correct=conf_new,
               r10b_band=b, r10b_reachable=reach_read, cut_060=dict(r10b=grid['principal|0.60'], **p6), checks=checks)
    (HERE / 'verify_recalc.json').write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding='utf-8')
    (HERE / 'verify_recalc.log').write_text('\n'.join(LOG) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
