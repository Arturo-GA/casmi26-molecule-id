"""MEDCHEM_SOURCE_20261206: alcance y poder de orden de una fuente de analogos sinteticos (ver PROTOCOL.txt).

Parametros (CASMI_PARAMS): n_s (600), procs (4), smoke (0/1: 10 objetivos por panel, solo tiempos).
Salidas: results/per_target_<panel>.jsonl, results/metrics.json y $CASMI_RUN_DIR/metrics.json.
"""
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lib  # noqa: E402

SEED = int(os.environ.get('CASMI_SEED', '0'))
PARAMS = json.loads(os.environ.get('CASMI_PARAMS', '{}'))
RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', HERE / 'results'))
SB = lib.ROOT / 'experiments' / 'sigbench_20261202' / 'data'
TOL = 0.003           # Da: ventana de padres y filtro de masa de productos
MIN_SCORE = 0.50      # coseno modificado minimo del padre (con >= lib.PS_MINM picos)
TOP_PARENTS = 30      # padres con evidencia que generan la lista
PERM_POOL = 100       # padres con evidencia entre los que se permuta en el control (a)
N_PERM = 20
TANI_MIN = 0.30       # prefiltro del alcance estructural
MAX_STRUCT_PARENTS = 200
E180_BIT = 1          # libmask: bit 0 = enveda-180 (orden LIBS de casmi/build.py)
PANEL_LIB = {'S': 0, 'N': 9}

G = {}


def load_common():
    ts = pd.read_parquet(SB / 'aux' / 'train_structs.parquet',
                         columns=['inchikey14', 'smiles', 'mass', 'key', 'rawkey', 'sid', 'libmask'])
    meta = pd.read_parquet(SB / 'work' / 'spec_meta.parquet',
                           columns=['adduct', 'precursor_mz', 'sid', 'lib', 'instr', 'n_clean'])
    meta['row'] = np.arange(len(meta))
    mh = meta[(meta.adduct == '[M+H]+') & (meta.sid >= 0) & (meta.n_clean >= 1)]
    return ts, mh


def init_worker():
    from rdkit.Chem import rdFingerprintGenerator
    ts, mh = load_common()
    G['ts'] = ts.set_index('sid', drop=False)
    first = mh.sort_values('row').groupby('sid').row.apply(lambda r: r.values[:lib.PS_ROWS])
    G['rows'] = first.to_dict()
    G['prec'] = mh.set_index('row').precursor_mz
    par = ts[ts.sid.isin(G['rows'].keys())].sort_values('mass')
    G['par_mass'] = par.mass.values
    G['par_sid'] = par.sid.values
    G['off'] = np.load(SB / 'work' / 'spec_off.npy', mmap_mode='r')
    G['mz'] = np.load(SB / 'work' / 'spec_mz.npy', mmap_mode='r')
    G['it'] = np.load(SB / 'work' / 'spec_it.npy', mmap_mode='r')
    G['train_keys'] = set(ts.rawkey.dropna()) | set(ts.inchikey14.dropna()) | set(ts.key.dropna())
    pool = pd.read_parquet(SB / 'aux' / 'pool_meta.parquet', columns=['key', 'smiles', 'mass']).sort_values('mass')
    G['pool_mass'] = pool.mass.values
    G['pool_key'] = pool.key.values
    G['pool_smiles'] = pool.smiles.values
    G['cons'] = {}
    G['fpgen'] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    G['fp'] = {}


def spectrum_rows(rows):
    off, mz, it, prec = G['off'], G['mz'], G['it'], G['prec']
    return [(float(prec[r]), np.asarray(mz[off[r]:off[r + 1]]), np.asarray(it[off[r]:off[r + 1]])) for r in rows]


def parent_consensus(sid):
    c = G['cons'].get(sid, 0)
    if c == 0:
        c = lib.ps_consensus(spectrum_rows(G['rows'][sid]))
        if len(G["cons"]) > 30000:
            G['cons'].clear()
        G['cons'][sid] = c
    return c


def fingerprint(smiles):
    f = G['fp'].get(smiles)
    if f is None:
        from rdkit import Chem
        m = Chem.MolFromSmiles(smiles)
        f = G['fpgen'].GetFingerprint(m) if m is not None else False
        if len(G["fp"]) > 60000:
            G['fp'].clear()
        G['fp'][smiles] = f
    return f


def window(masses, lo, hi):
    return np.searchsorted(masses, lo, 'left'), np.searchsorted(masses, hi, 'right')


def is_target(k, tgt):
    return k is not None and k in tgt['keys']


def make_list(parents, tgt, vocab, drop_train=True):
    """parents: [(score, sid, [transformaciones])] ya ordenados -> {clave: puntaje}"""
    from rdkit import Chem
    prods = {}
    for sc, sid, names in parents:
        mol = Chem.MolFromSmiles(G['ts'].at[sid, 'smiles'])
        if mol is None:
            continue
        for name in names:
            for smi in lib.apply_transform(mol, vocab, name):
                m = lib.exact_mass(smi)
                if m is None or abs(m - tgt['mass']) > TOL:
                    continue
                k = lib.raw_key(smi)
                if k is None:
                    continue
                if drop_train and k in G['train_keys'] and not is_target(k, tgt):
                    continue
                if sc > prods.get(k, -1.0):
                    prods[k] = sc
    return prods


def rank_of(prods, tgt):
    if not prods:
        return 0.0, None, 0
    keys = list(prods)
    s = np.array([prods[k] for k in keys])
    hit = [i for i, k in enumerate(keys) if is_target(k, tgt)]
    if not hit:
        return 0.0, None, len(keys)
    rr, r, _ = lib.expected_rr(s, hit[0])
    return rr, r, len(keys)


def struct_reach(tgt, vocab):
    from rdkit import DataStructs, Chem
    tfp = fingerprint(tgt['smiles'])
    if not tfp:
        return False
    for name, d in lib.DELTAS[vocab].items():
        a, b = window(G['pool_mass'], tgt['mass'] - d - TOL, tgt['mass'] - d + TOL)
        cands = []
        for i in range(a, b):
            if G['pool_key'][i] in tgt['keys']:
                continue
            f = fingerprint(G['pool_smiles'][i])
            if not f:
                continue
            t = DataStructs.TanimotoSimilarity(tfp, f)
            if t >= TANI_MIN:
                cands.append((t, i))
        cands.sort(reverse=True)
        for _, i in cands[:MAX_STRUCT_PARENTS]:
            mol = Chem.MolFromSmiles(G['pool_smiles'][i])
            if mol is None:
                continue
            for smi in lib.apply_transform(mol, vocab, name):
                if is_target(lib.raw_key(smi), tgt):
                    return True
    return False


def evaluate(tgt):
    t0 = time.time()
    q = lib.ps_consensus(spectrum_rows(tgt['qrows']))
    out = dict(sid=tgt['sid'], ik14=tgt['ik14'], panel=tgt['panel'], mass=tgt['mass'], n_qrows=len(tgt['qrows']),
               qcons=q is not None)
    for vocab in ('NP', 'MC'):
        cand = {}
        for name, d in lib.DELTAS[vocab].items():
            a, b = window(G['par_mass'], tgt['mass'] - d - TOL, tgt['mass'] - d + TOL)
            for sid in G['par_sid'][a:b]:
                if sid == tgt['sid']:
                    continue
                row = G['ts'].loc[sid]
                if row.inchikey14 in tgt['keys'] or row.key in tgt['keys'] or row.rawkey in tgt['keys']:
                    continue
                cand.setdefault(int(sid), []).append(name)
        ev = []
        if q is not None:
            for sid, names in cand.items():
                pc = parent_consensus(sid)
                if pc is None:
                    continue
                sc, n = lib.ps_modcos(q, pc)
                if n >= lib.PS_MINM and sc >= MIN_SCORE:
                    ev.append((sc, sid, names))
        ev.sort(key=lambda e: (-e[0], e[1]))
        top = ev[:TOP_PARENTS]
        pool_ev = ev[:PERM_POOL]
        # productos de cada padre con evidencia (hasta PERM_POOL): sirven para la lista, el alcance y el control (a)
        per_parent = {sid: make_list([(1.0, sid, names)], tgt, vocab) for _, sid, names in pool_ev}
        prods = {}
        for sc, sid, _ in top:
            for k in per_parent[sid]:
                if sc > prods.get(k, -1.0):
                    prods[k] = sc
        rr, r, size = rank_of(prods, tgt)
        res = dict(n_cand_parents=len(cand), n_ev_parents=len(ev), rr=rr, rank=r, size=size,
                   reach_ev=any(is_target(k, tgt) for pp in per_parent.values() for k in pp))
        res['prods'] = prods
        # sensibilidad: sin quitar productos que estan en train
        res['rr_keep_train'] = rank_of(make_list(top, tgt, vocab, drop_train=False), tgt)[0]
        # control (a): orden de padres al azar entre los PERM_POOL con evidencia
        if len(pool_ev) > 1:
            rng = np.random.default_rng(SEED * 1000003 + tgt['sid'])
            rrs = []
            for _ in range(N_PERM):
                sc_perm = rng.permutation([e[0] for e in pool_ev])
                order = sorted(zip(sc_perm, [e[1] for e in pool_ev]), key=lambda x: -x[0])[:TOP_PARENTS]
                pr = {}
                for s_, sid in order:
                    for k in per_parent[sid]:
                        if s_ > pr.get(k, -1.0):
                            pr[k] = s_
                rrs.append(rank_of(pr, tgt)[0])
            res['rr_perm'] = float(np.mean(rrs))
        else:
            res['rr_perm'] = rr
        # control (b): sin hermanos de campana (padres sin espectros de enveda-180)
        if tgt['panel'] == 'S':
            ev_b = [e for e in ev if not (int(G['ts'].at[e[1], 'libmask']) & E180_BIT)][:TOP_PARENTS]
            res['rr_no_e180'] = rank_of(make_list(ev_b, tgt, vocab), tgt)[0]
            res['n_ev_no_e180'] = sum(1 for e in ev if not (int(G['ts'].at[e[1], 'libmask']) & E180_BIT))
        res['reach_struct'] = struct_reach(tgt, vocab)
        out[vocab] = res
    # union NP + MC
    u = dict(out['NP']['prods'])
    for k, s in out['MC']['prods'].items():
        if s > u.get(k, -1.0):
            u[k] = s
    out['UNION'] = dict(rr=rank_of(u, tgt)[0], size=len(u))
    for vocab in ('NP', 'MC'):
        out[vocab].pop('prods')
    out['sec'] = round(time.time() - t0, 2)
    return out


def build_panels(n_s, smoke):
    ts, mh = load_common()
    tsi = ts.set_index('sid', drop=False)
    panels = {}
    for p, libix in PANEL_LIB.items():
        q = mh[(mh.lib == libix) & (mh.n_clean >= 5)]
        if p == 'S':
            q = q[q.instr == 0]
        rows = q.sort_values('row').groupby('sid').row.apply(lambda r: r.values[:lib.PS_ROWS])
        sids = np.array(sorted(rows.index))
        masses = tsi.loc[sids, 'mass'].values
        sids = sids[(masses >= 120) & (masses <= 900)]
        if p == 'S':
            sids = np.sort(np.random.default_rng(0).choice(sids, size=min(n_s, len(sids)), replace=False))
        if smoke:
            sids = sids[:10]
        tg = []
        for sid in sids:
            r = tsi.loc[sid]
            keys = {k for k in (r.inchikey14, r.key, r.rawkey) if isinstance(k, str)}
            tg.append(dict(sid=int(sid), ik14=r.inchikey14, smiles=r.smiles, mass=float(r.mass), keys=keys,
                           panel=p, qrows=[int(x) for x in rows.loc[sid]]))
        panels[p] = tg
    return panels


def summarize(recs):
    n = len(recs)
    out = dict(n=n)
    for v in ('NP', 'MC'):
        rr = np.array([r[v]['rr'] for r in recs])
        ranks = [r[v]['rank'] for r in recs]
        out[v] = dict(
            mrr25=float(rr.mean()), top1=int(sum(1 for x in ranks if x == 1)),
            top5=int(sum(1 for x in ranks if x is not None and x <= 5)),
            top25=int(sum(1 for x in ranks if x is not None and x <= 25)),
            reach_ev=float(np.mean([r[v]['reach_ev'] for r in recs])),
            reach_struct=float(np.mean([r[v]['reach_struct'] for r in recs])),
            median_size=float(np.median([r[v]['size'] for r in recs])),
            frac_with_ev_parent=float(np.mean([r[v]['n_ev_parents'] > 0 for r in recs])),
            mrr25_perm=float(np.mean([r[v]['rr_perm'] for r in recs])),
            mrr25_keep_train=float(np.mean([r[v]['rr_keep_train'] for r in recs])),
        )
        if 'rr_no_e180' in recs[0][v]:
            out[v]['mrr25_no_e180'] = float(np.mean([r[v]['rr_no_e180'] for r in recs]))
    out['UNION'] = dict(mrr25=float(np.mean([r['UNION']['rr'] for r in recs])))
    miss_np = [r for r in recs if r['NP']['rank'] is None or r['NP']['rank'] > 25]
    out['MC_on_NP_misses'] = dict(n=len(miss_np), mrr25=float(np.mean([r['MC']['rr'] for r in miss_np])) if miss_np else 0.0,
                                  top25=int(sum(1 for r in miss_np if r['MC']['rank'] is not None and r['MC']['rank'] <= 25)))
    d = np.array([r['MC']['rr'] - r['NP']['rr'] for r in recs])
    rng = np.random.default_rng(0)
    boots = [d[rng.integers(0, n, n)].mean() for _ in range(1000)]
    out['diff_MC_NP'] = dict(mean=float(d.mean()), ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))])
    return out


def verdict(s):
    mc, np_ = s['MC'], s['NP']
    if mc['mrr25'] < 0.03 or mc['reach_ev'] < 0.05:
        return 'VETO'
    if mc['mrr25'] >= 0.10 and mc['mrr25'] >= 2 * np_['mrr25'] and mc['reach_ev'] >= 0.10:
        return 'PASA'
    return 'INTERMEDIO'


def main():
    n_s = int(PARAMS.get('n_s', 600)); procs = int(PARAMS.get('procs', 4)); smoke = bool(int(PARAMS.get('smoke', 0)))
    t0 = time.time()
    panels = build_panels(n_s, smoke)
    print({p: len(v) for p, v in panels.items()}, flush=True)
    res_dir = HERE / 'results'
    res_dir.mkdir(exist_ok=True)
    metrics = dict(smoke=smoke, params=dict(n_s=n_s, procs=procs, tol=TOL, min_score=MIN_SCORE, top_parents=TOP_PARENTS,
                                            tani_min=TANI_MIN, n_vmc=len(lib.V_MC), n_vnp=len(lib.V_NP)))
    with Pool(procs, initializer=init_worker) as pool:
        for p, tg in panels.items():
            recs = []
            tag = '_smoke' if smoke else ''
            with open(res_dir / f'per_target_{p}{tag}.jsonl', 'w', encoding='utf-8') as fh:
                for i, r in enumerate(pool.imap(evaluate, tg, chunksize=1)):
                    recs.append(r)
                    fh.write(json.dumps(r, default=lambda o: o.item() if hasattr(o, 'item') else str(o)) + '\n')
                    if (i + 1) % 25 == 0 or i + 1 == len(tg):
                        print(f'[{p}] {i + 1}/{len(tg)} {time.time() - t0:.0f}s', flush=True)
            if not smoke:
                metrics[p] = summarize(recs)
            metrics[f'{p}_sec_per_target'] = float(np.mean([r['sec'] for r in recs]))
    if not smoke:
        metrics['verdict_S'] = verdict(metrics['S'])
    metrics['elapsed_s'] = round(time.time() - t0, 1)
    js = json.dumps(metrics, indent=2)
    if not smoke:
        (res_dir / 'metrics.json').write_text(js, encoding='utf-8')
    (RUN_DIR / 'metrics.json').write_text(js, encoding='utf-8')
    print('timings only (smoke)' if smoke else js)


if __name__ == '__main__':
    main()
