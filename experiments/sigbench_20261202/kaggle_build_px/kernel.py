#!/usr/bin/env python
"""CASMI26 signal bench builder (sigbench_20261202), SX co-test variant: P panel only, all panel groups hidden.

Honest validation panels built with the public v4g evidence engine (ahmedberatozer/casmi26-v3-models,
unchanged) and the fold-safe FPNet models (dmitriigluzdov/casmi26-fold-safe-fpnet).

Panels
  P  : the 250 enveda-np-examples natural products (never seen by any fold-safe model; 5-model mean).
  F1 : enveda-180 timsTOF structures, N_F1 per identity fold (fold-k model scores fold k).
  F2 : structures with spectra in public reference libraries, N_F2 per identity fold.
Scenarios
  S2 : class-2 simulation, every reference spectrum of the query identity group hidden.
  S1 : class-1 simulation, only the query library hidden (only when other libraries have the structure).
Outputs: /kaggle/working/bench/{queries,spectra,cands,analogs}.parquet, z.npz, summary.json
"""
import os, sys, glob, json, time, shutil, subprocess, traceback

import numpy as np
import pandas as pd

T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:8.1f}s]', *a, flush=True)


SEED = 20261202
N_F1 = int(os.environ.get('N_F1', '200'))
N_F2 = int(os.environ.get('N_F2', '200'))
MAX_Q = 16
STOP_AFTER = float(os.environ.get('STOP_AFTER_H', '10.0')) * 3600
FLUSH_EVERY = 250
OUT = '/kaggle/working/bench'
WD = '/kaggle/working/work'
os.makedirs(OUT, exist_ok=True)
os.makedirs(WD, exist_ok=True)


def find_dir(slug, must):
    pats = [f'/kaggle/input/{slug}', f'/kaggle/input/datasets/*/{slug}', f'/kaggle/input/competitions/{slug}',
            f'/kaggle/input/*/{slug}', f'/kaggle/input/*/*/{slug}']
    for p in pats:
        for h in sorted(glob.glob(p)):
            if os.path.isdir(h) and os.path.exists(os.path.join(h, must)):
                return h
    raise FileNotFoundError(f'{slug} (needs {must})')


def find_file(name):
    for depth in range(1, 5):
        hits = sorted(glob.glob('/kaggle/input/' + '/'.join(['*'] * depth) + '/' + name))
        if hits:
            return hits[0]
    raise FileNotFoundError(name)


log('inputs:', sorted(os.listdir('/kaggle/input')))
TRAIN = find_file('train.parquet')
V3 = find_dir('casmi26-v3-models', 'code/casmi/engine.py')
POOLD = find_dir('casmi26-v2-pool', 'pool_meta.parquet')
FS = find_dir('casmi26-fold-safe-fpnet', 'fpnet_fold0.pt')
NPB = find_dir('casmi26-natural-product-panel-benchmark', 'panel.parquet')
FOLDS = os.path.join(NPB, 'casmi26-identity-disjoint-validation-folds')
log('TRAIN', TRAIN); log('V3', V3); log('POOL', POOLD); log('FS', FS); log('NPB', NPB)

try:
    import rdkit  # noqa: F401
    log('rdkit present', rdkit.__version__)
except Exception:
    whl = sorted(glob.glob('/kaggle/input/**/rdkit*.whl', recursive=True))
    log('rdkit missing; wheels:', whl[:3])
    if whl:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '-q', whl[0]], check=False)

# --- code and work dir ------------------------------------------------------------------------
CODE = '/kaggle/working/code'
if not os.path.exists(f'{CODE}/casmi'):
    shutil.copytree(f'{V3}/code/casmi', f'{CODE}/casmi', ignore=shutil.ignore_patterns('__pycache__'))
sys.path.insert(0, CODE)
for f in ['pool_meta.parquet', 'pool_fp.npy', 'fp_bits.npy', 'pool_frag_off.npy', 'pool_frag_mass.npy',
          'train_fp_sel.npy', 'train_structs.parquet']:
    dst = f'{WD}/{f}'
    if not os.path.lexists(dst):
        os.symlink(f'{POOLD}/{f}', dst)

import torch  # noqa: E402
from casmi import chem, fpnet  # noqa: E402
from casmi.build import build_spec_cache, LIBS  # noqa: E402
from casmi.library import Library  # noqa: E402
from casmi.pool import Pool  # noqa: E402
from casmi.engine import Engine, EngineCfg, FEATURES  # noqa: E402

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
log('device', DEV, torch.__version__)

if not os.path.exists(f'{WD}/spec_meta.parquet'):
    build_spec_cache(TRAIN, WD)
log('spec cache ready')

L = Library(WD)
P = Pool(WD)
train_fp = np.load(f'{WD}/train_fp_sel.npy')
fsb = np.load(f'{FS}/fp_bits.npy')
assert np.array_equal(fsb, P.bits), 'fold-safe fp_bits differ from pool fp_bits'
log('pool src counts', pd.Series(P.src).value_counts().to_dict(),
    'src x in_train', pd.crosstab(P.src, P.train_sid >= 0).to_dict())

# --- folds / identities -------------------------------------------------------------------------
st = pd.read_parquet(f'{FOLDS}/structures.parquet',
                     columns=['inchikey14', 'scorer_key', 'alias', 'smiles', 'formula', 'mono_mass',
                              'identity_group', 'fold_identity', 'libs', 'n_enveda_spectra'])
sf = pd.read_parquet(f'{FOLDS}/spectra_folds.parquet').sort_values('row')
assert len(sf) == len(L.sid), (len(sf), len(L.sid))
assert (sf.row.values == np.arange(len(sf))).all()
ts = pd.read_parquet(f'{WD}/train_structs.parquet', columns=['sid', 'inchikey14', 'key'])
assert (ts.sid.values == np.arange(len(ts))).all()
log('library spectra with sid<0:', int((L.sid < 0).sum()))
spec_ik = np.where(L.sid >= 0, ts.inchikey14.values[np.maximum(L.sid, 0)], '')
match = float((spec_ik == sf.inchikey14.values).mean())
log('row alignment train cache vs folds:', match)
assert match > 0.999
spec_grp = sf.identity_group.values.astype(np.int64)
grp_key = st.groupby('identity_group').scorer_key.agg(lambda s: sorted(set(s)))
n_multi = int((grp_key.map(len) > 1).sum())
log('identity groups', len(grp_key), 'with >1 scorer key', n_multi)
grp_keys = grp_key.to_dict()
st0 = st[~st.alias].drop_duplicates('identity_group').set_index('identity_group')
grp_fold = st.groupby('identity_group').fold_identity.agg(lambda s: int(s.iloc[0])).to_dict()

panel = pd.read_parquet(f'{NPB}/panel.parquet')
pk = set(panel.molecule)
G_P = set(st.identity_group[st.scorer_key.isin(pk)].astype(int))
log('panel molecules', len(pk), 'groups', len(G_P))

adduct = L.meta.adduct.astype(str).values
ad_ok = np.isin(adduct, chem.TEST_ADDUCTS)
ce_mean = L.meta.ce_mean.values.astype(np.float64)
ce_n = L.meta.ce_n.values.astype(np.int64)
in_P = np.isin(spec_grp, np.array(sorted(G_P)))
rng = np.random.default_rng(SEED)

# --- build tasks ----------------------------------------------------------------------------------
NPLIB = LIBS.index('enveda-np-examples'); E180 = LIBS.index('enveda-180')
F2LIBS = [LIBS.index(x) for x in ['pluskal_ms2', 'riken', 'gnps', 'massbank', 'mona', 'spectraverse', 'msdial', 'masaryk']]
log('lib ids', dict(enumerate(LIBS)))

_o = np.argsort(spec_grp, kind='stable'); _gs = spec_grp[_o]
_st = np.flatnonzero(np.r_[True, _gs[1:] != _gs[:-1]]); _en = np.r_[_st[1:], len(_gs)]
rows_by_grp = {int(_gs[s]): _o[s:e] for s, e in zip(_st, _en)}
del _o, _gs, _st, _en


def pick_rows(g, lib):
    r = rows_by_grp.get(g, np.zeros(0, np.int64))
    r = r[(L.lib[r] == lib) & ad_ok[r]]
    if len(r) > MAX_Q:
        r = np.sort(rng.choice(r, MAX_Q, replace=False))
    return r


def has_other(g, lib):
    r = rows_by_grp.get(g, np.zeros(0, np.int64))
    return bool(((L.lib[r] != lib) & (L.sid[r] >= 0)).any())


tasks = []
for g in sorted(G_P):
    r = pick_rows(g, NPLIB)
    if len(r) == 0:
        continue
    tasks.append(dict(panel='P', scenario='SX', grp=g, lib=NPLIB, rows=r, fold=-1))
log('P tasks (SX: all 250 panel identity groups hidden in every library)', len(tasks))

r1 = np.where((L.lib == E180) & ad_ok & ~in_P)[0]
g1_all = np.unique(spec_grp[r1])
r2 = np.where(np.isin(L.lib, F2LIBS) & ad_ok & ~in_P)[0]
g2_all = np.unique(spec_grp[r2])
f_tasks = {('F1', k): [] for k in range(5)}
f_tasks.update({('F2', k): [] for k in range(5)})
chosen = set()
for k in range(5):
    cand = np.array([g for g in g1_all if grp_fold.get(int(g), -9) == k])
    sel = rng.choice(cand, min(N_F1, len(cand)), replace=False)
    for g in sorted(sel.tolist()):
        r = pick_rows(g, E180)
        if len(r) == 0:
            continue
        chosen.add(g)
        f_tasks[('F1', k)].append(dict(panel='F1', scenario='S2', grp=g, lib=E180, rows=r, fold=k))
        if has_other(g, E180):
            f_tasks[('F1', k)].append(dict(panel='F1', scenario='S1', grp=g, lib=E180, rows=r, fold=k))
for k in range(5):
    cand = np.array([g for g in g2_all if grp_fold.get(int(g), -9) == k and g not in chosen])
    sel = rng.choice(cand, min(N_F2, len(cand)), replace=False)
    for g in sorted(sel.tolist()):
        rr = rows_by_grp[g]
        rr = rr[np.isin(L.lib[rr], F2LIBS) & ad_ok[rr]]
        if len(rr) == 0:
            continue
        libs_g, cnt = np.unique(L.lib[rr], return_counts=True)
        qlib = int(libs_g[np.argmax(cnt)])
        r = pick_rows(g, qlib)
        f_tasks[('F2', k)].append(dict(panel='F2', scenario='S2', grp=g, lib=qlib, rows=r, fold=k))
        if has_other(g, qlib):
            f_tasks[('F2', k)].append(dict(panel='F2', scenario='S1', grp=g, lib=qlib, rows=r, fold=k))
# interleave F tasks so that a time cut keeps the panels balanced
lists = []  # SX run: panel P only
i = 0
while any(i < len(x) for x in lists):
    for x in lists:
        if i < len(x):
            tasks.append(x[i])
    i += 1
for qid, t in enumerate(tasks):
    t['qid'] = qid
log('total tasks', len(tasks), pd.Series([t['panel'] + t['scenario'] for t in tasks]).value_counts().to_dict())


# --- models ----------------------------------------------------------------------------------------
class RecBank(fpnet.ModelBank):
    def __init__(self, paths, device):
        super().__init__(paths, device)
        self.rec = []

    def logits_el(self, items, bs=64):
        z, e = super().logits_el(items, bs)
        self.rec.append((z, e))
        return z, e


banks = [RecBank([f'{FS}/fpnet_fold{k}.pt'], DEV) for k in range(5)]
bank_all = RecBank([f'{FS}/fpnet_fold{k}.pt' for k in range(5)], DEV)
log('models loaded; nbits', banks[0].nbits)

cfg = EngineCfg(generate=False)
eng = Engine(L, P, train_fp, cfg, bank=None)
_orig_analogs = eng.analogs


def _rec_analogs(*a, **k):
    r = _orig_analogs(*a, **k)
    eng._last_analogs = r
    return r


eng.analogs = _rec_analogs

# --- main loop -------------------------------------------------------------------------------------
Q, S, A = [], [], []
cand_parts, part = [], 0
ZQ, ZS, ZM, EL = [], [], [], []
fcol = {f: i for i, f in enumerate(FEATURES)}


def flush(final=False):
    global part, cand_parts
    if cand_parts:
        pd.concat(cand_parts, ignore_index=True).to_parquet(f'{OUT}/cands_part{part:03d}.parquet', index=False)
        part += 1
        cand_parts = []
    pd.DataFrame(Q).to_parquet(f'{OUT}/queries.parquet', index=False)
    pd.DataFrame(S).to_parquet(f'{OUT}/spectra.parquet', index=False)
    pd.DataFrame(A).to_parquet(f'{OUT}/analogs.parquet', index=False)
    if ZQ:
        np.savez_compressed(f'{OUT}/z.npz', qid=np.array(ZQ), z_single=np.stack(ZS).astype(np.float16),
                            z_merged=np.stack(ZM).astype(np.float16), el=np.stack(EL).astype(np.float32))


n_err = 0
t_loop = time.time()
for ti, t in enumerate(tasks):
    if time.time() - T0 > STOP_AFTER:
        log('time budget reached; stopping at task', ti)
        break
    try:
        g = int(t['grp']); rows = t['rows']; qid = t['qid']
        keys = grp_keys.get(g, [])
        truth = keys[0] if keys else ''
        spectra = []
        for r in rows:
            a, b = L.off[r], L.off[r + 1]
            spectra.append(dict(mz=L.mz[a:b].astype(np.float64), it=L.it[a:b].astype(np.float64),
                                mode=int(L.mode[r]), adduct=adduct[r], prec=float(L.prec[r]),
                                ce=float(ce_mean[r]), ce_n=int(ce_n[r])))
        nm = chem.neutral_mass(np.array([s['prec'] for s in spectra]), np.array([s['adduct'] for s in spectra]))
        target = float(np.nanmedian(nm))
        excl = in_P.copy() if t['scenario'] == 'SX' else (spec_grp == g)
        if t['scenario'] == 'S1':
            excl = excl & (L.lib == t['lib'])
        bank = bank_all if t['panel'] == 'P' else banks[t['fold']]
        bank.rec.clear()
        eng.bank = bank
        eng._last_analogs = []
        t1 = time.time()
        C, X, info = eng.run(spectra, target, exclude=excl)
        dt = time.time() - t1
        is_truth = np.array([k in keys for k in C.key], bool)
        n = len(C.pid)
        df = pd.DataFrame(X, columns=FEATURES)
        df.insert(0, 'qid', np.int32(qid))
        df.insert(1, 'pid', C.pid.astype(np.int64))
        df.insert(2, 'key', C.key)
        df.insert(3, 'formula', C.formula)
        df.insert(4, 'smiles', C.smiles)
        df.insert(5, 'cmass', C.mass)
        df.insert(6, 'train_sid', C.train_sid.astype(np.int64))
        df.insert(7, 'is_truth', is_truth)
        cand_parts.append(df)
        if len(bank.rec) >= 2:
            zs = bank.rec[0][0].mean(0); zm = bank.rec[1][0].mean(0)
            el = 0.5 * (bank.rec[0][1].mean(0) + bank.rec[1][1].mean(0))
            ZQ.append(qid); ZS.append(zs); ZM.append(zm); EL.append(el)
        for j, (sid, sim, shift, isnp) in enumerate(eng._last_analogs):
            A.append(dict(qid=qid, rank=j, sid=int(sid), sim=float(sim), shift=float(shift), is_np=bool(isnp)))
        for r in rows:
            a, b = L.off[r], L.off[r + 1]
            S.append(dict(qid=qid, row=int(r), lib=int(L.lib[r]), instr=int(L.instr[r]), adduct=adduct[r],
                          mode=int(L.mode[r]), prec=float(L.prec[r]), ce=float(ce_mean[r]), ce_n=int(ce_n[r]),
                          mz=L.mz[a:b].astype(np.float32).tolist(), it=L.it[a:b].astype(np.float32).tolist()))
        rank_fz = -1
        if is_truth.any():
            fz = X[:, fcol['fz']]
            rank_fz = int((fz > fz[is_truth].max()).sum()) + 1
        row0 = st0.loc[g] if g in st0.index else None
        Q.append(dict(qid=qid, panel=t['panel'], scenario=t['scenario'], grp=g, fold=int(t['fold']),
                      grp_fold=int(grp_fold.get(g, -1)), qlib=int(t['lib']), truth_key=truth,
                      truth_keys=';'.join(keys),
                      truth_smiles=(row0.smiles if row0 is not None else ''),
                      truth_formula=(row0.formula if row0 is not None else ''),
                      true_mass=(float(row0.mono_mass) if row0 is not None else np.nan),
                      target=target, ppm_true=((target - float(row0.mono_mass)) / float(row0.mono_mass) * 1e6
                                               if row0 is not None else np.nan),
                      n_spec=len(rows), adducts=';'.join(sorted(set(s['adduct'] for s in spectra))),
                      n_pos=int(sum(s['mode'] > 0 for s in spectra)), n_cand=int(n), truth_in=bool(is_truth.any()),
                      n_excl=int(excl.sum()), rank_fz=rank_fz, lib_grp_max=float(info.get('lib_max', 0.0)),
                      top_sim=float(info.get('top_sim', 0.0)), sec=float(dt)))
    except Exception as e:
        n_err += 1
        log('ERROR task', t.get('qid'), t.get('panel'), t.get('scenario'), repr(e))
        traceback.print_exc()
        if n_err > 50:
            raise
    if (ti + 1) % 25 == 0:
        el_t = time.time() - t_loop
        log(f'{ti + 1}/{len(tasks)} done, {el_t / (ti + 1):.2f}s/task, eta {(len(tasks) - ti - 1) * el_t / (ti + 1) / 60:.1f} min, errors {n_err}')
    if (ti + 1) % FLUSH_EVERY == 0:
        flush()
flush(final=True)

# --- merge parts and summary -------------------------------------------------------------------------
parts = sorted(glob.glob(f'{OUT}/cands_part*.parquet'))
cands = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
cands.to_parquet(f'{OUT}/cands.parquet', index=False)
for p in parts:
    os.remove(p)
q = pd.DataFrame(Q)


def mrr(score_col):
    out = {}
    c = cands[['qid', 'is_truth', score_col]].copy()
    c['r'] = c.groupby('qid')[score_col].rank(ascending=False, method='first')
    tr = c[c.is_truth].groupby('qid').r.min()
    rr = (1.0 / tr).where(tr <= 25, 0.0)
    qq = q.set_index('qid')
    for (pn, sc), idx in qq.groupby(['panel', 'scenario']).groups.items():
        v = rr.reindex(idx).fillna(0.0)
        out[f'{pn}_{sc}'] = dict(n=int(len(idx)), mrr=round(float(v.mean()), 4),
                                 cover=round(float(qq.loc[idx, 'truth_in'].mean()), 4))
    return out


summary = dict(n_tasks=len(tasks), n_done=len(q), n_err=n_err, minutes=round((time.time() - T0) / 60, 1),
               fz=mrr('fz'), ap=mrr('ap'), lib_max=mrr('lib_max'), fr_int=mrr('fr_int'),
               n_cands=int(len(cands)), features=FEATURES)
json.dump(summary, open(f'{OUT}/summary.json', 'w'), indent=1)
log(json.dumps({k: v for k, v in summary.items() if k != 'features'}, indent=1))
log('done')
