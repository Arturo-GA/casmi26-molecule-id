"""sigbench_20261202 wave 1: cheap CPU signals (fragments, fingerprint logits, chemistry rules).

Why two views. The class-2 simulation (S2) hides every reference spectrum of the answer, so the answer is the only
train structure without visible spectra: a ranker that uses library features discards 30-72 % of the decoys for
free (base MRR 0.89-0.99, far above the leaderboard). The primary view is therefore ISO:
  ISO   S2 queries, candidates restricted to the answer's formula (isomers, >= 2), library features removed from
        the base; base_iso = LightGBM lambdarank, identity-fold CV on F, applied to P. This is the error the
        strong public bases keep (POOL-DEPTH-0479: 38/39 recoverable answers already had their formula in the 25).
  ISO+  same, with two public 0.520 components added to the base: the public MetFrag-lite re-scorer (FR 3-25,
        frag_rescore DEFAULT_CFG) and NP-likeness. A new fragment signal must beat these.
  TOP   full candidate lists, base top-30 (secondary; inflated base).
Signals: standalone MRR, same-formula AUC, hard-decoy AUC, z-blend with lambda chosen by nested CV on F
(P uses the lambda chosen on all F), paired bootstrap CI, rescues/losses.
"""
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
os.environ.setdefault('V3CODE', str(HERE / 'data' / 'code'))
import bench as B  # noqa: E402

PARAMS = json.loads(os.environ.get('CASMI_PARAMS', '{}'))
RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', HERE / 'results'))
RUN_DIR.mkdir(parents=True, exist_ok=True)
OUT = HERE / 'results' / 'wave1'
OUT.mkdir(parents=True, exist_ok=True)
K = int(PARAMS.get('k', 30))
FAMILIES = str(PARAMS.get('families', 'frag,fp,chem')).split(',')
WORKERS = int(PARAMS.get('workers', 6))
EVALFAM = str(PARAMS.get('evalfam', ','.join(FAMILIES + ['ref']))).split(',')
OUTNAME = str(PARAMS.get('out', 'summary'))
FEATADD = [x for x in str(PARAMS.get('featadd', '')).split(',') if x]
NPL = str(PARAMS.get('npl', 'pool'))          # 'rdkit': NP-likeness from RDKit for every candidate (no leak)
VIEWS = str(PARAMS.get('views', 'ISO,ISO+,TOP')).split(',')
PLUS = 'ISO+r' if NPL == 'rdkit' else 'ISO+'   # corrected view keeps its own label and output files
GLOBAL_SCALE = {'w2_cl', 'w2_fa', 'w2_fa_ion', 'w2_nh4', 'w2_na'}
AUX = HERE / 'data' / 'aux'
SIGCACHE = HERE / 'data' / 'signals'
SIGCACHE.mkdir(parents=True, exist_ok=True)
LIB_FEATS = ['lib_max', 'lib_mean', 'lib_top3', 'lib_nspec', 'lib_cos', 'lib_max_rank', 'lib_gap', 'lib_grp_max',
             'lib_hit', 'lib_same_adduct', 'lib_x_fz', 'agree_lib']


def topk_mask(c, base, k):
    r = pd.Series(base).groupby(c.qid.values).rank(ascending=False, method='first').values
    return r <= k


def iso_mask(q, c):
    tf = c[c.is_truth].groupby('qid').formula.first()
    same = (c.formula.values == tf.reindex(c.qid).values)
    scen = q.set_index('qid').scenario.reindex(c.qid).values
    m = same & (scen == 'S2')
    n = pd.Series(m).groupby(c.qid.values).transform('sum').values
    return m & (n >= 2)


# ------------------------------------------------------------------------------------------- signals
def _frag_worker(args):
    cpart, spart, corpus = args
    import signals_frag as sf
    return sf.compute(None, cpart, spart, np.ones(len(cpart), bool), corpus=corpus, verbose=False)


def _frpub_worker(args):
    cpart, spart = args
    sys.path.insert(0, str(AUX))
    import frag_rescore as fr
    fr.warmup()
    cache = {}
    out = pd.Series(np.nan, index=cpart.index)
    by_q = {k: v for k, v in spart.groupby('qid')}
    for qid, g in cpart.groupby('qid', sort=False):
        sp = by_q.get(qid)
        if sp is None:
            continue
        spec = [dict(mz=np.asarray(m, float), it=np.asarray(i, float) / max(np.max(i), 1e-12), adduct=a, prec=p, mode=md)
                for m, i, a, p, md in zip(sp.mz, sp.it, sp.adduct, sp.prec, sp['mode']) if len(m)]
        vals = fr.score_molecule(spec, list(g.smiles.values), cache=cache)
        out.loc[g.index] = [np.nan if v is None else v for v in vals]
        if len(cache) > 30000:
            cache.clear()
    return out


def _chunks(c_sig, spectra, n):
    qids = c_sig.qid.unique()
    for ch in np.array_split(qids, n):
        m = c_sig.qid.isin(ch)
        yield c_sig.loc[m, ['qid', 'smiles']], spectra[spectra.qid.isin(ch)]


def frag_signals(c_sig, spectra):
    f = SIGCACHE / 'frag.parquet'
    if f.exists():
        return pd.read_parquet(f)
    import signals_frag as sf
    t = time.time()
    corpus = sf.build_corpus_idf(spectra)
    print(f'  corpus idf: {len(corpus[0])} bins over {corpus[1]} queries ({time.time() - t:.0f}s)', flush=True)
    with Pool(WORKERS) as pool:
        parts = pool.map(_frag_worker, [(a, b, corpus) for a, b in _chunks(c_sig, spectra, WORKERS * 6)])
        pub = pool.map(_frpub_worker, list(_chunks(c_sig, spectra, WORKERS * 6)))
    out = pd.concat(parts).reindex(c_sig.index)
    out['fr_pub'] = pd.concat(pub).reindex(c_sig.index)
    out.to_parquet(f)
    print(f'  frag signals done ({time.time() - t:.0f}s)', flush=True)
    return out


def chem_signals(c_sig, spectra):
    f = SIGCACHE / 'chem.parquet'
    if f.exists():
        return pd.read_parquet(f)
    import signals_chem as sc
    t = time.time()
    out = sc.compute(c_sig, spectra, np.ones(len(c_sig), bool)).reindex(c_sig.index)
    out.to_parquet(f)
    print(f'  chem signals done ({time.time() - t:.0f}s)', flush=True)
    return out


def fp_signals(q, c_sig, base_sig):
    f = SIGCACHE / 'fp.parquet'
    if f.exists():
        return pd.read_parquet(f)
    import signals_fp as sp
    t = time.time()
    zfile = str(HERE / 'data' / 'bench' / 'z.npz')
    allm = np.ones(len(c_sig), bool)
    out = sp.compute(q, c_sig, allm, zfile, str(AUX / 'fp_bits.npy'), str(SIGCACHE), workers=WORKERS)
    print(f'  fp signals done ({time.time() - t:.0f}s)', flush=True)
    out['fp_learn'] = sp.learned_scorer(q, c_sig, allm, zfile, str(AUX / 'fp_bits.npy'), str(SIGCACHE), base_sig,
                                        workers=WORKERS)
    print(f'  fp learned scorer done ({time.time() - t:.0f}s)', flush=True)
    out = out.reindex(c_sig.index)
    out.to_parquet(f)
    return out


def misc_signals(q, c_sig, spectra):
    f = SIGCACHE / 'misc.parquet'
    if f.exists():
        return pd.read_parquet(f)
    import signals_misc as sm
    t = time.time()
    out = sm.frag_consistency(c_sig, spectra, workers=WORKERS)
    out['mx_seen'] = sm.seen_flag(q, c_sig)
    out = out.reindex(c_sig.index)
    out.to_parquet(f)
    print(f'  misc signals done ({time.time() - t:.0f}s)', flush=True)
    return out


def w2_signals(q, c_sig, spectra):
    f = SIGCACHE / 'w2.parquet'
    if f.exists():
        return pd.read_parquet(f)
    import signals_w2 as s2
    t = time.time()
    out = s2.compute(q, c_sig, spectra, workers=WORKERS).reindex(c_sig.index)
    out.to_parquet(f)
    print(f'  w2 signals done ({time.time() - t:.0f}s)', flush=True)
    return out


def bt_signals(q, c_sig, spectra, iso_rows):
    f = SIGCACHE / 'bt.parquet'
    if f.exists():
        return pd.read_parquet(f)
    import signals_bt as sb
    t = time.time()
    out = sb.compute(q, c_sig, spectra, iso_rows, workers=WORKERS).reindex(c_sig.index)
    out.to_parquet(f)
    print(f'  bt signals done ({time.time() - t:.0f}s)', flush=True)
    return out


def flav_signals(c_sig, spectra, iso_rows):
    f = SIGCACHE / 'flav.parquet'
    if f.exists():
        return pd.read_parquet(f)
    import signals_flav as sfl
    t = time.time()
    out = sfl.compute(c_sig, spectra, iso_rows).reindex(c_sig.index)
    out.to_parquet(f)
    print(f'  flav signals done ({time.time() - t:.0f}s)', flush=True)
    return out


def s2v_signals(q, c_sig, spectra):
    f = SIGCACHE / 's2v.parquet'
    if f.exists():
        return pd.read_parquet(f)
    import signals_s2v as s2v
    t = time.time()
    out = s2v.compute(q, c_sig, spectra, workers=WORKERS).reindex(c_sig.index)
    out.to_parquet(f)
    print(f'  s2v signals done ({time.time() - t:.0f}s)', flush=True)
    return out


def btml_signals(q, c_sig, spectra, iso_rows):
    f = SIGCACHE / 'btml.parquet'
    if f.exists():
        return pd.read_parquet(f)
    import signals_btml as sbm
    t = time.time()
    out = sbm.compute(q, c_sig, spectra, iso_rows, workers=WORKERS).reindex(c_sig.index)
    out.to_parquet(f)
    print(f'  btml signals done ({time.time() - t:.0f}s)', flush=True)
    return out


def bth_signals(q, c_sig, spectra, iso_rows, h):
    f = SIGCACHE / f'bth{h}.parquet'
    if f.exists():
        return pd.read_parquet(f)
    import signals_bt as sbt
    t = time.time()
    out = sbt.compute(q, c_sig, spectra, iso_rows, workers=WORKERS, hshift=h, prefix=f'bth{h}').reindex(c_sig.index)
    out.to_parquet(f)
    print(f'  bth{h} signals done ({time.time() - t:.0f}s)', flush=True)
    return out


# ------------------------------------------------------------------------------------------- report
def knn_signals(q, c_sig, spectra):
    f = SIGCACHE / 'knn.parquet'
    if f.exists():
        return pd.read_parquet(f)
    import signals_knn as kn
    t = time.time()
    out = kn.compute(q, c_sig, spectra, workers=WORKERS).reindex(c_sig.index)
    out.to_parquet(f)
    print(f'  knn signals done ({time.time() - t:.0f}s)', flush=True)
    return out


def k02_signals(q, c_sig, spectra, iso_rows):
    f = SIGCACHE / 'k02.parquet'
    if f.exists():
        return pd.read_parquet(f)
    import signals_k02 as k2
    t = time.time()
    out = k2.compute(q, c_sig, spectra, iso_rows, workers=WORKERS).reindex(c_sig.index)
    out.to_parquet(f)
    print(f'  k02 signals done ({time.time() - t:.0f}s)', flush=True)
    return out


def row_of(res, view):
    d = {r['panel'] + r['scenario']: r for r in res['blend_delta']}
    row = dict(view=view, name=res['name'], coverage=res['coverage'], sf_auc=res['sf_auc']['auc'],
               sf_n=res['sf_auc']['n'], hard_auc=res['hard_auc']['auc'], hard_n=res['hard_auc']['n'],
               rho=res['corr_with_base'], lam_F=res['lam_F'])
    for k in ['PS2', 'PS1', 'F1S2', 'F2S2', 'F2S1', 'ALL']:
        if k in d:
            row[k] = d[k]['delta']; row[k + '_lo'] = d[k]['lo']; row[k + '_hi'] = d[k]['hi']
            row[k + '_rl'] = f"{d[k]['rescues']}/{d[k]['losses']}"
            row[k + '_base'] = d[k]['mrr_a']
    return row


def main():
    t0 = time.time()
    q, c, feats = B.load()
    pm = pd.read_parquet(AUX / 'pool_meta.parquet', columns=['pid', 'np_likeness'])
    if NPL == 'rdkit':
        pm = pd.read_parquet(SIGCACHE / 'np_rdkit.parquet').rename(columns={'np_rdkit': 'np_likeness'})
    c = c.merge(pm, on='pid', how='left')
    base = B.base_scores(q, c, feats)
    mt = topk_mask(c, base, K)
    mi = iso_mask(q, c)
    sig_rows = mt | mi
    c_sig = c.loc[sig_rows].copy()
    spectra = pd.read_parquet(HERE / 'data' / 'bench' / 'spectra.parquet')
    print(f'signal rows {len(c_sig)} (top-{K} {int(mt.sum())}, iso {int(mi.sum())}); queries {c_sig.qid.nunique()}',
          flush=True)
    S = pd.DataFrame(index=c_sig.index)
    fam_cols = {}
    for fam, fn in [('frag', lambda: frag_signals(c_sig, spectra)), ('chem', lambda: chem_signals(c_sig, spectra)),
                    ('fp', lambda: fp_signals(q, c_sig, base[sig_rows])), ('misc', lambda: misc_signals(q, c_sig, spectra)),
                    ('w2', lambda: w2_signals(q, c_sig, spectra)),
                    ('bt', lambda: bt_signals(q, c_sig, spectra, mi[sig_rows])),
                    ('flav', lambda: flav_signals(c_sig, spectra, mi[sig_rows])),
                    ('s2v', lambda: s2v_signals(q, c_sig, spectra)),
                    ('btml', lambda: btml_signals(q, c_sig, spectra, mi[sig_rows])),
                    ('bth0', lambda: bth_signals(q, c_sig, spectra, mi[sig_rows], 0)),
                    ('bth2', lambda: bth_signals(q, c_sig, spectra, mi[sig_rows], 2)),
                    ('knn', lambda: knn_signals(q, c_sig, spectra)),
                    ('k02', lambda: k02_signals(q, c_sig, spectra, mi[sig_rows]))]:
        if fam in FAMILIES:
            part = fn()
            fam_cols[fam] = list(part.columns)
            S = S.join(part)
    print(f'signals ready ({time.time() - t0:.0f}s): {list(S.columns)}', flush=True)

    # ---------------- ISO views
    feats_nolib = [f for f in feats if f not in LIB_FEATS]
    c_iso = c.loc[mi].copy()
    qs = set(c_iso.qid)
    q_iso = q[q.qid.isin(qs)].copy()
    base_iso = B.base_scores(q_iso, c_iso.reset_index(drop=True), feats_nolib, tag='base_iso')
    S_iso = S.reindex(c_iso.index)
    c_iso2 = c_iso.reset_index(drop=True)
    extra = np.column_stack([S_iso['fr_pub'].values if 'fr_pub' in S_iso else np.full(len(c_iso2), np.nan),
                             c_iso2.np_likeness.values])
    path = Path(B.CACHE) / ('base_isopub_rdkit.npy' if NPL == 'rdkit' else 'base_isopub.npy')
    if path.exists():
        base_isop = np.load(path)
    else:
        base_isop = B.base_scores(q_iso, c_iso2, feats_nolib, extra=extra, extra_names=['fr_pub', 'np_likeness'])
        np.save(path, base_isop)
    for nm, b in [('base_iso', base_iso), (f'base_{PLUS}', base_isop)]:
        print(nm); print(B.mrr_table(q_iso, c_iso2, b).round(4).to_string())
    # ---------------- TOP view
    c_top = c.loc[mt].copy()
    base_top = base[mt]
    S_top = S.reindex(c_top.index)
    c_top2 = c_top.reset_index(drop=True)

    sigs = [x for fam in FAMILIES if fam in EVALFAM for x in fam_cols.get(fam, [])]
    if 'ref' in EVALFAM:
        sigs += ['ref_fr_int', 'ref_fp_ll', 'ref_np_likeness']
    rows = []
    for name in sigs:
        scales = ['query', 'global'] if name in GLOBAL_SCALE else ['query']
        for view, qq, cc, bb, ss in [v for v in [
            ('ISO', q_iso, c_iso2, base_iso, None), (PLUS, q_iso, c_iso2, base_isop, None),
                ('TOP', q, c_top2, base_top, None)] if v[0].rstrip('r') in VIEWS]:
            if name.startswith('ref_'):
                col = name[4:]
                s = cc[col].values.astype(np.float64)
            else:
                src = S_iso if view.startswith('ISO') else S_top
                s = src[name].values.astype(np.float64)
            if not np.isfinite(s).any() or np.nanstd(s) < 1e-12:
                continue
            if view.startswith('ISO+') and name == 'fr_pub':
                continue
            for sc in scales:
                nm = name if sc == 'query' else name + '_g'
                res = B.evaluate(f'{view}_{nm}', qq, cc, bb, s, out_dir=str(OUT), sig_scale=sc)
                print(f'[{view}] ' + B.short(res), flush=True)
                rows.append(row_of(res, view))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / f'{OUTNAME}.csv', index=False)
    # ---------------- feature-add test: signal as an extra LightGBM feature of the ISO+ base
    fa_rows = []
    for name in FEATADD:
        sv = c_iso2[name[4:]].values if name.startswith('ref_') else S_iso[name].values
        ex = np.column_stack([extra, sv.astype(np.float64)])
        t1 = time.time()
        b2 = B.base_scores(q_iso, c_iso2, feats_nolib, extra=ex, extra_names=['fr_pub', 'np_likeness', name])
        rr_a = B.rr_per_query(c_iso2.qid.values, base_isop, c_iso2.is_truth.values, all_qids=q_iso.qid.values)
        rr_b = B.rr_per_query(c_iso2.qid.values, b2, c_iso2.is_truth.values, all_qids=q_iso.qid.values)
        d = B.paired_delta(q_iso, rr_a, rr_b)
        for r in d.to_dict('records'):
            fa_rows.append(dict(name=name, **r))
        dd = {r['panel'] + r['scenario']: r for r in d.to_dict('records')}
        print(f'[FEATADD {PLUS}] {name} ({time.time() - t1:.0f}s): ' + ' | '.join(
            f"{k} {dd[k]['mrr_b']:.4f} ({dd[k]['delta']:+.4f} [{dd[k]['lo']:+.4f},{dd[k]['hi']:+.4f}] {dd[k]['rescues']}/{dd[k]['losses']})"
            for k in ['PS2', 'F1S2', 'F2S2', 'ALL'] if k in dd), flush=True)
    if fa_rows:
        pd.DataFrame(fa_rows).to_csv(OUT / f'featadd_{OUTNAME}.csv', index=False)
    cols = ['view', 'name', 'sf_auc', 'hard_auc', 'rho', 'lam_F', 'PS2', 'PS2_lo', 'F1S2', 'F1S2_lo', 'F2S2',
            'F2S2_lo', 'ALL', 'ALL_lo']
    pd.set_option('display.width', 250)
    print(T[[x for x in cols if x in T.columns]].round(4).to_string(index=False))
    json.dump({'rows': rows, 'k': K, 'seconds': time.time() - t0}, open(RUN_DIR / 'metrics.json', 'w'), indent=1,
              default=float)


if __name__ == '__main__':
    main()
