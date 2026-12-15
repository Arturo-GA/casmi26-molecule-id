"""Is bt_llr / fr_llr redundant with the 0.520's ICE+GL? (sigbench_20261202, 3-dic)

ICE (ICEBERG msg_all) and GL (GLACIER, MassSpecGym) scores come from the Kaggle CPU kernels
jarturo/casmi26-sigbench-icegl-{p,f1a,f1b,f2} (kaggle_icegl/build.py): mean entropy similarity between each query's
covered spectra and the model's predicted spectrum, for the top-20 ISO candidates of every query.
Caveats that decide the reading:
  * MassSpecGym is built from public libraries. 99 % of P truths and 100 % of F2 truths have public reference spectra
    (they are likely MassSpecGym training molecules), so ICE/GL on P and F2 are memorisation-inflated (= class 1 in
    the test). Only F1 (enveda-180, 1 % public) is a clean class-2-like measurement of ICE/GL.
  * Kaggle runs CPython 3.13: the packages' RDKit 2025.03 wheel cannot install, so the runners used RDKit 2026.03
    with --any-rdkit (not panel-exact). If the public 0.520 ran on the same image, its own ICE+GL layer would have
    failed the same way (to be checked in its log).
  * Row selection caveat: the kernels scored the top-20 ISO candidates of the leaky ISO+ base
    (cache/base_isopub.npy, NP-likeness leak). The subset therefore favours rows that base liked; the truth is
    inside for >= 99.5 % of queries. Results are reported on that subset only.
Evaluation on the scored subset (rows of the ICE/GL tables; queries without the truth there keep RR 0 everywhere):
  base       ISO base (no library features) and ISO+r (ISO + fr_pub + RDKit NP-likeness for every candidate)
  0520 fuse  z(base) + 0.5 z(ice) + 0.5 z(gl), z within query over scored members (missing -> 0), with the base as
             a continuous score or as 1/rank (the 0.520 feeds 1/(i+1))
  on top     bt_llr / fr_llr / bt_nb z-blended on top of the fused score, lambda by nested CV on F (P: lambda of all F)
  F03        base ISO+r + BUN2 (cache/base_isor_bun2.npy) against ISO+r, bare and after the ICE+GL fusion (overlap)
Outputs: results/icegl/*.csv, run metrics.json.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
os.environ.setdefault('V3CODE', str(HERE / 'data' / 'code'))
import bench as B  # noqa: E402
from run_wave1 import iso_mask, LIB_FEATS  # noqa: E402

PARAMS = json.loads(os.environ.get('CASMI_PARAMS', '{}'))
RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', HERE / 'results'))
RUN_DIR.mkdir(parents=True, exist_ok=True)
OUT = HERE / 'results' / 'icegl'
OUT.mkdir(parents=True, exist_ok=True)
SIG = HERE / 'data' / 'signals'
SHARDS = str(PARAMS.get('shards', 'p,f1a,f1b,f2a,f2b')).split(',')
ON_TOP = str(PARAMS.get('on_top', 'bt_llr,fr_llr,bt_nb,kn_w4,kn_ntan')).split(',')


def zw(qid, x):
    return B.zscore_within(qid, np.asarray(x, np.float64))


def rr_of(c, s, q):
    return B.rr_per_query(c.qid.values, s, c.is_truth.values, all_qids=q.qid.values)


def fmt(d, keys=('PS2', 'F1S2', 'F2S2', 'ALL')):
    dd = {r['panel'] + r['scenario']: r for r in d.to_dict('records')}
    return ' | '.join(f"{k} {dd[k]['mrr_a']:.4f}->{dd[k]['mrr_b']:.4f} ({dd[k]['delta']:+.4f} "
                      f"[{dd[k]['lo']:+.4f},{dd[k]['hi']:+.4f}] {dd[k]['rescues']}/{dd[k]['losses']})"
                      for k in keys if k in dd)


def main():
    t0 = time.time()
    q, c, feats = B.load()
    mi = iso_mask(q, c)
    c_iso = c.loc[mi].copy()
    q_iso = q[q.qid.isin(set(c_iso.qid))].copy()
    base_iso = np.load(Path(B.CACHE) / 'base_iso.npy')
    base_isor = np.load(Path(B.CACHE) / 'base_isopub_rdkit.npy')
    base_bun2 = np.load(Path(B.CACHE) / 'base_isor_bun2.npy')     # F03: ISO+r + BUN2 (Enmienda 4)
    assert len(base_iso) == len(c_iso) == len(base_isor) == len(base_bun2)
    c_iso['b_iso'] = base_iso
    c_iso['b_isor'] = base_isor
    c_iso['b_bun2'] = base_bun2
    sig = pd.read_parquet(SIG / 'bt.parquet').join(pd.read_parquet(SIG / 'frag.parquet')[['fr_llr']], how='outer')
    if (SIG / 'knn.parquet').exists():
        sig = sig.join(pd.read_parquet(SIG / 'knn.parquet'), how='outer')
    for s in ON_TOP:
        c_iso[s] = sig[s].reindex(c_iso.index).values
    parts = []
    for sh in SHARDS:
        f = HERE / 'data' / 'icegl' / sh / 'icegl_scores.parquet'
        if f.exists():
            parts.append(pd.read_parquet(f).assign(shard=sh))
        else:
            print('missing shard', sh)
    ig = pd.concat(parts, ignore_index=True).drop_duplicates(['qid', 'pid'])
    sub = c_iso.merge(ig[['qid', 'pid', 'ice', 'gl']], on=['qid', 'pid'], how='inner')
    sub = sub.sort_values(['qid', 'pid'], kind='mergesort').reset_index(drop=True)
    qs = q_iso[q_iso.qid.isin(set(sub.qid))].copy()
    pan = qs.set_index('qid').panel
    cov = sub.groupby(pan.reindex(sub.qid).values).agg(rows=('qid', 'size'), q=('qid', 'nunique'),
                                                        ice=('ice', lambda x: x.notna().mean()),
                                                        gl=('gl', lambda x: x.notna().mean()))
    tq = sub[sub.is_truth].groupby('qid').size()
    cov['truth_in_subset'] = pd.Series(1, index=tq.index).groupby(pan.reindex(tq.index).values).sum()
    print('scored subset\n', cov.round(3).to_string(), flush=True)
    qid = sub.qid.values
    rows, out = [], {}
    # standalone and same-formula AUC
    for nm in ['ice', 'gl'] + ON_TOP + ['b_iso', 'b_isor', 'b_bun2']:
        x = sub[nm].values.astype(np.float64)
        filled = np.where(np.isfinite(x), x, np.nanmin(x) - 1)
        mt = B.mrr_table(qs, sub, filled)['mrr'].round(4).to_dict()
        auc = B.same_formula_auc(sub, x)
        print(f'standalone {nm}: ' + ' '.join(f'{k[0]}{k[1]} {v}' for k, v in mt.items()) + f" | sfAUC {auc['auc']:.3f} (n {auc['n']})",
              flush=True)
        out[f'standalone_{nm}'] = {f'{k[0]}{k[1]}': v for k, v in mt.items()}
        out[f'sfauc_{nm}'] = auc
    # within-query rank correlations (Spearman of z) between bt_llr and the forward models
    zz = pd.DataFrame({k: zw(qid, sub[k].values) for k in ['ice', 'gl', 'b_iso'] + ON_TOP})
    both = sub.ice.notna() & sub.gl.notna()
    corr = zz[both.values].corr(method='spearman').round(3)
    print('Spearman of within-query z (rows with ice and gl):\n', corr.to_string(), flush=True)
    out['corr'] = corr.to_dict()
    # 0.520 fusion on each base
    fused_rr = {}
    for bname in ['b_iso', 'b_isor', 'b_bun2']:
        b = sub[bname].values
        rk = pd.Series(b).groupby(qid).rank(ascending=False, method='first').values
        for form, bs in [('cont', b), ('recip', 1.0 / rk)]:
            fused = zw(qid, bs) + 0.5 * zw(qid, sub.ice.values) + 0.5 * zw(qid, sub.gl.values)
            fused_rr[(bname, form)] = rr_of(sub, fused, qs)
            fused_rr[(bname, form, 'base')] = rr_of(sub, bs, qs)
            ice_only = zw(qid, bs) + 0.5 * zw(qid, sub.ice.values)
            for lab, s in [('fuse', fused), ('ice_only', ice_only)]:
                d = B.paired_delta(qs, rr_of(sub, bs, qs), rr_of(sub, s, qs))
                print(f'[{bname} {form}] {lab} vs base: ' + fmt(d), flush=True)
                for r in d.to_dict('records'):
                    rows.append(dict(base=bname, form=form, test=f'{lab}_vs_base', **r))
            # on-top signals over the fused score (lambda nested on F)
            for s_name in ON_TOP:
                res = B.evaluate(f'{bname}_{form}_fuse+{s_name}', qs, sub, fused, sub[s_name].values,
                                 out_dir=str(OUT))
                print(f'[{bname} {form}] fuse + {s_name}: ' + B.short(res), flush=True)
                for r in res['blend_delta']:
                    rows.append(dict(base=bname, form=form, test=f'{s_name}_on_fuse', lam_F=res['lam_F'], **r))
                # same signal on the bare base (same subset) for comparison
                res0 = B.evaluate(f'{bname}_{form}_base+{s_name}', qs, sub, bs, sub[s_name].values, out_dir=str(OUT))
                print(f'[{bname} {form}] base + {s_name}: ' + B.short(res0), flush=True)
                for r in res0['blend_delta']:
                    rows.append(dict(base=bname, form=form, test=f'{s_name}_on_base', lam_F=res0['lam_F'], **r))
    # F03 overlap: does the ISO+r + BUN2 gain survive the 0.520's ICE+GL fusion? (same scored subset)
    for form in ['cont', 'recip']:
        for lab, a, b in [('bun2_vs_isor_bare', fused_rr[('b_isor', form, 'base')], fused_rr[('b_bun2', form, 'base')]),
                          ('bun2_vs_isor_after_icegl', fused_rr[('b_isor', form)], fused_rr[('b_bun2', form)]),
                          ('bun2_alone_vs_isor_icegl', fused_rr[('b_isor', form)], fused_rr[('b_bun2', form, 'base')])]:
            d = B.paired_delta(qs, a, b)
            print(f'[F03 overlap {form}] {lab}: ' + fmt(d), flush=True)
            for r in d.to_dict('records'):
                rows.append(dict(base='b_bun2', form=form, test=lab, **r))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / 'icegl_eval.csv', index=False)
    cov.to_csv(OUT / 'coverage.csv')
    json.dump({'summary': out, 'seconds': time.time() - t0}, open(RUN_DIR / 'metrics.json', 'w'), indent=1,
              default=float)
    print(f'done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
