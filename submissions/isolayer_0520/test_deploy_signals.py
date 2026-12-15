"""Parity test of deploy_signals.py against the stored sigbench_20261202 signal values (isolayer_0520, 3-dic-2026).

  P panel   every signal row of the 500 P-panel queries (S1 and S2), deployable state (datasets/casmi26-isolayer/state)
  F sample  random F-panel signal rows, each with the fold-consistent state (bench fold = query grp_fold), fitted by
            deploy_signals.fit_state into --folds-dir (refitted there if missing; never inside the dataset)
K01 runs with the bench simulation exclusions (S2: the query identity group's library structures are dropped; S1: that
group's spectra in the query library), as signals_knn did. Also checked: the module's K01 library equals the bench
knn_lib.npz, the P-panel K01 neighbours (sid, tan, s per rank) against the bench knn_detail.parquet, the numba
Tanimoto equals the numpy formula, fit determinism (an independent P refit gives the same state), runtime per 1000
candidates (deployment semantics, no exclusions), and a smoke run of the deployment path on competition-format rows
(data/test.parquet + a submission csv as candidate lists; functional only).
Reads experiments/sigbench_20261202 (read-only). Writes only --report (JSON) and caches under --work.

  .venv\\Scripts\\python.exe submissions\\isolayer_0520\\test_deploy_signals.py --work <scratch dir>
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import deploy_signals as DS  # noqa: E402

BENCH = ROOT / 'experiments' / 'sigbench_20261202'
STATE = ROOT / 'datasets' / 'casmi26-isolayer' / 'state'


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def stored_values(bench, c, rows):
    S = bench / 'data' / 'signals'
    T = pd.read_parquet(S / 'frag.parquet', columns=['fr_pub', 'fr_llr', 'fr_prec1'])
    T = T.join(pd.read_parquet(S / 'bt.parquet', columns=['bt_llr', 'bt_nb']))
    T = T.join(pd.read_parquet(S / 'btml.parquet', columns=['btml_nb']))
    T = T.join(pd.read_parquet(S / 'knn.parquet', columns=['kn_w4', 'kn_max']))
    T = T.join(pd.read_parquet(S / 'knnx.parquet', columns=['kx_xiso']))
    npr = pd.read_parquet(S / 'np_rdkit.parquet').set_index('pid').np_rdkit
    T = T.loc[rows]
    T['np_likeness'] = npr.reindex(c.loc[rows, 'pid'].values).values
    return T[DS.COLUMNS]


def bench_exclusions(bench, q):
    """signals_knn library groups (structures.identity_group by inchikey14, -1 if none) + per-query rules."""
    ts = pd.read_parquet(bench / 'data' / 'aux' / 'train_structs.parquet', columns=['sid', 'inchikey14'])
    st = pd.read_parquet(bench / 'data' / 'aux' / 'structures.parquet',
                         columns=['inchikey14', 'identity_group']).drop_duplicates('inchikey14')
    grp = ts.inchikey14.map(st.set_index('inchikey14').identity_group).fillna(-1).astype(np.int64)
    return dict(lib_grp=pd.Series(grp.values, index=ts.sid.values),
                queries=q.set_index('qid')[['grp', 'scenario', 'qlib']])


def compare(new, old, c, label):
    rows, bad = [], []
    for col in DS.COLUMNS:
        a = new[col].to_numpy(np.float64); b = old[col].to_numpy(np.float64)
        fa, fb = np.isfinite(a), np.isfinite(b)
        both = fa & fb
        d = np.abs(a[both] - b[both])
        rel = d / np.maximum(np.abs(b[both]), 1e-300)
        rows.append(dict(set=label, column=col, n=int(len(a)), n_both=int(both.sum()),
                         nan_new=int((~fa).sum()), nan_stored=int((~fb).sum()), nan_agree=float((fa == fb).mean()),
                         exact=float((d == 0).mean()) if both.any() else float('nan'),
                         within_1e9=float((d <= 1e-9).mean()) if both.any() else float('nan'),
                         within_1e6=float((d <= 1e-6).mean()) if both.any() else float('nan'),
                         max_abs=float(d.max()) if both.any() else 0.0,
                         max_rel=float(rel.max()) if both.any() else 0.0))
        diff = np.zeros(len(a), bool)
        diff[both] = np.abs(a[both] - b[both]) > 1e-9
        diff |= fa != fb
        for i in np.flatnonzero(diff)[:8]:
            r = new.index[i]
            bad.append(dict(set=label, column=col, row=int(r), qid=int(c.at[r, 'qid']), pid=int(c.at[r, 'pid']),
                            smiles=str(c.at[r, 'smiles']), new=float(a[i]), stored=float(b[i])))
    return pd.DataFrame(rows), bad


def check_library(lib, bench, excl):
    d = np.load(bench / 'data' / 'signals' / 'knn_lib.npz', allow_pickle=True)
    A = lib.arrays()
    key = np.load(lib.files['sid'].replace('sid.npy', 'key.npy'))
    grp = excl['lib_grp'].reindex(A['sid']).fillna(-1).astype(np.int64).to_numpy()
    out = dict(n=int(len(A['sid'])), sid=bool(np.array_equal(A['sid'], d['sid'])),
               mass=bool(np.array_equal(A['mass'], d['mass'])),
               key=bool(np.array_equal(key.astype(str), d['key'].astype(str))),
               fp=bool(np.array_equal(A['fp'], d['fp'])), grp=bool(np.array_equal(grp, d['grp'])))
    return out


def knn_detail_check(bench, c, rows, cand, details):
    """Neighbour-level comparison with the bench knn_detail.parquet (qid, pid, rank -> sid, tan, s)."""
    pos_of_q = {k: v.values for k, v in pd.Series(np.arange(len(cand))).groupby(cand.qid.values, sort=False)}
    pid = c.loc[rows, 'pid'].to_numpy()
    recs = []
    for qid, det in details:
        pos = pos_of_q[qid]
        recs += [(qid, int(pid[pos[k]]), r, sid, tn, s) for (k, r, sid, tn, s, _m) in det]
    N = pd.DataFrame(recs, columns=['qid', 'pid', 'rank', 'sid', 'tan', 's'])
    D = pd.read_parquet(bench / 'data' / 'signals' / 'knn_detail.parquet')
    D = D[D.qid.isin(set(cand.qid)) & D.pid.isin(set(pid))]
    M = N.merge(D, on=['qid', 'pid', 'rank'], how='outer', suffixes=('_n', '_b'), indicator=True)
    both = M[M._merge == 'both']
    ds = both[both.s_n != both.s_b]
    return dict(slots_new=int(len(N)), slots_bench=int(len(D)), only_new=int((M._merge == 'left_only').sum()),
                only_bench=int((M._merge == 'right_only').sum()), sid_differ=int((both.sid_n != both.sid_b).sum()),
                tan_differ=int((both.tan_n != both.tan_b).sum()), s_differ=int(len(ds)),
                s_differ_queries=int(ds.qid.nunique()),
                s_differ_max_abs_s=float(np.maximum(ds.s_n.abs(), ds.s_b.abs()).max()) if len(ds) else 0.0,
                s_differ_all_below_1e12=bool(((ds.s_n.abs() <= 1e-12) & (ds.s_b.abs() <= 1e-12)).all()))


def smoke_test(a, state, lib):
    """Deployment path on competition-format rows: spectra_from_competition(test.parquet), candidates from a
    submission csv, queries=None, no train_sid / exclusions. Functional check only (no stored values exist)."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    sub = pd.read_csv(a.smoke_candidates)
    rows = []
    for r in sub.itertuples(index=False):
        rows += [(r.molecule_id, s) for s in str(r.smiles).split(';') if s]
        if len(rows) >= a.smoke_n:
            break
    cands = pd.DataFrame(rows, columns=['qid', 'smiles'])

    def key14(s):
        m = Chem.MolFromSmiles(s)
        return Chem.MolToInchiKey(m)[:14] if m is not None else None
    cands['key'] = [key14(s) for s in cands.smiles]
    test = pd.read_parquet(a.smoke_test_parquet)
    spectra = DS.spectra_from_competition(test[test.molecule_id.isin(set(cands.qid))])
    t1 = time.time()
    out = DS.compute(cands, spectra, None, state, workers=a.workers, library=lib)
    secs = time.time() - t1
    return dict(candidates=int(len(cands)), queries=int(cands.qid.nunique()), spectra=int(len(spectra)),
                seconds=round(secs, 1), s_per_1000_incl_pool_start=round(secs / len(cands) * 1000, 1),
                nan_fraction={c: round(float(out[c].isna().mean()), 4) for c in DS.COLUMNS},
                median={c: float(out[c].median()) for c in DS.COLUMNS},
                note='keys = RDKit InChIKey[:14] without tautomer canonicalisation (smoke only)')


def check_tanimoto(lib, smiles):
    A = lib.arrays()
    fp, ok = DS._fp_chunk(list(smiles))
    n_eq = 0
    for k in range(len(smiles)):
        if not ok[k]:
            continue
        f = fp[k]
        a = DS._tanimoto_window(A['fp'], A['pop'], f, float(np.bitwise_count(f).sum()))
        b = DS._tan_numpy(A['fp'], A['pop'], f)
        n_eq += bool(np.array_equal(a, b))
    return dict(n=int(ok.sum()), identical=int(n_eq))


def state_equal(d1, d2):
    import gzip
    r1 = json.load(open(Path(d1) / 'bt_rates.json')); r2 = json.load(open(Path(d2) / 'bt_rates.json'))
    out = dict(bt_rates=r1 == r2)
    for nm in ('btml_truth', 'btml_decoy'):
        t1 = gzip.open(Path(d1) / f'{nm}.txt.gz', 'rt').read(); t2 = gzip.open(Path(d2) / f'{nm}.txt.gz', 'rt').read()
        out[nm] = t1 == t2
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True, help='scratch directory for caches and fold states')
    ap.add_argument('--state', default=str(STATE))
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--f-sample', type=int, default=600)
    ap.add_argument('--seed', type=int, default=20261203)
    ap.add_argument('--p-queries', type=int, default=0, help='limit P queries (0 = all)')
    ap.add_argument('--skip-f', action='store_true')
    ap.add_argument('--skip-timing', action='store_true')
    ap.add_argument('--skip-smoke', action='store_true')
    ap.add_argument('--smoke-test-parquet', default=str(ROOT / 'data' / 'test.parquet'))
    ap.add_argument('--smoke-candidates', default=str(ROOT / 'submissions' / 'small_group_e7' / 'run_v1' /
                                                      'submission.csv'))
    ap.add_argument('--smoke-n', type=int, default=1000)
    ap.add_argument('--report', default=str(HERE / 'parity_deploy_signals.json'))
    a = ap.parse_args()
    work = Path(a.work); work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    report = dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), versions=DS._versions(),
                  state=a.state)

    q, c, spectra, sig, mi = DS.bench_signal_rows(BENCH)
    qi = q.set_index('qid')
    rows = c.index[sig]
    panel = qi.panel.reindex(c.loc[rows, 'qid']).values
    excl = bench_exclusions(BENCH, q)
    log(f'signal rows {len(rows)}; P rows {int((panel == "P").sum())}')

    lib = DS.prepare_library(BENCH / 'data' / 'work', BENCH / 'data' / 'aux' / 'train_structs.parquet',
                             cache_dir=work / 'k01cache', workers=a.workers, log=log)
    report['library_vs_knn_lib_npz'] = check_library(lib, BENCH, excl)
    log('library check', report['library_vs_knn_lib_npz'])

    state = DS.load_state(a.state)
    report['state_manifest'] = {k: state.manifest[k] for k in ('fitted_on', 'bt', 'btml', 'files', 'versions')}
    tabs, bads = [], []

    # ------------------------------------------------------------------ P panel, deployable state
    p_rows = rows[panel == 'P']
    if a.p_queries:
        keep = pd.unique(c.loc[p_rows, 'qid'])[:a.p_queries]
        p_rows = p_rows[c.loc[p_rows, 'qid'].isin(keep).values]
    cand = c.loc[p_rows, ['qid', 'key', 'smiles', 'formula', 'cmass', 'train_sid']]
    sp = spectra[spectra.qid.isin(set(cand.qid))]
    t1 = time.time()
    new_p, det_p = DS.compute(cand, sp, q[['qid', 'target']], state, workers=a.workers, exclusions=excl, library=lib,
                              log=log, return_detail=True)
    report['p_seconds'] = round(time.time() - t1, 1)
    report['p_knn_detail_vs_bench'] = knn_detail_check(BENCH, c, p_rows, cand, det_p)
    log('P K01 neighbour detail vs bench', report['p_knn_detail_vs_bench'])
    old_p = stored_values(BENCH, c, p_rows)
    for scen in ('S1', 'S2'):
        m = (qi.scenario.reindex(cand.qid).values == scen)
        t, b = compare(new_p[m], old_p[m], c, f'P-{scen}')
        tabs.append(t); bads += b
    t, b = compare(new_p, old_p, c, 'P-all')
    tabs.append(t); bads += b
    log(f'P panel done ({report["p_seconds"]}s)')
    print(t.to_string(index=False), flush=True)

    # ------------------------------------------------------------------ fit determinism + F sample (fold states)
    if not a.skip_f:
        fdir = work / 'fold_states'
        if not all((fdir / f'fold{k}' / 'manifest.json').exists() for k in range(5)) or \
                not (fdir / 'P' / 'manifest.json').exists():
            log('fitting fold states (parity only) ...')
            DS.fit_state(BENCH, fdir / 'P', workers=a.workers, folds=(0, 1, 2, 3, 4), folds_dir=fdir, log=log)
        report['refit_P_equals_deploy_state'] = state_equal(fdir / 'P', a.state)
        log('refit determinism', report['refit_P_equals_deploy_state'])
        rng = np.random.default_rng(a.seed)
        f_rows_all = rows[panel != 'P']
        f_rows = np.sort(rng.choice(f_rows_all, size=min(a.f_sample, len(f_rows_all)), replace=False))
        f_rows = pd.Index(f_rows)
        fold = qi.grp_fold.reindex(c.loc[f_rows, 'qid']).values
        parts = []
        t1 = time.time()
        for k in range(5):
            rk = f_rows[fold == k]
            if len(rk) == 0:
                continue
            ck = c.loc[rk, ['qid', 'key', 'smiles', 'formula', 'cmass', 'train_sid']]
            spk = spectra[spectra.qid.isin(set(ck.qid))]
            parts.append(DS.compute(ck, spk, q[['qid', 'target']], fdir / f'fold{k}', workers=a.workers,
                                    exclusions=excl, library=lib))
        report['f_seconds'] = round(time.time() - t1, 1)
        new_f = pd.concat(parts).loc[f_rows]
        old_f = stored_values(BENCH, c, f_rows)
        t, b = compare(new_f, old_f, c, f'F-sample')
        tabs.append(t); bads += b
        pan_f = qi.panel.reindex(c.loc[f_rows, 'qid']).values
        report['f_sample'] = dict(n=int(len(f_rows)), queries=int(c.loc[f_rows, 'qid'].nunique()),
                                  by_fold={int(k): int((fold == k).sum()) for k in range(5)},
                                  by_panel={str(p): int((pan_f == p).sum()) for p in np.unique(pan_f)},
                                  seed=a.seed)
        log(f'F sample done ({report["f_seconds"]}s)')
        print(t.to_string(index=False), flush=True)

    # ------------------------------------------------------------------ numba vs numpy Tanimoto, timing
    smi_chk = c.loc[p_rows[:: max(1, len(p_rows) // 40)], 'smiles'].tolist()[:40]
    report['tanimoto_numba_vs_numpy'] = check_tanimoto(lib, smi_chk)
    log('tanimoto check', report['tanimoto_numba_vs_numpy'])
    if not a.skip_timing:
        rng = np.random.default_rng(1)
        pq_ = pd.unique(c.loc[rows[panel == 'P'], 'qid'])
        rng.shuffle(pq_)
        pr = rows[panel == 'P']
        chosen, n = [], 0
        for qq in pq_:
            chosen.append(qq); n += int((c.loc[pr, 'qid'] == qq).sum())
            if n >= 1000:
                break
        tr = pr[c.loc[pr, 'qid'].isin(chosen).values]
        ct = c.loc[tr, ['qid', 'key', 'smiles']]          # deployment inputs: no train_sid, no exclusions
        spt = spectra[spectra.qid.isin(set(chosen))]
        qq = q[['qid', 'target']]
        timing = dict(candidates=int(len(ct)), queries=len(chosen))
        DS.compute(ct.iloc[:30], spt, qq, state, workers=1, library=lib)   # warm-up (numba load)
        for nm, cols in (('all', None), ('knn_only', list(DS.KNN_COLS)),
                         ('no_knn', [x for x in DS.COLUMNS if x not in DS.KNN_COLS])):
            t1 = time.time()
            DS.compute(ct, spt, qq, state, workers=1, library=lib, columns=cols)
            timing[f'{nm}_1proc_s_per_1000'] = round((time.time() - t1) / len(ct) * 1000, 1)
        one = ct[ct.qid == ct.qid.iloc[0]].iloc[:5]
        t1 = time.time()
        DS.compute(one, spt, qq, state, workers=a.workers, library=lib)
        timing[f'pool_start_{a.workers}workers_s'] = round(time.time() - t1, 1)   # ~ fixed cost of one call
        t1 = time.time()
        r6 = DS.compute(ct, spt, qq, state, workers=a.workers, library=lib)
        timing[f'all_{a.workers}workers_s_per_1000_incl_pool_start'] = round((time.time() - t1) / len(ct) * 1000, 1)
        if 'p_seconds' in report and not a.p_queries:
            timing[f'P_panel_{a.workers}workers_s_per_1000'] = round(report['p_seconds'] / len(p_rows) * 1000, 2)
        a1 = DS.compute(ct, spt, qq, state, workers=1, library=lib).to_numpy()
        timing['identical_1proc_vs_workers'] = bool(np.array_equal(np.nan_to_num(a1, nan=-9e9),
                                                                   np.nan_to_num(r6.to_numpy(), nan=-9e9)))
        # derived train_sid (deployment) vs bench train_sid: K01 values must not change
        cb = c.loc[tr, ['qid', 'key', 'smiles', 'train_sid']]
        rb = DS.compute(cb, spt, qq, state, workers=a.workers, library=lib, columns=list(DS.KNN_COLS))
        timing['train_sid_derived_equals_given'] = bool(np.array_equal(
            np.nan_to_num(rb.to_numpy(), nan=-9e9), np.nan_to_num(r6[list(DS.KNN_COLS)].to_numpy(), nan=-9e9)))
        # queries=None (targets from the spectra, the deployment default) vs the bench targets
        rn = DS.compute(ct, spt, None, state, workers=a.workers, library=lib, columns=list(DS.KNN_COLS))
        timing['queries_none_equals_bench_targets'] = bool(np.array_equal(
            np.nan_to_num(rn.to_numpy(), nan=-9e9), np.nan_to_num(r6[list(DS.KNN_COLS)].to_numpy(), nan=-9e9)))
        report['timing'] = timing
        log('timing', timing)

    # ------------------------------------------------------------------ deployment smoke test on competition rows
    if not a.skip_smoke and Path(a.smoke_test_parquet).exists() and Path(a.smoke_candidates).exists():
        report['smoke'] = smoke_test(a, state, lib)
        log('smoke', report['smoke'])

    T = pd.concat(tabs, ignore_index=True)
    report['parity'] = T.to_dict('records')
    report['mismatch_examples'] = bads[:200]
    report['seconds'] = round(time.time() - t0, 1)
    json.dump(report, open(a.report, 'w'), indent=1, default=float)
    pd.set_option('display.width', 250)
    print(T.to_string(index=False))
    if bads:
        print(pd.DataFrame(bads).head(40).to_string(index=False))
    log(f'report -> {a.report} ({report["seconds"]}s)')


if __name__ == '__main__':
    main()
