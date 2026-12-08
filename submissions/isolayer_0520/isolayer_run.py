"""Runner of the protected isomer layer over the final lists of the public 0.520 notebook (isolayer_0520, 3-dic-2026).

Executed in its own process by the notebook cell (isolayer_cell.py) after the ICE+GL fusion. Steps:
  1. molecules whose final top 25 hold >= 2 candidates with the same formula (others are left untouched);
  2. Engine 1 features of those molecules (engine_features.py: same engine, models and spectrum cleaning as the
     sigbench_20261202 builder; stops starting molecules at --deadline);
  3. final candidates matched to engine candidates by the metric key (casmi chem.score_key == pool key);
  4. signals of the matched group members (deploy_signals: fr_pub, NP-likeness, BT, BTML, FR, K01);
  5. IR2L score (mean of the seed models in model/); unmatched members get no score (z 0 in the layer);
  6. isolayer.layer_one per molecule (protected library leader, fused z(1/rank) + 2 z(IR2L));
  7. validation (every list a permutation of the base list, separator kept) and atomic write of --out.
Nothing is written to --out unless every step succeeded; the audit JSON is always written.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def log(*a):
    print('[ISOLAYER]', time.strftime('%H:%M:%S'), *a, flush=True)


def signal_spectra(test, mids, EF, clean_peaks, test_adducts, instr_family):
    """Bench spectra.parquet format for the signal modules (one row per kept test spectrum)."""
    rows, n = [], 0
    by = {str(k): g for k, g in test.groupby(test.molecule_id.astype(str), sort=False)}
    for mid in mids:
        for s in EF.query_spectra(by[mid], clean_peaks, test_adducts):
            n -= 1
            rows.append(dict(qid=mid, row=n, lib=-1, instr=int(instr_family(s.get('instr_type'))), adduct=s['adduct'],
                             mode=int(s['mode']), prec=float(s['prec']), ce=float(s['ce']), ce_n=int(s['ce_n']),
                             mz=np.asarray(s['mz'], np.float32).tolist(), it=np.asarray(s['it'], np.float32).tolist()))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--sub', required=True)
    ap.add_argument('--test', required=True)
    ap.add_argument('--train', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--audit', required=True)
    ap.add_argument('--assets', default=str(HERE.parent))
    ap.add_argument('--work', default='/kaggle/working/isolayer_work')
    ap.add_argument('--reuse-work', default='/kaggle/working/work')
    ap.add_argument('--deadline', type=float, default=float('inf'))
    ap.add_argument('--processed-from', default='')
    ap.add_argument('--max-mols', type=int, default=0)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--features-from', default='', help='local tests only: precomputed engine features parquet')
    ap.add_argument('--dump', default='', help='optional parquet with the group members, their signals and IR2L')
    a = ap.parse_args(argv)
    # numba caches compiled kernels next to the module unless told otherwise; the dataset folder is read-only on
    # Kaggle and must stay clean locally, so every numba cache goes to the work dir (set before numba is imported)
    os.environ.setdefault('NUMBA_CACHE_DIR', str(Path(a.work) / 'numba_cache'))
    t0 = time.time()
    audit = dict(version='isolayer_0520-1', started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), status='started')
    apath = Path(a.audit)

    def save_audit(**kw):
        audit.update(kw, seconds=round(time.time() - t0, 1))
        apath.write_text(json.dumps(audit, indent=1, default=str), encoding='utf-8')

    try:
        assets = Path(a.assets)
        sys.path.insert(0, str(assets / 'code'))
        import isolayer as IL
        import engine_features as EF
        sub = pd.read_csv(a.sub, dtype=str, keep_default_na=False)
        # same parsing as the base's ICE+GL cell: ';' separated (space accepted), separator kept per molecule
        seps = {str(m): (';' if ';' in s else ' ') for m, s in zip(sub.molecule_id, sub.smiles)}
        lists = {str(m): [x for x in re.split('[; ]', s) if x] for m, s in zip(sub.molecule_id, sub.smiles)}
        form = {mid: [IL.formula_of(s) for s in L[:IL.TOPN]] for mid, L in lists.items()}
        need = [mid for mid, fs in form.items() if (pd.Series([f for f in fs if f], dtype=object).value_counts() >= 2).any()]
        if a.processed_from and Path(a.processed_from).is_file():
            ev = pd.read_parquet(a.processed_from, columns=['molecule_id', 'processed'])
            done = set(ev.loc[ev.processed.astype(bool), 'molecule_id'].astype(str))
            need = [m for m in need if m in done]
        if a.max_mols:
            need = need[:a.max_mols]
        save_audit(molecules=len(lists), molecules_with_groups=len(need))
        log(f'{len(lists)} molecules, {len(need)} with a same-formula group in the top {IL.TOPN}')
        if not need:
            save_audit(status='nothing to do')
            return 0
        # 2. engine features
        wdir = apath.parent
        mids_file = wdir / 'isolayer_mids.txt'
        mids_file.write_text('\n'.join(need), encoding='utf-8')
        feats_path = str(wdir / 'isolayer_engine_features.parquet')
        if a.features_from:
            F = pd.read_parquet(a.features_from)
            F = F[F.mid.astype(str).isin(set(need))]
            erec = dict(molecules_done=int(F.mid.nunique()), rows=int(len(F)), work='precomputed (test)')
        else:
            EF.main(['--test', a.test, '--train', a.train, '--out', feats_path, '--mids', str(mids_file), '--work', a.work,
                     '--reuse-work', a.reuse_work, '--deadline', str(a.deadline), '--device', a.device])
            F = pd.read_parquet(feats_path)
            erec = json.loads(Path(feats_path + '.json').read_text(encoding='utf-8'))
        save_audit(engine={k: erec.get(k) for k in ('molecules_done', 'molecules_failed', 'molecules_skipped_time',
                                                   'rows', 'seconds', 'mean_s_per_molecule', 'device', 'work')})
        if not len(F):
            save_audit(status='no engine features')
            return 0
        from casmi import chem
        from casmi.build import instr_family
        from casmi.spectra import clean_peaks
        # 3. group members and their engine rows
        rows = []
        for mid in need:
            fs = form[mid]
            cnt = pd.Series([f for f in fs if f], dtype=object).value_counts()
            for i, s in enumerate(lists[mid][:IL.TOPN]):
                if fs[i] and cnt.get(fs[i], 0) >= 2:
                    rows.append((mid, i, s, fs[i], chem.score_key(s)))
        G = pd.DataFrame(rows, columns=['mid', 'i', 'smiles_final', 'formula_final', 'key'])
        Fm = F.drop_duplicates(['mid', 'key'])
        J = G.merge(Fm, on=['mid', 'key'], how='left', suffixes=('', '_eng'))
        matched = J.pid.notna().values
        save_audit(group_members=int(len(J)), matched=int(matched.sum()),
                   formula_agree=float((J.loc[matched, 'formula'] == J.loc[matched, 'formula_final']).mean())
                   if matched.any() else None)
        log(f'group members {len(J)}, matched to engine rows {int(matched.sum())}')
        J['ir'] = np.nan
        if matched.any():
            # 4. signals
            import deploy_signals as DS
            te = pd.read_parquet(a.test)
            Jm = J.loc[matched]
            cands = pd.DataFrame({'qid': Jm.mid.values, 'key': Jm.key.values, 'smiles': Jm.smiles.values,
                                  'formula': Jm.formula.values, 'cmass': Jm.cmass.values.astype(np.float64),
                                  'train_sid': Jm.train_sid.values.astype(np.int64)}, index=Jm.index)
            qmids = list(dict.fromkeys(cands.qid))
            spectra = signal_spectra(te, qmids, EF, clean_peaks, set(chem.TEST_ADDUCTS), instr_family)
            queries = Jm.groupby('mid').target.first().rename_axis('qid').reset_index()
            t1 = time.time()
            state = DS.load_state(assets / 'state')
            S = DS.compute(cands, spectra, queries, state, library_dir=a.work,
                           structs_parquet=os.path.join(a.work, 'train_structs.parquet'), workers=a.workers)
            S = S.reindex(cands.index)
            save_audit(signals=dict(seconds=round(time.time() - t1, 1),
                                    finite={c: int(np.isfinite(S[c].to_numpy(np.float64)).sum()) for c in S.columns}))
            log(f'signals for {len(cands)} candidates ({time.time() - t1:.0f}s)')
            # 5. IR2L
            boosters, spec = IL.load_models(assets / 'model')
            X = pd.concat([Jm[spec['engine_features']].astype(np.float64), S[spec['extra_features'] + spec['bundle']]], axis=1)
            J.loc[matched, 'ir'] = IL.ir2l_scores(X, boosters, spec)
            if a.dump:
                keep = ['mid', 'i', 'key', 'pid', 'formula_final', 'lib_max', 'ir']
                J[keep].join(S).to_parquet(a.dump, index=False)
        # 6. layer
        ir_of = {(m, int(i)): v for m, i, v in zip(J.mid, J.i, J.ir)}
        lm_of = {(m, int(i)): v for m, i, v in zip(J.mid, J.i, J.lib_max if 'lib_max' in J else np.full(len(J), np.nan))}
        new_lists, tot = {}, dict(groups=0, protected=0, resorted=0, moved=0, with_ir=0, unscored_kept=0, top1_changed=0,
                                  molecules_changed=0)
        for mid in need:
            L = lists[mid]
            fs = form[mid] + [None] * (len(L) - len(form[mid]))
            ir = [ir_of.get((mid, i), np.nan) for i in range(len(L))]
            lm = [lm_of.get((mid, i), np.nan) for i in range(len(L))]
            order, rep = IL.layer_one(fs, ir, lm)
            new = [L[k] for k in order]
            for k in ('groups', 'protected', 'resorted', 'moved', 'with_ir', 'unscored_kept'):
                tot[k] += rep[k]
            tot['top1_changed'] += int(new[0] != L[0])
            tot['molecules_changed'] += int(new != L)
            new_lists[mid] = new
        # 7. validate and write
        out = sub.copy()
        out['smiles'] = [seps[str(m)].join(new_lists[str(m)]) if str(m) in new_lists else s
                         for m, s in zip(sub.molecule_id, sub.smiles)]
        for m, s0, s1 in zip(sub.molecule_id, sub.smiles, out.smiles):
            a0 = [x for x in re.split('[; ]', s0) if x]
            a1 = [x for x in re.split('[; ]', s1) if x]
            assert sorted(a0) == sorted(a1) and len(a1) == len(a0), f'validation failed {m}'   # a permutation only
        assert list(out.molecule_id) == list(sub.molecule_id) and out.smiles.notna().all()
        tmp = a.out + '.tmp'
        out.to_csv(tmp, index=False)
        os.replace(tmp, a.out)
        save_audit(status='ok', layer=tot)
        log('done', json.dumps(tot))
        return 0
    except Exception as e:
        save_audit(status='error', error=f'{type(e).__name__}: {e}', trace=traceback.format_exc()[-3000:])
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
