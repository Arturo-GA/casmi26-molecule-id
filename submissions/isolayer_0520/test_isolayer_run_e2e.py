"""Local end-to-end check of isolayer_run.py on bench queries (isolayer_0520, 3-dic-2026).

Engine 1 cannot run on this laptop (no torch), so its features come from the bench table (--features-from). Everything
else is the deployed path: submission parsing, groups by RDKit formula, metric-key matching, test.parquet -> signal
spectra, deploy_signals.compute (state datasets/casmi26-isolayer/state, library = bench spectrum cache + train
structures, NO exclusions), IR2L with the deployed models, layer_one, validation and atomic write.
Inputs fabricated from the bench (experiments/sigbench_20261202/data/bench): a competition-format test.parquet with the
queries' cleaned spectra (clean_peaks is idempotent, so the runner re-derives the same peaks), a submission.csv whose
lists are the base-A top 25 (plus molecules without any same-formula group), and the engine features of every
candidate. Checks:
  * exit code 0, audit status ok, every list a permutation of the base list, separator kept, molecules without a
    group unchanged;
  * P-panel queries: the signals without corpus exclusions (fr_pub, np_likeness, bt_llr, bt_nb, btml_nb, fr_llr,
    fr_prec1) equal the bench's stored values (the bench applied the same F-fitted state to P); K01 columns differ by
    design (the bench excluded the query's own identity group) and are only summarised.
Run: .venv\\Scripts\\python.exe -B submissions\\isolayer_0520\\test_isolayer_run_e2e.py [n_p n_f1]
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / 'experiments' / 'sigbench_20261202'
CODE = EXP / 'data' / 'code'
sys.path.insert(0, str(EXP))
os.environ.setdefault('V3CODE', str(CODE))
import bench as B  # noqa: E402
from run_iso_layer import positions  # noqa: E402

ASSETS = ROOT / 'datasets' / 'casmi26-isolayer'
FAMILY_NAME = {0: 'timsTOF', 1: 'Orbitrap', 2: 'qTOF', 3: 'Ion Trap', 4: 'QqQ', 5: None}
EXACT = ['fr_pub', 'np_likeness', 'bt_llr', 'bt_nb', 'btml_nb', 'fr_llr', 'fr_prec1']
K01 = ['kn_w4', 'kn_max', 'kx_xiso']


def bench_signal(c, name):
    """Bench value of one signal column for every c row (NaN where the bench did not compute it)."""
    import pyarrow.parquet as pq
    sig = EXP / 'data' / 'signals'
    if name == 'np_likeness':                       # stored by pool id (np_rdkit.py), as train_ir2l.py reads it
        pm = pd.read_parquet(sig / 'np_rdkit.parquet').drop_duplicates('pid').set_index('pid').np_rdkit
        return c.pid.map(pm).to_numpy(np.float64), 'np_rdkit.parquet'
    for f in sorted(sig.glob('*.parquet')):
        if 'bug' in f.name:
            continue
        if name in pq.read_schema(f).names:
            s = pd.read_parquet(f, columns=[name])[name]
            return s.reindex(c.index).to_numpy(np.float64), f.name
    return np.full(len(c), np.nan), None


def main():
    n_p = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    n_f1 = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    sys.path.insert(0, str(CODE))
    from casmi.build import instr_family
    for fam, name in FAMILY_NAME.items():
        assert instr_family(name) == fam, (fam, name)
    q, c, feats = B.load()
    qid = c.qid.values
    bs = np.load(Path(B.CACHE) / 'base.npy')
    pos = positions(qid, bs)
    tf = c[c.is_truth].groupby('qid').formula.first()
    grp = c.formula.values == tf.reindex(c.qid).values
    top = c.assign(pos=pos)[pos <= 25].sort_values(['qid', 'pos'])
    ngrp = pd.Series(grp[pos <= 25]).groupby(top.qid.values).sum()
    nform = top.groupby('qid').formula.agg(lambda s: s.value_counts().max())
    qi = q.set_index('qid')
    rng = np.random.default_rng(20261203)
    pick = []
    for panel, k in (('P', n_p), ('F1', n_f1)):
        cand = [x for x in ngrp.index[ngrp.values >= 2] if qi.panel[x] == panel and qi.scenario[x] == 'S2']
        pick += list(rng.choice(cand, size=min(k, len(cand)), replace=False))
    nogroup = [x for x in nform.index[nform.values < 2] if qi.scenario[x] == 'S2'][:3]
    mids = [int(x) for x in pick] + [int(x) for x in nogroup]
    print(f'{len(pick)} queries with a truth-formula group, {len(nogroup)} without any group', flush=True)
    tmp = Path(tempfile.mkdtemp(prefix='isolayer_e2e_'))
    try:
        # test.parquet in competition format
        sp = pd.read_parquet(EXP / 'data' / 'bench' / 'spectra.parquet')
        sp = sp[sp.qid.isin(mids)]
        rows = []
        for r in sp.itertuples(index=False):
            rows.append(dict(molecule_id=str(r.qid), spectrum_id=f'{r.qid}_{r.row}',
                             ms2_mzs=np.asarray(r.mz, np.float64), ms2_normalized_intensities=np.asarray(r.it, np.float64),
                             adduct=r.adduct, ionization_mode='positive' if r.mode == 1 else 'negative',
                             instrument_type=FAMILY_NAME[int(r.instr)], precursor_mz=float(r.prec),
                             collision_energy_ev=[float(r.ce)] * int(r.ce_n) if r.ce_n and np.isfinite(r.ce) else None))
        te = pd.DataFrame(rows)
        te.to_parquet(tmp / 'test.parquet', index=False)
        # submission: base-A top 25 (smiles of the bench pool)
        sub = top[top.qid.isin(mids)].groupby('qid', sort=False).smiles.agg(lambda s: ';'.join(s))
        subdf = pd.DataFrame({'molecule_id': [str(m) for m in mids], 'smiles': [sub[m] for m in mids]})
        subdf.to_csv(tmp / 'submission.csv', index=False)
        # engine features of every candidate of these queries
        spec = json.loads((ASSETS / 'model' / 'feature_spec.json').read_text(encoding='utf-8'))
        F = c[c.qid.isin(mids)][['qid', 'pid', 'key', 'formula', 'smiles', 'cmass', 'train_sid'] +
                                [f for f in spec['engine_features'] if f not in ('pid', 'key', 'formula', 'smiles')]].copy()
        F.insert(0, 'mid', F.pop('qid').astype(str))
        F['target'] = qi.target.reindex(F.mid.astype(int)).values
        # out-of-pool members (Enmienda 19): drop the engine rows of ~30 % of the listed candidates of the group
        # queries; the runner cannot score them and they must keep their slot
        listed = top[top.qid.isin(pick)][['qid', 'key', 'smiles']]
        drop = listed.sample(frac=0.3, random_state=7)
        dropped = {(str(r.qid), r.smiles) for r in drop.itertuples(index=False)}
        F = F[~pd.MultiIndex.from_arrays([F.mid, F.key]).isin(pd.MultiIndex.from_arrays([drop.qid.astype(str), drop.key]))]
        F.to_parquet(tmp / 'feats.parquet', index=False)
        print(f'engine rows dropped for {len(dropped)} listed candidates (simulated out-of-pool members)', flush=True)
        # library work dir: hard links to the bench spectrum cache + train structures
        work = tmp / 'work'
        work.mkdir()
        for f in ['spec_meta.parquet', 'spec_off.npy', 'spec_mz.npy', 'spec_it.npy']:
            os.link(EXP / 'data' / 'work' / f, work / f)
        os.link(EXP / 'data' / 'aux' / 'train_structs.parquet', work / 'train_structs.parquet')
        cmd = [sys.executable, '-B', str(ASSETS / 'code' / 'isolayer_run.py'), '--sub', str(tmp / 'submission.csv'),
               '--test', str(tmp / 'test.parquet'), '--train', 'unused', '--out', str(tmp / 'out.csv'),
               '--audit', str(tmp / 'audit.json'), '--assets', str(ASSETS), '--work', str(work), '--reuse-work', '',
               '--features-from', str(tmp / 'feats.parquet'), '--workers', '4', '--dump', str(tmp / 'dump.parquet')]
        env = dict(os.environ, PYTHONPATH=str(CODE), PYTHONIOENCODING='utf-8')
        r = subprocess.run(cmd, env=env, cwd=str(tmp))
        audit = json.loads((tmp / 'audit.json').read_text(encoding='utf-8'))
        print('audit:', json.dumps({k: audit.get(k) for k in ('status', 'molecules_with_groups', 'group_members',
                                                                'matched', 'formula_agree', 'signals', 'layer', 'error',
                                                                'seconds')}, default=str), flush=True)
        assert r.returncode == 0 and audit['status'] == 'ok', (r.returncode, audit.get('error'))
        out = pd.read_csv(tmp / 'out.csv', dtype=str, keep_default_na=False)
        assert out.molecule_id.tolist() == subdf.molecule_id.tolist()
        changed, kept = 0, 0
        for m, s0, s1 in zip(subdf.molecule_id, subdf.smiles, out.smiles):
            a0, a1 = s0.split(';'), s1.split(';')
            assert sorted(a0) == sorted(a1) and len(a0) == len(a1), m
            if int(m) in nogroup:
                assert s0 == s1, f'molecule without a group changed: {m}'
            for i, s in enumerate(a0):
                if (m, s) in dropped:
                    assert a1[i] == s, f'unscored member moved: {m} slot {i}'
                    kept += 1
            changed += int(s0 != s1)
        print(f'lists changed {changed}/{len(pick)}; molecules without a group unchanged; '
              f'{kept} unscored members kept their slot', flush=True)
        assert audit['layer']['unscored_kept'] > 0
        # signal parity on P queries (matched members only)
        D = pd.read_parquet(tmp / 'dump.parquet')
        D = D[D.pid.notna()].copy()
        D['pid'] = D.pid.astype(np.int64)
        D['qid'] = D.mid.astype(int)
        cm = c.reset_index()[['index', 'qid', 'pid']]
        D = D.merge(cm, on=['qid', 'pid'], how='left')
        assert D['index'].notna().all()
        isP = qi.panel.reindex(D.qid).values == 'P'
        ok_all = True
        for col in EXACT + K01:
            ref, src = bench_signal(c, col)
            if src is None:
                print(f'  {col}: no bench column found', flush=True)
                continue
            b = ref[D['index'].astype(int).values]
            v = D[col].to_numpy(np.float64)
            both = isP & np.isfinite(b) & np.isfinite(v)
            nan_mis = int((isP & (np.isfinite(b) != np.isfinite(v))).sum())
            md = float(np.max(np.abs(b[both] - v[both]))) if both.any() else float('nan')
            tag = 'exact' if col in EXACT else 'K01 (bench excluded the query group)'
            print(f'  {col:<12} P rows {int(both.sum()):>4}, finite mismatch {nan_mis}, max |diff| {md:.3g}  [{tag}] ({src})',
                  flush=True)
            if col in EXACT and (nan_mis or not (md <= 1e-9)) and both.any():
                ok_all = False
        assert ok_all, 'non-K01 signals differ from the bench on P queries'
        print('PASS', flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
