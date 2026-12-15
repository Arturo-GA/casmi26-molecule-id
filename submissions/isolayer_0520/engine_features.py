"""Engine 1 features for the candidates of the test molecules (isolayer_0520, 3-dic-2026).

Recomputes, for each test molecule, the 80 per-candidate features of the public casmi engine
(ahmedberatozer/casmi26-v3-models code, unchanged) exactly as the sigbench_20261202 builder did:
  * Library(work) over the whole competition train spectrum cache (casmi.build.build_spec_cache), Pool(work) from
    ahmedberatozer/casmi26-v2-pool, EngineCfg(generate=False);
  * FPNet = mean of the five fold-safe models of dmitriigluzdov/casmi26-fold-safe-fpnet (the bench's P-panel bank),
    run in float32 (no autocast) so that GPU and CPU give the bench's numbers up to float rounding;
  * query spectra = the molecule's test spectra with a test adduct (at most 16), each cleaned with casmi
    clean_peaks(floor 0.001, top 512, drop > precursor + 2 Da) and stored as float32 like the train cache;
    mode +1 / -1, adduct string, precursor m/z, mean collision energy and its count; target = median neutral mass;
  * no library exclusion (the test molecule's identity is unknown).
Output parquet: one row per (molecule, engine candidate) with mid, pid, key, formula, smiles, cmass, train_sid and the
engine features. Molecules are processed in the given order until the deadline (epoch seconds); a failing molecule is
logged and skipped. A JSON receipt is written next to the output.

Usage: python -B engine_features.py --test test.parquet --train train.parquet --out feats.parquet [--mids mids.txt] [--work DIR]
                                    [--reuse-work /kaggle/working/work] [--deadline EPOCH] [--device cpu|cuda]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

MAX_Q = 16
POOL_FILES = ['pool_meta.parquet', 'pool_fp.npy', 'fp_bits.npy', 'pool_frag_off.npy', 'pool_frag_mass.npy',
              'train_fp_sel.npy', 'train_structs.parquet']
SPEC_FILES = ['spec_meta.parquet', 'spec_off.npy', 'spec_mz.npy', 'spec_it.npy']


def log(*a):
    print('[ISOLAYER-ENGINE]', time.strftime('%H:%M:%S'), *a, flush=True)


def find(pattern, inp='/kaggle/input'):
    """Shortest path matching /kaggle/input/**/pattern (same rule as the 0.520 notebook's UNIQ stage)."""
    hits = sorted((p for p in glob.glob(str(inp) + '/**/' + pattern, recursive=True)
                   if 'sample_submission' not in Path(p).parts), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return Path(hits[0])


def locate_inputs(inp='/kaggle/input'):
    code = find('casmi26-v3-models/**/casmi/engine.py', inp).parent.parent
    pool = find('casmi26-v2-pool/pool_meta.parquet', inp).parent
    fs = find('fpnet_fold0.pt', inp).parent
    for k in range(5):
        assert (fs / f'fpnet_fold{k}.pt').is_file(), f'fold-safe model missing: {k}'
    return dict(code=str(code), pool=str(pool), fs=str(fs))


def query_spectra(rows: pd.DataFrame, clean_peaks, test_adducts):
    """Test rows of one molecule -> engine spectrum dicts (bench builder format)."""
    out = []
    for r in rows.itertuples(index=False):
        ad = str(r.adduct)
        if ad not in test_adducts:
            continue
        mz = np.asarray(r.ms2_mzs, np.float64)
        it = np.asarray(r.ms2_normalized_intensities, np.float64)
        prec = float(r.precursor_mz)
        m2, i2 = clean_peaks(mz, it, prec, 0.001, 512, 2.0)          # float32, like the train cache
        ce = r.collision_energy_ev
        ce = [] if ce is None else [float(x) for x in ce if x is not None and np.isfinite(float(x))]
        out.append(dict(mz=np.asarray(m2, np.float32).astype(np.float64), it=np.asarray(i2, np.float32).astype(np.float64),
                        mode=1 if str(r.ionization_mode) == 'positive' else -1, adduct=ad, prec=prec,
                        ce=float(np.mean(ce)) if ce else float('nan'), ce_n=len(ce),
                        instr_type=getattr(r, 'instrument_type', None)))
        if len(out) >= MAX_Q:
            break
    return out


def prepare_work(work: Path, reuse: Path | None, pool_dir: str, train_parquet: str, build_spec_cache):
    work.mkdir(parents=True, exist_ok=True)
    for f in POOL_FILES:
        dst = work / f
        if not dst.exists():
            src = reuse / f if reuse is not None and (reuse / f).exists() else Path(pool_dir) / f
            assert src.exists(), f'pool file missing: {f}'
            os.symlink(src, dst)
    if reuse is not None and all((reuse / f).is_file() for f in SPEC_FILES):
        for f in SPEC_FILES:
            dst = work / f
            if not dst.exists():
                os.symlink(reuse / f, dst)
        return 'reused ' + str(reuse)
    if not (work / 'spec_meta.parquet').exists():
        build_spec_cache(train_parquet, str(work))
        return 'built'
    return 'present'


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', required=True)
    ap.add_argument('--train', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--mids', default=None)
    ap.add_argument('--work', default='/kaggle/working/isolayer_work')
    ap.add_argument('--reuse-work', default='/kaggle/working/work')
    ap.add_argument('--deadline', type=float, default=float('inf'))
    ap.add_argument('--device', default='auto')
    a = ap.parse_args(argv)
    t0 = time.time()
    rec = dict(started=time.time(), molecules_done=0, molecules_failed=0, molecules_skipped_time=0, errors=[])
    inputs = locate_inputs()
    code_dir, pool_dir, fs, train = inputs['code'], inputs['pool'], inputs['fs'], a.train
    log('code', code_dir, 'pool', pool_dir, 'fold-safe', fs, 'train', train)
    sys.path.insert(0, code_dir)
    import torch
    from casmi import chem, fpnet
    from casmi.build import build_spec_cache
    from casmi.library import Library
    from casmi.pool import Pool
    from casmi.engine import Engine, EngineCfg, FEATURES
    from casmi.spectra import clean_peaks
    reuse = Path(a.reuse_work) if a.reuse_work else None
    how = prepare_work(Path(a.work), reuse, pool_dir, train, build_spec_cache)
    log('work', a.work, how, f'{time.time() - t0:.0f}s')
    dev = a.device
    if dev == 'auto':                     # GPU only when it is free enough; the bench numbers are float32 either way
        dev = 'cpu'
        try:
            if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 2e9:
                dev = 'cuda'
        except Exception:
            dev = 'cpu'

    class Bank32(fpnet.ModelBank):
        """fpnet.ModelBank without autocast: float32 on every device (the bench ran in float32 on CPU)."""
        @torch.no_grad()
        def logits_el(self, items, bs=64):
            if not items:
                return np.zeros((0, self.nbits), np.float32), np.zeros((0, 10), np.float32)
            zo, eo = [], []
            for s in range(0, len(items), bs):
                args = fpnet.collate(items[s:s + bs], self.device)
                outs = [m(*args) for m in self.models]
                zo.append(torch.stack([o[0].float() for o in outs]).mean(0).cpu().numpy())
                eo.append(torch.stack([o[1].float() for o in outs]).mean(0).cpu().numpy())
            return np.concatenate(zo), np.concatenate(eo)

    L = Library(a.work)
    P = Pool(a.work)
    train_fp = np.load(os.path.join(a.work, 'train_fp_sel.npy'))
    fsb = np.load(os.path.join(fs, 'fp_bits.npy'))
    assert np.array_equal(fsb, P.bits), 'fold-safe fp_bits differ from pool fp_bits'
    paths = [os.path.join(fs, f'fpnet_fold{k}.pt') for k in range(5)]
    try:
        bank = Bank32(paths, dev)
    except Exception as e:
        log('FPNet on', dev, 'failed:', type(e).__name__, str(e)[:200], '-> cpu')
        dev = 'cpu'
        bank = Bank32(paths, dev)
    eng = Engine(L, P, train_fp, EngineCfg(generate=False), bank=bank)
    log('engine ready on', dev, f'{time.time() - t0:.0f}s; features', len(FEATURES))
    te = pd.read_parquet(a.test)
    mids = list(dict.fromkeys(te.molecule_id.astype(str)))
    if a.mids:
        want = [m.strip() for m in Path(a.mids).read_text().split() if m.strip()]
        mids = [m for m in want if m in set(mids)]
    by_mid = {str(k): g for k, g in te.groupby(te.molecule_id.astype(str), sort=False)}
    parts, times = [], []
    for i, mid in enumerate(mids):
        if time.time() > a.deadline:
            rec['molecules_skipped_time'] = len(mids) - i
            log('deadline reached; skipped', len(mids) - i, 'molecules')
            break
        try:
            t1 = time.time()
            spectra = query_spectra(by_mid[mid], clean_peaks, set(chem.TEST_ADDUCTS))
            if not spectra:
                raise ValueError('no spectrum with a test adduct')
            nm = chem.neutral_mass(np.array([s['prec'] for s in spectra]), np.array([s['adduct'] for s in spectra]))
            target = float(np.nanmedian(nm))
            # the engine gets exactly the bench builder's keys (instr_type is only for the signal spectra)
            sp_eng = [{k: v for k, v in s.items() if k != 'instr_type'} for s in spectra]
            try:
                C, X, info = eng.run(sp_eng, target)
            except Exception as e:                       # a CUDA failure moves the FPNet to the CPU once
                if dev != 'cuda' or 'cuda' not in (type(e).__name__ + str(e)).lower():
                    raise
                log('CUDA error on', mid, '-> FPNet on cpu:', str(e)[:200])
                dev = 'cpu'
                bank = Bank32(paths, dev)
                eng.bank = bank
                C, X, info = eng.run(sp_eng, target)
            df = pd.DataFrame(np.asarray(X, np.float64), columns=FEATURES)
            df.insert(0, 'mid', mid)
            df.insert(1, 'pid', np.asarray(C.pid, np.int64))
            df.insert(2, 'key', C.key)
            df.insert(3, 'formula', C.formula)
            df.insert(4, 'smiles', C.smiles)
            df.insert(5, 'cmass', np.asarray(C.mass, np.float64))
            df.insert(6, 'train_sid', np.asarray(C.train_sid, np.int64))
            df.insert(7, 'target', target)
            parts.append(df)
            times.append(time.time() - t1)
            rec['molecules_done'] += 1
        except Exception as e:  # keep going: the layer leaves this molecule unchanged
            rec['molecules_failed'] += 1
            rec['errors'].append(f'{mid}: {type(e).__name__}: {e}')
            if rec['molecules_failed'] <= 3:
                traceback.print_exc()
        if (i + 1) % 25 == 0:
            log(f'{i + 1}/{len(mids)} molecules, {np.mean(times) if times else float("nan"):.2f}s each')
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=['mid', 'pid', 'key'])
    tmp = a.out + '.tmp'
    out.to_parquet(tmp, index=False)
    os.replace(tmp, a.out)
    rec.update(seconds=time.time() - t0, rows=int(len(out)), mean_s_per_molecule=float(np.mean(times)) if times else None,
               device=dev, work=how, features=list(FEATURES), errors=rec['errors'][:50])
    Path(a.out + '.json').write_text(json.dumps(rec, indent=1), encoding='utf-8')
    log('done', json.dumps({k: rec[k] for k in ('molecules_done', 'molecules_failed', 'molecules_skipped_time',
                                                    'rows', 'seconds')}))


if __name__ == '__main__':
    main()
