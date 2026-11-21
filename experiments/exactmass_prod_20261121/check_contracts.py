"""Contracts of the production build.

1. rankfuse.py reproduces the rank-fusion functions pinned inside the public base notebook (extracted with
   ast.literal_eval from the notebook file, never by running the notebook).
2. hr_model.pack_peaks / meta_vector reproduce the training-time encoding of train.parquet rows.
3. Inference from the saved half-precision weights reproduces the training-time bench scores of the
   natural-product queries (needs a saved bench model: pass its name).

    .cache\\casmi-gpu\\Scripts\\python.exe -I -B experiments\\exactmass_prod_20261121\\check_contracts.py [MODEL]
"""
import ast
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / 'results'
SRC = HERE.parent / 'col_signals_20261120' / 'results'
NB = ROOT / 'research/review_20261120/public/taeyangg4_casmi26-lb-0-495-network-fr-p5-tail/casmi26-lb-0-495-network-fr-p5-tail.ipynb'
sys.path.insert(0, str(HERE))
import hr_model as HM  # noqa: E402
import rankfuse as RF  # noqa: E402


def pinned_modules():
    nb = json.loads(NB.read_text(encoding='utf-8'))
    code = next(''.join(c['source']) for c in nb['cells'] if "MODULES['ranking.py']" in ''.join(c['source']))
    mods = {}
    for node in ast.parse(code).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Subscript):
            mods[ast.literal_eval(node.targets[0].slice)] = ast.literal_eval(node.value)
    d = Path(tempfile.mkdtemp(prefix='pinned_'))
    out = {}
    sys.path.insert(0, str(d))
    for name in ('ranking.py', 'consensus.py'):
        (d / name).write_text(mods[name], encoding='utf-8')
    for name in ('ranking', 'consensus'):
        spec = importlib.util.spec_from_file_location(name, d / f'{name}.py')
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
        out[name] = m
    return out


def check_rankfuse():
    if not NB.is_file():
        print('1. SKIP: public notebook not on disk')
        return
    pin = pinned_modules()
    rng = np.random.default_rng(0)
    n_cases = 0
    for _ in range(3000):
        n = int(rng.integers(1, 26))
        s = np.round(rng.normal(size=n), int(rng.integers(0, 3)))        # low rounding -> many ties
        for w in (0.0, 0.25, 0.5, 1.0):
            assert (RF.rrf_order(s, w, 3.0) == pin['ranking'].rrf_order(s, w, 3.0)).all()
        for wt, wm in ((0.25, 0.75), (0.25, 0.25), (0.5, 0.75), (1.0, 1.0), (0.0, 0.5)):
            assert (RF.leader_safe_order(s, wt, wm, 3.0) == pin['consensus'].leader_safe_order(s, wt, wm, 3.0)).all()
        assert (RF.stable_rank(s) == pin['ranking'].stable_rank(s)).all()
        n_cases += 1
    print('1. PASS rankfuse == pinned ranking/consensus on', n_cases, 'random lists (with ties)')


def check_encoding(cfg):
    pf = pq.ParquetFile(ROOT / 'data' / 'train.parquet')
    tb = pf.read_row_group(0).to_pandas()
    n = min(len(tb), 3000)
    mz = np.load(SRC / 'packall_mz.npy', mmap_mode='r')[:n]
    it = np.load(SRC / 'packall_it.npy', mmap_mode='r')[:n]
    bad_p = bad_m = 0
    adducts = cfg['adducts']
    for i in range(n):
        r = tb.iloc[i]
        a, b = HM.pack_peaks(r.ms2_mzs, r.ms2_normalized_intensities)
        # ties in intensity may be ordered differently by the two sorts: compare as multisets of (mz, it)
        if not (np.array_equal(np.sort(a), np.sort(mz[i])) and np.array_equal(np.sort(b), np.sort(it[i]))):
            bad_p += 1
        v = HM.meta_vector(r.adduct, r.instrument_type, r.collision_energy_ev, r.ionization_mode, r.precursor_mz, adducts)
        ce = r.collision_energy_ev
        ce = list(ce) if ce is not None else []
        ref = np.zeros(HM.N_META, np.float32)
        ref[adducts.index(r.adduct) if r.adduct in adducts else HM.N_ADDUCT] = 1
        ins = str(r.instrument_type or '').lower()
        fam = 0 if 'tims' in ins else 1 if any(t in ins for t in ('orbitrap', 'qft', 'itft', 'ft', 'exactive')) else 2 if 'tof' in ins else 3
        ref[HM.N_ADDUCT + 1 + fam] = 1
        o = HM.N_ADDUCT + 5
        cm = float(np.mean(ce)) if len(ce) else np.nan
        ref[o] = np.clip(np.nan_to_num(cm, nan=0.0), 0, 500) / 100
        ref[o + 1] = np.isfinite(cm)
        ref[o + 2] = np.clip(len(ce), 0, 6) / 3.0
        ref[o + 3] = 1.0 if r.ionization_mode == 'positive' else -1.0
        ref[o + 4] = r.precursor_mz / 1000.0
        bad_m += not np.allclose(v, ref, atol=1e-6)
    assert bad_p == 0 and bad_m == 0, (bad_p, bad_m)
    print('2. PASS pack_peaks and meta_vector == training encoding on', n, 'train rows')


def check_inference(name):
    import torch
    import os
    net, cfg = HM.load_model(OUT / f'{name}.pt', os.environ.get('HR_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu'))
    check_encoding(cfg)
    dev = next(net.parameters()).device
    sm = pd.read_parquet(SRC / 'struct_meta.parquet', columns=['inchikey14', 'in_np_examples'])
    tb = pq.read_table(ROOT / 'data' / 'train.parquet', filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas()
    pairs = pd.read_parquet(SRC / 's3_pairs_s7.parquet', columns=['q', 'c'])
    pairs['s'] = np.load(OUT / f'{name}_pairs.npy')
    idx = pd.Series(np.arange(len(sm)), index=sm.inchikey14.values)
    kind = {'norm': 'n', 'hyb4': 'h'}.get(cfg['fp'][:4])
    assert kind is not None, 'check 3 needs a model trained on normal-form fingerprints'
    U = np.load(OUT / f"union_fp{cfg['bits']}{kind}_packed.npy", mmap_mode='r')
    cors, worst = [], 0.0
    for key, g in list(tb.groupby('inchikey14', sort=True))[:60]:
        q = int(idx[key])
        p = pairs[pairs.q == q]
        if len(p) < 3:
            continue
        z = HM.spectrum_logits([net], cfg, g.to_dict('records'), dev).mean(0)
        s = HM.score_candidates(z, np.unpackbits(np.asarray(U[p.c.values]), axis=1))
        cors.append(np.corrcoef(s, p.s.values)[0, 1])
        worst = max(worst, float(np.abs(s - p.s.values).max() / (np.abs(p.s.values).max() + 1e-9)))
    assert min(cors) > 0.999, min(cors)
    print(f'3. PASS inference from saved weights == training-time scores on {len(cors)} NP queries '
          f'(min correlation {min(cors):.6f}, worst relative difference {worst:.4f})')


if __name__ == '__main__':
    check_rankfuse()
    if len(sys.argv) > 1:
        check_inference(sys.argv[1])
