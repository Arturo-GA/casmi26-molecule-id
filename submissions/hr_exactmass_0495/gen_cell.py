# ===== Private addition: GEN-INSERT - one de novo structure below the leader, behind a gate =====
# For every molecule with positive-mode spectra: our MIST encoder (public checkpoint coleygroup/MIST `mist_msg_aug`, MIT,
# fine-tuned by us on the timsTOF spectra of the training file) reads the spectra with the formula of the list's leader
# and predicts a Morgan-4096 fingerprint; the public generator FRIGID-base (github.com/coleygroup/FRIGID, checkpoint
# Zenodo 23543494) samples structures for that formula and fingerprint. The best sampled structure with the requested
# formula (highest Tanimoto to the predicted fingerprint) is inserted at rank 2 when that Tanimoto reaches GEN_TAU and
# the structure is not already in the list (identity = first InChIKey block). The leader never changes; the list keeps
# at most 25 entries (the last one drops out). Measured before on 1,312 external molecules with real lists of the 0.505
# stack (experiments/gen_insert_20261123).
# GEN_STRATUM = 'restpos' limits the cell to the lists the virtual natural-product tier of the public 0.509 notebook
# (ishankarnick) leaves alone: no library match >= 0.825, leader not changed by the external-library layer, positive
# spectra only, and a list that tier did not modify. Its author reports from leaderboard probes that in this group the
# answer is at rank 1 or missing; the two layers never touch the same list. In a commit run the stratum is computed and
# reported but every list with two or more candidates is processed, so the plumbing is exercised.
# The generator runs in its own processes (one per GPU) with its own site of Python dependencies, installed offline
# from the wheels of a public dataset; it stops at a deadline and whatever is finished is merged. Any failure leaves
# submission.csv exactly as it was.
import base64 as _gb64
import glob as _gg
import json as _gjson
import os as _gos
import shutil as _gsh
import subprocess as _gsp
import sys as _gsys
import tarfile as _gtar
import tempfile as _gtempfile
import time as _gtime
import zlib as _gz
from pathlib import Path as _GP

GEN_TAU, GEN_SAMPLES, GEN_ORDER, GEN_PROMOTE, GEN_MAX_HEAVY, GEN_MARGIN = 0.7, 32, 'sim', False, 0, None
GEN_BUDGET_S, GEN_DEADLINE_H = 7200, 8.0
GEN_STRATUM = 'all'
GEN_CKPT = 'mist_ft.pt'
GEN_WORK = _gos.environ.get('MIST_WORKING_DIR', '/kaggle/working')
GEN_INPUT = _gos.environ.get('MIST_INPUT_DIR', '/kaggle/input')
_GEN_WORKER = __GEN_WORKER__
_GEN_LEN_B64 = __GEN_LEN_B64__
_gt0 = _gtime.time()
_grep = dict(tau=GEN_TAU, samples=GEN_SAMPLES, order=GEN_ORDER, promote=GEN_PROMOTE, max_heavy=GEN_MAX_HEAVY, margin=GEN_MARGIN, ckpt=GEN_CKPT, stratum=GEN_STRATUM, applied=False)
_gsub = _GP(GEN_WORK) / 'submission.csv'
_gbefore = None


def _gen_merge(lst, keys, preds, tau, order, promote, max_heavy, heavy_of, margin=None, g_score=None, best=None):
    """New list after the rule. lst = SMILES, keys = their InChIKey first blocks, preds = [smiles, count, tanimoto,
    formula_ok, key] best first by Tanimoto. -> (new list, action) with action 'none' | 'inserted' | 'promoted'."""
    c = [p for p in preds if p[3]]
    if order == 'freq':
        c = sorted(c, key=lambda p: (-p[1], -p[2]))
    if not c or len(lst) < 2:
        return lst, 'none'
    g = c[0]
    if g[2] < tau or (max_heavy and heavy_of(g[0]) > max_heavy):
        return lst, 'none'
    if margin is not None and not (g_score is not None and best is not None and g_score - best >= margin):
        return lst, 'none'
    if g[4] in keys:
        j = keys.index(g[4])
        if promote and j > 1:
            return [lst[0], lst[j]] + lst[1:j] + lst[j + 1:], 'promoted'
        return lst, 'none'
    return ([lst[0], g[0]] + lst[1:])[:25], 'inserted'


def _gen_stratum(work, test_path, ids, lists):
    """The 'restpos' group of the virtual natural-product tier, with the same files and tests it uses: library match
    below 0.825, the same leader before and after the external-library layer (read before UNIQ when that file exists),
    positive spectra only; plus: the tier left the list as it was. -> (set of molecule ids or None, info).
    None = the files that define the group are missing."""
    import os
    import pandas as pd
    ev, pre = os.path.join(work, 'frozen_candidate_evidence.parquet'), os.path.join(work, 'submission_pre_apex_extlib.csv')
    pu, bv = os.path.join(work, 'submission_pre_uniq.csv'), os.path.join(work, 'submission_before_vt.csv')
    info = dict(evidence=os.path.exists(ev), pre_extlib=os.path.exists(pre), pre_uniq=os.path.exists(pu), before_vt=os.path.exists(bv))
    if not (info['evidence'] and info['pre_extlib']):
        return None, info
    lm = pd.read_parquet(ev, columns=['molecule_id', 'library_max']).groupby('molecule_id').library_max.max().to_dict()
    pr = dict(pd.read_csv(pre, dtype=str, keep_default_na=False).values)
    te = pd.read_parquet(test_path, columns=['molecule_id', 'ionization_mode'])
    po = te.assign(p=te.ionization_mode.astype(str).str.lower().str.startswith('pos')).groupby('molecule_id').p.all().to_dict()
    cur = dict(pd.read_csv(pu, dtype=str, keep_default_na=False).values) if info['pre_uniq'] else {}
    bef = dict(pd.read_csv(bv, dtype=str, keep_default_na=False).values) if info['before_vt'] else {}
    out, n_lib, n_ext, n_neg, n_vt = set(), 0, 0, 0, 0
    for m, s in zip(ids, lists):
        x = bef.get(m, s)                           # the list the tier was given = the pipeline's final list
        lib = bool(lm.get(m, 0.0) >= 0.825)
        ext = pr.get(m, x).split(';')[0] != cur.get(m, x).split(';')[0]
        neg = not bool(po.get(m, False))
        vt = x != s
        n_lib += lib
        n_ext += ext
        n_neg += neg
        n_vt += vt
        if not (lib or ext or neg or vt):
            out.add(m)
    info.update(size=len(out), library_match=int(n_lib), extlib_changed=int(n_ext), not_all_positive=int(n_neg), changed_by_tier=int(n_vt))
    return out, info


class _GenNothing(Exception):
    """Nothing to do (no list in the stratum): not an error."""


try:
    import numpy as _gnp
    import pandas as _gpd
    import torch as _gtorch
    from rdkit import Chem as _gChem
    from rdkit.Chem import AllChem as _gAll
    assert GEN_ORDER in ('sim', 'freq')
    _gbefore = _gsub.read_bytes()
    _gx = _gpd.read_csv(_gsub, dtype=str, keep_default_na=False)
    assert list(_gx.columns) == ['molecule_id', 'smiles']
    # ---- our encoder: fingerprint of every molecule read with the formula of its leader
    _ghits = sorted(_gg.glob(GEN_INPUT + '/**/mist_lite.py', recursive=True))
    assert _ghits, 'MIST dataset is not mounted'
    _groot = _gos.path.dirname(_ghits[0])
    if _groot not in _gsys.path:
        _gsys.path.insert(0, _groot)
    import mist_lite as _GML
    _gck = _gos.path.join(_groot, GEN_CKPT)
    assert _gos.path.exists(_gck), 'MIST checkpoint not found'
    _gdev = 'cuda' if _gtorch.cuda.is_available() else 'cpu'
    _gngpu = int(_gtorch.cuda.device_count()) if _gdev == 'cuda' else 0
    _grep['gpus'] = _gngpu
    assert _gngpu >= 1, 'no GPU: the generator is not run on the CPU'
    try:
        _gmodel = _GML.load_model(_gck, _gdev)
        _GML.score_candidates(_gmodel, [('[M+H]+', 181.07, [91.05, 163.06], [1.0, 0.5])], ['OC(=O)C(N)Cc1ccc(O)cc1'], _gdev)
    except Exception as _gge:
        _grep['encoder_gpu_fallback'] = repr(_gge)[:200]
        _gdev = 'cpu'
        _gmodel = _GML.load_model(_gck, _gdev)
    _gtests = sorted(f for f in _gg.glob(GEN_INPUT + '/**/test.parquet', recursive=True) if 'casmi26-molecule' in f.lower())
    assert _gtests, 'competition test.parquet not found'
    _gt = _gpd.read_parquet(_gtests[0], columns=['molecule_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'])
    _gby = {m: list(zip(g.adduct, g.precursor_mz, g.ms2_mzs, g.ms2_normalized_intensities)) for m, g in _gt.groupby('molecule_id', sort=False)}
    # ---- which lists the cell may touch
    assert GEN_STRATUM in ('all', 'restpos')
    _grerun = bool(_gos.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    _gapply = None                                   # None = every list
    if GEN_STRATUM == 'restpos':
        _gset, _ginfo = _gen_stratum(GEN_WORK, _gtests[0], list(_gx.molecule_id), list(_gx.smiles))
        _grep['stratum_info'] = _ginfo
        if _grerun:                                  # scoring run: the group is enforced; without its files nothing is touched
            _gapply = _gset if _gset is not None else set()
        _grep['stratum_enforced'] = bool(_grerun)
    _grows, _gprob, _gbest = [], {}, {}
    for _m, _s in zip(_gx.molecule_id, _gx.smiles):
        _c = _s.split(';')
        if len(_c) < 2 or _m not in _gby or (_gapply is not None and _m not in _gapply):
            continue
        try:
            _mol = _gChem.MolFromSmiles(_c[0])
            if _mol is None:
                continue
            _f1 = _GML.formula_of(_mol)
            _p = _GML.predict(_gmodel, _gby[_m], [_f1], _gdev).get(_f1)
            if _p is None:
                continue
            _k = max(int(_gnp.rint(float(_p.sum()))), 1)
            _grows.append(dict(molecule_id=_m, formula=_f1, fp_bits=sorted(int(b) for b in _gnp.argsort(-_p, kind='stable')[:_k]), heavy=int(_mol.GetNumHeavyAtoms())))
            if GEN_MARGIN is not None:
                _gprob[_m] = _p
                _v = _GML.score_candidates(_gmodel, _gby[_m], _c[:10], _gdev)
                _gbest[_m] = float(_gnp.nanmax(_v)) if _gnp.isfinite(_v).any() else None
        except Exception:
            _grep['fingerprint_errors'] = _grep.get('fingerprint_errors', 0) + 1
    del _gmodel
    if _gdev == 'cuda':
        _gtorch.cuda.empty_cache()
    # small molecules first: the generator is right far more often below 25 heavy atoms and they are the fastest, so a
    # deadline cuts the rows that matter least (ties broken by a hash of the id)
    _grows.sort(key=lambda r: (r['heavy'], _gz.crc32(str(r['molecule_id']).encode('utf-8'))))
    _grep.update(lists=int(len(_gx)), rows=len(_grows), fingerprint_seconds=round(_gtime.time() - _gt0, 1))
    if not _grows and _gapply is not None:           # nothing in the group: a valid outcome, the file stays as it is
        _grep.update(applied=True, generated=0, inserted=0, promoted=0, lists_changed=0, note='no list in the stratum')
        raise _GenNothing()
    assert _grows, 'no molecule with a readable leader formula and positive spectra'
    # ---- the generator's own site and assets (public datasets), offline
    _gW = _GP(GEN_WORK)
    _gT = _GP(_gtempfile.mkdtemp(prefix='gen_insert_'))      # scratch outside the working directory: none of it becomes notebook output
    _gsite, _gcache, _gtmp = _gT / 'site', _gT / 'hf_cache', _gT / 'tmp'
    _gtmp.mkdir(exist_ok=True)
    _gwh = sorted(_gg.glob(GEN_INPUT + '/**/wheels313/*.whl', recursive=True))
    if not _gwh:
        for _tf in sorted(_gg.glob(GEN_INPUT + '/**/wheels313.tar', recursive=True))[:1]:
            with _gtar.open(_tf) as _t:
                _t.extractall(_gtmp)
        _gwh = sorted(_gg.glob(str(_gtmp) + '/**/*.whl', recursive=True))
    assert _gwh, 'generator wheels not found'
    _gsrc = [str(_GP(f).parent.parent) for f in sorted(_gg.glob(GEN_INPUT + '/**/dlm/sampler.py', recursive=True))]
    if not _gsrc:
        for _tf in sorted(_gg.glob(GEN_INPUT + '/**/frigid_src.tar', recursive=True))[:1]:
            with _gtar.open(_tf) as _t:
                _t.extractall(_gtmp)
        _gsrc = [str(_GP(f).parent.parent) for f in sorted(_gg.glob(str(_gtmp) + '/**/dlm/sampler.py', recursive=True))]
    assert _gsrc, 'generator source not found'
    _ghf = sorted(_gg.glob(GEN_INPUT + '/**/models--datamol-io--safe-gpt', recursive=True))
    if not _ghf:
        for _tf in sorted(_gg.glob(GEN_INPUT + '/**/safes.tar', recursive=True))[:1]:
            with _gtar.open(_tf) as _t:
                _t.extractall(_gtmp)
        _ghf = sorted(_gg.glob(str(_gtmp) + '/**/models--datamol-io--safe-gpt', recursive=True))
    assert _ghf, 'tokenizer cache not found'
    if _gcache.exists():
        _gsh.rmtree(_gcache)
    _gsh.copytree(_GP(_ghf[0]).parent, _gcache)
    # dataset storage keeps the cache's snapshot symlinks as empty files: restore them from the blobs (public repo
    # datamol-io/safe-gpt; the largest blob is the tokenizer)
    _ghm = _gcache / 'models--datamol-io--safe-gpt'
    _gblobs = sorted((p for p in (_ghm / 'blobs').glob('*') if p.is_file()), key=lambda p: p.stat().st_size)
    for _sp in (_ghm / 'snapshots').glob('*/*'):
        if _sp.is_symlink() and not _sp.exists():
            _sp.unlink()
        if not _sp.exists() or _sp.stat().st_size == 0:
            _pick = None
            for _b in _gblobs:
                _head = _b.read_bytes()[:4000]
                if _sp.name == 'tokenizer.json' and _b == _gblobs[-1]:
                    _pick = _b
                elif _sp.name == 'generation_config.json' and b'_from_model_config' in _head and b'vocab_size' not in _head:
                    _pick = _b
                elif _sp.name == 'config.json' and b'vocab_size' in _head and _b != _gblobs[-1]:
                    _pick = _b
            if _pick is not None:
                _sp.unlink(missing_ok=True)
                _gsh.copyfile(_pick, _sp)
    _gdlm = sorted(_gg.glob(GEN_INPUT + '/**/DLM.ckpt', recursive=True), key=lambda f: -_gos.path.getsize(f))
    assert _gdlm, 'generator checkpoint not found'
    _grep.update(wheels=len(_gwh), dlm_bytes=int(_gos.path.getsize(_gdlm[0])), source=_gsrc[0])
    _gsp.run([_gsys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--quiet', '--target', str(_gsite)] + _gwh, check=True, timeout=1200)
    (_gsite / 'safe' / '__init__.py').write_text('# trimmed: only the converter is needed on the generation path\nfrom .converter import SAFEConverter, decode, encode\n')
    (_gT / 'gen_worker.py').write_text(_GEN_WORKER, encoding='utf-8')
    (_gT / 'gen_len_trees.npz').write_bytes(_gb64.b64decode(_GEN_LEN_B64))
    _grep['setup_seconds'] = round(_gtime.time() - _gt0, 1)
    # ---- one generator process per GPU, until the deadline; rows a failed process left go to the GPUs that worked
    _gdeadline = _gt0 + GEN_BUDGET_S
    if 'NB_T0' in globals():
        _gdeadline = min(_gdeadline, float(globals()['NB_T0']) + GEN_DEADLINE_H * 3600)
    _gout, _gexit = {}, []

    def _gen_wave(tag, rows, gpus):
        """One worker per GPU over `rows`; what they wrote is collected into _gout. -> {gpu: exit code}"""
        inp = _gT / f'gen_in_{tag}.jsonl'
        with open(inp, 'w', encoding='utf-8') as fh:
            for r in rows:
                fh.write(_gjson.dumps(r) + chr(10))
        procs, logs = [], []
        for j, i in enumerate(gpus):
            out = _gT / f'gen_out_{tag}_{i}.jsonl'
            out.unlink(missing_ok=True)
            env = dict(_gos.environ, CUDA_VISIBLE_DEVICES=str(i), PYTHONPATH=str(_gsite), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                       HF_HUB_CACHE=str(_gcache), HF_HOME=str(_gcache), TOKENIZERS_PARALLELISM='false')
            lg = open(_gW / f'gen_worker_{tag}_{i}.log', 'w')
            logs.append(lg)
            procs.append(_gsp.Popen([_gsys.executable, str(_gT / 'gen_worker.py'), '--inp', str(inp), '--out', str(out), '--ckpt', _gdlm[0],
                                     '--len', str(_gT / 'gen_len_trees.npz'), '--src', _gsrc[0], '--n', str(int(GEN_SAMPLES)), '--batch', '32',
                                     '--shard', str(j), '--of', str(len(gpus)), '--deadline', str(_gdeadline)], env=env, stdout=lg, stderr=_gsp.STDOUT))
        while any(q.poll() is None for q in procs) and _gtime.time() < _gdeadline + 180:
            _gtime.sleep(5)
        for q in procs:
            if q.poll() is None:
                q.kill()
        for lg in logs:
            lg.close()
        for i in gpus:
            f = _gT / f'gen_out_{tag}_{i}.jsonl'
            if f.exists():
                for l in f.read_text(encoding='utf-8').splitlines():
                    try:
                        r = _gjson.loads(l)
                        _gout[r['molecule_id']] = r
                    except Exception:
                        pass
        return {i: q.returncode for i, q in zip(gpus, procs)}

    _gcodes = _gen_wave('a', _grows, list(range(_gngpu)))
    _gexit.append(_gcodes)
    _gleft = [r for r in _grows if r['molecule_id'] not in _gout]
    _ggood = [i for i, c in _gcodes.items() if c == 0]
    if _gleft and _ggood and len(_ggood) < _gngpu and _gtime.time() < _gdeadline - 120:
        _gexit.append(_gen_wave('b', _gleft, _ggood))
    _grep['worker_exit'] = _gexit
    if len(_gout) < len(_grows):
        try:
            _grep['worker_log_tail'] = (_gW / 'gen_worker_a_0.log').read_text(encoding='utf-8', errors='replace')[-500:]
        except Exception:
            pass
    _gsec = sorted(float(r['seconds']) for r in _gout.values())
    _grep.update(generated=len(_gout), generation_seconds=round(_gtime.time() - _gt0 - _grep['setup_seconds'], 1),
                 row_seconds_median=(_gsec[len(_gsec) // 2] if _gsec else None), row_seconds_max=(_gsec[-1] if _gsec else None),
                 with_formula=int(sum(1 for r in _gout.values() if r.get('formula_ok'))), row_errors=int(sum(1 for r in _gout.values() if r.get('error'))))
    assert _gout, 'the generator produced nothing (see gen_worker_a_0.log)'
    # ---- merge
    _gkc = {}

    def _gkey(s):
        if s not in _gkc:
            m = _gChem.MolFromSmiles(s)
            _gkc[s] = _gChem.MolToInchiKey(m)[:14] if m is not None else None
        return _gkc[s]

    def _gheavy(s):
        m = _gChem.MolFromSmiles(s)
        return m.GetNumHeavyAtoms() if m is not None else 999

    _gnew, _gins, _gpro, _ggate = [], 0, 0, 0
    for _m, _s in zip(_gx.molecule_id, _gx.smiles):
        _c = _s.split(';')
        _r = _gout.get(_m)
        _n1 = _c
        if _r and _r.get('preds') and len(_c) >= 2:
            _gs = None
            if GEN_MARGIN is not None and _m in _gprob:
                _cc = [p for p in _r['preds'] if p[3]]
                if GEN_ORDER == 'freq':
                    _cc = sorted(_cc, key=lambda p: (-p[1], -p[2]))
                if _cc:
                    _mm = _gChem.MolFromSmiles(_cc[0][0])
                    _on = _gnp.array(list(_gAll.GetMorganFingerprintAsBitVect(_mm, 2, nBits=4096).GetOnBits()), _gnp.int64) if _mm is not None else _gnp.zeros(0, _gnp.int64)
                    _pp = _gprob[_m]
                    _gs = float(_pp[_on].sum() / max(float(_gnp.linalg.norm(_pp)) * _gnp.sqrt(len(_on)), 1e-9)) if len(_on) else None
            _n1, _act = _gen_merge(_c, [_gkey(s) for s in _c], _r['preds'], GEN_TAU, GEN_ORDER, GEN_PROMOTE, GEN_MAX_HEAVY, _gheavy, GEN_MARGIN, _gs, _gbest.get(_m))
            _gins += _act == 'inserted'
            _gpro += _act == 'promoted'
            _ggate += bool([p for p in _r['preds'] if p[3] and p[2] >= GEN_TAU])
        assert _n1[0] == _c[0] and len(_n1) <= 25 and len(set(_n1)) == len(_n1), 'merge broke a list'
        assert set(_n1) - set(_c) == set() or len(set(_n1) - set(_c)) == 1, 'more than one new entry'
        _gnew.append(';'.join(_n1))
    _gsh.copyfile(_gsub, _gW / 'submission_pre_gen.csv')
    with open(_gW / 'gen_insert_out.jsonl', 'w', encoding='utf-8') as _fh:
        for _r in _gout.values():
            _fh.write(_gjson.dumps(_r) + '\n')
    _gpd.DataFrame({'molecule_id': _gx.molecule_id, 'smiles': _gnew}).to_csv(_gsub, index=False)
    _grep.update(applied=True, inserted=int(_gins), promoted=int(_gpro), passing_similarity=int(_ggate), lists_changed=int(sum(a != b for a, b in zip(_gnew, _gx.smiles))))
except _GenNothing:
    pass
except Exception as _ge:
    _grep['error'] = repr(_ge)[:600]
    try:
        if _gbefore is not None and _gsub.read_bytes() != _gbefore:
            _gsub.write_bytes(_gbefore)
            _grep['restored'] = True
    except Exception:
        pass
_grep['seconds'] = round(_gtime.time() - _gt0, 1)
try:
    (_GP(GEN_WORK) / 'gen_insert_report.json').write_text(_gjson.dumps(_grep))
except Exception:
    pass
try:
    if '_gT' in globals():
        _gsh.rmtree(_gT, ignore_errors=True)
except Exception:
    pass
print('GEN_INSERT', _gjson.dumps(_grep), flush=True)
