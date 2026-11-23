# ===== Private addition: FM-TAIL - forward-model evidence re-orders the first N of every list =====
# Two voters, each optional:
#   tims  = ICEBERG with the intensity model fine-tuned on the timsTOF spectra of the training file (public dataset
#           hjyact/casmi26-timstof-iceberg, MIT); scored here for the first ICE_SCORE_N candidates of every list;
#   pipe  = the scores this notebook already computed for its own GLACIER / ICEBERG stage
#           (frozen_candidate_evidence.parquet: GLACIER first, ICEBERG where GLACIER has no score).
# Fusion (the public author's arithmetic): 1/(3 + r_list) + w/(3 + r_voter); with two voters r_voter comes from the
# mean of their ranks. Mode 'safe' keeps the leader. The candidate sets never change. Any failure or timeout leaves
# submission.csv exactly as it was (the layers after this cell then run on the untouched file).
import glob as _g
import json as _json
import os as _os
import shutil as _sh
import subprocess as _sp
import sys as _sys
import time as _time
from pathlib import Path as _P

ICE_MODE, ICE_W, ICE_TOPN, ICE_CKPT, ICE_TIMEOUT_S = 'safe', 0.5, 10, 'tims_ft3', 3600
ICE_SCORE_N, ICE_PIPE = 10, False
ICE_WORK = _os.environ.get('ICE_WORKING_DIR', '/kaggle/working')
ICE_INPUT = _os.environ.get('ICE_INPUT_DIR', '/kaggle/input')
_t0 = _time.time()
_rep = dict(mode=ICE_MODE, w=ICE_W, topn=ICE_TOPN, ckpt=ICE_CKPT, score_n=ICE_SCORE_N, pipe=ICE_PIPE, applied=False)


def _fm_rerank(v, n, w, mode):
    """Positions after the fusion; identical to ice_rerank.py of the public dataset (checked list by list)."""
    import numpy as np
    L = len(v)
    n = min(int(n), L)
    x = np.asarray(v[:n], float)
    fin = np.flatnonzero(np.isfinite(x))
    if len(fin) < 2:
        return list(range(L))
    ir = np.full(n, n + 1.0)
    ir[fin[np.argsort(-x[fin], kind='stable')]] = np.arange(1, len(fin) + 1)
    sc = 1.0 / (3.0 + np.arange(1, n + 1)) + float(w) / (3.0 + ir)
    start = 1 if mode == 'safe' else 0
    return list(range(start)) + [start + int(i) for i in np.argsort(-sc[start:], kind='stable')] + list(range(n, L))


try:
    import numpy as _np
    import pandas as _pd
    assert ICE_CKPT or ICE_PIPE, 'no voter selected'
    _sub = _P(ICE_WORK) / 'submission.csv'
    _x = _pd.read_csv(_sub, dtype=str, keep_default_na=False)
    assert list(_x.columns) == ['molecule_id', 'smiles']
    _lists = {m: s.split(';') for m, s in zip(_x.molecule_id, _x.smiles)}
    _tims = {}
    if ICE_CKPT:
        _hits = sorted(_g.glob(ICE_INPUT + '/**/ice_tree/kag/ice_rerank.py', recursive=True))
        assert _hits, 'ICE dataset is not mounted'
        _tree = _P(_hits[0]).parents[1]
        _root = _tree.parent
        _our, _fb, _out = '/tmp/ice_lib', '/tmp/ice_fb', '/tmp/ice_out'
        _sh.rmtree(_out, ignore_errors=True)
        _main = ('einops', 'lightning_utilities', 'pytorch_lightning', 'torchmetrics', 'torch_geometric', 'psutil', 'polars')
        _wh = sorted(_g.glob(str(_root / '*.whl')))
        _a = [w for w in _wh if _os.path.basename(w).startswith(_main)]
        # the RDKit wheel of the dataset is cp313; this notebook's image already has RDKit, so it is never installed
        _b = [w for w in _wh if w not in _a and 'rdkit' not in _os.path.basename(w).lower()]
        assert _a, 'ICE wheels not found'
        _sp.run([_sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', '--target', _our] + _a, check=True)
        if _b:
            _sp.run([_sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', '--target', _fb] + _b, check=True)
        try:    # the GPU with the most free memory: the main process may still hold one
            _q = _sp.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.split()
            _gpu = str(max(range(len(_q)), key=lambda i: int(_q[i])))
        except Exception:
            _gpu = '0'
        _tests = sorted(f for f in _g.glob(ICE_INPUT + '/**/test.parquet', recursive=True) if 'casmi26-molecule' in f.lower())
        assert _tests, 'competition test.parquet not found'
        _env = {**_os.environ, 'PYTHONPATH': _our, 'ICE_FALLBACK': _fb, 'CASMI_MAIN': str(_tree / 'main'), 'ICE_TOPN': str(int(ICE_SCORE_N)),
                'ICE_WEIGHTS': f'{float(ICE_W):g}', 'ICE_CKPT': ICE_CKPT, 'CUDA_VISIBLE_DEVICES': _gpu}
        _p = _sp.run([_sys.executable, str(_tree / 'kag' / 'ice_rerank.py'), _tests[0], str(_sub), _out], env=_env,
                     capture_output=True, text=True, timeout=ICE_TIMEOUT_S)
        print('\n'.join(l for l in (_p.stdout + _p.stderr).splitlines() if 'ice_rerank: ICE predicted' in l or 'Error' in l or 'Traceback' in l)[-2000:], flush=True)
        assert _p.returncode == 0 and 'ice_rerank:ok' in _p.stdout and _os.path.exists(f'{_out}/ice_scores.parquet'), f'ice_rerank failed rc={_p.returncode}'
        _s = _pd.read_parquet(f'{_out}/ice_scores.parquet')
        for _m, _r, _smi, _v in zip(_s['mol'], _s['rank'], _s['smiles'], _s['ice']):
            if _lists.get(_m) and int(_r) < len(_lists[_m]) and _lists[_m][int(_r)] == _smi:
                _tims[(_m, int(_r))] = float(_v)
        _rep.update(gpu=_gpu, tims_scored=int(_np.isfinite(list(_tims.values())).sum()) if _tims else 0)
    _pipe = {}
    if ICE_PIPE:
        _ev = _P(ICE_WORK) / 'frozen_candidate_evidence.parquet'
        assert _ev.exists(), 'frozen_candidate_evidence.parquet not found'
        _e = _pd.read_parquet(_ev, columns=['molecule_id', 'smiles', 'ice', 'gl'])
        _e['v'] = _np.where(_np.isfinite(_e.gl.astype(float)), _e.gl.astype(float), _e.ice.astype(float))
        _e = _e[_np.isfinite(_e.v)]
        _bys = {(m, s): v for m, s, v in zip(_e.molecule_id, _e.smiles, _e.v)}
        from rdkit import Chem as _Chem, RDLogger as _RDL
        _RDL.DisableLog('rdApp.*')
        _kc = {}

        def _k14(_smi):
            if _smi not in _kc:
                try:
                    _kc[_smi] = _Chem.MolToInchiKey(_Chem.MolFromSmiles(_smi))[:14]
                except Exception:
                    _kc[_smi] = None
            return _kc[_smi]
        _byk = {}
        for (_m, _smi), _v in _bys.items():
            _k = _k14(_smi)
            if _k is not None:
                _byk[(_m, _k)] = max(_v, _byk.get((_m, _k), -_np.inf))
        _need = {m for m, _ in _bys}
        for _m, _c in _lists.items():
            if _m not in _need:
                continue
            for _i, _smi in enumerate(_c[:int(ICE_SCORE_N) if ICE_CKPT else len(_c)]):
                _v = _bys.get((_m, _smi))
                if _v is None:
                    _v = _byk.get((_m, _k14(_smi)))
                if _v is not None:
                    _pipe[(_m, _i)] = float(_v)
        _rep.update(pipe_scored=len(_pipe))
    _new, _changed, _lead = [], 0, 0
    for _m, _c in _lists.items():
        _a1 = _np.array([_tims.get((_m, i), _np.nan) for i in range(len(_c))], float)
        _b1 = _np.array([_pipe.get((_m, i), _np.nan) for i in range(len(_c))], float)
        if ICE_CKPT and ICE_PIPE:      # mean of ranks where both exist, the timsTOF voter alone where only it exists
            _ra, _rb = _pd.Series(_a1).rank().to_numpy(), _pd.Series(_b1).rank().to_numpy()
            _v1 = _np.where(_np.isfinite(_ra) & _np.isfinite(_rb), (_ra + _rb) / 2, _np.where(_np.isfinite(_ra), _ra, _np.nan))
        else:
            _v1 = _a1 if ICE_CKPT else _b1
        _o = _fm_rerank(_v1, ICE_TOPN, ICE_W, ICE_MODE)
        _n1 = [_c[i] for i in _o]
        assert sorted(_n1) == sorted(_c), 'candidate set changed'
        _changed += _n1 != _c
        _lead += _n1[0] != _c[0]
        _new.append(';'.join(_n1))
    assert ICE_MODE != 'safe' or _lead == 0, 'a leader moved in safe mode'
    _y = _pd.DataFrame({'molecule_id': _x.molecule_id, 'smiles': _new})
    _sh.copyfile(_sub, _P(ICE_WORK) / 'submission_pre_fmtail.csv')
    _y.to_csv(_sub, index=False)
    _rep.update(applied=True, rows=int(len(_x)), lists_changed=int(_changed), leaders_changed=int(_lead))
except Exception as _e:
    _rep['error'] = repr(_e)[:600]
_rep['seconds'] = round(_time.time() - _t0, 1)
try:
    (_P(ICE_WORK) / 'fm_tail_report.json').write_text(_json.dumps(_rep))
except Exception:
    pass
print('FM_TAIL', _json.dumps(_rep), flush=True)
