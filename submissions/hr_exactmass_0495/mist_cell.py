# ===== Private addition: MIST-VOTE - an independent spectrum->fingerprint encoder votes on the first N of every list =====
# Voter: a MIST encoder (formula transformer over the sub-formulae of the ten most intense annotated peaks; public
# checkpoint coleygroup/MIST `mist_msg_aug`, MIT, fine-tuned by us on the timsTOF spectra of the training file).
# Score of a candidate = cosine between the bit probabilities read with the candidate's own formula and the
# candidate's Morgan-4096 bits, averaged over the molecule's positive-mode spectra.
# Modes: 'safe'  = positions 2..N re-ordered by 1/(3 + r_list) + w/(3 + r_voter), leader kept;
#        'swap'  = only the leader may change: the voter's best of the first N takes the lead when it beats the
#                  leader's score by MIST_MARGIN (and reaches MIST_TAU); nothing else moves;
#        'swap+safe' = both, 'free' = the fusion over the whole window.
# Protection (MIST_PROTECT): the voter may only challenge leaders that come from the rankers. 'Q2' keeps every leader
# that was NOT in the list before the external spectral-library layer (submission_pre_apex_extlib.csv), i.e. a leader
# that layer inserted; 'Q1' keeps every leader that differs from the leader before that layer. On 1,312 external
# molecules with the real lists of this base, unprotected swaps lost (67 leaders gained / 125 lost) and 87 of the 125
# were leaders of that kind. A protected list still gets the tail re-ordering. If the stage file is missing, every
# leader is kept.
# The candidate sets never change. Any failure, or running out of the time budget, leaves the remaining lists (or the
# whole file) exactly as they were; the layers after this cell then run on it.
import glob as _g
import json as _json
import os as _os
import shutil as _sh
import sys as _sys
import time as _time
from pathlib import Path as _P

MIST_MODE, MIST_W, MIST_TOPN, MIST_MARGIN, MIST_TAU = 'safe', 0.5, 10, 0.2, 0.0
MIST_CKPT, MIST_BUDGET_S = 'mist_ft.pt', 1500
MIST_PROTECT = 'Q2'
MIST_WORK = _os.environ.get('MIST_WORKING_DIR', '/kaggle/working')
MIST_INPUT = _os.environ.get('MIST_INPUT_DIR', '/kaggle/input')
_t0 = _time.time()
_rep = dict(mode=MIST_MODE, w=MIST_W, topn=MIST_TOPN, margin=MIST_MARGIN, tau=MIST_TAU, ckpt=MIST_CKPT, protect=MIST_PROTECT, applied=False)


def _mist_order(v, n, w, mode, margin, tau):
    """Positions of the list after the vote; v = voter scores of the first n candidates (nan = no score)."""
    import numpy as np
    L = len(v)
    n = min(int(n), L)
    x = np.asarray(v[:n], float)
    order = list(range(L))
    if 'swap' in mode and n >= 2 and np.isfinite(x[0]) and np.isfinite(x).sum() >= 2:
        b = int(np.nanargmax(x))
        if b != 0 and x[b] >= tau and x[b] - x[0] >= margin:
            order = [b] + [i for i in range(L) if i != b]
    if mode in ('safe', 'swap+safe', 'free'):
        y = x[[i for i in order[:n]]] if order != list(range(L)) else x          # scores in the (possibly swapped) order
        head = order[:n]
        fin = np.flatnonzero(np.isfinite(y))
        if len(fin) >= 2:
            ir = np.full(n, n + 1.0)
            ir[fin[np.argsort(-y[fin], kind='stable')]] = np.arange(1, len(fin) + 1)
            sc = 1.0 / (3.0 + np.arange(1, n + 1)) + float(w) / (3.0 + ir)
            start = 0 if mode == 'free' else 1
            head = head[:start] + [head[start + int(i)] for i in np.argsort(-sc[start:], kind='stable')]
            order = head + order[n:]
    return order


try:
    import numpy as _np
    import pandas as _pd
    import torch as _torch
    assert MIST_MODE in ('safe', 'swap', 'swap+safe', 'free')
    _hits = sorted(_g.glob(MIST_INPUT + '/**/mist_lite.py', recursive=True))
    assert _hits, 'MIST dataset is not mounted'
    _root = _os.path.dirname(_hits[0])
    if _root not in _sys.path:
        _sys.path.insert(0, _root)
    import mist_lite as _ML
    _ck = _os.path.join(_root, MIST_CKPT)
    assert _os.path.exists(_ck), 'MIST checkpoint not found'
    _dev = 'cuda' if _torch.cuda.is_available() else 'cpu'
    try:        # the pipeline may still hold most of the GPU: fall back to the CPU (a few minutes for ~400 molecules)
        _model = _ML.load_model(_ck, _dev)
        _ML.score_candidates(_model, [('[M+H]+', 181.07, [91.05, 163.06], [1.0, 0.5])], ['OC(=O)C(N)Cc1ccc(O)cc1', 'NC(Cc1ccc(O)cc1)C(O)=O'], _dev)
    except Exception as _ge:
        _rep['gpu_fallback'] = repr(_ge)[:200]
        _dev = 'cpu'
        _model = _ML.load_model(_ck, _dev)
    _sub = _P(MIST_WORK) / 'submission.csv'
    _x = _pd.read_csv(_sub, dtype=str, keep_default_na=False)
    assert list(_x.columns) == ['molecule_id', 'smiles']
    _tests = sorted(f for f in _g.glob(MIST_INPUT + '/**/test.parquet', recursive=True) if 'casmi26-molecule' in f.lower())
    assert _tests, 'competition test.parquet not found'
    _t = _pd.read_parquet(_tests[0], columns=['molecule_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'])
    _by = {m: list(zip(g.adduct, g.precursor_mz, g.ms2_mzs, g.ms2_normalized_intensities)) for m, g in _t.groupby('molecule_id', sort=False)}
    assert MIST_PROTECT in ('none', 'Q1', 'Q2')
    _pre = None
    if MIST_PROTECT != 'none':
        _pf = _P(MIST_WORK) / 'submission_pre_apex_extlib.csv'
        if _pf.exists():
            _pd0 = _pd.read_csv(_pf, dtype=str, keep_default_na=False)
            _pre = {m: s.split(';') for m, s in zip(_pd0.molecule_id, _pd0.smiles)}
        _rep['stage_file_found'] = _pre is not None
    _new, _scored, _changed, _lead, _skipped, _err, _prot = [], 0, 0, 0, 0, 0, 0
    for _m, _s in zip(_x.molecule_id, _x.smiles):
        _c = _s.split(';')
        _o = list(range(len(_c)))
        if _time.time() - _t0 > MIST_BUDGET_S:
            _skipped += 1
        elif len(_c) >= 2 and _m in _by:
            try:
                _v = _ML.score_candidates(_model, _by[_m], _c[:int(MIST_TOPN)], _dev)
                if _np.isfinite(_v).sum() >= 2:
                    _scored += 1
                    _md = MIST_MODE
                    if MIST_PROTECT != 'none' and 'swap' in MIST_MODE:
                        _b = None if _pre is None else _pre.get(_m)
                        _keep = _b is None or (_c[0] not in _b if MIST_PROTECT == 'Q2' else _c[0] != _b[0])
                        if _keep:                          # the leader stays; the tail may still be re-ordered
                            _prot += 1
                            _md = 'safe' if 'safe' in MIST_MODE else None
                    if _md:
                        _o = _mist_order(list(_v) + [float('nan')] * (len(_c) - len(_v)), MIST_TOPN, MIST_W, _md, MIST_MARGIN, MIST_TAU)
            except Exception:
                _err += 1
        _n1 = [_c[i] for i in _o]
        assert sorted(_n1) == sorted(_c), 'candidate set changed'
        _changed += _n1 != _c
        _lead += _n1[0] != _c[0]
        _new.append(';'.join(_n1))
    assert MIST_MODE != 'safe' or _lead == 0, 'a leader moved in safe mode'
    _y = _pd.DataFrame({'molecule_id': _x.molecule_id, 'smiles': _new})
    _sh.copyfile(_sub, _P(MIST_WORK) / 'submission_pre_mist.csv')
    _y.to_csv(_sub, index=False)
    _rep.update(applied=True, device=_dev, rows=int(len(_x)), lists_scored=int(_scored), lists_changed=int(_changed), leaders_changed=int(_lead),
                leaders_protected=int(_prot), skipped_for_time=int(_skipped), errors=int(_err))
except Exception as _e:
    _rep['error'] = repr(_e)[:600]
_rep['seconds'] = round(_time.time() - _t0, 1)
try:
    (_P(MIST_WORK) / 'mist_vote_report.json').write_text(_json.dumps(_rep))
except Exception:
    pass
print('MIST_VOTE', _json.dumps(_rep), flush=True)
