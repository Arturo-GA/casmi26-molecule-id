# ===== Private addition: GEN-INSERT - one de novo structure below the leader, behind a gate =====
# Our MIST encoder (public checkpoint coleygroup/MIST, MIT, fine-tuned by us on the timsTOF spectra of the training
# file) reads the spectra with the formula of the list's leader and predicts a fingerprint; the public generator
# FRIGID-base samples structures for that formula and fingerprint; the best one is inserted at rank 2 when its Tanimoto
# to the predicted fingerprint reaches the gate and it is not already in the list. The leader never changes.
# With GEN_STRATUM = 'restpos' only the lists the virtual natural-product tier leaves alone are touched (no library
# match >= 0.825, leader not changed by the external-library layer, positive spectra only, list not modified by the
# tier), so the two layers never act on the same list.
# The code is in the private dataset jarturo/casmi26-gen-insert (the notebook is at Kaggle's source size limit): this
# cell checks its sha256, sets the parameters and runs it in this session. Any failure leaves submission.csv as it was.
import glob as _gl_glob
import hashlib as _gl_hash
import json as _gl_json
import os as _gl_os

GEN_PARAMS = __GEN_PARAMS__
GEN_BODY_SHA256 = __GEN_BODY_SHA__
try:
    _gl_hits = sorted(_gl_glob.glob(_gl_os.environ.get('MIST_INPUT_DIR', '/kaggle/input') + '/**/gen_cell_body.py', recursive=True))
    assert _gl_hits, 'the GEN dataset is not mounted'
    with open(_gl_hits[0], encoding='utf-8') as _gl_fh:
        _gl_src = _gl_fh.read()
    assert _gl_hash.sha256(_gl_src.encode('utf-8')).hexdigest() == GEN_BODY_SHA256, 'the GEN code differs from the pinned version'
    for _gl_old, _gl_new in GEN_PARAMS:
        assert _gl_src.count(_gl_old) == 1, 'parameter line not found in the GEN code'
        _gl_src = _gl_src.replace(_gl_old, _gl_new)
    exec(compile(_gl_src, 'gen_cell_body', 'exec'), globals())
except Exception as _gl_e:
    print('GEN_INSERT', _gl_json.dumps(dict(applied=False, loader_error=repr(_gl_e)[:400])), flush=True)
