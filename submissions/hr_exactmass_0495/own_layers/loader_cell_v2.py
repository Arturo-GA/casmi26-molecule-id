# ===== Private addition: OWN LAYERS - modules of the private code dataset jarturo/casmi26-own-layers =====
# manifest.json (sha256 pinned here) pins the runner and each module; they run in its order (GEN last), each in its own
# process with a time cap; submission.csv is restored when one fails. Commit run: raises; scoring rerun: silent.
import glob, hashlib, json, os, time
OL_SHA, OL_RUN = __OL_MANIFEST_SHA__, __OL_RUN__  # OL_RUN None = every module


def _ol_go(R):
    W, I = os.getenv('OL_WORK', '/kaggle/working'), os.getenv('OL_INPUT', '/kaggle/input')
    S, B = W + '/submission.csv', None
    h = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()
    try:
        B = open(S, 'rb').read()
        F = [f for f in sorted(glob.glob(I + '/**/manifest.json', recursive=True)) if h(f) == OL_SHA]
        assert F, 'pinned manifest.json not found'
        D, M = os.path.dirname(F[0]), json.load(open(F[0]))
        f = os.path.join(D, M['runner']['file'])
        assert h(f) == M['runner']['sha256'], 'runner differs from the manifest'
        g = {'__name__': 'own_layers_runner'}
        exec(compile(open(f, 'rb').read(), f, 'exec'), g)
        return g['run'](M, D, OL_RUN, R, float(globals().get('NB_T0') or time.time()), W)
    except BaseException as e:
        x = json.dumps(dict(rerun=R, loader_error=repr(e)[:300], restored=B is not None))
        print('OWN_LAYERS', x, flush=True)
        if B is not None:
            open(S, 'wb').write(B)
        open(W + '/own_layers_loader.json', 'w').write(x)
        return ['loader']


_ol_R = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN') or globals().get('IS_RERUN'))
try:
    _ol_bad = _ol_go(_ol_R)
except BaseException as _ol_e:
    _ol_bad = ['loader', repr(_ol_e)[:200]]
if _ol_bad and not _ol_R:
    raise RuntimeError(f'OWN_LAYERS failed: {_ol_bad}')
