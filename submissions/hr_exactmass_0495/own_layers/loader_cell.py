# ===== Private addition: OWN LAYERS - modules of the private dataset jarturo/casmi26-own-layers =====
# manifest.json (pinned by sha256) pins each module; they run in manifest order (GEN last), each in its own process with
# a time cap; submission.csv is restored if one fails, overruns or breaks the lists. Commit run: raises; rerun: silent.
import glob, hashlib, json, os, subprocess as sp, sys, time
import pandas as pd
OL_SHA, OL_RUN, OL_LOUD = __OL_MANIFEST_SHA__, __OL_RUN__, False  # OL_RUN None = all; OL_LOUD: raise in the rerun too


def _ol(R, T0):
 W, I = os.getenv('OL_WORK', '/kaggle/working'), os.getenv('OL_INPUT', '/kaggle/input')
 S, h, p = W + '/submission.csv', lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest(), None
 rd, rep, bad = lambda: pd.read_csv(S, dtype=str, keep_default_na=False), dict(manifest=OL_SHA, rerun=R, modules=[]), []
 try:
  F = [f for f in sorted(glob.glob(I + '/**/manifest.json', recursive=True)) if h(f) == OL_SHA]
  assert F, 'pinned manifest not found'
  M = [m for m in json.load(open(F[0]))['modules'] if OL_RUN is None or m['name'] in OL_RUN]
  assert OL_RUN is None or len(M) == len(OL_RUN), 'module not in manifest'
  B = open(S, 'rb').read()
 except Exception as e:
  M, rep['error'] = [], repr(e)[:200]
  bad.append('manifest')
 for m in M:
  t, n = time.time(), m['name']
  r = dict(name=n)
  rep['modules'].append(r)
  try:
   B = open(S, 'rb').read()
   a, f = rd(), os.path.join(os.path.dirname(F[0]), m['file'])
   open(f'{W}/submission_pre_own_{n}.csv', 'wb').write(B)
   assert h(f) == m['sha256'], 'module sha256 differs'
   r['cap_s'] = s = round(min(m['budget_s'], T0 + m['end_h'] * 3600 - t))
   assert s >= m['min_s'], 'no time left'
   with open(f'{W}/casmi26_own_{n}.log', 'w') as o:
    p = sp.Popen([sys.executable, '-c', f"import sys;exec(compile(open(sys.argv[1],'rb').read(),sys.argv[1],'exec'),dict(__name__='__main__',IS_RERUN={R},NB_T0={T0!r}))", f], stdout=o, stderr=sp.STDOUT, start_new_session=True)
    p.wait(s)
   print(open(o.name, errors='replace').read()[-3000:], flush=True)
   assert p.returncode == 0, f'exit code {p.returncode}'
   b = rd()
   assert list(b.columns) == ['molecule_id', 'smiles'] and list(b.molecule_id) == list(a.molecule_id), 'ids changed'
   for x, y in zip(a.smiles, b.smiles):
    L = y.split(';')
    assert x == y or 0 < len(L) <= 25 and all(L) and len(set(L)) == len(L) and (m['leader'] or L[0] == x.split(';')[0]), 'bad list ' + y[:60]
   r.update(status='ok', changed=int((a.smiles != b.smiles).sum()))
  except BaseException as e:
   r.update(status='failed', error=repr(e)[:200])
   bad.append(n)
   if p and p.poll() is None:
    os.killpg(p.pid, 9) if hasattr(os, 'killpg') else p.kill()
    p.wait()
   open(S, 'wb').write(B)
  r['seconds'] = round(time.time() - t, 1)
  json.dump(rep, open(W + '/own_layers_report.json', 'w'))
 print('OWN_LAYERS', json.dumps(rep), flush=True)
 return bad


_ol_R = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN') or globals().get('IS_RERUN'))
try:
 _ol_bad = _ol(_ol_R, float(globals().get('NB_T0') or time.time()))
except BaseException as _ol_e:
 _ol_bad = [repr(_ol_e)]
if _ol_bad and (OL_LOUD or not _ol_R):
 raise RuntimeError(f'OWN_LAYERS failed: {_ol_bad}')
