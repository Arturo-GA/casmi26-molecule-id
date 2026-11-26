"""OWN LAYERS runner (CASMI 2026): runs our notebook layers from the private code dataset jarturo/casmi26-own-layers.

build_dataset.py copies this file into the dataset folder as own_layers_runner.py and pins its sha256 in manifest.json.
The loader cell of the notebook (loader_cell.py, which pins the sha256 of manifest.json) checks this file and calls
run(). It is not a notebook cell, so it has no size limit: the notebook only pays for the loader.

For every selected module, in manifest order (a module marked "last", GEN, must be the last one):
  1. submission.csv is copied to submission_pre_own_<name>.csv and its bytes are kept in memory;
  2. the module file is checked against its sha256 in the manifest;
  3. time cap = min(budget_s, NB_T0 + end_h * 3600 - now); below min_s seconds the module does not start;
  4. the module runs in its own process (python -c BOOT <file>) with the globals IS_RERUN, NB_T0 and OL_DEADLINE
     (epoch second of its cap), cwd and environment variable OL_WORK = the working directory, and its output in
     casmi26_own_<name>.log; at the cap its process group is killed (POSIX: the module and every process it started;
     Windows, local tests only: the module process);
  5. it must end with exit code 0 and leave a valid answer file: same columns, same molecule ids in the same order,
     every list it changed with 1-25 distinct non-empty entries and the same leader, unless the manifest lets the
     module move the leader ("leader": true);
  6. otherwise submission.csv is restored byte for byte from step 1.
own_layers_report.json is rewritten after every module. run() returns the names that failed ('manifest' when the
selection or the manifest itself is wrong); the loader cell raises on them in a commit run and is silent in the
scoring rerun.
"""
import hashlib
import json
import os
import subprocess
import sys
import time

FORMAT = 1
BOOT = ("import sys\n"
        "g = dict(__name__='__main__', IS_RERUN={rerun!r}, NB_T0={t0!r}, OL_DEADLINE={deadline!r})\n"
        "exec(compile(open(sys.argv[1], 'rb').read(), sys.argv[1], 'exec'), g)\n")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_answers(path):
    import pandas as pd
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def check_answers(old, new, may_move_leader):
    """-> number of lists the module changed. AssertionError when the new file is not a valid answer file for the same
    molecules (the submission checks, applied to every list the module touched)."""
    assert list(new.columns) == ['molecule_id', 'smiles'], f'columns {list(new.columns)}'
    assert new.molecule_id.tolist() == old.molecule_id.tolist(), 'molecule ids changed (rows, order or values)'
    changed = 0
    for mid, a, b in zip(old.molecule_id, old.smiles, new.smiles):
        if a == b:
            continue
        changed += 1
        lst = b.split(';')
        assert 1 <= len(lst) <= 25, f'{mid}: {len(lst)} candidates'
        assert all(s and s.strip() == s for s in lst), f'{mid}: empty or padded entry'
        assert len(set(lst)) == len(lst), f'{mid}: repeated entry'
        assert may_move_leader or lst[0] == a.split(';')[0], f'{mid}: leader changed'
    return changed


def stop(p):
    """No process of a module outlives it: kill its process group (it leads its own session on POSIX)."""
    if p is None:
        return
    try:
        os.killpg(p.pid, 9)
    except AttributeError:                  # Windows (local tests): no process groups, only the module process
        if p.poll() is None:
            p.kill()
    except OSError:                         # the group is already empty
        pass
    p.wait()


def _write_bytes(path, data):
    tmp = path + '.own_tmp'
    with open(tmp, 'wb') as fh:
        fh.write(data)
    os.replace(tmp, path)


def _write_json(path, obj):
    _write_bytes(path, json.dumps(obj, indent=1).encode('utf-8'))


def _tail(path, n=40):
    try:
        with open(path, encoding='utf-8', errors='replace') as fh:
            lines = fh.read().splitlines()[-n:]
    except OSError:
        return
    for line in lines:
        print('  |', line, flush=True)


def run(manifest, ddir, select, is_rerun, nb_t0, work):
    """Run the selected modules of the manifest in its order. -> list of the names that failed."""
    t_start = time.time()
    sub = os.path.join(work, 'submission.csv')
    rep_path = os.path.join(work, 'own_layers_report.json')
    rep = dict(format=manifest.get('format'), dataset=manifest.get('dataset'), rerun=bool(is_rerun), select=select,
               session_h_at_start=round((t_start - float(nb_t0)) / 3600, 3), modules=[])
    bad = []
    mods = [m for m in manifest['modules'] if select is None or m['name'] in select]
    problem = None
    if manifest.get('format') != FORMAT:
        problem = f"manifest format {manifest.get('format')!r}, this runner reads {FORMAT}"
    elif select is not None and {m['name'] for m in mods} != set(select):
        problem = f"selected modules not in the manifest: {sorted(set(select) - {m['name'] for m in mods})}"
    elif any(m.get('last') for m in mods[:-1]):
        problem = 'a module marked last (GEN) is not the last one selected'
    if problem:
        rep['error'] = problem
        bad.append('manifest')
        mods = []
    for m in mods:
        name, t0 = m['name'], time.time()
        r = dict(name=name, file=m['file'], sha256=m['sha256'][:16])
        rep['modules'].append(r)
        before, p, log = None, None, os.path.join(work, f'casmi26_own_{name}.log')
        try:
            with open(sub, 'rb') as fh:
                before = fh.read()
            old = read_answers(sub)
            _write_bytes(os.path.join(work, f'submission_pre_own_{name}.csv'), before)
            path = os.path.join(ddir, m['file'])
            assert sha256_file(path) == m['sha256'], 'module file differs from its sha256 in the manifest'
            cap = min(float(m['budget_s']), float(nb_t0) + float(m['end_h']) * 3600 - t0)
            r['cap_s'] = round(cap, 1)
            assert cap >= float(m['min_s']), f"no time left: cap {cap:.0f} s < min_s {m['min_s']}"
            print(f'[own_layers] {name}: start, time cap {cap:.0f} s', flush=True)
            boot = BOOT.format(rerun=bool(is_rerun), t0=float(nb_t0), deadline=round(t0 + cap, 3))
            with open(log, 'wb') as fh:
                p = subprocess.Popen([sys.executable, '-c', boot, path], stdout=fh, stderr=subprocess.STDOUT, cwd=work,
                                     env=dict(os.environ, OL_WORK=work), start_new_session=True)
                try:
                    p.wait(timeout=cap)
                except subprocess.TimeoutExpired:
                    r['timed_out'] = True
                    raise TimeoutError(f'time cap of {cap:.0f} s reached, module stopped') from None
            stop(p)                         # leftovers of a finished module are stopped before its file is read
            r['exit_code'] = p.returncode
            assert p.returncode == 0, f'module exited with code {p.returncode}'
            r['lists_changed'] = check_answers(old, read_answers(sub), bool(m.get('leader')))
            r['status'] = 'ok'
        except BaseException as e:
            stop(p)                         # first: nothing of the module may write after the restore
            r.update(status='failed', error=f'{type(e).__name__}: {e}'[:400])
            bad.append(name)
            if before is not None:
                try:
                    _write_bytes(sub, before)
                    r['restored'] = True
                except BaseException as e2:
                    r['restore_error'] = repr(e2)[:200]
            if isinstance(e, KeyboardInterrupt):
                r['seconds'] = round(time.time() - t0, 1)
                _write_json(rep_path, rep)
                raise
        finally:
            r.setdefault('seconds', round(time.time() - t0, 1))
            _write_json(rep_path, rep)
        _tail(log)
        print(f"[own_layers] {name}: {r['status']} in {r['seconds']} s"
              + (f", {r['lists_changed']} lists changed" if 'lists_changed' in r else '')
              + (f" - {r['error']}" + (' (submission.csv restored)' if r.get('restored') else '') if 'error' in r else ''),
              flush=True)
    rep['seconds'] = round(time.time() - t_start, 1)
    _write_json(rep_path, rep)
    print('OWN_LAYERS', json.dumps(dict(rerun=rep['rerun'], failed=bad, error=rep.get('error'),
                                        modules=[{k: x.get(k) for k in ('name', 'status', 'seconds', 'lists_changed', 'error')} for x in rep['modules']])),
          flush=True)
    return bad
