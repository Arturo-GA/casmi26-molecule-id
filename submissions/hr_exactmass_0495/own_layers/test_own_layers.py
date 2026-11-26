"""E5: pruebas locales del cargador (loader_cell_v2.py) + runner (runner.py) con datasets falsos armados por build_dataset.py.

Cada caso se corre en modo commit (globals del notebook IS_RERUN=False: un fallo debe lanzar) y en modo rerun
(IS_RERUN=True: no debe lanzar), cada uno en su propia carpeta temporal (dataset falso bajo <tmp>/<caso>_<modo>/input,
directorio de trabajo <tmp>/<caso>_<modo>/working). La celda se ejecuta como en el notebook: exec de la plantilla rellena
en un diccionario de globals con IS_RERUN y NB_T0. Los modulos falsos solo usan la biblioteca estandar.
Salida: <run_dir>/test_results.json y el texto en la consola (el llamador lo guarda en test_output.txt).

usage: .venv\\Scripts\\python.exe -I own_layers\\test_own_layers.py --tmp <carpeta temporal nueva> --run-dir <carpeta de corrida>
"""
import argparse
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location('own_layers_build_dataset', HERE / 'build_dataset.py')
BD = importlib.util.module_from_spec(_s)
_s.loader.exec_module(BD)
LOADER = (HERE / 'loader_cell_v2.py').read_text(encoding='utf-8')

INITIAL = [('m0', 'CCO;CCN;CCC;CC'), ('m1', 'c1ccccc1;Cc1ccccc1;Oc1ccccc1'), ('m2', 'CC(=O)O;OCC(=O)O;CC(O)=O'),
           ('m3', 'C1CC1;C1CCC1;C1CCCC1'), ('m4', 'N;NC;NCC'), ('m5', 'O;OC')]
PRELUDE = '''import csv, json, os, sys, time
NAME = {name!r}
W = os.environ['OL_WORK']
open(os.path.join(W, 'ran_' + NAME + '.txt'), 'w').write('1')
json.dump(dict(IS_RERUN=IS_RERUN, NB_T0=NB_T0, OL_DEADLINE=OL_DEADLINE, cwd=os.getcwd()), open(os.path.join(W, 'globals_' + NAME + '.json'), 'w'))
S = os.path.join(W, 'submission.csv')
with open(S, newline='') as fh:
    rows = list(csv.reader(fh))
head, body = rows[0], rows[1:]
def save(b):
    with open(S, 'w', newline='') as fh:
        w = csv.writer(fh, lineterminator='\\n')
        w.writerow(head)
        w.writerows(b)
'''


# ---- the transformations of the fake modules (module code and the expected result use the same function source)
def t_ins2(b):
    return [[i, ';'.join((s.split(';')[:1] + ['O=C=O'] + s.split(';')[1:])[:25])] if i in ('m0', 'm1') else [i, s] for i, s in b]


def t_swap23(b):
    out = []
    for i, s in b:
        L = s.split(';')
        if len(L) >= 3:
            L[1], L[2] = L[2], L[1]
        out.append([i, ';'.join(L)])
    return out


def t_genlike(b):
    return [[i, ';'.join(s.split(';')[:1] + ['N#N'] + s.split(';')[1:])] if i == 'm4' else [i, s] for i, s in b]


def t_lead(b):
    out = []
    for i, s in b:
        L = s.split(';')
        if i == 'm2':
            L[0], L[1] = L[1], L[0]
        out.append([i, ';'.join(L)])
    return out


def t_ids(b):
    return [list(r) for r in b[:-1]]


def t_l26(b):
    return [[i, ';'.join(s.split(';') + ['C' * (10 + k) for k in range(26 - len(s.split(';')))])] if i == 'm3' else [i, s] for i, s in b]


T = dict(ins2=t_ins2, swap23=t_swap23, genlike=t_genlike, lead=t_lead, lead_ok=t_lead, ids=t_ids, l26=t_l26)
SRC_T = {n: __import__('inspect').getsource(f) for n, f in T.items()}
EXTRA = dict(
    boom="save([[r[0], 'broken'] for r in body])\nraise RuntimeError('boom: module failed on purpose')\n",
    sleepy=("b = [[i, ';'.join(s.split(';')[:1] + ['S'] + s.split(';')[1:])] if i == 'm0' else [i, s] for i, s in body]\n"
            "save(b)\nsys.stdout.flush()\ntime.sleep(6)\nopen(os.path.join(W, 'late_' + NAME + '.txt'), 'w').write('1')\n"),
    noop="pass\n")


def module_source(name):
    src = PRELUDE.format(name=name)
    if name in T:
        fn = T[name].__name__
        src += SRC_T[name] + f'\nsave({fn}([tuple(r) for r in body]))\nprint(NAME, "done", flush=True)\n'
    else:
        src += EXTRA[name]
    return src


def csv_bytes(rows):
    f = io.StringIO()
    w = csv.writer(f, lineterminator='\n')
    w.writerow(['molecule_id', 'smiles'])
    w.writerows(rows)
    return f.getvalue().encode('utf-8')


def apply(names, rows=None):
    b = [list(r) for r in (rows or INITIAL)]
    for n in names:
        b = T[n]([tuple(r) for r in b])
    return b


def mod(name, **kw):
    d = dict(name=name, kind='file', path=f'{name}.py', budget_s=60, end_h=8.9, min_s=0, leader=False, last=False)
    d.update(kw)
    return d


class Runner:
    def __init__(self, tmp):
        self.tmp, self.results = Path(tmp), []

    def check(self, case, mode, what, ok, detail=''):
        self.results.append(dict(case=case, mode=mode, check=what, ok=bool(ok), detail=str(detail)[:300]))
        print(f"  [{'PASS' if ok else 'FAIL'}] {case}/{mode}: {what}" + (f' -- {detail}' if detail and not ok else ''), flush=True)

    def run(self, case, mode, mods, pin=None, ol_run=None, tamper=(), nb_t0=None, env_rerun=False, no_manifest=False,
            no_sub=False, reorder=None):
        root = self.tmp / f'{case}_{mode}'
        src, ds, work = root / 'src', root / 'input' / 'casmi26-own-layers', root / 'working'
        for d in (src, work):
            d.mkdir(parents=True, exist_ok=True)
        for m in mods:
            (src / m['path']).write_text(module_source(m['name']), encoding='utf-8')
        (src / 'spec.json').write_text(json.dumps(dict(dataset='jarturo/casmi26-own-layers-test', modules=mods)), encoding='utf-8')
        sha, man, _ = BD.build(src / 'spec.json', ds, quiet=True)
        if reorder is not None:                      # hand-made manifest (not from build_dataset.py), pinned again
            man = dict(man, modules=[man['modules'][k] for k in reorder])
            raw = (json.dumps(man, indent=1) + '\n').encode('ascii')
            (ds / 'manifest.json').write_bytes(raw)
            sha = hashlib.sha256(raw).hexdigest()
        for fname, extra in tamper:
            with open(ds / fname, 'ab') as fh:
                fh.write(extra)
        if no_manifest:
            (ds / 'manifest.json').unlink()
        if not no_sub:
            (work / 'submission.csv').write_bytes(csv_bytes(INITIAL))
        os.environ['OL_WORK'], os.environ['OL_INPUT'] = str(work), str(root / 'input')
        if env_rerun:
            os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1'
        else:
            os.environ.pop('KAGGLE_IS_COMPETITION_RERUN', None)
        g = dict(IS_RERUN=(mode == 'rerun'), NB_T0=float(nb_t0 if nb_t0 is not None else time.time()))
        cell = LOADER.replace('__OL_MANIFEST_SHA__', repr(pin or sha)).replace('__OL_RUN__', repr(ol_run))
        out, raised, t = io.StringIO(), None, time.time()
        with contextlib.redirect_stdout(out):
            try:
                exec(compile(cell, 'own_layers_loader', 'exec'), g)
            except BaseException as e:
                raised = e
        os.environ.pop('KAGGLE_IS_COMPETITION_RERUN', None)
        rp = work / 'own_layers_report.json'
        res = dict(raised=raised, stdout=out.getvalue(), work=work, seconds=time.time() - t, sha=sha, g=g,
                   report=json.loads(rp.read_text()) if rp.is_file() else None,
                   loader=json.loads((work / 'own_layers_loader.json').read_text()) if (work / 'own_layers_loader.json').is_file() else None,
                   sub=(work / 'submission.csv').read_bytes() if (work / 'submission.csv').is_file() else None)
        print(f'  -- {case}/{mode}: {res["seconds"]:.2f} s, raised={type(raised).__name__ if raised else None}', flush=True)
        for line in res['stdout'].splitlines():
            if line.startswith('OWN_LAYERS') or line.startswith('[own_layers]'):
                print('     ' + line[:260], flush=True)
        return res

    def loud(self, case, mode, res, should_fail, names=()):
        """commit: raises RuntimeError naming the failures iff something failed; rerun: never raises."""
        if mode == 'commit' and should_fail:
            ok = isinstance(res['raised'], RuntimeError) and all(n in str(res['raised']) for n in names)
            self.check(case, mode, f'cell raises RuntimeError naming {list(names)}', ok, repr(res['raised']))
        else:
            self.check(case, mode, 'cell does not raise', res['raised'] is None, repr(res['raised']))

    def statuses(self, res):
        return [(m['name'], m['status']) for m in (res['report'] or {}).get('modules', [])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tmp', required=True)
    ap.add_argument('--run-dir', required=True)
    a = ap.parse_args()
    tmp = Path(a.tmp)
    assert not tmp.exists() or not any(tmp.iterdir()), 'use a new, empty temporary folder'
    R = Runner(tmp)
    t_all = time.time()
    modes = ('commit', 'rerun')
    sleepy_started = []

    print('== 1. success: ins2, swap23, genlike (last); order, final content, per-module copies, report, injection')
    for mode in modes:
        r = R.run('success', mode, [mod('ins2'), mod('swap23'), mod('genlike', last=True)])
        R.loud('success', mode, r, False)
        R.check('success', mode, 'final submission = genlike(swap23(ins2(initial)))', r['sub'] == csv_bytes(apply(['ins2', 'swap23', 'genlike'])))
        pre = {n: (r['work'] / f'submission_pre_own_{n}.csv').read_bytes() for n in ('ins2', 'swap23', 'genlike')}
        R.check('success', mode, 'copy before each module = state before it',
                pre['ins2'] == csv_bytes(INITIAL) and pre['swap23'] == csv_bytes(apply(['ins2'])) and pre['genlike'] == csv_bytes(apply(['ins2', 'swap23'])))
        R.check('success', mode, 'report: manifest order, all ok', R.statuses(r) == [('ins2', 'ok'), ('swap23', 'ok'), ('genlike', 'ok')], R.statuses(r))
        lc = [m.get('lists_changed') for m in r['report']['modules']]
        R.check('success', mode, 'report: lists changed 2/5/1', lc == [2, 5, 1], lc)
        R.check('success', mode, 'report: rerun flag', r['report']['rerun'] == (mode == 'rerun'), r['report']['rerun'])
        gl = json.loads((r['work'] / 'globals_ins2.json').read_text())
        R.check('success', mode, 'module sees IS_RERUN of the notebook', gl['IS_RERUN'] is (mode == 'rerun'), gl)
        R.check('success', mode, 'module sees NB_T0 of the notebook (exact)', gl['NB_T0'] == r['g']['NB_T0'], (gl['NB_T0'], r['g']['NB_T0']))
        cap = r['report']['modules'][0]['cap_s']
        R.check('success', mode, 'OL_DEADLINE = start + cap (+-5 s)', abs(gl['OL_DEADLINE'] - (r['g']['NB_T0'] + cap)) < 5, (gl['OL_DEADLINE'], cap))
        R.check('success', mode, 'module cwd = working directory', os.path.normcase(os.path.realpath(gl['cwd'])) == os.path.normcase(os.path.realpath(r['work'])), gl['cwd'])
        R.check('success', mode, 'no loader error file', r['loader'] is None, r['loader'])

    print('== 2. failure with restoration: ins2, boom, swap23')
    for mode in modes:
        r = R.run('failure', mode, [mod('ins2'), mod('boom'), mod('swap23')])
        R.loud('failure', mode, r, True, ['boom'])
        st = R.statuses(r)
        R.check('failure', mode, 'boom failed, the others ok', st == [('ins2', 'ok'), ('boom', 'failed'), ('swap23', 'ok')], st)
        b = r['report']['modules'][1]
        R.check('failure', mode, 'boom: exit code 1, restored', b.get('exit_code') == 1 and b.get('restored') is True, b)
        R.check('failure', mode, 'the module after it still ran on the restored file', r['sub'] == csv_bytes(apply(['ins2', 'swap23'])))
        R.check('failure', mode, 'copy before swap23 = byte-for-byte state before boom',
                (r['work'] / 'submission_pre_own_swap23.csv').read_bytes() == (r['work'] / 'submission_pre_own_boom.csv').read_bytes() == csv_bytes(apply(['ins2'])))
        R.check('failure', mode, 'module log kept', 'boom: module failed on purpose' in (r['work'] / 'casmi26_own_boom.log').read_text(errors='replace'))

    print('== 3. pinned manifest sha256 does not match')
    for mode in modes:
        r = R.run('manifest_sha', mode, [mod('ins2')], pin='0' * 64)
        R.loud('manifest_sha', mode, r, True, ['loader'])
        R.check('manifest_sha', mode, 'nothing ran, submission unchanged byte for byte',
                not (r['work'] / 'ran_ins2.txt').exists() and r['sub'] == csv_bytes(INITIAL) and r['report'] is None)
        R.check('manifest_sha', mode, 'loader error recorded (JSON)', r['loader'] and 'pinned manifest.json not found' in r['loader']['loader_error'], r['loader'])

    print('== 4. a module file does not match its sha256 in the manifest')
    for mode in modes:
        r = R.run('module_sha', mode, [mod('ins2'), mod('swap23')], tamper=[('swap23.py', b'\n# changed after the build\n')])
        R.loud('module_sha', mode, r, True, ['swap23'])
        R.check('module_sha', mode, 'swap23 not executed, ins2 kept',
                not (r['work'] / 'ran_swap23.txt').exists() and r['sub'] == csv_bytes(apply(['ins2'])), R.statuses(r))
        R.check('module_sha', mode, 'error names the sha256', 'sha256' in r['report']['modules'][1].get('error', ''), r['report']['modules'][1])

    print('== 4b. the runner does not match its sha256 in the manifest')
    for mode in modes:
        r = R.run('runner_sha', mode, [mod('ins2')], tamper=[(BD.RUNNER_FILE, b'\n# changed\n')])
        R.loud('runner_sha', mode, r, True, ['loader'])
        R.check('runner_sha', mode, 'nothing ran, submission unchanged',
                not (r['work'] / 'ran_ins2.txt').exists() and r['sub'] == csv_bytes(INITIAL) and r['report'] is None)

    print('== 5. manifest absent (dataset not mounted)')
    for mode in modes:
        r = R.run('no_manifest', mode, [mod('ins2')], no_manifest=True)
        R.loud('no_manifest', mode, r, True, ['loader'])
        R.check('no_manifest', mode, 'nothing ran, submission unchanged', r['sub'] == csv_bytes(INITIAL) and r['report'] is None)

    print('== 6. time cap: sleepy (cap 2 s, writes, then sleeps 6 s), then ins2')
    for mode in modes:
        sleepy_started.append(time.time())
        r = R.run('time_cap', mode, [mod('sleepy', budget_s=2), mod('ins2')])
        R.loud('time_cap', mode, r, True, ['sleepy'])
        s = r['report']['modules'][0]
        R.check('time_cap', mode, 'sleepy stopped at the cap (<= 2 s + 3 s start/kill margin), restored',
                s.get('timed_out') is True and s.get('restored') is True and s['seconds'] <= 5.0, s)
        R.check('time_cap', mode, 'ins2 ran after it on the restored file', r['sub'] == csv_bytes(apply(['ins2'])), R.statuses(r))

    print('== 7. no time left: ins2 ends at 1 h, notebook started 1 h ago (min 30 s); swap23 ends at 8.9 h')
    for mode in modes:
        r = R.run('no_time', mode, [mod('ins2', end_h=1.0, min_s=30), mod('swap23')], nb_t0=time.time() - 3600)
        R.loud('no_time', mode, r, True, ['ins2'])
        R.check('no_time', mode, 'ins2 did not start, swap23 ran',
                not (r['work'] / 'ran_ins2.txt').exists() and r['sub'] == csv_bytes(apply(['swap23'])), R.statuses(r))
        R.check('no_time', mode, "error 'no time left'", 'no time left' in r['report']['modules'][0].get('error', ''), r['report']['modules'][0])

    print('== 8. validator: leader moved, ids changed, list of 26; leader moved where the manifest allows it')
    for mode in modes:
        r = R.run('validator', mode, [mod('lead'), mod('ids'), mod('l26'), mod('lead_ok', leader=True)])
        R.loud('validator', mode, r, True, ['lead', 'ids', 'l26'])
        st = R.statuses(r)
        R.check('validator', mode, 'lead/ids/l26 rejected, lead_ok accepted',
                st == [('lead', 'failed'), ('ids', 'failed'), ('l26', 'failed'), ('lead_ok', 'ok')], st)
        errs = [m.get('error', '') for m in r['report']['modules'][:3]]
        R.check('validator', mode, 'errors: leader changed / molecule ids changed / 26 candidates',
                'leader changed' in errs[0] and 'molecule ids changed' in errs[1] and '26 candidates' in errs[2], errs)
        R.check('validator', mode, 'final = lead_ok(initial): each rejected module restored', r['sub'] == csv_bytes(apply(['lead_ok'])))

    print('== 9. OL_RUN selection: subset, manifest order kept, unknown name')
    three = [mod('ins2'), mod('swap23'), mod('genlike', last=True)]
    for mode in modes:
        r = R.run('select_subset', mode, three, ol_run=['swap23'])
        R.loud('select_subset', mode, r, False)
        R.check('select_subset', mode, 'only swap23 ran', R.statuses(r) == [('swap23', 'ok')] and r['sub'] == csv_bytes(apply(['swap23'])) and not (r['work'] / 'ran_ins2.txt').exists(), R.statuses(r))
        r = R.run('select_order', mode, three, ol_run=['genlike', 'ins2'])
        R.loud('select_order', mode, r, False)
        R.check('select_order', mode, 'manifest order, not OL_RUN order (GEN last)', R.statuses(r) == [('ins2', 'ok'), ('genlike', 'ok')], R.statuses(r))
        r = R.run('select_unknown', mode, three, ol_run=['nope'])
        R.loud('select_unknown', mode, r, True, ['manifest'])
        R.check('select_unknown', mode, 'nothing ran, submission unchanged', r['sub'] == csv_bytes(INITIAL) and r['report']['modules'] == [], r['report'].get('error'))

    print('== 10. rerun detected from KAGGLE_IS_COMPETITION_RERUN even when the notebook says IS_RERUN=False')
    r = R.run('env_rerun', 'commit', [mod('boom')], env_rerun=True)
    R.check('env_rerun', 'commit', 'cell does not raise (rerun)', r['raised'] is None, repr(r['raised']))
    gl = json.loads((r['work'] / 'globals_boom.json').read_text())
    R.check('env_rerun', 'commit', 'module sees IS_RERUN=True', gl['IS_RERUN'] is True, gl)
    R.check('env_rerun', 'commit', 'restored', r['sub'] == csv_bytes(INITIAL))

    print('== 11. GEN (last) not last')
    try:
        root = tmp / 'gen_not_last_build'
        root.mkdir(parents=True)
        for n in ('genlike', 'ins2'):
            (root / f'{n}.py').write_text(module_source(n), encoding='utf-8')
        (root / 'spec.json').write_text(json.dumps(dict(dataset='jarturo/x', modules=[mod('genlike', last=True), mod('ins2')])))
        BD.build(root / 'spec.json', root / 'out', quiet=True)
        R.check('gen_not_last', 'build', 'build_dataset.py refuses', False, 'it built')
    except AssertionError as e:
        R.check('gen_not_last', 'build', 'build_dataset.py refuses', 'last' in str(e), e)
    for mode in modes:
        r = R.run('gen_not_last', mode, [mod('ins2'), mod('genlike', last=True)], reorder=[1, 0])
        R.loud('gen_not_last', mode, r, True, ['manifest'])
        R.check('gen_not_last', mode, 'runner refuses a hand-made manifest, nothing ran',
                r['report']['modules'] == [] and 'last' in r['report'].get('error', '') and r['sub'] == csv_bytes(INITIAL), r['report'].get('error'))

    print('== 12. submission.csv absent')
    for mode in modes:
        r = R.run('no_submission', mode, [mod('ins2')], no_sub=True)
        R.loud('no_submission', mode, r, True, ['loader'])
        R.check('no_submission', mode, 'nothing ran, no file created', r['sub'] is None and not (r['work'] / 'ran_ins2.txt').exists())

    print('== 13. build_dataset.py is deterministic')
    d = tmp / 'determinism'
    d.mkdir()
    for n in ('ins2', 'swap23'):
        (d / f'{n}.py').write_text(module_source(n), encoding='utf-8')
    (d / 'spec.json').write_text(json.dumps(dict(dataset='jarturo/x', modules=[mod('ins2'), mod('swap23')])))
    s1, _, _ = BD.build(d / 'spec.json', d / 'a', quiet=True)
    s2, _, _ = BD.build(d / 'spec.json', d / 'b', quiet=True)
    same = all((d / 'a' / p.name).read_bytes() == p.read_bytes() for p in (d / 'b').iterdir())
    R.check('determinism', 'build', 'same spec -> same manifest sha256 and same files', s1 == s2 and same, (s1, s2))
    _, _, diff = BD.build(d / 'spec.json', d / 'a', check=True, quiet=True)
    R.check('determinism', 'build', '--check finds no difference', diff == [], diff)

    print('== 6b. the stopped modules never wrote after their cap (late marker absent 8 s after their start)')
    wait = max(0.0, sleepy_started[-1] + 8.0 - time.time())
    time.sleep(wait)
    for mode in modes:
        late = (tmp / f'time_cap_{mode}' / 'working' / 'late_sleepy.txt').exists()
        R.check('time_cap', mode, 'sleepy process was killed (no late marker)', not late)

    # ---- size of the cell (filled as build.py --own-layers fills it)
    sizes = {}
    for label, run in (('OL_RUN=None', None), ("OL_RUN=['gen']", ['gen'])):
        cell = LOADER.replace('__OL_MANIFEST_SHA__', repr('0' * 64)).replace('__OL_RUN__', repr(run))
        enc = json.dumps({'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': cell}, ensure_ascii=False).encode('utf-8')
        sizes[label] = dict(source_utf8=len(cell.encode('utf-8')), cell_json=len(enc), notebook_delta=len(enc) + 2)
    print('== loader cell size:', json.dumps(sizes))

    n_ok = sum(x['ok'] for x in R.results)
    summary = dict(passed=n_ok, total=len(R.results), failed=[x for x in R.results if not x['ok']], seconds=round(time.time() - t_all, 1),
                   loader_sizes=sizes, platform=sys.platform, python=sys.version.split()[0])
    Path(a.run_dir).mkdir(parents=True, exist_ok=True)
    (Path(a.run_dir) / 'test_results.json').write_text(json.dumps(dict(summary=summary, checks=R.results), indent=1), encoding='utf-8')
    print(f'== TOTAL: {n_ok}/{len(R.results)} checks passed in {summary["seconds"]} s ({sys.platform}, Python {summary["python"]})')
    sys.exit(0 if n_ok == len(R.results) else 1)


if __name__ == '__main__':
    main()
