# ── Stage 7b: P5 Tail Transformable-First Engine-1 Recall Expansion (Ranks 3-25, Ranks 1-2 Locked) ──
import csv as _p5_csv, hashlib as _p5_hashlib, json as _p5_json, os as _p5_os, shutil as _p5_shutil, signal as _p5_signal
import subprocess as _p5_sp, sys as _p5_sys, time as _p5_time, traceback as _p5_tb
from pathlib import Path as _P5_Path

_P5_VERSION = '1.0.1'
_P5_RDKIT = '2026.03.3'
_P5_BUDGET_S = float(globals().get('P5_TAIL_BUDGET_S', 5400.0))
_P5_FAST_BUDGET_S = 1800.0
_P5_SESSION_S = float(globals().get('P5_TAIL_SESSION_S', 8.6 * 3600))
_P5_MERGE_S = 900.0
_P5_CAP = 25
_P5_RUNNER = '"""P5 tail runner (H-A-130 s5), version 1.0.0 - the Engine 1 rerun behind the p5tail cell (scripts/build_p5tail_v1.py embeds\nthis file byte for byte; the cell writes it next to the notebook and runs it in its own process).\nIt executes the pinned frozen 0.465 pipeline (the parent\'s p2s_code/frozen_0465.ipynb, sha256 checked) code cells 2..38 in one\nscope from a fresh working directory - skipping cell 28 (read-only observer), 32 (Engine 2 subprocess) and 34 (PubChem\nsubprocess), whose outputs Engine 1 does not read (the H-A-130 s3/s4 replays) - and then the unchanged Engine 1 cell 39 once,\nwith ONE change: the analog list handed to Engine.generate is reordered \'transformable first\' (H-A-130 s4 arm P5 =\nscripts/h130_s4_e1_container_v1.py 1.1.0 reorder): analogs with sim >= gen_min_sim whose mass gap to the query has a\ncasmi.derive.matching_transforms combination (<= 2 steps, tol = max(gen_tol_da, target * ppm_win * 1e-6)) first, then the other\neligible analogs, then the rest, original order kept inside each group. gen_n_analog 6 and gen_max_total 150 are unchanged\n(asserted, config compared before/after) and the analog list used for features is not reordered (the engine keeps its own list).\nOutput (JSON, temp file + replace): per molecule the P5 Engine 1 BASE list (top 60 after the pool-popularity re-rank) as rows\n[smiles, engine key, generated flag (form \'|gen\'), new flag], the P6 parent set (first 6 eligible analogs in the original order),\nthe P5 parents, and the generated products [key, smiles, parent sid]. \'new\' = a BASE row whose key was generated from a parent\noutside the P6 parent set; the P6 generated list is the prefix of the P5 one (H-A-130 s4 verify: 173/173, 400/400), so these\nare exactly the candidates the parent never generated.\nUsage: python -B p5tail_runner.py <frozen.ipynb> <frozen sha256> <fresh work dir> <out.json>\nEnv (local replays only): P5TAIL_THREADS=n sets os.cpu_count and torch threads like the s3/s4 containers.\n"""\nimport hashlib\nimport json\nimport os\nimport sys\nimport time\nfrom pathlib import Path\n\nVERSION = \'1.0.0\'\nSKIP = (28, 32, 34)\nLAST = 39\n\n\ndef p5_order(analogs, min_sim, n_parent, transformable):\n    """\'Transformable first\' order of the analog list (P5). Returns (new list, P6 parents, P5 parents, n transformable)."""\n    el = [a for a in analogs if a[1] >= min_sim]\n    rest = [a for a in analogs if a[1] < min_sim]\n    tr = [bool(transformable(a)) for a in el]\n    new = [a for a, t in zip(el, tr) if t] + [a for a, t in zip(el, tr) if not t] + rest\n    p6 = [int(a[0]) for a in el][:n_parent]\n    p5 = [int(a[0]) for a in new if a[1] >= min_sim][:n_parent]\n    return new, p6, p5, int(sum(tr))\n\n\ndef new_keys(gen, p6):\n    """Keys generated from a parent outside the P6 parent set."""\n    s = set(int(x) for x in p6)\n    return {str(k) for k, _, p in gen if int(p) not in s}\n\n\ndef sha(p):\n    h = hashlib.sha256()\n    with Path(p).open(\'rb\') as f:\n        for b in iter(lambda: f.read(8 << 20), b\'\'):\n            h.update(b)\n    return h.hexdigest()\n\n\ndef main(argv):\n    t_start = time.time()\n    src, expected, wd, out = Path(argv[1]), argv[2], Path(argv[3]), Path(argv[4])\n    assert sha(src) == expected, \'P5TAIL: frozen pipeline source differs\'\n    assert not wd.exists() and not out.exists(), \'P5TAIL: fresh work dir and output required\'\n    threads = os.environ.get(\'P5TAIL_THREADS\')\n    if threads:\n        n_t = int(threads)\n        os.cpu_count = lambda: n_t\n    wd.mkdir(parents=True)\n    os.chdir(wd)\n    import torch\n    if threads:\n        torch.set_num_threads(int(threads))\n    from IPython.display import display\n    scope = {\'__name__\': \'__main__\', \'display\': display}\n    cells = json.loads(src.read_text(encoding=\'utf-8\'))[\'cells\']\n    code39, timings = None, {}\n    for i, c in enumerate(cells):\n        if c[\'cell_type\'] != \'code\' or i > LAST or i in SKIP:\n            continue\n        code = \'\'.join(c[\'source\'])\n        if i == LAST:\n            code39 = code\n            break\n        t = time.time()\n        print(f\'P5TAIL CELL {i} START\', flush=True)\n        exec(compile(code, f\'pipeline_cell_{i}\', \'exec\'), scope)\n        timings[str(i)] = round(time.time() - t, 1)\n        print(f\'P5TAIL CELL {i} DONE {timings[str(i)]}\', flush=True)\n    assert code39 is not None and \'BASE[mid] = (smis, keys, lib_max, scs, forms)\' in code39, \'P5TAIL: Engine 1 cell differs\'\n    import dataclasses\n    E, L, V0 = scope[\'E\'], scope[\'L\'], scope[\'V\']\n    ecfg = E.cfg\n    cfg0 = dataclasses.asdict(ecfg)\n    assert ecfg.generate and (ecfg.gen_n_analog, ecfg.gen_max_total) == (6, 150), (\'P5TAIL: generator setting\', cfg0)\n    from casmi import derive as dmod\n    orig_generate = E.generate\n    G = {}\n\n    def p5_generate(analogs, target, exclude_keys):\n        tol = max(ecfg.gen_tol_da, target * ecfg.ppm_win * 1e-6)\n\n        def transformable(a):\n            return dmod.matching_transforms(target - float(L.struct_mass[a[0]]), tol, 2)\n        new, p6, p5, n_tr = p5_order(analogs, ecfg.gen_min_sim, ecfg.gen_n_analog, transformable)\n        res = orig_generate(new, target, exclude_keys)\n        G.update(called=True, p6=p6, p5=p5, n_tr=n_tr, gen=[[str(g[\'key\']), str(g[\'smiles\']), int(g[\'parent\'])] for g in res])\n        return res\n    E.generate = p5_generate\n    REC = {}\n\n    class _V:\n        """Pass-through around the engine wrapper: same return value, records the generate step of each molecule."""\n        def __init__(self, v):\n            object.__setattr__(self, \'_v\', v)\n\n        def __getattr__(self, n):\n            return getattr(object.__getattribute__(self, \'_v\'), n)\n\n        def run(self, *a, **k):\n            G.clear()\n            try:\n                return object.__getattribute__(self, \'_v\').run(*a, **k)\n            finally:\n                REC[str(scope.get(\'mid\'))] = dict(G)\n    scope[\'V\'] = _V(V0)\n    t = time.time()\n    print(\'P5TAIL CELL 39 START (P5 order)\', flush=True)\n    exec(compile(code39, \'pipeline_cell_39_p5\', \'exec\'), scope)\n    timings[\'39\'] = round(time.time() - t, 1)\n    print(f\'P5TAIL CELL 39 DONE {timings["39"]}\', flush=True)\n    assert dataclasses.asdict(ecfg) == cfg0, \'P5TAIL: engine config changed\'\n    BASE = scope[\'BASE\']\n    mols, n_new_rows, n_changed = {}, 0, 0\n    for mid, v in BASE.items():\n        smis, keys, _, _, forms = v\n        r = REC.get(str(mid), {})\n        nk = new_keys(r.get(\'gen\', []), r.get(\'p6\', []))\n        rows = []\n        for s, k, f in zip(smis, keys, forms):\n            isg = str(f).endswith(\'|gen\')\n            rows.append([str(s), str(k), int(isg), int(str(k) in nk)])\n        n_new_rows += sum(x[3] for x in rows)\n        n_changed += int(r.get(\'p6\', [])[:6] != r.get(\'p5\', [])[:6])\n        mols[str(mid)] = dict(base=rows, p6=r.get(\'p6\', []), p5=r.get(\'p5\', []), n_tr=r.get(\'n_tr\'), gen=r.get(\'gen\', []),\n                              called=bool(r.get(\'called\')))\n    res = dict(version=VERSION, runner_sha256=sha(__file__), frozen_sha256=expected, is_rerun=bool(scope.get(\'IS_RERUN\')),\n               dev=str(scope.get(\'dev\')), n_err=int(scope.get(\'n_err\', -1)), molecules=len(mols), new_rows=n_new_rows,\n               parents_changed=n_changed, timings=timings, wall_s=round(time.time() - t_start, 1),\n               cfg={k: cfg0[k] for k in (\'generate\', \'gen_n_analog\', \'gen_max_total\', \'gen_min_sim\', \'gen_tol_da\', \'ppm_win\')},\n               molecules_data=mols)\n    tmp = Path(str(out) + \'.tmp\')\n    tmp.write_text(json.dumps(res), encoding=\'utf-8\')\n    os.replace(tmp, out)\n    print(\'P5TAIL RUNNER DONE\', json.dumps({k: res[k] for k in (\'molecules\', \'new_rows\', \'parents_changed\', \'n_err\', \'is_rerun\',\n                                                                \'dev\', \'wall_s\')}), flush=True)\n\n\nif __name__ == \'__main__\':\n    main(sys.argv)\n'
_P5_RUNNER_SHA256 = '39c0d4c0271b26c199f4831ec56921c9fbe3f609deade013d631d4ab4ed81df2'
_p5_ids = {}


def _p5_rdkit():
    import rdkit
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    if rdkit.__version__ != _P5_RDKIT:
        raise RuntimeError(f'p5tail: RDKit {rdkit.__version__} is not the metric version {_P5_RDKIT}')
    return Chem, rdMolStandardize.TautomerEnumerator(), rdkit.__version__


def _p5_identity(s, chem, taut):
    """Metric identity: (heavy-atom composition, tautomer-canonical InChIKey14 without stereo)."""
    s = s.strip()
    if s in _p5_ids:
        return _p5_ids[s]
    v = None
    try:
        m = chem.MolFromSmiles(s)
        if m is not None:
            comp = {}
            for a in m.GetAtoms():
                if a.GetSymbol() != 'H':
                    comp[a.GetSymbol()] = comp.get(a.GetSymbol(), 0) + 1
            chem.RemoveStereochemistry(m)
            k = chem.MolToInchiKey(taut.Canonicalize(m))[:14]
            if k:
                v = (tuple(sorted(comp.items())), k)
    except Exception:
        v = None
    _p5_ids[s] = v
    return v


def _p5_tail(raw, b5, ident, cap=_P5_CAP):
    """Insert new P5 Engine-1 candidates at tail rank 2+j (ranks 3..cap), strictly locking Ranks 1-2."""
    toks = raw.split(';')
    if len(toks) < 2 or any(not t.strip() for t in toks):
        return raw, []
    last = max((i for i, (_, n) in enumerate(b5) if n), default=-1)
    if last < 0:
        return raw, []
    top = {ident(t) for t in toks[:2]} - {None}
    have = None
    out, ins, j = list(toks), [], 0
    for smi, is_new in b5[:last + 1]:
        k = ident(smi)
        if k is not None and k in top:
            continue
        j += 1
        rank = 2 + j
        if rank > cap:
            break
        if not is_new or k is None:
            continue
        if have is None:
            have = {ident(t) for t in toks} - {None}
        if k in have:
            continue
        pos = min(rank, len(out) + 1)
        out.insert(pos - 1, smi)
        have.add(k)
        ins.append((pos, smi))
    if not ins:
        return raw, []
    return ';'.join(out[:cap]), ins


def _p5_check(old, new, ins, allowed, ident, cap=_P5_CAP):
    """Assert Ranks 1-2 lock, parent order preservation, cap, and unique metric identity."""
    og, ng = old.split(';'), new.split(';')
    assert len(og) >= 2 and ng[:2] == og[:2], 'p5tail: rank 1-2 changed'
    assert 0 < len(ng) <= cap and all(t.strip() for t in ng), 'p5tail: list length or empty guess'
    pos = [p for p, _ in ins]
    assert ins and pos == sorted(set(pos)) and pos[0] >= 3 and pos[-1] <= len(ng), 'p5tail: insertion positions'
    assert all(ng[p - 1] == s and s in allowed for p, s in ins), 'p5tail: inserted guess is not a new P5 row at its position'
    rest = [t for i, t in enumerate(ng, 1) if i not in set(pos)]
    assert rest == og[:len(rest)], 'p5tail: parent guesses reordered'
    assert len(ng) == min(cap, len(og) + len(ins)), 'p5tail: list length differs'
    ks = [ident(t) for t in ng]
    for _, s in ins:
        k = ident(s)
        assert k is not None and ks.count(k) == 1, 'p5tail: inserted identity duplicated'


def _p5_read(path):
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(_p5_csv.DictReader(f))
    assert rows and all(list(r) == ['molecule_id', 'smiles'] and r['smiles'] is not None for r in rows), \
        'p5tail: unexpected submission columns or a malformed row'
    ids = [r['molecule_id'] for r in rows]
    assert len(ids) == len(set(ids)), 'p5tail: duplicate molecule_id'
    assert all(r['smiles'].strip() for r in rows), 'p5tail: empty guess list'
    return ids, {r['molecule_id']: r['smiles'] for r in rows}


def _p5_write(path, ids, lists):
    tmp = str(path) + '.p5'
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        wr = _p5_csv.writer(f, lineterminator='\n')
        wr.writerow(['molecule_id', 'smiles'])
        for m in ids:
            wr.writerow([m, lists[m]])
    return tmp


def _p5_runner_defs():
    ns = {'__name__': 'p5tail_runner_defs'}
    exec(compile(_P5_RUNNER, 'p5tail_runner', 'exec'), ns)
    return ns


def _p5_selftest(ident):
    nan_ident = lambda _: None
    assert ident('CCO') == ident('OCC') == ((('C', 2), ('O', 1)), 'LFQSCWFLJHTTHZ'), 'p5tail selftest: identity'
    raw = 'CCO;CCN;CCC;CCCC;CCCCC'
    b5 = [('CCN', False), ('c1ccccc1', True), ('OCC', True), ('CCC', False), ('CC(C)C', True), ('CCCl', False)]
    new, ins = _p5_tail(raw, b5, ident)
    assert (new, ins) == ('CCO;CCN;c1ccccc1;CCC;CC(C)C;CCCC;CCCCC', [(3, 'c1ccccc1'), (5, 'CC(C)C')]), (new, ins)
    _p5_check(raw, new, ins, {'c1ccccc1', 'OCC', 'CC(C)C'}, ident)
    full = ';'.join('C' * i for i in range(1, 26))
    new, ins = _p5_tail(full, [('c1ccccc1', True)], ident)
    assert ins == [(3, 'c1ccccc1')] and new.split(';')[:3] == ['C', 'CC', 'c1ccccc1'] and len(new.split(';')) == 25 \
        and new.split(';')[-1] == 'C' * 24, 'p5tail selftest: cap'
    _p5_check(full, new, ins, {'c1ccccc1'}, ident)
    far = [('C' * i + 'O', False) for i in range(1, 24)] + [('c1ccccc1', True)]
    assert _p5_tail(full, far, ident) == (full, []), 'p5tail selftest: rank beyond 25'
    assert _p5_tail(raw, [('CCCC', True), ('C1CC', True), ('[CH2]', False)], ident) == (raw, []), 'present / no identity'
    assert _p5_tail('CCO', [('c1ccccc1', True)], ident) == ('CCO', []), 'p5tail selftest: short list'
    assert _p5_tail('CCO;CCN', [('c1ccccc1', True)], ident) == ('CCO;CCN;c1ccccc1', [(3, 'c1ccccc1')]), 'short append'
    assert _p5_tail(raw, [('c1ccccc1', True)], nan_ident) == (raw, []), 'uncomputable identity skipped'
    rd = _p5_runner_defs()
    an = [(1, .9, 0, 0), (2, .8, 0, 0), (3, .7, 0, 0), (4, .6, 0, 0), (5, .5, 0, 0), (6, .4, 0, 0), (7, .35, 0, 0), (8, .32, 0, 0),
          (9, .2, 0, 0)]
    order, p6, p5, n_tr = rd['p5_order'](an, 0.3, 6, lambda a: a[0] in (3, 7, 8, 9))
    assert [a[0] for a in order] == [3, 7, 8, 1, 2, 4, 5, 6, 9] and p6 == [1, 2, 3, 4, 5, 6] and p5 == [3, 7, 8, 1, 2, 4] \
        and n_tr == 3, 'p5tail selftest: P5 order'
    assert rd['new_keys']([['a', 's', 3], ['b', 's', 7], ['c', 's', 8]], p6) == {'b', 'c'}, 'p5tail selftest: new keys'
    return 'passed'


def _p5_rerun(deadline, root):
    root = _P5_Path(root)
    code, out, log = root / 'p5tail_runner.py', root / 'p5tail_e1.json', root / 'p5tail_runner.log'
    work = _P5_Path('/tmp') / f'p5tail_e1_{_p5_os.getpid()}_{int(_p5_time.time())}'
    out.unlink(missing_ok=True)
    assert not out.exists() and not work.exists(), 'p5tail: Engine 1 output or work folder exists already'
    code.write_bytes(_P5_RUNNER.encode('utf-8'))
    assert _p5_hashlib.sha256(code.read_bytes()).hexdigest() == _P5_RUNNER_SHA256, 'p5tail: runner source differs'
    left = deadline - _p5_time.monotonic()
    if left < 120:
        raise TimeoutError('p5tail: no time left for the Engine 1 rerun')
    env = {**_p5_os.environ, 'PYTHONHASHSEED': '0', 'PYTHONUNBUFFERED': '1'}
    env.pop('INC_PANEL', None)
    try:
        with open(log, 'w') as fh:
            kw = dict(start_new_session=True) if _p5_os.name == 'posix' else {}
            proc = _p5_sp.Popen([_p5_sys.executable, '-B', str(code), str(FROZEN), FROZEN_SHA256, str(work), str(out)],
                                cwd=str(root), env=env, stdout=fh, stderr=_p5_sp.STDOUT, **kw)
            try:
                rc = proc.wait(timeout=left)
            except _p5_sp.TimeoutExpired:
                try:
                    if hasattr(_p5_os, 'killpg'):
                        _p5_os.killpg(proc.pid, _p5_signal.SIGKILL)
                    else:
                        proc.kill()
                finally:
                    proc.wait()
                raise TimeoutError('p5tail: Engine 1 rerun passed its deadline (process group killed)')
    finally:
        _p5_shutil.rmtree(work, ignore_errors=True)
    if rc != 0:
        raise RuntimeError(f'p5tail: Engine 1 rerun exit code {rc} (log {log})')
    res = _p5_json.loads(out.read_text(encoding='utf-8'))
    assert res.get('runner_sha256') == _P5_RUNNER_SHA256 and res.get('frozen_sha256') == FROZEN_SHA256, \
        'p5tail: runner output provenance differs'
    assert res.get('molecules') == len(res.get('molecules_data') or {}) and \
        (res['cfg'].get('gen_n_analog'), res['cfg'].get('gen_max_total')) == (6, 150), 'p5tail: runner output incomplete'
    return res


def _p5_select(mids, raw, e1, ident, deadline=None):
    data = e1['molecules_data']
    out, n = {}, dict(molecules=len(mids), with_rerun=0, new_rows=0, parents_changed=0, molecules_changed=0, inserted=0,
                      inserted_rank3=0, inserted_rank4_10=0, inserted_rank11_25=0, max_inserted=0)
    for m in mids:
        if deadline is not None and _p5_time.monotonic() > deadline:
            raise TimeoutError('p5tail: time budget exceeded in the merge')
        d = data.get(m)
        if d is None:
            out[m] = raw[m]
            continue
        rows = d['base']
        assert isinstance(rows, list) and all(isinstance(r, list) and len(r) == 4 for r in rows), 'p5tail: malformed Engine 1 rows'
        b5 = [(str(r[0]), bool(r[3])) for r in rows]
        allowed = {str(r[0]) for r in rows if r[3]}
        n['with_rerun'] += 1
        n['new_rows'] += len(allowed)
        n['parents_changed'] += int(list(d.get('p6') or [])[:6] != list(d.get('p5') or [])[:6])
        x, ins = _p5_tail(raw[m], b5, ident)
        if ins:
            _p5_check(raw[m], x, ins, allowed, ident)
            n['molecules_changed'] += 1
            n['inserted'] += len(ins)
            n['inserted_rank3'] += sum(1 for p, _ in ins if p == 3)
            n['inserted_rank4_10'] += sum(1 for p, _ in ins if 4 <= p <= 10)
            n['inserted_rank11_25'] += sum(1 for p, _ in ins if p >= 11)
            n['max_inserted'] = max(n['max_inserted'], len(ins))
        else:
            assert x == raw[m], 'p5tail: unchanged list differs'
        out[m] = x
    n['identities'] = len(_p5_ids)
    return out, n


def _p5_tail_stage():
    audit = dict(item='Stage 7b P5 tail (transformable-first Engine 1 recall on ranks 3-25)', cell_version=_P5_VERSION,
                 status='not started', budget_s=_P5_BUDGET_S, rdkit=None, runner_sha256=_P5_RUNNER_SHA256)
    if not globals().get('ENABLE_P5_TAIL', True):
        audit['status'] = 'disabled by ENABLE_P5_TAIL'
        print('[p5tail] disabled by ENABLE_P5_TAIL; v25 submission preserved.')
        return audit
    t0 = _p5_time.monotonic()
    root = _P5_Path(globals().get('ROOT', '/kaggle/working'))
    sub_path = root / 'submission.csv'
    parent_bytes = None
    try:
        chem, taut, audit['rdkit'] = _p5_rdkit()
        ident = lambda s: _p5_identity(s, chem, taut)
        audit['selftest'] = _p5_selftest(ident)
        if not sub_path.is_file():
            audit['status'] = 'skipped: submission.csv absent'
            return audit
        mids, raw = _p5_read(sub_path)
        audit['molecules'] = len(mids)
        session_left = None
        if isinstance(globals().get('NB_T0'), (int, float)):
            session_left = _P5_SESSION_S - (_p5_time.time() - NB_T0)
        if globals().get('PIPELINE_DONE'):
            parent_bytes = sub_path.read_bytes()
            (root / 'submission_pre_p5tail.csv').write_bytes(parent_bytes)
            audit['input_sha256'] = _p5_hashlib.sha256(parent_bytes).hexdigest()
            allow = _P5_BUDGET_S if session_left is None else min(_P5_BUDGET_S, session_left)
            audit['seconds_allowed'] = round(allow, 1)
            if allow < 600:
                raise TimeoutError('p5tail: session-time guard')
            is_rerun = bool(globals().get('IS_RERUN'))
            merge_guard = _P5_MERGE_S if is_rerun else min(120.0, allow * 0.25)
            deadline = t0 + allow
            e1 = _p5_rerun(deadline - merge_guard, root)
            audit['rerun'] = {k: e1.get(k) for k in ('molecules', 'new_rows', 'parents_changed', 'n_err', 'is_rerun', 'dev', 'wall_s', 'timings')}
            if is_rerun:
                assert set(e1['molecules_data']) == set(mids), 'p5tail: Engine 1 rerun molecules differ from submission'
            else:
                assert set(e1['molecules_data']).issubset(set(mids)) and len(e1['molecules_data']) >= 1, 'p5tail: smoke molecules missing from submission'
            assert bool(e1.get('is_rerun')) == is_rerun, 'p5tail: Engine 1 rerun mode differs'
            new_lists, audit['counts'] = _p5_select(mids, raw, e1, ident, deadline)
            if audit['counts']['molecules_changed']:
                tmp_path = _p5_write(sub_path, mids, new_lists)
                mids2, back = _p5_read(tmp_path)
                assert mids2 == mids and back == new_lists, 'p5tail: written file differs'
                tmp_bytes = _P5_Path(tmp_path).read_bytes()
                if _p5_time.monotonic() > deadline:
                    raise TimeoutError('p5tail: time budget exceeded before atomic replace')
                _p5_os.replace(tmp_path, sub_path)
                assert sub_path.read_bytes() == tmp_bytes, 'p5tail: replaced file differs'
            audit.update(status='applied' if audit['counts']['molecules_changed'] else 'applied: nothing to insert, file untouched',
                         output_sha256=_p5_hashlib.sha256(sub_path.read_bytes()).hexdigest())
        elif not globals().get('IS_RERUN'):
            audit['status'] = 'fast commit: self-test only, submission.csv unchanged'
        else:
            audit['status'] = 'parent file kept: no pipeline answer in a scoring run'
    except Exception as exc:
        _p5_tb.print_exc()
        audit.update(status='parent file kept after an error', exception=repr(exc)[:500])
        try:
            if parent_bytes is not None and sub_path.read_bytes() != parent_bytes:
                sub_path.write_bytes(parent_bytes)
                audit['restored_parent_bytes'] = True
            if _p5_os.path.exists(str(sub_path) + '.p5'):
                _p5_os.remove(str(sub_path) + '.p5')
        except Exception as exc2:
            audit['restore_error'] = repr(exc2)[:300]
        print('P5TAIL FAILED', repr(exc)[:300], flush=True)
    audit['total_s'] = round(_p5_time.monotonic() - t0, 1)
    try:
        (root / 'p5tail_audit.json').write_text(_p5_json.dumps(audit, indent=1, default=str), encoding='utf-8')
    except Exception:
        pass
    print('[p5tail]', _p5_json.dumps({k: audit.get(k) for k in ('status', 'rdkit', 'selftest', 'rerun', 'counts', 'total_s', 'exception')}, default=str))
    return audit


if globals().get('_P5_NOTEBOOK_RUN', True) and globals().get('RUN_FR325_AFTER_P5', True):
    P5TAIL_AUDIT = _p5_tail_stage()