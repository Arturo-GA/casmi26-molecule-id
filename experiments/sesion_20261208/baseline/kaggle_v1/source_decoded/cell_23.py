# ── Stage 8c: NPX Learned Natural-Product Likeness (kozykappa 0.505 LB) ────────────────────────
_NPX_ON = bool(globals().get('ENABLE_NPX', True))
_NPX_RANK1 = bool(globals().get('NPX_RANK1', True))
_NPX_LAM = float(globals().get('NPX_LAM', 0.35))
_NPX_GAMMA = float(globals().get('NPX_GAMMA', 1.5))
_NPX_CLIP = float(globals().get('NPX_CLIP', 4.0))
_NPX_LEAD_MAX = float(globals().get('NPX_LEAD_MAX', 0.02))
_NPX_ALT_MIN = float(globals().get('NPX_ALT_MIN', 0.60))
_NPX_ALT_DEPTH = int(globals().get('NPX_ALT_DEPTH', 5))
_NPX_N = int(globals().get('NPX_N_TRAIN', 25000))
_NPX_CAP_S = float(globals().get('NPX_BUDGET_S', 1200.0))
_NPX_SESSION_S = float(globals().get('NPX_SESSION_S', 8.72 * 3600))
_NPX_VERSION = '1.0.0'


def _npx_locate(inp_root, name, *, required=True):
    from pathlib import Path
    if name == 'train.parquet' and 'COMP' in globals():
        cp = Path(globals()['COMP']) / name
        if cp.is_file():
            return cp
    files = sorted(
        (p for p in Path(inp_root).rglob(name) if 'sample_submission' not in p.parts),
        key=lambda p: (name == 'train.parquet' and 'mass-spectra' not in str(p).lower(), len(str(p))),
    )
    if not files:
        if required:
            raise FileNotFoundError(name + ' absent')
        return None
    return files[0]


def npx_featurizer():
    import numpy as np
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors

    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    halogens = {'F', 'Cl', 'Br', 'I'}

    def feats(smi):
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                return None
            Chem.RemoveStereochemistry(mol)
            atoms = [a.GetSymbol() for a in mol.GetAtoms()]
            heavy = max(1, mol.GetNumHeavyAtoms())
            n_c = atoms.count('C')
            desc = [
                Descriptors.MolWt(mol),
                Descriptors.MolLogP(mol),
                Descriptors.TPSA(mol),
                rdMolDescriptors.CalcFractionCSP3(mol),
                rdMolDescriptors.CalcNumRings(mol),
                rdMolDescriptors.CalcNumAromaticRings(mol),
                rdMolDescriptors.CalcNumAliphaticRings(mol),
                rdMolDescriptors.CalcNumHBD(mol),
                rdMolDescriptors.CalcNumHBA(mol),
                rdMolDescriptors.CalcNumAmideBonds(mol),
                rdMolDescriptors.CalcNumRotatableBonds(mol),
                heavy,
                atoms.count('N') / heavy,
                atoms.count('O') / heavy,
                atoms.count('S'),
                sum(a in halogens for a in atoms),
                atoms.count('O') / max(1, n_c),
                atoms.count('N') / max(1, n_c),
                len(Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)),
            ]
            fp = np.asarray(gen.GetCountFingerprintAsNumPy(mol), dtype=np.float32)
            return np.concatenate([fp, np.asarray(desc, dtype=np.float32)])
        except Exception:
            return None

    return feats


def npx_keyer():
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog('rdApp.*')
    cache = {}

    def key(smi):
        if smi not in cache:
            k = None
            try:
                mol = Chem.MolFromSmiles(smi)
                if mol is not None:
                    k = Chem.MolToInchiKey(mol)[:14] or None
            except Exception:
                k = None
            cache[smi] = k
        return cache[smi]

    return key


def npx_train(train_path, inp, n=_NPX_N, deadline=None, seed=0):
    """Fit natural-product likeness classifier and verify held-out AUC + enveda-np-examples gate."""
    import time
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from sklearn.metrics import roc_auc_score

    t0 = time.monotonic()
    npt = _npx_locate(inp, 'natural_products.parquet')
    nat = pd.read_parquet(npt, columns=['ik14', 'smiles']).dropna().drop_duplicates('ik14')

    tbl = pq.read_table(train_path, columns=['ingest_lib', 'inchikey14', 'normalized_smiles'])
    tbl = tbl.filter(pc.is_in(tbl['ingest_lib'], value_set=pa.array(['enveda-180', 'enveda-np-examples'])))
    tr = tbl.to_pandas().drop_duplicates(['ingest_lib', 'inchikey14'])

    syn = tr[(tr['ingest_lib'] == 'enveda-180') & ~tr['inchikey14'].isin(set(nat['ik14']))]
    ex = tr[tr['ingest_lib'] == 'enveda-np-examples']
    nat = nat[~nat['ik14'].isin(set(ex['inchikey14']))]

    rng = np.random.default_rng(seed)
    pos = nat.sample(min(n + 2000, len(nat)), random_state=seed)['smiles'].tolist()
    neg = syn.sample(min(n + 2000, len(syn)), random_state=seed)['normalized_smiles'].tolist()

    feats = npx_featurizer()
    X, y = [], []
    for lab, group in ((1, pos), (0, neg)):
        for s in group:
            f = feats(s)
            if f is not None:
                X.append(f)
                y.append(lab)
            if deadline is not None and len(X) % 2000 == 0 and time.monotonic() > deadline:
                raise TimeoutError('NPX featurisation over budget')
    X, y = np.stack(X), np.asarray(y)
    perm = rng.permutation(len(y))
    X, y = X[perm], y[perm]
    hold = min(4000, len(y) // 5)

    min_leaf = min(40, max(1, (len(y) - hold) // 8))
    try:
        import lightgbm as lgb
        model = lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=min_leaf,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.5,
            random_state=seed,
            n_jobs=4,
            verbose=-1,
        ).fit(X[hold:], y[hold:])
        engine = 'lightgbm'
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier
        model = HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=63,
            min_samples_leaf=min_leaf,
            random_state=seed,
        ).fit(X[hold:], y[hold:])
        engine = 'sklearn'

    auc = float(roc_auc_score(y[:hold], model.predict_proba(X[:hold])[:, 1]))
    exf = [f for f in (feats(s) for s in ex['normalized_smiles']) if f is not None]
    ex_p = model.predict_proba(np.stack(exf))[:, 1] if exf else np.array([])
    info = dict(
        train=int(len(y) - hold),
        auc_holdout=round(auc, 4),
        np_examples=int(len(ex_p)),
        np_examples_median_p=round(float(np.median(ex_p)), 3) if len(ex_p) else None,
        np_examples_share_p_gt_0_5=round(float((ex_p > 0.5).mean()), 3) if len(ex_p) else None,
        engine=engine,
        train_s=round(time.monotonic() - t0, 1),
    )
    info['gate_ok'] = bool(auc >= 0.9 and len(ex_p) >= 50 and float(np.median(ex_p)) >= 0.6)
    table = set(nat['ik14']) | set(ex['inchikey14'])
    pool = _npx_locate(inp, 'pool_meta.parquet', required=False)
    if pool is not None:
        pm = pq.read_table(pool, columns=['key', 'src']).to_pandas()
        table |= set(pm.loc[pm['src'] >= 2, 'key'])
    info['table_keys'] = len(table)
    return model, feats, table, info


def npx_reorder(cands, p, in_table, lam=_NPX_LAM, gamma=_NPX_GAMMA, rank1=_NPX_RANK1):
    """Stable re-order by -gamma*ln(rank) + lam*clip(logit p_np) with strict Rank-1 safety gate."""
    import math
    n = len(cands)
    if n < 2:
        return list(cands)

    def logit(x):
        if x is None:
            return 0.0
        x = min(max(float(x), 1e-6), 1.0 - 1e-6)
        return max(-_NPX_CLIP, min(_NPX_CLIP, math.log(x / (1.0 - x))))

    order = list(range(n))
    if rank1 and p[0] is not None and float(p[0]) < _NPX_LEAD_MAX and not in_table[0]:
        alt = [
            i
            for i in range(1, min(_NPX_ALT_DEPTH, n))
            if in_table[i] and p[i] is not None and float(p[i]) > _NPX_ALT_MIN
        ]
        if alt:
            j = alt[0]
            order = [j, 0] + [i for i in range(1, n) if i != j]
    head, rest = order[0], order[1:]
    rest = sorted(rest, key=lambda i: (-(-gamma * math.log(i + 1) + lam * logit(p[i])), i))
    return [cands[head]] + [cands[i] for i in rest]


def npx_run(work, inp, pipeline_done, enabled=True, cap_s=_NPX_CAP_S):
    import csv, io, json, os, time, uuid
    from pathlib import Path
    started = time.monotonic()
    audit = dict(version=_NPX_VERSION, status='started', lam=_NPX_LAM, rank1=_NPX_RANK1)
    target = Path(work) / 'submission.csv'
    try:
        if not enabled:
            audit['status'] = 'disabled'
        elif not pipeline_done:
            audit['status'] = 'fast commit: original bytes kept'
        elif not target.is_file():
            audit['status'] = 'skipped: submission.csv absent'
        else:
            deadline = started + float(cap_s)
            before = target.read_bytes()
            rows = list(csv.reader(io.StringIO(before.decode('utf-8'), newline='')))
            if not rows or rows[0] != ['molecule_id', 'smiles']:
                raise ValueError('invalid submission header')
            lists = {r[0]: r[1].split(';') for r in rows[1:] if r}
            train = _npx_locate(inp, 'train.parquet')
            model, feats, table, info = npx_train(train, inp, deadline=started + 0.7 * float(cap_s))
            audit.update(info)
            if not info['gate_ok']:
                audit['status'] = 'gate failed: original bytes kept'
            else:
                import numpy as np
                key = npx_keyer()
                uniq = sorted({s for c in lists.values() for s in c})
                feat_map = {}
                for s in uniq:
                    if time.monotonic() > deadline:
                        raise TimeoutError('NPX scoring over budget')
                    feat_map[s] = feats(s)
                ok = [s for s in uniq if feat_map[s] is not None]
                prob_map = dict(zip(ok, model.predict_proba(np.stack([feat_map[s] for s in ok]))[:, 1])) if ok else {}
                output = {}
                for mid, cands in lists.items():
                    p = [None if s not in prob_map else float(prob_map[s]) for s in cands]
                    tab = [key(s) in table for s in cands]
                    output[mid] = npx_reorder(cands, p, tab)
                changed = sum(output[m] != lists[m] for m in lists)
                top1 = sum(output[m][0] != lists[m][0] for m in lists)
                audit.update(
                    molecules=len(lists),
                    changed_lists=changed,
                    top1_changed=top1,
                    scored=len(prob_map),
                    unscored=len(uniq) - len(prob_map),
                )
                if changed:
                    stream = io.StringIO(newline='')
                    writer = csv.writer(stream, lineterminator='\n')
                    writer.writerow(['molecule_id', 'smiles'])
                    writer.writerows((m, ';'.join(output[m])) for m in lists)
                    after = stream.getvalue().encode('utf-8')
                    check = {
                        r[0]: r[1].split(';')
                        for r in list(csv.reader(io.StringIO(after.decode('utf-8'), newline='')))[1:]
                        if r
                    }
                    if list(check) != list(lists) or any(sorted(check[m]) != sorted(lists[m]) for m in lists):
                        raise ValueError('candidate permutation check failed')
                    if target.read_bytes() != before:
                        raise RuntimeError('submission changed concurrently')
                    (Path(work) / 'submission_pre_npx.csv').write_bytes(before)
                    tmp = target.with_name('submission.csv.npx_' + uuid.uuid4().hex)
                    with tmp.open('xb') as handle:
                        handle.write(after)
                        handle.flush()
                        os.fsync(handle.fileno())
                    os.replace(tmp, target)
                audit['status'] = 'applied'
    except Exception as error:
        audit.update(status='failed closed: original bytes kept', exception=repr(error)[:500])
    audit['elapsed_s'] = round(time.monotonic() - started, 1)
    try:
        (Path(work) / 'npx_audit.json').write_text(json.dumps(audit, indent=2, default=str) + '\n', encoding='utf-8')
    except Exception:
        pass
    return audit


if globals().get('_NPX_NOTEBOOK_RUN', True) and 'ROOT' in globals():
    import time as _npx_t, json as _npx_json
    _npx_left = _NPX_SESSION_S - (_npx_t.time() - float(globals().get('NB_T0', _npx_t.time())))
    if not _NPX_ON:
        _npx_audit = npx_run(str(ROOT), str(INPUT), bool(globals().get('PIPELINE_DONE')), enabled=False)
        print('[npx]', _npx_json.dumps(_npx_audit), flush=True)
    elif bool(globals().get('PIPELINE_DONE')):
        if _npx_left < 450:
            print('[npx] skipped: session time guard, %.0f s left' % _npx_left, flush=True)
        else:
            _npx_audit = npx_run(str(ROOT), str(INPUT), True, enabled=_NPX_ON, cap_s=min(_NPX_CAP_S, _npx_left - 240))
            print('[npx]', _npx_json.dumps(_npx_audit), flush=True)
    else:
        try:
            _t0 = _npx_t.monotonic()
            assert npx_reorder(list('abc'), [0.5, 0.5, 0.5], [False] * 3) == list('abc')
            assert npx_reorder(list('abcd'), [0.01, 0.1, 0.9, 0.5], [False, True, True, False]) == list('cabd')
            assert npx_reorder(list('abcd'), [0.01, 0.1, 0.9, 0.5], [True, True, True, False])[0] == 'a'
            assert npx_reorder(list('abc'), [0.9, 0.01, 0.99], [False] * 3) == list('acb')
            _tr = _npx_locate(INPUT, 'train.parquet')
            _m, _f, _tab, _info = npx_train(_tr, INPUT, n=3000)
            print('[npx] commit dry run ok:', _npx_json.dumps(_info), '| %.1f s' % (_npx_t.monotonic() - _t0), flush=True)
        except Exception as _e:
            print('[npx] commit dry run FAILED:', repr(_e)[:400], flush=True)
