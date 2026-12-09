# ── Stage 8d: E180X Synthetic-Library Non-Natural-Product Demotion (goodpjw2008 0.499 LB) ──
_EX_ON = bool(globals().get('ENABLE_E180X', True))
_EX_TIER_B = bool(globals().get('E180X_TIER_B', True))
_EX_CAP_S = float(globals().get('E180X_BUDGET_S', 900.0))
_EX_SESSION_S = float(globals().get('E180X_SESSION_S', 8.80 * 3600))
_EX_VERSION = '1.0.1'


def ex_sets(train_path, inp, deadline=None):
    """Return (tier_a_keys, tier_b_keys, info) excluding COCONUT/LOTUS/NPAtlas natural products."""
    import time
    from pathlib import Path
    import pyarrow.parquet as pq
    t0 = time.monotonic()
    tbl = pq.read_table(train_path, columns=['ingest_lib', 'inchikey14']).to_pandas().drop_duplicates()
    e180 = set(tbl.loc[tbl['ingest_lib'] == 'enveda-180', 'inchikey14'].dropna())
    other = set(tbl.loc[~tbl['ingest_lib'].isin(['enveda-180', 'enveda-np-examples']), 'inchikey14'].dropna())
    nat, found = set(), []

    def find(name):
        hits = sorted(
            (p for p in Path(inp).rglob(name) if 'sample_submission' not in p.parts),
            key=lambda p: len(str(p)),
        )
        return hits[0] if hits else None

    pool = find('pool_meta.parquet')
    if pool is not None:
        pm = pq.read_table(pool, columns=['key', 'src']).to_pandas()
        nat |= set(pm.loc[pm['src'] >= 2, 'key'])
        found.append('pool_meta')
    npt = find('natural_products.parquet')
    if npt is not None:
        cols = pq.read_schema(npt).names
        df = pq.read_table(npt, columns=[c for c in ('ik14', 'scorer_key') if c in cols]).to_pandas()
        for c in df.columns:
            nat |= set(df[c].dropna())
        found.append('natural_products')
    if not found:
        raise FileNotFoundError('no natural-product key table found')
    if deadline is not None and time.monotonic() > deadline:
        raise TimeoutError('E180X sets over budget')
    tier_a = e180 - nat
    tier_b = (other - e180) - nat
    info = dict(
        e180=len(e180), other=len(other), natural=len(nat),
        tier_a=len(tier_a), tier_b=len(tier_b),
        tables=found, sets_s=round(time.monotonic() - t0, 1),
    )
    return tier_a, tier_b, info


def ex_keyer():
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    cache = {}

    def key(smi):
        if smi not in cache:
            k = None
            try:
                m = Chem.MolFromSmiles(smi)
                if m is not None:
                    k = Chem.MolToInchiKey(m)[:14] or None
            except Exception:
                k = None
            cache[smi] = k
        return cache[smi]
    return key


def ex_reorder(cands, keys, tier_a, tier_b, use_b=True):
    """Stable sink: unflagged, then tier B (Ranks 2-25 only), then tier A (all ranks)."""
    a = [k is not None and k in tier_a for k in keys]
    b = [use_b and k is not None and k not in tier_a and k in tier_b for k in keys]
    if not any(a) and not any(b):
        return list(cands)
    idx = list(range(len(cands)))
    head = [] if a[0] else [0]
    rest = idx[1:] if head else idx
    order = head + [i for i in rest if not a[i] and not b[i]] + [i for i in rest if b[i]] + [i for i in rest if a[i]]
    return [cands[i] for i in order]


def ex_run(work, inp, pipeline_done, enabled=True, cap_s=_EX_CAP_S):
    import csv, io, json, os, time, uuid
    from pathlib import Path
    started = time.monotonic()
    audit = dict(version=_EX_VERSION, status='started', use_tier_b=_EX_TIER_B)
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
            lists = {r[0]: r[1].split(';') for r in rows[1:]}
            if 'COMP' in globals() and (Path(globals()['COMP']) / 'train.parquet').is_file():
                train = Path(globals()['COMP']) / 'train.parquet'
            else:
                train_hits = sorted(
                    (p for p in Path(inp).rglob('train.parquet') if 'sample_submission' not in p.parts),
                    key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))),
                )
                if not train_hits:
                    raise FileNotFoundError('train.parquet absent')
                train = train_hits[0]
            tier_a, tier_b, info = ex_sets(train, inp, deadline)
            audit.update(info)
            key = ex_keyer()
            output, stats = {}, dict(lead_a=0, top5_a=0, top5_b=0, flagged_a=0, flagged_b=0, unkeyed=0)
            for mid, cands in lists.items():
                if time.monotonic() > deadline:
                    raise TimeoutError('E180X time budget exhausted')
                keys = [key(s) for s in cands]
                stats['unkeyed'] += sum(k is None for k in keys)
                fa = [k is not None and k in tier_a for k in keys]
                fb = [k is not None and k not in tier_a and k in tier_b for k in keys]
                stats['lead_a'] += bool(fa and fa[0])
                stats['top5_a'] += any(fa[:5])
                stats['top5_b'] += any(fb[1:5])
                stats['flagged_a'] += sum(fa)
                stats['flagged_b'] += sum(fb[1:])
                output[mid] = ex_reorder(cands, keys, tier_a, tier_b, _EX_TIER_B)
            changed = sum(output[m] != lists[m] for m in lists)
            top1 = sum(output[m][0] != lists[m][0] for m in lists)
            audit.update(stats, molecules=len(lists), changed_lists=changed, top1_changed=top1)
            if changed:
                stream = io.StringIO(newline='')
                writer = csv.writer(stream, lineterminator='\n')
                writer.writerow(['molecule_id', 'smiles'])
                writer.writerows((m, ';'.join(output[m])) for m in lists)
                after = stream.getvalue().encode('utf-8')
                check = {r[0]: r[1].split(';') for r in list(csv.reader(io.StringIO(after.decode('utf-8'), newline='')))[1:]}
                if list(check) != list(lists) or any(sorted(check[m]) != sorted(lists[m]) for m in lists):
                    raise ValueError('candidate permutation check failed')
                if target.read_bytes() != before:
                    raise RuntimeError('submission changed concurrently')
                (Path(work) / 'submission_pre_e180x.csv').write_bytes(before)
                tmp = target.with_name('submission.csv.e180x_' + uuid.uuid4().hex)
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
        (Path(work) / 'e180x_audit.json').write_text(json.dumps(audit, indent=2, default=str) + '\n', encoding='utf-8')
    except Exception:
        pass
    return audit


if globals().get('_EX_NOTEBOOK_RUN', True) and 'ROOT' in globals():
    import time as _ex_t, json as _ex_json
    _ex_left = _EX_SESSION_S - (_ex_t.time() - float(globals().get('NB_T0', _ex_t.time())))
    if not _EX_ON:
        _ex_audit = ex_run(str(ROOT), str(INPUT), bool(globals().get('PIPELINE_DONE')), enabled=False)
        print('[e180x]', _ex_json.dumps(_ex_audit), flush=True)
    elif bool(globals().get('PIPELINE_DONE')):
        if _ex_left < 180:
            print('[e180x] skipped: session time guard, %.0f s left' % _ex_left, flush=True)
        else:
            _ex_audit = ex_run(str(ROOT), str(INPUT), True, enabled=_EX_ON, cap_s=min(_EX_CAP_S, _ex_left - 90))
            print('[e180x]', _ex_json.dumps(_ex_audit), flush=True)
    else:
        try:
            _ex_t0 = _ex_t.monotonic()
            _A, _B = {'KA'}, {'KB'}
            assert ex_reorder(list('pqrs'), ['KA', 'x', 'KB', 'y'], _A, _B) == ['q', 's', 'r', 'p']
            assert ex_reorder(list('pqrs'), ['KB', 'KA', 'x', 'y'], _A, _B) == ['p', 'r', 's', 'q']
            print(f'[e180x] commit self-test passed | {_ex_t.monotonic() - _ex_t0:.1f} s', flush=True)
        except Exception as _ex_exc:
            print('[e180x] commit dry run FAILED:', repr(_ex_exc)[:400], flush=True)