# ── HR: exact-mass binned scorer as a third member of the neural ensemble (private addition, 2026-11-21) ──────────
# The base averages two scorers of the same family on the final lists of the frozen pipeline:
#     neural_score = 0.5 * z(public) + 0.5 * z(ours)
# Both read fragment m/z at about 0.25 Da. This cell adds a different family: an MLP over 0.01-Da fragment and
# neutral-loss bins that predicts a 4096-bit fingerprint (official metric normal form) and scores a candidate by
# the sum of the logits of its on-bits. The ensemble becomes the weighted mean of the three z-scores; everything
# downstream (consensus, fragment check, final layer, network, ...) is unchanged. hr weight 0 = base behaviour.
NEURAL_WEIGHTS = dict(public=1.0, ours=1.0, hr=1.0)
HR_FP_SECONDS = 900          # wall-clock budget for the normal-form fingerprints; late structures use the parsed form
HR_SOURCES = __HR_SOURCES__
HR_SHA256 = __HR_SHA256__
for _name, _text in HR_SOURCES.items():
    (CODE / _name).write_bytes(_text.encode('utf-8'))
    assert hashlib.sha256((CODE / _name).read_bytes()).hexdigest() == HR_SHA256[_name], _name


def hr_model_dir():
    hits = sorted({p.parent for p in INPUT.rglob('hr_*.pt') if p.with_suffix('.json').is_file()}, key=lambda p: len(str(p)))
    return hits[0] if hits else None


def hr_member(root=ROOT):
    """Add z(HR) to neural_candidate_features.parquet. Any failure leaves the base ensemble untouched."""
    info = dict(applied=False, weights=dict(NEURAL_WEIGHTS), reason='')
    feats, backup = root / 'neural_candidate_features.parquet', root / 'neural_base_ensemble.parquet'
    try:
        w = {k: float(v) for k, v in NEURAL_WEIGHTS.items()}
        if w.get('hr', 0.0) <= 0:
            info['reason'] = 'hr weight is 0'
            return info
        model_dir = hr_model_dir()
        if model_dir is None:
            info['reason'] = 'HR models not attached'
            note('HR member skipped.', 'No hr_*.pt under /kaggle/input; the base ensemble is used.', YELLOW)
            return info
        run_stage([sys.executable, CODE / 'hr_stage.py', model_dir, root / 'frozen_candidate_evidence.parquet',
                   root / 'effective_query_spectra.parquet', root / 'hr_candidate_scores.parquet', 'cuda',
                   HR_FP_SECONDS, 4], root / 'submission_hr.log', 'Exact-mass scorer · final lists')
        shutil.copyfile(feats, backup)
        cur = pd.read_parquet(feats)
        mids = cur.molecule_id.astype(str).to_numpy()
        left = pd.DataFrame({'molecule_id': mids, 'smiles': cur.smiles.astype(str).to_numpy()})

        def column(path, cols):
            f = pd.read_parquet(path, columns=['molecule_id', 'smiles'] + cols)
            f['molecule_id'] = f.molecule_id.astype(str)
            f['smiles'] = f.smiles.astype(str)
            return left.merge(f.drop_duplicates(['molecule_id', 'smiles']), on=['molecule_id', 'smiles'], how='left')[cols]

        def zmol(values, fill_mean):
            s = pd.Series(pd.to_numeric(values, errors='coerce').to_numpy(dtype=float))
            s = s.where(np.isfinite(s))
            s = (s.fillna(s.groupby(mids, sort=False).transform('mean')) if fill_mean else s).fillna(0.0)
            g = s.groupby(mids, sort=False)
            return ((s - g.transform('mean')) / g.transform(lambda x: x.std(ddof=0)).clip(lower=1e-6)).to_numpy()

        hr = column(root / 'hr_candidate_scores.parquet', ['hr_score', 'hr_ok'])
        hr_ok = hr.hr_ok.fillna(False).astype(bool).to_numpy()
        total, wsum, members = w['hr'] * zmol(hr.hr_score, True), w['hr'], ['hr']
        for name, path in (('public', root / 'neural_public.parquet'), ('ours', root / 'neural_ours.parquet')):
            if w.get(name, 0.0) > 0 and path.is_file():
                total = total + w[name] * zmol(column(path, ['neural_score']).neural_score, False)
                wsum += w[name]
                members.append(name)
        base = pd.to_numeric(cur.neural_score, errors='coerce').to_numpy(dtype=float)
        cur['neural_score'] = np.where(hr_ok, total / wsum, base)
        assert np.isfinite(cur.neural_score[cur.neural_ok.astype(bool)]).all(), 'non-finite ensemble score'
        cur.to_parquet(feats, index=False)
        import consensus as _cons
        n = changed = leaders = 0
        for _, g in cur.assign(_base=base).groupby('molecule_id', sort=False):
            g = g.sort_values('baseline_rank', kind='stable')
            if not (bool(g.processed.iloc[0]) and bool(g.neural_ok.all())):
                continue
            a = list(_cons.leader_safe_order(g._base.values, float(CUSTOM['w_top']), float(CUSTOM['w_mid']), RRF_OFFSET))
            b = list(_cons.leader_safe_order(g.neural_score.values, float(CUSTOM['w_top']), float(CUSTOM['w_mid']), RRF_OFFSET))
            n += 1
            changed += int(a != b)
            leaders += int(a[0] != b[0])
        info.update(applied=True, members=members, model_dir=str(model_dir), molecules=n,
                    molecules_with_hr=int(pd.Series(hr_ok).groupby(mids, sort=False).first().sum()),
                    consensus_lists_changed=changed, consensus_leaders_changed=leaders)
        print('ENSEMBLE neural = weighted mean of z over', members, json.dumps(info), flush=True)
    except Exception as exc:
        if backup.is_file():
            shutil.copyfile(backup, feats)
        info.update(applied=False, reason=f'{type(exc).__name__}: {str(exc)[:300]}')
        note('HR member failed.', 'The base ensemble is used. ' + info['reason'], RED)
    (root / 'hr_member_report.json').write_text(json.dumps(info, indent=2))
    return info
