# ── EPRIOR: acquisition-profile prior on ranks 2-25 (private addition, 2026-11-22) ───────────────────────────────
# The public APRIOR layer scores candidates by the adduct pattern the molecule shows. The same campaign leaves
# other structure-dependent traces that nothing in the pipeline reads: how much precursor survives at 20, 40 and
# 60 eV and how the ion yield changes between them, how spread the spectra are, and how strongly the molecule
# ionises (base_peak_intensity). A forward model structure -> observables (trained on enveda-180, shipped in the
# private dataset) gives each candidate a likelihood of that profile; the list is re-ordered by
#     -EP_GAMMA * ln(rank) + sum EP_LAM[g] * loglik_g        (stable; the leader never moves when EP_KEEP1)
# Fails closed: any error, a missing model or the time guard leaves submission.csv exactly as it was.
EP_ON = True
EP_GAMMA = 1.5
EP_LAM = dict(PATTERN=0.0, ENERGY=0.35, SHAPE=0.25, ABS=0.45, RATIO=0.17)
EP_KEEP1 = True
EP_CHALLENGE = None           # or dict(hr_margin=1.0, ep_margin=0.0, lib_protect=0.9): HR and EPRIOR must agree to move a leader
EP_FEATURE_SECONDS = 600
EP_TIME_GUARD_HOURS = 8.3
EP_SOURCES = __EP_SOURCES__
EP_SHA256 = __EP_SHA256__


def eprior_layer(root=ROOT):
    info = dict(applied=False, reason='')
    sub, backup, tmp = root / 'submission.csv', root / 'submission_pre_eprior.csv', root / 'submission.eprior.tmp'
    try:
        if not EP_ON:
            info['reason'] = 'switched off'
            return info
        if not PIPELINE_DONE and not IS_RERUN and COMMIT_MODE == 'fast':
            info['reason'] = 'fast commit'
            return info
        hours = (time.time() - NB_T0) / 3600
        if hours > EP_TIME_GUARD_HOURS:
            info['reason'] = f'time guard ({hours:.2f} h)'
            return info
        hits = sorted(p for p in INPUT.rglob('eprior.pt') if p.with_suffix('.json').is_file())
        if not hits:
            info['reason'] = 'eprior.pt not attached'
            return info

        def ep_members(p):        # forward models of the ensemble named in the JSON that are present next to it
            try:
                cfg = json.loads(p.with_suffix('.json').read_text(encoding='utf-8'))
                return sum((p.parent / m).is_file() for m in cfg.get('members', [p.name]))
            except Exception:
                return 0
        ep_dir = max(hits, key=ep_members).parent          # the copy with the largest ensemble; ties: first by path
        for name, text in EP_SOURCES.items():
            (CODE / name).write_bytes(text.encode('utf-8'))
            assert hashlib.sha256((CODE / name).read_bytes()).hexdigest() == EP_SHA256[name], name
        shutil.copyfile(sub, backup)
        run_stage([sys.executable, CODE / 'ep_stage.py', ep_dir, sub, root / 'effective_query_spectra.parquet', tmp,
                   'cuda', EP_FEATURE_SECONDS, 4, int(EP_KEEP1), EP_GAMMA, json.dumps(EP_LAM),
                   json.dumps(dict(EP_CHALLENGE, hr_scores=str(root / 'hr_candidate_scores.parquet'),
                                   evidence=str(root / 'frozen_candidate_evidence.parquet')))
                   if (EP_CHALLENGE and (root / 'hr_candidate_scores.parquet').is_file()) else ''],
                  root / 'submission_eprior.log', 'EPRIOR · acquisition-profile prior')
        old = pd.read_csv(backup, dtype=str, keep_default_na=False)
        new = pd.read_csv(tmp, dtype=str, keep_default_na=False)
        assert list(new.columns) == ['molecule_id', 'smiles'] and new.molecule_id.tolist() == old.molecule_id.tolist()
        for a, b in zip(old.smiles, new.smiles):
            x, y = a.split(';'), b.split(';')
            assert sorted(x) == sorted(y) and len(set(y)) == len(y), 'candidate set changed'
            assert not (EP_KEEP1 and not EP_CHALLENGE) or x[0] == y[0], 'leader moved'
        os.replace(tmp, sub)
        info = json.loads((root / 'submission.eprior.tmp.report.json').read_text())
        info['model_dir'] = str(ep_dir)
        print('EPRIOR applied', json.dumps({k: info.get(k) for k in ('active', 'lists_changed', 'rank2_changed', 'leader_changed', 'challenged', 'parsed_form')}), flush=True)
    except Exception as exc:
        if backup.is_file():
            shutil.copyfile(backup, sub)
        info = dict(applied=False, reason=f'{type(exc).__name__}: {str(exc)[:300]}')
        print('EPRIOR failed; the previous list is kept.', info['reason'], flush=True)
    finally:
        try:
            (root / 'eprior_report.json').write_text(json.dumps(info, indent=2))
        except Exception:
            pass
    return info


EPRIOR_INFO = eprior_layer()
