BUNDLE = materialise_sources()

# ---- Dual-Neural Ensemble (0.480+ Base): pair public v1 anchor with primary v80 spectrum model ----
def _seed_folders(input_root=Path('/kaggle/input')):
    """Discover retrained 80-epoch scorer checkpoints under /kaggle/input, prioritizing casmi26-scorer-train-v80."""
    from pathlib import Path as _P
    _root = _P(input_root)
    if not _root.exists():
        return []
    _hits = []
    for _p in _root.rglob('final_model.pt'):
        if 'sample_submission' in _p.parts:
            continue
        _par = _p.parent
        if 'casmi-spectrum-model-v1' in str(_p) or 'kit_staged' in str(_p):
            continue
        if (_par / 'config_used.json').is_file() or 'casmi_spectrum_model_ours' in str(_p) or 'scorer-v2-model' in str(_p) or 'casmi26-scorer-train-v80' in str(_p):
            _hits.append(_p)
    _hits.sort(key=lambda p: (0 if 'casmi26-scorer-train-v80' in str(p) else 1, str(p)))
    return [p.parent for p in _hits]


def _swap_to_ours(base_bundle):
    """Find the primary retrained 80-epoch scorer bundle (alexchilton/casmi26-scorer-train-v80) under /kaggle/input."""
    import shutil as _s
    from pathlib import Path as _P
    _folders = _seed_folders(_P('/kaggle/input'))
    if not _folders:
        print('OURS: secondary model not found under /kaggle/input, keeping the public bundle')
        return base_bundle
    _src = _folders[0]
    _dst = _P('/kaggle/working/ours_bundle'); _dst.mkdir(parents=True, exist_ok=True)
    _s.copy2(_P(base_bundle) / 'model.py', _dst / 'model.py')
    _s.copy2(_P(base_bundle) / 'features.py', _dst / 'features.py')
    _cfg = _src / 'config_used.json'
    if _cfg.is_file():
        _s.copy2(_cfg, _dst / 'config_used.json')
    _s.copy2(_P(base_bundle) / 'config.json', _dst / 'config.json')
    _s.copy2(_src / 'final_model.pt', _dst / 'final_model.pt')
    print('OURS BUNDLE READY:', sorted(p.name for p in _dst.iterdir()), 'from', _src)
    return str(_dst)


PUB_BUNDLE = BUNDLE
OURS_BUNDLE = _swap_to_ours(PUB_BUNDLE)
BUNDLE = OURS_BUNDLE
PIPELINE_DONE = run_public_pipeline()
if not PIPELINE_DONE and not IS_RERUN and COMMIT_MODE == 'fast':
    shutil.copyfile(COMP / 'sample_submission.csv', ROOT / 'submission.csv')
    raise SystemExit('fast commit: sample file written, the scoring rerun runs every stage')

if not PIPELINE_DONE:
    raise RuntimeError('A real baseline run is required; no placeholder-only submission')

BUNDLE = PUB_BUNDLE
PUB_OK = score_final_lists()
NEURAL_OK = PUB_OK
if PUB_OK:
    shutil.copyfile(ROOT / 'neural_candidate_features.parquet', ROOT / 'neural_public.parquet')
else:
    raise RuntimeError('The 0.468 V2 neural checkpoint is required; refusing silent 0.465 fallback')

def _z_norm(s):
    g = s.groupby(level=0)
    return (s - g.transform('mean')) / g.transform(lambda x: x.std(ddof=0)).clip(lower=1e-6)

BUNDLE = OURS_BUNDLE
OURS_OK = score_final_lists() if OURS_BUNDLE != PUB_BUNDLE else False
if OURS_OK:
    shutil.copyfile(ROOT / 'neural_candidate_features.parquet', ROOT / 'neural_ours.parquet')
    import pandas as _pd
    _a = _pd.read_parquet(ROOT / 'neural_public.parquet').set_index(['molecule_id', 'smiles'])
    _b = _pd.read_parquet(ROOT / 'neural_ours.parquet').set_index(['molecule_id', 'smiles']).reindex(_a.index)
    _a['neural_score'] = 0.5 * _z_norm(_a['neural_score'].astype(float).fillna(0.0)) + 0.5 * _z_norm(_b['neural_score'].astype(float).fillna(0.0))
    _a['neural_cos'] = 0.5 * _a['neural_cos'] + 0.5 * _b['neural_cos'].fillna(0.0)
    _a['neural_fp'] = 0.5 * _a['neural_fp'] + 0.5 * _b['neural_fp'].fillna(0.0)
    _a['neural_std'] = 0.5 * _a['neural_std'] + 0.5 * _b['neural_std'].fillna(0.0)
    _a['neural_ok'] = _a['neural_ok'].astype(bool) & _b['neural_ok'].fillna(False).astype(bool)
    _a.reset_index().to_parquet(ROOT / 'neural_candidate_features.parquet', index=False)
    print('ENSEMBLE primary neural = 0.5*z(public) + 0.5*z(ours)', flush=True)

BUNDLE = OURS_BUNDLE
OUTSIDERS_OK = score_outside_candidates(needed=True)
if OUTSIDERS_OK and OURS_OK and (ROOT / 'outsider_neural_features.parquet').is_file():
    shutil.copyfile(ROOT / 'outsider_neural_features.parquet', ROOT / 'outsider_ours.parquet')
    try:
        run_stage([sys.executable, CODE / 'neural_scores.py', PUB_BUNDLE, 'final_model.pt',
                   ROOT / 'outsider_evidence.parquet', ROOT / 'effective_query_spectra.parquet',
                   ROOT / 'outsider_public.parquet', 'cuda'],
                  ROOT / 'outsiders_neural_pub.log', 'Neural scorer · outside candidates (public)', quiet=True)
        import pandas as _pd
        _oa = _pd.read_parquet(ROOT / 'outsider_public.parquet').set_index(['molecule_id', 'smiles'])
        _ob = _pd.read_parquet(ROOT / 'outsider_ours.parquet').set_index(['molecule_id', 'smiles']).reindex(_oa.index)
        _oa['neural_score'] = 0.5 * _z_norm(_oa['neural_score'].astype(float).fillna(0.0)) + 0.5 * _z_norm(_ob['neural_score'].astype(float).fillna(0.0))
        _oa['neural_cos'] = 0.5 * _oa['neural_cos'] + 0.5 * _ob['neural_cos'].fillna(0.0)
        _oa['neural_fp'] = 0.5 * _oa['neural_fp'] + 0.5 * _ob['neural_fp'].fillna(0.0)
        _oa['neural_std'] = 0.5 * _oa['neural_std'] + 0.5 * _ob['neural_std'].fillna(0.0)
        _oa['neural_ok'] = _oa['neural_ok'].astype(bool) & _ob['neural_ok'].fillna(False).astype(bool)
        _oa.reset_index().to_parquet(ROOT / 'outsider_neural_features.parquet', index=False)
        print('ENSEMBLE outsider neural = 0.5*z(public) + 0.5*z(ours)', flush=True)
    except Exception as _e:
        print(f'Note: outsider ensemble fallback ({_e}); keeping ours outsider features', flush=True)

# ── Stage 3: Consensus & Candidate Selection ──────────────────────────────────
CONSENSUS_OK, REPORT, MOVES = build_consensus()
if not CONSENSUS_OK:
    raise RuntimeError('Unable to reproduce the V2 control')
SUBMITTED = choose_and_submit()
if SUBMITTED != VARIANT:
    raise RuntimeError(f'Expected {VARIANT}, got {SUBMITTED}')
shutil.copy2(VARIANTS_DIR / 'submission_V2.csv', ROOT / 'submission_control_V2.csv')
show_neural_summary()
show_variant_board()
print('Exact V2 control:', hashlib.sha256((ROOT / 'submission_control_V2.csv').read_bytes()).hexdigest()[:16])
