import sys, traceback
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(CODE))
from parallax_physical import apply
try:
    _remaining = max(0, int(8.55 * 3600 - (time.time() - NB_T0)))
    # Pre-flight guard: ensure variants/submission_V2.csv exists before apply() is invoked
    if not (VARIANTS_DIR / 'submission_V2.csv').is_file():
        print('Warning: variants/submission_V2.csv missing before parallax physical; creating from control/baseline', flush=True)
        VARIANTS_DIR.mkdir(parents=True, exist_ok=True)
        _pre_src = ROOT / 'submission_control_V2.csv' if (ROOT / 'submission_control_V2.csv').is_file() else (BASELINE if BASELINE.is_file() else ROOT / 'submission.csv')
        if _pre_src.is_file():
            shutil.copy2(_pre_src, VARIANTS_DIR / 'submission_V2.csv')

    if not PHYSICAL:
        PARALLAX_DIAGNOSTICS = {'status': 'disabled in this experiment'}
    elif _remaining < 180:
        PARALLAX_DIAGNOSTICS = {'status':'skipped_due_to_runtime_budget','remaining_seconds':_remaining,'control_retained':True}
    else:
        PARALLAX_DIAGNOSTICS = apply(ROOT, COMP, max_seconds=min(PHYSICAL_POST_SECONDS, _remaining - 120), allow_tail=True, allow_top=True)
except Exception as _exc:
    traceback.print_exc()
    _fallback_candidates = [
        ROOT / 'submission_control_V2.csv',
        VARIANTS_DIR / 'submission_V2.csv',
        VARIANTS_DIR / f'submission_{VARIANT}.csv',
        BASELINE,
        ROOT / 'submission_baseline0465.csv',
        ROOT / 'sub_stage1.csv',
        COMP / 'sample_submission.csv',
    ]
    _restored = False
    for _fb in _fallback_candidates:
        if _fb.is_file():
            shutil.copy2(_fb, ROOT / 'submission.csv')
            _restored = True
            print(f'PARALLAX fallback restored from {_fb}', flush=True)
            break
    if not _restored and not (ROOT / 'submission.csv').is_file():
        raise RuntimeError('PARALLAX failed and no fallback submission file could be found')
    if not (ROOT / 'submission_control_V2.csv').is_file() and (ROOT / 'submission.csv').is_file():
        shutil.copy2(ROOT / 'submission.csv', ROOT / 'submission_control_V2.csv')
    PARALLAX_DIAGNOSTICS = {'error': f'physical_overlay_failed: {type(_exc).__name__}: {_exc}', 'control_restored': True}
    (ROOT / 'spectral_parallax_report.json').write_text(json.dumps(PARALLAX_DIAGNOSTICS, indent=2))
assert (ROOT/'submission.csv').is_file()
final = pd.read_csv(ROOT/'submission.csv',dtype=str,keep_default_na=False)
assert final.molecule_id.tolist() == SAMPLE_IDS and final.molecule_id.is_unique
assert final.smiles.notna().all() and final.smiles.str.split(';').map(len).between(1,25).all()
assert final.smiles.str.split(';').map(lambda a: all(x.strip() for x in a)).all()
print('SUBMISSION READY:',ROOT/'submission.csv','rows',len(final),'control',SUBMITTED)
print('EXPERIMENT:', json.dumps(PARALLAX_DIAGNOSTICS))