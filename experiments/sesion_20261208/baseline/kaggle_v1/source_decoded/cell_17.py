# ── Stage 6c: Dual-Mode Consensus Neutral Mass Synchronization (Ranks 2-25, Rank-1 Protected) ──
def _dual_mode_mass_sync(work=None, inp=None, max_ppm=3.0, spread_ppm_cap=25.0):
    if not globals().get('ENABLE_DUAL_MODE_MASS_SYNC', True):
        print('[dual-sync] disabled by configuration; skipped.')
        return
    if not globals().get('PIPELINE_DONE') and not globals().get('IS_RERUN') and globals().get('COMMIT_MODE') == 'fast':
        print('[dual-sync] Fast commit: skipping dual-mode mass sync.')
        return

    import glob, os, shutil, time
    import numpy as np
    import pandas as pd

    t0 = time.time()
    work_dir = str(work or globals().get('ROOT', '/kaggle/working'))
    inp_dir = str(inp or globals().get('INPUT', '/kaggle/input'))
    sp = os.path.join(work_dir, 'submission.csv')
    if not os.path.exists(sp):
        print('[dual-sync] submission.csv not found; skipping.')
        return

    shutil.copyfile(sp, os.path.join(work_dir, 'submission_pre_dualsync.csv'))
    tp = sorted((p for p in glob.glob(inp_dir + '/**/test.parquet', recursive=True) if 'sample_submission' not in p.replace('\\', '/').split('/')), key=lambda p: ('mass-spectra' not in p.lower(), len(p)))
    if not tp:
        print('[dual-sync] test.parquet not found; skipping.')
        return

    te = pd.read_parquet(tp[0], columns=['molecule_id', 'adduct', 'precursor_mz'])
    sub = pd.read_csv(sp, dtype=str, keep_default_na=False)

    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog('rdApp.*')

    H_MASS = 1.007276466812
    TIMSTOF_SCALE = 1.0 - (-1.5) * 1e-6

    dual_neutrals = {}
    for mid, g in te.assign(_m=te['molecule_id'].astype(str)).groupby('_m', sort=False):
        ads = g['adduct'].astype(str)
        pos = g.loc[ads == '[M+H]+', 'precursor_mz'].to_numpy(dtype=float)
        neg = g.loc[ads == '[M-H]-', 'precursor_mz'].to_numpy(dtype=float)
        if len(pos) == 0 or len(neg) == 0:
            continue
        nm_pos = (float(np.median(pos)) - H_MASS) * TIMSTOF_SCALE
        nm_neg = (float(np.median(neg)) + H_MASS) * TIMSTOF_SCALE
        avg_nm = 0.5 * (nm_pos + nm_neg)
        if avg_nm > 0.0 and abs(nm_pos - nm_neg) / avg_nm * 1e6 <= spread_ppm_cap:
            dual_neutrals[str(mid)] = avg_nm

    mass_cache = {}
    def _exact_mass(smi):
        if smi not in mass_cache:
            m = Chem.MolFromSmiles(smi)
            mass_cache[smi] = float(Descriptors.ExactMolWt(m)) if m is not None else 0.0
        return mass_cache[smi]

    demoted = 0
    adjusted = 0
    out_smiles = []
    for mid, smi_str in zip(sub['molecule_id'].astype(str), sub['smiles']):
        cands = [x for x in smi_str.split(';') if x]
        if mid in dual_neutrals and len(cands) > 2:
            target_nm = dual_neutrals[mid]
            leader = cands[0]
            keep_rest, demote_rest = [], []
            for cand in cands[1:25]:
                cm = _exact_mass(cand)
                if cm > 0.0 and abs(cm - target_nm) / target_nm * 1e6 > max_ppm:
                    demote_rest.append(cand)
                else:
                    keep_rest.append(cand)
            new_cands = ([leader] + keep_rest + demote_rest)[:25]
            if demote_rest and new_cands != cands[:25]:
                demoted += len(demote_rest)
                adjusted += 1
            out_smiles.append(';'.join(new_cands))
        else:
            out_smiles.append(smi_str)

    sub['smiles'] = out_smiles
    assert sub['smiles'].str.split(';').map(len).between(1, 25).all()
    assert sub['smiles'].str.split(';').map(lambda a: all(bool(s) for s in a) and len(set(a)) == len(a)).all()
    sub.to_csv(sp, index=False)
    print(f'[dual-sync] consensus molecules={len(dual_neutrals)}, adjusted={adjusted}, demoted={demoted} in {time.time() - t0:.1f}s', flush=True)

try:
    _dual_mode_mass_sync(max_ppm=float(globals().get('DUAL_MODE_MAX_PPM', 3.0)))
except Exception:
    import traceback
    traceback.print_exc()
    _pre_ds = os.path.join(str(globals().get('ROOT', '/kaggle/working')), 'submission_pre_dualsync.csv')
    _cur_ds = os.path.join(str(globals().get('ROOT', '/kaggle/working')), 'submission.csv')
    if os.path.exists(_pre_ds):
        shutil.copyfile(_pre_ds, _cur_ds)
