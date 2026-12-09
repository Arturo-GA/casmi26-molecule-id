# What each layer did in this run, read from the files the stages wrote.
if SHOW:
    rep = {}
    for name in (
        'spectral_parallax_report.json', 'provenance_tournament_report.json',
        'merge_report.json', 'v8_report.json', 'n1c_dl1_audit.json',
        'apex_extlib_audit.json', 'p5tail_audit.json', 'fr3to25_audit.json',
        'aprior_audit.json', 'uniq_audit.json', 'npx_audit.json', 'e180x_audit.json',
    ):
        p = ROOT / name
        if p.is_file():
            try:
                rep[name] = json.loads(p.read_text())
            except Exception as exc:  # noqa: BLE001 - a report is only shown, never used
                rep[name] = {'unreadable': repr(exc)}

    layers = [
        ('0.465 pipeline', BASELINE),
        ('V1, neural 0.25', VARIANTS_DIR / 'submission_V1.csv'),
        ('V2, ranks 2-25 at 0.50', VARIANTS_DIR / 'submission_V2.csv'),
        (f'{VARIANT}, ranks 2-25 at {CUSTOM["w_mid"]:.2f}', VARIANTS_DIR / f'submission_{VARIANT}.csv'),
    ]
    if (ROOT / 'submission_pre_n1c.csv').is_file():
        layers.append(('Stage 5/6: Variant M + DocPrior + K14 Dedup + v8 MASS', ROOT / 'submission_pre_n1c.csv'))
    if (ROOT / 'submission_pre_n1c_dl1.csv').is_file():
        layers.append((f'Stage 6b: Omni-Adduct N-1c + MassGuard (LAM={N1C_LAM:.2f})', ROOT / 'submission_pre_n1c_dl1.csv'))
    if (ROOT / 'submission_pre_dualsync.csv').is_file():
        layers.append((f'Stage 6c: N-1c D-L1 Train Anchors (LAM={N1C_DL1_LAM:.2f})', ROOT / 'submission_pre_dualsync.csv'))
    if (ROOT / 'submission_pre_apex_extlib.csv').is_file():
        layers.append((f'Stage 6c: Dual-Mode Mass Sync (<= {DUAL_MODE_MAX_PPM:.1f} ppm, ranks 2-25)', ROOT / 'submission_pre_apex_extlib.csv'))

    tail_steps = []
    if globals().get('RUN_FR325_AFTER_P5', True):
        tail_steps.extend([
            (f'Stage 7: ExtLib Overlay (TAU={EXTLIB_TAU:.2f}, Tier2={EXTLIB_TIER2_TAU})', ROOT / 'submission_pre_p5tail.csv'),
            ('Stage 7b: P5 Tail Engine-1 Recall Expansion (ranks 3-25)', ROOT / 'submission_pre_fr325.csv'),
            (f'Stage 7c: FR 3-25 Fragment Re-Ranker (W={FR325_W:.1f}, ranks 3-25)', ROOT / 'submission_pre_aprior.csv'),
        ])
    else:
        tail_steps.extend([
            (f'Stage 7: ExtLib Overlay (TAU={EXTLIB_TAU:.2f})', ROOT / 'submission_pre_fr325.csv'),
            (f'Stage 7b: FR 3-25 Fragment Re-Ranker (W={FR325_W:.1f}, ranks 3-25)', ROOT / 'submission_pre_p5tail.csv'),
            ('Stage 7c: P5 Tail Engine-1 Recall Expansion (ranks 3-25)', ROOT / 'submission_pre_aprior.csv'),
        ])
    _post_uniq_snap = ROOT / 'submission_pre_npx.csv' if (ROOT / 'submission_pre_npx.csv').is_file() else ROOT / 'submission_pre_e180x.csv'
    tail_steps.extend([
        (f'Stage 8a: APRIOR Adduct-Pattern Prior (LAM={APRIOR_LAM:.2f}, ranks 2-25)', ROOT / 'submission_pre_uniq.csv'),
        ('Stage 8b: UNIQ 1.1 Structure Uniqueness (FPNet fallback + SINK)', _post_uniq_snap),
        (f'Stage 8c: NPX Natural-Product Likeness (LAM={NPX_LAM:.2f}, gated Rank-1)', ROOT / 'submission_pre_e180x.csv'),
    ])
    for label, snap_path in tail_steps:
        if snap_path.is_file():
            layers.append((label, snap_path))
    layers.append(('Final submission.csv', ROOT / 'submission.csv'))

    prev, out = None, []
    for label, path in layers:
        if not path.is_file():
            continue
        f = pd.read_csv(path, dtype=str, keep_default_na=False).set_index('molecule_id').smiles
        if prev is not None:
            common = f.index.intersection(prev.index)
            moved = int((f[common] != prev[common]).sum())
            top1 = int(sum(a.split(';')[0] != b.split(';')[0] for a, b in zip(f[common], prev[common])))
            out.append({'layer': label, 'lists re-ordered vs previous': moved, 'rank 1 changed': top1})
        else:
            out.append({'layer': label, 'lists re-ordered vs previous': '-', 'rank 1 changed': '-'})
        prev = f
    table_html(pd.DataFrame(out).set_index('layer', drop=False), numeric=('lists re-ordered vs previous', 'rank 1 changed'))
    print('Commit run: the counts cover the 12 visible smoke molecules; the hidden scoring rerun is not shown to anyone.')
    for k, v in rep.items():
        print(k, json.dumps(v)[:600])