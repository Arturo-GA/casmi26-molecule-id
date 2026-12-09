"""Replay published mass overlays and a leave-one-query-out calibration on fixed Exp19 lists."""

import argparse
from functools import lru_cache
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import Descriptors, rdMolDescriptors


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
R48 = ROOT / 'research_wide/leaders_1208/r48'
R30 = ROOT / 'research_wide/leaders_1208/r30/0-482-casmi-from-peaks-to-structures.ipynb'
PARITY = ROOT / 'exp19/competition_candidate/parity'
PANELS = {
    'rypar': ('exp03/panel', 'exp03/base531/results'),
    'ciead': ('exp03/panel/ciead', 'exp03/base531/ciead/results'),
    'myco': ('exp07/myco_panel', 'exp07/base531/results'),
}
ARMS = ('base', 'roman_zero', 'roman_fixed', 'roman_calibrated', 'r48_tail', 'r48_literal', 'r48_two_views')
ADDUCT = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218,
          '[M+NH4]+': 18.033823, '[M+K]+': 38.963158, '[M+CH2O2-H]-': 44.998201,
          '[M+Cl]-': 34.969402}
FIXED = -1.5
MIN_ANCHORS = 8


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def lists(path):
    df = pd.read_csv(path, keep_default_na=False, dtype=str).set_index('molecule_id')
    assert df.index.is_unique
    return df.smiles.str.split(';').to_dict()


@lru_cache(None)
def props(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.nan, None, None
    return float(Descriptors.ExactMolWt(mol)), rdMolDescriptors.CalcMolFormula(mol), Chem.MolToInchiKey(mol)[:14]


def neutral_views(frame):
    frame = frame.copy()
    frame['neutral'] = pd.to_numeric(frame.precursor_mz, errors='coerce').sub(frame.adduct.map(ADDUCT))
    return frame.loc[np.isfinite(frame.neutral) & frame.neutral.gt(50)].copy()


def signed_ppm(exact, observed):
    return (exact - observed) / observed * 1e6


def read_sources():
    paths, receipts = [], {}
    notes = {}
    for arm in ('lead', 'ours', 'smoke'):
        directory = R48 / arm
        notebook = next(directory.glob('*.ipynb'))
        audit = directory / 'mass_top8_audit.json'
        log = next(directory.glob('*.log'))
        metadata = directory / 'kernel-metadata.json'
        paths.extend((notebook, audit, log, metadata))
        record = read(audit)
        assert record['status'] == 'fast commit: self-test only, original bytes kept' and record['self_test']
        assert record['lead'] == (arm == 'lead')
        assert 'MASS-TOP8' in log.read_text(encoding='utf-8')
        notes[arm] = [''.join(c['source']) for c in read(notebook)['cells']]
        receipts[arm] = record
    assert all(len(cellset) == 43 for cellset in notes.values())
    assert notes['lead'][:-2] == notes['ours'][:-2] == notes['smoke'][:-2]
    return [*paths, R30], receipts


def anchors_from_apex(stage, views):
    before, after = (stage / f'submission_pre_{cell}.csv' for cell in ('apex_extlib', 'p5tail'))
    log, = stage.glob('casmi26-exp*-base0531-*.log')
    summary = re.findall(r'\[apex-extlib\] SUCCESS: (\d+) library matches .*?, (\d+) Rank-1 promotions',
                         log.read_text(encoding='utf-8'))
    assert len(summary) == 1
    matched, promoted = map(int, summary[0])
    starts, ends = lists(before), lists(after)
    assert set(starts) == set(ends)
    identified = {mid: options[0] for mid, options in ends.items() if options[0] != starts[mid][0]}
    assert len(identified) == promoted
    frame = views.loc[views.molecule_id.isin(identified)].copy()
    frame['anchor_smiles'] = frame.molecule_id.map(identified)
    frame['reference_mass'] = frame.anchor_smiles.map(lambda x: props(x)[0]).astype(float)
    frame['anchor_key'] = frame.anchor_smiles.map(lambda x: props(x)[2])
    frame['ppm'] = signed_ppm(frame.reference_mass, frame.neutral)
    assert frame.ppm.notna().all() and frame.anchor_key.notna().all()
    return frame, identified, matched, (before, after, log)


def adaptive_centers(identity, views, anchors):
    others = anchors.loc[anchors.molecule_id.ne(identity)]
    own_keys = set(anchors.loc[anchors.molecule_id.eq(identity), 'anchor_key'])
    others = others.loc[~others.anchor_key.isin(own_keys)]
    fitted, methods = [], []
    for view in views.itertuples():
        matches = others.loc[others.instrument_type.eq(view.instrument_type)]
        by_adduct = matches.loc[matches.adduct.eq(view.adduct)].groupby('anchor_key').ppm.median()
        pool = matches.groupby('anchor_key').ppm.median()
        center, method, count = FIXED, 'fixed', len(pool)
        for group, label in ((by_adduct, 'adduct'), (pool, 'instrument')):
            median = group.median() if len(group) >= MIN_ANCHORS else None
            if median is not None and (group - median).abs().median() <= 3:
                center, method, count = float(median), label, len(group)
                break
        fitted.append(center)
        methods.append({'adduct': view.adduct, 'method': method, 'anchors': count, 'center_ppm': center})
    return fitted, methods


def roman(options, errors, lib):
    if lib < .90 and errors[0] > 5:
        for index in range(1, min(len(options), 3)):
            if errors[index] <= 3:
                return [options[index], *options[:index], *options[index + 1:]]
    return options


def mt8(options, errors, lead):
    pairs = list(zip(options, errors, strict=True))
    if not np.isfinite(errors).any():
        return options
    if lead and errors[0] > 7:
        for index in range(1, min(len(pairs), 4)):
            if errors[index] <= 3:
                pairs[0], pairs[index] = pairs[index], pairs[0]
                break
    top = pairs[1:8]
    keep = [entry for entry in top if entry[1] <= 7]
    drop = [entry for entry in top if not entry[1] <= 7]
    return [item[0] for item in [*pairs[:1], *keep, *drop, *pairs[8:]]]


def freeze_panel(panel):
    panel_dir, replay_dir = (ROOT / p for p in PANELS[panel])
    scan_path = panel_dir / 'blind/casmi_blind_panel.parquet'
    order_path = PARITY / f'{panel}_head_tail.csv'
    baseline_receipt = ROOT / f'exp23/{panel}_official.json'
    baseline = lists(order_path)
    assert digest(order_path) == read(baseline_receipt)['policies']['ice_tail']['lists_sha256']
    assert digest(scan_path) == read(scan_path.with_name('blind_manifest.json'))['sha256']
    lib_path = replay_dir / 'frozen_candidate_evidence.parquet'
    values = pd.read_parquet(lib_path, columns=['molecule_id', 'library_max']).groupby('molecule_id').library_max
    assert values.nunique().le(1).all()
    lib = values.max().to_dict()
    scans = pd.read_parquet(scan_path, columns=['molecule_id', 'instrument_type', 'adduct', 'precursor_mz'])
    assert set(baseline) == set(scans.molecule_id) == set(lib)
    views = neutral_views(scans)
    anchors, identified, matched, apex_paths = anchors_from_apex(replay_dir, views)
    groups = {identity: rows for identity, rows in views.groupby('molecule_id')}
    out = {}
    diagnostics = {}
    for identity, options in baseline.items():
        data = groups.get(identity)
        ranked = {arm: options for arm in ARMS}
        if data is not None:
            masses = np.array([props(s)[0] for s in options])
            observed = data.neutral.to_numpy()
            neutral = float(np.median(observed))
            raw = signed_ppm(masses, neutral)
            fixed = np.abs(raw - FIXED)
            centers, uses = adaptive_centers(identity, data, anchors)
            corrected_mass = np.median(observed * (1 + np.array(centers) * 1e-6))
            # No fit uses the exact same formula and comparisons as the fixed arm.
            adaptive = np.abs(signed_ppm(masses, corrected_mass)) if any(u['method'] != 'fixed' for u in uses) else fixed
            spread = float((observed.max() - observed.min()) / abs(observed.mean()) * 1e6)
            known_lib = np.isfinite(lib[identity])
            protected = known_lib and lib[identity] < .90
            literal = protected and spread <= 5
            ranked.update(roman_zero=roman(options, np.abs(raw), lib[identity]),
                          roman_fixed=roman(options, fixed, lib[identity]),
                          roman_calibrated=roman(options, adaptive, lib[identity]),
                          r48_tail=mt8(options, fixed, False), r48_literal=mt8(options, fixed, literal),
                          r48_two_views=mt8(options, fixed, literal and len(observed) >= 2))
            diagnostics[identity] = {'views': len(observed), 'spread_ppm': spread,
                                     'lib_max': lib[identity] if known_lib else None,
                                     'ppm': [float(x) if np.isfinite(x) else None for x in raw],
                                     'adaptive_residual_ppm': [float(x) if np.isfinite(x) else None for x in adaptive],
                                     'estimates': uses}
        for arm, results in ranked.items():
            assert sorted(results) == sorted(options) and len(results) <= 25
        out[identity] = ranked
    anchor_rows = anchors[['molecule_id', 'anchor_key', 'instrument_type', 'adduct', 'ppm']].to_dict('records')
    path = HERE / f'{panel}_blind.json'
    save(path, {'lists': out, 'mass': diagnostics, 'anchors': anchor_rows,
                'apex_superthreshold_matches': matched, 'apex_identified_anchors': len(identified)})
    print(panel, 'anchors', len(identified), 'adaptive scans',
          sum(u['method'] != 'fixed' for d in diagnostics.values() for u in d['estimates']),
          'changed lists', {arm: sum(x['base'] != x[arm] for x in out.values()) for arm in ARMS}, flush=True)
    return (scan_path, order_path, baseline_receipt, lib_path, *apex_paths), path


def profile(values):
    x = np.asarray(values, dtype=float)
    median = float(np.median(x))
    raw_error = {name: {f'within_{d}ppm': float((np.abs(x-center) <= d).mean()) for d in (3,5,7)}
                 for name, center in (('zero', 0), ('fixed', FIXED), ('group_median', median))}
    return {'rows': len(x), 'median_ppm': median, 'mad_ppm': float(np.median(np.abs(x-median))),
            'q05_ppm': float(np.quantile(x, .05)), 'q95_ppm': float(np.quantile(x, .95)), **raw_error}


def enveda_profile(repo):
    path = repo / 'data/train.parquet'
    scan_arrow = pq.read_table(path, columns=['instrument_type', 'adduct', 'precursor_mz', 'normalized_smiles', 'inchikey14'],
                               filters=[('ingest_lib', '=', 'enveda-np-examples')])
    buf = pa.BufferOutputStream()
    with pa.ipc.new_stream(buf, scan_arrow.schema) as writer:
        writer.write_table(scan_arrow)
    scan_hash = sha256(buf.getvalue()).hexdigest()
    source = scan_arrow.to_pandas()
    frame = neutral_views(source)
    frame['exact'] = frame.normalized_smiles.map(lambda x: props(x)[0])
    assert frame.exact.notna().all()
    frame['ppm'] = signed_ppm(frame.exact, frame.neutral)
    strata = {f'{instrument} {adduct}': {'identities': int(values.inchikey14.nunique()), **profile(values.ppm)}
              for (instrument, adduct), values in frame.groupby(['instrument_type', 'adduct'])}
    per_identity = frame.groupby('inchikey14').ppm.median()
    save(HERE / 'enveda_public.json', {'source': str(path), 'source_bytes': path.stat().st_size,
                                     'selected_arrow_sha256': scan_hash, 'total_scans': len(source),
                                     'total_identities': int(source.inchikey14.nunique()),
                                     'unsupported_adducts': source.loc[~source.index.isin(frame.index), 'adduct'].value_counts().to_dict(),
                                     'per_scan': profile(frame.ppm), 'per_identity': profile(per_identity), 'strata': strata})


def freeze(repo):
    input_paths, public = read_sources()
    artifacts = []
    for panel in PANELS:
        consumed, output = freeze_panel(panel)
        input_paths.extend(consumed)
        artifacts.append(output)
    save(HERE / 'freeze.json', {'protocol_sha256': digest(HERE / 'PROTOCOL.md'), 'code_sha256': digest(Path(__file__)),
                               'inputs': {p.relative_to(ROOT).as_posix(): digest(p) for p in input_paths},
                               'outputs': {p.name: digest(p) for p in artifacts}, 'public_r48_receipts': public})
    enveda_profile(repo)


def oracle(frame):
    wrong = frame[frame.rank_base.ne(1)]
    found = wrong[wrong.rank_base.gt(1)]
    different = found[found.formula_different]
    return {'top1_wrong': len(wrong), 'truth_in_top25_below_head': len(found),
            'same_formula_when_truth_below_head': int((~found.formula_different).sum()),
            'different_formula_truth_at_2_3': int(different.rank_base.le(3).sum()),
            'different_formula_truth_at_2_4': int(different.rank_base.le(4).sum()),
            'different_formula_truth_at_2_25': len(different),
            'different_formula_truth_at_2_3_after_fixed_ppm': int(different.roman_fixed_mass_eligible.sum()),
            'different_formula_truth_at_2_3_after_fixed_ppm_and_lib': int(different.roman_fixed_eligible.sum()),
            'different_formula_truth_at_2_3_after_adaptive_ppm_and_lib': int(different.roman_calibrated_eligible.sum()),
            'different_formula_truth_at_2_4_after_r48_guards': int(different.r48_literal_eligible.sum()),
            'different_formula_truth_at_2_4_after_r48_guards_and_multiview': int(different.r48_two_views_eligible.sum())}


def evaluate():
    sys.path.insert(0, str(ROOT / 'exp15'))
    from audit_lists import scorer

    frozen = read(HERE / 'freeze.json')
    assert frozen['protocol_sha256'] == digest(HERE / 'PROTOCOL.md') and frozen['code_sha256'] == digest(Path(__file__))
    assert all(digest(ROOT / path) == h for path, h in frozen['inputs'].items())
    assert all(digest(HERE / path) == h for path, h in frozen['outputs'].items())
    official = scorer()
    for key in ('canonicalize_smiles_to_ik14', 'heavy_atom_composition'):
        official[key] = lru_cache(None)(official[key])
    report = {}
    for panel, (lab, _) in PANELS.items():
        truth = pd.read_json(ROOT / lab / 'labels.json').set_index('molecule_id')
        reference = pd.read_csv(ROOT / f'exp23/{panel}_pairs.csv')
        original = reference[reference.policy.eq('ice_tail')].set_index('molecule_id').final_rank
        previous = read(ROOT / f'exp23/{panel}_official.json')['policies']['ice_tail']
        assert set(original.index) == set(truth.index)
        assert original.eq(1).sum() == previous['firsts'] and original.gt(0).sum() == previous['official_hits']
        assert np.isclose(original.map(lambda x: 1/x if x else 0).mean(), previous['mrr'])
        data = read(HERE / f'{panel}_blind.json')
        results = []
        for identity, choices in data['lists'].items():
            ranks = {'rank_base': int(original[identity])}
            for arm in ARMS[1:]:
                row = choices[arm]
                if row == choices['base']:
                    score = 1 / original[identity] if original[identity] else 0
                else:
                    actual = truth.loc[[identity], ['smiles']].reset_index()
                    output = pd.DataFrame({'molecule_id': [identity], 'smiles': [';'.join(row)]})
                    score = official['score'](actual, output, 'molecule_id')
                ranks[f'rank_{arm}'] = round(1 / score) if score else 0
            label_formula = props(truth.at[identity, 'smiles'])[1]
            leader_formula = props(choices['base'][0])[1]
            flags = {'formula_different': bool(label_formula and leader_formula and label_formula != leader_formula)}
            effects = {f'changed_{arm}': choices[arm] != choices['base'] for arm in ARMS[1:]}
            heads = {f'swapped_{arm}': choices[arm][0] != choices['base'][0] for arm in ARMS[1:]}
            d = data['mass'].get(identity)
            if d and ranks['rank_base'] > 1:
                k = ranks['rank_base'] - 1
                fixed = [abs(v-FIXED) if v is not None else np.inf for v in d['ppm']]
                adapted = [abs(v) if v is not None else np.inf for v in d['adaptive_residual_ppm']]
                lib = d['lib_max'] is not None and d['lib_max'] < .90
                fixed_fit = k <= 2 and np.isfinite(fixed[0]) and fixed[0] > 5 and fixed[k] <= 3
                r48_fit = k <= 3 and np.isfinite(fixed[0]) and fixed[0] > 7 and fixed[k] <= 3 and lib and d['spread_ppm'] <= 5
                flags.update(roman_fixed_mass_eligible=fixed_fit, roman_fixed_eligible=fixed_fit and lib,
                             roman_calibrated_eligible=k <= 2 and np.isfinite(adapted[0]) and adapted[0] > 5 and adapted[k] <= 3 and lib,
                             r48_literal_eligible=r48_fit, r48_two_views_eligible=r48_fit and d['views'] >= 2)
            results.append({'molecule_id': identity, 'name': truth.at[identity, 'name'],
                            'native_views': d['views'] if d else 0, **ranks, **effects, **heads, **flags})
        records = pd.DataFrame(results)
        records.to_csv(HERE / f'{panel}_evaluated.csv', index=False)
        panel_report = {'oracle': oracle(records), 'policies': {},
                        'apex_identified_anchors': data['apex_identified_anchors'],
                        'apex_superthreshold_matches': data['apex_superthreshold_matches'],
                        'mass_available': len(data['mass'])}
        for arm in ARMS:
            rank = records[f'rank_{arm}']
            base = records.rank_base
            mrr = rank.map(lambda r: 1/r if r else 0).mean()
            policy = {'mrr25': float(mrr), 'delta_mrr25': float(mrr - previous['mrr']),
                      'top1': int(rank.eq(1).sum()), 'top25': int(rank.gt(0).sum()),
                      'top1_gained': int((rank.eq(1) & base.ne(1)).sum()),
                      'top1_lost': int((rank.ne(1) & base.eq(1)).sum()),
                      'rescues_top25': int((rank.gt(0) & base.eq(0)).sum()),
                      'lost_top25': int((rank.eq(0) & base.gt(0)).sum())}
            if arm != 'base':
                policy['lists_changed'] = int(records[f'changed_{arm}'].sum())
                policy['heads_changed'] = int(records[f'swapped_{arm}'].sum())
                policy['singleton_heads_changed'] = int((records[f'swapped_{arm}'] & records.native_views.eq(1)).sum())
            panel_report['policies'][arm] = policy
        report[panel] = panel_report
        print(panel, panel_report['oracle'], flush=True)
    save(HERE / 'results.json', report)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase', choices=('freeze', 'evaluate'))
    cli.add_argument('--repo', type=Path, required=True)
    opts = cli.parse_args()
    assert rdBase.rdkitVersion == '2026.03.3'
    RDLogger.DisableLog('rdApp.*')
    if opts.phase == 'freeze':
        freeze(opts.repo)
    else:
        evaluate()
