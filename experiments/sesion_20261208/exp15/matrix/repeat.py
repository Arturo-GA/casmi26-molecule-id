"""Repeat the frozen matrix test with measured HCD 40/60 eV scans."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from run import CACHE, ENERGIES, ROOT, cached_simulations, check, cosine, digest, lists
from run import lock_json, normalized, read_mgf, scans, scorer

HERE = Path(__file__).resolve().parent
RY = ROOT / 'exp03/panel'
RAW = RY / 'raw/rypar.mgf'
ORIGINAL = HERE / 'rypar'
DEST = HERE / 'replicates'
sys.path.insert(0, str(RY))
from build import read_rypar


def scan_key(adduct, instrument, energy, mass, peaks, intensities):
    return (adduct, instrument, energy, mass, tuple(peaks), tuple(intensities))


def acquisition_census(query):
    manifest = json.loads((RY / 'manifest.json').read_bytes())
    assert digest(RAW) == manifest['sources']['rypar']['sha256']
    computed = defaultdict(list)
    series = defaultdict(list)
    for m, masses, intensity in read_rypar(RAW):
        if m.get('MSLEVEL') != '2' or not intensity:
            continue
        measured_mass = float(m['PEPMASS'])
        peak = max(intensity)
        relative = [v/peak for v in intensity]
        record = m, measured_mass, masses, relative
        computed[scan_key(m.get('ADDUCT'), m.get('INSTRUMENT'), m.get('COLLISION_ENERGY'),
                          measured_mass, masses, relative)].append(record)
        series[m.get('INCHIKEY')].append(record)
    original = pd.read_parquet(query)
    original = original.assign(neg=original.adduct.eq('[M-H]-')).sort_values(
        ['molecule_id', 'neg', 'spectrum_id'], ascending=[True, False, True]).drop_duplicates('molecule_id')
    repeats = {}
    for row in original.itertuples(index=False):
        fingerprint = scan_key(row.adduct, row.instrument_type, row.collision_energy_orig, row.precursor_mz,
                               row.ms2_mzs, row.ms2_normalized_intensities)
        baseline, = computed[fingerprint]
        m = baseline[0]
        if row.neg and any(m.get(k) != v for k, v in {
                'ADDUCT': '[M-H]-', 'IONMODE': '-', 'FRAGMENTATION_METHOD': 'HCD',
                'MS_MS_TYPE': 'MS2', 'AUTHORS': 'Tomas Rypar, BOKU University'}.items()):
            raise ValueError('Unexpected original acquisition')
        rows = {}
        for energy in (40, 60):
            choices = [r for r in series[m['INCHIKEY']]
                       if all(r[0].get(k) == v for k, v in {
                           'INSTRUMENT': m['INSTRUMENT'], 'AUTHORS': m['AUTHORS'], 'MS_MS_TYPE': 'MS2',
                           'FRAGMENTATION_METHOD': 'HCD', 'ADDUCT': '[M-H]-', 'IONMODE': '-',
                           'COLLISION_ENERGY': f'{energy} eV (absolute)'}.items())]
            if not choices:
                continue
            meta, precursor, mz, intensity = min(choices, key=lambda r: r[0]['FEATURE_ID'])
            expected = float(meta['EXACTMASS']) - 1.007276466621
            if meta['FEATURE_ID'] == m['FEATURE_ID'] or abs(precursor - expected) > expected * 50e-6:
                raise ValueError('Alternative precursor is incompatible or record equals original')
            if row.neg and (meta.get('CHARGE') != m.get('CHARGE') or abs(precursor / row.precursor_mz - 1) > 50e-6):
                raise ValueError('Charge field or experimental precursor differs across replicates')
            rows[str(energy)] = dict(accession=meta['FEATURE_ID'], matching_accessions=len(choices),
                instrument=meta['INSTRUMENT'], laboratory=meta['AUTHORS'], source_charge=meta.get('CHARGE'),
                ion_mode=meta['IONMODE'], adduct=meta['ADDUCT'], precursor=precursor, mz=mz, intensity=intensity,
                usable_peaks=len(normalized(mz, intensity, precursor)[0]))
        repeats[row.molecule_id] = dict(original_accession=m['FEATURE_ID'], original_negative=bool(row.neg),
                                        original_method=m['FRAGMENTATION_METHOD'], acquisitions=rows)
    return repeats


def compare(windows, spectra, sims):
    rows = []
    for group in windows:
        mid, donor = group['molecule_id'], group['donor']
        if mid not in spectra or donor not in spectra:
            rows.append(dict(molecule_id=mid, donor=donor, fully_scored=False,
                             proposals=dict(real=None, control=None), candidates=[]))
            continue
        real, other = spectra[mid], spectra[donor]
        real_peaks = normalized(real['mz'], real['intensity'], real['precursor'])
        shifted = np.asarray(other['mz']) + real['precursor'] - other['precursor']
        control = normalized(shifted, other['intensity'], real['precursor'])
        scores = []
        for c in group['candidates']:
            views = [sims.get((c['smiles'], e)) for e in ENERGIES]
            scores.append(dict(**c, cosines=dict(
                real=[cosine(real_peaks, s) if s else None for s in views],
                control=[cosine(control, s) if s else None for s in views])))
        active = all(all(x is not None for x in c['cosines']['real']) for c in scores)
        proposals = {}
        for arm in ('real', 'control'):
            proposed = None
            if active:
                ordered = sorted([(float(np.mean(c['cosines'][arm])), c['source'], c['smiles'])
                                  for c in scores], reverse=True)
                if ordered[0][0] > ordered[1][0] and ordered[0][1] == 'matrix':
                    proposed = ordered[0][2]
            proposals[arm] = proposed
        rows.append(dict(molecule_id=mid, donor=donor, fully_scored=active, proposals=proposals,
                         candidates=scores))
    return rows


def freeze():
    query, _, _, frozen = check('rypar', ORIGINAL)
    baseline_predictions = json.loads((ORIGINAL / 'predictions.json').read_bytes())
    assert baseline_predictions['inputs_sha256'] == digest(ORIGINAL / 'frozen_input.json')
    assert baseline_predictions['mgf_sha256'] == digest(ORIGINAL / 'fiora.mgf')
    source = acquisition_census(query)
    lock_json(DEST / 'acquisitions.json', source)
    predicted = cached_simulations()
    sim = read_mgf(ORIGINAL / 'fiora.mgf')
    for token, smi, _, e, _ in pd.read_csv(ORIGINAL / 'jobs.csv').itertuples(index=False):
        if token in sim and len(sim[token][0]):
            predicted[(smi, int(e))] = sim[token]
    original = scans(query)
    reference = {mid: dict(mz=r.ms2_mzs, intensity=r.ms2_normalized_intensities, precursor=r.precursor_mz)
                 for mid, r in original.iterrows()}
    assert compare(frozen['windows'], reference, predicted) == baseline_predictions['decisions']
    additions = dict()
    for e in ('40', '60'):
        scans_at_e = {mid: r['acquisitions'][e] for mid, r in source.items() if e in r['acquisitions']}
        additions[e] = compare(frozen['windows'], scans_at_e, predicted)
        print(e, len(scans_at_e), sum(r['fully_scored'] for r in additions[e]), flush=True)
    paths = [query, RAW, ORIGINAL / 'frozen_input.json', ORIGINAL / 'predictions.json', ORIGINAL / 'fiora.mgf',
             CACHE / 'fiora.mgf', HERE / 'REPETICION_PROTOCOLO.md', DEST / 'acquisitions.json', Path(__file__)]
    lock_json(DEST / 'predictions.json', dict(original_scores_exactly_reproduced=True,
              input_sha256={str(p.relative_to(ROOT)): digest(p) for p in paths}, by_energy=additions))
    print(digest(DEST / 'predictions.json'))


def evaluate():
    saved = json.loads((DEST / 'predictions.json').read_bytes())
    assert all(digest(ROOT / rel) == sha for rel, sha in saved['input_sha256'].items())
    queries, base_path, _, _ = check('rypar', ORIGINAL)
    official = scorer()
    key = official['canonicalize_smiles_to_ik14']
    composition = official['heavy_atom_composition']
    labels = pd.read_json(RY / 'labels.json').set_index('molecule_id')
    original = pd.read_csv(ORIGINAL / 'paired.csv').set_index('molecule_id')
    assert digest(ORIGINAL / 'predictions.json') == json.loads((ORIGINAL / 'results.json').read_bytes())['frozen_output_sha256']
    base = lists(base_path)
    source = json.loads((DEST / 'acquisitions.json').read_bytes())
    qc = json.loads((RY / 'label_qc.json').read_bytes())
    assert qc['blind_panel_sha256'] == digest(queries)
    excluded = {r['molecule_id'] for r in qc['exclude_from_sensitivity']}
    recovered = original.index[original.scored_generated_exact & original.base.eq(0)].tolist()
    counts = {}
    detail = []
    for energy, decisions in saved['by_energy'].items():
        rows = {x['molecule_id']: x for x in decisions}
        covered = {mid for mid, r in source.items() if energy in r['acquisitions']}
        counts[energy] = dict(all=len(base), with_measured=len(covered),
                              same_original_negative=sum(source[mid]['original_negative'] for mid in covered),
                              matrix_groups=len(decisions), fully_scored=sum(r['fully_scored'] for r in decisions))
        for mid in recovered:
            row = rows.get(mid)
            query = source[mid]['acquisitions'].get(energy)
            truth = labels.at[mid, 'truth_metric_key']
            evidence = dict(energy=int(energy), molecule_id=mid, name=labels.at[mid, 'name'])
            if query:
                evidence.update(accession=query['accession'], precursor=query['precursor'],
                                peaks_below_precursor=query['usable_peaks'],
                                peaks_mz=normalized(query['mz'],query['intensity'],query['precursor'])[0].tolist())
            if row and row['fully_scored']:
                for arm in ('real', 'control'):
                    scores = [(c, float(np.mean(c['cosines'][arm]))) for c in row['candidates']]
                    own = next(v for c, v in scores if c['source'] == 'matrix' and c['metric_key'] == truth)
                    evidence[arm] = dict(score=own, rank_best=1+sum(x > own for c,x in scores),
                        rank_worst=sum(x >= own for c,x in scores),
                        matrix_rank_best=1+sum(x > own and c['source'] == 'matrix' for c,x in scores),
                        matrix_rank_worst=sum(x >= own and c['source'] == 'matrix' for c,x in scores),
                        highest_native=max(v for c,v in scores if c['source'] == 'native'),
                        group_size=len(scores), proposed=row['proposals'][arm] is not None)
            detail.append(evidence)
        for label, cohort in [('raw', list(base)), ('source_qc', [mid for mid in base if mid not in excluded])]:
            pair = {}
            for arm in ('real', 'control'):
                tally = Counter({'changed': 0, 'rescued': 0, 'lost': 0})
                delta = []
                for mid in cohort:
                    before = int(original.at[mid, 'base'])
                    proposal = rows.get(mid, {}).get('proposals', {}).get(arm)
                    after = before
                    if proposal:
                        tally['changed'] += 1
                        gold = labels.at[mid, 'smiles']
                        is_hit = composition(proposal) == composition(gold) and key(proposal) == key(gold)
                        if not before and is_hit:
                            after = min(25, 1 + len(base[mid]))
                            tally['rescued'] += 1
                        if before == 25 and not is_hit:
                            after = 0
                            tally['lost'] += 1
                    delta.append((1/after if after else 0.) - (1/before if before else 0.))
                pair[arm] = dict(**tally, delta_mrr=float(np.mean(delta)))
            counts[energy][label] = dict(n=len(cohort), **pair)
    receipt = dict(predictions_sha256=digest(DEST / 'predictions.json'), by_energy=counts,
                   originally_recoverable=detail)
    lock_json(DEST / 'results.json', receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['freeze', 'evaluate'])
    args = parser.parse_args()
    DEST.mkdir(exist_ok=True)
    globals()[args.phase]()
