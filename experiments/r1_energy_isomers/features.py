"""Candidate-conditioned fragmentation features; no labels used in extraction."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import fragment_engine as engine

HERE = Path(__file__).resolve().parent
CACHE = HERE / 'cache'
PHASE_NAMES = [
    'one_intensity', 'two_only_intensity', 'one_sqrt_intensity', 'two_only_sqrt_intensity',
    'one_peak_fraction', 'two_only_peak_fraction', 'one_mass_weighted', 'two_mass_weighted',
    'any_rarity_intensity', 'any_unique_intensity', 'one_rarity_intensity',
    'shared_one_intensity', 'shared_two_intensity', 'unshared_one_intensity', 'unshared_two_intensity',
]
STRUCTURE_NAMES = ['heavy_atoms', 'bonds', 'rings', 'log_one_fragment_count', 'log_two_fragment_count']

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_inputs():
    pins = json.loads((CACHE / 'READY.json').read_text())
    for name, sha in pins['files'].items():
        assert digest(CACHE / name) == sha, f'Frozen input changed: {name}'
    assert digest(HERE / 'PROTOCOL.txt') == pins['protocol_sha256']
    return [json.loads((CACHE / name).read_text()) for name in ('panel.json', 'candidates.json', 'spectra.json')]

def matches(mz, neutral_masses):
    """At least one of the registered proton/H-shift explanations, per peak."""
    if not len(neutral_masses):
        return np.zeros(len(mz), bool)
    tol = np.maximum(0.005, mz * 5e-6)
    q = mz[None, :] - engine.PROTON - np.arange(-2, 4)[:, None] * engine.H
    return (np.searchsorted(neutral_masses, q + tol, 'right') >
            np.searchsorted(neutral_masses, q - tol, 'left')).any(axis=0)

def shared_peaks(mz, other):
    tol = np.maximum(0.005, mz * 5e-6)
    return np.searchsorted(other, mz + tol, 'right') > np.searchsorted(other, mz - tol, 'left')

def phase_features(one, two, spectrum, other_mz):
    mz, it = np.asarray(spectrum['mz']), np.asarray(spectrum['it'])
    two = two & ~one
    any_hit = one | two
    linear = it / it.sum()
    sqrt = np.sqrt(it); sqrt /= sqrt.sum()
    mass = linear * mz / spectrum['prec']
    common = shared_peaks(mz, other_mz)
    rarity = 1.0 / np.maximum(1, any_hit.sum(axis=0))
    one_rarity = 1.0 / np.maximum(1, one.sum(axis=0))
    return np.column_stack([
        one @ linear, two @ linear, one @ sqrt, two @ sqrt,
        one.mean(axis=1), two.mean(axis=1), one @ mass, two @ mass,
        any_hit @ (linear * rarity), any_hit @ (linear * (any_hit.sum(axis=0) == 1)),
        one @ (linear * one_rarity), one @ (linear * common), two @ (linear * common),
        one @ (linear * ~common), two @ (linear * ~common),
    ])

def extract_query(row, spectra, levels):
    sides = [spectra[str(row[s + '_row'])] for s in ('low', 'high')]
    out = []
    for i, spectrum in enumerate(sides):
        mz = np.asarray(spectrum['mz'])
        one = np.stack([matches(mz, np.sort(np.concatenate(levels[k][:2]))) for k in row['candidates']])
        two = np.stack([matches(mz, levels[k][2]) for k in row['candidates']])
        out.append(phase_features(one, two, spectrum, np.asarray(sides[1-i]['mz'])))
    return np.stack(out, axis=1)

def encode(phase, structure, arm, signs=None):
    mean = phase.mean(axis=1)
    delta = phase[:, 1] - phase[:, 0]
    parts = [structure, mean]
    names = STRUCTURE_NAMES + ['mean_' + n for n in PHASE_NAMES]
    if arm != 'aggregate':
        parts.append(np.abs(delta)); names += ['abs_delta_' + n for n in PHASE_NAMES]
    if arm in ('ordered', 'random_direction'):
        if signs is not None:
            delta = delta * np.asarray(signs)[:, None]
        parts.append(delta); names += ['signed_delta_' + n for n in PHASE_NAMES]
    return np.column_stack(parts), names

def self_checks(panel, bank, spectra, levels):
    row = panel[0]
    phase = extract_query(row, spectra, levels)
    st = np.zeros((len(row['candidates']), len(STRUCTURE_NAMES)))
    for arm in ('aggregate', 'unordered'):
        np.testing.assert_allclose(encode(phase, st, arm)[0], encode(phase[:, ::-1], st, arm)[0])
    ordered = encode(phase, st, 'ordered')[0]
    flipped = encode(phase[:, ::-1], st, 'ordered')[0]
    np.testing.assert_allclose(ordered[:, :-len(PHASE_NAMES)], flipped[:, :-len(PHASE_NAMES)])
    np.testing.assert_allclose(ordered[:, -len(PHASE_NAMES):], -flipped[:, -len(PHASE_NAMES):])
    reverse = dict(row, candidates=row['candidates'][::-1])
    np.testing.assert_allclose(extract_query(reverse, spectra, levels), phase[::-1])
    scaled = dict(spectra)
    for side in ('low', 'high'):
        key = str(row[side + '_row'])
        scaled[key] = dict(spectra[key], it=(np.asarray(spectra[key]['it']) * 123.0).tolist())
    np.testing.assert_allclose(extract_query(row, scaled, levels), phase, atol=1e-12)
    # A synthetic exact fragment is matched, an impossible mass is not.
    ions = np.array([100.0 + engine.PROTON, 512.345])
    assert matches(ions, np.array([100.0])).tolist() == [True, False]
    assert np.isfinite(phase).all()
    return ['input_hashes', 'unordered_swap_invariance', 'ordered_sign_flip',
            'candidate_permutation_equivariance', 'intensity_scale_invariance', 'synthetic_mass_match']

def main():
    t0 = time.monotonic()
    threadpool_limits(limits=1)
    assert engine.HAVE_NUMBA, 'Do not silently use the slow Python fallback'
    panel, bank, spectra = load_inputs()
    feature_file = CACHE / 'features.npz'
    meta_file = CACHE / 'features_meta.json'
    if feature_file.exists() or meta_file.exists():
        raise RuntimeError('Feature cache already exists; verify/reuse it, do not overwrite')
    required = sorted({k for row in panel for k in row['candidates']})
    levels = {}
    print(f'Enumerating {len(required)} structures, 0/1/2 cuts, one CPU thread', flush=True)
    for i, k in enumerate(required):
        p = bank[k]
        lv = engine.fragment_levels(p['smiles'], max_breaks=2, max_bonds_2=65)
        assert lv is not None and len(lv) == 3
        # Catch unsupported isotopic structures or graph/mass inconsistencies.
        assert abs(lv[0][0] - p['mass']) < 0.001, (k, lv[0][0], p['mass'])
        levels[k] = lv
        if (i + 1) % 2000 == 0:
            elapsed = time.monotonic() - t0
            print(f'Fragments {i+1}/{len(required)}, {elapsed:.1f}s; estimated enumeration remaining '
                  f'{elapsed * (len(required)/(i+1)-1):.0f}s', flush=True)
    checks = self_checks(panel, bank, spectra, levels)
    phases, structs, offsets = [], [], [0]
    truth = []
    for i, row in enumerate(panel):
        phase = extract_query(row, spectra, levels)
        phases.append(phase)
        structs.append([[bank[k]['heavy'], bank[k]['bonds'], bank[k]['rings'],
                         np.log1p(len(levels[k][1])), np.log1p(len(levels[k][2]))] for k in row['candidates']])
        offsets.append(offsets[-1] + len(row['candidates']))
        truth.append(row['candidates'].index(row['key']))
        if (i+1) % 100 == 0:
            print(f'Evidence {i+1}/{len(panel)}, elapsed {time.monotonic()-t0:.1f}s', flush=True)
    phase = np.concatenate(phases); structure = np.concatenate(structs)
    assert phase.shape == (offsets[-1], 2, len(PHASE_NAMES))
    assert np.isfinite(phase).all() and np.isfinite(structure).all()
    np.savez_compressed(feature_file, phase=phase, structure=structure,
                        offsets=np.asarray(offsets), truth=np.asarray(truth))
    meta = dict(phase_names=PHASE_NAMES, structure_names=STRUCTURE_NAMES, checks=checks,
                n_queries=len(panel), n_candidate_rows=offsets[-1], n_structures=len(required),
                elapsed_seconds=time.monotonic()-t0, features_sha256=digest(feature_file),
                input_manifest_sha256=digest(CACHE/'READY.json'),
                extractor_sha256=digest(__file__), engine_sha256=digest(HERE/'fragment_engine.py'))
    meta_file.write_text(json.dumps(meta, indent=2), encoding='utf-8')
    run = Path(os.environ.get('CASMI_RUN_DIR', CACHE))
    (run/'metrics.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print('FEATURES COMPLETE', json.dumps(meta), flush=True)

if __name__ == '__main__':
    main()
