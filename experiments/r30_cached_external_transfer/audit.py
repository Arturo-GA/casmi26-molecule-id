"""Post-run checks of fixed inputs, raw matches, stored rankings and statistics."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import *
sys.path.insert(0, str(R29 / 'upload'))
from chemistry_runtime import candidate, clean
import pandas as pd
from collections import Counter


def main():
    start = time.monotonic()
    manifest = read(HERE / 'prepared_manifest.json')
    frozen = read(HERE / 'prediction_freeze.json')
    result = read(HERE / 'results/evaluation.json')
    pins = 0
    for file, digest in read(HERE / 'run_freeze.json')['code'].items():
        assert sha(HERE / file) == digest
        pins += 1
    for file, digest in manifest['sources'].items():
        assert sha(file) == digest
        pins += 1
    for file, digest in manifest['files'].items():
        assert sha(HERE / 'inputs' / file) == digest
        pins += 1
    for model in manifest['models']:
        assert sha(model['path']) == model['sha256']
        pins += 1
    assert sha(HERE / 'results/predictions.npz') == frozen['predictions_sha256']
    assert sha(HERE / 'prepared_manifest.json') == frozen['prepared_manifest_sha256']
    assert sha(HERE / 'prediction_freeze.json') == result['prediction_freeze_sha256']
    assert frozen['utc'] < result['utc']
    pins += 3
    records = read(HERE / 'inputs/candidates.json')
    supported = {r['feature_index']: r for r in records if r['feature_index'] is not None}
    assert len(supported) == manifest['supported_pairs'] == 10019
    arrays = {k: np.load(HERE / f'inputs/{k}.npy', mmap_mode='r') for k in
              ['molecule_fp', 'ion_fp', 'descriptors', 'offsets', 'weights', 'shuffled_weights']}
    off = arrays['offsets']
    assert off[-1] == manifest['ions'] and len(off) == len(supported) + 1
    queries = pd.read_parquet(R10 / 'upload/queries.parquet')
    assert all(len(x) == 0 for x in queries.collision_energy_ev)
    observed = {mid: [clean(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
                     for r in g.itertuples()] for mid, g in queries[queries.adduct == '[M+H]+'].groupby('molecule_id')}
    per = read(HERE / 'results/per_query.json')
    changed = {r['molecule_id'] for r in per if (r['ranks']['baseline'] == 1) !=
               (r['ranks']['r28_full_ensemble'] == 1)}
    chosen = set(np.random.default_rng(30099).choice(len(supported), 128, replace=False).tolist())
    chosen.update(i for i, r in supported.items() if r['molecule_id'] in changed and r['baseline_rank'] <= 3)
    chosen = sorted(chosen)
    mol, frag, desc, weights, shuffled, offsets = [], [], [], [], [], [0]
    dense_matches = 0
    for i in chosen:
        r = supported[i]
        f = candidate(r['smiles'])
        a, b = off[i:i + 2]
        assert f['supported'] and len(f['mass']) == b - a
        np.testing.assert_array_equal(f['molecular_fp'], arrays['molecule_fp'][i])
        np.testing.assert_array_equal(f['ion_fp'], arrays['ion_fp'][a:b])
        np.testing.assert_array_equal(f['descriptors'], arrays['descriptors'][a:b])
        views = observed[r['molecule_id']]
        w = np.zeros(b - a)
        for x in views:
            hit = np.zeros(b - a)
            for mass in x:
                index = int(np.argmin(np.abs(f['mass'] - mass)))
                if abs(f['mass'][index] - mass) <= max(.005, 5e-6 * max(mass, f['mass'][index])):
                    hit[index] = 1
            w += hit / np.sqrt(max(1, len(x))) / len(views)
            dense_matches += 1
        np.testing.assert_allclose(w, arrays['weights'][a:b], rtol=1e-7, atol=1e-8)
        for e in range(3):
            np.testing.assert_array_equal(np.sort(arrays['shuffled_weights'][a:b, e]), np.sort(arrays['weights'][a:b]))
        mol.append(f['molecular_fp']); frag.append(f['ion_fp']); desc.append(f['descriptors'])
        weights.append(w); shuffled.append(arrays['shuffled_weights'][a:b]); offsets.append(offsets[-1] + b - a)
    check = HERE / 'checks'
    check.mkdir(exist_ok=True)
    np.savez_compressed(check / 'numerical_inputs.npz', indices=np.array(chosen), mol=np.stack(mol),
                        frag=np.concatenate(frag), desc=np.concatenate(desc), weights=np.concatenate(weights),
                        shuffled=np.concatenate(shuffled), offsets=np.array(offsets))
    predictions = np.load(HERE / 'results/predictions.npz')
    by = {}
    for r in records:
        by.setdefault(r['molecule_id'], []).append(r)
    comparisons = 0
    for name in ['r28_full_ensemble', 'r28_linear_ensemble', 'r28_descriptors_ensemble', 'uniform']:
        csv = pd.read_csv(HERE / f'results/{name}.csv', dtype=str).set_index('molecule_id')
        for mid, rows in by.items():
            rows = sorted(rows, key=lambda r: r['baseline_rank'])
            original = [r['smiles'] for r in rows]
            expected = original.copy()
            groups = {}
            for i, r in enumerate(rows):
                if r['formula'] is not None:
                    groups.setdefault(r['formula'], []).append(i)
            for slots in groups.values():
                if len(slots) < 2 or any(not rows[i]['supported'] for i in slots):
                    continue
                values = {i: float(predictions[name][rows[i]['feature_index']]) for i in slots}
                ordered = sorted(slots, key=lambda i: (-values[i], i))
                score = {i: .70 / (3 + slots.index(i) + 1) + .30 / (3 + ordered.index(i) + 1) for i in slots}
                merged = sorted(slots, key=lambda i: (-score[i], i))
                for dest, source in zip(slots, merged):
                    expected[dest] = original[source]
            assert csv.loc[mid, 'smiles'].split(';') == expected
            comparisons += 1
    reference = {r['molecule_id']: r for r in read(R10 / 'output/r10_per_query.json')}
    for r in per:
        if r['molecule_id'] in reference:
            rank = r['ranks']['baseline']
            assert (1 / rank if rank else 0) == reference[r['molecule_id']]['baseline']
    metrics_checked = 0
    for stratum, methods in result['metrics'].items():
        selected = [r for r in per if stratum == 'all512' or
                    (stratum == 'primary_compatible414' and r['supported_query']) or
                    stratum == 'historical_' + r['historical_split']]
        for name, expected in methods.items():
            ranks = [r['ranks'][name] for r in selected]
            computed = dict(n=len(ranks), mrr25=sum(1 / r if r else 0 for r in ranks) / len(ranks),
                            top1=ranks.count(1), top3=sum(0 < r <= 3 for r in ranks), recall25=sum(r > 0 for r in ranks))
            for key in computed:
                assert abs(computed[key] - expected[key]) < 1e-12
            metrics_checked += 1
    primary = [r for r in per if r['supported_query']]
    scaffolds = sorted({r['scaffold'] for r in primary})
    rivals = list(result['contrasts_primary414'])
    sums = np.zeros((len(scaffolds), len(rivals)))
    counts = np.zeros(len(scaffolds))
    for r in primary:
        g = scaffolds.index(r['scaffold']); counts[g] += 1
        rank = r['ranks']['r28_full_ensemble']; rr = 1 / rank if rank else 0
        for j, name in enumerate(rivals):
            other = r['ranks'][name]
            sums[g, j] += rr - (1 / other if other else 0)
    rng = np.random.default_rng(30031)
    bootstrap = []
    for _ in range(5000):
        frequencies = np.bincount(rng.integers(len(scaffolds), size=len(scaffolds)), minlength=len(scaffolds))
        bootstrap.append((frequencies @ sums) / (frequencies @ counts))
    intervals = np.quantile(bootstrap, [.025, .975], axis=0)
    for j, name in enumerate(rivals):
        np.testing.assert_allclose(intervals[:, j], result['contrasts_primary414'][name]['ci95'], rtol=0, atol=1e-12)
        assert abs(sums[:, j].sum() / len(primary) - result['contrasts_primary414'][name]['delta']) < 1e-12
    assert result['status'] == 'TRANSFER_NOT_ESTABLISHED'
    corrected = sum(r['ranks']['baseline'] != 1 and r['ranks']['r28_full_ensemble'] == 1 for r in primary)
    damaged = sum(r['ranks']['baseline'] == 1 and r['ranks']['r28_full_ensemble'] != 1 for r in primary)
    assert corrected == result['top1_corrected'] == 4 and damaged == result['top1_damaged'] == 4
    save(check / 'audit.json', dict(status='PASS_POSTRUN_DATA_RANKS_STATISTICS', utc=utc(), seconds=time.monotonic() - start,
         pins=pins, feature_candidates=len(chosen), raw_matches=dense_matches, rankings=comparisons,
         metric_summaries=metrics_checked, historical_reference_queries=len(reference), bootstrap_contrasts=len(rivals),
         unsupported_reasons=dict(Counter(r['reason'] for r in records if not r['supported'])),
         numerical_inputs_sha256=sha(check / 'numerical_inputs.npz'), confirmation_reserved_read=False))
    print(json.dumps(read(check / 'audit.json'), indent=2), flush=True)


if __name__ == '__main__':
    main()
