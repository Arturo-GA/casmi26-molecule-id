"""Hash only permitted development spectra for conservative exclusion."""
import prepare as s
import threading
s.CAP = 30.
s.limits.MEMORY_LIMIT = 512 * 1024**2
np, pa, pq = s.np, s.pa, s.pq
GROUPS = s.ROOT / 'experiments/fragment_subgraph_signal_20261117/data/dev_groups.json'
QUERIES = s.ROOT / '.cache/r90_transfer/dev_queries.parquet'
PINS = {'groups': '997367003294474936eb8a480d34e7e98e041b931de6cf2ef0b31514e6fbe1c0',
        'queries': '96cbb71ff738ad25b69dd9b03d735440ed641eb7413d4d40bf427fa9d87fabd4'}


def main():
    assert not (s.HERE / 'DEV_HASH_FREEZE.json').exists()
    controls = s.controls()
    done = threading.Event()
    threading.Thread(target=s.watchdog, args=(done,), daemon=True).start()
    assert {'groups': s.sha(GROUPS), 'queries': s.sha(QUERIES)} == PINS
    frozen = {'inputs_sha256': PINS, 'code_sha256': s.sha(__file__),
              'protocol_sha256': s.sha(s.HERE / 'DEV_HASH_PROTOCOL.txt'),
              'before_values': True, 'cpu_cap_seconds': s.CAP, 'controls': controls,
              'structure_or_truth_read': False, 'pid': s.os.getpid()}
    s.save(s.HERE / 'DEV_HASH_FREEZE.json', frozen)
    allowed = set(s.json.loads(GROUPS.read_text(encoding='utf-8')))
    assert len(allowed) == 301
    exact, normalized, seen = set(), set(), set()
    views = invalid = 0
    counts = s.collections.Counter()
    source = pq.ParquetFile(QUERIES, pre_buffer=False, memory_map=False)
    cols = ['molecule_id', 'ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'adduct']
    for batch in source.iter_batches(batch_size=256, columns=cols, use_threads=False):
        s.guard()
        ids = batch.column(batch.schema.get_field_index('molecule_id')).to_pylist()
        positions = [i for i, identity in enumerate(ids) if identity in allowed]
        if not positions:
            continue
        for r in batch.take(pa.array(positions, type=pa.int64())).to_pylist():
            seen.add(r['molecule_id'])
            views += 1
            counts[r['adduct']] += 1
            mz = np.asarray(r['ms2_mzs'] or [], dtype='<f8')
            intensity = np.asarray(r['ms2_normalized_intensities'] or [], dtype='<f8')
            precursor = r['precursor_mz']
            valid = bool(len(mz) and len(mz) == len(intensity) and np.isfinite(mz).all()
                         and np.isfinite(intensity).all() and (mz > 0).all()
                         and (intensity >= 0).all() and intensity.sum() > 0
                         and precursor is not None and np.isfinite(precursor) and precursor > 0)
            if not valid:
                invalid += 1
                continue
            order = np.lexsort((intensity, mz))
            a = np.column_stack((mz[order], intensity[order])).astype('<f8')
            exact.add(s.hashlib.sha256(a.tobytes()).hexdigest())
            a[:, 1] /= a[:, 1].sum()
            normalized.add(s.hashlib.sha256(a.tobytes()).hexdigest())
    assert seen == allowed and views > 833
    output = s.DATA / 'dev_all_adduct_hashes.json'
    s.save(output, {'exact': sorted(exact), 'l1': sorted(normalized)})
    result = {'status': 'COMPLETE_HASH_ONLY_EXCLUSION', 'identities': len(seen), 'views': views,
              'invalid_views': invalid, 'adduct_counts': dict(counts),
              'distinct_exact': len(exact), 'distinct_l1': len(normalized),
              'output_sha256': s.sha(output), 'freeze_sha256': s.sha(s.HERE / 'DEV_HASH_FREEZE.json'),
              'cpu_seconds': s.time.process_time() - s.CPU0, 'memory': s.limits.memory(),
              'protected199_spectra_read': False, 'truth_or_structure_read': False,
              'scores_or_fit': False, 'cloud_usd': 0}
    s.save(s.HERE / 'DEV_HASH_SUMMARY.json', result)
    done.set()
    print(s.json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
