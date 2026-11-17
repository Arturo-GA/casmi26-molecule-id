"""Export only the fixed authorized H+ spectra for TS02."""
import prepare as shared
import math
import threading

np, pa, pq = shared.np, shared.pa, shared.pq
HERE, DATA, SOURCE = shared.HERE, shared.DATA, shared.SOURCE
META = DATA / 'roster_metadata.jsonl'
META_SHA = 'e64ab37afac02890d9ea6fae3b9ee6d38c9f9d8a8e59c293917f5deeeee6bc4e'
COLS = ['precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities', 'adduct',
        'instrument_type', 'collision_energy_ev', 'collision_energy_orig_units']


def spectrum(record, row):
    mz = np.asarray(record.get('ms2_mzs') or [], dtype='<f8')
    intensity = np.asarray(record.get('ms2_normalized_intensities') or [], dtype='<f8')
    precursor = record.get('precursor_mz')
    valid_precursor = precursor is not None and math.isfinite(float(precursor)) and float(precursor) > 0
    valid = bool(len(mz) and len(mz) == len(intensity) and np.isfinite(mz).all()
                 and np.isfinite(intensity).all() and (mz > 0).all()
                 and (intensity >= 0).all() and intensity.sum() > 0 and valid_precursor)
    raw_ce = record.get('collision_energy_ev')
    ce = [] if raw_ce is None else [float(x) if x is not None and math.isfinite(float(x)) else None for x in raw_ce]
    result = {'spectrum_id': str(row), 'precursor_mz': float(precursor) if valid_precursor else None,
              'mzs': mz.tolist() if valid else [], 'intensities': intensity.tolist() if valid else [],
              'adduct': record['adduct'], 'instrument_type': record.get('instrument_type'),
              'collision_energy_ev': ce, 'collision_energy_orig_units': record.get('collision_energy_orig_units'),
              'ce_metadata_complete': bool(ce and all(x is not None for x in ce)), 'usable': valid}
    exact = normalized = None
    if valid:
        order = np.lexsort((intensity, mz))
        values = np.column_stack((mz[order], intensity[order])).astype('<f8')
        exact = shared.hashlib.sha256(values.tobytes()).hexdigest()
        values[:, 1] /= values[:, 1].sum()
        normalized = shared.hashlib.sha256(values.tobytes()).hexdigest()
    return {'row': row, 'spectrum': result, 'exact_spectral_sha256': exact,
            'l1_spectral_sha256': normalized}


def main():
    assert not (HERE / 'HPLUS_EXPORT_FREEZE.json').exists(), 'Preserve the first export'
    resource = shared.controls()
    done = threading.Event()
    threading.Thread(target=shared.watchdog, args=(done,), daemon=True).start()
    assert shared.sha(META) == META_SHA
    assert shared.sha(SOURCE) == shared.EXPECTED['train']
    frozen = {'metadata_sha256': META_SHA, 'train_sha256': shared.EXPECTED['train'],
              'code_sha256': shared.sha(__file__), 'shared_code_sha256': shared.sha(shared.__file__),
              'protocol_sha256': shared.sha(HERE / 'HPLUS_EXPORT_PROTOCOL.txt'),
              'before_values': True, 'controls': resource, 'cpu_cap_seconds': shared.CAP,
              'pid': shared.os.getpid(), 'required_rows': 24000}
    shared.save(HERE / 'HPLUS_EXPORT_FREEZE.json', frozen)
    with META.open(encoding='utf-8') as stream:
        selected = [r['row'] for line in stream for r in [shared.json.loads(line)] if r['adduct'] == '[M+H]+']
    assert len(selected) == len(set(selected)) == 24000
    wanted = np.asarray(sorted(selected), dtype=np.int64)
    source = pq.ParquetFile(SOURCE, pre_buffer=False, memory_map=True)
    output = DATA / 'hplus_spectra.jsonl'
    offset = count = invalid = incomplete_ce = 0
    seen = set()
    with output.open('x', encoding='utf-8', newline='\n') as out:
        for rg in range(source.metadata.num_row_groups):
            stop = offset + source.metadata.row_group(rg).num_rows
            lo, hi = np.searchsorted(wanted, [offset, stop])
            if hi > lo:
                position = offset
                for batch in source.iter_batches(batch_size=256, row_groups=[rg], columns=COLS, use_threads=False):
                    shared.guard()
                    a, b = np.searchsorted(wanted, [position, position + batch.num_rows])
                    if b > a:
                        rows = batch.take(pa.array(wanted[a:b] - position)).to_pylist()
                        for index, record in zip(wanted[a:b], rows):
                            row = int(index)
                            assert row not in seen and record['adduct'] == '[M+H]+'
                            seen.add(row)
                            result = spectrum(record, row)
                            invalid += not result['spectrum']['usable']
                            incomplete_ce += not result['spectrum']['ce_metadata_complete']
                            out.write(shared.json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n')
                            count += 1
                    position += batch.num_rows
                assert position == stop
                out.flush()
                assert output.stat().st_size <= 1024**3
                shared.limits.memory()
                print(shared.json.dumps({'rows': count, 'cpu_seconds': shared.time.process_time() - shared.CPU0}), flush=True)
            offset = stop
    assert count == 24000 and seen == set(selected)
    assert shared.sha(__file__) == frozen['code_sha256']
    metadata = shared.json.loads((HERE / 'SUMMARY.json').read_text())
    verification = shared.json.loads((HERE / 'VALIDATION.json').read_text())
    result = {'status': 'COMPLETE_HPLUS_EXPORT', 'rows': count, 'invalid_spectra': invalid,
              'incomplete_ce': incomplete_ce, 'output_bytes': output.stat().st_size,
              'output_sha256': shared.sha(output), 'freeze_sha256': shared.sha(HERE / 'HPLUS_EXPORT_FREEZE.json'),
              'cpu_seconds': shared.time.process_time() - shared.CPU0,
              'wall_seconds': shared.time.monotonic() - shared.WALL0,
              'prior_metadata_and_mapping_cpu_seconds': metadata['cpu_seconds'] + verification['cpu_seconds'],
              'memory': shared.limits.memory(), 'pid': shared.os.getpid(),
              'development_read': False, 'chemistry_calls': 0, 'cloud_usd': 0}
    shared.save(HERE / 'HPLUS_EXPORT_SUMMARY.json', result)
    done.set()
    print(shared.json.dumps(result), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        shared.save(HERE / 'HPLUS_EXPORT_STOPPED.json', {'status': 'INCOMPLETE',
                    'error_type': type(error).__name__, 'pid': shared.os.getpid(),
                    'cpu_seconds': shared.time.process_time() - shared.CPU0})
        raise
