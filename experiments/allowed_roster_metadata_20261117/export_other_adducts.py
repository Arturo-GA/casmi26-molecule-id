"""Fixed remaining allowed ion forms for TS03; never convert to H+."""
import export_hplus as base
import gc
import threading
s = base.shared
np, pa, pq = s.np, s.pa, s.pq
s.CAP = 300.
COLS = base.COLS + ['ionization_mode']


def main():
    assert not (base.HERE / 'OTHER_ADDUCT_FREEZE.json').exists(), 'Preserve this single fixed export'
    controls = s.controls()
    done = threading.Event()
    threading.Thread(target=s.watchdog, args=(done,), daemon=True).start()
    assert s.sha(base.META) == base.META_SHA
    assert s.sha(base.SOURCE) == s.EXPECTED['train']
    hplus = s.json.loads((base.HERE / 'HPLUS_EXPORT_SUMMARY.json').read_text())
    assert hplus['status'] == 'COMPLETE_HPLUS_EXPORT' and hplus['rows'] == 24000
    frozen = {'code_sha256': s.sha(__file__), 'spectrum_function_source_sha256': s.sha(base.__file__),
              'shared_source_sha256': s.sha(s.__file__), 'metadata_sha256': base.META_SHA,
              'train_sha256': s.EXPECTED['train'],
              'protocol_sha256': s.sha(base.HERE / 'OTHER_ADDUCT_EXPORT_PROTOCOL.txt'),
              'before_values': True, 'required_rows': 61154, 'cpu_cap_seconds': s.CAP,
              'controls': controls, 'pid': s.os.getpid(),
              'reused_hplus_sha256': hplus['output_sha256']}
    s.save(base.HERE / 'OTHER_ADDUCT_FREEZE.json', frozen)
    targets = {}
    with base.META.open(encoding='utf-8') as f:
        for line in f:
            record = s.json.loads(line)
            if record['adduct'] != '[M+H]+':
                assert record['row'] not in targets
                targets[record['row']] = (record['adduct'], record['ionization_mode'])
    assert len(targets) == 61154
    wanted = np.asarray(sorted(targets), dtype=np.int64)
    source = pq.ParquetFile(base.SOURCE, pre_buffer=False, memory_map=False)
    output = base.DATA / 'other_adduct_spectra.jsonl'
    offset = invalid = missing_ce = 0
    seen = set()
    adduct_counts = s.collections.Counter()
    with output.open('x', encoding='utf-8', newline='\n') as out:
        for rg in range(source.metadata.num_row_groups):
            stop = offset + source.metadata.row_group(rg).num_rows
            lo, hi = np.searchsorted(wanted, [offset, stop])
            if hi > lo:
                position = offset
                for batch in source.iter_batches(batch_size=256, row_groups=[rg], columns=COLS, use_threads=False):
                    s.guard()
                    a, b = np.searchsorted(wanted, [position, position + batch.num_rows])
                    if b > a:
                        records = batch.take(pa.array(wanted[a:b] - position)).to_pylist()
                        for index, record in zip(wanted[a:b], records):
                            row = int(index)
                            assert row not in seen and (record['adduct'], record['ionization_mode']) == targets[row]
                            seen.add(row)
                            result = base.spectrum(record, row)
                            result['spectrum']['ionization_mode'] = record['ionization_mode']
                            invalid += not result['spectrum']['usable']
                            missing_ce += not result['spectrum']['ce_metadata_complete']
                            adduct_counts[record['adduct']] += 1
                            out.write(s.json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n')
                        del records, record, result
                    position += batch.num_rows
                assert position == stop
                del batch
                gc.collect()
                pa.default_memory_pool().release_unused()
                out.flush()
                assert output.stat().st_size <= 1536 * 1024**2
                s.limits.memory()
                print(s.json.dumps({'rows': len(seen), 'cpu_seconds': s.time.process_time() - s.CPU0}), flush=True)
            offset = stop
    assert seen == set(targets)
    result = {'status': 'COMPLETE_OTHER_ADDUCT_EXPORT', 'rows': len(seen), 'adduct_counts': dict(adduct_counts),
              'invalid_spectra': invalid, 'incomplete_ce': missing_ce,
              'output_bytes': output.stat().st_size, 'output_sha256': s.sha(output),
              'freeze_sha256': s.sha(base.HERE / 'OTHER_ADDUCT_FREEZE.json'),
              'new_export_cpu_seconds': s.time.process_time() - s.CPU0,
              'historical_hplus_metadata_cpu_seconds': hplus['total_pipeline_cpu_seconds'],
              'wall_seconds': s.time.monotonic() - s.WALL0,
              'memory': s.limits.memory(), 'controls': controls, 'pid': s.os.getpid(),
              'development_read': False, 'chemistry_calls': 0, 'new_cloud_usd': 0}
    s.save(base.HERE / 'OTHER_ADDUCT_SUMMARY.json', result)
    done.set()
    print(s.json.dumps(result), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        s.save(base.HERE / 'OTHER_ADDUCT_STOPPED.json', {'status': 'INCOMPLETE',
              'error_type': type(error).__name__, 'cpu_seconds': s.time.process_time() - s.CPU0})
        raise
