"""Continue the preserved H+ export suffix with bounded non-mapped I/O."""
import export_hplus as base
import gc
import threading
s = base.shared
np, pa, pq = s.np, s.pa, s.pq
PRIOR = 26.59375
FAILED_PREFIX_CHECK_CPU = 11.75
s.CAP = 180. - PRIOR - FAILED_PREFIX_CHECK_CPU


def main():
    assert not (base.HERE / 'HPLUS_RESUME_FREEZE.json').exists()
    controls = s.controls()
    done = threading.Event()
    threading.Thread(target=s.watchdog, args=(done,), daemon=True).start()
    assert s.sha(base.META) == base.META_SHA
    assert s.sha(base.SOURCE) == s.EXPECTED['train']
    stopped = s.json.loads((base.HERE / 'HPLUS_EXPORT_STOPPED.json').read_text())
    original = s.json.loads((base.HERE / 'HPLUS_EXPORT_FREEZE.json').read_text())
    assert stopped['cpu_seconds'] == PRIOR and stopped['status'] == 'INCOMPLETE'
    assert s.sha(base.__file__) == original['code_sha256']
    with base.META.open(encoding='utf-8') as f:
        rows = sorted(r['row'] for line in f for r in [s.json.loads(line)] if r['adduct'] == '[M+H]+')
    assert len(rows) == len(set(rows)) == 24000
    output = base.DATA / 'hplus_spectra.jsonl'
    prefix = []
    h = s.hashlib.sha256()
    invalid = missing_ce = 0
    with output.open('rb') as f:
        for line in f:
            s.guard()
            assert line.endswith(b'\n')
            h.update(line)
            r = s.json.loads(line)
            prefix.append(r['row'])
            assert r['spectrum']['adduct'] == '[M+H]+'
            invalid += not r['spectrum']['usable']
            missing_ce += not r['spectrum']['ce_metadata_complete']
    # The last printed progress precedes the failing working-set check. The
    # durable file, not that progress number, defines the verified prefix.
    assert 0 < len(prefix) < 24000 and prefix == rows[:len(prefix)]
    frozen = {'code_sha256': s.sha(__file__), 'protocol_sha256': s.sha(base.HERE / 'HPLUS_RESUME_PROTOCOL.txt'),
              'original_freeze_sha256': s.sha(base.HERE / 'HPLUS_EXPORT_FREEZE.json'),
              'original_code_sha256': s.sha(base.__file__), 'prefix_rows': len(prefix),
              'prefix_bytes': output.stat().st_size, 'prefix_sha256': h.hexdigest(),
              'before_suffix_values': True, 'memory_map': False, 'controls': controls,
              'prior_export_cpu_seconds': PRIOR, 'prior_failed_check_cpu_seconds': FAILED_PREFIX_CHECK_CPU,
              'prior_failed_check_source_sha256': s.sha(base.DATA / 'resume_attempt01.py'),
              'remaining_cpu_cap_seconds': s.CAP,
              'pid': s.os.getpid()}
    s.save(base.HERE / 'HPLUS_RESUME_FREEZE.json', frozen)
    wanted = np.asarray(rows[len(prefix):], dtype=np.int64)
    source = pq.ParquetFile(base.SOURCE, pre_buffer=False, memory_map=False)
    offset = 0
    written = []
    with output.open('a', encoding='utf-8', newline='\n') as out:
        for rg in range(source.metadata.num_row_groups):
            stop = offset + source.metadata.row_group(rg).num_rows
            lo, hi = np.searchsorted(wanted, [offset, stop])
            if hi > lo:
                position = offset
                for batch in source.iter_batches(batch_size=256, row_groups=[rg], columns=base.COLS, use_threads=False):
                    s.guard()
                    a, b = np.searchsorted(wanted, [position, position + batch.num_rows])
                    if b > a:
                        records = batch.take(pa.array(wanted[a:b] - position)).to_pylist()
                        for index, record in zip(wanted[a:b], records):
                            row = int(index)
                            assert record['adduct'] == '[M+H]+'
                            result = base.spectrum(record, row)
                            invalid += not result['spectrum']['usable']
                            missing_ce += not result['spectrum']['ce_metadata_complete']
                            out.write(s.json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n')
                            written.append(row)
                        del records, record, result
                    position += batch.num_rows
                assert position == stop
                del batch
                gc.collect()
                pa.default_memory_pool().release_unused()
                out.flush()
                assert output.stat().st_size <= 1024**3
                s.limits.memory()
                print(s.json.dumps({'new_rows': len(written), 'total_rows': len(prefix) + len(written),
                                    'cpu_seconds': s.time.process_time() - s.CPU0}), flush=True)
            offset = stop
    assert written == rows[len(prefix):] and len(prefix) + len(written) == 24000
    metadata = s.json.loads((base.HERE / 'SUMMARY.json').read_text())
    validation = s.json.loads((base.HERE / 'VALIDATION.json').read_text())
    output_hash = s.sha(output)
    cpu = s.time.process_time() - s.CPU0
    prior_meta = metadata['cpu_seconds'] + validation['cpu_seconds']
    result = {'status': 'COMPLETE_HPLUS_EXPORT', 'rows': 24000, 'reused_prefix_rows': len(prefix),
              'new_suffix_rows': len(written), 'invalid_spectra': invalid, 'incomplete_ce': missing_ce,
              'output_bytes': output.stat().st_size, 'output_sha256': output_hash,
              'freeze_sha256': s.sha(base.HERE / 'HPLUS_EXPORT_FREEZE.json'),
              'resume_freeze_sha256': s.sha(base.HERE / 'HPLUS_RESUME_FREEZE.json'),
              'continuation_cpu_seconds': cpu, 'original_export_cpu_seconds': PRIOR,
              'failed_prefix_check_cpu_seconds': FAILED_PREFIX_CHECK_CPU,
              'cpu_seconds': PRIOR + FAILED_PREFIX_CHECK_CPU + cpu,
              'prior_metadata_and_mapping_cpu_seconds': prior_meta,
              'total_pipeline_cpu_seconds': PRIOR + FAILED_PREFIX_CHECK_CPU + cpu + prior_meta,
              'wall_seconds_continuation': s.time.monotonic() - s.WALL0,
              'memory': s.limits.memory(), 'controls': controls, 'pid': s.os.getpid(),
              'development_read': False, 'chemistry_calls': 0, 'cloud_usd': 0}
    s.save(base.HERE / 'HPLUS_EXPORT_SUMMARY.json', result)
    done.set()
    print(s.json.dumps(result), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        s.save(base.HERE / 'HPLUS_RESUME_STOPPED.json', {'status': 'INCOMPLETE',
               'error_type': type(error).__name__, 'cpu_seconds_continuation': s.time.process_time() - s.CPU0})
        raise
