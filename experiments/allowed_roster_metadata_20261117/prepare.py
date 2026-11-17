"""Prepare the already authorized roster, without spectra, chemistry or scores."""
import time
CPU0, WALL0 = time.process_time(), time.monotonic()
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'ARROW_NUM_THREADS'):
    os.environ[name] = '1'
import collections
import ctypes
from ctypes import wintypes
import hashlib
import json
from pathlib import Path
import sys
import threading
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / 'data'
SOURCE = ROOT / 'data/train.parquet'
ROSTER = ROOT / '.cache/r85_selective/net_plan.npz'
EXPECTED = {'train': '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98',
            'roster': '44e6b236d404f6a3bffe4d73a95b5cd06daf8522fe772bb45748cdcac9269942'}
CAP = 180.
OUTPUT_CAP = 128 * 1024**2
COLS = ['normalized_smiles', 'ingest_lib', 'instrument_type', 'adduct',
        'ionization_mode', 'precursor_mz', 'collision_energy_ev',
        'collision_energy_orig', 'collision_energy_orig_units', 'num_peaks']
sys.path.insert(0, str(ROOT / 'experiments/pubchem_membership_20261116'))
import check_membership as limits
limits.MEMORY_LIMIT = 1536 * 1024**2


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            guard()
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temp, path)


def guard():
    if time.process_time() - CPU0 >= CAP - 10:
        raise TimeoutError('CPU safety margin')


def watchdog(done):
    while not done.wait(.2):
        if time.process_time() - CPU0 >= CAP - 1:
            save(HERE / 'STOPPED.json', {'status': 'INCOMPLETE', 'pid': os.getpid(),
                                        'cpu_seconds': time.process_time() - CPU0})
            os._exit(124)


def controls():
    k = ctypes.WinDLL('kernel32', use_last_error=True)
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.GetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    k.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    process = k.GetCurrentProcess()
    available, system = ctypes.c_size_t(), ctypes.c_size_t()
    assert k.GetProcessAffinityMask(process, ctypes.byref(available), ctypes.byref(system))
    selected = 1 << 4 if available.value & (1 << 4) else available.value & -available.value
    assert k.SetProcessAffinityMask(process, selected)
    return limits.resource_limits()


def main():
    assert not (HERE / 'FREEZE.json').exists(), 'Preserve the frozen run'
    DATA.mkdir(exist_ok=True)
    resource = controls()
    done = threading.Event()
    threading.Thread(target=watchdog, args=(done,), daemon=True).start()
    pins = {'train': sha(SOURCE), 'roster': sha(ROSTER)}
    assert pins == EXPECTED
    frozen = {'input_sha256': pins, 'code_sha256': sha(__file__),
              'protocol_sha256': sha(HERE / 'PROTOCOL.txt'),
              'resource_helper_sha256': sha(limits.__file__), 'before_values': True,
              'pid': os.getpid(), 'cpu_cap_seconds': CAP, 'controls': resource,
              'columns': COLS, 'output_cap_bytes': OUTPUT_CAP}
    save(HERE / 'FREEZE.json', frozen)
    with np.load(ROSTER, allow_pickle=False) as z:
        indices = np.asarray(z['row'], dtype=np.int64)
        validation = np.asarray(z['validation'], dtype=np.uint8)
        conditions = np.asarray(z['cond'], dtype=np.uint8)
        names = np.asarray(z['names'])
    assert indices.shape == validation.shape == conditions.shape == (85154,)
    assert len(np.unique(indices)) == len(indices)
    order = np.argsort(indices)
    indices, validation, conditions = indices[order], validation[order], conditions[order]
    source = pq.ParquetFile(SOURCE, pre_buffer=False, memory_map=True)
    assert source.metadata.num_rows == 2539608 and indices[0] >= 0 and indices[-1] < 2539608
    counts = collections.Counter()
    hplus = set()
    offset = written = 0
    output = DATA / 'roster_metadata.jsonl'
    with output.open('x', encoding='utf-8', newline='\n') as out:
        for rg in range(source.metadata.num_row_groups):
            stop = offset + source.metadata.row_group(rg).num_rows
            a, b = np.searchsorted(indices, [offset, stop])
            if b > a:
                position = offset
                for batch in source.iter_batches(batch_size=512, row_groups=[rg], columns=COLS, use_threads=False):
                    guard()
                    lo, hi = np.searchsorted(indices, [position, position + batch.num_rows])
                    if hi > lo:
                        selected = batch.take(pa.array(indices[lo:hi] - position))
                        for i, record in zip(range(int(lo), int(hi)), selected.to_pylist()):
                            record.update(row=int(indices[i]), legacy_validation=int(validation[i]),
                                          legacy_condition=int(conditions[i]),
                                          legacy_condition_name=str(names[conditions[i]]))
                            out.write(json.dumps(record, separators=(',', ':'), allow_nan=False) + '\n')
                            written += 1
                            counts['adduct:' + str(record['adduct'])] += 1
                            counts['source:' + str(record['ingest_lib'])] += 1
                            counts['instrument:' + str(record['instrument_type'])] += 1
                            if record['adduct'] == '[M+H]+':
                                hplus.add(record['normalized_smiles'])
                    position += batch.num_rows
                assert position == stop
                out.flush()
                assert output.stat().st_size <= OUTPUT_CAP
                limits.memory()
            offset = stop
    assert written == 85154 and len(hplus) == 22417
    assert sha(__file__) == frozen['code_sha256']
    result = {'status': 'COMPLETE_METADATA_ONLY', 'rows': written, 'raw_hplus_texts': len(hplus),
              'counts': dict(counts), 'output_bytes': output.stat().st_size,
              'output_sha256': sha(output), 'freeze_sha256': sha(HERE / 'FREEZE.json'),
              'cpu_seconds': time.process_time() - CPU0, 'wall_seconds': time.monotonic() - WALL0,
              'memory': limits.memory(), 'pid': os.getpid(), 'controls': resource,
              'spectra_read': False, 'chemistry_calls': 0, 'development_read': False,
              'cloud_usd': 0, 'training_or_score': False}
    save(HERE / 'SUMMARY.json', result)
    done.set()
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        save(HERE / 'STOPPED.json', {'status': 'INCOMPLETE', 'error_type': type(error).__name__,
                                    'cpu_seconds': time.process_time() - CPU0, 'pid': os.getpid()})
        raise
