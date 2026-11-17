"""SL02 information audit. Fixed cases and definitions are in PROTOCOL.txt."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS', 'ARROW_NUM_THREADS'):
    os.environ[name] = '1'
import csv
import ctypes
from ctypes import wintypes
import hashlib
import json
from pathlib import Path
import time

CPU_START, WALL_START = time.process_time(), time.monotonic()
kernel = ctypes.WinDLL('kernel32', use_last_error=True)
kernel.GetCurrentProcess.restype = wintypes.HANDLE
kernel.GetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
kernel.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
handle = kernel.GetCurrentProcess()
mask, system_mask = ctypes.c_size_t(), ctypes.c_size_t()
assert kernel.GetProcessAffinityMask(handle, ctypes.byref(mask), ctypes.byref(system_mask))
ONE_CORE = (mask.value & -mask.value)
assert kernel.SetProcessAffinityMask(handle, ctypes.c_size_t(ONE_CORE))

class Memory(ctypes.Structure):
    _fields_ = [('cb', wintypes.DWORD), ('faults', wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in (
        'peak_ws', 'working_set', 'peak_paged', 'paged', 'peak_nonpaged', 'nonpaged', 'pagefile', 'peak_pagefile')]

MAX_RSS = 0
get_memory = ctypes.WinDLL('psapi').GetProcessMemoryInfo
get_memory.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]

def guard():
    global MAX_RSS
    mem = Memory(); mem.cb = ctypes.sizeof(mem)
    assert get_memory(handle, ctypes.byref(mem), mem.cb)
    MAX_RSS = max(MAX_RSS, mem.working_set)
    assert MAX_RSS < 1900 * 1024**2, 'Resident memory guard'
    assert time.process_time() - CPU_START < 120, '120s CPU guard'
    assert time.monotonic() - WALL_START < 180, '180s wall guard'

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.optimize import linear_sum_assignment
pa.set_cpu_count(1); pa.set_io_thread_count(1)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / 'results'
OUT.mkdir(exist_ok=True)
IDX = ROOT / 'experiments/claude_ciego_clase3_20261106/tools/analog_index'
QPATH = ROOT / 'experiments/r10_r8_confirmation_0479_gpu/upload/queries.parquet'
SPATH = ROOT / 'experiments/signal_limits_20261116/results/candidate_scores.json'
TRAIN = ROOT / 'data/train.parquet'
CASES = [
    dict(molecule_id='R10Q_65b04a7d752eebf0e33f', aa='Met', parent_ident=226651,
         parent_key='ZDFLHZVTXWIGQV', ref_row=1369489, keys=['UQPQIRGNAGAUEP', 'WVKLQKJFDAQFSA']),
    dict(molecule_id='R10Q_fe47b6e206248f76469d', aa='Gly', parent_ident=205351,
         parent_key='MHOZNCAVRHAOKT', ref_row=1260112, keys=['LWLKRYQQMUAOPP', 'RAHDFOOCLQOHGB'])]
META = ['spectrum_id', 'adduct', 'ionization_mode', 'instrument_type', 'precursor_mz',
        'collision_energy_orig', 'collision_energy_ev', 'collision_energy_orig_units',
        'base_peak_intensity', 'ingest_lib', 'inchikey14', 'normalized_smiles']

def plain(x):
    if isinstance(x, dict): return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)): return [plain(v) for v in x]
    if isinstance(x, np.generic): return plain(x.item())
    if isinstance(x, float) and not np.isfinite(x): return None
    if isinstance(x, (str, int, float, bool)) or x is None: return x
    return str(x)

def serialized(x):
    return json.dumps(plain(x), ensure_ascii=False, sort_keys=True, allow_nan=False)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(name, obj):
    path = OUT / name
    path.write_text(json.dumps(plain(obj), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    return path

def csv_save(name, rows):
    if not rows: return
    with (OUT / name).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

def fraction(value, denominator):
    return float(value / denominator) if denominator > 0 else None

def extract_rows(pf, wanted):
    """Read only required row groups in small batches; retain exactly two rows."""
    offsets = np.cumsum([0] + [pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)])
    columns = [c for c in ['ms2_mzs', 'ms2_normalized_intensities', *META] if c in pf.schema_arrow.names]
    result = {}
    for group in sorted({int(np.searchsorted(offsets, r, side='right') - 1) for r in wanted}):
        relevant = [r for r in wanted if offsets[group] <= r < offsets[group + 1]]
        offset = int(offsets[group])
        for batch in pf.iter_batches(batch_size=2048, row_groups=[group], columns=columns, use_threads=False):
            guard()
            for r in relevant:
                if offset <= r < offset + batch.num_rows:
                    result[r] = batch.slice(r - offset, 1).to_pylist()[0]
            offset += batch.num_rows
            if all(r in result for r in relevant): break
    assert set(result) == set(wanted)
    return result

def spectrum(row, role):
    mz = np.asarray(row['ms2_mzs'], dtype=float)
    intensity = np.asarray(row['ms2_normalized_intensities'], dtype=float)
    assert len(mz) == len(intensity)
    valid = np.isfinite(mz) & np.isfinite(intensity) & (intensity > 0)
    fragment = valid & (mz < float(row['precursor_mz']) - 0.5)
    threshold = fragment & (intensity >= 0.01)
    indices = np.flatnonzero(threshold)
    order = np.argsort(-intensity[indices], kind='stable') if role == 'reference' else np.argsort(-intensity[indices])
    top = indices[order[:16]]
    full_rank = np.zeros(len(mz), dtype=int)
    ordered = np.flatnonzero(valid)[np.argsort(-intensity[valid], kind='stable')]
    full_rank[ordered] = np.arange(1, len(ordered) + 1)
    levels = dict(complete_positive=np.flatnonzero(valid), fragment_positive=np.flatnonzero(fragment),
                  fragment_1pct=indices, top16=top)
    total, fragment_total = float(intensity[valid].sum()), float(intensity[fragment].sum())
    stages = {name: dict(n_peaks=len(ix), summed_intensity=float(intensity[ix].sum()),
              fraction_complete_intensity=fraction(float(intensity[ix].sum()), total),
              fraction_fragment_intensity=fraction(float(intensity[ix].sum()), fragment_total)) for name, ix in levels.items()}
    counts = [stages[n]['n_peaks'] for n in levels]
    sums = [stages[n]['summed_intensity'] for n in levels]
    assert all(a >= b for a, b in zip(counts, counts[1:]))
    assert all(a >= b - 1e-10 for a, b in zip(sums, sums[1:]))
    loss = {}
    names = list(levels)
    for i, label in enumerate(['precursor_filter', 'intensity_threshold', 'top16_truncation']):
        loss[label] = dict(n_peaks=counts[i] - counts[i + 1], summed_intensity=sums[i] - sums[i + 1],
                           fraction_complete_intensity=fraction(sums[i] - sums[i + 1], total),
                           fraction_fragment_intensity=fraction(sums[i] - sums[i + 1], fragment_total))
    assert abs(sum(v['summed_intensity'] for v in loss.values()) + sums[-1] - total) < 1e-8
    return dict(mz=mz, intensity=intensity, levels=levels, full_rank=full_rank,
                meta={k: plain(row.get(k)) for k in META if k in row}, stages=stages, losses=loss,
                n_invalid=int(len(mz) - valid.sum()))

def arrays(spec, level, role, index=None, frozen=True):
    ix = spec['levels'][level]
    mz = spec['mz'][ix].copy()
    weights = np.sqrt(spec['intensity'][ix])
    weights /= np.linalg.norm(weights) if len(weights) else 1
    precursor = float(spec['meta']['precursor_mz'])
    if level == 'top16' and frozen:
        mz = mz.astype(np.float32).astype(float)
        precursor = float(np.float32(precursor))
        weights = weights.astype(np.float32).astype(float) if role == 'query' else index['w'][index['row']][:len(ix)].astype(float)
        weights /= np.linalg.norm(weights) if len(weights) else 1
    return ix, mz, weights, precursor

def assign(q, r, level, index, frozen=True):
    qi, qm, qw, qp = arrays(q, level, 'query', index, frozen)
    ri, rm, rw, rp = arrays(r, level, 'reference', index, frozen)
    assert len(qi) * len(ri) <= 5_000_000, 'Matrix guard: no result-dependent subsampling allowed'
    delta = qp - rp
    direct = np.abs(qm[:, None] - rm[None, :]) <= 0.01
    shifted = np.abs(qm[:, None] - rm[None, :] - delta) <= 0.01
    value = (qw[:, None] * rw[None, :]) * (direct | shifted)
    a, b = linear_sum_assignment(value, maximize=True)
    a2, b2 = linear_sum_assignment(value, maximize=True)
    assert np.array_equal(a, a2) and np.array_equal(b, b2), 'Determinism check'
    keep = value[a, b] > 0
    a, b = a[keep], b[keep]
    assert len(set(a.tolist())) == len(a) and len(set(b.tolist())) == len(b)
    score = float(value[a, b].sum())
    assert -1e-12 <= score <= 1 + 1e-12
    matches = []
    for u, v in zip(a, b):
        qix, rix = int(qi[u]), int(ri[v])
        kind = 'ambiguous' if direct[u, v] and shifted[u, v] else ('direct' if direct[u, v] else 'shifted')
        assert direct[u, v] or shifted[u, v]
        matches.append(dict(query_peak_index=qix, reference_peak_index=rix, kind=kind,
            query_mz=float(qm[u]), reference_mz=float(rm[v]), query_intensity=float(q['intensity'][qix]),
            reference_intensity=float(r['intensity'][rix]), query_intensity_rank=int(q['full_rank'][qix]),
            reference_intensity_rank=int(r['full_rank'][rix]), query_in_top16=qix in q['levels']['top16'],
            reference_in_top16=rix in r['levels']['top16'], direct_error_da=float(qm[u]-rm[v]),
            shifted_error_da=float(qm[u]-rm[v]-delta), query_precursor_loss_da=float(qp-qm[u]),
            reference_precursor_loss_da=float(rp-rm[v]), weight_product=float(value[u, v])))
    matched_q, matched_r = set(qi[a].tolist()), set(ri[b].tolist())
    unmatched_q = [int(i) for i in qi if int(i) not in matched_q]
    unmatched_r = [int(i) for i in ri if int(i) not in matched_r]
    totals = {}
    for label, spec, indices, matched, unmatched in [('query', q, qi, matched_q, unmatched_q), ('reference', r, ri, matched_r, unmatched_r)]:
        intensity = spec['intensity']
        total, retained, covered = float(intensity[spec['levels']['complete_positive']].sum()), float(intensity[indices].sum()), float(sum(intensity[i] for i in matched))
        totals[label] = dict(matched_peaks=len(matched), unmatched_peaks=len(unmatched), matched_summed_intensity=covered,
            unmatched_summed_intensity=retained-covered, matched_fraction_level_intensity=fraction(covered, retained),
            matched_fraction_complete_intensity=fraction(covered, total), unmatched_indices=unmatched,
            matched_outside_top16=sum(i not in spec['levels']['top16'] for i in matched))
    return dict(score=score, delta_mz=delta, n_matches=len(matches),
        direct=sum(x['kind']=='direct' for x in matches), shifted=sum(x['kind']=='shifted' for x in matches),
        ambiguous=sum(x['kind']=='ambiguous' for x in matches), matches=matches, **totals)

def main():
    guard()
    index_manifest = json.loads((IDX/'manifest.json').read_text(encoding='utf-8'))
    X = {n: np.load(IDX/f'{n}.npy', mmap_mode='r') for n in ['prec', 'mode', 'adduct', 'ident', 'mz', 'w']}
    pf = pq.ParquetFile(TRAIN)
    assert pf.metadata.num_rows == index_manifest['rows']
    refs = extract_rows(pf, [c['ref_row'] for c in CASES])
    queries = pd.read_parquet(QPATH)
    queries = queries[queries.molecule_id.isin([c['molecule_id'] for c in CASES])]
    scores = json.loads(SPATH.read_text(encoding='utf-8'))
    save('reference_rows.json', refs)
    save('query_rows.json', queries.to_dict(orient='records'))
    manifest = dict(protocol_sha256=sha(HERE/'PROTOCOL.txt'), code_sha256=sha(__file__),
        cases=CASES, query_sha256=sha(QPATH), sl01_scores_sha256=sha(SPATH),
        index_manifest_sha256=sha(IDX/'manifest.json'), train_size_bytes=TRAIN.stat().st_size,
        train_mtime_ns=TRAIN.stat().st_mtime_ns, train_rows=pf.metadata.num_rows, train_row_groups=pf.num_row_groups,
        train_schema=str(pf.schema_arrow), reference_rows_sha256=sha(OUT/'reference_rows.json'),
        query_rows_sha256=sha(OUT/'query_rows.json'), cpu_affinity_bitmask=ONE_CORE,
        scope='Two outcome-selected retrospective development cases; site identification is not tested.')
    save('MANIFEST.json', manifest)
    result, peak_rows, match_rows = [], [], []
    validation = []
    for case in CASES:
        guard()
        mid, rr = case['molecule_id'], case['ref_row']
        reference = spectrum(refs[rr], 'reference')
        assert int(X['ident'][rr]) == case['parent_ident']
        assert refs[rr]['inchikey14'] == case['parent_key']
        assert np.float32(refs[rr]['precursor_mz']) == X['prec'][rr]
        assert index_manifest['adducts'][refs[rr]['adduct']] == int(X['adduct'][rr])
        assert (1 if refs[rr]['ionization_mode']=='positive' else -1) == int(X['mode'][rr])
        ri, rm, rw, rp = arrays(reference, 'top16', 'reference', frozen=False)
        assert np.array_equal(rm.astype(np.float32), X['mz'][rr][:len(ri)])
        assert np.array_equal(rw.astype(np.float16), X['w'][rr][:len(ri)])
        assert not np.any(X['w'][rr][len(ri):])
        frozen = [c for c in scores[mid] if c['key'] in case['keys']]
        assert len(frozen)==2
        for c in frozen:
            assert c['selected_ref_row']==rr and c['selected_parent']==case['parent_ident']
        assert frozen[0]['one_to_one']==frozen[1]['one_to_one']
        assert frozen[0]['selected_qview']==frozen[1]['selected_qview']
        case_result = dict(**case, reference=dict(metadata=reference['meta'], stages=reference['stages'],
            losses=reference['losses'], n_invalid=reference['n_invalid']), selected_qview_sl01=frozen[0]['selected_qview'],
            expected_sl01_score=frozen[0]['one_to_one'], views=[])
        query_view_index = 0
        spectrum_entries = [('reference', None, reference)]
        for _, row in queries[queries.molecule_id==mid].iterrows():
            q = spectrum(row.to_dict(), 'query')
            sl01_view_index = query_view_index if len(q['levels']['top16']) else None
            query_view_index += bool(len(q['levels']['top16']))
            compatible = q['meta']['adduct']==reference['meta']['adduct'] and q['meta']['adduct'] in ('[M+H]+', '[M-H]-')
            view = dict(query_view_index=sl01_view_index, metadata=q['meta'], stages=q['stages'], losses=q['losses'],
                n_invalid=q['n_invalid'], same_polarity=q['meta']['ionization_mode']==reference['meta']['ionization_mode'],
                simple_delta_interpretation=compatible, comparisons={})
            for level in ['top16', 'fragment_1pct', 'fragment_positive']:
                guard()
                comparison = assign(q, reference, level, dict(**X, row=rr))
                for item in comparison.pop('matches'):
                    match_rows.append(dict(molecule_id=mid, query_view_index=sl01_view_index,
                                           spectrum_id=q['meta'].get('spectrum_id'), level=level, **item))
                view['comparisons'][level] = comparison
            raw_top16 = assign(q, reference, 'top16', dict(**X, row=rr), frozen=False)
            view['top16_original_precision_score'] = raw_top16['score']
            if sl01_view_index == frozen[0]['selected_qview']:
                assert abs(view['comparisons']['top16']['score']-frozen[0]['one_to_one']) < 1e-6
                validation.append(dict(molecule_id=mid, reference_row_mapping='PASS', selected_view_reproduction='PASS',
                    score_difference=view['comparisons']['top16']['score']-frozen[0]['one_to_one']))
            case_result['views'].append(view)
            spectrum_entries.append(('query', sl01_view_index, q))
        for role, qview, spec in spectrum_entries:
            for i in range(len(spec['mz'])):
                peak_rows.append(dict(molecule_id=mid, role=role, query_view_index=qview,
                    spectrum_id=spec['meta'].get('spectrum_id'), peak_index=i, mz=float(spec['mz'][i]),
                    intensity=float(spec['intensity'][i]), intensity_rank=int(spec['full_rank'][i]),
                    complete_positive=i in spec['levels']['complete_positive'], fragment_positive=i in spec['levels']['fragment_positive'],
                    fragment_1pct=i in spec['levels']['fragment_1pct'], top16=i in spec['levels']['top16']))
        result.append(case_result)
        print('CASE', mid, 'views', len(case_result['views']), 'CPU', round(time.process_time()-CPU_START, 3), flush=True)
    assert len(validation)==2
    csv_save('peaks.csv', peak_rows)
    csv_save('matches.csv', match_rows)
    guard()
    summary = dict(cases=result, validation=validation, resources=dict(cpu_seconds=time.process_time()-CPU_START,
        wall_seconds=time.monotonic()-WALL_START, max_observed_rss_mib=MAX_RSS/1024**2, cpu_cores=1,
        gpu=False, cloud_cost_usd=0), interpretation='Coverage audit only; two known site isomers remain indistinguishable by these parent-level scores.',
        outputs=dict(peaks_rows=len(peak_rows), matches_rows=len(match_rows),
                     peaks_sha256=sha(OUT/'peaks.csv'), matches_sha256=sha(OUT/'matches.csv')))
    save('summary.json', summary)
    print('COMPLETE', serialized(summary['resources']), flush=True)

if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        save('INCOMPLETE.json', dict(error=repr(error), cpu_seconds=time.process_time()-CPU_START,
            wall_seconds=time.monotonic()-WALL_START, max_observed_rss_mib=MAX_RSS/1024**2))
        raise
