"""Audit copied or shortened spectra using precursor windows and peak fingerprints."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from export import BLIND, HERE, ROOT, digest, save


REPO = Path('C:/Users/MSI/Documents/Codex/Proyectos/casmi26-molecule-id')
REF = ROOT / 'baseline/replay_reference_census'
GNPS = HERE / 'private_sources/gnps_window.parquet'
TOL_PRECURSOR = 1.


def vector(mz, intensity):
    if mz is None or intensity is None:
        return np.empty(0), np.empty(0)
    x, y = np.asarray(mz, dtype=float), np.asarray(intensity, dtype=float)
    good = np.isfinite(x) & np.isfinite(y) & (x > 0.) & (y > 0.)
    x, y = x[good], y[good]
    if not len(x):
        return x, y
    order = np.argsort(x, kind='stable')
    return x[order], y[order] / y.max()


def sketch(x, y):
    data = np.column_stack((np.round(x, 4), np.round(y, 5))).astype('<f8')
    return sha256(data.tobytes()).hexdigest()


def similarity(x, a, y, b):
    lo = np.searchsorted(y, x - .003)
    hi = np.searchsorted(y, x + .003, side='right')
    pairs = sorted(((abs(x[i]-y[j]), i, j) for i in np.flatnonzero(lo != hi)
                   for j in range(lo[i], hi[i])))
    ix, iy, used_x, used_y = [], [], set(), set()
    for _, i, j in pairs:
        if i not in used_x and j not in used_y:
            ix.append(i)
            iy.append(j)
            used_x.add(i)
            used_y.add(j)
    u, v = np.sqrt(a[ix]), np.sqrt(b[iy])
    un, vn = np.linalg.norm(u), np.linalg.norm(v)
    score = float(u@v/(un*vn)) if un and vn else 0.
    left = float(a[ix].sum()/a.sum()) if len(a) else 0.
    right = float(b[iy].sum()/b.sum()) if len(b) else 0.
    return dict(matched_peaks=len(ix), matched_intensity_cosine=score,
                query_intensity_fraction=left, reference_intensity_fraction=right)


def audit(path, names, frozen):
    selected = {r.spectrum_id: (r.precursor_mz, *vector(r.ms2_mzs, r.ms2_normalized_intensities))
                for r in frozen.itertuples(index=False)}
    local = {mid: Counter() for mid in selected}
    nearest = {}
    raw = pq.ParquetFile(path)
    cols = list(names)
    profile_rows = 0
    for group in range(raw.num_row_groups):
        mass = raw.read_row_group(group, columns=[cols[0]]).column(0)
        keep = [pc.less_equal(pc.abs(pc.subtract(mass, obs)), TOL_PRECURSOR) for obs, *_ in selected.values()]
        all_keep = keep[0]
        for mask in keep[1:]:
            all_keep = pc.or_kleene(all_keep, mask)
        chosen = pc.indices_nonzero(pc.fill_null(all_keep, False))
        if not len(chosen):
            continue
        scans = raw.read_row_group(group, columns=cols[1:]).take(chosen).to_pylist()
        for scan, prec in zip(scans, pc.take(mass, chosen).to_pylist(), strict=True):
            x, y = vector(scan[cols[1]], scan[cols[2]])
            if len(x) < 3:
                continue
            profile_rows += 1
            for mid, (obs, a, b) in selected.items():
                if abs(obs-prec) > TOL_PRECURSOR:
                    continue
                stats = local[mid]
                stats['candidate_rows'] += 1
                same_quantized = len(a) == len(x) and sketch(a, b) == sketch(x, y)
                exact = (len(a) == len(x) and np.allclose(a, x, atol=.001, rtol=0)
                         and np.allclose(b, y, atol=.002, rtol=0))
                comparison = similarity(a, b, x, y)
                match = comparison['matched_peaks']
                ca, cb = comparison['query_intensity_fraction'], comparison['reference_intensity_fraction']
                score = comparison['matched_intensity_cosine']
                near = match >= 8 and score >= .997 and min(ca, cb) >= .65 and max(ca, cb) >= .97
                stats['quantized_exact'] += same_quantized
                stats['numeric_full_copy'] += exact
                stats['likely_reprocessed_copy'] += near
                full = score * np.sqrt(ca*cb)
                if mid not in nearest or full > nearest[mid]['full_profile_cosine']:
                    nearest[mid] = dict(reference_id=str(scan[cols[3]]), precursor_delta=prec-obs,
                                        full_profile_cosine=float(full), reference_peaks=len(x), **comparison)
    return dict(source=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
                source_sha256=digest(path), all_rows=raw.metadata.num_rows, window_profile_rows=profile_rows,
                spectra={mid: dict(**(Counter(candidate_rows=0, quantized_exact=0, numeric_full_copy=0,
                                              likely_reprocessed_copy=0) | local[mid]), closest=nearest.get(mid))
                         for mid in selected})


def run(gnps=False):
    blind = BLIND / 'casmi_blind_panel.parquet'
    assert digest(blind) == json.loads((BLIND / 'blind_manifest.json').read_bytes())['sha256']
    frozen = pd.read_parquet(blind)
    if gnps:
        selected = json.loads((HERE / 'gnps_window_manifest.json').read_bytes())
        if digest(GNPS) != selected['subset_sha256']:
            raise ValueError('Changed mounted GNPS subset')
    targets = ({
       'gnps_mounted': (GNPS, ['precursor_mz', 'mz', 'intensity', 'source_id'])
    } if gnps else {
        'train': (REPO / 'data/train.parquet', ['precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities', 'source_id']),
        'massbank_harmonized': (REF / 'spectra.parquet', ['precursor_mz', 'mzs', 'intensities', 'spectrum_id']),
        'external_delta': (REF / 'external_reference_spectra/external_delta.parquet',
                           ['precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities', 'record_id']),
    })
    results = {}
    for name, (path, cols) in targets.items():
        schema = pq.read_schema(path)
        if name == 'train' and cols[3] not in schema.names:
            cols[-1] = 'inchikey'
        report = audit(path, cols, frozen)
        results[name] = report
        print(name, report['window_profile_rows'], dict(Counter(
            {k: sum(r.get(k, 0) for r in report['spectra'].values())
             for k in ('quantized_exact','numeric_full_copy','likely_reprocessed_copy')})), flush=True)
    save(HERE / ('gnps_profiles.json' if gnps else 'local_profiles.json'), dict(blind_sha256=digest(blind),
         precursor_window_da=TOL_PRECURSOR, sources=results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gnps', action='store_true')
    run(parser.parse_args().gnps)
