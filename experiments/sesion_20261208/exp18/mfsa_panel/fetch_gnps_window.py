"""Read only precursor-window row ranges of the public mounted GNPS arrays."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
from time import sleep
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import requests
from kaggle.api.kaggle_api_extended import ApiDownloadDatasetRequest, KaggleApi

from audit_profiles import REF, GNPS, TOL_PRECURSOR, vector
from export import BLIND, HERE, digest, save


OWNER = 'taeyangg4'
SLUG = 'casmi26-extlib-gnps-full'


def asset(api, name, small=False):
    with api.build_kaggle_client() as conn:
        req = ApiDownloadDatasetRequest()
        req.owner_slug = OWNER
        req.dataset_slug = SLUG
        req.file_name = name
        req.raw = True
        with conn.datasets.dataset_api_client.download_dataset(req) as response:
            response.raise_for_status()
            if small:
                return response.text
            if urlsplit(response.request.url).scheme != 'https':
                raise ValueError('Unexpected raw file URL')
            return response.request.url, int(response.headers['Content-Length'])


def read_range(url, asset_size, start, end):
    for attempt in range(3):
        try:
            with requests.get(url, headers={'Range':f'bytes={start}-{end}', 'Accept-Encoding':'identity'},
                              timeout=(10, 15), stream=True) as r:
                if r.status_code != 206 or r.headers.get('Content-Range') != f'bytes {start}-{end}/{asset_size}':
                    raise ValueError(f'Unexpected range response {r.status_code}')
                data = r.content
                if len(data) != end-start+1:
                    raise OSError('Truncated range')
                return data
        except (requests.RequestException, OSError):
            if attempt == 2:
                raise
            sleep(attempt + 1)


def header(url, size, n):
    stream = BytesIO(read_range(url, size, 0, 255))
    if np.lib.format.read_magic(stream) != (1, 0):
        raise ValueError('Unexpected NPY version')
    shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    if len(shape) != 2 or shape[0] != n or fortran or dtype != np.dtype('<f4'):
        raise ValueError('Matrix does not align with metadata')
    return stream.tell(), shape[1], dtype


def bands(ids, gap):
    if not len(ids):
        return []
    return np.split(ids, np.flatnonzero(np.diff(ids) > gap) + 1)


def ranged_rows(asset_spec, info, groups):
    url, size = asset_spec
    offset, width, dtype = info
    row_bytes = width * dtype.itemsize
    def batch(indices):
        start, end = int(indices[0]), int(indices[-1])
        data = read_range(url, size, offset + start*row_bytes, offset + (end+1)*row_bytes - 1)
        values = np.frombuffer(data, dtype=dtype).reshape((-1, width))
        return indices, values[indices - start].copy(), len(data)
    with ThreadPoolExecutor(max_workers=16) as pool:
        for result in pool.map(batch, groups):
            yield result


def main():
    api = KaggleApi()
    api.authenticate()
    sums = dict((fields[1].lstrip('*'), fields[0])
                for line in asset(api, 'SHA256SUMS', small=True).splitlines()
                if len(fields := line.split()) == 2)
    meta_path = REF / 'ext_meta.parquet'
    if digest(meta_path) != sums['ext_meta.parquet']:
        raise ValueError('Published reference metadata does not match mounted copy')
    meta = pd.read_parquet(meta_path, columns=['precursor_mz', 'source_id'])
    query = pd.read_parquet(BLIND / 'casmi_blind_panel.parquet')
    keep = np.abs(meta.precursor_mz.to_numpy()[:,None] - query.precursor_mz.to_numpy()).min(axis=1) <= TOL_PRECURSOR
    ids = np.flatnonzero(keep)
    targets = [(r.precursor_mz, vector(r.ms2_mzs, r.ms2_normalized_intensities)[0]) for r in query.itertuples(index=False)]
    mz_asset = asset(api, 'ext_mz.npy')
    intensity_asset = asset(api, 'ext_in.npy')
    mz_info = header(*mz_asset, len(meta))
    intensity_info = header(*intensity_asset, len(meta))
    assert mz_info == intensity_info
    possible, mz_bytes = {}, 0
    mz_groups = bands(ids, 200)
    print('GNPS precursor rows', len(ids), 'm/z ranges', len(mz_groups), flush=True)
    for indices, matrix, used in ranged_rows(mz_asset, mz_info, mz_groups):
        mz_bytes += used
        for batch_id, masses in zip(indices, matrix, strict=True):
            ref = np.sort(masses[masses > 0].astype(float))
            for precursor, peaks in targets:
                if abs(precursor - meta.at[int(batch_id), 'precursor_mz']) > TOL_PRECURSOR:
                    continue
                lo = np.searchsorted(ref, peaks - .003)
                hi = np.searchsorted(ref, peaks + .003, side='right')
                if len(ref) == len(peaks) or np.count_nonzero(lo != hi) >= 8:
                    possible[int(batch_id)] = masses
                    break
    intensity_ids = np.array(sorted(possible), dtype=int)
    intensity_groups = bands(intensity_ids, 50)
    print('GNPS rows after safe peak-count screen', len(intensity_ids), 'intensity ranges', len(intensity_groups), flush=True)
    data, intensity_bytes = [], 0
    for ids_chunk, matrix, used in ranged_rows(intensity_asset, intensity_info, intensity_groups):
        intensity_bytes += used
        for i, intensities in zip(ids_chunk, matrix, strict=True):
            data.append((int(i), meta.at[i, 'source_id'], float(meta.at[i, 'precursor_mz']),
                         possible[i].tolist(), intensities.tolist()))
    pd.DataFrame(data, columns=['row_id', 'source_id', 'precursor_mz', 'mz', 'intensity']).to_parquet(GNPS, index=False)
    save(HERE / 'gnps_window_manifest.json', dict(source=f'{OWNER}/{SLUG}', input_file_sha256=sums,
         metadata_rows=len(meta), precursor_window_rows=len(ids), safe_peak_screen_rows=len(intensity_ids),
         mz_downloaded_bytes=mz_bytes, intensity_downloaded_bytes=intensity_bytes, subset_sha256=digest(GNPS)))
    print('GNPS bytes', mz_bytes + intensity_bytes, 'selected', len(data), flush=True)


if __name__ == '__main__':
    main()
