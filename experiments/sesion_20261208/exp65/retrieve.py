"""Archive the public MINE 2.1 candidate and CFM peak records by scalar mass."""

from collections import Counter
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import sleep

import requests

from cohort import HERE, ROOT, PANELS, PROTON, donor, dump, entries, choose, digest, read


URL = 'https://minedatabase.ci.northwestern.edu/mineserver/ms-adduct-search/kegg_lte600_500mcy_2_1_0'
HISTORY = ROOT / 'research_wide/standards_sources/mine_mass_coverage.json'
OUT = HERE / 'responses'
REQUEST_LIMIT = 12 * 1024**2
TOTAL_LIMIT = 120 * 1024**2


def old_masses():
    panel_choices = {p: entries(p)[2] for p in PANELS}
    old = next(iter(read(HISTORY).values()))['queries']
    old = [r for r in old if r.get('exact_matches')]
    cases = []
    for row in old:
        panel, oid = row['panel'], row['query']
        current = panel_choices[panel].get(oid)
        if current:
            case = dict(choose(current))
            case['donor'] = donor(case, panel_choices[panel])
        else:
            case = {'panel': panel, 'id': oid, 'mass': row['neutral_mass'], 'adduct': '[M+H]+',
                    'precursor': row['neutral_mass'] + PROTON, 'views': [], 'donor': None}
        cases.append(case)
    return cases


def make_manifest():
    cohort = HERE / 'cohort.json'
    old = old_masses()
    primary = read(cohort)['rows']
    ids = {(r['panel'], r['id']) for r in primary}
    extras = [r for r in old if (r['panel'], r['id']) not in ids]
    paths = HERE / 'requests.json'
    current = dict(cohort=digest(cohort), historial=digest(HISTORY), primary=primary, known=old,
                   masses=sorted(set(mass_code(r) for r in primary + extras)), sources={'mass_search': URL})
    if paths.is_file() and current != read(paths):
        raise ValueError('Request manifest changed')
    dump(paths, current)
    return current


def mass_code(row):
    return f'{row["mass"] - PROTON:.8f}'


def fetch(session, peak, remaining):
    path = OUT / f'{peak}.json.gz'
    stamp = path.with_suffix('.receipt.json')
    if path.is_file() and stamp.is_file():
        old = read(stamp)
        assert digest(path) == old['archive_sha256']
        return old
    cap = min(REQUEST_LIMIT, remaining)
    if cap <= 0:
        raise RuntimeError('Global transfer cap reached')
    payload = {'tolerance': 7, 'ppm': False, 'text': peak, 'text_type': 'form', 'charge': False,
               'adducts': ['[M-H]-'], 'models': []}
    errors = []
    for attempt in range(2):
        try:
            with session.post(URL, json=payload, timeout=(8, 23), stream=True) as response:
                response.raise_for_status()
                raw = bytearray()
                for block in response.iter_content(65536):
                    raw.extend(block)
                    if len(raw) > cap:
                        raise ValueError(f'Response exceeds {cap} bytes')
                records = json.loads(raw)
                assert isinstance(records, list) and all('SMILES' in r and r['peak_name'] == peak for r in records)
                archive = gzip.compress(raw, compresslevel=5, mtime=0)
                path.write_bytes(archive)
                receipt = dict(payload=payload, status=response.status_code, raw_bytes=len(raw),
                               response_sha256=sha256(raw).hexdigest(), archive_sha256=sha256(archive).hexdigest(),
                               rows=len(records), modes=Counter(k for r in records for k in (r.get('Spectra') or {})),
                               content_encoding=response.headers.get('Content-Encoding'), attempts=attempt + 1)
                dump(stamp, receipt)
                return receipt
        except (requests.RequestException, ValueError, AssertionError, KeyError) as error:
            errors.append(str(error) or error.__class__.__name__)
            sleep(1.5)
    return dict(payload=payload, errors=errors)


def main():
    spec = make_manifest()
    OUT.mkdir(exist_ok=True)
    total = 0
    results = {}
    with requests.Session() as session:
        for peak in spec['masses']:
            result = fetch(session, peak, TOTAL_LIMIT - total)
            total += result.get('raw_bytes', 0)
            results[peak] = result
            print(peak, result.get('rows'), result.get('raw_bytes'), result.get('errors', ''), flush=True)
            dump(HERE / 'retrieval.json', {'requests': digest(HERE / 'requests.json'), 'raw_bytes': total,
                                           'finished': len(results), 'results': results})


if __name__ == '__main__':
    main()
