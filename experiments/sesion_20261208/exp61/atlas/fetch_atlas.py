"""Download and preserve public ICEBERG formula/adduct MGF predictions."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from gzip import GzipFile
from hashlib import file_digest
import json
from math import isfinite
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile


HERE = Path(__file__).resolve().parent
SERVER = 'https://iceberg-ms.mit.edu'
ADDUCTS = {'[M-H]-': 'h_minus', '[M+H]+': 'h_plus'}
SIGNS = {'[M-H]-': 'neg', '[M+H]+': 'pos'}
TERM = re.compile(r'([A-Z][a-z]?)([1-9]\d*)?')
MIB = 1024 * 1024


def sha(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')


def formula_hill(text):
    text = text.strip()
    parsed = TERM.findall(text)
    if not parsed or ''.join(element + count for element, count in parsed) != text:
        raise ValueError(f'Expected elemental formula, got {text!r}')
    totals = Counter()
    for element, count in parsed:
        totals[element] += int(count or '1')
    order = ([e for e in ('C', 'H') if e in totals] + sorted(set(totals) - {'C', 'H'})) if 'C' in totals else sorted(totals)
    return ''.join(element + (str(totals[element]) if totals[element] != 1 else '') for element in order), totals


def url(formula, adduct, route):
    if route == 'http':
        return SERVER + '/download_mgf?' + urlencode({'formula': formula, 'adduct': adduct})
    _, counts = formula_hill(formula)
    prefix = '/'.join(f'{element}{counts[element]}' for element in ('C', 'O', 'H')) if all(e in counts for e in 'COH') else 'others'
    return f'{SERVER}/dav/public/{ADDUCTS[adduct]}/{prefix}/{formula}.mgf'


class CapExceeded(ValueError):
    pass


class Budget:
    def __init__(self, maximum):
        self.maximum = maximum
        self.used = 0
        self.lock = Lock()

    @property
    def remaining(self):
        return self.maximum - self.used

    def consume(self, byte_count):
        with self.lock:
            self.used += byte_count
            if self.used > self.maximum:
                raise CapExceeded('Aggregate Atlas download allowance exhausted')


def download(source, output, cap, budget, errors):
    started = monotonic()
    for attempt in range(3):
        read = 0
        try:
            call = Request(source, headers={'Accept-Encoding': 'gzip', 'User-Agent': 'CASMI26-public-atlas-retrieval/1.0'})
            with urlopen(call, timeout=25) as reply, output.open('wb') as handle:
                headers = dict(reply.headers.items())
                offered = reply.headers.get('Content-Length')
                length = int(offered) if offered is not None else None
                allowed = min(cap, budget.remaining)
                if length is not None and length > allowed:
                    raise CapExceeded(f'Content-Length {length} exceeds remaining allowance {allowed} bytes')
                while True:
                    block = reply.read(min(128 * 1024, allowed - read + 1))
                    if not block:
                        break
                    read += len(block)
                    budget.consume(len(block))
                    if read > allowed:
                        raise CapExceeded(f'Response exceeds {allowed} wire bytes')
                    handle.write(block)
                if length is not None and read != length:
                    raise OSError(f'Truncated response: got {read}, expected {length} bytes')
                return {'status': reply.status, 'resolved_url': reply.url, 'headers': headers,
                        'wire_bytes': read, 'seconds': round(monotonic() - started, 3)}
        except HTTPError as exc:
            errors.append({'attempt': attempt + 1, 'http': exc.code, 'error': str(exc), 'bytes': read})
            if exc.code not in {408, 429, 500, 502, 503, 504} or attempt == 2:
                raise
            delay = exc.headers.get('Retry-After', '')
            sleep(min(30, int(delay)) if delay.isdigit() else 2 ** attempt)
        except (TimeoutError, OSError, URLError) as exc:
            errors.append({'attempt': attempt + 1, 'error': str(exc), 'bytes': read})
            if attempt == 2:
                raise
            sleep(2 ** attempt)


def mgf_rows(source, formula, adduct, cap, totals):
    block, headers, mz, intensity = None, None, None, None
    read = 0
    while True:
        raw = source.readline(4 * MIB + 1)
        if not raw:
            break
        read += len(raw)
        if read > cap or len(raw) > 4 * MIB:
            raise CapExceeded('Expanded MGF or line size exceeds configured cap')
        line = raw.decode('utf-8-sig' if read == len(raw) else 'utf-8').strip()
        if line.upper() == 'BEGIN IONS':
            if block is not None:
                raise ValueError('Nested MGF block')
            block, headers, mz, intensity = {}, [], [], []
        elif line.upper() == 'END IONS':
            if block is None:
                raise ValueError('Unexpected END IONS')
            source_formula, source_adduct = block.get('FORMULA'), block.get('ADDUCT')
            if source_formula is None or formula_hill(source_formula)[0] != formula or source_adduct != adduct:
                raise ValueError(f'Atlas block mismatches request: {source_formula!r} {source_adduct!r}')
            if not block.get('SMILES') or 'COLLISION_ENERGY' not in block:
                raise ValueError('Atlas block lacks SMILES or collision energy')
            energy = float(block['COLLISION_ENERGY'])
            precursor = float(block['PEPMASS'].split()[0])
            if not isfinite(energy) or not isfinite(precursor):
                raise ValueError('Non-finite precursor or energy')
            cid = next((block[k] for k in ('CID', 'PUBCHEM_CID', 'PUBCHEMID', 'PUBCHEM', 'PUBCHEM CID') if block.get(k)), None)
            totals['spectra'] += 1
            totals['peaks'] += len(mz)
            totals['missing_cid'] += int(cid is None)
            if block.get('NUM PEAKS', str(len(mz))) != str(len(mz)):
                totals['declared_peak_mismatches'] += 1
            yield {'row': totals['spectra'], 'formula': formula, 'adduct': adduct, 'collision_energy_ev': energy,
                   'smiles': block['SMILES'], 'cid': cid, 'inchikey': block.get('INCHIKEY'), 'inchi': block.get('INCHI'),
                   'precursor_mz': precursor, 'mz': mz, 'intensity': intensity,
                   'fragment_ids': block['FRAGS'].split(',') if 'FRAGS' in block else None, 'headers': headers}
            block = None
        elif block is None:
            if line and not line.startswith(('#', ';', '!')):
                raise ValueError(f'Unexpected text outside MGF block: {line[:80]!r}')
        elif '=' in line:
            name, value = line.split('=', 1)
            headers.append([name, value])
            block[name.upper()] = value.strip()
        elif line and not line.startswith(('#', ';', '!')):
            parts = line.split()
            if len(parts) != 2:
                raise ValueError(f'Unexpected peak row {line[:80]!r}')
            m, v = map(float, parts)
            if not isfinite(m) or not isfinite(v):
                raise ValueError('Non-finite spectral peak')
            mz.append(m)
            intensity.append(v)
    if block is not None:
        raise ValueError('Truncated MGF block')
    totals['decoded_bytes'] = read
    if totals['spectra'] == 0:
        raise ValueError('No MGF spectra found')


def process(raw, destination, formula, adduct, cap):
    with raw.open('rb') as handle:
        magic = handle.read(4)
    counts, identities, energies = Counter(), set(), Counter()

    def sink(source):
        with destination.open('wb') as binary, GzipFile(filename='', mode='wb', fileobj=binary, mtime=0) as zipped:
            for row in mgf_rows(source, formula, adduct, cap, counts):
                identities.add(row['smiles'])
                energies[row['collision_energy_ev']] += 1
                zipped.write((json.dumps(row, separators=(',', ':'), ensure_ascii=False, allow_nan=False) + '\n').encode())

    if magic.startswith(b'\x1f\x8b'):
        with GzipFile(filename=raw) as incoming:
            sink(incoming)
        compression = 'gzip'
    elif magic.startswith(b'PK'):
        with ZipFile(raw) as archive:
            files = [item for item in archive.infolist() if not item.is_dir() and item.filename.lower().endswith('.mgf')]
            if len(files) != 1:
                raise ValueError('Expected exactly one MGF file inside the Atlas ZIP')
            if files[0].file_size > cap:
                raise CapExceeded('Declared ZIP member size exceeds expanded budget')
            with archive.open(files[0]) as incoming:
                sink(incoming)
        compression = 'zip'
    else:
        with raw.open('rb') as incoming:
            sink(incoming)
        compression = 'plain'
    return {**counts, 'unique_smiles': len(identities), 'energy_counts_ev': dict(sorted(energies.items())), 'compression': compression}


def fetch(formula, adduct, out, route, cap, decoded_cap, budget):
    formula, _ = formula_hill(formula)
    if adduct not in ADDUCTS:
        raise ValueError('Only public [M-H]- and [M+H]+ routes are supported')
    out.mkdir(exist_ok=True, parents=True)
    stem = f'{formula}_{SIGNS[adduct]}'
    receipt = out / f'{stem}.receipt.json'
    src = url(formula, adduct, route)
    if receipt.exists():
        saved = json.loads(receipt.read_bytes())
        if saved['state'] == 'complete' and all((out / p).is_file() and sha(out / p) == digest for p, digest in saved['files'].items()):
            return {**saved, 'reused': True}
    record = {'formula': formula, 'adduct': adduct, 'model': 'ICEBERG PubChem 2.1', 'source_url': src,
              'retrieved_utc': datetime.now(timezone.utc).isoformat(), 'errors': [], 'state': 'failed'}
    try:
        with TemporaryDirectory(prefix='atlas-stage-', dir=out) as stage:
            partial = Path(stage) / 'raw.bin'
            rows = Path(stage) / f'{stem}.rows.jsonl.gz'
            record['http'] = download(src, partial, cap, budget, record['errors'])
            record['summary'] = process(partial, rows, formula, adduct, decoded_cap)
            ext = {'plain': '.mgf', 'gzip': '.mgf.gz', 'zip': '.zip'}[record['summary']['compression']]
            raw_name = stem + ext
            record['files'] = {raw_name: sha(partial), rows.name: sha(rows)}
            record['raw'] = raw_name
            record['rows'] = rows.name
            partial.replace(out / raw_name)
            rows.replace(out / rows.name)
            record['state'] = 'complete'
    except HTTPError as exc:
        record['state'] = 'unavailable' if exc.code == 404 else 'authentication_required' if exc.code == 401 else 'failed'
        record['error'] = str(exc)
    except (OSError, ValueError, EOFError, BadZipFile, KeyError) as exc:
        record['error'] = str(exc)
    stage_receipt = receipt.with_suffix('.partial')
    write_json(stage_receipt, record)
    stage_receipt.replace(receipt)
    return record


def request_rows(path):
    dataset = json.loads(path.read_bytes())
    if isinstance(dataset, dict):
        if isinstance(dataset.get('rows'), list):
            dataset = dataset['rows']
        else:
            source = dataset.get('panels', dataset)
            dataset = [dict(row, panel=key) for key, rows in source.items()
                       if isinstance(rows, (dict, list)) for row in (rows.values() if isinstance(rows, dict) else rows)
                       if isinstance(row, dict) and 'formula' in row]
    panels = {}
    for row in dataset:
        sign = str(row.get('sign', '')).lower()
        adduct = row.get('adduct') or {'pos': '[M+H]+', 'positive': '[M+H]+', '+1': '[M+H]+', '1': '[M+H]+', '+': '[M+H]+',
                                      'neg': '[M-H]-', 'negative': '[M-H]-', '-1': '[M-H]-', '-': '[M-H]-'}.get(sign)
        if adduct not in ADDUCTS:
            raise ValueError(f'Unsupported sign/adduct for {row["formula"]}: {sign} {adduct}')
        panels.setdefault(row.get('panel', row.get('source', 'unassigned')), []).append((row['formula'], adduct))
    return [rows[i] for i in range(max(map(len, panels.values()), default=0)) for rows in panels.values() if i < len(rows)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--formula', action='append', default=[])
    parser.add_argument('--adduct', choices=ADDUCTS, action='append', default=[])
    parser.add_argument('--requests', type=Path, help='JSON list of objects with formula and adduct')
    parser.add_argument('--output', type=Path, default=HERE / 'cache')
    parser.add_argument('--route', choices=('http', 'dav'), default='http')
    parser.add_argument('--wire-mib', type=int, default=128)
    parser.add_argument('--expanded-mib', type=int, default=512)
    parser.add_argument('--budget-mib', type=int, default=512)
    parser.add_argument('--workers', type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(HERE):
        parser.error('--output must be inside exp61/atlas')
    if min(args.wire_mib, args.expanded_mib, args.budget_mib) <= 0:
        parser.error('Byte caps must be positive')
    pairs = [(formula, adduct) for formula in args.formula for adduct in (args.adduct or ADDUCTS)]
    if args.requests:
        pairs.extend(request_rows(args.requests))
    if not pairs:
        parser.error('Supply --formula or --requests')
    pairs = list(dict.fromkeys((formula_hill(formula)[0], adduct) for formula, adduct in pairs))
    budget = Budget(args.budget_mib * MIB)
    good = True
    records = []
    def get(pair):
        formula, adduct = pair
        return fetch(formula, adduct, args.output, args.route, args.wire_mib * MIB, args.expanded_mib * MIB, budget)

    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        for item in workers.map(get, pairs):
            print(json.dumps({k: v for k, v in item.items() if k != 'http'}, allow_nan=False), flush=True)
            records.append({k: item[k] for k in ('formula', 'adduct', 'state')} | {'reused': item.get('reused', False)})
            good &= item['state'] in {'complete', 'unavailable'}
            staged = args.output / 'batch.partial'
            write_json(staged, {'requests': records, 'total_transferred_bytes': budget.used})
            staged.replace(args.output / 'batch.json')
    write_json(args.output / 'batch.json', {'requests': records, 'total_transferred_bytes': budget.used})
    return 0 if good else 2


if __name__ == '__main__':
    raise SystemExit(main())
