"""Verify the real smoke downloads and parser parity for plain, gzip and ZIP MGF."""

from gzip import GzipFile
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

from fetch_atlas import HERE, process, sha, write_json


def run():
    cache = HERE / 'cache'
    smoke = {}
    with TemporaryDirectory(prefix='atlas-parser-check-', dir=HERE) as stage:
        workspace = Path(stage)
        for sign in ('neg', 'pos'):
            record = json.loads((cache / f'C6H6O2_{sign}.receipt.json').read_bytes())
            assert record['state'] == 'complete'
            assert all(sha(cache / p) == h for p, h in record['files'].items())
            raw = cache / record['raw']
            full = workspace / f'{sign}.jsonl.gz'
            details = process(raw, full, record['formula'], record['adduct'], 128 * 1024 * 1024)
            assert sha(full) == record['files'][record['rows']]
            assert details['spectra'] == 6760 and details['unique_smiles'] == 338
            first = raw.read_bytes().split(b'END IONS', 1)[0]
            raw_block = first.replace(b'BEGIN IONS', b'BEGIN IONS\nCID=12345', 1) + b'END IONS\n'
            plain = workspace / 'single.mgf'
            gzd = workspace / 'single.mgf.gz'
            zipped = workspace / 'single.zip'
            plain.write_bytes(raw_block)
            with GzipFile(gzd, 'wb') as target:
                target.write(raw_block)
            with ZipFile(zipped, 'w', compression=ZIP_DEFLATED) as target:
                target.writestr('single.mgf', raw_block)
            hashes = []
            for p in (plain, gzd, zipped):
                output = workspace / 'probe.jsonl.gz'
                probe = process(p, output, record['formula'], record['adduct'], 10 * 1024)
                assert probe['spectra'] == 1 and probe.get('missing_cid', 0) == 0
                with GzipFile(output) as source:
                    row = json.loads(source.readline())
                assert row['cid'] == '12345' and len(row['mz']) == len(row['intensity'])
                hashes.append(sha(output))
            assert len(set(hashes)) == 1
            smoke[sign] = {'full_normalized_sha256': sha(full), 'compression_fixture_sha256': hashes[0], 'spectra': details['spectra']}
    write_json(HERE / 'verification.json', smoke)
    print(json.dumps(smoke), flush=True)


if __name__ == '__main__':
    run()
