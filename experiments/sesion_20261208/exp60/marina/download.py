"""Download and verify only the named public MARINA release members used by Exp60."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path, PurePosixPath
import shutil
import struct
import tarfile
import time
from urllib.request import Request, urlopen
import zlib


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FORUM = ROOT / 'research_wide/leaders_1208/forum'
ASSETS = HERE / 'assets'
CODE = HERE / 'upstream'
MODEL = 'marina-db-flagship-uniqmult-s0'
FP = 'RankingEntropyUniqueMultiplicity'
CHUNK_BYTES = 8 * 1024 * 1024
WORKERS = 4
MEMBERS = {
    'MARINA-checkpoints.zip': {MODEL + '/model.ckpt': 'model.ckpt'},
    'MARINA-DB.zip': {f'{FP}/bitinfo_to_idx.pkl': 'bitinfo_to_idx.pkl', f'{FP}/rankingset.pt': 'rankingset.pt'},
    'MARINA-DB-raw.zip': {'structures.parquet': 'structures.parquet'},
}


def digest(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def sumfile(path):
    return dict((name, h) for h, name in (line.split() for line in path.read_text(encoding='utf-8').splitlines() if line.strip()))


def open_range(link, archive_size, first, last):
    assert 0 <= first <= last < archive_size and last - first + 1 <= CHUNK_BYTES
    headers = {'Range': f'bytes={first}-{last}', 'Accept-Encoding': 'identity'}
    response = urlopen(Request(link, headers=headers), timeout=50)
    if response.status != 206 or response.headers['Content-Range'] != f'bytes {first}-{last}/{archive_size}':
        response.close()
        raise ValueError('Unexpected response to bounded Range request')
    return response


def member_start(details, entry, name):
    offset = entry['offset']
    limit = min(details['size'] - 1, offset + 511)
    with open_range(details['links']['self'], details['size'], offset, limit) as response:
        header = response.read(limit - offset + 1)
    assert header[:4] == b'PK\x03\x04'
    name_sz, extra_sz = struct.unpack_from('<HH', header, 26)
    assert header[30:30 + name_sz].decode('utf-8') == name
    return offset + 30 + name_sz + extra_sz


def fetch(details, entry, name, dest, checksum):
    if dest.is_file():
        assert dest.stat().st_size == entry['uncompressed_bytes'] and digest(dest) == checksum
        return
    start = member_start(details, entry, name)
    amount = entry['compressed_bytes']
    partial = dest.with_name(dest.name + '.range-part')
    downloaded = partial.stat().st_size if partial.exists() else 0
    assert downloaded <= amount
    def get_chunk(offset):
        size = min(CHUNK_BYTES, amount - offset)
        first = start + offset
        for attempt in range(3):
            try:
                with open_range(details['links']['self'], details['size'], first, first + size - 1) as response:
                    chunk = response.read(size + 1)
                    assert len(chunk) == size
                return chunk
            except (OSError, ValueError, AssertionError) as exc:
                if attempt == 2:
                    raise
                print(f'{dest.name}: retry after {type(exc).__name__}', flush=True)
                time.sleep(2 ** attempt)
    with partial.open('ab') as f, ThreadPoolExecutor(max_workers=WORKERS) as pool:
        while downloaded < amount:
            batch = range(downloaded, min(amount, downloaded + WORKERS * CHUNK_BYTES), CHUNK_BYTES)
            for chunk in pool.map(get_chunk, batch):
                f.write(chunk)
                f.flush()
                downloaded += len(chunk)
                print(f'{dest.name}: {downloaded:,}/{amount:,} bytes', flush=True)
    assert partial.stat().st_size == amount
    temporary = partial
    if entry['compression'] == 8:
        temporary = dest.with_name(dest.name + '.extracting')
        decompressor = zlib.decompressobj(-15)
        with partial.open('rb') as compressed, temporary.open('wb') as out:
            while block := compressed.read(1 << 18):
                out.write(decompressor.decompress(block))
            out.write(decompressor.flush())
        assert decompressor.eof
    else:
        assert entry['compression'] == 0
    if temporary.stat().st_size != entry['uncompressed_bytes'] or digest(temporary) != checksum:
        raise ValueError(f'Published SHA-256 or member size differs for {name}')
    temporary.replace(dest)
    if partial != temporary:
        partial.unlink()


def unpack_code(tarball):
    outputs = {}
    with tarfile.open(tarball, 'r:gz') as archive:
        for member in archive:
            relative = PurePosixPath(member.name).relative_to('MARINA') if member.name != 'MARINA' else None
            if not relative or not member.isfile() or '..' in relative.parts:
                continue
            name = relative.as_posix()
            if not (name in ('LICENSE', 'README.md') or name.startswith('src/') and name.endswith('.py')):
                continue
            dest = CODE / Path(name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, dest.open('wb') as out:
                shutil.copyfileobj(source, out)
            outputs[name] = digest(dest)
    return outputs


def main(reference_only=False):
    ASSETS.mkdir(parents=True, exist_ok=True)
    public = read(FORUM / 'marina_zenodo.json')
    record = read(FORUM / 'marina_manifest.json')
    files = {f['key']: f for f in public['files']}
    metadata = FORUM / 'marina_meta'
    sources = {z: sumfile(metadata / f'{z}__SHA256SUMS') for z in ('MARINA-DB.zip', 'MARINA-DB-raw.zip')}
    sources['MARINA-checkpoints.zip'] = {record['checkpoint_published']['file']: record['checkpoint_published']['sha256']}
    receipt = {}
    staging = HERE / 'reference_staging' if reference_only else ASSETS
    staging.mkdir(exist_ok=True)
    for package, members in MEMBERS.items():
        if reference_only and package == 'MARINA-checkpoints.zip':
            continue
        for member, filename in members.items():
            entry = record['archives'][package]['entries'][member]
            verified = sources[package][member]
            final = ASSETS / filename
            target = staging / filename
            if not final.exists():
                fetch(files[package], entry, member, target, verified)
                if target != final:
                    target.replace(final)
            else:
                assert digest(final) == verified
            receipt[filename] = {'archive': package, 'member': member, 'sha256': verified, **entry}
    params = metadata / f'MARINA-checkpoints.zip__{MODEL}__params.json'
    retrieval = metadata / 'MARINA-DB-raw.zip__retrieval.parquet'
    assert digest(retrieval) == sources['MARINA-DB-raw.zip']['retrieval.parquet']
    for source, filename in ((params, 'params.json'), (retrieval, 'retrieval.parquet')):
        shutil.copyfile(source, ASSETS / filename)
        receipt[filename] = {'sha256': digest(ASSETS / filename), 'existing_verified_source': source.relative_to(ROOT).as_posix()}
    tarball = FORUM / 'MARINA-code.tar.gz'
    assert digest(tarball) == record['code_sha256']
    code = unpack_code(tarball)
    if reference_only:
        print('MARINA catalogue, vocabulary and exposure inputs verified', flush=True)
        return
    (ASSETS / 'manifest.json').write_text(json.dumps({'doi': record['doi'], 'code_archive_sha256': record['code_sha256'],
          'weights_and_data_license': 'CC BY-NC 4.0', 'code_license': 'MIT',
          'teacher': 'ICEBERG 2.1 trained on NIST23', 'sources': receipt, 'upstream': code}, indent=2) + '\n', encoding='utf-8')
    print('MARINA seed 0, vocabulary, retrieval and exposure inputs verified', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-only', action='store_true')
    main(parser.parse_args().reference_only)
