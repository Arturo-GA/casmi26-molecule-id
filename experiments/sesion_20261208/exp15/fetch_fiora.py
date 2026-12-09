"""Download and verify the exact public FIORA source and state dict via Git."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1, sha256
import json
from pathlib import Path
from urllib.request import Request, urlopen


HERE = Path(__file__).resolve().parent
DEST = HERE / 'fiora_upstream'
REVISION = 'e19ef82c9a6cb9dbac92bce23e914008f1aeb44e'
REPOSITORY = 'BAMeScience/fiora'
MODEL_DIR = 'fiora/resources/models'


def read(url):
    with urlopen(Request(url, headers={'User-Agent': 'CASMI-annotation-research'}), timeout=25) as response:
        return response.read()


def file(entry):
    name = entry['path']
    dest = DEST / name
    actual = None
    for attempt in range(3):
        try:
            data = dest.read_bytes() if attempt == 0 and dest.is_file() else read(
                f'https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/{name}')
            head = f'blob {len(data)}\0'.encode('ascii')
            if sha1(head + data).hexdigest() != entry['sha']:
                raise ValueError(f'Git blob differs for {name}')
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            actual = sha256(data).hexdigest()
            break
        except (OSError, ValueError):
            if attempt == 2:
                raise
    return name, actual


def fetch():
    tree = json.loads(read(f'https://api.github.com/repos/{REPOSITORY}/git/trees/{REVISION}?recursive=1'))
    assert not tree['truncated']
    wanted = {f'{MODEL_DIR}/fiora_OS_v1.0.0_{suffix}' for suffix in ('state.pt', 'params.json')}
    wanted |= {'LICENSE', 'README.md', 'pyproject.toml',
               'resources/data/msnlib/download_msnlib.py', 'resources/data/msnlib/preprocess_msnlib.py'}
    entries = [item for item in tree['tree'] if item['type'] == 'blob' and (
        item['path'] in wanted or (item['path'].startswith('fiora/') and item['path'].endswith('.py')))]
    print(f'{len(entries)} public source files, {sum(x["size"] for x in entries)} bytes', flush=True)
    with ThreadPoolExecutor(max_workers=10) as pool:
        files = dict(pool.map(file, entries))
    (DEST / 'receipt.json').write_text(json.dumps(dict(commit=REVISION, files=files), indent=2), encoding='utf-8')


if __name__ == '__main__':
    fetch()
