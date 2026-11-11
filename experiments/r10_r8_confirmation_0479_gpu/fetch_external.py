"""Download public Zenodo release after checking declared license and SHA256."""
import hashlib, json, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / 'cache'
CACHE.mkdir(exist_ok=True)
url = 'https://zenodo.org/api/records/20042904'
req = urllib.request.Request(url, headers={'User-Agent':'CASMI-research/1.0'})
with urllib.request.urlopen(req, timeout=90) as response:
    meta = json.load(response)
(CACHE / 'zenodo_metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
license = meta['metadata'].get('license')
print('LICENSE', license, flush=True)
assert license and license.get('id') in ('cc-by-4.0', 'cc0-1.0'), license
item = next(f for f in meta['files'] if f['key'].endswith('.mgf.zst'))
dest = CACHE / item['key']
if not dest.exists():
    with urllib.request.urlopen(item['links']['self'], timeout=180) as response, dest.open('wb') as output:
        while chunk := response.read(8 * 1024 * 1024):
            output.write(chunk)
            print('downloaded', output.tell(), flush=True)
sha = hashlib.file_digest(dest.open('rb'), 'sha256').hexdigest()
assert sha == 'aee5a595960ef1284fe9977b6560a1ff771c07bb28c4a8e2e2ef47020b35724e', sha
print('VERIFIED', dest, sha, flush=True)
