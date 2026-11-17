"""Pin one small public MSn JSON from a versioned Zenodo record."""
from pathlib import Path
import datetime
import hashlib
import json
import urllib.request

HERE = Path(__file__).resolve().parent
API = 'https://zenodo.org/api/records/21105617'

def write(name, obj):
    (HERE / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')

def main():
    with urllib.request.urlopen(API, timeout=40) as r:
        raw = r.read(4_000_000)
    record = json.loads(raw)
    write('source_record.json', record)
    files = record['files']
    candidates = sorted([f for f in files if f['key'].endswith('_msn.json')], key=lambda f:(f['size'], f['key']))
    selected = candidates[0]
    assert selected['size'] <= 100_000_000
    license_id = record['metadata']['license']['id']
    assert license_id in ('cc-by-4.0', 'CC-BY-4.0'), license_id
    write('SELECTION.json', {
        'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'record_id': record['id'], 'version': record['metadata'].get('version'),
        'license': record['metadata']['license'],
        'api': API, 'api_payload_sha256': hashlib.sha256(raw).hexdigest(),
        'protocol_sha256': hashlib.sha256((HERE/'PROTOCOL.txt').read_bytes()).hexdigest(),
        'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'rule': 'smallest bytes _msn.json; lexicographic tie break',
        'selected': selected, 'num_files': len(files), 'all_file_bytes': sum(f['size'] for f in files),
        'candidates_by_size': [{'key': f['key'], 'size':f['size'], 'checksum': f['checksum']} for f in candidates]
    })
    print(json.dumps({'selected':selected['key'],'size':selected['size'],'checksum':selected['checksum'],'license':license_id}))

if __name__ == '__main__':
    main()
