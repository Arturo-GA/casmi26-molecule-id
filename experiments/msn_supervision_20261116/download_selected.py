"""Download only the versioned file selected before content inspection."""
from pathlib import Path
import datetime, hashlib, json, urllib.request, urllib.parse

HERE = Path(__file__).resolve().parent

def main():
    selection = json.loads((HERE/'SELECTION.json').read_text(encoding='utf-8'))
    item = selection['selected']
    url = item['links']['self']
    assert urllib.parse.urlparse(url).netloc == 'zenodo.org'
    assert url.startswith('https://zenodo.org/api/records/21105617/files/')
    target = HERE/'data'/item['key']
    assert target.resolve().parent == (HERE/'data').resolve()
    target.parent.mkdir(exist_ok=True)
    assert not target.exists(), 'Do not overwrite an existing pinned file'
    md5 = hashlib.md5(); sha = hashlib.sha256(); count = 0
    with urllib.request.urlopen(url, timeout=45) as response, target.open('xb') as f:
        while chunk := response.read(1024*1024):
            count += len(chunk)
            assert count <= item['size'], 'Size exceeds pinned metadata'
            md5.update(chunk); sha.update(chunk); f.write(chunk)
    assert count == item['size']
    assert 'md5:'+md5.hexdigest() == item['checksum']
    receipt = {'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
               'file':item['key'], 'url':url, 'bytes':count, 'md5':md5.hexdigest(),
               'sha256':sha.hexdigest(), 'selection_sha256':hashlib.sha256((HERE/'SELECTION.json').read_bytes()).hexdigest(),
               'download_code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'license':selection['license'], 'redistributed':False, 'status':'VERIFIED'}
    (HERE/'DOWNLOAD.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'bytes':count,'sha256':sha.hexdigest(),'status':'VERIFIED'}))

if __name__ == '__main__':
    main()
