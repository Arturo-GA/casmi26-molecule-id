"""Record accessible public metadata and the central directory of the ENPKG deposit."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import requests


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/'research_wide'))
from verify_standard_ms2 import SelectiveRange


CHEM = 'https://chemrxiv.org/engage'
ZEN = 'https://zenodo.org/api/records'
CR = 'https://api.crossref.org/works'
GIT = 'https://api.github.com'
TITLE = 'MS2Mol A transformer model for illuminating dark chemical space from mass spectra'
MSMOL_ID = '64f76a0279853bbd7829bf27'
TERMS = ('EnvedaLight', 'EnvedaDark', 'EnvedaKnown', 'MS2Mol')


def save(name,value):
    (HERE/name).write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False)+'\n',encoding='utf-8')


def public(name, url, params=None):
    try:
        result = requests.get(url, params=params, timeout=(10,22), headers={'Accept': 'application/json'})
        receipt = dict(url=result.url, status=result.status_code, bytes=len(result.content),
                       sha256=sha256(result.content).hexdigest())
        if result.ok:
            try:
                value = result.json()
            except ValueError:
                receipt['content_type'] = result.headers.get('Content-Type')
            else:
                save(f'{name}.json', value)
                receipt['file'] = f'{name}.json'
        return name, receipt
    except requests.RequestException as err:
        return name, {'url': url, 'error': str(err)}


def item(filename):
    return json.loads((HERE/filename).read_bytes())


def searches():
    args = [('zenodo_14940366',ZEN+'/14940366',None),('zenodo_latest',ZEN+'/14940366/versions/latest',None),
            ('zenodo_versions',ZEN+'/14940366/versions',{'size': 20}),
            ('chemrxiv_api',CHEM+'/chemrxiv/public-api/v1/items/'+MSMOL_ID,None),
            ('chemrxiv_gateway',CHEM+'/api-gateway/chemrxiv/public-api/v1/items/'+MSMOL_ID,None),
            ('crossref_v4',CR+'/10.26434/chemrxiv-2023-vsmpx-v4',None),
            ('crossref_title',CR,{'query.bibliographic': TITLE, 'rows': 15}),
            ('datacite_title','https://api.datacite.org/dois',{'query':'titles.title:"MS2Mol"','page[size]': 12})]
    for term in TERMS:
        args.append((f'zenodo_search_{term}', ZEN, {'q': f'"{term}"', 'size': 12}))
    for name, full in [('chemical_repo','enveda/chemical-space-estimation'),('evaluation_repo','commons-research/ms2mol-evaluation'),
                       ('commons_repo','commons-research/MS2Mol'),('msgo_repo','aaronma2020/MSGO')]:
        args.append((name,GIT+'/repos/'+full+'/git/trees/main',{'recursive': '1'}))
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = dict(pool.map(lambda x: public(*x), args))
    save('source_receipts.json', results)
    for k,v in sorted(results.items()):
        print(k,v.get('status'),v.get('bytes'), v.get('error',''),flush=True)


def enpkg_zip():
    latest = HERE/'zenodo_latest.json'
    archive = item(latest.name) if latest.exists() else item('zenodo_14940366.json')
    f, = [x for x in archive['files'] if x['key'].endswith('.zip')]
    url = f['links'].get('content',f['links'].get('self'))
    with SelectiveRange(url,f['size']) as remote, ZipFile(remote) as z:
        members = [{'name':x.filename,'bytes':x.file_size,'compressed':x.compress_size,'crc':f'{x.CRC:08x}',
                    'offset':x.header_offset} for x in z.infolist() if not x.is_dir()]
    save('enpkg_zip.json',dict(record=archive['id'], link=url, entire_bytes=f['size'],
                              md5=f['checksum'], members=members))
    print('Indexed',len(members),'members of',archive['id'],flush=True)


if __name__ == '__main__':
    if len(sys.argv)>1 and sys.argv[1]=='zip':
        enpkg_zip()
    else:
        searches()
