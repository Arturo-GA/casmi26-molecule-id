"""Archive small public source exports with exact response hashes."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import md5, sha256
import json
from pathlib import Path

import requests


HERE=Path(__file__).resolve().parent
LIB='https://library.gnps2.org/api/libraries/'
ZEN='https://zenodo.org/api/records'


def fetch(job):
    name,url,params,limit=job
    try:
        with requests.get(url,params=params,timeout=(10,90),stream=True) as r:
            result=dict(url=r.url,status=r.status_code,content_type=r.headers.get('Content-Type'))
            if not r.ok:
                return name,result
            decoded=bytearray()
            for part in r.iter_content(256*1024):
                decoded.extend(part)
                if len(decoded)>limit:
                    raise ValueError('Exceeded metadata transfer cap')
            path=HERE/'source'/f'{name}.json'
            value=json.loads(decoded)
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(decoded)
            return name,dict(result,bytes=len(decoded),sha256=sha256(decoded).hexdigest(),entries=len(value))
    except (ValueError,requests.RequestException) as err:
        return name,dict(url=url,error=str(err))


def retry_qtof_and_standards():
    source = HERE / 'source'
    records = json.loads((source / 'acantha_search.json').read_bytes())['hits']['hits']
    record = next(r for r in records if r['id'] == 20772997)
    receipt = json.loads((HERE / 'receipts.json').read_bytes())

    def archive_standard(item):
        url = item['links']['self']
        response = requests.get(url, timeout=(10, 35))
        response.raise_for_status()
        content = response.content
        assert len(content) == item['size'] and 'md5:' + md5(content).hexdigest() == item['checksum']
        (source / item['key']).write_bytes(content)
        return item['key'], dict(url=url, bytes=len(content), sha256=sha256(content).hexdigest())

    with ThreadPoolExecutor(max_workers=5) as pool:
        qtof = pool.submit(fetch, ('WINE-DB-QTOF', LIB+'WINE-DB-QTOF/json', None, 74_000_000))
        fallback = pool.submit(fetch, ('WINE-DB-QTOF-legacy', 'https://external.gnps2.org/gnpslibrary/WINE-DB-QTOF.json', None, 27_000_000))
        cids = '11666871,44593583,11624161,5318517,11869597,11631693'
        pubchem = pool.submit(fetch, ('acantha_pubchem', f'https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cids}/property/InChIKey,SMILES,MolecularFormula/JSON', None, 60_000))
        standards = dict(pool.map(archive_standard, record['files']))
        receipt.update(dict(job.result() for job in (qtof, fallback, pubchem)))
        receipt['acantha_standards'] = standards
    (HERE/'receipts.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    for key in ('WINE-DB-QTOF', 'WINE-DB-QTOF-legacy', 'acantha_pubchem', 'acantha_standards'):
        print(key, receipt[key], flush=True)


def main():
    jobs=[(name,LIB+name+'/json',None,30_000_000) for name in (
        'WINE-DB-QTOF','WINE-DB-ORBITRAP','LEAFBOT','ZENOTOF-STEROID-LIBRARY','TUEBINGEN-NATURAL-PRODUCT-COLLECTION')]
    jobs += [('acantha_search',ZEN,{'q':'title:"The chemotaxonomic map of labdane diterpenoids in Acanthaceae"','size':12},1_000_000),
             ('LEAFBOT-legacy','https://external.gnps2.org/gnpslibrary/LEAFBOT.json',None,9_000_000),
             ('WineDB_MSV000102315','https://explorer.gnps2.org/api/datasets/MSV000102315/files',None,4_000_000),
             ('WineDB_MSV000104069','https://explorer.gnps2.org/api/datasets/MSV000104069/files',None,4_000_000),
             ('WineDB_network',ZEN+'/17859385',None,1_000_000)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results=dict(pool.map(fetch,jobs))
    (HERE/'receipts.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8')
    for k,result in results.items():
        print(k,result,flush=True)


if __name__=='__main__':
    import sys
    if sys.argv[1:] == ['--retry-qtof-and-standards']:
        retry_qtof_and_standards()
    else:
        main()
