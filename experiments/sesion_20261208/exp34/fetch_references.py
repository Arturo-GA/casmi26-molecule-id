"""Recover checked Spectraverse blocks by ordinal ranges without transferring the full MGF."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
from time import sleep
import re

import numpy as np
import pandas as pd
import requests

from inventory import HERE, META, digest, read, write

URL='https://zenodo.org/records/23745627/files/spectraverse-1.0.3.mgf'
TOTAL=1182594812
TITLE=re.compile(rb'(?m)^BEGIN IONS\r?\nTITLE=(SPECTRAVERSE[0-9]+)\r?\n')
BLOCK=re.compile(rb'(?ms)^BEGIN IONS\r?\n(.*?)^END IONS\s*$')
PROBE=256*1024
SPECTRA=HERE/'source_spectra.parquet'


@lru_cache(maxsize=256)
def get(first,last):
    for attempt in range(4):
        try:
            headers={'Range':f'bytes={first}-{last}','Accept-Encoding':'identity'}
            with requests.get(URL,params={'download':'1','exp34_range':f'{first}-{last}'},headers=headers,
                              timeout=(15,90),stream=True) as response:
                expected=f'bytes {first}-{last}/{TOTAL}'
                if response.status_code!=206 or response.headers.get('Content-Range')!=expected:
                    raise IOError(f'Expected range {expected}, got status {response.status_code} and '
                                  f'{response.headers.get("Content-Range")}')
                data=response.content
                if len(data)!=last-first+1:
                    raise IOError('Truncated response')
                return data
        except (requests.RequestException,OSError) as error:
            if attempt==3:
                raise OSError(f'MGF range {first}–{last} unavailable: {type(error).__name__}') from None
            sleep(attempt+1)


def locate(target, ordinals):
    lo,hi=0,TOTAL-1
    lo_row,hi_row=0,len(ordinals)-1
    for _ in range(40):
        if lo>hi or lo_row>target or hi_row<target:
            raise ValueError(f'Index and MGF order disagree for ordinal {target}')
        fraction=(target-lo_row)/max(1,hi_row-lo_row)
        fraction=min(.8,max(.2,fraction))
        start=min(TOTAL-PROBE,max(0,int(lo+(hi-lo)*fraction)-PROBE//2))
        data=get(start,start+PROBE-1)
        hits=[(ordinals[m[1].decode()],start+m.start()) for m in TITLE.finditer(data)]
        if not hits:
            raise ValueError(f'No MGF title at byte {start}')
        if any(x[0]>=y[0] for x,y in zip(hits,hits[1:])):
            raise ValueError('MGF titles not in the CSV-provided order')
        for ordinal,pos in hits:
            if ordinal==target:
                return pos
        if hits[-1][0]<target:
            lo_row,lo=hits[-1]
        elif hits[0][0]>target:
            hi_row,hi=hits[0]
        else:
            raise ValueError(f'Missing MGF title for ordinal {target}')
    raise TimeoutError(f'Could not locate MGF ordinal {target}')


def fetch_group(group,ordinals,wanted):
    first=locate(int(group[0]),ordinals)
    last=locate(int(group[-1])+1,ordinals)-1 if group[-1]+1<len(ordinals) else TOTAL-1
    if last-first>16*1024*1024:
        raise ValueError('Unexpectedly large reference group')
    data=get(first,last)
    rows=[]
    for raw in BLOCK.finditer(data):
        fields={}
        mz,intensity=[],[]
        for line in raw[1].decode('utf-8').splitlines():
            if '=' in line:
                name,value=line.split('=',1)
                fields[name]=value
            elif line:
                m,y=line.split()[:2]
                mz.append(float(m))
                intensity.append(float(y))
        title=fields.get('TITLE')
        if title in wanted:
            row=wanted[title]
            if (fields['SMILES']!=row['SMILES'] or fields['SOURCE']!=row['SOURCE'] or fields['ADDUCT']!=row['ADDUCT']
                or abs(float(fields['PRECURSOR_MZ'])-row['PRECURSOR_MZ'])>1e-8 or len(mz)!=row['NUM_PEAKS']):
                raise ValueError(f'MGF metadata do not match CSV for {title}')
            rows.append(dict(TITLE=title,**row,mz=mz,intensity=intensity,block_sha256=sha256(raw[0]).hexdigest()))
    return rows,dict(first=first,last=last,sha256=sha256(data).hexdigest(),selected=len(rows))


def main():
    inventory=read(HERE/'source_inventory.json')
    candidates=HERE/'candidate_metadata.parquet'
    if digest(candidates)!=inventory['candidate_metadata_sha256']:
        raise ValueError('Candidate census changed')
    candidate=pd.read_parquet(candidates)
    chosen=candidate[candidate.chemistry_qa & ~candidate.track.eq('riken_plant_census_only')].copy()
    fields=['TITLE','SOURCE','SMILES','ADDUCT','PRECURSOR_MZ','NUM_PEAKS','metric_key','track']
    wanted=chosen[fields].set_index('TITLE').to_dict('index')
    titles=pd.read_csv(META,usecols=['TITLE']).TITLE.tolist()
    ordinal={title:i for i,title in enumerate(titles)}
    indices=np.array(sorted(ordinal[title] for title in wanted),dtype=int)
    groups=np.split(indices,np.flatnonzero(np.diff(indices)>140)+1) if len(indices) else []
    groups=[chunk for group in groups for chunk in np.array_split(group,max(1,1+(group[-1]-group[0])//1200)) if len(chunk)]
    print('Retrieving',len(indices),'spectra in',len(groups),'ordinal ranges',flush=True)
    directory=HERE/'ranges'
    directory.mkdir(exist_ok=True)
    rows,receipts=[],[]
    def group_data(group):
        cache=directory/f'{group[0]}-{group[-1]}.json'
        if cache.exists():
            try:
                value=read(cache)
            except ValueError:
                value=None
            if value is not None:
                return value['rows'],value['receipt']
        result,receipt=fetch_group(group,ordinal,wanted)
        tmp=cache.with_suffix('.tmp')
        write(tmp,dict(rows=result,receipt=receipt))
        tmp.replace(cache)
        return result,receipt
    with ThreadPoolExecutor(max_workers=5) as pool:
        for result,receipt in pool.map(group_data,groups):
            rows.extend(result)
            receipts.append(receipt)
            print('Range',len(receipts),'of',len(groups),'selected',len(result),flush=True)
    if len(rows)!=len(wanted) or {row['TITLE'] for row in rows}!=set(wanted):
        raise ValueError('Selected MGF blocks incomplete or repeated')
    for group,receipt in zip(groups,receipts,strict=True):
        if receipt['selected']!=len(group):
            raise ValueError(f'Range omitted part of ordinal group {group[0]}–{group[-1]}')
    pd.DataFrame(rows).to_parquet(SPECTRA,index=False)
    write(HERE/'fetch_receipt.json',dict(source_url=URL,full_size=TOTAL,full_md5='52ed27db2d5b764a636fb2ce246004aa',
          downloaded_range_bytes=sum(r['last']-r['first']+1 for r in receipts),ranges=receipts,
          selected=len(rows),candidate_meta_sha256=digest(candidates),subset_sha256=digest(SPECTRA)))


if __name__=='__main__':
    main()
