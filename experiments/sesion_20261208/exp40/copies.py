"""Run the existing Exp18 duplicate test using anonymous public GNPS byte ranges."""

from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pandas as pd

from measured import ROOT, digest, read, write
from panel import AUDIT, PROVISIONAL

sys.path.insert(0,str(ROOT/'exp29'))
import copy_audit as audit

URL='https://www.kaggle.com/api/v1/datasets/download/taeyangg4/casmi26-extlib-gnps-full/'
GNPS=AUDIT/'gnps_window.parquet'


def public_asset(name):
    value=subprocess.run(['curl.exe','-fsSL','--range','0-255','--max-filesize','2048','--max-time','25',
                          '--output',str(AUDIT/f'{name}.probe'),'--dump-header','-',
                          '--write-out','\n%{url_effective}',URL+name],check=True,capture_output=True,text=True)
    header,url=value.stdout.rsplit('\n',1)
    ranges=re.findall(r'^content-range: bytes 0-255/(\d+)\s*$',header,re.M|re.I)
    if not ranges or not url.startswith('https://'):
        raise ValueError('Anonymous dataset endpoint returned no byte range')
    return url,int(ranges[-1])


def public_window():
    import fetch_gnps_window as ranges
    receipt=read(ROOT/'exp29/gnps_window_manifest.json')
    meta_path=audit.REF/'ext_meta.parquet'
    sums=receipt['input_file_sha256']
    if receipt['source']!='taeyangg4/casmi26-extlib-gnps-full' or digest(meta_path)!=sums['ext_meta.parquet']:
        raise ValueError('Public archive provenance differs from the frozen reference')
    meta=pd.read_parquet(meta_path,columns=['precursor_mz','source_id'])
    query=pd.read_parquet(audit.PANEL/'casmi_blind_panel.parquet',columns=['precursor_mz'])
    ids=np.flatnonzero(np.abs(meta.precursor_mz.to_numpy()[:,None]-query.precursor_mz.to_numpy()).min(axis=1)<=1.)
    groups=ranges.bands(ids,35)
    print('GNPS precursor rows',len(ids),'ranges per array',len(groups),flush=True)
    profiles,transfers={},{}
    for name in ('ext_mz.npy','ext_in.npy'):
        raw=public_asset(name)
        info=ranges.header(*raw,len(meta))
        transfers[name]=0
        merged=[]
        for chunk,array,transferred in ranges.ranged_rows(raw,info,groups):
            merged.append(array)
            transfers[name]+=transferred
        profiles[name]=np.concatenate(merged).tolist()
        print(name,transfers[name],flush=True)
    sub=meta.iloc[ids].assign(mz=profiles['ext_mz.npy'],intensity=profiles['ext_in.npy'])
    sub.to_parquet(GNPS,index=False)
    write(AUDIT/'gnps_window_manifest.json',dict(source=receipt['source'],index_hashes_from_exp29=sums,
          precursor_window_rows=len(ids),transferred_bytes=transfers,subset_sha256=digest(GNPS),
          all_intensities_checked=True))


def main(stage):
    AUDIT.mkdir(exist_ok=True)
    audit.HERE=AUDIT
    audit.PANEL=PROVISIONAL/'blind'
    audit.GNPS=GNPS
    audit.PREVIOUS.update(mfsa_expanded=ROOT/'exp29/blind/casmi_blind_panel.parquet',
                         lichen=ROOT/'exp03/panel/lichen_esters/blind/casmi_blind_panel.parquet')
    if stage=='gnps':
        public_window()
    elif stage=='local':
        audit.run(False)
    elif stage=='final':
        audit.run(True)


if __name__=='__main__':
    main(sys.argv[1])
