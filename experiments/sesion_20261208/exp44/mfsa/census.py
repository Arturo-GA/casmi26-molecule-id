"""Audit sodium-adduct acquisitions for the 40 sealed MFSA connectivities."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import RawIOBase
from math import isfinite
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import sleep
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'exp29'))
from extract import SOURCE, digest, params, read, values, write

NA=22.989218
EXP29=ROOT/'exp29'
LOCAL_CONTROLS=ROOT/'exp18/mfsa_panel/private_sources'
PROTOCOL=HERE/'protocol.json'
PLAN=HERE/'source_plan.json'
RECEIPTS=HERE/'vouchers'


def range_bytes(url,length,start,end):
    with TemporaryDirectory(dir=HERE) as tmp:
        path=Path(tmp)/'chunk.bin'
        headers=Path(tmp)/'headers.txt'
        call=subprocess.run(['curl.exe','-fsSL','--connect-timeout','12','--max-time','75',
                             '--range',f'{start}-{end}','--max-filesize',str(end-start+1),
                             '--dump-header',str(headers),'--output',str(path),url],capture_output=True)
        if call.returncode:
            message=call.stderr.decode(errors='replace').strip()
            raise OSError(f'Public range {start}-{end} failed: {message[:130]}')
        block=path.read_bytes()
        response=headers.read_text(encoding='latin1')
    ranges=re.findall(r'^content-range:\s*(.+)$',response,re.I|re.M)
    if not ranges or ranges[-1].strip()!=f'bytes {start}-{end}/{length}' or len(block)!=end-start+1:
        raise OSError(f'Incorrect or truncated public range {start}-{end}')
    return block


class PublicZipRange(RawIOBase):
    """Read a frozen public ZIP, reusing its small verified central directory."""

    def __init__(self,remote,tail):
        self.url=remote['links']['self']
        self.length=remote['size']
        self.tail=tail
        self.tail_start=self.length-len(tail)
        self.position=0

    def tell(self):
        return self.position

    def seek(self,offset,whence=0):
        self.position=(0 if whence==0 else self.position if whence==1 else self.length)+offset
        return self.position

    def read(self,size=-1):
        start=self.position
        size=min(self.length-start,self.length if size<0 else size)
        if start<0:
            raise OSError('Negative ZIP offset')
        if size<=0:
            return b''
        if start>=self.tail_start:
            offset=start-self.tail_start
            block=self.tail[offset:offset+size]
        else:
            block=range_bytes(self.url,self.length,start,start+size-1)
        self.position+=size
        return block


def source_index():
    index={}
    for path in SOURCE.glob('zip_index_15503081_*.json'):
        data=read(path)
        for item in data['members']:
            path=Path(item['name'])
            if path.suffix.casefold()=='.mzml':
                index[path.name.split('_',1)[0]]=(data['source'],item)
    return index


def plan():
    cohort_file=EXP29/'cohort_manifest.json'
    cohort=read(cohort_file)
    labels=EXP29/'labels.json'
    panel=EXP29/'blind/casmi_blind_panel.parquet'
    if digest(panel)!=cohort['blind']['sha256'] or digest(labels)!=cohort['labels_sha256']:
        raise ValueError('Sealed Exp29 panel or labels differ')
    selection=EXP29/'selection_freeze.json'
    if digest(selection)!=cohort['selection_sha256'] or digest(EXP29/'protocol.json')!=cohort['protocol_sha256']:
        raise ValueError('Sealed Exp29 RT/mass metadata differ')
    index=source_index()
    rows={r['sample_id']:r for r in read(selection)['records']}
    ids={r['molecule_id']:r['truth_metric_key'] for r in read(labels)}
    records={}
    for choice in cohort['choices']:
        mid=choice['molecule_id']
        for sid in choice['all_eligible_vouchers']:
            row=rows[sid]
            receipt_path=EXP29/'members'/f'{sid}.json'
            receipt=read(receipt_path)
            _,member=index[sid]
            selected=sid==choice['selected_voucher']
            if (row['truth_metric_key']!=ids[mid] or row['exclusion'] or
                    receipt['member']!=member['name'] or receipt['member_crc32']!=member['crc'] or
                    (selected and digest(receipt_path)!=choice['selected_receipt_sha256'])):
                raise ValueError(f'Mismatched frozen voucher {sid}')
            records[sid]=dict(sample_id=sid,molecule_id=mid,selected_voucher=selected,member=member['name'],
                              original_sha256=receipt['member_sha256'],original_crc32=receipt['member_crc32'],
                              compressed_bytes=receipt['compressed_bytes'],neutral_mass=row['neutral_mass'],
                              published_rt_minutes=row['retention_minutes'],category=row['category'],
                              exp29_receipt_sha256=digest(receipt_path))
    if len(ids)!=40 or set(ids)!={r['molecule_id'] for r in records.values()} or sum(r['selected_voucher'] for r in records.values())!=40:
        raise ValueError('Unexpected number of Exp29 connectivities')
    selected_bytes=sum(r['compressed_bytes'] for r in records.values() if r['selected_voucher'])
    result=dict(exp29_query_sha256=digest(panel),exp29_cohort_sha256=digest(cohort_file),
                protocol_sha256=digest(PROTOCOL),records=records,selected_compressed_bytes=selected_bytes,
                all_compared_compressed_bytes=sum(r['compressed_bytes'] for r in records.values()),
                local_members_usable_for_target_panel=sum((LOCAL_CONTROLS/f'{sid}.mzML').exists() for sid in records))
    write(PLAN,result)
    print('Scope',len(ids),'identities',len(records),'vouchers;',selected_bytes,'primary compressed bytes;',
          result['all_compared_compressed_bytes'],'including replicates',flush=True)
    return result


def scan_time(cv):
    point=cv['MS:1000016']
    value=float(point.get('value'))
    units=point.get('unitAccession')
    if units=='UO:0000031' or point.get('unitName')=='minute':
        return value
    if units=='UO:0000010' or point.get('unitName')=='second':
        return value/60
    raise ValueError(f'Unverified acquisition-time unit: {units}')


def adc_notes(node):
    return sorted({x.get('value','') for x in node.iter()
                   if 'adduct' in x.get('name','').casefold() and x.get('value')})


def scan_mzml(path,row):
    anchor=row['published_rt_minutes']
    target=row['neutral_mass']+NA
    counts,failures=Counter(),Counter()
    chromatogram=[]
    candidates=[]
    for _,node in ET.iterparse(path,events=('end',)):
        if node.tag.rsplit('}',1)[-1]!='spectrum':
            continue
        try:
            cv=params(node)
            positive='MS:1000130' in cv
            level=cv['MS:1000511'].get('value')
            if not positive:
                continue
            if level=='1':
                rt=scan_time(cv)
                if abs(rt-anchor)<=.30:
                    mz,intensity=values(node)
                    signal=float(intensity[np.abs(mz-target)<=target*1e-5].sum())
                    chromatogram.append((rt,signal))
                continue
            if level!='2':
                continue
            counts['positive_ms2']+=1
            if 'MS:1000744' not in cv:
                counts['missing_selected_ion_mz']+=1
                continue
            precursor=float(cv['MS:1000744'].get('value'))
            ppm=(precursor/target-1.)*1e6
            if not isfinite(ppm) or abs(ppm)>10:
                continue
            counts['sodium_mass_match_ms2']+=1
            bpi=float(cv['MS:1000505'].get('value')) if 'MS:1000505' in cv else 0.
            charge=int(cv['MS:1000041'].get('value')) if 'MS:1000041' in cv else 0
            isolation=float(cv['MS:1000827'].get('value')) if 'MS:1000827' in cv else None
            if abs(charge)!=1 or bpi<1000:
                failures['charge_or_low_base_peak']+=1
                continue
            if 'MS:1000127' not in cv or 'MS:1000422' not in cv:
                failures['not_centroided_HCD']+=1
                continue
            if isolation is None or not isfinite(isolation) or abs(isolation-precursor)>.05:
                failures['isolation_target_mismatch']+=1
                continue
            notes=adc_notes(node)
            explicit=[text.replace(' ','').casefold() for text in notes if text.lstrip().startswith('[')]
            if explicit and '[m+na]+' not in explicit:
                failures['contradictory_explicit_adduct']+=1
                continue
            mz,intensity=values(node)
            useful=np.unique(mz[mz<precursor-1.5])
            if len(useful)<3:
                failures['fewer_than_three_useful_peaks']+=1
                continue
            energy=cv.get('MS:1000045')
            ce=energy.get('value') if energy is not None else None
            unit=energy.get('unitName') if energy is not None else None
            candidates.append(dict(native_id=node.get('id'),rt_minutes=scan_time(cv),ppm=ppm,
                                   isolation_target=isolation,charge_encoding=charge,original_ce=ce,
                                   original_ce_unit=unit,precursor_mz=precursor,vector_peaks=len(mz),
                                   below_precursor=len(useful),explicit_adduct_annotations=notes,
                                   base_peak_intensity=float(intensity.max()),ms2_mzs=mz.tolist(),
                                   ms2_normalized_intensities=(intensity/intensity.max()).tolist()))
        finally:
            node.clear()
    apex=max(chromatogram,key=lambda pair:(pair[1],-abs(pair[0]-anchor))) if chromatogram else None
    kept=[]
    for scan in candidates:
        rt=scan['rt_minutes']
        if apex is None or apex[1]<=0:
            failures['no_positive_sodium_xic']+=1
        elif abs(apex[0]-anchor)>.08:
            failures['sodium_apex_off_published_rt']+=1
        elif abs(rt-apex[0])>.12 or abs(rt-anchor)>.12:
            failures['ms2_off_chromatography']+=1
        else:
            kept.append(scan)
    counts['ms2_passing_ion_fragment_qa']=len(candidates)
    counts['ms2_passing_all_qa']=len(kept)
    status=('usable' if kept else 'no_sodium_mass_matched_ms2' if not counts['sodium_mass_match_ms2'] else
            'all_mass_matches_failed_ion_or_fragment_qa' if not candidates else 'all_quality_matches_off_chromatography')
    return dict(theoretical_sodium_mz=target,positive_ms1_in_rt_window=len(chromatogram),
                positive_ms1_with_sodium_signal=sum(v>0 for _,v in chromatogram),sodium_xic_apex=apex,
                counts=counts,rejected=failures,status=status,scans=kept)


def controls():
    known={r['sample_id']:r for r in read(EXP29/'selection_freeze.json')['records']}
    prior={r['sample_id']:r for r in read(SOURCE/'mfsa_selected_ms2.json')}
    out={}
    for path in sorted(LOCAL_CONTROLS.glob('DA*.mzML')):
        sid=path.stem
        r=known[sid]
        result=scan_mzml(path,dict(neutral_mass=r['neutral_mass'],published_rt_minutes=r['retention_minutes']))
        if result['counts'].get('sodium_mass_match_ms2',0)!=prior[sid]['adducts']['[M+Na]+']['matching_scans']:
            raise ValueError(f'Local control sodium precursor count differs for {sid}')
        out[sid]=dict(original_sha256=digest(path),**result)
    write(HERE/'local_controls.json',out)
    print('Local control vouchers',len(out),'sodium windows',sum(len(r['scans']) for r in out.values()),flush=True)


def any_cached(row):
    path=RECEIPTS/f"{row['sample_id']}.json"
    if not path.is_file():
        return None
    result=read(path)
    if (result['original_sha256']!=row['original_sha256'] or result['protocol_sha256']!=digest(PROTOCOL) or
            result['plan_sha256']!=digest(PLAN) or result['code_sha256']!=digest(Path(__file__))):
        raise ValueError(f"Stale sodium receipt for {row['sample_id']}")
    return result


def acquire(row,index,tails):
    cached=any_cached(row)
    if cached is not None:
        return cached
    sid=row['sample_id']
    remote,member=index[sid]
    local=LOCAL_CONTROLS/f'{sid}.mzML'
    for attempt in range(3):
        try:
            with TemporaryDirectory(dir=HERE) as staging:
                path=local if local.is_file() else Path(staging)/'voucher.mzML'
                if path!=local:
                    with PublicZipRange(remote,tails[remote['id']]) as stream, ZipFile(stream) as archive:
                        info=archive.getinfo(member['name'])
                        if f'{info.CRC:08x}'!=row['original_crc32'] or info.compress_size!=row['compressed_bytes']:
                            raise ValueError(f'Frozen ZIP member differs for {sid}')
                        path.write_bytes(archive.read(info))
                if digest(path)!=row['original_sha256']:
                    raise ValueError(f'Frozen mzML SHA-256 differs for {sid}')
                result=scan_mzml(path,row)
            result.update(**row,protocol_sha256=digest(PROTOCOL),plan_sha256=digest(PLAN),
                          code_sha256=digest(Path(__file__)),from_existing_local_mzml=path==local)
            write(RECEIPTS/f'{sid}.json',result)
            print(sid,result['status'],result['counts'].get('sodium_mass_match_ms2',0),len(result['scans']),flush=True)
            return result
        except (OSError,BadZipFile):
            if attempt==2:
                raise
            sleep(attempt+1)


def batch(workers,limit):
    cases=plan()['records']
    index=source_index()
    missing=[r for r in cases.values() if any_cached(r) is None]
    missing.sort(key=lambda r:(not r['selected_voucher'],not (LOCAL_CONTROLS/f"{r['sample_id']}.mzML").exists(),r['sample_id']))
    print('Remaining',len(missing),'vouchers',flush=True)
    requested=missing if limit is None else missing[:limit]
    archives={index[r['sample_id']][0]['id']:index[r['sample_id']][0] for r in requested}
    tails={}
    for key,remote in archives.items():
        length=remote['size']
        tails[key]=range_bytes(remote['links']['self'],length,length-128*1024,length-1)
    failed={}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs={pool.submit(acquire,r,index,tails):r['sample_id'] for r in requested}
        for result in as_completed(jobs):
            try:
                result.result()
            except (OSError,BadZipFile,ValueError,KeyError) as error:
                sid=jobs[result]
                message=str(error).split(' for url:')[0][:260]
                failed[sid]=f'{type(error).__name__}: {message}'
                print(sid,failed[sid],flush=True)
    print('Failures',failed,flush=True)


def finish():
    cases=plan()['records']
    verified={sid:obj for sid,row in cases.items() if (obj:=any_cached(row)) is not None}
    counts={}
    for mode,rows in [('selected',[r for r in verified.values() if r['selected_voucher']]),('including_alternates',list(verified.values()))]:
        totals=Counter()
        for row in rows:
            totals.update(row['counts'])
        counts[mode]=dict(vouchers_verified=len(rows),query_ids_verified=len({r['molecule_id'] for r in rows}),
                          positive_sodium_xic_vouchers=sum(r['positive_ms1_with_sodium_signal']>0 for r in rows),
                          mass_matching_vouchers=sum(r['counts'].get('sodium_mass_match_ms2',0)>0 for r in rows),
                          usable_query_ids=len({r['molecule_id'] for r in rows if r['scans']}),totals=totals,
                          abstention=Counter(r['status'] for r in rows))
    windows=[dict(molecule_id=r['molecule_id'],source_sample_id=r['sample_id'],selected_voucher=r['selected_voucher'],
                  adduct='[M+Na]+',ionization_mode='positive',spectrum_id=f"{r['molecule_id']}_{r['sample_id']}_Na_{i:03d}",**s)
             for r in verified.values() for i,s in enumerate(r['scans'],1)]
    if len(verified)!=len(cases):
        raise ValueError(f'Incomplete frozen-voucher audit: {sorted(set(cases)-verified.keys())}')
    window_file=HERE/'sodium_windows.json'
    write(window_file,windows)
    write(HERE/'census.json',dict(plan_sha256=digest(PLAN),sodium_windows_sha256=digest(window_file),
          voucher_sha256={sid:digest(RECEIPTS/f'{sid}.json') for sid in verified},scopes=counts,
          expected_vouchers=len(cases),missing=[],discriminant_score_measured=False))
    print(counts,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('plan','controls','acquire','finish'))
    cli.add_argument('--workers',type=int,default=6)
    cli.add_argument('--limit',type=int)
    a=cli.parse_args()
    {'plan':plan,'controls':controls,'acquire':lambda:batch(a.workers,a.limit),'finish':finish}[a.stage]()
