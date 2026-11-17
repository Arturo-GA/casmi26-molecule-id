"""AC02 eligibility of twelve predetermined public records; no scoring."""
import census as C
from collections import defaultdict
import hashlib,json,time
from zipfile import ZipFile
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE=C.HERE
ZIP_REL='data/external/massbank202611_census/MassBank-data-2026.11.zip'
KEYS={'QXKHYNVANLEOEG','BGEBZHIAGXMEMV'}
SOURCES={'Fiocruz','Washington_State_Univ'}
def sha_object(x):return hashlib.sha256(json.dumps(x,separators=(',',':'),sort_keys=True).encode()).hexdigest()
def save(name,obj):
    p=HERE/name;assert not p.exists(),str(p)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');return p
def lines(text,prefix):return [x[len(prefix):].strip() for x in text.splitlines() if x.startswith(prefix)]
def one(text,prefix,required=True):
    x=lines(text,prefix)
    if required:assert len(x)==1,(prefix,x)
    return x[0] if x else None
def fingerprints(mz,intensity):
    ordered=sorted(zip(map(float,mz),map(float,intensity)))
    total=sum(x[1] for x in ordered);assert total>0
    normal=[(m,i/total) for m,i in ordered]
    out=dict(raw=sha_object(list(zip(mz,intensity))),sorted_raw=sha_object(ordered),normalized=sha_object(normal))
    for massdigits,intdigits in [(4,8),(2,6)]:
        buckets=defaultdict(float)
        for m,i in ordered:buckets[round(m,massdigits)]+=i/total
        out[f'rounded_{massdigits}_{intdigits}']=sha_object(sorted((m,round(i,intdigits)) for m,i in buckets.items()))
    return out
def main():
    affinity=C.windows_cpu_affinity();pa.set_cpu_count(1);pa.set_io_thread_count(1)
    ref=pq.read_table(C.path('experiments/acquisition_ceiling_20261116/data/reference_metadata.parquet')).to_pylist()
    selected=[r for r in ref if r['key'] in KEYS and r['corpus']=='massbank_harmonized' and
        r['source'] in SOURCES and r['instrument']=='LC-ESI-QTOF' and r['adduct']=='[M+H]+' and
        r['energy_eV'] in {10.,20.,40.}]
    assert len(selected)==12 and len({r['record_id'] for r in selected})==12
    ids={r['record_id'] for r in selected}
    cols=['spectrum_id','mzs','intensities','smiles','formula','adduct','ion_mode','collision_energy',
        'instrument_type','precursor_mz','license','authors','publication','copyright']
    originals={r['spectrum_id']:r for r in pq.read_table(C.path(C.MB_REL),columns=cols,
        filters=[('spectrum_id','in',sorted(ids))],use_threads=False).to_pylist()}
    assert set(originals)==ids
    evidence=[];records=[]
    with ZipFile(C.path(ZIP_REL)) as z:
        paths={i:next(n for n in z.namelist() if n.endswith('/'+i+'.txt')) for i in ids}
        assert len(set(paths.values()))==12
        for r in sorted(selected,key=lambda r:r['record_id']):
            C.guard();i=r['record_id'];old=originals[i];payload=z.read(paths[i]);text=payload.decode('utf-8')
            assert one(text,'ACCESSION: ')==i
            key=one(text,'CH$LINK: INCHIKEY ').split('-')[0]
            assert key==r['key']==C.metric_key(one(text,'CH$SMILES: '))==C.metric_key(old['smiles'])
            assert one(text,'CH$FORMULA: ')==old['formula']=='C12H8O4'
            ce=one(text,'AC$MASS_SPECTROMETRY: COLLISION_ENERGY ')
            assert C.energy_massbank(ce)==('single_eV',r['energy_eV'])
            assert one(text,'MS$FOCUSED_ION: PRECURSOR_TYPE ')==old['adduct']=='[M+H]+'
            assert one(text,'AC$MASS_SPECTROMETRY: ION_MODE ').upper()=='POSITIVE'
            license_text=one(text,'LICENSE: ')
            assert license_text==old['license'] and license_text in {'CC BY','CC BY-SA'}
            instrument=one(text,'AC$INSTRUMENT: ')
            assert one(text,'AC$INSTRUMENT_TYPE: ')==old['instrument_type']=='LC-ESI-QTOF'
            pp=text.split('PK$PEAK:',1)[1].splitlines()[1:]
            peaks=[list(map(float,line.split()[:2])) for line in pp if line.strip() and line.strip()!='//']
            mz=[p[0] for p in peaks];ii=[p[1] for p in peaks]
            assert mz==old['mzs'] and ii==old['intensities'],'Original/parquet peaks differ'
            assert len(mz)==int(one(text,'PK$NUM_PEAK: ')) and len(mz)>0
            assert all(np.isfinite(m) and np.isfinite(v) and m>0 and v>0 for m,v in peaks)
            focused=one(text,'MS$FOCUSED_ION: PRECURSOR_M/Z ',required=False)
            if focused is not None:assert float(focused)==old['precursor_mz']
            hashes=fingerprints(mz,ii)
            info=dict(record_id=i,key=key,source=r['source'],energy_eV=r['energy_eV'],
                license=license_text,authors=one(text,'AUTHORS: '),copyright=one(text,'COPYRIGHT: ',False),
                date=one(text,'DATE: '),instrument_model=instrument,instrument_type=old['instrument_type'],
                comments=lines(text,'COMMENT: '),publication=lines(text,'PUBLICATION: '),
                precursor_mz_observed=float(focused) if focused else None,
                source_member=paths[i],source_member_crc=z.getinfo(paths[i]).CRC,
                source_text_sha256=hashlib.sha256(payload).hexdigest(),
                source_url='https://github.com/MassBank/MassBank-data/blob/72980b3/'+paths[i].split('/',1)[1],
                peak_count=len(mz),peak_hashes=hashes,parquet_matches_source_exact=True)
            evidence.append(info);records.append(dict(record_id=i,key=key,source=r['source'],energy_eV=r['energy_eV'],mz=mz,intensity=ii))
    duplicates=[]
    for a in evidence:
        for b in evidence:
            if a['source']!='Fiocruz' or b['source']!='Washington_State_Univ':continue
            same=[k for k,v in a['peak_hashes'].items() if v==b['peak_hashes'][k]]
            if same:duplicates.append(dict(a=a['record_id'],b=b['record_id'],matching_hash_types=same))
    assert time.process_time()-C.CPU_START<120 and C.peak_working_set_bytes()<1024**3
    data=save('data/ac02_records.json',records)
    result=dict(status='ADMISSIBLE_DOCUMENTED_SOURCE_INSTRUMENT_TRANSFER' if not duplicates else 'STOP_POSSIBLE_COPIES',
        records=len(evidence),provenance=evidence,cross_institution_duplicates=duplicates,
        instrument_models={s:sorted({r['instrument_model'] for r in evidence if r['source']==s}) for s in SOURCES},
        expected_measured_precursor_missing=sum(r['precursor_mz_observed'] is None for r in evidence),
        experimental_independence_certified=False,
        rationale='Distinct institutions, instrument models, dates/authors; no exact or rounded spectrum copy. Raw runs not accessed; independence not absolute.',
        libraries_unchanged=True,queries_new=False,new_labels_accessed=False,
        pins=dict(protocol_sha256=C.digest(HERE/'AC02_PROTOCOL.txt'),code_sha256=C.digest(HERE/'audit12.py'),
            source_zip_bytes=C.path(ZIP_REL).stat().st_size,data_sha256=C.digest(data)),
        resources=dict(cpu_seconds=time.process_time()-C.CPU_START,wall_seconds=time.monotonic()-C.START,
            peak_working_set_bytes=C.peak_working_set_bytes(),affinity=affinity,gpu_hours=0,rental_usd=0))
    save('AC02_AUDIT.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='provenance'},ensure_ascii=False))
if __name__=='__main__':main()
