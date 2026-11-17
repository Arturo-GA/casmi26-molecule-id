"""CH01 provenance headers only; stop parsing before every PK field."""
import inventory as I
from zipfile import ZipFile
import hashlib,json,time

def values(text,prefix):return [s[len(prefix):].strip() for s in text.splitlines() if s.startswith(prefix)]
def main():
    affinity=I.windows_cpu_affinity()
    original=json.loads((I.HERE/'data/source_identity_names.json').read_text(encoding='utf-8'))
    ids={r['spectrum_id'] for r in original}
    zpath=I.ROOT/'data/external/massbank202611_census/MassBank-data-2026.11.zip'
    out=[]
    with ZipFile(zpath) as z:
        paths={i:next(n for n in z.namelist() if n.endswith('/'+i+'.txt')) for i in ids}
        for r in sorted(original,key=lambda x:x['spectrum_id']):
            I.guard();i=r['spectrum_id'];data=z.read(paths[i]);text=data.decode('utf-8')
            lines=[]
            for line in text.splitlines():
                if line.startswith('PK$'):break
                lines.append(line)
            header='\n'.join(lines)
            assert values(header,'ACCESSION: ')==[i]
            assert values(header,'LICENSE: ')==[r['license']]
            assert values(header,'CH$LINK: INCHIKEY ')==[r['inchikey']]
            out.append(dict(record_id=i,license=r['license'],authors=values(header,'AUTHORS: '),
                names=values(header,'CH$NAME: '),date=values(header,'DATE: '),
                instrument=values(header,'AC$INSTRUMENT: '),instrument_type=values(header,'AC$INSTRUMENT_TYPE: '),
                collision_energy=values(header,'AC$MASS_SPECTROMETRY: COLLISION_ENERGY '),
                ion_mode=values(header,'AC$MASS_SPECTROMETRY: ION_MODE '),
                precursor_type=values(header,'MS$FOCUSED_ION: PRECURSOR_TYPE '),
                precursor_mz=values(header,'MS$FOCUSED_ION: PRECURSOR_M/Z '),
                comments=values(header,'COMMENT: '),publication=values(header,'PUBLICATION: '),
                source_member=paths[i],source_text_sha256=hashlib.sha256(data).hexdigest(),
                source_header_sha256=hashlib.sha256(header.encode()).hexdigest(),
                source_url='https://github.com/MassBank/MassBank-data/blob/72980b3/'+paths[i].split('/',1)[1]))
    p=I.save('data/header_records.json',out)
    result=dict(status='HEADER_AUDIT_COMPLETE_NO_PEAKS_PARSED',records=len(out),
        institutions={i.split('-')[1]:dict(instrument_models=sorted({v for r in out if r['record_id'].split('-')[1]==i.split('-')[1] for v in r['instrument']}),
            licenses=sorted({r['license'] for r in out if r['record_id'].split('-')[1]==i.split('-')[1]})) for i in sorted(ids)},
        peak_arrays_parsed=False,cross_source_duplicates_audited=False,
        reason_no_spectral_duplicate_audit='No two primary institutional sources meet fixed acquisition-cell coverage; no candidate contrast to audit.',
        pin=dict(code_sha256=I.sha(I.HERE/'headers.py'),headers_sha256=I.sha(p),zip_bytes=zpath.stat().st_size),
        resources=dict(cpu_seconds=time.process_time()-I.CPU,wall_seconds=time.monotonic()-I.START,
            peak_working_set_bytes=I.peak_working_set_bytes(),affinity=affinity,gpu_hours=0,rental_usd=0))
    I.guard();I.save('HEADER_AUDIT.json',result);print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
