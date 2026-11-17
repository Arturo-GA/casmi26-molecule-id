"""Stream public train metadata, without spectra or SMILES, into bounded SQLite."""
from __future__ import annotations
import collections
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import sys
import time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DATA=HERE/'data';DATA.mkdir(exist_ok=True)
TRAIN=ROOT/'data/train.parquet'
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as limits
UNKNOWN={'','unknown','nan','none','n/a','not specified','other'}
COLS=['ingest_lib','inchikey14','instrument_type','ionization_mode','adduct',
      'collision_energy_ev','collision_energy_orig_units','precursor_mz','num_peaks']

def clean(v):return '' if v is None else str(v).strip()
def ce_info(v):
    if v is None or not len(v):return 'missing','',None
    try:a=sorted(set(float(x) for x in v))
    except (TypeError,ValueError):return 'invalid','',None
    if not all(math.isfinite(x) and x>0 for x in a):return 'invalid','',None
    return ('single' if len(a)==1 else 'multi'),json.dumps(a,separators=(',',':')),a[0] if len(a)==1 else None

def main():
    cpu=time.process_time();wall=time.monotonic();resources=limits.resource_limits()
    import pyarrow as pa
    import pyarrow.parquet as pq
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    def guard():
        limits.memory();assert time.process_time()-cpu<900,'900s cumulative phase1 CPU ceiling'
    assert not (DATA/'metadata.sqlite').exists(),'Preserve census attempt'
    con=sqlite3.connect(DATA/'metadata.sqlite');con.execute('PRAGMA temp_store=FILE');con.execute('PRAGMA cache_size=-32768')
    con.execute('CREATE TABLE metadata(k TEXT,src TEXT,inst TEXT,mode TEXT,adduct TEXT,unit TEXT,ce_kind TEXT,ce_sig TEXT,tims INTEGER,known INTEGER,usable INTEGER,ce REAL,n INTEGER,minprec REAL,maxprec REAL,PRIMARY KEY(k,src,inst,mode,adduct,unit,ce_kind,ce_sig,tims,known,usable))')
    insert='INSERT INTO metadata VALUES('+','.join('?'*15)+') ON CONFLICT(k,src,inst,mode,adduct,unit,ce_kind,ce_sig,tims,known,usable) DO UPDATE SET n=n+excluded.n,minprec=min(minprec,excluded.minprec),maxprec=max(maxprec,excluded.maxprec)'
    f=pq.ParquetFile(TRAIN);h=hashlib.sha256()
    with TRAIN.open('rb') as stream:h.update(stream.read(4<<20));stream.seek(-(4<<20),2);h.update(stream.read(4<<20))
    source=dict(path=str(TRAIN.relative_to(ROOT)),bytes=TRAIN.stat().st_size,mtime_ns=TRAIN.stat().st_mtime_ns,
      rows=f.metadata.num_rows,row_groups=f.metadata.num_row_groups,sha256_head_tail_4MiB=h.hexdigest(),
      hash_is_full=False,columns=COLS,protocol_sha256=limits.digest(HERE/'PROTOCOL.txt'),script_sha256=limits.digest(Path(__file__)))
    (HERE/'SOURCE.json').write_text(json.dumps(source,indent=2)+'\n',encoding='utf-8')
    counts=collections.Counter();cross=collections.Counter();units=collections.Counter();adducts=collections.Counter();rows=0
    for batch in f.iter_batches(batch_size=32768,columns=COLS,use_threads=False):
        group={}
        for r in batch.to_pylist():
            rows+=1;src=clean(r['ingest_lib']);inst=clean(r['instrument_type']);mode=clean(r['ionization_mode']);adduct=clean(r['adduct'])
            tims=int('tims' in inst.casefold());known=int(inst.casefold() not in UNKNOWN)
            unit=clean(r['collision_energy_orig_units']);cross[(src,inst,tims)]+=1;units[(src,inst,unit)]+=1;adducts[(adduct,mode)]+=1
            key=r['inchikey14'];counts['all_rows']+=1
            if not isinstance(key,str) or re.fullmatch('[A-Z]{14}',key) is None:counts['invalid_published_key_rows']+=1;continue
            kind,sig,ce=ce_info(r['collision_energy_ev']);counts['ce_'+kind]+=1
            prec=r['precursor_mz'];validprec=prec is not None and math.isfinite(prec) and prec>0
            usable=int(validprec and r['num_peaks'] is not None and r['num_peaks']>0)
            g=(key,src,inst,mode,adduct,unit,kind,sig,tims,known,usable)
            p=float(prec) if validprec else -1.
            if g not in group:group[g]=[ce,1,p,p]
            else:group[g][1]+=1;group[g][2]=min(group[g][2],p);group[g][3]=max(group[g][3],p)
        con.executemany(insert,[(*k,*v) for k,v in group.items()]);con.commit();guard()
    assert rows==f.metadata.num_rows
    con.execute('CREATE INDEX metadata_identity ON metadata(k,adduct,mode)');con.commit()
    tims_keys={r[0] for r in con.execute('SELECT DISTINCT k FROM metadata WHERE tims=1')}
    non_keys={r[0] for r in con.execute('SELECT DISTINCT k FROM metadata WHERE tims=0')}
    known_non={r[0] for r in con.execute('SELECT DISTINCT k FROM metadata WHERE tims=0 AND known=1')}
    overlap=tims_keys&non_keys;known_overlap=tims_keys&known_non
    con.execute('CREATE TABLE shared_keys(k TEXT PRIMARY KEY)');con.executemany('INSERT INTO shared_keys VALUES(?)',[(k,) for k in sorted(overlap)]);con.commit()
    pair_adduct=con.execute('SELECT COUNT(*) FROM (SELECT k,adduct FROM metadata GROUP BY k,adduct HAVING MIN(tims)=0 AND MAX(tims)=1)').fetchone()[0]
    pairs=list(con.execute('SELECT m.k,m.adduct,m.mode,m.tims,m.known,m.usable,m.unit,m.ce_kind,m.ce_sig,m.ce,m.n,m.src,m.inst,m.minprec,m.maxprec FROM metadata m JOIN shared_keys s ON s.k=m.k'))
    groups=collections.defaultdict(list)
    for r in pairs:groups[r[:3]].append(r[3:])
    out=[]
    for (key,adduct,mode),rr in groups.items():
        all_t=sum(r[7] for r in rr if r[0]);all_n=sum(r[7] for r in rr if not r[0])
        if not all_t or not all_n:continue
        valid=[r for r in rr if r[1] and r[2] and adduct.casefold() not in UNKNOWN and mode.casefold() not in UNKNOWN]
        nt=sum(r[7] for r in valid if r[0]);nn=sum(r[7] for r in valid if not r[0])
        tt=collections.Counter();oo=collections.Counter();mt=set();mo=set();other_unit_t=other_unit_n=0
        for r in valid:
            tims,known,usable,unit,kind,sig,ce,n,src,inst,minp,maxp=r
            explicit=''.join(unit.casefold().split())=='ev'
            if kind=='single' and explicit:(tt if tims else oo)[ce]+=n
            if kind=='multi' and explicit:(mt if tims else mo).add(sig)
            if kind=='single' and not explicit:
                if tims:other_unit_t+=n
                else:other_unit_n+=n
        gaps=[abs(a-b) for a in tt for b in oo]
        gap=min(gaps) if gaps else None
        scalar_pairs={str(delta):sum(na*nb for a,na in tt.items() for b,nb in oo.items() if abs(a-b)<=delta) for delta in (0,2,5)}
        out.append(dict(published_key14=key,adduct=adduct,polarity=mode,tims_rows=all_t,non_tims_rows=all_n,
          known_usable_tims_rows=nt,known_usable_non_tims_rows=nn,known_usable_both=bool(nt and nn),
          strict_scalar_tims_rows=sum(tt.values()),strict_scalar_non_tims_rows=sum(oo.values()),
          min_strict_scalar_gap_ev=gap,exact_ce_pair=gap==0 if gap is not None else False,
          ce_within2=gap<=2 if gap is not None else False,ce_within5=gap<=5 if gap is not None else False,
          exact_multi_vector_pair=bool(mt&mo),strict_scalar_spectrum_pairs_exact=scalar_pairs['0'],
          strict_scalar_spectrum_pairs_within2=scalar_pairs['2'],strict_scalar_spectrum_pairs_within5=scalar_pairs['5'],
          provided_ev_without_explicit_ev_unit_tims=other_unit_t,provided_ev_without_explicit_ev_unit_non_tims=other_unit_n,
          sources_tims=sorted({r[8] for r in rr if r[0]}),sources_non_tims=sorted({r[8] for r in rr if not r[0]}),
          instruments_non_tims=sorted({r[9] for r in rr if not r[0]})))
    pq.write_table(pa.Table.from_pylist(out),DATA/'published_pair_metadata.parquet',compression='zstd')
    (DATA/'shared_published_keys.json').write_text(json.dumps(sorted(overlap))+'\n',encoding='utf-8')
    def countflag(flag):
        selected=[r for r in out if r[flag]]
        return dict(identity_adduct_polarity_groups=len(selected),published_identities=len({r['published_key14'] for r in selected}))
    result=dict(status='complete_published_metadata',source=source,rows=rows,counts=dict(counts),
      conditions=con.execute('SELECT COUNT(*) FROM metadata').fetchone()[0],
      tims_published_identities=len(tims_keys),non_tims_published_identities=len(non_keys),
      shared_published_identities=len(overlap),shared_named_instrument_published_identities=len(known_overlap),
      shared_identity_adduct_groups=pair_adduct,shared_identity_adduct_polarity_groups=len(out),
      known_usable=countflag('known_usable_both'),strict_ce_exact=countflag('exact_ce_pair'),
      strict_ce_within2=countflag('ce_within2'),strict_ce_within5=countflag('ce_within5'),
      exact_multi_energy_vector=countflag('exact_multi_vector_pair'),
      historical_counts=dict(reported_identities=2538,reported_identity_adducts=3517,
          identity_count_reproduced=len(overlap)==2538,identity_adduct_count_reproduced=pair_adduct==3517),
      source_instrument_rows=[dict(source=a,instrument=b,tims_group=bool(c),rows=n) for (a,b,c),n in sorted(cross.items())],
      source_instrument_ce_units=[dict(source=a,instrument=b,unit=c,rows=n) for (a,b,c),n in sorted(units.items())],
      adduct_polarity_rows=[dict(adduct=a,polarity=b,rows=n) for (a,b),n in sorted(adducts.items())],
      shared_keyset_sha256=hashlib.sha256('\n'.join(sorted(overlap)).encode()).hexdigest(),
      cpu_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall,resources=resources,memory=limits.memory(),
      smiles_read=False,spectral_arrays_read=False,model_scored=False,independent_validation=False)
    (HERE/'metadata_summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');con.close();guard()
    print(json.dumps({k:result[k] for k in ['status','rows','conditions','shared_published_identities','shared_identity_adduct_groups','shared_identity_adduct_polarity_groups','known_usable','strict_ce_exact','strict_ce_within2','strict_ce_within5','exact_multi_energy_vector','historical_counts','cpu_seconds','wall_seconds','memory']}),flush=True)
if __name__=='__main__':main()
