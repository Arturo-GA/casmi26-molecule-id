"""Retrieve only frozen FIT rows and freeze duplicate/quality exclusions."""
import collections
import hashlib
import json
from pathlib import Path
import sys
import time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=HERE/'data/ib02'
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as limits

def main():
    cpu=time.process_time();wall=time.monotonic();resources=limits.resource_limits()
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    selection_freeze=json.loads((HERE/'IB02_SELECTION_FREEZE.json').read_text());prior=selection_freeze['cpu_seconds']
    assert limits.digest(OUT/'selection.json')==selection_freeze['selection_sha256']
    selection=json.loads((OUT/'selection.json').read_text());required={int(k) for k in selection['rows']}
    assert not (HERE/'IB02_AUDIT_FREEZE.json').exists(),'Preserve audit'
    array_dir=OUT/'arrays';array_dir.mkdir(exist_ok=True)
    def guard():limits.memory();assert prior+time.process_time()-cpu<600
    def digest_arrays(a,b):
        h=hashlib.sha256();h.update(np.asarray([len(a),len(b)],dtype='<i8').tobytes())
        h.update(np.asarray(a,dtype='<f8').tobytes());h.update(np.asarray(b,dtype='<f8').tobytes());return h.hexdigest()
    f=pq.ParquetFile(ROOT/'data/train.parquet');start=0;audits={}
    for gi in range(f.num_row_groups):
        end=start+f.metadata.row_group(gi).num_rows;wanted=sorted(r for r in required if start<=r<end)
        if not wanted:start=end;continue
        position=start
        for batch in f.iter_batches(batch_size=1024,row_groups=[gi],columns=['ms2_mzs','ms2_normalized_intensities','precursor_mz'],use_threads=False):
            ids=[r for r in wanted if position<=r<position+len(batch)]
            if ids:
                selected=batch.take(pa.array([r-position for r in ids],type=pa.int32()))
                for rid,r in zip(ids,selected.to_pylist()):
                    mz=np.asarray(r['ms2_mzs'],dtype=float);intensity=np.asarray(r['ms2_normalized_intensities'],dtype=float)
                    base=dict(row_id=rid,raw_mass_count=len(mz),raw_intensity_count=len(intensity),precursor_mz=r['precursor_mz'])
                    if len(mz)!=len(intensity):audits[str(rid)]=dict(**base,status='invalid_length');continue
                    raw_hash=digest_arrays(mz,intensity)
                    good=np.isfinite(mz)&np.isfinite(intensity)&(mz>0)&(intensity>0)
                    mm,ii=mz[good],intensity[good];order=np.lexsort((ii,mm));mm,ii=mm[order],ii[order]
                    sorted_hash=digest_arrays(mm,ii)
                    unique,inverse=np.unique(mm,return_inverse=True);sums=np.zeros(len(unique));np.add.at(sums,inverse,ii)
                    total=float(sums.sum())
                    if not len(unique) or not np.isfinite(total) or total<=0:audits[str(rid)]=dict(**base,status='no_valid_positive_spectrum',raw_hash=raw_hash);continue
                    norm=sums/total
                    hashes=dict(raw=raw_hash,sorted=sorted_hash,normalized=digest_arrays(unique,norm),
                        rounded4_8=digest_arrays(np.round(unique,4),np.round(norm,8)),rounded2_6=digest_arrays(np.round(unique,2),np.round(norm,6)))
                    path=array_dir/f'row_{rid}.npz';np.savez_compressed(path,mz=unique,intensity=sums)
                    audits[str(rid)]=dict(**base,status='valid',hashes=hashes,discarded_peaks=int((~good).sum()),
                        valid_original_peaks=len(mm),unique_mass_peaks=len(unique),exact_duplicate_masses=len(mm)-len(unique),array_sha256=limits.digest(path))
            position+=len(batch);guard()
        print(json.dumps(dict(stage='frozen_fit_arrays',row_group=gi,collected=len(audits))),flush=True);start=end
    assert set(map(int,audits))==required
    pair_audit=[]
    for pi,p in enumerate(selection['pairs']):
        for kind,field in [('correct','source_row'),('wrong','wrong_source_row')]:
            sid=p[field];tid=p['target_row'];reasons=[];equal=[]
            if sid is None:reasons.append('incorrect_reference_unavailable')
            else:
                a,b=audits[str(sid)],audits[str(tid)]
                if a['status']!='valid' or b['status']!='valid':reasons.append('invalid_source_or_target')
                else:
                    equal=[name for name,value in a['hashes'].items() if value==b['hashes'][name]]
                    if equal:reasons.append('possible_source_target_copy')
            pair_audit.append(dict(pair_index=pi,arm=p['arm'],kind=kind,source_row=sid,target_row=tid,
                included=not reasons,exclusion_reasons=reasons,equal_hash_types=equal))
    duplicates={}
    for name in ['raw','sorted','normalized','rounded4_8','rounded2_6']:
        groups=collections.defaultdict(list)
        for rid,a in audits.items():
            if a['status']=='valid':groups[a['hashes'][name]].append(int(rid))
        duplicates[name]=[v for v in groups.values() if len(v)>1]
    record=dict(rows=audits,pairs=pair_audit,duplicate_groups=duplicates)
    path=OUT/'audit.json';path.write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    summary=dict(status='quality_duplicate_audit_frozen',selected_rows=len(required),valid_rows=sum(a['status']=='valid' for a in audits.values()),
        included_by_arm_kind=dict(collections.Counter(p['arm']+'|'+p['kind'] for p in pair_audit if p['included'])),
        excluded_by_reason=dict(collections.Counter(reason for p in pair_audit for reason in p['exclusion_reasons'])),
        duplicate_groups_by_hash={k:len(v) for k,v in duplicates.items()},array_sha256_manifest={k:v.get('array_sha256') for k,v in audits.items()},
        audit_sha256=limits.digest(path),selection_sha256=limits.digest(OUT/'selection.json'),protocol_sha256=limits.digest(HERE/'IB02_PROTOCOL.txt'),
        script_sha256=limits.digest(Path(__file__)),scores_computed=False,fit_only=True,heldout_rows_materialized=0,
        cpu_seconds=time.process_time()-cpu,cumulative_cpu_seconds=prior+time.process_time()-cpu,
        wall_seconds=time.monotonic()-wall,memory=limits.memory(),resources=resources)
    (HERE/'IB02_AUDIT_FREEZE.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['array_sha256_manifest','resources']}),flush=True)
if __name__=='__main__':main()
