"""Freeze FIT-only source/target rows using metadata hashes, without peaks."""
import bisect
import collections
import hashlib
import json
import math
from pathlib import Path
import sys
import time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DATA=HERE/'data';OUT=DATA/'ib02';OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as limits
from metadata_census import COLS,UNKNOWN,clean,ce_info
def hashed(*values):return hashlib.sha256('|'.join(map(str,values)).encode()).hexdigest()
def main():
    start=time.process_time();wall=time.monotonic();resources=limits.resource_limits()
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    def guard():limits.memory();assert time.process_time()-start<600
    assert not (HERE/'IB02_SELECTION_FREEZE.json').exists(),'Preserve selection'
    aliases=pq.read_table(DATA/'selected_identity_aliases.parquet',use_threads=False).to_pylist()
    pairs=pq.read_table(DATA/'canonical_pair_metadata.parquet',use_threads=False).to_pylist()
    fit={r['metric_key14'] for r in pairs if r['prospective_split']=='fit'}
    hold={r['metric_key14'] for r in pairs if r['prospective_split']=='heldout'};assert not fit&hold
    eligible={r['metric_key14'] for r in pairs if r['prospective_split']=='fit' and r['strict_single_ev_both']}
    comparable={r['metric_key14'] for r in pairs if r['prospective_split']=='fit' and r['ce_within2']}
    assert len(eligible)==111 and len(comparable)==84
    smi_metric={r['source_smiles']:r['metric_key14'] for r in aliases};assert len(smi_metric)==2704
    pubfit={r['published_key14'] for r in aliases if r['metric_key14'] in fit};allowed=pa.array(sorted(pubfit))
    rows={};sources=collections.defaultdict(list);targets=collections.defaultdict(lambda:collections.defaultdict(list));position=0
    parquet=pq.ParquetFile(ROOT/'data/train.parquet')
    for batch in parquet.iter_batches(batch_size=32768,columns=COLS+['normalized_smiles'],use_threads=False):
        mask=pc.is_in(batch.column(batch.schema.get_field_index('inchikey14')),value_set=allowed)
        indices=np.flatnonzero(mask.to_numpy(zero_copy_only=False));selected=batch.filter(mask)
        for ix,r in zip(indices,selected.to_pylist()):
            key=smi_metric[r['normalized_smiles']];assert key in fit and key not in hold
            src=clean(r['ingest_lib']);inst=clean(r['instrument_type']);adduct=clean(r['adduct']);mode=clean(r['ionization_mode'])
            tims='tims' in inst.casefold();kind,sig,ce=ce_info(r['collision_energy_ev']);unit=clean(r['collision_energy_orig_units'])
            p=r['precursor_mz'];usable=p is not None and math.isfinite(p) and p>0 and r['num_peaks'] is not None and r['num_peaks']>0
            if not usable or inst.casefold() in UNKNOWN or adduct.casefold() in UNKNOWN or mode.casefold() in UNKNOWN:continue
            if kind!='single' or ''.join(unit.casefold().split())!='ev':continue
            if tims and key not in eligible:continue
            rid=position+int(ix);value=dict(row_id=rid,metric_key14=key,source=src,instrument=inst,
                adduct=adduct,polarity=mode,ce_ev=ce,precursor_mz=p,num_peaks=r['num_peaks'],tims=tims)
            rows[rid]=value;group=(key,adduct,mode)
            if tims:targets[group][(src,inst)].append(rid)
            else:sources[group].append(rid)
        position+=len(batch);guard()
    selected=[];unavailable=[];eligibility=[]
    for key in sorted(eligible):
        opportunities=[]
        for group,src_ids in sources.items():
            if group[0]!=key:continue
            for sid in src_ids:
                for target_class,tids in targets[group].items():
                    comp=[t for t in tids if abs(rows[sid]['ce_ev']-rows[t]['ce_ev'])<=2]
                    changed=[t for t in tids if abs(rows[sid]['ce_ev']-rows[t]['ce_ev'])>2]
                    if key in comparable and comp and changed:opportunities.append((hashed('IB02-pair-v1',key,sid,*target_class),sid,comp,changed,target_class))
                    if key not in comparable and changed:opportunities.append((hashed('IB02-pair-v1',key,sid,*target_class),sid,[],changed,target_class))
        if not opportunities:unavailable.append(dict(metric_key14=key,reason='No fixed same-source/class metadata opportunity'));continue
        _,sid,comp,changed,target_class=min(opportunities,key=lambda x:x[0])
        eligibility.append(dict(metric_key14=key,source_target_class_opportunities=len(opportunities),comparable_target_rows=len(comp),changed_target_rows=len(changed)))
        if comp:
            tid=min(comp,key=lambda t:hashed('IB02-target-v1',key,'comparable',sid,t))
            selected.append(dict(metric_key14=key,arm='comparable',source_row=sid,target_row=tid))
        tid=min(changed,key=lambda t:hashed('IB02-target-v1',key,'changed',sid,t))
        selected.append(dict(metric_key14=key,arm='matched_changed' if comp else 'changed_only',source_row=sid,target_row=tid))
    # Match incorrect sources on fixed acquisition metadata and precursor, not peaks.
    buckets=collections.defaultdict(list)
    for rid,r in rows.items():
        if not r['tims']:buckets[(r['source'],r['instrument'],r['adduct'],r['polarity'])].append((r['precursor_mz'],rid))
    for values in buckets.values():values.sort()
    wrong_by_source={};wrong_counts={}
    for sid in sorted({p['source_row'] for p in selected}):
        r=rows[sid];values=buckets[(r['source'],r['instrument'],r['adduct'],r['polarity'])];mass=r['precursor_mz'];tol=mass*20e-6
        a=bisect.bisect_left(values,(mass-tol,-1));b=bisect.bisect_right(values,(mass+tol,10**12))
        candidates=[rid for _,rid in values[a:b] if rows[rid]['metric_key14']!=r['metric_key14'] and abs(rows[rid]['ce_ev']-r['ce_ev'])<=2]
        wrong_counts[sid]=len(candidates);wrong_by_source[sid]=min(candidates,key=lambda rid:hashed('IB02-wrong-v1',r['metric_key14'],sid,rid)) if candidates else None
    for p in selected:
        sid=p['source_row'];p['wrong_source_row']=wrong_by_source[sid];p['eligible_wrong_source_rows']=wrong_counts[sid]
        assert rows[p['target_row']]['metric_key14']==p['metric_key14']==rows[sid]['metric_key14']
        if p['wrong_source_row'] is not None:assert rows[p['wrong_source_row']]['metric_key14']!=p['metric_key14']
    required={p[k] for p in selected for k in ['source_row','target_row','wrong_source_row'] if p[k] is not None}
    frozen=dict(pairs=selected,rows={str(r):rows[r] for r in sorted(required)},eligibility=eligibility,unavailable=unavailable)
    path=OUT/'selection.json';path.write_text(json.dumps(frozen,indent=2)+'\n',encoding='utf-8')
    summary=dict(status='metadata_selection_frozen',selected_pairs=len(selected),selected_rows=len(required),
        arms=dict(collections.Counter(p['arm'] for p in selected)),target_identities=len({p['metric_key14'] for p in selected}),
        wrong_controls_by_arm=dict(collections.Counter(p['arm'] for p in selected if p['wrong_source_row'] is not None)),
        unavailable_metadata_identities=len(unavailable),fit_only=True,heldout_peak_rows=0,spectral_arrays_read=False,
        selection_sha256=limits.digest(path),protocol_sha256=limits.digest(HERE/'IB02_PROTOCOL.txt'),script_sha256=limits.digest(Path(__file__)),
        cpu_seconds=time.process_time()-start,wall_seconds=time.monotonic()-wall,memory=limits.memory(),resources=resources)
    (HERE/'IB02_SELECTION_FREEZE.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8');print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
