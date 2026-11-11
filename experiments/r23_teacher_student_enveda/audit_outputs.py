"""Audit completed R23 without any answer-key access."""
from harness import *
def equivalent(a,b):
    if isinstance(a,list) or isinstance(b,list):return isinstance(a,list) and isinstance(b,list) and len(a)==len(b) and all(equivalent(x,y) for x,y in zip(a,b))
    if a is None or b is None:return (a is None or isinstance(a,float) and np.isnan(a)) and (b is None or isinstance(b,float) and np.isnan(b))
    if isinstance(a,float) and isinstance(b,float) and np.isnan(a) and np.isnan(b):return True
    return a==b
def main():
    out=HERE/'output';done=read(out/'pipeline_complete.json');assert done['status']=='BASELINE_AND_EVIDENCE_READY'
    audit=read(out/'r10_baseline_integrity.json');assert audit['status']=='PASS' and not audit['faults'] and audit['main_errors']==audit['placeholder_rows']==0
    assert audit['source_sha256']==sha(HERE/'upload/public_0479.ipynb');assert audit['baseline_sha256']==sha(out/'r23_baseline.csv')
    assert read(out/'payload_mount_audit.json')['manifest_sha256']==sha(HERE/'upload/launch_manifest.json')
    for name in ('main','engine2'):
        r=read(out/f'r23_reference_{name}.json');assert r['status']=='PASS' and r['identities_removed']==100 and r['remaining_forbidden']==0
    features=out/'teacher_features';fa=read(features/'feature_audit.json');assert fa['status']=='PASS' and not fa['labels_read'];verify_files(features,fa['hashes'])
    q=pq.read_table(HERE/'upload/queries.parquet',use_threads=False).to_pylist();effective={r['spectrum_id']:r for r in pq.read_table(out/'effective_query_spectra.parquet',use_threads=False).to_pylist()}
    assert len(q)==len(effective)==363
    for row in q:
        for k,v in row.items():assert equivalent(v,effective[row['spectrum_id']][k]),(row['spectrum_id'],k)
    with (out/'r23_baseline.csv').open(encoding='utf-8',newline='') as f:base={r['molecule_id']:r['smiles'].split(';') for r in csv.DictReader(f)}
    assert len(base)==100 and set(base)==set(read(HERE/'query_ids.json'))
    index=read(features/'bundle_index.json');keys=read(features/'candidate_keys.json');z=np.load(features/'bundle_features.npz');dups=0;normalized=0
    for qi,r in enumerate(index):
        ss=base[r['molecule_id']];assert ss==r['smiles'] and len(ss)==len(set(ss))==25
        kk=[]
        for s in ss:
            key=metric_key(s);assert key and key==keys[s];kk.append(key);normalized+=1
        dups+=len(kk)-len(set(kk))
        assert np.isfinite(z['features'][qi]).all() and np.isfinite(z['control'][qi]).all()
    assert normalized==2500 and len(index)==100
    pins=[out/n for n in ['pipeline_complete.json','r10_baseline_integrity.json','r23_baseline.csv','r23_reference_main.json','r23_reference_engine2.json','payload_mount_audit.json','neural_candidate_features.parquet','effective_query_spectra.parquet']]+list(features.glob('*.*'))+list((features/'inputs').glob('*.*'))
    result=dict(status='PASS_BLIND_OUTPUT_RELEASE_GATE',queries=100,spectra=363,candidate_keys_checked=2500,duplicate_metric_identities_in_rankings=dups,reference_rows_removed=655,reference_identities_removed=100,remaining_forbidden=0,source_and_payload_pins_verified=True,labels_opened=False,runtime_seconds=done['seconds'],hashes={str(p.relative_to(HERE)):sha(p) for p in pins})
    save(HERE/'output_audit.json',result);print(json.dumps({k:v for k,v in result.items() if k!='hashes'},indent=2))
if __name__=='__main__':main()
