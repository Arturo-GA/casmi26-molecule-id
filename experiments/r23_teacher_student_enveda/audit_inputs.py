"""Independent custodian validation. Aggregate output only; no revealed answers."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
from survey import HERE,ROOT,read,sha,walk
from prepare import RAW,digest,save
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
def main():
    p=read(HERE/'preparation_audit.json');assert sha(HERE/'PROTOCOL.txt')==p['protocol_sha256'];assert sha(HERE/'sealed/answer_key.json')==p['answer_commitment']
    # Only this custodian script opens labels for exclusion/roundtrip checks, never reports them.
    ans=read(HERE/'sealed/answer_key.json');old=set();sc=set()
    for rel,d in p['exclusion_pins'].items():
        assert sha(ROOT/rel)==d;walk(read(ROOT/rel),old,sc)
    keys={r['key'] for r in ans.values()};assert len(keys)==100 and not keys&old
    mask=read(HERE/'upload/reference_mask.json');assert set(mask['metric_key_sha256'])=={digest(k) for k in keys}
    lookup=pq.read_table(HERE/'upload/official_metric_lookup.parquet',use_threads=False).to_pylist();matched={r['metric_key'] for r in lookup if digest(r['metric_key']) in set(mask['metric_key_sha256'])};assert matched==keys
    query=pq.read_table(HERE/'upload/queries.parquet',use_threads=False);assert set(query.column_names)==set(RAW+['molecule_id','spectrum_id']);qr={r['spectrum_id']:r for r in query.to_pylist()}
    wanted=sorted(row for a in ans.values() for row in a['rows']);byrow={row:f'{mid}_V{j}' for mid,a in ans.items() for j,row in enumerate(a['rows'],1)};wanted=np.array(wanted);offset=0;checked=0
    for b in pq.ParquetFile(ROOT/'data/train.parquet').iter_batches(batch_size=8192,columns=RAW,use_threads=False):
        lo,hi=np.searchsorted(wanted,[offset,offset+len(b)])
        if hi>lo:
            for row,r in zip(wanted[lo:hi],b.take(pa.array(wanted[lo:hi]-offset)).to_pylist()):
                actual={k:qr[byrow[int(row)]][k] for k in RAW}
                assert str(actual)==str(r), 'Raw query mismatch';checked+=1
        offset+=len(b)
    assert checked==len(qr)==363
    assert read(HERE/'checks/reference_contracts/contract_audit.json')['status']=='PASS'
    assert read(HERE/'checks/patch_compilation/check.json')['status']=='PASS'
    manifest=read(HERE/'upload/launch_manifest.json')
    for name,d in manifest['files'].items():assert sha(HERE/'upload'/name)==d
    assert not any('answer' in x or 'label' in x for x in manifest['files'])
    meta=read(HERE/'kernel-metadata.json');assert meta['is_private'] and not meta['enable_internet'] and meta['enable_gpu']
    report=dict(status='PASS_INPUT_RELEASE_GATE',queries=100,raw_rows_checked=checked,raw_fields_checked=len(RAW)*checked,exclusion_files_checked=len(p['exclusion_pins']),all100_new_to_own_history=True,answer_hash_verified=True,mask_identity_coverage=100,no_answers_uploaded=True,pretraining_exposure_disclosed=True,input_manifest_sha256=sha(HERE/'upload/launch_manifest.json'),kernel_sha256=sha(HERE/'kernel.py'))
    save(HERE/'input_audit.json',report);print(report)
if __name__=='__main__':main()
