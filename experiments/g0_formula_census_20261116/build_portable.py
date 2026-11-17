"""Repackage all prescribed original bytes, without decoding or chemistry."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import time
CPU0=time.process_time();WALL0=time.monotonic()
import hashlib,json,shutil
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import remote_reader as remote

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DATA=HERE/'data'
OUT=DATA/'kaggle_portable/dataset'
ROW_DTYPE=np.dtype([('source_row','<u4'),('formula_id','<u4'),('status','u1'),('dictionary_flag','u1'),('reason','u1'),
                    ('local_start','<u8'),('local_stop','<u8')])
DICT_DTYPE=np.dtype([('formula_id','<u4'),('record','V64'),('flag','u1')])
TARGET=HERE.parent/'g0_remaining_catalogues_20261116/data/target_membership_remaining_catalogues.parquet'
TARGET_SHA='b0c143cd87f863ccf6c8b83544b6f8188a21d0852d6b543181ef94680629a666'

def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def main():
    remote.limits.MEMORY_LIMIT=int(1.8*1024**3);controls=remote.limits.resource_limits()
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    receipt=load(DATA/'PHASE3B_DOWNLOAD.json')
    assert receipt['status']=='COMPLETE_SELECTED_SMILES_ONLY' and not receipt['smiles_decoded']
    body=DATA/'selected_smiles.bin';assert remote.sha_file(body)==receipt['observed_sha256']
    assert body.stat().st_size==27598766
    plan_path=DATA/'PHASE3B_PLAN.json';assert remote.sha_file(plan_path)==receipt['plan_sha256']
    plan=load(plan_path)
    ranges=DATA/'selected_smiles_ranges.npy'
    assert remote.sha_file(ranges)==plan['selected_smiles_ranges_sha256']=='75479ef64602849de514289296eb0e12f3d7fe514b09d828b1250f0a99995841'
    dictionary=DATA/'dictionary.bin';flags_path=DATA/'dictionary_flags.npy'
    assert remote.sha_file(dictionary)=='ef366bec28e143fc7914d7a26fce501c1dc02e28b10c3d007b54a3fb97a99b58'
    assert remote.sha_file(flags_path)=='44bd639caeee896b0516d22150dcfe9ee287d834ffd4569045af6175a7c3a55e'
    assert remote.sha_file(TARGET)==TARGET_SHA
    assert remote.sha_file(ROOT/'tools/metric_key.py')=='1e0382afba554c23d35771205ae1c35976617ceee32c9d2ab639e3013d883681'
    assert not OUT.exists(),'Preserve prior package';OUT.mkdir(parents=True)
    frozen={'before_text_extraction':True,'code_sha256':remote.sha_file(__file__),
            'protocol_sha256':remote.sha_file(HERE/'PORTABLE_PROTOCOL.txt'),
            'body_sha256':receipt['observed_sha256'],'receipt_sha256':remote.sha_file(DATA/'PHASE3B_DOWNLOAD.json'),
            'plan_sha256':receipt['plan_sha256'],'ranges_sha256':remote.sha_file(ranges),
            'dictionary_sha256':remote.sha_file(dictionary),'flags_sha256':remote.sha_file(flags_path),
            'target_source_sha256':TARGET_SHA}
    remote.write_json(DATA/'kaggle_portable/PACK_FREEZE.json',frozen)
    rows=np.load(ranges,mmap_mode='r',allow_pickle=False);assert rows.shape==(257924,)
    assert (rows['source_row'][1:]>rows['source_row'][:-1]).all()
    starts=np.array([r['start'] for r in plan['intervals']],dtype=np.int64)
    stops=np.array([r['stop'] for r in plan['intervals']],dtype=np.int64)
    destinations=np.array([r['destination_start'] for r in plan['intervals']],dtype=np.int64)
    positions=rows['smiles_start'].astype(np.int64)+128;endpoints=rows['smiles_stop'].astype(np.int64)+128
    which=np.searchsorted(starts,positions,side='right')-1
    assert (which>=0).all() and (endpoints<=stops[which]).all()
    local=destinations[which]+positions-starts[which];lengths=endpoints-positions
    assert (lengths>0).all() and int(lengths.sum())==12972198
    blob=np.memmap(body,dtype='u1',mode='r',shape=(27598766,))
    outrows=np.empty(len(rows),dtype=ROW_DTYPE)
    for field in ROW_DTYPE.names[:5]:outrows[field]=rows[field]
    cursor=0
    with (OUT/'selected_texts.bin').open('xb') as target:
        for i in range(len(rows)):
            raw=bytes(blob[int(local[i]):int(local[i]+lengths[i])])
            assert len(raw)==lengths[i]
            target.write(raw);outrows[i]['local_start']=cursor;cursor+=len(raw);outrows[i]['local_stop']=cursor
    assert cursor==12972198
    np.save(OUT/'selected_rows.npy',outrows,allow_pickle=False)
    # Verify packed bytes and every metadata coordinate without decoding text.
    packed=np.memmap(OUT/'selected_texts.bin',dtype='u1',mode='r',shape=(cursor,))
    for i in range(len(rows)):
        a,b=int(outrows[i]['local_start']),int(outrows[i]['local_stop'])
        assert bytes(packed[a:b])==bytes(blob[int(local[i]):int(local[i]+lengths[i])])
    ids=np.unique(rows['formula_id']);assert len(ids)==299 and int(ids[-1])<2844546
    dic=np.memmap(dictionary,dtype='V64',mode='r',shape=(2844546,))
    flags=np.load(flags_path,mmap_mode='r',allow_pickle=False)
    assert (flags[rows['formula_id']]==rows['dictionary_flag']).all()
    subset=np.empty(len(ids),dtype=DICT_DTYPE)
    subset['formula_id']=ids;subset['record']=dic[ids];subset['flag']=flags[ids]
    np.save(OUT/'dictionary_subset.npy',subset,allow_pickle=False)
    targets=pq.read_table(TARGET,columns=['raw_key14','local_metric_key14'],
                         filters=[('any_remaining_catalogue_present','=',False)],use_threads=False)
    assert targets.num_rows==20 and all(len(set(targets[col].to_pylist()))==20 for col in targets.column_names)
    pq.write_table(targets,OUT/'targets.parquet',compression='zstd')
    for source in (ROOT/'tools/metric_key.py',HERE/'formula_parser.py'):
        shutil.copyfile(source,OUT/source.name);assert remote.sha_file(source)==remote.sha_file(OUT/source.name)
    files={p.name:{'bytes':p.stat().st_size,'sha256':remote.sha_file(p)} for p in sorted(OUT.iterdir()) if p.is_file()}
    cpu=time.process_time()-CPU0;assert cpu<120
    total=receipt['resources']['total_phase_cpu_seconds']+cpu
    manifest={'schema_version':1,'scope':'PRIVATE_CURATOR_ONLY_NO_MODEL_OR_PREDICTIONS','files':files,
              'required_rows':257924,'selected_text_bytes':12972198,'dictionary_ids':299,'targets':20,
              'unknown_index_status_rows':int(np.count_nonzero(rows['status']!=0)),
              'source_pins':frozen,'pack_checks':{'all_source_rows_same_order':True,'every_text_byte_identical':True,
                  'all_dictionary_references_preserved':True,'no_overread_in_package':True,'text_decoded':False},
              'resource_accounting':{'historical_cpu_seconds':58.265625,'prior_total_cpu_seconds':receipt['resources']['total_phase_cpu_seconds'],
                    'pack_cpu_seconds':cpu,'total_phase_cpu_seconds_before_cloud':total,
                    'prior_new_phase_cpu_seconds':total-58.265625,'new_phase_cpu_limit_seconds':7200.,'unmeasured_cpu_reserve_seconds':5.},
              'phase_received_body_bytes':receipt['phase_received_body_bytes'],'phase_charged_body_bytes':receipt['phase_charged_body_bytes'],
              'rdkit_version_required':'2026.03.3','G0_passed':False,'global_absence_certified':False}
    remote.write_json(OUT/'MANIFEST.json',manifest)
    assert remote.sha_file(__file__)==frozen['code_sha256']
    summary={'status':'PRIVATE_PORTABLE_BYTES_PACKAGE_READY_NO_CHEMISTRY','required_rows':257924,'targets':20,
             'selected_text_bytes':cursor,'dictionary_ids':len(ids),'payload_total_bytes':sum(p.stat().st_size for p in OUT.iterdir()),
             'manifest_sha256':remote.sha_file(OUT/'MANIFEST.json'),'pack_freeze_sha256':remote.sha_file(DATA/'kaggle_portable/PACK_FREEZE.json'),
             'pack_cpu_seconds':cpu,'total_phase_cpu_seconds_before_cloud':total,'text_decoded':False,'new_scores':0,
             'resources':{'wall_seconds':time.monotonic()-WALL0,**remote.limits.memory(),**controls}}
    remote.write_json(HERE/'PORTABLE_PACKAGE_SUMMARY.json',summary);print(json.dumps(summary),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as error:
        print(json.dumps({'status':'PACK_STOPPED','error_type':type(error).__name__,'detail':'Private partial package retained; no values printed.'}),flush=True)
        raise SystemExit(1)
