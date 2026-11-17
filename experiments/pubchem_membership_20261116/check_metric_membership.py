"""Second, predeclared scan of local metric keys against the same raw tier."""
from __future__ import annotations

import json
from pathlib import Path
import re
import time
import check_membership as base


def main() -> None:
    started=base.utc();resources=base.resource_limits()
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    source=base.ROOT/'experiments/external_census_20261116/identity_audit/data/identity_records.parquet'
    first=json.loads((base.HERE/'summary.json').read_text())
    assert first['status']=='complete_raw_membership_only' and first['published_manifest_hash_verified']
    receipt=json.loads((base.DATA/'pc_ik14.npy.download.json').read_text())
    assert receipt['version']==13 and receipt['file_sha256']=='b76a593259aec37be3900a77538251ec3de76e721ea253c30be47b9a63379562'
    assert (base.DATA/base.FILE).stat().st_size==receipt['file_bytes']==base.EXPECTED_BYTES
    before=pq.read_table(base.DATA/'target_membership.parquet').to_pydict()
    raw_status=dict(zip(before['raw_key14'],before['in_pubchem_v13_raw_tier']))
    src=pq.read_table(source,columns=['raw_key14','local_metric_key14','preliminary_metadata_usable','local_source_mask']).to_pydict()
    pairs={}
    for raw,metric,usable,mask in zip(src['raw_key14'],src['local_metric_key14'],src['preliminary_metadata_usable'],src['local_source_mask']):
        if not usable or mask!=0:continue
        assert re.fullmatch('[A-Z]{14}',raw) and re.fullmatch('[A-Z]{14}',metric),'Invalid key contract; no keys printed'
        pairs.setdefault(raw,set()).add(metric)
    assert set(pairs)==set(raw_status) and len(pairs)==112 and all(len(v)==1 for v in pairs.values()),'Raw target membership changed or ambiguous metric mapping'
    mapping={k:next(iter(v)) for k,v in pairs.items()};metrics=sorted(set(mapping.values()))
    assert len(metrics)==112
    changed=sum(k!=v for k,v in mapping.items());assert changed==5
    del before,src,pairs
    t0=time.monotonic();cpu0=time.process_time()
    arr=np.load(base.DATA/base.FILE,mmap_mode='r',allow_pickle=False)
    assert arr.shape==(105875489,) and arr.dtype==np.dtype('S14')
    target=np.asarray(metrics,dtype=arr.dtype);found=np.zeros(len(target),dtype=bool);counts=np.zeros(len(target),dtype=np.int64)
    rows=0
    for offset in range(0,len(arr),base.BLOCK_ROWS):
        assert time.monotonic()-t0<=600,'Second scan exceeded600s'
        block=arr[offset:offset+base.BLOCK_ROWS];ix=np.searchsorted(target,block,side='left')
        valid=np.flatnonzero(ix<len(target));candidate_ix=ix[valid]
        hits=candidate_ix[block[valid]==target[candidate_ix]]
        if len(hits):found[np.unique(hits)]=True;counts+=np.bincount(hits,minlength=len(target))
        rows+=len(block);base.memory()
    elapsed=time.monotonic()-t0;assert elapsed<=600
    metric_status=dict(zip(metrics,found.tolist()));raws=sorted(mapping)
    output={'raw_key14':raws,'local_metric_key14':[mapping[x] for x in raws],
            'raw_in_pubchem_v13':[bool(raw_status[x]) for x in raws],
            'local_metric_in_pubchem_raw_v13':[metric_status[mapping[x]] for x in raws]}
    output['any_key_in_pubchem_raw_v13']=[a or b for a,b in zip(output['raw_in_pubchem_v13'],output['local_metric_in_pubchem_raw_v13'])]
    pq.write_table(pa.table(output),base.DATA/'target_membership_raw_or_metric.parquet',compression='zstd')
    raw_n=sum(output['raw_in_pubchem_v13']);metric_n=sum(output['local_metric_in_pubchem_raw_v13']);union_n=sum(output['any_key_in_pubchem_raw_v13'])
    both=sum(a and b for a,b in zip(output['raw_in_pubchem_v13'],output['local_metric_in_pubchem_raw_v13']))
    summary=dict(status='complete_two_key_membership_only',started_utc=started,finished_utc=base.utc(),network_used=False,
        gpu_hours_new=0,training_performed=False,targets_original_raw=112,targets_unique_local_metric=112,changed_key_identities=changed,
        raw_present=raw_n,raw_absent=112-raw_n,local_metric_present_in_raw_tier=metric_n,local_metric_absent_in_raw_tier=112-metric_n,
        both_present=both,any_present_by_identity=union_n,both_absent_by_identity=112-union_n,added_positives_from_metric=union_n-raw_n,
        rows_scanned=rows,shape=list(arr.shape),dtype=str(arr.dtype),scan_elapsed_seconds=round(elapsed,6),scan_cpu_seconds=round(time.process_time()-cpu0,6),
        resources=resources,memory=base.memory(),data_storage_bytes=base.storage(),dataset=base.DATASET,dataset_version=13,
        array_sha256_verified_in_original_download=receipt['file_sha256'],source_path=str(source.relative_to(base.ROOT)),source_sha256=base.digest(source),
        script_sha256=base.digest(Path(__file__)),amendment_sha256=base.digest(base.HERE/'AMENDMENT_01.txt'),original_summary_sha256=base.digest(base.HERE/'summary.json'),
        interpretation='Two query-key representations against an unchanged raw tier. Joint absence does not establish natural novelty, canonical-index absence, T or L.')
    (base.HERE/'metric_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    result=f'''G0 — APÉNDICE01, MISMAS112IDENTIDADES
Presencia por raw_key14: {raw_n}; ausencia bruta: {112-raw_n}.
Presencia por local_metric_key14 contra el tier bruto: {metric_n}; ausencia: {112-metric_n}.
Positivos en ambas representaciones: {both}.
Positivos en cualquiera, sin duplicar identidad: {union_n}.
Identidades sin coincidencia en ambas representaciones: {112-union_n}.
Positivos adicionales al comprobar clave métrica: {union_n-raw_n}.
Claves que cambian entre representaciones: {changed} de112.

Scan de {rows:,} filas en {elapsed:.3f}s, CPU1, sin red ni GPU.
Archivo reutilizado: versión13; SHA256 {receipt['file_sha256']}.
PicoRSS{summary['memory']['peak_working_set_bytes']:,}bytes; límite2GiB.
No se normalizó el universo PubChem; se consultaron dos claves del objetivo.
Ambas ausencias siguen siendo parciales, no evidencia suficiente de Cnatural.
Faltan suplementos, otros catálogos y exposición T/referencia exactaL.
'''
    (base.HERE/'METRIC_RESULTS.txt').write_text(result,encoding='utf-8')
    print(json.dumps({k:summary[k] for k in ['status','raw_present','local_metric_present_in_raw_tier','both_present','any_present_by_identity','both_absent_by_identity','added_positives_from_metric','scan_elapsed_seconds']}),flush=True)


if __name__=='__main__':
    main()
