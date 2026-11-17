"""Single-file supplement downloads and conservative, per-identity union."""
from __future__ import annotations

import json
from pathlib import Path
import re
import time
import check_membership as base


def find_hash(value, name):
    found=set()
    if isinstance(value,dict):
        for k,v in value.items():
            if str(k).endswith(name):
                if isinstance(v,str) and re.fullmatch('[a-fA-F0-9]{64}',v):found.add(v.lower())
                if isinstance(v,dict):
                    for label,h in v.items():
                        if 'sha256' in label.lower() and isinstance(h,str) and re.fullmatch('[a-fA-F0-9]{64}',h):found.add(h.lower())
            if k in ('name','path','file','file_name') and isinstance(v,str) and v.endswith(name):
                for label,h in value.items():
                    if 'sha256' in label.lower() and isinstance(h,str) and re.fullmatch('[a-fA-F0-9]{64}',h):found.add(h.lower())
            found.update(find_hash(v,name))
    elif isinstance(value,list):
        for v in value:found.update(find_hash(v,name))
    return found


def main():
    started=base.utc();resources=base.resource_limits()
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from kaggle.api.kaggle_api_extended import KaggleApi
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    original=json.loads((base.HERE/'metric_summary.json').read_text());assert original['status']=='complete_two_key_membership_only'
    prior=pq.read_table(base.DATA/'target_membership_raw_or_metric.parquet').to_pydict()
    raws=prior['raw_key14'];metrics=prior['local_metric_key14'];assert len(raws)==len(set(raws))==len(set(metrics))==112
    api=KaggleApi();api.authenticate();owner,slug=base.DATASET.split('/')
    specs=[('delta','delta_pc_ik14.npy','MANIFEST_DELTA.json',508370,36303),('growth','growth_pc_ik14.npy','GROWTH_MANIFEST.json',156606,11177)]
    receipts={};download_bytes=0
    with api.build_kaggle_client() as client:
        for label,name,manifest,size,rows in specs:
            mr=base.specific_download(client,owner,slug,manifest,2 << 20)
            expected=find_hash(json.loads((base.DATA/manifest).read_text()),name)
            assert expected,'No published hash found for supplement'
            fr=base.specific_download(client,owner,slug,name,size+4096)
            assert fr['file_bytes']==size and fr['file_sha256'] in expected,'Supplement size/hash differs'
            receipts[label]=dict(file=fr,manifest=mr,published_hash_verified=True)
            download_bytes+=fr['download_bytes']+mr['download_bytes']
    t0=time.monotonic();cpu0=time.process_time();raw_query=np.asarray(raws,dtype='S14');metric_query=np.asarray(metrics,dtype='S14')
    output=dict(prior);per_source={};flags={}
    for label,name,manifest,size,rows in specs:
        assert time.monotonic()-t0<=600
        arr=np.load(base.DATA/name,mmap_mode='r',allow_pickle=False)
        assert arr.shape==(rows,) and arr.dtype==np.dtype('S14')
        # Supplements are <=0.5MB; exact sorted comparisons remain far below the cap.
        sorted_values=np.sort(arr)
        def contains(query):
            ix=np.searchsorted(sorted_values,query);ok=ix<len(sorted_values);out=np.zeros(len(query),dtype=bool)
            out[ok]=sorted_values[ix[ok]]==query[ok]
            return out
        r=contains(raw_query);m=contains(metric_query);flags[label]=(r,m)
        output[label+'_raw_present']=r.tolist();output[label+'_metric_present']=m.tolist();output[label+'_any_present']=(r|m).tolist()
        per_source[label]=dict(rows=rows,shape=list(arr.shape),dtype=str(arr.dtype),raw_present=int(r.sum()),metric_present=int(m.sum()),any_present_by_identity=int((r|m).sum()),both_present=int((r&m).sum()))
        base.memory()
    elapsed=time.monotonic()-t0;assert elapsed<=600
    main_raw=np.asarray(prior['raw_in_pubchem_v13'],dtype=bool);main_metric=np.asarray(prior['local_metric_in_pubchem_raw_v13'],dtype=bool)
    supp_raw=flags['delta'][0]|flags['growth'][0];supp_metric=flags['delta'][1]|flags['growth'][1]
    all_raw=main_raw|supp_raw;all_metric=main_metric|supp_metric;all_any=all_raw|all_metric;main_any=main_raw|main_metric;supp_any=supp_raw|supp_metric
    output['all_three_raw_present']=all_raw.tolist();output['all_three_metric_present']=all_metric.tolist();output['all_three_any_present']=all_any.tolist()
    pq.write_table(pa.table(output),base.DATA/'target_membership_all_raw_sources.parquet',compression='zstd')
    summary=dict(status='complete_three_sources_two_keys_partial_filter',started_utc=started,finished_utc=base.utc(),target_identities=112,
        dataset=base.DATASET,dataset_version=13,main=dict(raw_present=int(main_raw.sum()),metric_present=int(main_metric.sum()),any_present_by_identity=int(main_any.sum())),
        supplements=per_source,supplement_union=dict(raw_present=int(supp_raw.sum()),metric_present=int(supp_metric.sum()),any_present_by_identity=int(supp_any.sum()),additional_to_main=int((supp_any&~main_any).sum())),
        all_sources=dict(raw_present=int(all_raw.sum()),metric_present=int(all_metric.sum()),both_present=int((all_raw&all_metric).sum()),any_present_by_identity=int(all_any.sum()),absent_both_keys_all_three=int((~all_any).sum())),
        scan_elapsed_seconds=round(elapsed,6),scan_cpu_seconds=round(time.process_time()-cpu0,6),resources=resources,memory=base.memory(),
        data_storage_bytes=base.storage(),new_download_bytes_including_manifests=download_bytes,download_receipts=receipts,
        script_sha256=base.digest(Path(__file__)),amendment_sha256=base.digest(base.HERE/'AMENDMENT_02.txt'),metric_summary_sha256=base.digest(base.HERE/'metric_summary.json'),
        gpu_hours_new=0,training_performed=False,new_notebook_launched=False,g0_passed=False,
        interpretation='Conservative membership of two target-key representations across main/delta/growth raw indexes. Remaining absence is partial and does not certify Cnatural/T/L.')
    (base.HERE/'supplement_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    result=f'''G0 — RESULTADO INTEGRADO PUBCHEM v13 (PRINCIPAL + DELTA + GROWTH)
Mismas112identidades originales, consultas por raw_key14 y local_metric_key14.
Principal: raw{int(main_raw.sum())}; clave métrica{int(main_metric.sum())}; unión por identidad{int(main_any.sum())}.
Delta: raw{per_source['delta']['raw_present']}; métrica{per_source['delta']['metric_present']}; unión{per_source['delta']['any_present_by_identity']}.
Growth: raw{per_source['growth']['raw_present']}; métrica{per_source['growth']['metric_present']}; unión{per_source['growth']['any_present_by_identity']}.
Unión de suplementos: {int(supp_any.sum())}identidades; añade{int((supp_any&~main_any).sum())}al principal.
Unión final de tres fuentes/dos claves: {int(all_any.sum())}positivas; {int((~all_any).sum())}sin coincidencia.

Las tres matrices tienen SHA256 íntegro contrastado con manifiestos publicados.
Suplementos:664,976bytes más manifiestos; scan{elapsed:.6f}s; CPU1, sinGPU.
Almacenamiento de esta operación acumulado{summary['data_storage_bytes']:,}bytes (<4GiB).
No se descargaron SMILES, fingerprints, pesos ni otros catálogos grandes.

G0 NO SUPERADO. Ausencias parciales de claves brutas; no certifican novedad
Cnatural, entrenamientoT o referencia exactaL. Otros catálogos y equivalencias
de normalización permanecen abiertos. Las claves individuales están sólo en
data/ ignorado. Se conservan summaries separados de ambos scans previos.
'''
    (base.HERE/'SUPPLEMENT_RESULTS.txt').write_text(result,encoding='utf-8')
    print(json.dumps({k:summary[k] for k in ['status','main','supplements','supplement_union','all_sources','scan_elapsed_seconds','g0_passed']}),flush=True)


if __name__=='__main__':
    main()
