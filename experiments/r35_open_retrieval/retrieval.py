"""Label-free mass retrieval and fixed scoring. Does not load query answers."""
from r35_common import *
import numpy as np,pandas as pd,pyarrow as pa,pyarrow.parquet as pq
from rdkit import Chem
pa.set_cpu_count(1);pa.set_io_thread_count(1)
PT=Chem.GetPeriodicTable()
# Electron mass used only in neutral-atom -> singly charged adduct shifts.
ELECTRON=0.000548579909065
H=PT.GetMostCommonIsotopeMass(1);N=PT.GetMostCommonIsotopeMass(7);O=PT.GetMostCommonIsotopeMass(8);C=PT.GetMostCommonIsotopeMass(6)
PROTON=H-ELECTRON;WATER=2*H+O
SHIFTS={
 '[M+H]+':PROTON,'[M+NH4]+':N+4*H-ELECTRON,
 '[M-H2O+H]+':PROTON-WATER,'[M-2H2O+H]+':PROTON-2*WATER,
 '[M+Na]+':PT.GetMostCommonIsotopeMass(11)-ELECTRON,
 '[M+K]+':PT.GetMostCommonIsotopeMass(19)-ELECTRON,
 '[M-H]-':-PROTON,'[M-H2O-H]-':-WATER-PROTON,
 '[M+CH2O2-H]-':C+2*H+2*O-PROTON,
 '[M+Cl]-':PT.GetMostCommonIsotopeMass(17)+ELECTRON}

def prepare_queries():
    contract=read(R32/'target_contract.json')
    # Explicit allowlist: no formula, key, source, mass-of-structure or error_ppm.
    obs=pq.read_table(R32/'data/packed_metadata.parquet',columns=['precursor_mz','adduct'],use_threads=False).to_pandas()
    result={}
    for panel in ('internal','development'):
        pairs=np.load(R34/f'inputs/{panel}_pairs.npy',allow_pickle=False)
        assert pairs.shape==(4096,2) and np.all((pairs>=0)&(pairs<len(obs)))
        prec=obs.precursor_mz.to_numpy(np.float64)[pairs]
        ad=obs.adduct.to_numpy(np.int64)[pairs]
        shift=np.array([SHIFTS[a] for a in contract['adducts']],np.float64)[ad]
        assert np.isfinite(prec).all() and (prec>0).all()
        path=HERE/f'inputs/{panel}_observed.npz';path.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path,precursor=prec,adduct=ad,neutral=prec-shift)
        result[panel]=dict(queries=len(prec),path=path.relative_to(HERE).as_posix(),sha256=sha(path))
    save(HERE/'inputs/query_manifest.json',dict(utc=utc(),columns_read=['precursor_mz','adduct'],labels_read=False,panels=result,adduct_shifts=SHIFTS))
    return result

def window(masses,order,neutral,precursor,ppm):
    selected=[]
    for nm,pre in zip(neutral,precursor):
        delta=pre*ppm*1e-6
        lo=np.searchsorted(masses,nm-delta,side='left');hi=np.searchsorted(masses,nm+delta,side='right')
        selected.append(order[lo:hi])
    return np.unique(np.concatenate(selected))

def ranked_groups(scores,groups):
    unique,inverse=np.unique(groups,return_inverse=True)
    maxima=np.full(len(unique),-np.inf,np.float64);np.maximum.at(maxima,inverse,scores)
    # Global group ids are ordered by key; ties independent of query truth.
    order=np.lexsort((unique,-maxima))
    return unique[order],maxima[order]

def score():
    start=time.monotonic();out=HERE/'ranking';out.mkdir(parents=True,exist_ok=True)
    manifest=read(HERE/'catalogue/manifest.json')
    for name,digest in manifest['files'].items():assert sha(HERE/'catalogue'/name)==digest
    table=pd.read_parquet(HERE/'catalogue/representations.parquet')
    fps=np.load(HERE/'catalogue/fingerprints.npy',mmap_mode='r',allow_pickle=False)
    keys,groups=np.unique(table.key.to_numpy(),return_inverse=True);save(out/'identity_keys.json',keys.tolist())
    mass=table.mass.to_numpy(np.float64);source=table.source.to_numpy(np.int8)
    order=np.argsort(mass,kind='stable');masses=mass[order]
    stats=read(R34/'inputs/target_statistics.json');p=np.clip(np.asarray(stats['fp_frequency'],float),1e-6,1-1e-6);prior=np.log(p/(1-p))
    permutation=np.load(PROBE/'inputs/development_permutation.npy',allow_pickle=False)
    constants={'frequency_prior':float(np.logaddexp(0,prior).mean())}
    files=[];panel_stats={}
    for panel in ('internal','development'):
        query=np.load(HERE/f'inputs/{panel}_observed.npz',allow_pickle=False)
        logits={a:np.load(prediction_path(panel,a),mmap_mode='r',allow_pickle=False) for a in ARMS[:3]}
        assert all(x.shape==(4096,4096) for x in logits.values())
        n=len(query['precursor']);panel_stats[panel]={}
        # Store EVERY scored identity and score, not just1000: honest ranking/absence audit.
        for ppm in PPMS:
            buffers={(cat,a):{'ids':[],'scores':[],'offsets':[0],'confidence':[]} for cat in CATALOGS for a in ARMS}
            swaps={a:{'ids':[],'scores':[],'offsets':[0]} for a in ARMS[:3]} if panel=='development' and ppm==20 else {}
            counts={cat:[] for cat in CATALOGS}
            for q in range(n):
                ix=window(masses,order,query['neutral'][q],query['precursor'][q],ppm)
                bits=np.unpackbits(np.asarray(fps[ix]),axis=1).astype(np.float64)
                z=np.column_stack([np.asarray(logits[a][q],np.float64) for a in ARMS[:3]]+[prior])
                neural=bits@z
                errors=np.min(abs(mass[ix,None]-query['neutral'][q][None,:])/query['precursor'][q][None,:]*1e6,axis=1) if len(ix) else np.empty(0)
                all_scores=np.column_stack([neural,-errors])
                norms={a:float(np.logaddexp(0,z[:,j]).mean()) for j,a in enumerate(ARMS[:4])}
                for cat in CATALOGS:
                    take=np.arange(len(ix)) if cat=='union' else np.flatnonzero((source[ix]&2)!=0)
                    for j,a in enumerate(ARMS):
                        ids,values=ranked_groups(all_scores[take,j],groups[ix[take]])
                        b=buffers[cat,a];b['ids'].extend(ids.tolist());b['scores'].extend(values.tolist());b['offsets'].append(len(b['ids']))
                        # Gap for a singleton is0, with pool size explicitly provided.
                        gap=float(values[0]-values[1]) if len(values)>1 else 0.
                        quality=(float(values[0])/4096-norms[a]) if len(values) and a!='mass_only' else (float(values[0]) if len(values) else -100.)
                        b['confidence'].append([gap,float(np.log1p(len(ids))),quality])
                        if a=='pretrained':counts[cat].append(len(ids))
                if swaps:
                    zz=np.column_stack([np.asarray(logits[a][permutation[q]],np.float64) for a in ARMS[:3]])
                    ss=bits@zz
                    for j,a in enumerate(ARMS[:3]):
                        ids,values=ranked_groups(ss[:,j],groups[ix]);b=swaps[a]
                        b['ids'].extend(ids.tolist());b['scores'].extend(values.tolist());b['offsets'].append(len(b['ids']))
                if q%256==0:
                    disk();state('SCORING_WITHOUT_LABELS',active_process=True,pid=os.getpid(),panel=panel,ppm=ppm,queries_done=q,queries_total=n)
                    log('RANKING_PROGRESS',panel=panel,ppm=ppm,queries=q)
            for (cat,a),b in buffers.items():
                path=out/f'{panel}_{cat}_{ppm}_{a}.npz'
                np.savez_compressed(path,ids=np.asarray(b['ids'],np.int32),scores=np.asarray(b['scores'],np.float64),offsets=np.asarray(b['offsets'],np.int64),confidence=np.asarray(b['confidence'],np.float64))
                files.append(path)
            for a,b in swaps.items():
                path=out/f'{panel}_union_{ppm}_{a}_swapped.npz'
                np.savez_compressed(path,ids=np.asarray(b['ids'],np.int32),scores=np.asarray(b['scores'],np.float64),offsets=np.asarray(b['offsets'],np.int64));files.append(path)
            panel_stats[panel][str(ppm)]={cat:dict(min=int(min(v)),median=float(np.median(v)),max=int(max(v)),empty=int(np.sum(np.array(v)==0))) for cat,v in counts.items()}
    result=dict(status='RANKINGS_FROZEN_BEFORE_LABEL_JOIN',utc=utc(),seconds=time.monotonic()-start,query_labels_read=False,
                catalog_sha256=sha(HERE/'catalogue/manifest.json'),files={p.relative_to(HERE).as_posix():sha(p) for p in files+[out/'identity_keys.json']},pool_counts=panel_stats)
    save(out/'manifest.json',result);log('BLIND_RANKINGS_FROZEN',files=len(files));return result
