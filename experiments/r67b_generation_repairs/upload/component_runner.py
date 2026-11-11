"""R67B: pinned Engine1 mechanism audit. Never a full-.480 score or submission."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import hashlib,json,shutil,sys,time
from pathlib import Path
import numpy as np
import pandas as pd

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def snapshot(result, scores):
    C,X,F,names,info=result
    h=hashlib.sha256()
    h.update(json.dumps(dict(key=list(C.key),smiles=list(C.smiles),formula=list(C.formula),names=list(names),info=info),sort_keys=True).encode())
    for values in (C.pid,C.mass,C.fp,C.is_gen,C.gen_sim,C.gen_steps,C.gen_tan,X,F,scores):
        a=np.asarray(values)
        h.update(str((a.dtype.str,a.shape)).encode());h.update(a.tobytes())
    return h.hexdigest()

def spectra_from(sub):
    result=[]
    for r in sub.itertuples():
        ce=r.collision_energy_ev
        a=np.atleast_1d(np.asarray(ce,dtype=float)) if ce is not None else np.zeros(0)
        result.append(dict(mz=np.asarray(r.ms2_mzs,np.float64),it=np.asarray(r.ms2_normalized_intensities,np.float64),
          mode=1 if r.ionization_mode=='positive' else -1,adduct=r.adduct,prec=float(r.precursor_mz),
          ce=float(a.mean()) if len(a) else np.nan,ce_n=len(a) if len(a) else 1))
    return result

def postrank(C,score,pop):
    # Exact frozen-cell39 stable ordering/dedup/top60 and generated-slot preservation.
    order=np.argsort(-score,kind='stable');seen=set();selected=[]
    for i in order:
        k=str(C.key[i])
        if k in seen:continue
        seen.add(k);selected.append(int(i))
        if len(selected)>=60:break
    rankscores=np.asarray([score[i] for i in selected],np.float64)
    if len(selected)>1:
        pids=np.asarray(C.pid)[selected];isg=pids<0
        z=(rankscores-rankscores.mean())/(rankscores.std()+1e-9)
        values=z+.15*np.where(isg,0.,pop[np.maximum(pids,0)])
        pool_i=np.where(~isg)[0];o=np.empty(len(pids),np.int64)
        o[isg]=np.where(isg)[0];o[~isg]=pool_i[np.argsort(-values[pool_i],kind='stable')]
        selected=[selected[i] for i in o];rankscores=values[o]
    return selected,rankscores

def main():
    started=time.monotonic();payload=Path(sys.argv[1]).resolve();root=Path('/kaggle/working');os.chdir(root)
    pins=json.loads((payload/'launch_manifest.json').read_text())
    for name,digest in pins['files'].items():assert sha(payload/name)==digest,name
    assert pins['scope']=='ENGINE1_COMPONENT_NOT_FULL0480'
    nb=json.loads((payload/'frozen.ipynb').read_text())
    historical=json.loads((payload/'historical_asset_pins.json').read_text())
    verified=[]
    for pin in historical['assets']:
        hits=[p for p in Path('/kaggle/input').rglob(Path(pin['relative_suffix']).name)
              if str(p).replace('\\','/').endswith('/'+pin['relative_suffix'])]
        assert len(hits)==1,pin['relative_suffix']
        path=hits[0];assert path.stat().st_size==pin['bytes'],pin['relative_suffix']
        if pin['full']:
            assert sha(path)==pin['sha256'],pin['relative_suffix']
        else:
            h=hashlib.sha256()
            with path.open('rb') as f:
                h.update(f.read(4<<20));f.seek(path.stat().st_size-(4<<20));h.update(f.read(4<<20))
            assert h.hexdigest()==pin['sha256_head_tail'],pin['relative_suffix']
        verified.append(dict(relative_suffix=pin['relative_suffix'],historical_pin_pass=True,full_sha256=sha(path),historical_full_pin=pin['full']))
    comp=root/'r67b_comp';comp.mkdir(exist_ok=False)
    trains=[p for p in Path('/kaggle/input').rglob('train.parquet') if 'enveda-CASMI26-molecule-id-mass-spectra' in str(p)]
    assert len(trains)==1,'Expected one official train'
    train=trains[0]
    (comp/'train.parquet').symlink_to(train)
    shutil.copyfile(payload/'queries.parquet',comp/'test.parquet')
    shutil.copyfile(payload/'sample.csv',comp/'sample_submission.csv')
    os.environ.update(R67B_COMP=str(comp),R61_PAYLOAD=str(payload))
    scope={'__name__':'r67b_component'}
    from component_mask import RetrievalMask
    mask=RetrievalMask(payload)
    cells=[2,3,5,26,27,28,30,36,37]
    adaptations=[]
    for i in cells:
        code=''.join(nb['cells'][i]['source'])
        if i==3:
            assert code.count("set_matplotlib_formats('svg', 'png')")==1
            code=code.replace("set_matplotlib_formats('svg', 'png')","pass  # no inline image display in this component runner")
        if i==28:
            old="assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'}"
            assert code.count(old)==1
            code=code.replace(old,"assert comp == os.path.realpath(os.environ['R67B_COMP'])")
        if i==37:
            assert code.count('num_threads=4')==1
            code=code.replace('num_threads=4','num_threads=1')
            needle="bank = fpnet.ModelBank([_FULL[0] if _FULL else os.path.join(V4MOD, 'fpnet_0.pt')], device=dev)"
            assert code.count(needle)==1
            code=code.replace(needle,"assert len(_FULL)==1, 'No FPNet full1 fallback allowed'\n"+needle)
        print('R67B_SOURCE_CELL',i,'START',flush=True)
        exec(compile(code,f'pinned_frozen_cell_{i}','exec'),scope)
        if i==26:scope['COMP']=str(comp)
        if i==30:assert scope['IS_RERUN'] and scope['COMP']==str(comp)
        if i==36:mask.mask_caches(scope)
        if i==37:
            assert scope['_EXTERNAL_REFERENCE_STATE']['path'] and not scope['_EXTERNAL_REFERENCE_STATE']['error']
            mask.install_pool(scope)
        adaptations.append(dict(cell=i,original_sha256=hashlib.sha256(''.join(nb['cells'][i]['source']).encode()).hexdigest(),executed_sha256=hashlib.sha256(code.encode()).hexdigest()))
        print('R67B_SOURCE_CELL',i,'DONE',flush=True)
    from generation_patch import GenerationPatch,MODES
    import hooks_v1
    import torch
    torch.set_num_threads(1)
    assert torch.cuda.is_available()
    E,V,P=scope['E'],scope['V'],scope['P']
    assert E.cfg.gen_n_analog==6 and E.cfg.gen_max_per_parent==60 and E.cfg.gen_max_total==150
    pop=np.load(scope['find']('pool_lsid.npy')).astype(np.float64)+np.load(scope['find']('pool_lpmid.npy')).astype(np.float64)
    assert len(pop)==len(P.key)
    te=pd.read_parquet(comp/'test.parquet')
    te['nm']=scope['chem'].neutral_mass(te.precursor_mz.values.astype(np.float64),te.adduct.values)
    sample=pd.read_csv(payload/'sample.csv',dtype=str,keep_default_na=False)
    assert len(sample)==20 and len(te)==75
    groups={str(k):g for k,g in te.groupby('molecule_id',sort=False)}
    assert set(groups)==set(sample.molecule_id)
    parity=[];prediction=root/'r67b_predictions.jsonl'
    assert not prediction.exists()
    def score_result(result):
        C,X,F,names,info=result
        if not len(C.pid):return np.zeros(0,np.float64)
        score=scope['rank_score'](np.concatenate([X,F],1),list(scope['FEATURES'])+list(names))
        assert np.isfinite(score).all()
        return score
    with prediction.open('w',encoding='utf-8') as out:
        for qi,mid in enumerate(sample.molecule_id):
            sub=groups[mid];nm=sub.nm.values[np.isfinite(sub.nm.values)]
            assert len(nm)==len(sub) and (nm>0).all()
            target=float(np.median(nm));spectra=spectra_from(sub)
            original_digest=None
            if qi<2:
                original=V.run(spectra,target);sc=score_result(original)
                mask.audit_run(E,original[0],mid,'unobserved_parity')
                original_digest=snapshot(original,sc)
                del original,sc
            for mode in MODES:
                t=time.monotonic()
                with GenerationPatch(E,hooks_v1,mode) as patch:
                    patch.query_id=mid
                    result=V.run(spectra,target)
                    audit=patch.last_audit
                C,X,F,names,info=result;score=score_result(result)
                mask.audit_run(E,C,mid,mode)
                if audit is not None:assert audit['audit_complete'],audit['observer_errors']
                else:
                    assert not (E._last_gen or []),'Untraced generated candidate'
                    audit=dict(audit_complete=True,skipped=True,skip_reason='Engine skipped generation; no generated candidates',parents=[],products=[],counts={})
                if qi<2 and mode=='baseline_observer':
                    digest=snapshot(result,score);assert digest==original_digest,'Observer changed Engine1 result'
                    parity.append(dict(query_id=mid,original_sha256=original_digest,observer_sha256=digest,status='PASS_EXACT'))
                lineage={str(g['key']):g for g in (E._last_gen or [])}
                candidates=[]
                for j in range(len(C.pid)):
                    generated=int(C.pid[j])<0
                    row=dict(smiles=str(C.smiles[j]),key=str(C.key[j]),pid=int(C.pid[j]),mass=float(C.mass[j]),
                             formula=str(C.formula[j]),score=float(score[j]),origin='generated' if generated else 'retrieved')
                    if generated:
                        g=lineage[row['key']]
                        row.update(parent_sid=int(g['parent']),parent_smiles=mask.sid_smiles[int(g['parent'])],
                                   combo=list(g['combo']),raw=str(g['raw']))
                        assert row['combo'] and audit is not None
                    candidates.append(row)
                chosen,ranksc=postrank(C,score,pop)
                ranked=[dict(candidates[j],rank=k+1,postprior_score=float(ranksc[k])) for k,j in enumerate(chosen)]
                record=dict(query_id=mid,arm=mode,target_mass=target,scope='ENGINE1_COMPONENT_NOT_FULL0480',
                  recovered_candidates=[c for c in candidates if c['pid']>=0],
                  generated_proposals=[c for c in candidates if c['pid']<0],
                  ranked_top60=ranked,final_top25=ranked[:25],generation_audit=audit,
                  info=info,seconds=time.monotonic()-t)
                out.write(json.dumps(record,ensure_ascii=True,allow_nan=False)+'\n');out.flush()
                print('R67B_QUERY',qi+1,mode,'candidates',len(C.pid),'generated',len(record['generated_proposals']),'seconds',round(record['seconds'],2),flush=True)
                mask.save(root/'r67b_runtime_audit.json')
    assert len(parity)==2
    (root/'r67b_parity.json').write_text(json.dumps(parity,indent=2))
    model_paths=[Path(scope['_FULL'][0]),Path(scope['V4MOD'])/scope['MAN']['ranker']['file']]
    model_paths += [Path(scope['V4MOD'])/x['file'] for x in scope['MAN']['fe_models']]
    sources=dict(adaptations=adaptations,models={str(p):sha(p) for p in model_paths},historical_assets=verified,
                 source_sha256=pins['source_sha256'],frozen_sha256=pins['frozen_sha256'])
    (root/'r67b_executed_sources.json').write_text(json.dumps(sources,indent=2))
    names=['r67b_predictions.jsonl','r67b_runtime_audit.json','r67b_parity.json','r67b_executed_sources.json']
    receipt=dict(status='COMPLETE_ENGINE1_TECHNICAL_ONLY',scope=pins['scope'],queries=20,arms=list(MODES),prediction_rows=60,
      seconds=time.monotonic()-started,files={n:sha(root/n) for n in names},
      labels_loaded=False,answers_evaluated=False,full0480_increment_evaluated=False,training=False,submission=False)
    (root/'r67b_complete.json').write_text(json.dumps(receipt,indent=2))
    print('R67B_COMPLETE',json.dumps(receipt),flush=True)

if __name__=='__main__':main()
