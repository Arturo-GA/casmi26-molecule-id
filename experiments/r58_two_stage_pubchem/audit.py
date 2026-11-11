"""Candidate provenance, exact score replay, metric-key and headline checks."""
import sys,sqlite3
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from r58_local import ROOT,FINE,OUT,ARMS,read,save,sha,utc,loadz,disk
import numpy as np
from rdkit import Chem,RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')
sys.path.insert(0,str(ROOT/'tools'))
from metric_key import metric_key

def replay_prefix(ids,source_rows,values,supported,normals,key_cache,limit):
    """Replay every leading eligible row, including aliases, until metric limit."""
    eligible=np.flatnonzero(supported[ids])
    order=eligible[np.lexsort((source_rows[ids[eligible]],-values[eligible]))]
    seen=set();selected=[]
    for local in order:
        idx=int(ids[local]);normal=normals[idx]
        assert normal in key_cache,'A skipped leading candidate was never canonicalized'
        key=key_cache[normal]
        if not key or key in seen:continue
        seen.add(key);selected.append((idx,key))
        if len(selected)==limit:break
    return selected

def main():
    for p,h in read(HERE/'LOCAL_INPUT_FREEZE.json')['files'].items():assert sha(ROOT/p)==h,p
    p=loadz(OUT/'proposals.npz');q=loadz(HERE/'upload/query_logits.npz');queries=read(HERE/'upload/queries.json')
    coarse=loadz(OUT/'coarse_scores.npz')
    assert np.array_equal(p['query_ids'],q['query_ids']) and np.array_equal(p['query_ids'],coarse['query_ids'])
    scores=np.load(FINE/'scores.npy',mmap_mode='r',allow_pickle=False);fp=np.load(FINE/'fingerprints.npy',mmap_mode='r',allow_pickle=False)
    support=np.load(FINE/'supported.npy',allow_pickle=False).astype(bool);mass=np.load(FINE/'masses.npy',allow_pickle=False)
    conn=sqlite3.connect(FINE/'structures.sqlite');gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=4096,includeChirality=False)
    rng=np.random.default_rng(58060);sample=rng.choice(np.flatnonzero(support),size=min(64,int(support.sum())),replace=False)
    for idx in sample:
        smiles=conn.execute('SELECT smiles FROM structures WHERE idx=?',(int(idx),)).fetchone()[0]
        m=Chem.MolFromSmiles(smiles);Chem.RemoveStereochemistry(m)
        assert np.array_equal(np.packbits(gen.GetFingerprintAsNumPy(m)),fp[idx])
    key_db=sqlite3.connect(FINE/'canonical_keys.sqlite')
    key_cache=dict(key_db.execute('SELECT normalized,metric_key FROM keys'));key_db.close()
    checked_scores=0;checked_key_count=0;coarse_beams=0
    selected_q=set(np.linspace(0,511,32,dtype=int).tolist())
    freeze=read(HERE/'PREDICTION_FREEZE.json');metric=loadz(HERE/'evaluation_metrics.npz')
    labels={x['molecule_id']:x['key'] for x in read(ROOT/'experiments/r10_r8_confirmation_0479_gpu/upload/labels.json')}
    for qi,mid in enumerate(p['query_ids']):
        path=HERE/'ranked'/f'q{qi:04d}.json';assert sha(path)==freeze['files'][path.name]
        prediction=read(path);assert prediction['molecule_id']==str(mid)
        a,b=map(int,p['offsets'][qi:qi+2]);ids=p['indices'][a:b];lookup={int(idx):j for j,idx in enumerate(ids)}
        assert len(lookup)==len(ids)
        ca,cb=map(int,coarse['offsets'][qi:qi+2]);window=coarse['window_indices'][ca:cb]
        rows=coarse['source_rows'][window];valid=np.flatnonzero(coarse['valid'][window])
        flags=p['flags'][a:b];proposed_rows=p['source_rows'][ids]
        assert np.isin(proposed_rows,rows).all() and np.all((flags>0)&(flags<=7))
        assert int(((flags&4)>0).sum())==min(128,len(valid))
        for column,width,flag in ((0,2048,1),(1,128,2)):
            expected=valid[np.lexsort((rows[valid],-coarse['scores'][ca+valid,column]))][:width]
            assert np.array_equal(np.sort(rows[expected]),np.sort(proposed_rows[(flags&flag)>0]))
            coarse_beams+=1
        ppm=np.min(abs(p['masses'][ids,None]-np.asarray(queries[qi]['neutral'])[None,:])/np.asarray(queries[qi]['precursor'])[None,:]*1e6,axis=1)
        assert np.all(ppm<=20+1e-6),'Proposal outside observed mass window'
        placeholders=','.join('?' for _ in ids)
        normals=dict(conn.execute('SELECT idx,normalized FROM structures WHERE idx IN ('+placeholders+')',tuple(int(v) for v in ids))) if len(ids) else {}
        for ai,arm in enumerate(ARMS):
            items=prediction['arms'][arm];keys=[];previous=float('inf')
            replay=replay_prefix(ids,p['source_rows'],scores[a:b,ai],support,normals,key_cache,100 if ai==0 else 25)
            assert replay==[(int(x['candidate_index']),x['key']) for x in items]
            for item in items:
                idx=int(item['candidate_index']);assert idx in lookup and support[idx]
                assert item['source_row']==int(p['source_rows'][idx])
                assert item['score']==float(scores[a+lookup[idx],ai]) and item['score']<=previous
                previous=item['score'];keys.append(item['key'])
            assert len(keys)==len(set(keys))
            rank=keys.index(labels[str(mid)])+1 if labels[str(mid)] in keys else 0
            values=[1./rank if 0<rank<=25 else 0.,float(rank==1),float(0<rank<=3),float(0<rank<=25),float(0<rank<=100)]
            assert np.array_equal(metric['values'][ai,qi],values) and metric['ranks'][ai,qi]==rank
        if qi in selected_q:
            eligible=np.flatnonzero(support[ids]);chosen=eligible[:min(24,len(eligible))]
            w=np.column_stack([q['pretrained'][qi],q['prior'],q['acquisition'][qi],q['scratch'][qi],q['pretrained'][q['permutation'][qi]]]).astype(float)
            full=np.unpackbits(np.asarray(fp[ids[chosen]]),axis=1).astype(float)@w
            np.testing.assert_allclose(full,scores[a+chosen][:,[1,3,5,6,7]],rtol=0,atol=1e-8)
            ppm=np.min(abs(mass[ids[chosen],None]-np.asarray(queries[qi]['neutral'])[None,:])/np.asarray(queries[qi]['precursor'])[None,:]*1e6,axis=1)
            for raw_col,penalized_col in ((1,0),(5,8),(7,9)):
                good=scores[a+eligible,raw_col];scale=max(1.,float(np.quantile(good,.75)-np.quantile(good,.25))) if len(good)>1 else 1.
                np.testing.assert_allclose(scores[a+chosen,raw_col]-16*scale*(ppm/20)**2,scores[a+chosen,penalized_col],rtol=0,atol=1e-8)
            checked_scores+=len(chosen)*8
            for item in prediction['arms']['fp_mass16'][:4]:
                assert metric_key(item['smiles'])==item['key'];checked_key_count+=1
    conn.close();result=read(HERE/'RESULTS.json')
    assert result['metrics']['fp_mass16']['top25_count']==int(metric['values'][0,:,3].sum())
    save(HERE/'COMPLETED_REVIEW.json',dict(status='PASS',utc=utc(),rankings_replayed=512*len(ARMS),full_fingerprints_recomputed=len(sample),
        numeric_scores_replayed=checked_scores,metric_keys_recomputed=checked_key_count,results_sha256=sha(HERE/'RESULTS.json'),
        candidate_provenance_all_checked=True,complete_rank_prefixes_replayed=512*len(ARMS),
        coarse_primary_prior_beams_replayed=coarse_beams,all_proposals_inside_observed_windows=True,
        oracle_injection=False,sealed_reserves_opened=False,free_disk_gib=disk()))
    print('R58 audit PASS; 5120 rankings and candidate provenance checked.',flush=True)

if __name__=='__main__':main()
