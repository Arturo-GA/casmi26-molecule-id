"""Independent arithmetic replay of the completed R36; no fitting or new scoring run.

Only the auditor's checks/review.json is written. Does not import scientific code,
touch sealed data, change selected weights, or run a network.
"""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
             'NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import hashlib
import json
import math
import time
import numpy as np
import pandas as pd
import pyarrow as pa
from rdkit import Chem, RDLogger
pa.set_cpu_count(1)
pa.set_io_thread_count(1)
RDLogger.DisableLog('rdApp.warning')

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R32 = ROOT/'experiments/r32_representation_foundation'
R34 = ROOT/'experiments/r34_structural_finetuning'
R35 = ROOT/'experiments/r35_open_retrieval'
ARMS = ('spectral_counts','acquisition_counts','scratch_counts','mass_distance')
NAMES = ('mrr25','top1','top3','recall25','recall100','recall1000','operational_top1')
WEIGHTS = (0.,.125,.25,.5,1.,2.,4.,8.,16.)
ELEMENTS = (5,6,7,8,9,14,15,16,17,34,35,53)
HARMONIC = np.r_[0.,np.cumsum(1/np.arange(1,26,dtype=float))]
REPORT = {'status':'RUNNING','own_independent_calculation':True,
          'external_review':False,'confirmation_access':False,'network_training':False,
          'hashes_verified':0,'rankings_recalculated':0,'ci_columns_recalculated':0}
START = time.monotonic()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(8*1024*1024),b''):
            h.update(block)
    return h.hexdigest()

def verify(path, expected):
    assert digest(path) == expected, ('hash mismatch', str(path))
    REPORT['hashes_verified'] += 1

def load(path):
    with np.load(path,allow_pickle=False) as handle:
        return {key:handle[key] for key in handle.files}

def same(a,b,atol=2e-12):
    assert np.allclose(a,b,atol=atol,rtol=0), ('numerical mismatch',np.max(np.abs(np.asarray(a)-b)))

def progress(event):
    print(json.dumps({'event':event,'seconds':round(time.monotonic()-START,2)}),flush=True)

def metrics(ids, scores, target):
    """Harmonic-prefix tie metric and independent pairwise operational rank."""
    REPORT['rankings_recalculated'] += 1
    where = np.nonzero(ids==target)[0]
    value = np.zeros(7)
    if not len(where):
        return value,0
    assert len(where)==1
    truth = float(scores[where[0]])
    better = int(np.count_nonzero(scores > truth+1e-6))
    tied = int(np.count_nonzero(np.abs(scores-truth)<=1e-6))
    assert tied>0
    value[0] = (HARMONIC[min(25,better+tied)]-HARMONIC[min(25,better)])/tied
    value[1:6] = [min(tied,max(0,k-better))/tied for k in (1,3,25,100,1000)]
    rank = 1+int(np.count_nonzero((scores>truth)|((scores==truth)&(ids<target))))
    value[6] = rank==1
    return value,rank

def ranking(features,q,arm,weight):
    if weight==0:
        lo,hi=features['base_offsets'][q:q+2]
        return features['base_ids'][lo:hi],features['base_scores'][lo:hi]
    lo,hi = features['offsets'][q:q+2]
    col = 4 if arm=='permuted_counts' else ARMS.index(arm)
    combined = features['fp'][lo:hi] - weight*features['scale'][q]*features['penalties'][lo:hi,col]
    by_key = {}
    for key,score in zip(features['keys'][lo:hi].tolist(),combined.tolist()):
        if key not in by_key or score>by_key[key]:
            by_key[key]=score
    ids=np.array(sorted(by_key),dtype=np.int32)
    return ids,np.array([by_key[int(k)] for k in ids],dtype=float)

def guard(values,baseline,rare):
    return values[:,3].mean()>=baseline[:,3].mean()-.005 and (
        rare.sum()<20 or values[rare,0].mean()>=baseline[rare,0].mean()-.02)

def confidence(deltas,groups):
    """Cluster multiplicities, rather than indexing and summing duplicate rows."""
    if deltas.ndim==1:
        deltas=deltas[:,None]
    labels,codes=np.unique(groups,return_inverse=True)
    counts=np.bincount(codes)
    sums=np.column_stack([np.bincount(codes,weights=column) for column in deltas.T])
    rng=np.random.default_rng(36036)
    draws=[]
    for _ in range(50):
        samples=rng.integers(len(labels),size=(100,len(labels)))
        multiplicities=np.stack([np.bincount(row,minlength=len(labels)) for row in samples])
        draws.append((multiplicities@sums)/(multiplicities@counts)[:,None])
    REPORT['ci_columns_recalculated']+=deltas.shape[1]
    return np.percentile(np.concatenate(draws),[2.5,97.5],axis=0).T

def prediction_file(panel,model,kind='properties'):
    prefix='best_internal' if panel=='development' else 'epoch07' if model=='acquisition' else 'epoch08'
    return R34/f'evaluation/{panel}/{prefix}_{model}_{kind}.npy'

def raw_replay(panel,features,catalog,counts,fp,stats):
    observed=load(R35/f'inputs/{panel}_observed.npz')
    predicted={model:np.load(prediction_file(panel,model),mmap_mode='r') for model in ('pretrained','acquisition','scratch')}
    logits=np.load(prediction_file(panel,'pretrained','logits'),mmap_mode='r')
    pairs=np.load(R34/f'inputs/{panel}_pairs.npy')
    instruments=np.load(R32/'data/instrument.npy',mmap_mode='r')[pairs]
    active=[j for j in range(12) if stats['property_active'][j] and stats['property_positive_count'][j]>=100]
    assert [ELEMENTS[j] for j in active]==[6,7,8,9,15,16,17,35,53]
    mu=stats['property_mean']; sd=stats['property_std']
    # Rebuild the complete label-free permutation independently.
    buckets={}
    for q in range(len(pairs)):
        signature=tuple(sorted(zip(observed['adduct'][q].tolist(),instruments[q].tolist())))
        key=(math.floor(float(np.median(observed['neutral'][q]))/2),signature)
        buckets.setdefault(key,[]).append(q)
    permutation=np.arange(len(pairs))
    for bucket in buckets.values():
        order=sorted(bucket,key=lambda q:hashlib.sha256(f'R36-permute|{panel}|{q}'.encode()).hexdigest())
        for i,q in enumerate(order):
            permutation[q]=order[i-1]
    assert np.array_equal(permutation,features['permutation'])
    rng=np.random.default_rng(363636)
    max_fp=0.; max_penalty=0.; examples=0
    masses=catalog.mass.to_numpy(float)
    for q in rng.choice(len(pairs),48,replace=False):
        lo,hi=features['offsets'][q:q+2]
        # Scan the entire catalogue for sampled queries; no searchsorted reuse.
        candidate_mask=np.zeros(len(catalog),bool)
        for neutral,precursor in zip(observed['neutral'][q],observed['precursor'][q]):
            candidate_mask |= (masses>=neutral-precursor*20e-6)&(masses<=neutral+precursor*20e-6)
        assert np.array_equal(np.nonzero(candidate_mask)[0],features['rep_ids'][lo:hi])
        blo,bhi=features['base_offsets'][q:q+2]
        base=features['base_scores'][blo:bhi]
        scale=max(1.,float(np.percentile(base,75)-np.percentile(base,25))) if len(base)>1 else 1.
        same(scale,features['scale'][q])
        for pos in rng.choice(np.arange(lo,hi),min(12,hi-lo),replace=False):
            rep=int(features['rep_ids'][pos]);bits=np.unpackbits(np.asarray(fp[rep]))
            raw=math.fsum(float(logits[q,k]) for k in np.nonzero(bits)[0])
            max_fp=max(max_fp,abs(raw-float(features['fp'][pos])))
            penalties=[]
            for model,donor in [('pretrained',q),('acquisition',q),('scratch',q),('pretrained',int(permutation[q]))]:
                losses=[]
                for j in active:
                    target=(math.log1p(int(counts[rep,j]))-mu[j])/sd[j]
                    estimate=max(float(predicted[model][donor,j]),-mu[j]/sd[j])
                    delta=abs(target-estimate)
                    losses.append(delta*delta/2 if delta<=1 else delta-.5)
                penalties.append(math.fsum(losses)/len(losses))
            ppm=min(abs(masses[rep]-neutral)/precursor*1e6 for neutral,precursor in zip(observed['neutral'][q],observed['precursor'][q]))
            penalties.insert(3,(ppm/20)**2)
            max_penalty=max(max_penalty,float(np.max(np.abs(penalties-features['penalties'][pos]))))
            examples+=1
    assert max_fp<1e-8 and max_penalty<1e-10
    REPORT.setdefault('raw_feature_replay',{})[panel]={'queries':48,'representations':examples,
        'max_fp_error':max_fp,'max_penalty_error':max_penalty,'full_window_scan':True,'all_permutation_entries_equal':True}

def run():
    freeze=read(HERE/'RUN_FREEZE.json')
    for path,expected in freeze['files'].items():
        verify(ROOT/path,expected)
    final=read(HERE/'RESULTS.json');state=read(HERE/'state.json')
    verify(HERE/'RESULTS.json',state['results_sha256'])
    verify(HERE/'RUN_FREEZE.json',state['freeze_sha256'])
    selected=read(HERE/'selection/selection.json')
    assert final['selection']==selected
    verify(HERE/'selection/calibration_A_metrics.npz',selected['metrics_sha256'])
    cm=read(HERE/'inputs/counts_manifest.json')
    verify(HERE/'inputs/atom_counts.npy',cm['sha256'])
    catalog=pd.read_parquet(R35/'catalogue/representations.parquet',columns=['key','smiles','mass'])
    counts=np.load(HERE/'inputs/atom_counts.npy',mmap_mode='r')
    fp=np.load(R35/'catalogue/fingerprints.npy',mmap_mode='r')
    stats=read(R34/'inputs/target_statistics.json')
    for q in np.random.default_rng(3636).choice(len(catalog),512,replace=False):
        molecule=Chem.MolFromSmiles(catalog.smiles.iloc[q]);assert molecule is not None
        census=Counter(atom.GetAtomicNum() for atom in molecule.GetAtoms())
        assert np.array_equal(counts[q],[census[element] for element in ELEMENTS])
    REPORT['public_count_rows_recounted']=512
    keys=read(R35/'ranking/identity_keys.json'); lookup={key:i for i,key in enumerate(keys)}
    internal=pd.read_parquet(HERE/'inputs/internal_roster.parquet')
    parts=np.array([int(hashlib.sha256(('R36-A-B|'+str(scaffold)).encode()).hexdigest(),16)%2 for scaffold in internal.scaffold_group])
    assert np.array_equal(parts,internal.selection_part)
    assert not (set(internal.scaffold_group[parts==0])&set(internal.scaffold_group[parts==1]))
    assert (parts==0).sum()==2095 and (parts==1).sum()==2001
    identities=pd.read_parquet(R32/'data/training_identities.parquet')
    fit=identities.iloc[np.load(R34/'inputs/fit_ids.npy')]
    assert not (set(fit.scaffold_group)&set(internal.scaffold_group))
    progress('PINS_COUNTS_SPLIT_PASS')
    features=load(HERE/'features/internal.npz')
    raw_replay('internal',features,catalog,counts,fp,stats)
    grid=load(HERE/'selection/calibration_A_metrics.npz')
    rows=np.flatnonzero(parts==0);assert np.array_equal(rows,grid['rows'])
    target=np.array([lookup.get(k,-1) for k in internal.key]);rare=internal.rare.to_numpy(bool)[rows]
    winner='baseline';winning_mrr=float(grid['baseline'][:,0].mean());chosen={}
    simplicity=('baseline','mass_distance','acquisition_counts','scratch_counts','spectral_counts')
    for arm in ARMS:
        best=0
        for wi,weight in enumerate(WEIGHTS):
            actual=np.array([metrics(*ranking(features,int(q),arm,weight),int(target[q]))[0] for q in rows])
            same(actual,grid[arm][wi])
            if wi==0:
                same(actual,grid['baseline'])
            eligible=guard(actual,grid['baseline'],rare)
            if eligible and actual[:,0].mean()>grid[arm][best,:,0].mean()+1e-8:
                best=wi
        if grid[arm][best,:,0].mean()-grid['baseline'][:,0].mean()<.002:
            best=0
        chosen[arm]=WEIGHTS[best]; mrr=float(grid[arm][best,:,0].mean())
        if chosen[arm]>0 and (mrr>winning_mrr+1e-8 or (abs(mrr-winning_mrr)<=1e-8 and simplicity.index(arm)<simplicity.index(winner))):
            winner=arm;winning_mrr=mrr
    assert chosen==selected['weights'] and winner==selected['winner']
    REPORT['selection_reproduced']={'weights':chosen,'winner':winner,'A_n':len(rows),'method_selected_at_grid_boundary':chosen[winner]==max(WEIGHTS)}
    progress('A_SELECTION_ALL_GRID_RANKINGS_PASS')
    timeline=[freeze['utc'],selected['utc']]
    for phase,panel in [('internal_B','internal'),('development','development')]:
        if panel=='development':
            del features
            features=load(HERE/'features/development.npz')
            raw_replay(panel,features,catalog,counts,fp,stats)
            roster=identities.iloc[np.load(R34/'inputs/development_ids.npy')].reset_index(drop=True)
            gate=read(HERE/'selection/gate_B_passed.json')
            verify(HERE/'selection/selection.json',gate['selection_sha256'])
            verify(HERE/'evaluation/internal_B/results.json',gate['internal_B_sha256'])
            timeline.append(gate['utc'])
        else:
            roster=internal
        feature_manifest=read(HERE/f'features/{panel}.json')
        verify(HERE/f'features/{panel}.npz',feature_manifest['sha256'])
        manifest=read(HERE/f'predictions/{phase}/manifest.json')
        verify(HERE/'selection/selection.json',manifest['selection_sha256'])
        label_join=read(HERE/f'evaluation/{phase}/label_join.json')
        verify(HERE/f'predictions/{phase}/manifest.json',label_join['predictions_sha256'])
        result=read(HERE/f'evaluation/{phase}/results.json')
        assert final[phase]==result
        if panel=='development':timeline.append(feature_manifest['utc'])
        timeline.extend([manifest['utc'],label_join['utc'],result['utc']])
        target=np.array([lookup.get(k,-1) for k in roster.key])
        per={}
        for arm,weight in manifest['weights'].items():
            prediction_path=HERE/f'predictions/{phase}/{arm}.npz'
            verify(prediction_path,manifest['files'][arm+'.npz'])
            prediction=load(prediction_path); rows=prediction['rows']
            saved=load(HERE/f'evaluation/{phase}/{arm}_per_query.npz')
            actual=[];ranks=[];pools=[]
            for j,q in enumerate(rows):
                ids,scores=ranking(features,int(q),arm,weight)
                order=np.lexsort((ids,-scores));lo,hi=prediction['offsets'][j:j+2]
                assert np.array_equal(ids[order],prediction['ids'][lo:hi])
                same(scores[order],prediction['scores'][lo:hi])
                v,rank=metrics(ids,scores,int(target[q]));actual.append(v);ranks.append(rank);pools.append(len(ids))
            actual=np.array(actual);per[arm]=actual
            same(actual,saved['metrics']);assert np.array_equal(ranks,saved['operational_rank'])
            assert np.array_equal(pools,saved['pool_size'])
            rare=roster.rare.to_numpy(bool)[rows]
            same(actual.mean(0),[result['arms'][arm]['metrics'][name] for name in NAMES])
            same(actual[rare].mean(0),[result['arms'][arm]['rare'][name] for name in NAMES])
        original=load(R35/f'results/{panel}_union_20_pretrained_per_query.npz')
        same(per['baseline'],original['metrics'][rows])
        groups=roster.scaffold_group.to_numpy()[rows]
        all_deltas=[]; saved_ci=[]
        for arm in (*ARMS,'permuted_counts'):
            for name,col in [('mrr25',0),('top1',1),('recall25',3)]:
                delta=per[arm][:,col]-per['baseline'][:,col]
                same(delta.mean(),result['vs_baseline'][arm][name]['delta'])
                all_deltas.append(delta);saved_ci.append(result['vs_baseline'][arm][name]['ci95'])
        for arm in ('acquisition_counts','mass_distance','scratch_counts'):
            delta=per['spectral_counts'][:,0]-per[arm][:,0]
            same(delta.mean(),result['spectral_vs_controls'][arm]['delta_mrr25'])
            all_deltas.append(delta);saved_ci.append(result['spectral_vs_controls'][arm]['ci95'])
        same(confidence(np.column_stack(all_deltas),groups),saved_ci)
        changed=features['permutation'][rows]!=rows
        diff=per['spectral_counts'][changed,0]-per['permuted_counts'][changed,0]
        same(diff.mean(),result['placebo']['delta_mrr25'])
        same(confidence(diff,groups[changed])[0],result['placebo']['ci95'])
        assert result['placebo']['changed_queries']==int(changed.sum())
        assert guard(per[winner],per['baseline'],rare) and result['gate_pass']
        assert result['winner_delta']['ci95'][0]>0
        REPORT.setdefault('panels',{})[phase]={'queries':len(rows),'baseline_metrics_match_R35':True,
            'frozen_rankings_replayed':len(rows)*len(per),'gate_pass':True,'placebo_changed':int(changed.sum())}
        progress(phase.upper()+'_METRICS_CIS_PASS')
    assert timeline==sorted(timeline)
    REPORT['temporal_order_verified']=timeline
    verify(HERE/'RESULTS.json',state['results_sha256'])
    REPORT.update(status='PASS',seconds=time.monotonic()-START,
                  utc=datetime.now(timezone.utc).isoformat(),review_code_sha256=digest(__file__))

if __name__=='__main__':
    output=HERE/'checks/review.json'
    assert not output.exists(),'Do not overwrite a completed audit'
    try:
        run()
    except Exception as exc:
        REPORT.update(status='FAILED',error=repr(exc),seconds=time.monotonic()-START)
        raise
    finally:
        output.write_text(json.dumps(REPORT,indent=2,allow_nan=False),encoding='utf8')
        print(json.dumps({k:v for k,v in REPORT.items() if k not in ('temporal_order_verified','raw_feature_replay')}),flush=True)
