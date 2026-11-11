"""Fixed label-free ranking diagnostics. Freeze before retrospective evaluation."""
from common import *

def composite(f,drop=None):
    weights=np.tile([.4,.25,.25,.1],(len(f),1))
    weights[f[:,11]==0,3]=0
    if drop is not None:weights[:,drop]=0
    return (f[:,[1,2,3,4]]*weights).sum(1)/weights.sum(1)

def reorder(candidates,values,supported,weight,protected):
    if protected or not len(candidates):return candidates[:]
    slots=[i for i,c in enumerate(candidates) if supported[c]]
    research=sorted(slots,key=lambda i:(-float(values[i]),i))
    ranks={i:j+1 for j,i in enumerate(research)}
    scores={i:(1-weight)/(4+i)+weight/(3+ranks[i]) for i in slots}
    chosen=sorted(slots,key=lambda i:(-scores[i],i));out=candidates[:]
    for to,src in zip(slots,chosen):out[to]=candidates[src]
    return out

def main():
    assert read(HERE/'state.json')['status']=='FEATURES_COMPLETE_AWAITING_DIAGNOSTIC'
    assert not (HERE/'results/predictions_freeze.json').exists()
    with np.load(HERE/'results/features.npz') as z:f=z['features'];control=z['control'];pairq=z['pair_q'];pairc=z['pair_c'];names=z['feature_names'].tolist()
    assert names==['coverage','quality','root_loss','nested_loss','cross_view','direct_fraction','water_fraction','ambiguity','assignment_truncation','window_truncation','retained_intensity','comparable_views']
    molecules=read(HERE/'inputs/molecules.json');queries=read(HERE/'inputs/queries.json');by={m['smiles']:i for i,m in enumerate(molecules)};support={i:m['supported'] for i,m in enumerate(molecules)}
    blocks=['coverage','quality','root_loss','nested_loss','cross_view','connected','connected_mass','scrambled_graph','within_formula_shuffle','without_root','without_nested','without_cross']
    methods=['base']+[f'{block}@{weight:.2f}' for block in blocks for weight in (.2,.1,1.)]
    predictions=[];index=[];summary=[];permutation_queries=0
    for qi,query in enumerate(queries):
        ix=np.flatnonzero(pairq==qi);lookup={int(pairc[j]):j for j in ix}
        for arm,smiles in query['rankings'].items():
            cs=[by[s] for s in smiles];rows=[lookup[c] for c in cs];a=f[rows];sc=control[rows]
            values={name:a[:,j] for j,name in enumerate(blocks[:5])}
            values.update(connected=composite(a),connected_mass=composite(a)*a[:,5],scrambled_graph=composite(sc),without_root=composite(a,1),without_nested=composite(a,2),without_cross=composite(a,3))
            shuffled=values['connected'].copy();groups={molecules[c]['formula'] for c in cs}
            for formula in sorted(groups):
                members=[j for j,c in enumerate(cs) if molecules[c]['formula']==formula and support[c]]
                if len(members)<2:continue
                rng=np.random.default_rng(seed('21078:'+query['id']+':'+arm+':'+formula));shuffled[members]=shuffled[rng.permutation(members)]
            permutation_queries+=int(not np.array_equal(shuffled,values['connected']))
            values['within_formula_shuffle']=shuffled
            protected=query['protected'] or not query['views']
            result=[cs]+[reorder(cs,values[block],support,weight,protected) for block in blocks for weight in (.2,.1,1.)]
            assert len(result)==len(methods)
            for ranking in result:
                assert sorted(ranking)==sorted(cs) and len(ranking)<=25
                for pos,c in enumerate(cs):
                    if not support[c]:assert ranking[pos]==c
                if protected:assert ranking==cs
            predictions.append([ss+[-1]*(25-len(ss)) for ss in result])
            index.append(dict(query_id=query['id'],arm=arm,protected=protected,candidates=len(cs),supported=sum(support[c] for c in cs),base_candidate_ids=cs))
        summary.append(dict(query_id=query['id'],candidate_pairs=len(ix),supported=sum(support[int(c)] for c in pairc[ix]),comparable_views=int(f[ix,11].max()) if len(ix) else 0,mean_assignment_truncation=float(f[ix,8].mean()) if len(ix) else 0,mean_window_truncation=float(f[ix,9].mean()) if len(ix) else 0))
    predictions=np.array(predictions,np.int32)
    assert len(index)==912 and predictions.shape==(912,len(methods),25)
    np.savez_compressed(HERE/'results/rankings.npz',predictions=predictions,methods=methods)
    save(HERE/'results/rankings_index.json',index);save(HERE/'results/feature_diagnostics.json',dict(queries=summary,within_formula_permutation_changed_queries=permutation_queries,unsupported_unique=sum(not m['supported'] for m in molecules),candidate_pairs=len(f)))
    files=[HERE/'PROTOCOL.txt',HERE/'inputs/manifest.json',HERE/'run_manifest.json',HERE/'checks/cpu_contracts.json',HERE/'checks/gpu_preflight.json',HERE/'results/features.npz',HERE/'results/rankings.npz',HERE/'results/rankings_index.json',HERE/'results/feature_diagnostics.json',*HERE.glob('*.py')]
    freeze=dict(status='FROZEN_RETROSPECTIVE_DIAGNOSTICS',utc=utc(),labels_read=False,new_confirmation=False,primary='connected@0.20',negative_controls=['scrambled_graph@0.20','within_formula_shuffle@0.20'],standalone_signals='Weight1.00 are diagnostic signal-only rankings; not selected for adoption.',hashes={str(p.relative_to(HERE)).replace('\\','/'):sha(p) for p in files})
    save(HERE/'results/predictions_freeze.json',freeze);print('R21 rankings frozen',predictions.shape,flush=True)

if __name__=='__main__':main()
