"""Independent post-run reconstruction, source preservation, and identity checks."""
from common import *
import sys,time
sys.path.insert(0,str(ROOT/'tools'))
from metric_key import metric_key

def main():
    start=time.monotonic();freeze=read(HERE/'results/predictions_freeze.json');manifest=read(HERE/'inputs/manifest.json');run=read(HERE/'run_manifest.json')
    for rel,digest in freeze['hashes'].items():assert sha(HERE/rel)==digest,rel
    for rel,digest in manifest['source_pins'].items():assert sha(ROOT/rel)==digest,rel
    for name,digest in manifest['input_hashes'].items():assert sha(HERE/'inputs'/name)==digest,name
    for rel,digest in run['code_hashes'].items():assert sha(HERE/rel)==digest,rel
    assert sha(HERE/'PROTOCOL.txt')==manifest['protocol_sha256']==run['protocol_sha256']
    r20=ROOT/'experiments/r20_individual_blind200';r10=ROOT/'experiments/r10_r8_confirmation_0479_gpu'
    old=read(r20/'final_freeze.json')
    for rel,digest in old['hashes'].items():assert sha(r20/rel)==digest,rel
    with np.load(HERE/'results/features.npz') as z:feat=z['features'];ctrl=z['control'];pairq=z['pair_q'];pairc=z['pair_c']
    with np.load(HERE/'results/rankings.npz') as z:pred=z['predictions'];methods=z['methods'].tolist()
    with np.load(HERE/'results/metric_arrays.npz') as z:rr=z['rr']
    index=read(HERE/'results/rankings_index.json');mols=read(HERE/'inputs/molecules.json');queries=read(HERE/'inputs/queries.json');evaluation=read(HERE/'results/evaluation.json');byq={q['id']:i for i,q in enumerate(queries)}
    np.testing.assert_array_equal(feat[:,[0,1,4,5,6,7,8,9,10,11]],ctrl[:,[0,1,4,5,6,7,8,9,10,11]])
    covered=0
    for p in sorted((HERE/'results/chunks').glob('*.npz')):
        with np.load(p) as z:
            a=int(z['start']);b=int(z['stop']);assert a==covered
            np.testing.assert_array_equal(feat[a:b],z['features']);np.testing.assert_array_equal(ctrl[a:b],z['control']);covered=b
    assert covered==len(feat)==17620
    cat={m['smiles']:m['key'] for m in read(ROOT/'experiments/r6_multiview_transfer_gpu/upload/molecules.json')};external=read(r10/'post_run_candidate_keys.json')
    keys=[external[m['smiles']] if m['smiles'] in external else cat[m['smiles']] for m in mols]
    changed=set(int(c) for i in range(len(pred)) for c in pred[i,:,0] if c>=0 and c!=pred[i,0,0])
    for j,c in enumerate(sorted(changed),1):
        assert metric_key(mols[c]['smiles'])==keys[c]
        if j%500==0:print('Changed-choice identity audit',j,'/',len(changed),flush=True)
    answer20=read(r20/'sealed/answer_key.json');truth={'R20:'+mid:a['key'] for mid,a in answer20.items()}
    for split in ('calibration','confirmation'):
        for a in read(r10/f'upload/{split}_labels.json'):truth['R10:'+a['molecule_id']]=a['key']
    ranks_checked=0
    for i,entry in enumerate(index):
        qi=byq[entry['query_id']];cs=entry['base_candidate_ids'];lookup={int(pairc[j]):j for j in np.flatnonzero(pairq==qi)};rs=[lookup[c] for c in cs];f=feat[rs];control=ctrl[rs]
        def combined(a,drop=None):
            result=[]
            for row in a:
                weights=[.4,.25,.25,.1 if row[11]>0 else 0.]
                if drop is not None:weights[drop]=0.
                result.append(sum(w*row[k] for w,k in zip(weights,[1,2,3,4]))/sum(weights))
            return result
        signals={name:f[:,j].tolist() for j,name in enumerate(['coverage','quality','root_loss','nested_loss','cross_view'])}
        signals['connected']=combined(f);signals['connected_mass']=[a*b for a,b in zip(signals['connected'],f[:,5])];signals['scrambled_graph']=combined(control)
        for name,drop in [('without_root',1),('without_nested',2),('without_cross',3)]:signals[name]=combined(f,drop)
        shuffled=signals['connected'][:]
        for formula in sorted({mols[c]['formula'] for c in cs}):
            members=[k for k,c in enumerate(cs) if mols[c]['formula']==formula and mols[c]['supported']]
            if len(members)<2:continue
            rng=np.random.default_rng(seed('21078:'+entry['query_id']+':'+entry['arm']+':'+formula));perm=rng.permutation(members)
            for k,v in zip(members,perm):shuffled[k]=signals['connected'][v]
        signals['within_formula_shuffle']=shuffled
        for j,name in enumerate(methods):
            expected=cs[:]
            if name!='base' and not entry['protected']:
                signal,weight=name.split('@');weight=float(weight);v=signals[signal];slots=[k for k,c in enumerate(cs) if mols[c]['supported']]
                aux=sorted(slots,key=lambda k:(-v[k],k));rank={k:n+1 for n,k in enumerate(aux)}
                order=sorted(slots,key=lambda k:(-((1-weight)/(4+k)+weight/(3+rank[k])),k))
                for target,source in zip(slots,order):expected[target]=cs[source]
            observed=[int(c) for c in pred[i,j] if c>=0];assert observed==expected,(i,name)
            result=next((1/(k+1) for k,c in enumerate(observed) if keys[c]==truth[entry['query_id']]),0.)
            assert abs(result-rr[i,j])<1e-12
            ranks_checked+=1
    # Paired bootstrap independently reconstructed from per-scaffold raw differences.
    rows=read(HERE/'results/metric_rows.json');bootstrap_checks=0
    for name,panel in evaluation['panels'].items():
        if name.startswith('R20'):ix=[i for i,r in enumerate(rows) if r['arm']==name.split('_')[1]]
        else:ix=[i for i,r in enumerate(rows) if r['historical_split']==('calibration' if 'calibration' in name else 'confirmation')]
        for method,mm in panel['metrics'].items():
            v=rr[ix,methods.index(method)];assert int((v==1).sum())==mm['top1'] and abs(v.mean()-mm['mrr25'])<1e-12
        for contrast,record in panel['contrasts'].items():
            method,other=contrast.split('_minus_');d=rr[ix,methods.index(method)]-rr[ix,methods.index(other)]
            labels=sorted(set(rows[i]['scaffold'] for i in ix));ds=[d[[rows[i]['scaffold']==s for i in ix]] for s in labels];sums=np.array([a.sum() for a in ds]);counts=np.array([len(a) for a in ds]);rng=np.random.default_rng(21091)
            draw=rng.integers(0,len(labels),(5000,len(labels)));ci=np.percentile(sums[draw].sum(1)/counts[draw].sum(1),[2.5,97.5])
            np.testing.assert_allclose(ci,record['exploratory_scaffold_ci95'],atol=1e-12,rtol=0);bootstrap_checks+=1
    report=dict(status='PASS_RETROSPECTIVE_PILOT_NOT_CONFIRMATION',utc=utc(),source_pin_checks=len(manifest['source_pins']),old_R20_frozen_artifacts_preserved=len(old['hashes']),ranking_and_case_metric_reconstructions=ranks_checked,changed_choice_unique_identities_normalized=len(changed),bootstrap_contrasts_recomputed=bootstrap_checks,chunk_rows_reconciled=covered,control_preserves_coverage_quality_crossview=True,unsupported_slots_and_protected_queries_preserved=True,all_baseline_metrics_reproduced=True,seconds=time.monotonic()-start,code_sha256=sha(Path(__file__)),evaluation_sha256=sha(HERE/'results/evaluation.json'))
    save(HERE/'results/audit.json',report);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
