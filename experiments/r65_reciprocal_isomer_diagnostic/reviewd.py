"""Independent metric arithmetic and pairing checks, same agent, no training."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from commond import *
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def loadnpz(path):
    with np.load(path) as z:return {k:z[k] for k in z.files}

def main():
    assert not(D/'REVIEW_AUDIT.json').exists()
    prepared=c.read(D/'PREPARED.json');freeze=c.read(D/'SCORE_FREEZE.json');res=c.read(D/'RESULTS.json')
    for n,h in prepared['files'].items():assert c.sha(c.ROOT/n)==h,n
    for n,h in freeze['files'].items():assert c.sha(D/n)==h,n
    assert prepared['utc']<c.read(D/'STARTED.json')['utc']<c.read(D/'PREFLIGHT.json')['utc']<freeze['utc']<res['utc']
    assert c.sha(D/'per_case.csv')==res['per_case_sha256']
    assert res['blind_identification'] is False and res['labels_used_to_choose_pairs'] is True
    cases=pd.read_parquet(D/'cases.parquet');pair=pd.read_parquet(D/'pairs.parquet');ids=pd.read_parquet(D/'identities.parquet')
    bundle=loadnpz(D/'cases.npz');views=np.load(D/'query_views.npy');override=np.load(D/'query_condition_override.npy');mask=np.load(D/'query_override_mask.npy')
    arr=loadnpz(D/'scores.npz');fp=np.load(D/'fingerprints.npy');logits=np.load(D/'query_logits.npy',mmap_mode='r')
    conditions=np.load(c.R32/'data/conditions.npy',mmap_mode='r');mols=np.load(c.R32/'data/molecule.npy',mmap_mode='r')
    roles=np.load(c.R34/'inputs/identity_role.npy');ad=np.load(c.R32/'data/adduct.npy',mmap_mode='r');ins=np.load(c.R32/'data/instrument.npy',mmap_mode='r')
    for column in ('pair','qa','qb','query_a','query_b'):assert np.array_equal(bundle[column],cases[column])
    assert np.array_equal(bundle['setting'],cases.setting.map({'native':0,'matched':1,'shared':2}))
    base_margin_error=0.;prior_error=0.
    for row in cases.itertuples():
        p=pair.iloc[int(row.pair)];ia=ids.iloc[int(row.qa)];ib=ids.iloc[int(row.qb)]
        assert ia.formula==ib.formula==p.formula and ia.identity_group!=ib.identity_group
        assert ia.connectivity_key!=ib.connectivity_key and not np.array_equal(fp[row.qa],fp[row.qb])
        assert roles[ia.array_identity]==roles[ib.array_identity]==2
        va=views[row.query_a];vb=views[row.query_b];va=va[va>=0];vb=vb[vb>=0]
        assert (mols[va]==ia.array_identity).all() and (mols[vb]==ib.array_identity).all()
        if row.setting in ('matched','shared'):
            assert len(va)==len(vb)==1 and va[0]==p.row_a and vb[0]==p.row_b
            assert ad[va[0]]==ad[vb[0]] and ins[va[0]]==ins[vb[0]]
        if row.setting=='shared':
            assert mask[row.query_a] and mask[row.query_b]
            expected=(conditions[va[0]]+conditions[vb[0]])*.5
            assert np.array_equal(override[row.query_a],expected) and np.array_equal(override[row.query_b],expected)
        else:assert not mask[row.query_a] and not mask[row.query_b]
        delta=np.unpackbits(fp[row.qa]).astype(float)-np.unpackbits(fp[row.qb]).astype(float)
        ma=float(np.asarray(logits[row.query_a],float)@delta);mb=-float(np.asarray(logits[row.query_b],float)@delta)
        value=arr['frozen'][row.case]
        base_margin_error=max(base_margin_error,abs(ma-(value[0,0]-value[0,1])),abs(mb-(value[1,1]-value[1,0])))
    assert base_margin_error<1e-6,base_margin_error
    table=pd.read_csv(D/'per_case.csv');assert len(table)==len(cases)*13 and not table.duplicated(['case','arm']).any()
    metric_error=0.
    for name,scores in arr.items():
        m0=scores[:,0,0]-scores[:,0,1];m1=scores[:,1,1]-scores[:,1,0]
        v0=(m0>1e-6).astype(float)+.5*(abs(m0)<=1e-6);v1=(m1>1e-6).astype(float)+.5*(abs(m1)<=1e-6)
        expected={'both_correct':((m0>1e-6)&(m1>1e-6)).astype(float),'direction_accuracy':(v0+v1)/2,
            'any_tie':((abs(m0)<=1e-6)|(abs(m1)<=1e-6)).astype(float),
            'same_preference':(((m0>1e-6)&(m1< -1e-6))|((m1>1e-6)&(m0< -1e-6))).astype(float),
            'reciprocal_margin':m0+m1}
        old=table[table.arm==name].sort_values('case')
        for column,value in expected.items():metric_error=max(metric_error,float(abs(old[column].to_numpy()-value).max()))
    for seed in SEEDS:
        assert np.array_equal(arr[f'swap_{seed}'],arr['frozen']+(arr[f'query_{seed}']-arr['frozen'])[:,::-1,:])
        residual=arr[f'prior_{seed}']-arr['frozen'];prior_error=max(prior_error,float(abs(residual[:,0]-residual[:,1]).max()))
    assert prior_error<1e-6
    metric_columns=['both_correct','direction_accuracy','same_preference','any_tie','reciprocal_margin','correction_specific_margin']
    for kind in ('query','prior','swap'):
        expect=table[table.arm.isin([f'{kind}_{s}' for s in SEEDS])].groupby('case')[metric_columns].mean().sort_index()
        actual=table[table.arm==f'mean_{kind}'].set_index('case').sort_index()[metric_columns]
        metric_error=max(metric_error,float(abs(expect.to_numpy()-actual.to_numpy()).max()))
    assert metric_error<1e-10,metric_error
    selection=cases.merge(pair[['pair','matched_tims','formula']],on='pair',validate='many_to_one')
    primary=selection[(selection.setting=='shared')&selection.matched_tims]
    summary={}
    for name in ('frozen','mean_prior','mean_query','mean_swap'):
        part=table[(table.arm==name)&table.case.isin(primary.case)]
        exact=part.groupby('formula')[metric_columns].mean().mean()
        expected=res['reports'][f'primary_shared_tims/{name}']['formula_weighted']
        assert max(abs(exact[m]-expected[m]) for m in metric_columns)<1e-10
        summary[name]={m:float(exact[m]) for m in ('both_correct','direction_accuracy','same_preference')}
    out=dict(status='PASS_PAIRING_CONDITIONS_PRIOR_CANCELLATION_AND_METRIC_REPLAY',utc=c.utc(),
        cases=len(cases),metric_rows=len(table),primary_pairs=len(primary),all_development_role2=True,
        baseline_margin_replay_error=base_margin_error,metric_replay_error=metric_error,prior_query_invariance_error=prior_error,
        shared_condition_replay=True,swapped_residual_replay=True,source_hashes_verified=True,
        primary_summary=summary,review_script_sha256=c.sha(Path(__file__)),results_sha256=c.sha(D/'RESULTS.json'),
        independent_reviewer=False,no_training=True,no_reserved_evaluation=True)
    c.save(D/'REVIEW_AUDIT.json',out);cycle('COMPLETE_REVIEWED',scientific_status=res['decision'])
    print(c.c.json.dumps(out),flush=True)

if __name__=='__main__':main()
