"""Independent E180-H census and held-fold audit; metadata only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import shutil
import pandas as pd,pyarrow as pa
from rdkit import Chem,DataStructs,RDLogger
from rdkit.Chem import rdFingerprintGenerator
pa.set_cpu_count(1);pa.set_io_thread_count(1);RDLogger.DisableLog('rdApp.*')
def main():
    start=time.monotonic();assert not (HERE/'results/survey.json').exists()
    review=ROOT/'research/claude_parallel_r25_validation';inputs=read(review/'counts_holdout_folds.json')['inputs'];evidence=read(review/'EVIDENCIA.json')
    pins={}
    for name,key in [('structures.parquet','structures_parquet'),('split.parquet','split_parquet')]:
        p=Path(inputs[key]);expected=next(r['sha256'] for r in evidence['sources_public'] if r['file']==name)
        assert sha(p)==expected;dst=HERE/'sources'/name
        if dst.exists():assert sha(dst)==expected
        else:shutil.copyfile(p,dst)
        pins[name]=expected
    published=read(HERE/'sources/MANIFEST_FIVEFOLD.json')
    for name in ('check_inputs_fold1.json','make_split.py'):
        expected=next(x['sha256'] for x in published['files'] if x['file']==name)
        assert sha(HERE/'sources'/name)==expected;pins[name]=expected
    f=pd.read_parquet(HERE/'sources/structures.parquet');assert f.groupby('scorer_key').fold_identity.nunique().max()==1
    np_groups=set(f.loc[f.libs.astype(str).str.contains('enveda-np-examples'),'identity_group'])
    raw=f.drop_duplicates('inchikey14');actual=dict(structures_total=len(raw),excluded_np_structure_rows=int(raw.identity_group.isin(np_groups).sum()),
        excluded_fold_structure_rows=int(((raw.fold_identity==1)&~raw.identity_group.isin(np_groups)).sum()),
        training_structure_rows=int(((raw.fold_identity!=1)&~raw.identity_group.isin(np_groups)).sum()))
    documented=read(HERE/'sources/check_inputs_fold1.json')
    assert documented['passed'] and documented['fold_training_overlap']==0
    for k,v in actual.items():assert v==documented[k],(k,v,documented[k])
    mol=pd.read_parquet(ROOT/'experiments/r10_r8_confirmation_0479_gpu/cache/public_neural/molecules.parquet')
    val=set(mol.loc[mol.split=='validation','key']);by=f.drop_duplicates('scorer_key').set_index('scorer_key')
    e180=set(f.loc[f.libs.astype(str).str.contains('enveda-180'),'scorer_key']);base=e180&val
    counts={str(i):sum(int(by.loc[k,'fold_identity'])==i for k in base) for i in range(5)}
    assert counts=={'0':3644,'1':3771,'2':3674,'3':3624,'4':3574},counts
    meta=pd.read_parquet(ROOT/'experiments/r24_isomer_information/metadata_eligible.parquet')
    meta=meta[(meta.ingest_lib=='enveda-180')&(meta.adduct=='[M+H]+')&meta.ce_key.isin([20.,40.,60.])&meta.instrument_type.str.contains('tims',case=False)].copy()
    count=meta.groupby(['metric_key','normalized_smiles']).ce_key.nunique().reset_index(name='n');count=count[count.n==3].copy()
    count['sort']=count.normalized_smiles.map(h);count=count.sort_values('sort').drop_duplicates('metric_key')
    meta=meta.merge(count[['metric_key','normalized_smiles']],on=['metric_key','normalized_smiles'],validate='many_to_one')
    meta['order']=meta.row_id.map(h);meta=meta.sort_values('order').drop_duplicates(['metric_key','ce_key'])
    reps=meta.sort_values('row_id').drop_duplicates('metric_key').set_index('metric_key')
    # Only structural support is checked here; no spectrum is scored or selected by outcome.
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048);cache={}
    def mol_fp(key):
        if key in cache:return cache[key]
        smi=str(reps.loc[key,'normalized_smiles']) if key in reps.index else str(by.loc[key,'smiles'])
        m=Chem.MolFromSmiles(smi)
        good=m is not None and len(Chem.GetMolFrags(m))==1 and 3<=m.GetNumAtoms()<=60 and m.GetNumBonds()<=75 and not any(a.GetFormalCharge() or a.GetNumRadicalElectrons() for a in m.GetAtoms())
        cache[key]=(smi,gen.GetFingerprint(m) if good else None);return cache[key]
    formula_pool={s:gg.index.tolist() for s,gg in by.groupby('formula')};rows=[]
    msg=set(read(ROOT/'experiments/r10_r8_confirmation_0479_gpu/cache/msg_excluded_keys.json')['keys'])
    for key in sorted(base&set(reps.index),key=h):
        if int(by.loc[key,'fold_identity']) not in (0,1) or key in msg:continue
        smi,fp=mol_fp(key)
        if fp is None:continue
        siblings=[];same_scaffold=False;close_scaffold=False
        for other in formula_pool[str(by.loc[key,'formula'])]:
            if other==key:continue
            osmi,ofp=mol_fp(other)
            if ofp is None:continue
            t=float(DataStructs.TanimotoSimilarity(fp,ofp));same=by.loc[other,'scaffold_group']==by.loc[key,'scaffold_group']
            has_reference=other in e180 and int(by.loc[other,'fold_identity'])!=int(by.loc[key,'fold_identity'])
            same_scaffold|=bool(same and has_reference);close_scaffold|=bool(same and has_reference and t>=.65)
            siblings.append(dict(key=other,tanimoto=t,same_scaffold=bool(same),reference_outside_fold=bool(has_reference)))
        siblings.sort(key=lambda s:(-s['tanimoto'],h(s['key'])))
        rows.append(dict(key=key,smiles=smi,formula=str(by.loc[key,'formula']),fold=int(by.loc[key,'fold_identity']),
            scaffold=str(by.loc[key,'scaffold_group']),identity_group=str(by.loc[key,'identity_group']),
            same_scaffold_reference=same_scaffold,close_scaffold_reference=close_scaffold,
            siblings=siblings[:8],candidate_pool_count=len(siblings)+1))
    summary=[]
    for fold in (0,1):
        rr=[r for r in rows if r['fold']==fold];summary.append(dict(fold=fold,eligible=len(rr),with_formula_sibling=sum(bool(r['siblings']) for r in rr),
            same_scaffold_reference=sum(r['same_scaffold_reference'] for r in rr),close_scaffold_reference=sum(r['close_scaffold_reference'] for r in rr)))
    # Store metadata, not spectral results. Formula/scaffold facts are public labels.
    (HERE/'inputs').mkdir(exist_ok=True);meta.to_parquet(HERE/'inputs/eligible_rows.parquet',index=False)
    save(HERE/'inputs/eligible_holdout.json',rows)
    save(HERE/'results/survey.json',dict(status='METADATA_ONLY_CENSUS',utc=utc(),seconds=time.monotonic()-start,E180H_counts=counts,
        fold1_recipe_reproduced=actual,fold1_checkpoint='Published manifest/check-input audit verified; checkpoint bytes not yet downloaded.',
        supported_holdout=summary,complete_three_energy_identities=len(reps),source_pins=pins,spectra_scored=False,reserved_R21_R22_read=False))
    print(json.dumps(read(HERE/'results/survey.json'),indent=2),flush=True)
if __name__=='__main__':main()
