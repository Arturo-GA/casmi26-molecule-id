"""Pack observed query inputs and PUBLIC candidate structures. No target lookup."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import struct,collections
import numpy as np,pandas as pd,pyarrow as pa
from rdkit import Chem,RDLogger,rdBase
from rdkit.Chem import rdMolDescriptors,rdFingerprintGenerator
pa.set_cpu_count(1);pa.set_io_thread_count(1);RDLogger.DisableLog('rdApp.*')
sys.path.insert(0,str(ROOT/'tools'))
from metric_key import metric_key

def main():
    start=time.monotonic();disk();assert rdBase.rdkitVersion=='2026.03.3'
    assert not (HERE/'prepared.json').exists()
    for directory in ('inputs','checks','predictions','selection','evaluation','cache'):(HERE/directory).mkdir(exist_ok=True)
    state('PREPARING',active_process=True,pid=os.getpid())
    source_manifest=read(R10/'upload/launch_manifest.json')
    assert sha(R10/'upload/queries.parquet')==source_manifest['files']['queries.parquet']
    integrity=read(R10/'output/r10_baseline_integrity.json')
    assert sha(R10/'output/r10_baseline_0479.csv')==integrity['baseline_sha256']
    base=pd.read_csv(R10/'output/r10_baseline_0479.csv',dtype=str,keep_default_na=False)
    assert len(base)==512 and base.molecule_id.is_unique
    context=read(R10/'output/r10_candidate_context.json');keys=read(R10/'post_run_candidate_keys.json')
    ids=base.molecule_id.tolist();lookup={mid:i for i,mid in enumerate(ids)}
    query=pd.read_parquet(R10/'upload/queries.parquet')
    assert len(query)==875 and query.molecule_id.nunique()==512
    assert set(query.molecule_id)==set(ids)
    query=query.sort_values(['molecule_id','spectrum_id']).reset_index(drop=True)
    contract=read(R32/'target_contract.json');adducts=contract['adducts']
    spectra=[];offsets=[0];rows=[];signatures=[];prec=[];neutrals=[]
    pt=Chem.GetPeriodicTable();electron=.000548579909065;h=pt.GetMostCommonIsotopeMass(1)
    shifts={'[M+H]+':h-electron,'[M-H]-':-h+electron,'[M+Na]+':pt.GetMostCommonIsotopeMass(11)-electron,
            '[M+NH4]+':pt.GetMostCommonIsotopeMass(7)+4*h-electron}
    for row in query.itertuples(index=False):
        x=np.asarray(row.ms2_mzs,float);y=np.asarray(row.ms2_normalized_intensities,float)
        assert x.shape==y.shape and row.adduct in shifts
        good=np.isfinite(x)&np.isfinite(y)&(x>0)&(y>0);x=x[good];y=y[good]
        x,inv=np.unique(x,return_inverse=True);y=np.bincount(inv,weights=y);y/=y.max()
        assert len(x)>=5 and 50<row.precursor_mz<1500
        value=np.column_stack([x,y]).astype('<f4');spectra.append(value);offsets.append(offsets[-1]+len(value))
        ad=adducts.index(row.adduct);ins=str(row.instrument_type or '').lower()
        instrument=1 if 'tims' in ins else 2 if 'orbitrap' in ins or 'q exactive' in ins else 3 if 'tof' in ins else 4 if ins else 0
        ce=np.asarray(row.collision_energy_ev,float);assert len(ce)==0,'R10 CE contract changed'
        assert str(row.ionization_mode).lower() in (('negative','neg','-') if ad>=6 else ('positive','pos','+'))
        condition=[row.precursor_mz/1500,0.,0.,0.,0.,1. if ad<6 else -1.]
        rows.append(dict(query=lookup[row.molecule_id],adduct=ad,instrument=instrument,conditions=condition,spectrum_id=row.spectrum_id))
        signatures.append(hashlib.sha256(np.round(value,6).tobytes()+struct.pack('<fB',row.precursor_mz,ad)).hexdigest())
        prec.append(row.precursor_mz);neutrals.append(row.precursor_mz-shifts[row.adduct])
    packed=dict(spectra=np.concatenate(spectra),offsets=np.array(offsets,np.int64),
                conditions=np.array([r['conditions'] for r in rows],np.float32),adduct=np.array([r['adduct'] for r in rows],np.int64),
                instrument=np.array([r['instrument'] for r in rows],np.int64),query=np.array([r['query'] for r in rows],np.int64),
                precursor=np.array(prec),neutral=np.array(neutrals))
    np.savez_compressed(HERE/'inputs/spectra.npz',**packed);save(HERE/'inputs/query_ids.json',ids)
    save(HERE/'inputs/spectrum_ids.json',[r['spectrum_id'] for r in rows])
    train_signatures=set(pd.read_parquet(R32/'data/packed_metadata.parquet',columns=['signature']).signature)
    assert not set(signatures)&train_signatures,'Exact input exposure'
    raw=sorted({s for ss in context.values() for s in ss}|{s for text in base.smiles for s in text.split(';')})
    assert set(raw)<=set(keys)
    # Sample check of the previously independently audited metric-key cache.
    sample=sorted(raw,key=lambda s:hashlib.sha256(('R37cache|'+s).encode()).hexdigest())[:128]
    assert all(metric_key(s)==keys[s] for s in sample)
    generator=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=4096,includeChirality=False)
    allowed={1,5,6,7,8,9,14,15,16,17,34,35,53};reps=[];fingerprints=[]
    for i,smiles in enumerate(raw):
        mol=Chem.MolFromSmiles(smiles);reason='';formula=None;mass=0.;bits=np.zeros(4096,np.uint8)
        if mol is None:reason='parse'
        else:
            Chem.RemoveStereochemistry(mol);formula=rdMolDescriptors.CalcMolFormula(mol);mass=rdMolDescriptors.CalcExactMolWt(mol)
            zs={a.GetAtomicNum() for a in mol.GetAtoms()}
            if len(Chem.GetMolFrags(mol))!=1:reason='components'
            elif Chem.GetFormalCharge(mol)!=0 or any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):reason='charge_or_radical'
            elif not 3<=mol.GetNumHeavyAtoms()<=100:reason='heavy_atoms'
            elif 6 not in zs or not zs<=allowed:reason='elements'
            else:bits=generator.GetFingerprintAsNumPy(mol)
        reps.append(dict(smiles=smiles,key=keys[smiles],formula=formula,mass=mass,supported=not reason,reason=reason));fingerprints.append(np.packbits(bits))
        if (i+1)%10000==0:log('REPRESENTATIONS',done=i+1,total=len(raw))
    pd.DataFrame(reps).to_parquet(HERE/'inputs/representations.parquet',index=False)
    np.save(HERE/'inputs/fingerprints.npy',np.stack(fingerprints),allow_pickle=False)
    smi_index={s:i for i,s in enumerate(raw)}
    neural=pd.read_parquet(R10/'output/neural_candidate_features.parquet',columns=['molecule_id','library_max'])
    library=neural.groupby('molecule_id').library_max.max().to_dict();pools=[]
    for row in base.itertuples(index=False):
        original=row.smiles.split(';');ordered=original+context[row.molecule_id];groups={}
        for smiles in ordered:
            key=keys[smiles];assert key is not None
            if key not in groups:groups[key]=[]
            if smi_index[smiles] not in groups[key]:groups[key].append(smi_index[smiles])
        identities=[]
        for key,repids in groups.items():
            formulas={reps[i]['formula'] for i in repids}
            support=all(reps[i]['supported'] for i in repids) and len(formulas)==1
            identities.append(dict(key=key,representations=repids,supported=support,formula=next(iter(formulas)) if len(formulas)==1 else None))
        assert [i['key'] for i in identities[:25]]==[keys[s] for s in original]
        pools.append(dict(molecule_id=row.molecule_id,identities=identities,library_max=float(library.get(row.molecule_id,0.)),protected=bool(library.get(row.molecule_id,0.)>=.90)))
    save(HERE/'inputs/candidate_pools.json',pools)
    report=dict(status='PREPARED_LABEL_FREE',utc=utc(),seconds=time.monotonic()-start,queries=512,spectra=875,
        representations=len(raw),supported_representations=sum(r['supported'] for r in reps),
        candidate_identities=sum(len(p['identities']) for p in pools),
        supported_candidate_identities=sum(i['supported'] for p in pools for i in p['identities']),
        protected_queries=sum(p['protected'] for p in pools),median_pool=float(np.median([len(p['identities']) for p in pools])),
        cached_metric_keys_recomputed=128,exact_spectral_overlap=0,training_spectral_signatures=len(train_signatures),
        primary_uses_gold_formula=False,query_labels_read=False,baseline_integrity=integrity['status'],
        files={p.name:sha(p) for p in (HERE/'inputs').iterdir() if p.is_file()},free_disk_gib=disk())
    save(HERE/'prepared.json',report);state('PREPARED',active_process=False);log('PREPARED',**{k:v for k,v in report.items() if k!='files'})

if __name__=='__main__':main()
