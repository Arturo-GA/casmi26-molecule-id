"""Census uses known development structures; it reads no model scores."""
import sys,os,time,hashlib,itertools,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from commond import *
import numpy as np,pandas as pd,pyarrow as pa
from rdkit import Chem,RDLogger
from rdkit.Chem import rdMolDescriptors,rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
pa.set_cpu_count(1);pa.set_io_thread_count(1);RDLogger.DisableLog('rdApp.*')

def rank_key(value):return hashlib.sha256(str(value).encode()).hexdigest()

def main():
    assert not(D/'CENSUS.json').exists();began=time.monotonic();c.disk()
    state('CENSUS',active_process=True,pid=os.getpid());cycle('CENSUS',True)
    root=c.R32/'data';ids=np.load(c.R34/'inputs/development_ids.npy');native=np.load(c.R34/'inputs/development_pairs.npy')
    role=np.load(c.R34/'inputs/identity_role.npy');assert len(ids)==4096 and (role[ids]==2).all()
    meta=pd.read_parquet(root/'training_identities.parquet').iloc[ids].copy().reset_index(drop=True)
    assert len(meta.key.unique())==4096
    packed=np.load(root/'fingerprints_train.npy',mmap_mode='r');fps=np.asarray(packed[ids])
    molecules=np.load(root/'molecule.npy',mmap_mode='r');conditions=np.load(root/'conditions.npy',mmap_mode='r')
    adduct=np.load(root/'adduct.npy',mmap_mode='r');instrument=np.load(root/'instrument.npy',mmap_mode='r')
    assert np.array_equal(molecules[native[:,0]],ids) and np.array_equal(molecules[native[:,1]],ids)
    # Restrict metadata to the already-open outer identities; no reserved observations.
    wanted=np.flatnonzero(np.isin(molecules,ids))
    pm=pd.read_parquet(root/'packed_metadata.parquet').iloc[wanted].copy()
    print('PACKED_COLUMNS',list(pm.columns),flush=True)
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=4096,includeChirality=False)
    rows=[];exclusions=collections.Counter();good=[]
    for q,r in meta.iterrows():
        mol=Chem.MolFromSmiles(r.smiles)
        reason=None
        if mol is None:reason='invalid_smiles'
        else:
            expected=np.packbits(gen.GetFingerprintAsNumPy(mol))
            if not np.array_equal(expected,fps[q]):reason='fingerprint_replay_mismatch'
            elif rdMolDescriptors.CalcMolFormula(mol)!=r.formula:reason='formula_mismatch'
        valid=reason is None
        if reason:exclusions[reason]+=1
        canonical=Chem.MolToSmiles(mol,isomericSmiles=False) if mol is not None else ''
        key14=Chem.MolToInchiKey(mol).split('-')[0] if mol is not None else ''
        scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=mol,includeChirality=False) if mol is not None else ''
        rows.append(dict(outer_position=q,array_identity=int(ids[q]),key=r.key,identity_group=r.identity_group,
            formula=r.formula,scaffold_group=r.scaffold_group,nonempty_scaffold=scaffold,
            canonical_connectivity=canonical,connectivity_key=key14,valid=valid,exclusion=reason or '',
            rare=bool(r.rare),elements=r.elements,libs=r.libs,
            mass=float(rdMolDescriptors.CalcExactMolWt(mol)) if mol is not None else None,
            formal_charge=int(Chem.GetFormalCharge(mol)) if mol is not None else None))
        if valid:good.append(q)
    # Select matching acquisitions solely by declared conditions and deterministic hashes.
    per={int(i):{} for i in ids}
    known_rows=0
    for packed_i,r in zip(wanted,pm.itertuples()):
        j=int(packed_i);cid=int(molecules[j]);ins=int(instrument[j]);ad=int(adduct[j]);cond=np.asarray(conditions[j])
        if ins==0 or ad>=10 or cond[3]<.5 or not 1<=int(round(cond[4]*3))<=3:continue
        # Mean/range/count are exactly the energy fields consumed by this encoder.
        signature=(ins,ad,round(float(cond[1])*100,4),round(float(cond[2])*100,4),int(round(cond[4]*3)))
        per[cid].setdefault(signature,[]).append((rank_key(('r65d-view',int(r.row_id))),j))
        known_rows+=1
    records=[];excluded=collections.Counter();pop=np.array([i.bit_count() for i in range(256)],np.uint8)
    for formula, group in meta.iloc[good].groupby('formula',sort=True):
        for qa,qb in itertools.combinations(group.index.to_list(),2):
            ra,rb=rows[qa],rows[qb]
            if ra['connectivity_key']==rb['connectivity_key'] or ra['canonical_connectivity']==rb['canonical_connectivity']:
                excluded['canonical_alias']+=1;continue
            if ra['identity_group']==rb['identity_group']:excluded['identity_alias']+=1;continue
            if ra['formal_charge']!=rb['formal_charge'] or abs(ra['mass']-rb['mass'])>1e-4:
                excluded['charge_or_exact_mass_mismatch']+=1;continue
            inter=int(pop[fps[qa]&fps[qb]].sum());union=int(pop[fps[qa]|fps[qb]].sum())
            difference=int(pop[fps[qa]^fps[qb]].sum())
            if difference==0:excluded['identical_fingerprint']+=1;continue
            ia,ib=int(ids[qa]),int(ids[qb]);common=set(per[ia])&set(per[ib])
            choices=[]
            for sig in common:
                xa=sorted(per[ia][sig]);xb=sorted(per[ib][sig]);valid_choices=[]
                for ha,sa in xa:
                    for hb,sb in xb:
                        ma=float(conditions[sa,0])*1500;mb=float(conditions[sb,0])*1500
                        ppm=abs(ma-mb)/max((ma+mb)/2,1)*1e6
                        if ppm<=20:valid_choices.append((rank_key((ha,hb)),sa,sb,ppm))
                if valid_choices:
                    chosen=min(valid_choices)
                    choices.append((sig[0]!=1,rank_key(('r65d-condition',ra['key'],rb['key'],sig)),sig,chosen))
            match=min(choices) if choices else None
            na=sorted((int(instrument[s]),int(adduct[s]),*np.asarray(conditions[s,1:5]).round(6).tolist()) for s in native[qa])
            nb=sorted((int(instrument[s]),int(adduct[s]),*np.asarray(conditions[s,1:5]).round(6).tolist()) for s in native[qb])
            records.append(dict(pair=len(records),qa=int(qa),qb=int(qb),identity_a=ia,identity_b=ib,formula=formula,
                different_bits=difference,tanimoto=inter/max(union,1),same_scaffold=bool(ra['nonempty_scaffold'] and ra['nonempty_scaffold']==rb['nonempty_scaffold']),
                both_acyclic=not ra['nonempty_scaffold'] and not rb['nonempty_scaffold'],any_rare=ra['rare'] or rb['rare'],
                native_conditions_equal=na==nb,native_repeated_view=bool(native[qa,0]==native[qa,1] or native[qb,0]==native[qb,1]),
                matched=match is not None,matched_tims=bool(match is not None and match[2][0]==1),
                row_a=int(match[3][1]) if match else -1,row_b=int(match[3][2]) if match else -1,
                match_ppm=float(match[3][3]) if match else None,acquisition_signature=str(match[2]) if match else ''))
    frame=pd.DataFrame(records);im=pd.DataFrame(rows)
    assert len(frame)>0 and len(frame)<=100000,'Bounded diagnostic; inspect census before scaling'
    im.to_parquet(D/'identities.parquet',index=False);frame.to_parquet(D/'pairs.parquet',index=False)
    np.save(D/'fingerprints.npy',fps);np.save(D/'native_views.npy',native)
    count=lambda z:dict(pairs=int(len(z)),formulas=int(z.formula.nunique()),identities=int(len(set(z.qa)|set(z.qb))))
    result=dict(utc=c.utc(),seconds=time.monotonic()-began,outer_identities=4096,valid_identities=len(good),
        unique_identity_groups=int(meta.identity_group.nunique()),alias_group_rows=int(meta.identity_group.duplicated(False).sum()),
        excluded_identities=dict(exclusions),excluded_pairs=dict(excluded),all_pairs=count(frame),
        native_conditions_equal=count(frame[frame.native_conditions_equal]),matched=count(frame[frame.matched]),
        matched_tims=count(frame[frame.matched_tims]),matched_tims_same_scaffold=count(frame[frame.matched_tims&frame.same_scaffold]),
        matched_tims_close=count(frame[frame.matched_tims&(frame.tanimoto>=.65)]),
        any_rare=count(frame[frame.any_rare]),all_tanimoto_median=float(frame.tanimoto.median()),
        raw_query_rows=int(len(wanted)),known_condition_rows=known_rows,
        labels_used_to_construct_pairs=True,model_scores_read=False,closed_pair_diagnostic=True,reserves_opened=False,
        files={p.name:c.sha(p) for p in [D/'identities.parquet',D/'pairs.parquet',D/'fingerprints.npy',D/'native_views.npy']},
        source_pins={str(p.relative_to(c.ROOT)):c.sha(p) for p in [Path(__file__),D/'commond.py',root/'training_identities.parquet',root/'packed_metadata.parquet',
            root/'fingerprints_train.npy',root/'molecule.npy',root/'conditions.npy',root/'adduct.npy',root/'instrument.npy',
            c.R34/'inputs/development_ids.npy',c.R34/'inputs/development_pairs.npy',c.R34/'inputs/identity_role.npy']})
    c.save(D/'CENSUS.json',result);state('CENSUS_COMPLETE',active_process=False);cycle('CENSUS_COMPLETE')
    print(c.c.json.dumps({k:v for k,v in result.items() if k not in ('files','source_pins')}),flush=True)

if __name__=='__main__':main()
