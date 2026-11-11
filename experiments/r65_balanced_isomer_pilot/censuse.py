"""Only supervised FIT structures/acquisitions; no development predictions."""
import sys,os,time,hashlib,itertools,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from commone import *
import numpy as np,pandas as pd,pyarrow as pa
from rdkit import Chem,RDLogger
from rdkit.Chem import rdMolDescriptors,rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
pa.set_cpu_count(1);pa.set_io_thread_count(1);RDLogger.DisableLog('rdApp.*')

def hashed(v):return hashlib.sha256(str(v).encode()).hexdigest()

def main():
    assert not(E/'CENSUS.json').exists();began=time.monotonic();c.disk();state('FIT_CENSUS',active_process=True,pid=os.getpid());cycle('FIT_CENSUS',True)
    root=c.R32/'data';meta=pd.read_parquet(root/'training_identities.parquet')
    roles=np.load(c.R34/'inputs/identity_role.npy');mols=np.load(root/'molecule.npy',mmap_mode='r')
    oldpairs=np.load(c.R63/'inputs/train_pairs.npy');fitids=np.asarray(mols[oldpairs[:,0]],int)
    assert len(fitids)==len(np.unique(fitids))==37821 and (roles[fitids]==0).all()
    evaluation=meta.iloc[np.flatnonzero((roles==1)|(roles==2))];fit=meta.iloc[fitids]
    overlaps={name:len(set(fit[name])&set(evaluation[name])) for name in ('key','identity_group','scaffold_group')}
    assert not any(overlaps.values()),overlaps
    wanted=np.flatnonzero(np.isin(mols,fitids));pm=pd.read_parquet(root/'packed_metadata.parquet').iloc[wanted]
    cond=np.load(root/'conditions.npy',mmap_mode='r');ad=np.load(root/'adduct.npy',mmap_mode='r');ins=np.load(root/'instrument.npy',mmap_mode='r')
    observation={};signature_owner={};signature_collision=set()
    # Audit identical cleaned spectra across distinct training identities.
    for j,row in zip(wanted,pm.itertuples()):
        identity=int(mols[j]);signature=str(row.signature)
        if signature in signature_owner and signature_owner[signature]!=identity:signature_collision.add(signature)
        signature_owner[signature]=identity
        z=cond[j]
        if ins[j]!=1 or ad[j]>=10 or z[3]<.5 or not 1<=int(round(z[4]*3))<=3:continue
        key=(int(ad[j]),round(float(z[1])*100,4),round(float(z[2])*100,4),int(round(z[4]*3)))
        observation.setdefault(identity,{}).setdefault(key,[]).append((hashed(('r65e-view',int(row.row_id))),int(j),signature))
    assert not signature_collision,'Cross-identity identical input: inspect before training'
    candidates=sorted(observation);gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=4096,includeChirality=False)
    fp=np.load(root/'fingerprints_train.npy',mmap_mode='r');structures={};bad=collections.Counter()
    for n,i in enumerate(candidates):
        row=meta.iloc[i];mol=Chem.MolFromSmiles(row.smiles)
        if mol is None:bad['invalid_smiles']+=1;continue
        if rdMolDescriptors.CalcMolFormula(mol)!=row.formula:bad['formula']+=1;continue
        if not np.array_equal(np.packbits(gen.GetFingerprintAsNumPy(mol)),fp[i]):bad['fingerprint']+=1;continue
        structures[i]=dict(identity=i,key=row.key,formula=row.formula,identity_group=row.identity_group,
            canonical=Chem.MolToInchiKey(mol).split('-')[0],scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=mol,includeChirality=False),
            mass=rdMolDescriptors.CalcExactMolWt(mol),charge=Chem.GetFormalCharge(mol),rare=bool(row.rare))
        if n%4096==0:state('FIT_CENSUS_STRUCTURES',active_process=True,pid=os.getpid(),done=n,total=len(candidates))
    groups=collections.defaultdict(list)
    for i,row in structures.items():groups[row['formula']].append(i)
    pop=np.array([i.bit_count() for i in range(256)],np.uint8);records=[];excluded=collections.Counter();examined=0
    for formula,group in sorted(groups.items()):
        for ia,ib in itertools.combinations(group,2):
            examined+=1;ra,rb=structures[ia],structures[ib]
            if ra['canonical']==rb['canonical'] or ra['identity_group']==rb['identity_group']:excluded['alias']+=1;continue
            if ra['charge']!=rb['charge'] or abs(ra['mass']-rb['mass'])>1e-4:excluded['charge_mass']+=1;continue
            different=int(pop[fp[ia]^fp[ib]].sum())
            if not different:excluded['fingerprint_collision']+=1;continue
            common=set(observation[ia])&set(observation[ib]);best=[]
            for key in common:
                valid=[]
                for ha,sa,signa in observation[ia][key]:
                    for hb,sb,signb in observation[ib][key]:
                        assert signa!=signb
                        ma=float(cond[sa,0]);mb=float(cond[sb,0]);ppm=abs(ma-mb)/max((ma+mb)/2,1e-6)*1e6
                        if ppm<=20:valid.append((hashed((ha,hb)),sa,sb,ppm))
                if valid:best.append((hashed(('r65e-match',ra['key'],rb['key'],key)),key,min(valid)))
            if not best:excluded['no_matched_condition']+=1;continue
            _,key,choice=min(best);inter=int(pop[fp[ia]&fp[ib]].sum());union=int(pop[fp[ia]|fp[ib]].sum());sim=inter/max(union,1)
            same=bool(ra['scaffold'] and ra['scaffold']==rb['scaffold'])
            records.append(dict(identity_a=ia,identity_b=ib,formula=formula,row_a=choice[1],row_b=choice[2],ppm=choice[3],
                tanimoto=sim,different_bits=different,same_scaffold=same,hard=bool(same or sim>=.65),
                any_rare=ra['rare'] or rb['rare'],hash_order=hashed(('r65e-pair',ra['key'],rb['key'])),condition=str(key)))
    frame=pd.DataFrame(records);assert len(frame)>0
    frame.to_parquet(E/'eligible_fit_pairs.parquet',index=False)
    pd.DataFrame(structures.values()).to_parquet(E/'fit_structures.parquet',index=False)
    def count(f):return dict(pairs=len(f),formulas=int(f.formula.nunique()),identities=len(set(f.identity_a)|set(f.identity_b)))
    result=dict(utc=c.utc(),seconds=time.monotonic()-began,supervised_fit_total=int((roles==0).sum()),
        fixed_R63_fit_roster=len(fitids),tims_roster_identities=len(candidates),valid_tims_identities=len(structures),
        raw_query_rows=len(wanted),examined_pairs=examined,eligible=count(frame),hard=count(frame[frame.hard]),
        close065=count(frame[frame.tanimoto>=.65]),rare=count(frame[frame.any_rare]),
        fit_development_overlaps=overlaps,identical_input_collisions=len(signature_collision),excluded_pairs=dict(excluded),
        invalid_structures=dict(bad),development_scores_read=False,reserve_access=False,
        files={p.name:c.sha(p) for p in [E/'eligible_fit_pairs.parquet',E/'fit_structures.parquet']},
        source_pins={str(p.relative_to(c.ROOT)):c.sha(p) for p in [Path(__file__),E/'commone.py',root/'training_identities.parquet',root/'packed_metadata.parquet',
            root/'fingerprints_train.npy',root/'molecule.npy',root/'conditions.npy',root/'adduct.npy',root/'instrument.npy',
            c.R34/'inputs/identity_role.npy',c.R63/'inputs/train_pairs.npy',c.R63/'inputs/mass_candidates.npy',c.R63/'inputs/mass_positive.npy']})
    c.save(E/'CENSUS.json',result);state('FIT_CENSUS_COMPLETE',active_process=False);cycle('FIT_CENSUS_COMPLETE')
    print(c.c.json.dumps({k:v for k,v in result.items() if k not in ('files','source_pins')}),flush=True)

if __name__=='__main__':main()
