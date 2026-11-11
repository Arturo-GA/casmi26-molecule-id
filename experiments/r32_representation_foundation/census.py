"""Metadata-only R32 census. No sealed answers, spectra or model predictions."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import collections,traceback,platform
import numpy as np,pandas as pd,pyarrow as pa,pyarrow.parquet as pq
from rdkit import Chem,RDLogger
from rdkit.Chem import rdMolDescriptors,rdFingerprintGenerator,DataStructs,Fragments,Lipinski
pa.set_cpu_count(1);pa.set_io_thread_count(1);RDLogger.DisableLog('rdApp.*')
ADDUCTS=['[M+H]+','[M+NH4]+','[M-H2O+H]+','[M-2H2O+H]+','[M+Na]+','[M+K]+',
         '[M-H]-','[M-H2O-H]-','[M+CH2O2-H]-','[M+Cl]-']
SOURCES=['enveda-180','pluskal_ms2','riken','gnps','massbank','mona','spectraverse','msdial','drug_plus','enveda-np-examples','masaryk']
ELEMENTS=[5,6,7,8,9,14,15,16,17,34,35,53]
RARE=[5,14,15,34,53]

def main():
    start=time.monotonic();assert not (HERE/'census.json').exists()
    with (HERE/'CENSUS.lock').open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),utc=utc()),f)
    state('METADATA_CENSUS',active_process=True,pid=os.getpid(),source='official train only')
    check_disk();data=HERE/'data';data.mkdir(exist_ok=True)
    paths=[ROOT/'data/train.parquet',ROOT/'experiments/r27_fragment_presence_student/sources/structures.parquet',
           ROOT/'experiments/b0_e00_metric_key/results/metric_keys.parquet',
           ROOT/'experiments/r31_spectrum_structure_pilot/inputs/all_eligible_structures.json',HERE/'PROTOCOL.txt',Path(__file__),HERE/'common.py']
    pins={p.relative_to(ROOT).as_posix():sha(p) for p in paths}
    assert pins['data/train.parquet']=='9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
    save(HERE/'census_freeze.json',dict(utc=utc(),files=pins,reads_spectra=False,reads_reserved_answers=False))
    f=pq.read_table(paths[1],use_threads=False).to_pandas()
    lookup=pq.read_table(paths[2],use_threads=False).to_pandas()
    assert lookup.groupby('normalized_smiles').metric_key.nunique().max()==1
    assert f.groupby('scorer_key').scaffold_group.nunique().max()==1
    assert f.groupby('identity_group').scaffold_group.nunique().max()==1
    assert f.groupby('identity_group').fold_identity.nunique().max()==1
    known=dict(zip(lookup.normalized_smiles,lookup.metric_key))
    # Library membership belongs to every alias of the identity, not one representative.
    np_groups=set(f.loc[f.libs.astype(str).str.contains('enveda-np-examples'),'identity_group'])
    f=f.sort_values(['alias','inchikey14']).drop_duplicates('scorer_key').sort_values('scorer_key').reset_index(drop=True)
    observed_dev={str(r['scaffold']) for r in read(paths[3]) if r['role']!='fit'}
    fragment_names=sorted(n for n in dir(Fragments) if n.startswith('fr_') and callable(getattr(Fragments,n)))
    count_names=['rings','aromatic_rings','aliphatic_rings','heterocycles','rotatable_bonds','H_donors','H_acceptors','sp3_fraction']
    target_names=[f'atom_count_{Chem.GetPeriodicTable().GetElementSymbol(z)}' for z in ELEMENTS]+count_names+fragment_names
    save(HERE/'target_contract.json',dict(fingerprint=dict(kind='Morgan',radius=2,bits=4096,include_chirality=False),
        property_names=target_names,property_source='Deterministic representative structure; no inference-time targets',
        input_excluded=['molecular_formula','smiles','scorer_key','source','identity_group','scaffold_group','row_id','molecule_index'],
        adducts=ADDUCTS,elements=ELEMENTS,rdkit=__import__('rdkit').__version__))
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=4096,includeChirality=False)
    all_elements=collections.Counter();rejections=collections.Counter();records=[];fps=[];properties=[]
    for i,r in enumerate(f.itertuples()):
        key=str(r.scorer_key);smi=str(r.smiles);m=Chem.MolFromSmiles(smi)
        why=None;zs=[];formula=None
        if m is None:why='unreadable_structure'
        else:
            Chem.RemoveStereochemistry(m);zs=[a.GetAtomicNum() for a in m.GetAtoms()]
            all_elements.update(set(zs));formula=rdMolDescriptors.CalcMolFormula(m)
            if len(Chem.GetMolFrags(m))!=1:why='multiple_components'
            elif not 3<=m.GetNumHeavyAtoms()<=100:why='heavy_atoms_outside_3_100'
            elif Chem.GetFormalCharge(m)!=0 or any(a.GetNumRadicalElectrons() for a in m.GetAtoms()):why='net_charge_or_radical'
            elif 6 not in zs or not set(zs)<={1,*ELEMENTS}:why='outside_declared_organic_elements'
            elif formula!=str(r.formula):why='formula_mismatch'
            elif known.get(smi,key)!=key:why='public_key_mismatch'
        scaffold=str(r.scaffold_group);fold=int(r.fold_identity)
        role='excluded'
        if why is None:
            if fold in (0,1):why='identity_fold01_reserved'
            elif r.identity_group in np_groups:why='np_examples_reserved'
            else:
                bucket=int(h('group:'+scaffold)[:12],16)%100
                role='development' if scaffold in observed_dev else ('fit' if bucket<80 else 'development' if bucket<90 else 'confirmation')
        if why:rejections[why]+=1
        rec=dict(molecule_index=i,key=key,smiles=Chem.MolToSmiles(m) if m else smi,formula=formula or str(r.formula),
                 identity_group=str(r.identity_group),scaffold_group=scaffold,fold=fold,role=role,
                 exclusion=why or '',n_heavy=int(r.n_heavy),mass=float(r.mono_mass),elements=','.join(map(str,sorted(set(zs)))),
                 rare=bool(set(zs)&set(RARE)),libs=str(r.libs))
        records.append(rec)
        if m is not None and not why:
            bits=np.zeros(4096,np.uint8);DataStructs.ConvertToNumpyArray(gen.GetFingerprint(m),bits);fps.append(np.packbits(bits))
            counts=[zs.count(z) for z in ELEMENTS]+[rdMolDescriptors.CalcNumRings(m),rdMolDescriptors.CalcNumAromaticRings(m),
                rdMolDescriptors.CalcNumAliphaticRings(m),rdMolDescriptors.CalcNumHeterocycles(m),Lipinski.NumRotatableBonds(m),
                Lipinski.NumHDonors(m),Lipinski.NumHAcceptors(m),rdMolDescriptors.CalcFractionCSP3(m)]
            properties.append(counts+[getattr(Fragments,n)(m) for n in fragment_names])
        else:fps.append(np.zeros(512,np.uint8));properties.append([0.]*len(target_names))
        if (i+1)%10000==0:
            state('METADATA_CENSUS',active_process=True,pid=os.getpid(),structures_done=i+1,seconds=time.monotonic()-start)
            print('STRUCTURES',i+1,'seconds',round(time.monotonic()-start,1),flush=True)
    structures=pd.DataFrame(records);structures.to_parquet(data/'structures.parquet',index=False)
    np.save(data/'fingerprints.npy',np.stack(fps));np.save(data/'properties.npy',np.asarray(properties,np.float32))
    del fps,properties
    usable=structures[structures.role!='excluded'];ki=dict(zip(structures.key,structures.molecule_index))
    smindex={s:ki[k] for s,k in known.items() if k in ki};roles=structures.role.to_numpy()
    rolecodes={'fit':0,'development':1,'confirmation':2,'excluded':3}
    source_counts=collections.Counter();adduct_counts=collections.Counter();reject_rows=collections.Counter();selected=[]
    pf=pq.ParquetFile(paths[0]);offset=0
    cols=['ingest_lib','normalized_smiles','molecular_formula','instrument_type','adduct','ionization_mode',
          'precursor_mz','precursor_error_ppm','num_peaks','collision_energy_ev','collision_energy_orig_units']
    for batch in pf.iter_batches(batch_size=32768,columns=cols,use_threads=False):
        b=batch.to_pydict();source_counts.update(b['ingest_lib']);adduct_counts.update(b['adduct'])
        for j in range(len(batch)):
            source=b['ingest_lib'][j];ad=b['adduct'][j];idx=smindex.get(b['normalized_smiles'][j]);reason=None
            if source not in SOURCES or 'NIST' in str(source).upper():reason='source_not_allowed'
            elif idx is None:reason='structure_unmapped'
            elif roles[idx]=='excluded':reason='structure_excluded'
            elif ad not in ADDUCTS:reason='adduct_not_in_primary_domain'
            prec=b['precursor_mz'][j];err=b['precursor_error_ppm'][j]
            if reason is None:
                if prec is None or not np.isfinite(prec) or not 50<float(prec)<1500:reason='precursor_out_of_domain'
                elif b['num_peaks'][j] is None or b['num_peaks'][j]<5:reason='fewer_than_5_raw_peaks'
                elif err is not None and np.isfinite(err) and abs(err)>20:reason='precursor_error_over20ppm'
            if reason:reject_rows[reason]+=1;continue
            energy=b['collision_energy_ev'][j] or [];energy=[float(v) for v in energy if v is not None and np.isfinite(v) and 0<=v<=250]
            instrument=str(b['instrument_type'][j] or '').lower()
            ins=1 if 'tims' in instrument else 2 if 'orbitrap' in instrument or 'q exactive' in instrument else 3 if 'tof' in instrument else 4 if instrument else 0
            selected.append(dict(row_id=offset+j,molecule_index=idx,role=rolecodes[roles[idx]],source=SOURCES.index(source),
                adduct=ADDUCTS.index(ad),instrument=ins,precursor_mz=float(prec),
                ce_mean=float(np.mean(energy)) if energy else 0.,ce_min=min(energy) if energy else 0.,ce_max=max(energy) if energy else 0.,
                ce_known=bool(energy),ce_count=len(energy),raw_peaks=int(b['num_peaks'][j])))
        offset+=len(batch)
        if offset%262144==0:print('METADATA_ROWS',offset,'kept',len(selected),'seconds',round(time.monotonic()-start,1),flush=True)
    meta=pd.DataFrame(selected)
    assert not (meta.source==SOURCES.index('enveda-np-examples')).any(), 'All NP example aliases must be excluded'
    meta.to_parquet(data/'eligible_metadata.parquet',index=False)
    counts={}
    for role,code in rolecodes.items():
        if role=='excluded':continue
        m=meta[meta.role==code];s=structures[structures.molecule_index.isin(m.molecule_index.unique())]
        counts[role]=dict(identities=len(s),spectra=len(m),scaffolds=s.scaffold_group.nunique(),rare_identities=int(s.rare.sum()),
            elements={str(z):int(s.elements.str.split(',').map(lambda zz:str(z) in zz).sum()) for z in ELEMENTS},
            source_spectra={SOURCES[int(k)]:int(v) for k,v in m.source.value_counts().items()},
            adduct_spectra={ADDUCTS[int(k)]:int(v) for k,v in m.adduct.value_counts().items()},energy_known=int(m.ce_known.sum()))
    for a,b in [('fit','development'),('fit','confirmation'),('development','confirmation')]:
        assert not set(usable.loc[usable.role==a,'scaffold_group'])&set(usable.loc[usable.role==b,'scaffold_group'])
        assert not set(usable.loc[usable.role==a,'identity_group'])&set(usable.loc[usable.role==b,'identity_group'])
    summary=dict(status='METADATA_CENSUS_COMPLETE',utc=utc(),seconds=time.monotonic()-start,official_rows=offset,
       official_identities=len(structures),counts=counts,structure_exclusions=dict(rejections),row_exclusions=dict(reject_rows),
       raw_source_counts=dict(source_counts),raw_adduct_counts=dict(adduct_counts),raw_element_identity_counts=dict(all_elements),
       properties=len(target_names),existing_R31_development_scaffolds_forced_to_development=len(observed_dev),
       max_scaffolds_per_identity_group=1,confirmation_spectra_read=False,reserved_answers_read=False,
       source_contract='Official train only; R21/R22 historical exclusion of official train is documented, no external reserves opened.',
       files={str(p.relative_to(HERE)):sha(p) for p in data.iterdir() if p.is_file()},free_disk_gib=check_disk())
    save(HERE/'census.json',summary);state(summary['status'],active_process=False,seconds=summary['seconds'])
    print(json.dumps({k:v for k,v in summary.items() if k not in ('files','raw_adduct_counts')},indent=2),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        state('CENSUS_ERROR',active_process=False,error=repr(e),traceback=traceback.format_exc());raise
