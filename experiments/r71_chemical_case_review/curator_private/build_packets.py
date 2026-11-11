"""R71 postmortem blind packets from observations/predictions only, never labels."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import hashlib, json, math, sys
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors, Lipinski
pa.set_cpu_count(1); pa.set_io_thread_count(1)
HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from metric_key import metric_key
R69 = ROOT/'experiments/r69_fresh_mass_confirmation'
ARMS = ('baseline_observer', 'mass_delta_only')
SEED = 'R71_20261106_BLIND_ALL40_V1'
COMPLETE = {'baseline_observer':'9920d73de00ab977e658c1180bee7203dc5ec0f0d370b3dbf6339ac183571fe8',
            'mass_delta_only':'408783de9add09bb2d44e9847927b015ee8170750af5e6d0fd82f30ca01d5d93'}
QUERY_SHA = '1d702283330e81846661ee46b0f3b47fad69b594e394f94fbedd018f345041fa'
PROTON_MASS = 1.007276466621

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def utc():return datetime.now(timezone.utc).isoformat()
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def safe(v):
    if isinstance(v,dict):return {str(k):safe(x) for k,x in v.items()}
    if isinstance(v,(list,tuple,np.ndarray)):return [safe(x) for x in v]
    if isinstance(v,(np.bool_,bool)):return bool(v)
    if isinstance(v,(np.integer,int)):return int(v)
    if isinstance(v,(np.floating,float)):return float(v) if math.isfinite(float(v)) else None
    if v is None or isinstance(v,str):return v
    raise TypeError(type(v).__name__)
@lru_cache(maxsize=100000)
def info(smiles):
    mol=Chem.MolFromSmiles(smiles)
    assert mol is not None and metric_key(smiles)
    counts=Counter(a.GetSymbol() for a in mol.GetAtoms())
    counts['H']=sum(a.GetTotalNumHs() for a in mol.GetAtoms())
    return {'smiles':smiles,'formula_from_candidate_structure':rdMolDescriptors.CalcMolFormula(mol),
      'exact_mass_from_candidate_structure_da':rdMolDescriptors.CalcExactMolWt(mol),
      'formal_charge':sum(a.GetFormalCharge() for a in mol.GetAtoms()),'atom_counts_from_structure':dict(sorted(counts.items())),
      'heavy_atoms':mol.GetNumHeavyAtoms(),'rings':rdMolDescriptors.CalcNumRings(mol),
      'aromatic_rings':rdMolDescriptors.CalcNumAromaticRings(mol),
      'h_bond_donors':Lipinski.NumHDonors(mol),'h_bond_acceptors':Lipinski.NumHAcceptors(mol),
      'rotatable_bonds':Lipinski.NumRotatableBonds(mol)}

def main():
    assert rdBase.rdkitVersion=='2026.03.3'
    assert not (HERE/'BLIND_PACKET_MANIFEST.json').exists(), 'Refuse packet re-randomization'
    packets=HERE/'packets';packets.mkdir(parents=True,exist_ok=True)
    query_path=R69/'panel/queries.parquet'
    assert sha(query_path)==QUERY_SHA
    queries=pd.read_parquet(query_path)
    assert len(queries)==137 and queries.molecule_id.nunique()==40
    records={};features={};source_pins={'queries.parquet':QUERY_SHA}
    allowed_features=['baseline_rank','processed','library_max','proxy_gl','ice','gl','main_rank','prefusion_rank',
        'engine2_rank','pubchem_rank','neural_ok','neural_cos','neural_fp','neural_score','neural_std','n_spectra','n_adducts']
    for arm in ARMS:
        out=R69/'consumers/output_v1'/arm
        assert sha(out/'r68_complete.json')==COMPLETE[arm]
        done=read(out/'r68_complete.json')
        for filename in ('r68_predictions.jsonl','neural_candidate_features.parquet'):
            assert sha(out/filename)==done['files'][filename]
            source_pins[arm+'/'+filename]=sha(out/filename)
        rows=[json.loads(s) for s in (out/'r68_predictions.jsonl').read_text().splitlines() if s.strip()]
        records[arm]={x['query_id']:x for x in rows};assert len(records[arm])==40
        frame=pd.read_parquet(out/'neural_candidate_features.parquet')
        features[arm]={}
        for row in frame.to_dict('records'):
            k=metric_key(row['smiles']);assert k
            features[arm].setdefault((row['molecule_id'],k),[]).append(safe({f:row[f] for f in allowed_features}))
    qids=sorted(queries.molecule_id.unique(),key=lambda q:digest(SEED+'|ORDER|'+q))
    assert all(set(qids)==set(records[a]) for a in ARMS)
    private=[];files={};counts=Counter();roster=[]
    for i,q in enumerate(qids,1):
        case=f'A{i:02d}';private.append({'case_id':case,'r69_query_id':q})
        observations=[];full=[];neutral_masses=[]
        casequeries=queries[queries.molecule_id==q]
        for j,row in enumerate(casequeries.to_dict('records'),1):
            assert row['adduct']=='[M+H]+' and row['ionization_mode']=='positive'
            neutral=float(row['precursor_mz'])-PROTON_MASS;neutral_masses.append(neutral)
            meta={k:safe(row[k]) for k in ('adduct','ionization_mode','instrument_type','precursor_mz','base_peak_intensity',
                'collision_energy_orig','collision_energy_ev','collision_energy_orig_units')}
            meta['spectrum_id']=f'{case}_S{j:02d}'
            meta['neutral_mass_inferred_from_observed_precursor_da']=neutral
            mz=safe(row['ms2_mzs']);intens=safe(row['ms2_normalized_intensities']);assert len(mz)==len(intens)
            full.append({**meta,'ms2_mzs':mz,'ms2_normalized_intensities':intens})
            eligible=[k for k in range(len(mz)) if mz[k] is not None and intens[k] is not None]
            top=sorted(sorted(eligible,key=lambda k:(-intens[k],mz[k],k))[:40],key=lambda k:mz[k])
            denom=sum(max(0,intens[k]) for k in eligible)
            observations.append({**meta,'total_peak_count':len(mz),'top_peak_count':len(top),
                'top40_selection':'largest reported intensities, displayed by ascending m/z; no renormalization',
                'retained_nonnegative_intensity_fraction':sum(max(0,intens[k]) for k in top)/denom if denom else None,
                'top40_peaks':[{'mz':mz[k],'intensity':intens[k]} for k in top]})
        all_options={};roles={};model_ranks={};parents={};generations={}
        def register(s,role):
            k=metric_key(s);assert k
            all_options.setdefault(k,s);roles.setdefault(k,set()).add(role)
            return k
        for arm in ARMS:
            r=records[arm][q]
            for v in r['final_top25']:
                k=register(v['smiles'],'final_candidate');model_ranks.setdefault(k,{})[arm]=v['rank']
            for v in r['generated_proposals']:
                k=register(v['smiles'],'generated_candidate');pk=register(v['parent_smiles'],'analogue_parent_seed')
                generations.setdefault(k,[]).append({'arm':arm,'parent_key_internal':pk,
                    'reaction_combo':safe(v['combo']),'origin':v['origin'],
                    'known_documentation_prior_entry':v['known_documentation_prior_entry'],
                    'rank_by_model_stage':safe(v['rank_by_stage'])})
            for v in r['generation_audit']['parents']:
                k=register(v['parent_smiles'],'analogue_parent_seed')
                parents.setdefault(k,[]).append({'arm':arm,'model_parent_rank':v['parent_rank'],
                    'model_similarity':safe(v['similarity']),'model_delta_da':safe(v['delta_da']),
                    'model_tolerance_da':safe(v['tol_da'])})
        ordered=sorted(all_options,key=lambda k:digest(SEED+'|OPTION|'+case+'|'+k))
        cids={k:f'C{n:03d}' for n,k in enumerate(ordered,1)}
        candidates=[];neutral_median=float(np.median(neutral_masses))
        for k in ordered:
            candidate={**info(all_options[k]),'candidate_id':cids[k],'observed_roles':sorted(roles[k]),
                'final_model_ranks':model_ranks.get(k,{}),
                'model_evidence':{a:features[a].get((q,k),[]) for a in ARMS}}
            mass=candidate['exact_mass_from_candidate_structure_da']
            candidate['candidate_minus_precursor_neutral_mass_da']=mass-neutral_median
            candidate['candidate_minus_precursor_neutral_mass_ppm']=(mass-neutral_median)/neutral_median*1e6
            candidate['analogue_seed_evidence']=parents.get(k,[])
            candidate['generation_paths']=[]
            for v in generations.get(k,[]):
                candidate['generation_paths'].append({**{f:x for f,x in v.items() if f!='parent_key_internal'},
                    'parent_candidate_id':cids[v['parent_key_internal']]})
            candidates.append(candidate)
        base=records[ARMS[0]][q];mass=records[ARMS[1]][q]
        packet={'schema':'R71_BLIND_CHEMICAL_CASE_V1','case_id':case,
            'observations':observations,'full_spectra_file':f'{case}_spectra_full.json',
            'mass_inference':{'assumption':'singly protonated [M+H]+','proton_mass_da':PROTON_MASS,
                'neutral_mass_median_from_observed_precursor_da':neutral_median,
                'neutral_mass_range_da':[min(neutral_masses),max(neutral_masses)],'true_formula_supplied':False},
            'candidates':candidates,
            'baseline_top25_candidate_ids':[cids[metric_key(v['smiles'])] for v in base['final_top25']],
            'mass_repair_top25_candidate_ids':[cids[metric_key(v['smiles'])] for v in mass['final_top25']],
            'candidate_coverage_guaranteed':False,'truth_or_true_rank_supplied':False,
            'review_task':'Choose and justify up to3 structures before unblinding; distinguish spectral evidence from model prior; may propose an external structure or abstain.',
            'notes':['All candidate formulas/descriptors are computed from candidate SMILES, not an oracle formula for this query.',
                'Analogue parent seeds may have different mass and are not automatically eligible final candidates.',
                'The baseline_rank score is a MODEL rank at the frozen0.465 stage, never the rank of the true answer.',
                'Model scores are uncalibrated evidence, not probabilities; zero channel rank means absent.',
                'All40 observations are included; no failure/rarity/difficulty selection or cohort labels are disclosed.']}
        for suffix,value in (('.json',packet),('_spectra_full.json',{'case_id':case,'spectra':full,'original_observations_preserved':True})):
            path=packets/(case+suffix);save(path,safe(value));files[str(path.relative_to(HERE)).replace('\\','/')]=sha(path)
        # Guard against explicit source query/spectrum identifiers anywhere in public payload.
        serialized=json.dumps(packet)+json.dumps(full)
        assert all(old not in serialized for old in [q,*casequeries.spectrum_id.tolist()])
        forbidden={'query_id','molecule_id','metric_key','inchikey14','identity_group','scaffold_group',
            'structure_withdrawn','source_views','true_key','true_smiles','truth','difficulty','r69_query_id'}
        def fieldcheck(v):
            if isinstance(v,dict):
                assert not (set(v)&forbidden)
                for child in v.values():fieldcheck(child)
            elif isinstance(v,list):
                for child in v:fieldcheck(child)
        fieldcheck(packet);fieldcheck(full)
        counts.update(queries=1,spectra=len(full),full_peaks=sum(len(x['ms2_mzs']) for x in full),
            options=len(candidates),model_final_candidates=len({metric_key(v['smiles']) for v in base['final_top25']}))
        roster.append({'case_id':case,'packet':f'packets/{case}.json','full_spectra':f'packets/{case}_spectra_full.json',
                       'spectra':len(full),'options':len(candidates)})
    mapping=HERE/'curator_private/CASE_MAPPING_DO_NOT_OPEN.json'
    save(mapping,{'utc':utc(),'seed':SEED,'cases':private,'labels_loaded':False})
    manifest={'utc':utc(),'status':'FROZEN_BLIND_POSTMORTEM_PACKETS','seed':SEED,'n_queries':40,'n_spectra':137,
        'selection':'all40 R69 queries, permutation by SHA256(seed|ORDER|opaque_source_query_id); no answer-based selection',
        'candidate_order':'SHA256(seed|OPTION|case_id|candidate_metric_key); model ranking provided separately',
        'counts':dict(counts),'cases':roster,'files':files,'source_pins':source_pins,'source_complete_pins':COMPLETE,
        'builder_sha256':sha(__file__),'mapping_commitment_sha256':sha(mapping),'metric_source_sha256':sha(ROOT/'tools/metric_key.py'),
        'blinded':['reference-withdrawal/control assignment','true structure','true formula','true rank','failure membership','source molecule/spectrum IDs','case-to-source mapping'],
        'available':['all137 full observed spectra','adduct/precursor/instrument/polarity/CE/base intensity',
            'top40 peaks per spectrum','original final25 plus mass-repair final25','all accepted generated proposals and analogue parents',
            'computed candidate chemistry','available uncalibrated model evidence and generation provenance'],
        'caveats':['Postmortem of an already evaluated panel; reviewers know aggregate outcomes, not individual answers.',
            'Model ranks/similarity can suggest familiarity; this is not blindness to model evidence.',
            'Candidate coverage is not guaranteed and true structures were never injected.',
            'Public NP identities are exposed to public weights; no independent class3 or leaderboard claim.',
            'An offline chemical interpretation is not a new trained-model result.'],
        'labels_read':False,'evaluation_private_read':False,'other_reserves_read':False,'GPU':False,'network':False,'submission':False}
    save(HERE/'BLIND_PACKET_MANIFEST.json',manifest)
    print(json.dumps({'status':manifest['status'],'counts':dict(counts),'manifest_sha256':sha(HERE/'BLIND_PACKET_MANIFEST.json'),
        'builder_sha256':manifest['builder_sha256'],'labels_read':False,'mapping_disclosed':False},indent=2))

if __name__=='__main__':main()
