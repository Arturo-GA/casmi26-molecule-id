"""Freeze an anonymous MS2Forge feasibility cohort and measure formula ceilings."""

from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(HERE/'upstream'))
from utils.formula import InputFailure, parse_formula

PANELS={'rypar':ROOT/'exp03/panel','ciead':ROOT/'exp03/panel/ciead','myco':ROOT/'exp07/myco_panel'}
BASE={'rypar':ROOT/'exp03/base531/results','ciead':ROOT/'exp03/base531/ciead/results','myco':ROOT/'exp07/base531/results'}
EXP19=ROOT/'exp19/competition_candidate/parity'
PROTON=1.007276466621
PT=Chem.GetPeriodicTable()
ENCODER_ELEMENTS={'H','C','N','O','F','S','Cl','Br','I'}


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


def formula_mass(form):
    return sum(PT.GetMostCommonIsotopeMass(PT.GetAtomicNumber(element))*n for element,n in form.counts)


def eligible_scans(rows,mass):
    accepted=[]
    for row in rows.itertuples(index=False):
        observed=row.precursor_mz-PROTON
        if abs(observed-mass)>observed*1e-5:
            continue
        x=np.asarray(row.ms2_mzs)
        y=np.asarray(row.ms2_normalized_intensities)
        count=int((np.isfinite(x)&np.isfinite(y)&(x>0)&(y>0)&(x<row.precursor_mz-1.5)).sum())
        if count:
            accepted.append((count,row.spectrum_id,float(observed)))
    return sorted(accepted,key=lambda x:(-x[0],x[1]))


def freeze():
    records={}
    inputs={p.name:digest(p) for p in (HERE/'protocol.json',HERE/'preflight.py',HERE/'releases.json',HERE/'tags.json')}
    for panel,source in PANELS.items():
        blind=source/'blind/casmi_blind_panel.parquet'
        formula_path=ROOT/'exp11/results'/f'{panel}_paired_predictions.csv'
        prior=read(ROOT/'exp11/fingerprints/msg-aug/base_majority'/f'{panel}.json')
        replay=BASE[panel]/'replay_ranked.csv'
        replay_hash=read(replay.with_name('replay_audit.json'))
        if (digest(blind)!=read(blind.with_name('blind_manifest.json'))['sha256'] or digest(blind)!=prior['panel_sha256']
                or digest(formula_path)!=prior['input_formula_sha256'] or digest(replay)!=replay_hash['final_sha']
                or digest(blind)!=replay_hash['query_sha']):
            raise ValueError('Frozen source inputs differ')
        formulas=pd.read_csv(formula_path,keep_default_na=False).set_index('molecule_id').base_majority.to_dict()
        data=pd.read_parquet(blind)
        if set(formulas)!=set(data.molecule_id):
            raise ValueError('Formula predictions do not cover the entire blind source')
        rows={}
        for mid,group in data.groupby('molecule_id'):
            positive=group[group.adduct.eq('[M+H]+')]
            found=bool(len(positive))
            entry=dict(protonated=found,formula=formulas[mid],status='no_protonated_scan',
                       observed_mass=float((positive.precursor_mz-PROTON).median()) if found else None)
            if found:
                try:
                    parsed=parse_formula(formulas[mid])
                except InputFailure as error:
                    entry['status']=error.code
                else:
                    mass=formula_mass(parsed)
                    valid=eligible_scans(positive,mass)
                    entry.update(heavy_atoms=len(parsed.atomic_numbers),neutral_mass=mass,
                                 formula_elements_outside_fragment_encoder=sorted(set(dict(parsed.counts))-ENCODER_ELEMENTS),
                                 status='eligible' if valid else 'no_precursor_mass_compatible_scan')
                    if valid:
                        count,sid,neutral=valid[0]
                        entry.update(spectrum_id=sid,fragments=count,selected_scan_neutral_mass=neutral)
            rows[mid]=entry
        eligible=sorted((mid for mid,v in rows.items() if v['status']=='eligible'),
                        key=lambda mid:(rows[mid]['observed_mass'],mid))
        points=np.rint(np.linspace(0,len(eligible)-1,min(len(eligible),12))).astype(int)
        for i in points:
            mid=eligible[i]
            mass=rows[mid]['observed_mass']
            others=sorted((abs(rows[x]['observed_mass']-mass),x) for x in eligible if x!=mid)
            donor=others[0][1] if others and others[0][0]<=10. else None
            rows[mid].update(pilot=True,donor_id=donor,donor_spectrum_id=rows[donor]['spectrum_id'] if donor else None)
        records[panel]=rows
        inputs[blind.relative_to(ROOT).as_posix()]=digest(blind)
        inputs[formula_path.relative_to(ROOT).as_posix()]=digest(formula_path)
    write(HERE/'blind_preflight.json',dict(panels=records,inputs=inputs))
    print({panel:dict(Counter(r['status'] for r in rs.values())) for panel,rs in records.items()},flush=True)


def msg_training_inventory():
    """Use the existing public MSG cache as a local, version-qualified census."""
    archive=ROOT/'exp11/models/msg_all.tar.gz'
    labels=splits=None
    with tarfile.open(archive,'r|gz') as tar:
        for item in tar:
            if item.name.endswith('/labels.tsv'):
                labels=pd.read_csv(tar.extractfile(item),sep='\t',keep_default_na=False)
            elif item.name.endswith('/split.tsv'):
                splits=pd.read_csv(tar.extractfile(item),sep='\t',keep_default_na=False)
                break
    if labels is None or splits is None:
        raise ValueError('MSG cache misses labels or splits')
    split_key=next(k for k in ('name','spec','identifier') if k in splits)
    train=labels.merge(splits[splits.split.eq('train')][[split_key]],left_on='spec',right_on=split_key,validate='one_to_one')
    pos=train[train.ionization.eq('[M+H]+')].copy()
    support={}
    for f in pos.formula.unique():
        try:
            support[f]=len(parse_formula(f).atomic_numbers)
        except InputFailure:
            continue
    pos['atoms']=pos.formula.map(support)
    pos=pos[pos.atoms.notna()]
    neutral=pos.precursor.astype(float)-PROTON
    quantiles=lambda x: dict(zip(('min','p01','median','p99','max'),np.quantile(x,[0,.01,.5,.99,1]).tolist(),strict=True))
    return dict(archive_sha256=digest(archive),scope='Existing public MassSpecGym adapter cache. Exact checkpoint-specific preprocessing and training membership are unverified.',
                rows_by_split=splits.split.value_counts().to_dict(),training_rows=len(train),
                protonated_formula_accepted=len(pos),neutral_mass_da=quantiles(neutral),heavy_atoms=quantiles(pos.atoms)), set(train.inchikey)


def score():
    freeze_path=HERE/'blind_preflight.json'
    frozen=read(freeze_path)
    if frozen['inputs']['preflight.py']!=digest(HERE/'preflight.py') or frozen['inputs']['protocol.json']!=digest(HERE/'protocol.json'):
        raise ValueError('Preflight protocol changed')
    published,raw_keys=msg_training_inventory()
    metrics={}
    for panel,source in PANELS.items():
        official=read(ROOT/'exp23'/f'{panel}_official.json')['policies']
        paired=pd.read_csv(ROOT/'exp23'/f'{panel}_pairs.csv').query('policy == "ice_tail"').set_index('molecule_id')
        if (digest(BASE[panel]/'replay_ranked.csv')!=official['base']['lists_sha256']
                or digest(EXP19/f'{panel}_head_tail.csv')!=official['ice_tail']['lists_sha256']
                or int(paired.original_rank.gt(0).sum())!=official['base']['official_hits']
                or int(paired.final_rank.gt(0).sum())!=official['ice_tail']['official_hits']):
            raise ValueError('Prior paired ranking not authenticated')
        truth=read(source/'labels.json')
        rows=frozen['panels'][panel]
        if set(paired.index)!=set(rows) or {r['molecule_id'] for r in truth}!=set(rows):
            raise ValueError('Blind and answer IDs differ')
        excluded=set()
        if panel=='rypar':
            excluded={r['molecule_id'] for r in read(source/'label_qc.json')['exclude_from_sensitivity']}
        counts=Counter()
        domain_mz,domain_atoms=[],[]
        for gold in truth:
            mid=gold['molecule_id']
            if mid in excluded:
                continue
            counts['panel_ids']+=1
            r=rows[mid]
            counts['protonated']+=r['protonated']
            counts['actual_raw_msg_train_key_matches']+=gold.get('query_raw_key') in raw_keys
            counts['exact_formula_feasible']+=r['status']=='eligible'
            counts['model_formula_elements_absent_from_fragment_adapter']+=bool(r.get('formula_elements_outside_fragment_encoder'))
            truth_mol=Chem.MolFromSmiles(gold['smiles'])
            true_formula=rdMolDescriptors.CalcMolFormula(truth_mol)
            exact=r['status']=='eligible' and r['formula']==true_formula
            heavy_exact=(r['status']=='eligible' and
                         Counter(parse_formula(r['formula']).atomic_numbers)==Counter(
                             atom.GetAtomicNum() for atom in truth_mol.GetAtoms() if atom.GetAtomicNum()>1))
            counts['eligible_and_correct_formula']+=exact
            counts['eligible_and_correct_heavy_stoichiometry']+=heavy_exact
            counts['pilot_ids']+=r.get('pilot',False)
            counts['pilot_with_mass_matched_donor']+=r.get('donor_id') is not None
            if r['status']=='eligible':
                domain_mz.append(r['neutral_mass'])
                domain_atoms.append(r['heavy_atoms'])
                counts['over_public_msg_cache_max_mass']+=r['neutral_mass']>published['neutral_mass_da']['max']
                counts['over_public_msg_cache_max_atoms']+=r['heavy_atoms']>published['heavy_atoms']['max']
            for tag,column in [('base531','original_rank'),('exp19','final_rank')]:
                missed=bool(paired.at[mid,column]==0)
                counts[f'{tag}_misses']+=missed
                counts[f'{tag}_misses_with_eligible_correct_formula']+=exact and missed
                counts[f'{tag}_misses_with_eligible_correct_heavy_stoichiometry']+=heavy_exact and missed
        metrics[panel]=dict(counts=counts,eligible_neutral_mass_range_da=[min(domain_mz),max(domain_mz)],
                            eligible_heavy_atom_range=[min(domain_atoms),max(domain_atoms)],labels_sha256=digest(source/'labels.json'))
    write(HERE/'ceiling.json',dict(blind_preflight_sha256=digest(freeze_path),msg_cache=published,panels=metrics,
          inference_performed=False,paired_generator_effects=None))
    print(metrics,flush=True)


if __name__=='__main__':
    {'freeze':freeze,'score':score}[sys.argv[1]]()
