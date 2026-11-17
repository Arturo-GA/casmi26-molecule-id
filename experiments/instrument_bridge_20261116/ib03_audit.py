"""All-pair metadata/quantization audit; does not read or recalculate scores."""
from __future__ import annotations
import collections
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DATA=HERE/'data';INPUT=DATA/'ib02';OUT=DATA/'ib03';OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as limits
ELECTRON=.000548579909065
MAP={'[M+H]+':({'H':1},1),'[M-H]-':({'H':-1},-1),
     '[M+Na]+':({'Na':1},1),'[M+CH2O2-H]-':({'C':1,'H':1,'O':2},-1)}

def formula_counts(text):
    if not isinstance(text,str):return None
    text=''.join(text.split())
    if not re.fullmatch(r'(?:[A-Z][a-z]?\d*)+',text):return None
    out=collections.Counter()
    for element,n in re.findall(r'([A-Z][a-z]?)(\d*)',text):out[element]+=int(n) if n else 1
    return dict(out)

def main():
    cpu=time.process_time();wall=time.monotonic();resources=limits.resource_limits()
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from rdkit import Chem,rdBase,RDLogger
    from rdkit.Chem import Descriptors,rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    pa.set_cpu_count(1);pa.set_io_thread_count(1);RDLogger.DisableLog('rdApp.*');assert rdBase.rdkitVersion=='2026.03.3'
    def guard():limits.memory();assert time.process_time()-cpu<300
    # Hash immutability only; never parse these outcome files.
    protected=[INPUT/'per_pair_scores.json',HERE/'IB02_SCORE_FREEZE.json',HERE/'IB02_summary.json']
    before={str(p.relative_to(HERE)):limits.digest(p) for p in protected}
    selection=json.loads((INPUT/'selection.json').read_text());audit=json.loads((INPUT/'audit.json').read_text())
    required={int(k) for k in selection['rows']};assert len(required)==289 and len(selection['pairs'])==179
    contract=dict(created_utc=limits.utc(),all_correct_pairs=179,all_frozen_rows=289,
        protocol_sha256=limits.digest(HERE/'IB03_PROTOCOL.txt'),script_sha256=limits.digest(Path(__file__)),
        selection_sha256=limits.digest(INPUT/'selection.json'),protected_ib02_hashes=before,score_files_parsed=False,
        ion_map={k:dict(atom_delta=v[0],charge=v[1]) for k,v in MAP.items()},electron_mass_da=ELECTRON)
    assert not (HERE/'IB03_CONTRACT.json').exists(),'Preserve IB03 run'
    (HERE/'IB03_CONTRACT.json').write_text(json.dumps(contract,indent=2)+'\n',encoding='utf-8')
    roles=collections.defaultdict(set)
    for p in selection['pairs']:
        roles[p['source_row']].add('correct_source');roles[p['target_row']].add('target')
        if p['wrong_source_row'] is not None:roles[p['wrong_source_row']].add('wrong_source')
    cols=['normalized_smiles','molecular_formula','inchikey14','adduct','adduct_orig','ionization_mode',
          'precursor_mz','precursor_error_ppm','ingest_lib','instrument_type','collision_energy_ev','collision_energy_orig','collision_energy_orig_units']
    rows={};position=0;f=pq.ParquetFile(ROOT/'data/train.parquet')
    for batch in f.iter_batches(batch_size=32768,columns=cols,use_threads=False):
        ids=sorted(r for r in required if position<=r<position+len(batch))
        if ids:
            for rid,r in zip(ids,batch.take(pa.array([r-position for r in ids],type=pa.int32())).to_pylist()):rows[rid]=r
        position+=len(batch);guard()
    assert set(rows)==required
    periodic=Chem.GetPeriodicTable();enumerator=rdMolStandardize.TautomerEnumerator();chem_cache={};result=[]
    def chemistry(smi):
        if smi in chem_cache:return chem_cache[smi]
        mol=Chem.MolFromSmiles(smi) if smi else None
        if mol is None:value=dict(status='invalid_smiles')
        else:
            mh=Chem.AddHs(mol);composition=dict(collections.Counter(a.GetSymbol() for a in mh.GetAtoms()))
            isotope_counts=collections.Counter((a.GetSymbol(),a.GetIsotope()) for a in mh.GetAtoms() if a.GetIsotope())
            raw=Chem.MolToInchiKey(mol)[:14];no_stereo=Chem.Mol(mol);Chem.RemoveStereochemistry(no_stereo)
            canonical=enumerator.Canonicalize(no_stereo);key=Chem.MolToInchiKey(canonical)[:14]
            value=dict(status='valid',raw_key14=raw,metric_key14=key,formula=rdMolDescriptors.CalcMolFormula(mol),composition=composition,
              exact_mass=rdMolDescriptors.CalcExactMolWt(mol),average_mass=Descriptors.MolWt(mol),
              formal_charge=Chem.GetFormalCharge(mol),components=len(Chem.GetMolFrags(mol)),
              isotopes=[dict(element=e,isotope=i,count=n) for (e,i),n in sorted(isotope_counts.items())],canonical_smiles=Chem.MolToSmiles(canonical,isomericSmiles=False))
        chem_cache[smi]=value;return value
    def ion_masses(c):
        if c['status']!='valid' or c['formal_charge']!=0 or c['components']!=1:return {}
        expected={}
        for name,(delta,z) in MAP.items():
            if any(c['composition'].get(e,0)+n<0 for e,n in delta.items()):continue
            expected[name]=(c['exact_mass']+sum(periodic.GetMostCommonIsotopeMass(periodic.GetAtomicNumber(e))*n for e,n in delta.items())-z*ELECTRON)/abs(z)
        return expected
    # Algebraic atom/charge checks independent of all recorded precursors.
    methane=chemistry('C');test=ion_masses(methane)
    assert abs((test['[M+H]+']+test['[M-H]-'])/2-methane['exact_mass'])<1e-10
    assert abs((test['[M+Na]+']-test['[M+H]+'])-(periodic.GetMostCommonIsotopeMass(11)-periodic.GetMostCommonIsotopeMass(1)))<1e-10
    for rid,r in sorted(rows.items()):
        c=chemistry(r['normalized_smiles']);stored=selection['rows'][str(rid)]
        assert c['status']=='valid' and c['metric_key14']==stored['metric_key14'] and c['raw_key14']==r['inchikey14']
        masses=ion_masses(c);adduct=r['adduct'];prec=r['precursor_mz'];expected=masses.get(adduct)
        fcounts=formula_counts(r['molecular_formula']);formula_status='unknown' if fcounts is None else ('matches' if fcounts==c['composition'] else 'differs')
        sign=MAP[adduct][1] if adduct in MAP else None
        polarity_ok=(sign==1 and r['ionization_mode']=='positive') or (sign==-1 and r['ionization_mode']=='negative')
        da=prec-expected if expected is not None else None;ppm=da/expected*1e6 if expected is not None else None
        alternatives=dict(masses)
        if c['formal_charge']==0 and c['components']==1:alternatives.update(neutral_mono=c['exact_mass'],neutral_average=c['average_mass'])
        residuals={name:dict(theoretical_mz=m,error_da=prec-m,error_ppm=(prec-m)/m*1e6) for name,m in alternatives.items()}
        match10=[name for name,v in residuals.items() if abs(v['error_ppm'])<=10]
        match20=[name for name,v in residuals.items() if abs(v['error_ppm'])<=20]
        rounded=[d for d in range(7) if expected is not None and abs(prec-round(expected,d))<=1e-6]
        path=INPUT/'arrays'/f'row_{rid}.npz';assert limits.digest(path)==audit['rows'][str(rid)]['array_sha256']
        with np.load(path,allow_pickle=False) as ar:mz=ar['mz'];intensity=ar['intensity']
        weights=intensity/intensity.sum();precision={}
        for d in range(7):
            near=np.abs(mz-np.round(mz,d))<=1e-6
            precision[str(d)]=dict(peak_fraction=float(near.mean()),intensity_fraction=float(weights[near].sum()))
        d95=next((d for d in range(7) if precision[str(d)]['peak_fraction']>=.95),None)
        coarse=len(mz)>=5 and d95 is not None and d95<=1
        coherent=expected is not None and polarity_ok and formula_status=='matches' and abs(ppm)<=20
        result.append(dict(row_id=rid,roles=sorted(roles[rid]),metric_key14=c['metric_key14'],source=r['ingest_lib'],instrument=r['instrument_type'],
          adduct=adduct,adduct_original=r['adduct_orig'],polarity=r['ionization_mode'],observed_precursor_mz=prec,
          supplied_precursor_error_ppm=r['precursor_error_ppm'],collision_energy_ev=r['collision_energy_ev'],
          collision_energy_orig=r['collision_energy_orig'],collision_energy_orig_units=r['collision_energy_orig_units'],
          structure=c,published_formula=r['molecular_formula'],public_formula_status=formula_status,
          declared_ion_supported=expected is not None,polarity_consistent=polarity_ok,theoretical_declared_precursor=expected,
          declared_error_da=da,declared_error_ppm=ppm,declared_within10ppm=ppm is not None and abs(ppm)<=10,
          declared_within20ppm=ppm is not None and abs(ppm)<=20,alternative_residuals=residuals,
          conventions_matching10ppm=match10,conventions_matching20ppm=match20,declared_rounding_decimal_matches=rounded,
          stored_mass_precision=precision,smallest_decimal_count95=d95,coarsely_quantized=coarse,
          precision_unknown=len(mz)<5 or d95 is None,peak_count=len(mz),min_mz=float(mz.min()),max_mz=float(mz.max()),
          fraction_peaks_above_precursor_plus05=float((mz>prec+.5).mean()),intensity_above_precursor_plus05=float(weights[mz>prec+.5].sum()),
          intensity_near_precursor=float(weights[np.abs(mz-prec)<=.02].sum()),metadata_coherent=coherent))
        guard()
    byrow={r['row_id']:r for r in result};pair_results=[]
    for pi,p in enumerate(selection['pairs']):
        a,b=byrow[p['source_row']],byrow[p['target_row']];ca,cb=a['structure'],b['structure']
        chemistry_equal=ca['composition']==cb['composition'] and ca['formal_charge']==cb['formal_charge'] and ca['isotopes']==cb['isotopes'] and abs(ca['exact_mass']-cb['exact_mass'])<1e-6
        coherent=a['metadata_coherent'] and b['metadata_coherent'] and chemistry_equal and a['adduct']==b['adduct']
        pair_results.append(dict(pair_index=pi,arm=p['arm'],metric_key14=p['metric_key14'],source_row=p['source_row'],target_row=p['target_row'],
          row_chemistry_equal=chemistry_equal,neutral_mass_difference_da=cb['exact_mass']-ca['exact_mass'],
          metadata_coherent=coherent,source_coarse=a['coarsely_quantized'],target_coarse=b['coarsely_quantized'],
          source_precision_unknown=a['precision_unknown'],target_precision_unknown=b['precision_unknown'],
          coherent_and_not_coarse=coherent and not a['coarsely_quantized'] and not b['coarsely_quantized'] and not a['precision_unknown'] and not b['precision_unknown']))
    rowpath=OUT/'rows.json';pairpath=OUT/'pairs.json';rowpath.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');pairpath.write_text(json.dumps(pair_results,indent=2)+'\n',encoding='utf-8')
    def row_stats(rr):
        return dict(rows=len(rr),metric_identities=len({r['metric_key14'] for r in rr}),declared_ion_supported=sum(r['declared_ion_supported'] for r in rr),
          formula_status=dict(collections.Counter(r['public_formula_status'] for r in rr)),polarity_inconsistent=sum(not r['polarity_consistent'] for r in rr),
          declared_within10ppm=sum(r['declared_within10ppm'] for r in rr),declared_within20ppm=sum(r['declared_within20ppm'] for r in rr),
          metadata_coherent=sum(r['metadata_coherent'] for r in rr),coarsely_quantized=sum(r['coarsely_quantized'] for r in rr),
          precision_unknown=sum(r['precision_unknown'] for r in rr),d95_counts=dict(collections.Counter(str(r['smallest_decimal_count95']) for r in rr)),
          conventions_matching10ppm=dict(collections.Counter(name for r in rr for name in r['conventions_matching10ppm'])),
          precursor_rounding_explanation_without_20ppm=sum(bool(r['declared_rounding_decimal_matches']) and not r['declared_within20ppm'] for r in rr),
          mean_fraction_integer_peaks=float(np.mean([r['stored_mass_precision']['0']['peak_fraction'] for r in rr])) if rr else None,
          mean_fraction_one_decimal_peaks=float(np.mean([r['stored_mass_precision']['1']['peak_fraction'] for r in rr])) if rr else None)
    strata=[]
    for tag in sorted({(r['source'],r['instrument'],'|'.join(r['roles'])) for r in result}):
        rr=[r for r in result if (r['source'],r['instrument'],'|'.join(r['roles']))==tag]
        strata.append(dict(source=tag[0],instrument=tag[1],roles=tag[2],**row_stats(rr)))
    pair_strata={}
    for arm in ['comparable','matched_changed','changed_only']:
        rr=[r for r in pair_results if r['arm']==arm]
        pair_strata[arm]=dict(pairs=len(rr),identities=len({r['metric_key14'] for r in rr}),chemistry_mismatch=sum(not r['row_chemistry_equal'] for r in rr),
          metadata_coherent=sum(r['metadata_coherent'] for r in rr),coherent_and_not_coarse=sum(r['coherent_and_not_coarse'] for r in rr),
          coarse_source=sum(r['source_coarse'] for r in rr),coarse_target=sum(r['target_coarse'] for r in rr),
          precision_unknown=sum(r['source_precision_unknown'] or r['target_precision_unknown'] for r in rr))
    after={str(p.relative_to(HERE)):limits.digest(p) for p in protected};assert before==after
    summary=dict(status='complete_all_frozen_pairs_acquisition_audit',all_rows=row_stats(result),pair_strata=pair_strata,
        source_instrument_role_strata=strata,actual_structure_metric_alias_chemistry_mismatches=sum(not r['row_chemistry_equal'] for r in pair_results),
        ib02_files_unchanged=True,ib02_hashes=after,ib02_scores_read_or_recomputed=False,heldout_rows_materialized=0,
        row_audit_sha256=limits.digest(rowpath),pair_audit_sha256=limits.digest(pairpath),protocol_sha256=limits.digest(HERE/'IB03_PROTOCOL.txt'),
        code_sha256=limits.digest(Path(__file__)),contract_sha256=limits.digest(HERE/'IB03_CONTRACT.json'),
        cpu_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall,memory=limits.memory(),resources=resources,
        limits=['Stored quantization is not resolving power.','Matching an alternative convention does not prove it was intended.',
          'Coherent subsets are posthoc-informed candidates for a new protocol, not repaired validation.','No global claim about timsTOF or model identification.'])
    (HERE/'IB03_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8');guard()
    print(json.dumps({k:v for k,v in summary.items() if k not in ['source_instrument_role_strata','resources','limits']}),flush=True)
    for r in strata:print(json.dumps(r),flush=True)
if __name__=='__main__':main()
