"""Retrospective source transfer with predictions frozen before query truth."""

from bisect import bisect_left, bisect_right
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import Descriptors


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/'exp65'))
import cohort
from score import fingerprint, rank_key


FILES = HERE/'files'
SOURCES = {'ms2mol':'ms2mol_preds_mh.pq','hybrid':'hybrid_preds_mh.pq',
           'cosmic':'enpkg_data_with_threshold.tsv.gz'}
METHODS = ('real','donor','mass','recurrence')


def path_digests(paths):
    return {p.relative_to(ROOT).as_posix():cohort.digest(p) for p in paths}


def load_sources():
    seal = cohort.read(HERE/'downloads_15097097.json')
    for filename in SOURCES.values():
        assert cohort.digest(FILES/filename) == seal[filename]['sha256']
    m = pd.read_parquet(FILES/SOURCES['ms2mol'])
    h = pd.read_parquet(FILES/SOURCES['hybrid'])
    cs = pd.read_csv(FILES/SOURCES['cosmic'], sep='\t')
    index_intersection = h.index.intersection(m.index)
    info = dict(cosmic_total=len(cs), cosmic_known=int(cs.confidence_score.ge(.5).sum()),
                cosmic_distinct_features=cs.feature_id.nunique(),
                libraries=cs.library_massive_id.value_counts().to_dict(),
                predicted_overlap_indices=len(index_intersection),
                predicted_indices_with_same_species=int((h.wikidata_species_id.loc[index_intersection] ==
                                                         m.wikidata_species_id.loc[index_intersection]).sum()),
                against_cosmic_index_species={'ms2mol':int((m.wikidata_species_id == cs.wikidata_species_id.reindex(m.index)).sum()),
                                              'hybrid':int((h.wikidata_species_id == cs.wikidata_species_id.reindex(h.index)).sum())})
    source_frames = {'ms2mol':m[np.isfinite(m.ms2mol_score)].rename(columns={'ms2mol_pred':'smiles'}),
                     'hybrid':h.rename(columns={'hybrid_pred':'smiles'}),
                     'cosmic':cs[cs.adduct.eq('[M+H]+') & cs.confidence_score.ge(.5)]}
    table = pd.concat((frame[['smiles','wikidata_species_id']].assign(source=source)
                       for source,frame in source_frames.items()),ignore_index=True)
    info['inputs'] = {source:{'rows':len(frame),'smiles':frame.smiles.nunique(),
                              'species':frame.wikidata_species_id.nunique()} for source,frame in source_frames.items()}
    protonated = cs[cs.adduct.eq('[M+H]+')]
    info['cosmic_protonated'] = dict(rows=len(protonated), known=int(protonated.confidence_score.ge(.5).sum()),
                                   sources=protonated.library_massive_id.value_counts().to_dict())
    return table.dropna().drop_duplicates(),info


def blind_queries():
    tasks, files = {}, []
    for panel in cohort.PANELS:
        parquet,_, options = cohort.entries(panel)
        files.append(parquet)
        candidates = (o for views in options.values() for o in views if o['adduct'] == '[M+H]+')
        selected = {o['id']:dict(o,donor=cohort.donor(o,options)) for o in candidates}
        tasks[panel] = selected
    targets = sorted({case['mass'] for panel in tasks.values() for case in panel.values()})
    return tasks,targets,files


def candidate_batch(task):
    smiles, targets = task
    result = []
    failures = 0
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None or len(Chem.GetMolFrags(mol))!=1 or Chem.GetFormalCharge(mol):
            failures += 1
            continue
        mass = Descriptors.ExactMolWt(mol)
        i = bisect_left(targets,mass/1.00001)
        if i<len(targets) and targets[i]<=mass/.99999:
            official = rank_key(s)
            if official:
                result.append((s,mass,official))
    return result,failures


def candidate_inventory(table, targets):
    smiles = sorted(set(table.smiles))
    tasks = [(smiles[i:i+1500],targets) for i in range(0,len(smiles),1500)]
    rows, invalid = [], 0
    with ProcessPoolExecutor(max_workers=2) as pool:
        for matched,failed in pool.map(candidate_batch,tasks):
            rows.extend(matched)
            invalid += failed
    print('Matched',len(rows),'of',len(smiles),'SMILES strings',flush=True)
    lookup = pd.DataFrame(rows,columns=['smiles','mass','metric'])
    selected = table.merge(lookup,on='smiles',validate='many_to_one')
    entries = []
    for (mass,metric),sub in selected.groupby(['mass','metric'],sort=True):
        choices = tuple(sorted(set(sub.smiles)))
        species = {source:sorted(set(g.wikidata_species_id)) for source,g in sub.groupby('source')}
        entries.append(dict(mass=float(mass),metric=metric,smiles=choices,species=species))
    return entries,dict(input_smiles=len(smiles),invalid_or_charged_removed=invalid,matched_smiles=len(rows),
                        matched_metric=len({r['metric'] for r in entries}))


def spectrum_logits(panel):
    from score_fpnet import BITS, CHECKPOINT

    path = ROOT/f'exp37/{panel}_logits.npz' if panel!='mfsa' else ROOT/'exp55/run/mfsa_logits.npz'
    receipt = path.with_suffix('.json')
    query = ROOT/cohort.PANELS[panel]/'blind/casmi_blind_panel.parquet'
    cohort_hash = cohort.read(receipt)
    deps = {'query':cohort.digest(query),'bits':cohort.digest(BITS),'weights':cohort.digest(CHECKPOINT)}
    assert cohort_hash['deps'] == deps and cohort.digest(path) == cohort_hash.get('output',cohort_hash.get('sha256'))
    with np.load(path,allow_pickle=False) as a:
        result = dict(zip(a['ids'],a['values'],strict=True))
    return result,[path,receipt,BITS,CHECKPOINT]


def frozen_lists():
    exp64 = ROOT/'exp64/blind.json'
    exp62 = ROOT/'exp62/native_mfsa/blind_pubchem/blind_decisions.json'
    s64 = exp64.with_name('freeze.json')
    s62 = exp62.with_name('predictions_freeze.json')
    assert cohort.digest(exp64)==cohort.read(s64)['blind']
    assert cohort.digest(exp62)==cohort.read(s62)['decisions_sha256']
    result = {panel:{mid:entry['actual']['frnet_ice_tail'] for mid,entry in subset.items()}
              for panel,subset in cohort.read(exp64).items()}
    result['mfsa'] = {mid:by['all_pubchem_and_main_pool']['base'] for mid,by in cohort.read(exp62).items()}
    return result,[exp64,s64,exp62,s62]


def pool(case,entries,masses,logits):
    pos = case['mass']
    found = entries[bisect_left(masses,pos*.99999):bisect_right(masses,pos*1.00001)]
    structures = {}
    donor = case['donor']['id'] if case['donor'] is not None else None
    for row in found:
        ppm = abs((row['mass']/pos-1)*1e6)
        example = structures.setdefault(row['metric'],dict(arms={},species={}))
        for source,ids in row['species'].items():
            example['species'].setdefault(source,set()).update(ids)
        for smiles in row['smiles']:
            packed = fingerprint(smiles)
            scores = {'mass':-round(ppm,8)}
            if packed is not None:
                for arm, source in [('real',case['id']),('donor',donor)]:
                    if source in logits:
                        scores[arm]=round(float(logits[source][packed].sum(dtype=np.float64)),8)
            for arm,value in scores.items():
                option = (value,smiles)
                if arm not in example['arms'] or example['arms'][arm] < option:
                    example['arms'][arm] = option
    for item in structures.values():
        item['species'] = {name:len(ids) for name,ids in item['species'].items()}
        item['arms']['recurrence'] = (max(item['species'].values()),item['arms']['mass'][1])
    return structures


def predict():
    assert rdBase.rdkitVersion == '2026.03.3'
    sources,info = load_sources()
    queries,targets,inputs = blind_queries()
    baseline, deps = frozen_lists()
    inputs.extend(deps+[FILES/n for n in SOURCES.values()]+[HERE/'downloads_15097097.json',HERE/'PROTOCOL.md',Path(__file__)])
    candidates,census = candidate_inventory(sources,targets)
    masses = [c['mass'] for c in candidates]
    data = {}
    for panel, cases in queries.items():
        logits,deps = spectrum_logits(panel)
        inputs.extend(deps)
        by = {}
        for mid,case in cases.items():
            choices = pool(case,candidates,masses,logits)
            current = baseline[panel][mid]
            rankings, selected = {},{}
            for arm in METHODS:
                order = sorted(((key,*entry['arms'][arm]) for key,entry in choices.items() if arm in entry['arms']),
                               key=lambda entry:(-entry[1],entry[0]))
                repeated = [entry for entry in order if max(choices[entry[0]]['species'].values())>=2]
                rankings[arm] = order
                selected[arm]=None
                if repeated and repeated[0][0] not in current:
                    if len(repeated)==1 or repeated[0][1]>repeated[1][1]:
                        selected[arm]=repeated[0]
            by[mid]=dict(case=case,baseline=current,candidates={key:r['species'] for key,r in choices.items()},
                         rankings=rankings,selected=selected)
        data[panel]=by
        counts = Counter(arm for r in by.values() for arm,choice in r['selected'].items() if choice)
        print(panel,len(by),sum(len(r['candidates']) for r in by.values()),counts,flush=True)
    out = HERE/'sealed.json.gz'
    out.write_bytes(gzip.compress(json.dumps(data,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    cohort.dump(HERE/'prediction_freeze.json',dict(paths=path_digests(inputs),output=cohort.digest(out),
                 source_summary=info,candidate_inventory=census))


if __name__ == '__main__':
    RDLogger.DisableLog('rdApp.*')
    predict()
