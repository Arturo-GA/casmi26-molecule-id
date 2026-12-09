"""Apply the frozen Exp59 model to the retained Enveda isomer challenge."""

from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cohort import HERE, PROTON, digest, freeze, read
from fragment_features import NAMES, group_features, observation, profile
from profiles import EXP19, EXP57
from train import compare, metrics


sys.path.insert(0,str(EXP19))
from prepare import BANK, metadata_catalogue
from score_blind import canonical


def load_original_bank(challenge, subset=False):
    bank = HERE/'challenge_bank' if subset else EXP19/'catalogue_cache/bank_full'
    path = bank/'bank.json'
    stamp = read(path)
    if subset and stamp['challenge_sha256']!=digest(challenge):
        raise ValueError('The scoped bank was compiled for another frozen challenge')
    if not subset and not stamp['complete_original_catalogue']:
        raise ValueError('The held-out test needs the complete catalogue bank')
    if any(digest(bank/f)!=h for f,h in stamp['sha256'].items()):
        raise ValueError('An ICEBERG bank array changed')
    if any(digest(BANK/f)!=h for f,h in stamp['source_catalogue'].items()):
        raise ValueError('The packed catalogue source changed')
    arrays = {f:np.load(bank/f'{f}.npy',mmap_mode='r') for f in ('offset','mz_centi','weights','attempted')}
    return arrays,digest(path)


def load_truth_profiles():
    stamp = read(EXP57/'simulations.json')
    files = {}
    for name, rec in stamp['files'].items():
        path = EXP57/'profiles'/name
        if digest(path)!=rec['output']:
            raise ValueError(f'Changed independent target profile file {name}')
        files.update(read(path))
    return files,digest(EXP57/'simulations.json')


def heldout_rows(model, bench, all_profiles, source, meta, arrays):
    groups = read(HERE/'groups.json')
    train_formulas = set(groups)
    train_smiles = {c['key'] for group in groups.values() for c in group['candidates']}
    train_scaffolds = {c['scaffold'] for group in groups.values() for c in group['candidates']}
    outputs, skipped = [],Counter()
    for identity, scans in source.groupby('inchikey14'):
        exam = bench[identity]
        if not exam['candidates']:
            skipped['no_rivals_in_original_challenge']+=1
            continue
        if exam['truth'] in train_smiles or exam['scaffold'] in train_scaffolds:
            raise ValueError('Training contains a retained truth identity or retained generic scaffold')
        mols = [dict(smiles=exam['truth_smiles'])]
        sims = [profile(all_profiles.get(exam['truth_smiles']),exam['mass'])]
        rival_keys = set(exam['candidates'])
        missing = False
        for key,row in exam['candidates'].items():
            if not arrays['attempted'][row]:
                raise ValueError('Complete original bank omitted a frozen rival row')
            first,last = arrays['offset'][row:row+2]
            if last<=first:
                missing = True
                continue
            smi = meta.smiles[row]
            if canonical(smi)!=key:
                raise ValueError('Frozen challenge row official key changed')
            mols.append(dict(smiles=smi))
            sims.append((np.asarray(arrays['mz_centi'][first:last],dtype=float)/100,np.asarray(arrays['weights'][first:last])))
        if missing or sims[0] is None:
            skipped['incomplete_profile_window']+=1
            continue
        good = []
        for row in scans.itertuples():
            if abs(row.precursor_mz-exam['mass']-PROTON)>max(.02,exam['mass']*25e-6):
                continue
            obs = observation(row)
            if obs is not None:
                good.append(obs)
        if not good:
            skipped['no_valid_spectrum']+=1
            continue
        x = group_features(mols,sims,good)
        outputs.append(compare(dict(raw=identity,formula=exam['formula'],scaffold=exam['scaffold'],correct=0,
                                    features=x.tolist(),scans=len(good),formula_seen=exam['formula'] in train_formulas,
                                    shared_rival_identities=len(train_smiles&rival_keys),truth_in_catalogue=exam['present']),
                               model['adapted'], model['shuffled']))
    return outputs,skipped


def main(subset=False):
    model_file = HERE/'model.json'
    stamp = read(HERE/'cv_results.json')
    model = read(model_file)
    if stamp['model']!=digest(model_file) or model['features']!=NAMES or model['fragment_features']!=digest(HERE/'fragment_features.py'):
        raise ValueError('The trained Exp59 model or recipes changed')
    challenge = EXP57/'isomer_candidates.json'
    exam = read(challenge)
    section = read(EXP57/'isomer_freeze.json')
    if digest(challenge)!=section['selection'] or digest(challenge)!=read(HERE/'cohort.json')['heldout']:
        raise ValueError('Independent Enveda challenge files changed')
    arrays,bankstamp = load_original_bank(challenge,subset)
    spectra = EXP57/'training_spectra.parquet'
    if digest(spectra)!=read(EXP57/'cohort.json')['selection']:
        raise ValueError('Frozen held-out measured spectra changed')
    source = pd.read_parquet(spectra).query('ingest_lib == "enveda-np-examples"')
    if set(source.inchikey14)!=set(exam):
        raise ValueError('Challenge truth spectra and definitions differ')
    all_profiles,truth_profiles = load_truth_profiles()
    rows,omissions = heldout_rows(model,exam,all_profiles,source,metadata_catalogue(),arrays)
    summary = metrics(rows,'scaffold')
    unseen_formula = [r for r in rows if not r['formula_seen']]
    nonshared = [r for r in rows if not r['shared_rival_identities']]
    exposure = dict(seen_formula=sum(r['formula_seen'] for r in rows),
                    group_with_training_rivals=sum(bool(r['shared_rival_identities']) for r in rows),
                    direct_truth=0, generic_truth_scaffold=0)
    cv = stamp['summary']['arms']
    test = summary['arms']
    opens = all(all(arm['adapted']['mrr']>arm[other]['mrr'] for other in ('native','shuffled')) for arm in (cv,test))
    output = HERE/('heldout_subset_results.json' if subset else 'heldout_results.json')
    freeze(output,dict(summary=summary,omissions=dict(omissions),exposure=exposure,
                                            all_challenge_groups=len(exam), groups_with_rivals=sum(bool(x['candidates']) for x in exam.values()),
                                            unseen_formula=metrics(unseen_formula,'scaffold') if unseen_formula else None,
                                            no_shared_rival=metrics(nonshared,'scaffold') if nonshared else None,
                                            eligible_for_transfer=opens,rows=rows,bank_sha=bankstamp,model=digest(model_file),
                                            truth_profiles=truth_profiles,challenge=digest(challenge),code=digest(Path(__file__))))
    print(summary,dict(omissions),exposure,'eligible_external_transfer',opens,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):
        main('--challenge-bank' in sys.argv[1:])
