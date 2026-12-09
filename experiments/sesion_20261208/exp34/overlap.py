"""Audit canonical exposure of source connectivities in exact precursor windows."""

from collections import Counter, defaultdict
import sys

import numpy as np
import pandas as pd
from rdkit import Chem

from inventory import HERE, ROOT, digest, query_panels, read, windows, write

sys.path.insert(0,str(ROOT/'exp03/panel'))
from build import TRAIN, heavy_formula, reference_census, train_census


def main():
    candidates=HERE/'candidate_metadata.parquet'
    supplemental=HERE/'extra_spectra.parquet'
    frame=pd.read_parquet(candidates)
    frame=frame[frame.exact & frame.chemistry_qa]
    if supplemental.exists():
        extra=pd.read_parquet(supplemental)
        exact,_,_=windows(extra,query_panels())
        frame=pd.concat([frame,extra[exact]],ignore_index=True)
    targets=defaultdict(list)
    formulas=defaultdict(set)
    for row in frame.itertuples(index=False):
        formula=heavy_formula(Chem.MolFromSmiles(row.SMILES))
        formulas[formula].add(row.metric_key)
        raw=Chem.MolToInchiKey(Chem.MolFromSmiles(row.SMILES))[:14]
        targets[row.metric_key].append((row.track,dict(smiles=row.SMILES),{},raw))
    train,stats=train_census(formulas,targets)
    known,hashes=reference_census(formulas)
    identities={key:dict(in_train=key in train,reference_rows=dict(known[key]),
                         tracks=sorted({item[0] for item in items})) for key,items in targets.items()}
    details={}
    for track,group in frame.groupby('track'):
        keys=set(group.metric_key)
        counts=Counter()
        for key in keys:
            counts['in_train']+=key in train
            counts['in_any_frozen_reference']+=bool(known[key])
            counts['in_any_train_or_frozen_reference']+=bool(key in train or known[key])
            counts['unique_to_this_source_among_examined_sources']+=len(identities[key]['tracks'])==1
        details[track]=dict(matching_precursor_rows=len(group),connectivities=len(keys),**counts)
    write(HERE/'identity_overlap.json',dict(identities=identities,tracks=details,train_census=stats,
          train_sha256=digest(TRAIN),reference_sha256=hashes))
    print(details,flush=True)


if __name__=='__main__':
    main()
