"""Descriptive coverage audit of E7 vocabulary; not an independent experiment."""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).parent/'results'
labels=json.loads((OUT/'labels.json').read_text());rows=json.loads((OUT/'per_query.json').read_text())
groups=set(json.loads((ROOT/'submissions/small_group_e7/groups.json').read_text()))
with np.load(OUT/'retrieved_top100.npz') as z:top=z['joint_indices'][:,:25]
summary={}
for split in ['validation','evaluation','np_eval']:
    ids=[i for i,r in enumerate(rows) if r['split']==split]
    covered=[i for i in ids if labels['relations'][i]]
    vocab=[i for i in covered if any(r['query_group'] in groups for r in labels['relations'][i])]
    accessible=[i for i in vocab if any(r['query_group'] in groups and r['reference_index'] in top[i] for r in labels['relations'][i])]
    hydrogen=[i for i in covered if any(0 in [r['reference_group_atoms'],r['query_group_atoms']] for r in labels['relations'][i])]
    summary[split]=dict(total=len(ids),covered=len(covered),group_vocabulary_covers=len(vocab),top25_and_vocabulary=len(accessible),has_h_addition_or_deletion_analogue=len(hydrogen))
summary['note']='Descriptive oracle-label audit. Uses E6 joint retrieval, not the E7 baseline retrieval; not an E7 accuracy estimate. Top25 saved uses stable tie order; primary E6 metrics use exact tie expectations.'
(OUT/'vocabulary_coverage.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2))
