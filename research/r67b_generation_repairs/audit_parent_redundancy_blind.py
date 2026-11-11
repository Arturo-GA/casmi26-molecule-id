"""Aggregate blinded generation traces, without labels or target identities."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog('rdApp.*')
ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'experiments/r67b_generation_repairs/output/r67b_predictions.jsonl'
records = [json.loads(line) for line in SOURCE.read_text(encoding='utf-8').splitlines() if line.strip()]
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

def distribution(values):
    a = np.asarray(values, dtype=float)
    if not len(a):
        return {'n': 0}
    return {'n': len(a), 'min': float(a.min()), 'median': float(np.median(a)),
            'mean': float(a.mean()), 'max': float(a.max()), 'sum': float(a.sum())}

report = {'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
          'labels_read': False, 'per_query_output': False,
          'fingerprint_diagnostic': 'Morgan radius2 2048 bits, chirality default false; NOT public selected FP bits',
          'limitations': ['Only visited parents are logged; eligible ranks7-100 and discarded parents unobserved.',
                          'No grouping, difficulty, labels, predictions evaluation or target-SMILES joins.',
                          'Fingerprint similarity is a redundancy diagnostic, not proved chemical reach.'],
          'arms': {}}
for mode in sorted({r['arm'] for r in records}):
    rows = [r for r in records if r['arm'] == mode]
    pairs, q_mean, q_max, parent_counts, sim, apps, raw, combos, unique_counts = [], [], [], [], [], [], [], [], []
    pair_jaccards = []
    caps = Counter()
    counts = Counter()
    for row in rows:
        audit = row['generation_audit']
        if audit is None:
            caps['no_generation_audit'] += 1
            continue
        assert audit['audit_complete']
        parents = audit['parents']
        parent_counts.append(len(parents))
        n_zero_combo = sum(p['matching_combos'] == 0 for p in parents)
        caps['parents_zero_matching_combos'] += n_zero_combo
        caps['parents_zero_reaction_applications'] += sum(p['reaction_applications'] == 0 for p in parents)
        caps['parents_zero_raw_returned'] += sum(p['raw_returned'] == 0 for p in parents)
        caps['queries_atleast_one_zero_combo_parent'] += n_zero_combo > 0
        caps['queries_all_parents_zero_combo'] += bool(parents) and n_zero_combo == len(parents)
        caps['accepted_total_cap_reached'] += bool(audit['accepted_total_cap_reached'])
        counts.update(audit['counts'])
        fps, keys = [], []
        for p in parents:
            mol = Chem.MolFromSmiles(p['parent_smiles'])
            assert mol is not None
            fps.append(gen.GetFingerprint(mol))
            keys.append(Chem.MolToSmiles(mol, isomericSmiles=False))
            sim.append(p['similarity']); apps.append(p['reaction_applications'])
            raw.append(p['raw_returned']); combos.append(p['matching_combos'])
            caps['reaction_budget_exhausted'] += bool(p['reaction_budget_exhausted'])
            caps['parent_output_cap_reached'] += bool(p['parent_output_cap_reached'])
        unique_counts.append(len(set(keys)))
        qp = [DataStructs.TanimotoSimilarity(fps[i],fps[j]) for i,j in itertools.combinations(range(len(fps)),2)]
        pairs.extend(qp)
        if qp:
            q_mean.append(float(np.mean(qp))); q_max.append(max(qp))
            caps['queries_with_pair_tanimoto_ge085'] += max(qp)>=.85
            caps['queries_with_pair_tanimoto_ge095'] += max(qp)>=.95
        products = {int(p['sid']): set() for p in parents}
        for p in audit['products']:
            key=p.get('score_key')
            if key:
                products[int(p['parent_sid'])].add(key)
        for a,b in itertools.combinations(products.values(),2):
            if a or b:
                pair_jaccards.append(len(a&b)/len(a|b))
    report['arms'][mode] = {'queries':len(rows),'parents_per_query':distribution(parent_counts),
        'unique_nonstereo_canonical_parent_smiles_per_query':distribution(unique_counts),
        'parent_spectral_similarity':distribution(sim),'reaction_applications_per_parent':distribution(apps),
        'raw_returned_per_parent':distribution(raw),'matching_combos_per_parent':distribution(combos),
        'parent_pair_morgan_tanimoto':distribution(pairs),'mean_pair_similarity_per_query':distribution(q_mean),
        'max_pair_similarity_per_query':distribution(q_max),
        'parent_product_jaccard_for_nonempty_union':distribution(pair_jaccards),
        'counts':dict(counts),'caps_or_query_flags':dict(caps),
        'parent_pair_fraction_ge085':float(np.mean(np.array(pairs)>=.85)) if pairs else None,
        'parent_pair_fraction_ge095':float(np.mean(np.array(pairs)>=.95)) if pairs else None}
dest=Path(__file__).with_name('PARENT_REDUNDANCY_BLIND.json')
dest.write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
