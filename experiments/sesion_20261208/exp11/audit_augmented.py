"""Audit the official refined-4M structural inventory against external-panel metric identities."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import file_digest
import json
from pathlib import Path
import sys

import pandas as pd
from rdkit import Chem, rdBase

from formula_gate import HERE, PANELS, ROOT
sys.path.insert(0,str(ROOT/'external'))
from check_train_overlap import heavy_formula, metric_key

EXPECTED = '6f9e07acde10a1b37ddc2e605ab1c0f69a613f0f244389bfa774c81c6bf4e740'
SOURCE = 'https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/blob/e7c8b5d4c190e399e620a621c3f0adc61820b6b0/data/molecules/MassSpecGym_molecules_MCES2_disjoint_with_test_fold_4M.tsv'


def chunk(path, begin, end, targets):
    counts, hits = Counter(), defaultdict(set)
    opts = Chem.SmilesParserParams()
    opts.sanitize = False
    opts.removeHs = False
    with path.open('rb') as f, rdBase.BlockLogs():
        if begin:
            f.seek(begin-1)
            if f.read(1) != b'\n':
                f.readline()
        else:
            assert f.readline().rstrip() == b'smiles\tselfies'
        while f.tell()<end:
            line = f.readline()
            if not line:
                break
            smiles = line.split(b'\t',1)[0].decode('ascii')
            counts['rows'] += 1
            mol = Chem.MolFromSmiles(smiles,opts)
            if mol is None:
                counts['unparsed'] += 1
                continue
            possible = targets.get(heavy_formula(mol))
            if possible:
                counts['same_heavy_formula'] += 1
                k = metric_key(smiles)
                if not k:
                    counts['failed_canonicalization'] += 1
                elif k in possible:
                    hits[k].add(smiles)
    return counts,dict(hits)


def main():
    path = HERE/'models/msg4m_structures.tsv'
    temporary = path.with_suffix('.tsv.partial')
    source = path if path.exists() else temporary
    with source.open('rb') as f:
        if file_digest(f,'sha256').hexdigest()!=EXPECTED:
            raise ValueError('Unexpected structure list')
    if source != path:
        source.replace(path)
    targets = defaultdict(set)
    panels = {}
    for name, folder in PANELS.items():
        labels = pd.read_json(folder/'labels.json')
        panels[name] = set(labels.truth_metric_key)
        for s,k in labels[['smiles','truth_metric_key']].itertuples(index=False):
            targets[heavy_formula(Chem.MolFromSmiles(s))].add(k)
    size = path.stat().st_size
    width = 32*2**20
    counts,hits = Counter(),defaultdict(set)
    with ProcessPoolExecutor(max_workers=5) as pool:
        jobs = [pool.submit(chunk,path,b,min(size,b+width),dict(targets)) for b in range(0,size,width)]
        for i,job in enumerate(as_completed(jobs),1):
            summary, found = job.result()
            counts.update(summary)
            for k,smiles in found.items():
                hits[k].update(smiles)
            print(f'Chunks {i}/{len(jobs)}; rows {counts["rows"]}; identities {len(hits)}',flush=True)
    report = dict(source=SOURCE,sha256=EXPECTED,counts=dict(counts),
                  panel_overlap={s:dict(total=len(ids),overlap=len(set(hits)&ids),keys=sorted(set(hits)&ids))
                                 for s,ids in panels.items()},matched_smiles={k:sorted(v) for k,v in hits.items()})
    (HERE/'results/msg_aug_structure_overlap.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report['panel_overlap']),flush=True)


if __name__ == '__main__':
    main()
