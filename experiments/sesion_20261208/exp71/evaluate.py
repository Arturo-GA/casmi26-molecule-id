"""Evaluate blind TTT-MSMS candidates after the pilot hashes are frozen."""

import argparse
from collections import Counter
from statistics import mean

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from generate import HERE, PANELS, PROTOCOL, ROOT, read, save, sha


def rank(entries, identity):
    return entries.index(identity) + 1 if identity in entries else None


def rr(value):
    return 1 / value if value else 0


def summarize(rows):
    result = {'n': len(rows), 'scored': sum(r['state'] == 'complete' for r in rows),
              'formula_true': sum(r['formula_correct'] for r in rows),
              'baseline_omissions': sum(r['base'] is None for r in rows),
              'baseline_mrr': mean(rr(r['base']) for r in rows),
              'states': dict(Counter(r['state'] for r in rows))}
    for arm in ('real', 'permuted'):
        result[arm] = dict(
            beams=sum(r[arm]['beams'] for r in rows),
            valid_beams=sum(r[arm]['valid'] for r in rows),
            formula_beams=sum(r[arm]['formula_matches'] for r in rows),
            unique_structures=sum(r[arm]['generated'] for r in rows),
            novel_to_list=sum(r[arm]['novel'] for r in rows),
            generated_hits=sum(r[arm]['generation_rank'] is not None for r in rows),
            omission_hits=sum(r[arm]['generation_rank'] is not None and r['base'] is None for r in rows),
            changed=sum(r[arm]['inserted'] is not None for r in rows),
            rescued=sum(r[arm]['output_rank'] is not None and r['base'] is None for r in rows),
            lost=sum(r[arm]['output_rank'] is None and r['base'] is not None for r in rows),
            delta_mrr=mean(rr(r[arm]['output_rank']) - rr(r['base']) for r in rows),
        )
    return result


def evaluate(experiment):
    prediction_file = HERE / f'{experiment}.json'
    cohort_file = HERE / 'blind_cohort.json'
    freeze_path = HERE / f'{experiment}_freeze.json'
    freeze = read(freeze_path)
    assert freeze['protocol'] == sha(PROTOCOL) and freeze['prediction'] == sha(prediction_file)
    assert freeze['cohort'] == sha(cohort_file) and freeze['source_sha256'] == sha(HERE / 'generate.py')
    if experiment == 'beam50':
        assert freeze['sensitivity_protocol'] == sha(HERE / 'SENSIBILIDAD_HACES.md')
        assert freeze['wrapper_sha256'] == sha(HERE / 'sensitivity.py')
    outputs = read(prediction_file)
    results = {}
    for panel, cases in read(cohort_file).items():
        labels = {label['molecule_id']: label for label in read(ROOT / PANELS[panel] / 'labels.json')}
        rows = []
        for mid, record in cases.items():
            target = labels[mid]
            truth = target['truth_metric_key']
            base = record['base']
            blind = outputs[mid]
            calculated = rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(target['smiles']))
            row = {'molecule_id': mid, 'panel': panel, 'name': target['name'], 'state': blind['state'],
                   'formula_correct': blind['formula'] == calculated, 'base': rank(base, truth)}
            for arm in ('real', 'permuted'):
                generated = blind.get(arm, {})
                candidates = [value[0] for value in generated.get('structures', [])]
                novel = [value for value in candidates if value not in base]
                inserted = next(iter(novel), None)
                after = base[:24] + [inserted] if inserted else base
                row[arm] = {'beams': generated.get('beams', 0), 'valid': generated.get('valid', 0),
                            'formula_matches': generated.get('formula_matches', 0), 'generated': len(candidates),
                            'novel': len(novel), 'generation_rank': rank(candidates, truth), 'inserted': inserted,
                            'output_rank': rank(after, truth)}
            rows.append(row)
        results[panel] = rows
    pooled = [row for rows in results.values() for row in rows]
    assert len(pooled) == len(outputs) == freeze['cases']
    summary = {panel: summarize(rows) for panel, rows in results.items()} | {'all': summarize(pooled)}
    save(HERE / f'{experiment}_evaluation.json',
         {'prediction_freeze_sha256': sha(freeze_path), 'summary': summary, 'results': results})
    print(summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', choices=('pilot', 'beam50'))
    evaluate(parser.parse_args().experiment)
