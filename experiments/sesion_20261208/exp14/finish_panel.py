"""Complete the predeclared paired and mass-domain evaluations of a verified replay."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp03'))
from evaluate_rescues import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', choices=('rypar', 'ciead', 'myco'))
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    panel = args.panel
    out = HERE / panel
    base = ROOT / ('exp07' if panel == 'myco' else 'exp03') / 'results' / f'{panel}_0531'
    checkpoints = [out / 'scores.json', base / 'base_summary.json',
                   ROOT / 'exp09/outputs' / panel / 'promote_summary.json']
    while args.wait and not all(path.is_file() for path in checkpoints):
        time.sleep(30)
    for path in checkpoints:
        json.loads(path.read_bytes())
    for script in ['combined.py', 'precursor_control.py']:
        if script == 'precursor_control.py' and (out / 'precursor_control.json').is_file():
            continue
        subprocess.run([sys.executable, '-B', str(HERE / script), panel], check=True, cwd=ROOT)
    domain_dir = ROOT / 'exp03/results/domain_sensitivity'
    membership = pd.read_csv(domain_dir / f'{panel}.csv').set_index('molecule_id')
    sources = {'conjugates_original': base / 'original/paired_ranks.csv',
               'conjugates_extended': base / 'extended/paired_ranks.csv',
               'virtual': out / 'paired.csv', 'combined': out / 'combined_paired.csv',
               'direct_rank1': ROOT / 'exp09/outputs' / panel / 'promote_direct_paired.csv'}
    report = []
    for method, path in sources.items():
        pairs = pd.read_csv(path)
        if 'arm' not in pairs:
            pairs['arm'] = 'real'
            pairs['rule'] = method
        for (arm, rule), group in pairs.groupby(['arm', 'rule']):
            if not group.molecule_id.is_unique or set(group.molecule_id) != set(membership.index):
                raise ValueError(f'Incomplete panel for {method} {arm} {rule}')
            for domain, selected in [('all', group), ('host_mass_no_alkali',
                                     group[group.molecule_id.map(membership.host_mass_no_alkali)])]:
                record = summarize(selected)
                record.update(method=method, arm=arm, rule=rule, domain=domain)
                report.append(record)
    (out / 'domain_scores.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    for entry in report:
        if entry['method'] == 'combined':
            print(panel, entry, flush=True)


if __name__ == '__main__':
    main()
