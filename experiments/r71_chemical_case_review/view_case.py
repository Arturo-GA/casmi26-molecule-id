"""Compact display of blinded packets; no ranking, answer access or inference."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('cases', nargs='+')
    parser.add_argument('--peaks', type=int, default=12)
    parser.add_argument('--all-options', action='store_true')
    args = parser.parse_args()
    for case in args.cases:
        data = json.loads((HERE/'packets'/f'{case}.json').read_text(encoding='utf-8'))
        rank = {c: i+1 for i, c in enumerate(data['baseline_top25_candidate_ids'])}
        print('\nCASE', case, 'MASS', json.dumps(data['mass_inference']))
        for obs in data['observations']:
            peaks = sorted(obs['top40_peaks'], key=lambda x: -x['intensity'])[:args.peaks]
            print('SPECTRUM', obs['spectrum_id'], obs['adduct'], 'CE', obs['collision_energy_ev'],
                  'prec', obs['precursor_mz'], 'peaks',
                  ', '.join(f"{p['mz']:.5f}:{p['intensity']:.3f}" for p in peaks))
        selected = [c for c in data['candidates'] if args.all_options or c['candidate_id'] in rank
                    or 'analogue_parent_seed' in c['observed_roles']]
        for c in sorted(selected, key=lambda c: (rank.get(c['candidate_id'], 999), c['candidate_id'])):
            print('OPTION', c['candidate_id'], 'base_rank', rank.get(c['candidate_id']),
                  c['formula_from_candidate_structure'],
                  'ppm', round(c['candidate_minus_precursor_neutral_mass_ppm'], 3),
                  'roles', ','.join(c['observed_roles']), 'SMILES', c['smiles'])
        print('DISPLAYED', len(selected), 'OF', len(data['candidates']),
              'remaining options available in packet; this display does not rank or discard them.')


if __name__ == '__main__':
    main()
