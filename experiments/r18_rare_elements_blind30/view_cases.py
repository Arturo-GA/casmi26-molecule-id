"""Print only permitted phase-A material; no truth or model rankings are loaded."""
import json,sys
from pathlib import Path
cases=json.loads((Path(__file__).resolve().parent/'phase_A_cases.json').read_text(encoding='utf-8'))
for c in cases:
    if c['case_id'] not in sys.argv[1:]:continue
    print('\nCASE',c['case_id'],c['selection_stratum'],len(c['candidates']),'candidates')
    print('RAW acquisition:',[(r['adduct'],r['instrument_type'],r['collision_energy_orig'],r['collision_energy_ev'],r['collision_energy_orig_units']) for r in c['raw_views']])
    for v in c['views']:
        print(v['view'],v['adduct'],'prec',round(v['precursor_mz'],5),'eV',v['energy_ev'],'n',v['peak_count'])
        for p in v['peaks'][:8]:
            one=','.join(p['one_cut']);two=','.join(p['two_cuts_only'])
            if len(p['one_cut'])>15:one=f"{len(p['one_cut'])}candidates"
            if len(p['two_cuts_only'])>15:two=f"{len(p['two_cuts_only'])}candidates"
            print(f"  mz={p['mz']:.5f} I={p['intensity']:.3f} loss={p['precursor_loss']:.5f} 1cut:[{one}] 2cut:[{two}]")
    print('Candidates: coverage per view=one-cut/any-cut; rarity evidence; not model scores')
    for m in c['candidates']:
        cover=' '.join(f"{v['one_cut_intensity']:.2f}/{1-v['unexplained']:.2f}(r{v['rare_coverage']:.2f})" for v in m['chemical_evidence'])
        print(m['candidate_id'],m['formula'],'ppm',m['precursor_error_ppm'],m['smiles'],'|',cover)
