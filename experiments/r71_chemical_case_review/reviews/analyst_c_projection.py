"""Read-only case projection. No answers and no automated candidate ranking."""
import json,sys
from pathlib import Path

P=Path(__file__).resolve().parents[1]/'packets'
for case in sys.argv[1:]:
    x=json.loads((P/(case+'.json')).read_text(encoding='utf-8'))
    print('\nCASE',case,'MASS',x['mass_inference'])
    for s in x['observations']:
        peaks=sorted(s['top40_peaks'],key=lambda p:-p['intensity'])[:14]
        print('SPEC',s['spectrum_id'],s['adduct'],'CE',s['collision_energy_ev'],'prec',s['precursor_mz'],
              'peaks',[(round(p['mz'],5),round(p['intensity'],3),round(s['precursor_mz']-p['mz'],5)) for p in peaks])
    by={c['candidate_id']:c for c in x['candidates']}
    for rank,cid in enumerate(x['baseline_top25_candidate_ids'],1):
        c=by[cid]; ev=c['model_evidence']['baseline_observer']
        e=ev[0] if ev else {}
        print('CAND',rank,cid,c['formula_from_candidate_structure'],round(c['candidate_minus_precursor_neutral_mass_ppm'],2),
              c['smiles'],'SCORES',{k:round(e[k],3) if isinstance(e.get(k),float) else e.get(k) for k in ['library_max','ice','gl','neural_score','main_rank','engine2_rank','pubchem_rank']})
    print('PARENTS')
    for c in x['candidates']:
        if 'analogue_parent_seed' in c['observed_roles']:
            print(c['candidate_id'],c['formula_from_candidate_structure'],round(c['candidate_minus_precursor_neutral_mass_da'],5),c['smiles'])
    print('EXTRA_COUNT',len([c for c in x['candidates'] if c['candidate_id'] not in x['baseline_top25_candidate_ids'] and 'generated_candidate' in c['observed_roles']]))
