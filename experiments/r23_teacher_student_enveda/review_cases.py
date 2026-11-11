"""Compact label-free dossiers for the assistant; never makes a teacher decision."""
import argparse,json,math
from pathlib import Path
HERE=Path(__file__).resolve().parent
def val(c,k,default=0):
    r=(c.get('public_model_evidence') or {}).get(k)
    return default if r is None else r
def main():
    p=argparse.ArgumentParser();p.add_argument('start',type=int);p.add_argument('end',type=int);p.add_argument('--candidate');a=p.parse_args()
    for i in range(a.start,a.end+1):
        q=json.loads((HERE/'teacher/dossiers'/f'Z{i:03d}.json').read_text(encoding='utf-8'));cs=q['candidates'];views=q['views']
        print('\nCASE',q['case_id'],'LIBMAX',round(val(cs[0],'library_max'),3))
        for v in views:
            ix=sorted(range(len(v['peaks'])),key=lambda j:-v['peaks'][j]['intensity'])[:7]
            peaks=' '.join(f"{v['peaks'][j]['mz']:.4f}:{v['peaks'][j]['intensity']:.2f}" for j in ix)
            print(v['view_id'],v['adduct'],round(v['precursor_mz'],5),'CE',v['energy_ev'],peaks)
        print('ID formula Q(root,nested,cross) neural ICE/GL main/eng')
        for c in cs:
            f=c['features'];formula='=' if c['candidate_formula']==cs[0]['candidate_formula'] else c['candidate_formula']
            if c is cs[0]:formula=c['candidate_formula']
            print(c['candidate_id'],formula,','.join(f'{f[k]:.2f}' for k in ('quality','root_loss','nested_loss','cross_view')),f"n{val(c,'neural_score',-999):.2f}",f"{val(c,'ice',-1):.2f}/{val(c,'gl',-1):.2f}",f"{val(c,'main_rank')}/{val(c,'engine2_rank')}")
        selected=set(c['candidate_id'] for c in cs[:5])
        for fn in (lambda c:c['features']['quality'],lambda c:val(c,'neural_score',-999),lambda c:val(c,'ice',-1),lambda c:val(c,'gl',-1)):
            selected.add(max(cs,key=fn)['candidate_id'])
        for c in cs:
            if val(c,'main_rank')==1 or val(c,'engine2_rank')==1:selected.add(c['candidate_id'])
        if a.candidate:selected={a.candidate}
        for c in cs:
            if c['candidate_id'] not in selected:continue
            print('STRUCT',c['candidate_id'],c['smiles'])
            if a.candidate:
                print('FEATURES',json.dumps(c['features']),'MASS_PPM',c['precursor_ppm'])
                for v in c['peak_support']:
                    support=sorted(v['assignments'],key=lambda r:-r['intensity'])[:10]
                    print('SUPPORT',v['view_id'],json.dumps([{k:r[k] for k in ('mz','intensity','cuts','hydrogen_shift','error_da','possible_assignments','matched_subgraph_atoms')} for r in support]))
if __name__=='__main__':main()
