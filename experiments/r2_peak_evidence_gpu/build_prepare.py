"""Derive preparation from the already verified R1 implementation, with checked edits."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
source=HERE.parent/'r1_energy_isomers/prepare.py'
s=source.read_text(encoding='utf-8')
def replace(old,new):
    global s
    assert old in s,old
    s=s.replace(old,new)
replace('Freeze a fresh, bounded oracle-isomer diagnostic; no model fitting here.',
        'R2 fresh complete-formula pools for the Kaggle GPU pilot; no fitting.')
replace("seen_old.update(r['key'] for r in json.loads((ROOT/'experiments/b0_e01_panels/results/per_query.json').read_text()))", """seen_old.update(r['key'] for r in json.loads((ROOT/'experiments/b0_e01_panels/results/per_query.json').read_text()))
    previous=[]
    for exp in ('r1_energy_isomers','r1b_energy_confirmation'):
        previous.extend(json.loads((ROOT/'experiments'/exp/'cache/panel.json').read_text()))
    seen_old.update(r['key'] for r in previous)
    old_formulas={r['formula'] for r in previous}
    old_scaffolds={r['scaffold'] for r in previous}""")
for old in ("('enveda-180','enveda-np-examples','riken')", "('enveda-180','riken','enveda-np-examples')"):
    if old in s: replace(old,"('enveda-180','riken')")
replace("if src!='enveda-np-examples' and k in seen_old:continue","if k in seen_old or f in old_formulas:continue")
replace("            if src=='riken' and stable('query:'+k)%100>=35:continue\n",'')
replace("if p is None:continue\n        if any", "if p is None or p['formula'] in old_formulas or p['scaffold'] in old_scaffolds:continue\n        if any")
replace("                if len(arr)>=32:break\n            candidate_cache[f]=arr", "                if len(arr)>128:break\n            candidate_cache[f]=arr if len(arr)<=128 else []")
replace("if k not in arr:arr=(arr[:31]+[k])", "if k not in arr:return []")
replace("[('enveda-np-examples',250),('riken',150)]", "[('riken',150)]")
replace("limits=dict(train=1200,validation=250,evaluation=350)","limits=dict(train=2500,validation=350,evaluation=500)")
replace("len(parts['train'])>=200", "len(parts['train'])>=400")
replace("counts.get('train',0)>=200", "counts.get('train',0)>=400")
replace("np.argsort(-it,kind='stable')[:128]", "np.argsort(-it,kind='stable')[:64]")
replace("    counts=dict(Counter(r['split'] for r in retained));", "    assert not {r['formula'] for r in retained} & old_formulas\n    assert not {r['scaffold'] for r in retained} & old_scaffolds\n    counts=dict(Counter(r['split'] for r in retained));")
replace("# Fixed per-formula candidates are picked by a namespace-independent hash.","# Complete formula pools, restricted to <=128 eligible candidates; hash only orders them.")
replace("# Metadata-only bounded sample: ~10% Enveda, ~35% Riken, all NP.","# Metadata-only bounded sample: ~10% fresh Enveda, all remaining Riken.")
(HERE/'prepare.py').write_text(s,encoding='utf-8')
print('Prepared R2 source from audited R1 source')
