"""Derive frozen, label-free helpers from R19; no old artifacts overwritten."""
from common import *
cfg=read(OLD/'technical_config.json');cfg['version']='R20_fixed_before_individual_review';cfg['retrieval']['max_candidates']=500;cfg['retrieval']['tie_seed']=20102
cfg['ranking']['tie']='query/SMILES hash with seed20102';cfg['ranking']['permutation_seed']=20177
cfg['report'].update(confirmation_n=200,development_n=0,bootstrap_seed=20201)
save(HERE/'technical_config.json',cfg);save(HERE/'retrieval_choice.json',dict(chosen='R4',selection='fixed in protocol, no R20 answers used',max_candidates=500))
manifest={}
for filename in ('retrieve.py','pack.py','exact_formula.py','physical_gpu.py','infer.py','run_frozen.py','ranking.py'):
    source=OLD/filename;dest=HERE/filename;assert not dest.exists();s=source.read_text(encoding='utf-8')
    s=s.replace('19102','20102').replace('19177','20177').replace("len(result)==300","len(result)==200").replace("'/300'","'/200'").replace("'R19 FROZEN INFERENCE COMPLETE'","'R20 FROZEN INFERENCE COMPLETE'")
    # Inclusive mass windows; fixed before any R20 prediction/interpretation.
    if filename=='retrieve.py':s=s.replace("a,b=np.searchsorted(masses,[v*(1-ppm*1e-6),v*(1+ppm*1e-6)],side='left')","a=np.searchsorted(masses,v*(1-ppm*1e-6),side='left');b=np.searchsorted(masses,v*(1+ppm*1e-6),side='right')")
    dest.write_text(s,encoding='utf-8');manifest[filename]=dict(source=str(source.relative_to(ROOT)),source_sha256=sha(source),sha256=sha(dest))
save(HERE/'runtime_derivation.json',manifest);print('R20 frozen runtimes derived; no labels read')
