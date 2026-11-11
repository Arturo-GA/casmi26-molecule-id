"""Expose only requested anonymous dossiers; log inspection before manual decisions."""
from common import *
from datetime import datetime,timezone
args=sys.argv[1:];ids=[x for x in args if x.startswith('X')];extra=[x for x in args if x.startswith('C')];full='--full' in args
for mid in ids:
    p=HERE/'dossiers'/f'{mid}.json';c=read(p);a=c['automatic'];byid={x['candidate_id']:x for x in c['candidates']}
    shortlist=[]
    for name,num in [('original_consensus',3),('original_coverage',2),('expanded_coverage',2),('expanded_consensus',2),('original_R13_8601',1),('original_R13_8602',1),('original_R13_8603',1)]:
        for cid in a[name][:num]:
            if cid not in shortlist:shortlist.append(cid)
    for cid in extra:
        if cid in byid and cid not in shortlist:shortlist.append(cid)
    if full:shortlist=list(byid)
    print('\n'+mid,'POOL',c['original_count'],'->',c['candidate_count'],'inspected_candidates',','.join(shortlist))
    print('MODEL O:',*[','.join(a['original_R13_'+str(s)][:3]) for s in (8601,8602,8603)],'E:',','.join(a['expanded_consensus'][:3]))
    for v in c['views']:
        print(v['view'],v['adduct'],'prec',round(v['precursor_mz'],5),'eV',round(v['energy_ev'],1) if v['energy_ev'] is not None else '?','peaks',len(v['peaks']))
        picks=list(v['peaks'][:5 if not full else 10])
        # Additional discriminating peak among top20 when not already in the top5.
        rest=[p for p in v['peaks'][5:20] if 0<len(set(p['one'])&set(shortlist))<min(3,len(shortlist))]
        if rest and not full:picks.append(max(rest,key=lambda p:p['intensity']))
        for pk in picks:
            one=[i for i in shortlist if i in pk['one']];two=[i for i in shortlist if i in pk['two']]
            print(f" {pk['mz']:.5f}@{pk['intensity']:.2f} loss{pk['loss']:.5f} one:{','.join(one) or '-'} two:{','.join(two) or '-'}")
    for cid in shortlist:
        m=byid[cid];origin={'original':'O','direct':'D','water':'W'}[m['origin']];ev=','.join(f"{r['one']:.2f}/{r['one']+r['two']:.2f}" for r in m['evidence'])
        print(cid,m['formula'],origin,f"ppm{m['direct_ppm']:.2f}/water{m['water_ppm']:.2f}",f"cov{m['coverage']:.3f} exact{m['exact']:.3f}",'views1/any='+ev,'ranksO='+str(m['original_ranks']),'ranksE='+str(m['expanded_ranks']),m['smiles'])
    with (HERE/'inspection_log.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(case_id=mid,utc=datetime.now(timezone.utc).isoformat(),dossier_sha256=sha(p),shown_candidates=shortlist,full=full))+'\n')
