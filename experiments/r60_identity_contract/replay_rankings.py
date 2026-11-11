"""Replay original R58 scores with metric key of exact emitted SMILES, without labels."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

def main():
    assert not (HERE/'CORRECTED_RANKING_FREEZE.json').exists();verify();disk()
    assert read(HERE/'R59_INPUT_AUDIT.json')['baseline_identity_mismatches']==0
    p=loadz(R58/'output/proposals.npz');scores=np.load(R58/'fine_cache/scores.npy',mmap_mode='r',allow_pickle=False)
    support=np.load(R58/'fine_cache/supported.npy',allow_pickle=False).astype(bool)
    sources=readonly_db(R58/'fine_cache/structures.sqlite');cache=IdentityCache();started=time.monotonic()
    out=HERE/'corrected_ranked';out.mkdir(exist_ok=True);panels=[];hashes={};changes=[]
    old_panels=read(R59/'inputs/panels.json')
    for qi,mid in enumerate(p['query_ids']):
        a,b=map(int,p['offsets'][qi:qi+2]);ids=p['indices'][a:b];eligible=np.flatnonzero(support[ids])
        records={};arms={}
        for ai,arm in enumerate(ARMS):
            order=eligible[np.lexsort((p['source_rows'][ids[eligible]],-scores[a+eligible,ai]))]
            seen=set();ranked=[];limit=100 if arm in ('fp_mass16','mass','permuted_mass16') else 25
            for j in order:
                idx=int(ids[j])
                if idx not in records:records[idx]=sources.execute('SELECT source_row,smiles FROM structures WHERE idx=?',(idx,)).fetchone()
                source_row,smiles=records[idx];key=cache.get(smiles)[0]
                if key in seen:continue
                seen.add(key);ranked.append(dict(candidate_index=idx,source_row=int(source_row),smiles=smiles,key=key,score=float(scores[a+j,ai])))
                if len(ranked)==limit:break
            arms[arm]=ranked
        target=out/f'q{qi:04d}.json';save(target,dict(molecule_id=str(mid),query_index=qi,arms=arms,labels_read=False))
        hashes[target.name]=sha(target)
        old=read(R58/'ranked'/target.name)
        for arm in ARMS:
            n=100 if arm=='fp_mass16' else 25
            oldlist=old['arms'][arm];newlist=arms[arm][:n]
            oldidentity=[v['key'] for v in oldlist];newidentity=[v['key'] for v in newlist]
            if oldidentity!=newidentity:
                changes.append(dict(query_index=qi,molecule_id=str(mid),arm=arm,
                    old_keys=oldidentity,new_keys=newidentity,old_source_rows=[v['source_row'] for v in oldlist],new_source_rows=[v['source_row'] for v in newlist]))
        oldpanel=old_panels[qi];assert oldpanel['molecule_id']==str(mid)
        original=oldpanel['candidates'][:25]
        assert all(cache.get(v['smiles'])[0]==v['key'] for v in original)
        union=list(original);index={v['key']:i for i,v in enumerate(union)};membership={'C0':list(range(25))}
        for branch,source_arm in [('B1','fp_mass16'),('Cmass','mass'),('Cperm','permuted_mass16')]:
            selected=list(range(25))
            for v in arms[source_arm][:100]:
                if v['key'] not in index:index[v['key']]=len(union);union.append(dict(smiles=v['smiles'],key=v['key']))
                ix=index[v['key']]
                if ix not in selected:selected.append(ix)
            membership[branch]=selected
        panels.append(dict(molecule_id=str(mid),protected=oldpanel['protected'],candidates=union,arms=membership,base_n=25))
        cache.commit()
        if qi%8==0 or qi==511:
            elapsed=time.monotonic()-started;disk();state('REPLAYING_CORRECTED_R58_RANKINGS',active_process=True,queries_done=qi+1,queries_total=512,
                changed_lists=len(changes),new_identity_calculations=cache.new,elapsed_seconds=elapsed)
            print('RANK_REPLAY',qi+1,'/512','changed',len(changes),'new_keys',cache.new,'seconds',round(elapsed),flush=True)
    cache.close();sources.close()
    save(HERE/'CORRECTED_RANKING_CHANGES.json',changes);save(HERE/'corrected_panels.json',panels)
    report=dict(status='RAW_SMILES_CORRECTED_PREDICTIONS_FROZEN',utc=utc(),queries=512,
        changed_lists=len(changes),files=hashes,seconds=time.monotonic()-started,
        raw_scores_unchanged=True,raw_score_sha256=sha(R58/'fine_cache/scores.npy'),
        panels_sha256=sha(HERE/'corrected_panels.json'),cache_sha256=sha(HERE/'cache/raw_identity.sqlite'),
        changes_sha256=sha(HERE/'CORRECTED_RANKING_CHANGES.json'),labels_read=False,oracle_candidates_used=False)
    save(HERE/'CORRECTED_RANKING_FREEZE.json',report);state('CORRECTED_PREDICTIONS_FROZEN',active_process=False)
    print(report['status'],flush=True)

if __name__=='__main__':main()
