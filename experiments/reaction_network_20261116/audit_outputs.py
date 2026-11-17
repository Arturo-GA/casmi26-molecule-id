"""Post-run accounting only: hashes and effective compatibility permutations, no new rankings."""
import run as R
import json
import time
from pathlib import Path

def main():
    p=R.OUT
    inventory=json.loads((p/'chemistry_inventory.json').read_text(encoding='utf-8'))
    blocks=json.loads((p/'permutation_blocks.json').read_text(encoding='utf-8'))
    graph=json.loads((p/'spectral_graph.json').read_text(encoding='utf-8'))
    pred=json.loads((p/'inferred_predictions.json').read_text(encoding='utf-8'))
    oracle_meta=json.loads((p/'oracle_metadata.json').read_text(encoding='utf-8'))
    pq=json.loads((p/'per_query.json').read_text(encoding='utf-8'))
    old_perm=json.loads((p/'permutation_audit.json').read_text(encoding='utf-8'))
    local={m:x['ranking'] for m,x in pred['LOCAL'].items()}
    truth={x['molecule_id']:x['true_key'] for x in pq}
    eligible={m for m in local if truth[m] in local[m]}
    feat={(m,c['key']):dict(aa=c['aa'],formula=c['formula'],parents=frozenset(x['parent_key'] for x in c['decompositions']),
            sites=frozenset(x['signature'] for x in c['decompositions'])) for m,cc in inventory.items() for c in cc}
    audited=[]
    for seed in R.SEEDS:
        null,info=R.permuted(feat,blocks,seed)
        assert info==next(x for x in old_perm['permutations'] if x['seed']==seed)
        counts={}
        for stage in ['inferred_top5','oracle_all_anchors']:
            compared=changed=nonzero=0;affected=set()
            for edge in graph['edges']:
                for u,v in [(edge['u'],edge['v']),(edge['v'],edge['u'])]:
                    neighbor=[truth[v]] if stage=='oracle_all_anchors' and v in eligible and truth[u]!=truth[v] else local[v][:5]
                    for a in local[u]:
                        for b in neighbor:
                            before=R.compatible(feat[(u,a)],feat[(v,b)],'site')
                            after=R.compatible(null[(u,a)],null[(v,b)],'site')
                            compared+=1;nonzero+=bool(before)
                            if before!=after:changed+=1;affected.add(tuple(sorted((u,v))))
            counts[stage]=dict(candidate_neighbor_pairs=compared,nonzero_real_compatibilities=nonzero,
                altered_compatibilities=changed,affected_undirected_edges=len(affected))
        audited.append(dict(seed=seed,**counts))
    inferred_edges={tuple(sorted((e['u'],e['v']))) for e in graph['edges']}
    oracle_edges={tuple(sorted(e)) for e in oracle_meta['RELATION_ORACLE_1.00']['edges']}
    potential={tuple(sorted((e['u'],e['v']))) for e in json.loads((p/'potential_edges.json').read_text(encoding='utf-8'))}
    checks=[]
    for freeze,targets in [('INFERRED_FREEZE.json',dict(predictions_sha256='inferred_predictions.json',scores_sha256='inferred_scores.json',
        graph_sha256='spectral_graph.json',manifest_sha256='MANIFEST.json')),
        ('ORACLE_FREEZE.json',dict(predictions_sha256='oracle_predictions.json',metadata_sha256='oracle_metadata.json'))]:
        values=json.loads((p/freeze).read_text(encoding='utf-8'))
        for key,target in targets.items():assert values[key]==R.C.sha(p/target);checks.append(target)
    output=dict(status='PASS',audit_type='Read-only post-run accounting; no model/ranking rerun',hash_targets_pass=checks,
        inferred_edges=len(inferred_edges),oracle_truth_relation_edges=len(oracle_edges),
        inferred_oracle_edge_intersection=len(inferred_edges&oracle_edges),
        inferred_potential_candidate_edge_intersection=len(inferred_edges&potential),effective_permutations=audited,
        distinct_global_permutation_mappings=old_perm['distinct_global_mappings'],distinct_inferred_null_rankings=old_perm['distinct_prediction_sets'],
        resources=dict(cpu_seconds=time.process_time()-R.C.CPU_START,max_observed_rss_mib=None))
    R.save('VERIFICATION.json',output)
    print(json.dumps(output),flush=True)
if __name__=='__main__':main()
