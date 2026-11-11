"""POST-PREDICTION answer-aware failure accounting; never a retrieval input."""
import sys,time,sqlite3
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from r58_local import ROOT,FINE,OUT,read,save,sha,utc,loadz,disk
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def main():
    started=time.monotonic()
    assert not (HERE/'POST_AUDIT.json').exists(),'Post-audit already completed'
    planned=read(HERE/'POST_AUDIT_PLAN_FREEZE.json')
    for name,digest in planned['files'].items():assert sha(HERE/name)==digest,name
    assert read(HERE/'REMOTE_MONITOR_COMPLETE.json')['status']=='LOCAL_COMPLETED_AND_AUDITED'
    review=read(HERE/'COMPLETED_REVIEW.json');result=read(HERE/'RESULTS.json')
    assert review['status']=='PASS' and review['results_sha256']==sha(HERE/'RESULTS.json')
    freeze=read(HERE/'PREDICTION_FREEZE.json');assert freeze['labels_read'] is False
    # The answer-aware export first becomes visible to this separate diagnostic,
    # after all model predictions and the primary result have been frozen.
    oracle_path=ROOT/'experiments/r55_pubchem_identity_audit/oracle_diagnostic/canonical_matches_NOT_CANDIDATES.parquet'
    oracle_freeze=read(oracle_path.parent/'CANONICAL_FREEZE.json')
    assert sha(oracle_path)==oracle_freeze['sha256']
    save(HERE/'POST_AUDIT_RECEIPT.json',dict(utc=utc(),post_prediction=True,post_primary_audit=True,
        script_sha256=sha(Path(__file__)),plan_sha256=sha(HERE/'POST_AUDIT_PLAN.txt'),
        prediction_freeze_sha256=sha(HERE/'PREDICTION_FREEZE.json'),result_sha256=sha(HERE/'RESULTS.json'),
        oracle_diagnostic_sha256=sha(oracle_path),prediction_inputs_modified=False))
    oracle=pd.read_parquet(oracle_path,columns=['source_row','metric_key','mass','supported','oracle_only'])
    assert oracle.oracle_only.all()
    grouped={key:g for key,g in oracle.groupby('metric_key')}
    labels={x['molecule_id']:x for x in read(ROOT/'experiments/r10_r8_confirmation_0479_gpu/upload/labels.json')}
    baseline=pd.read_parquet(ROOT/'experiments/r53_catalogue_coverage/per_query.parquet')
    queries=read(HERE/'upload/queries.json');p=loadz(OUT/'proposals.npz');coarse=loadz(OUT/'coarse_scores.npz')
    support=np.load(FINE/'supported.npy',allow_pickle=False).astype(bool)
    scores=np.load(FINE/'scores.npy',mmap_mode='r',allow_pickle=False)
    conn=sqlite3.connect(FINE/'structures.sqlite')
    rows=[]
    for qi,row in enumerate(baseline.itertuples()):
        assert str(p['query_ids'][qi])==row.molecule_id
        prediction=read(HERE/'ranked'/f'q{qi:04d}.json')
        assert sha(HERE/'ranked'/f'q{qi:04d}.json')==freeze['files'][f'q{qi:04d}.json']
        a,b=map(int,p['offsets'][qi:qi+2]);ids=p['indices'][a:b];source=p['source_rows'][ids]
        ca,cb=map(int,coarse['offsets'][qi:qi+2]);window=coarse['window_indices'][ca:cb]
        window_rows=coarse['source_rows'][window]
        query=queries[qi];label=labels[row.molecule_id];matches=grouped.get(label['key'])
        expected_rows=np.array([],dtype=np.int64)
        if matches is not None:
            ppm=np.min(abs(matches.mass.to_numpy(dtype=float)[:,None]-np.asarray(query['neutral'])[None,:])/np.asarray(query['precursor'])[None,:]*1e6,axis=1)
            expected_rows=matches.source_row.to_numpy(dtype=np.int64)[(ppm<=20)&matches.supported.to_numpy(dtype=bool)]
        window_hit=np.isin(window_rows,expected_rows)&coarse['valid'][window].astype(bool)
        proposal_hit=np.isin(source,expected_rows)
        valid=np.flatnonzero(coarse['valid'][window])
        order=valid[np.lexsort((window_rows[valid],-coarse['scores'][ca+valid,0]))]
        truth_positions=np.flatnonzero(window_hit[order])
        primary=prediction['arms']['fp_mass16'];keys=[x['key'] for x in primary]
        true_rank=keys.index(label['key'])+1 if label['key'] in keys else 0
        eligible=np.flatnonzero(support[ids])
        local_order=eligible[np.lexsort((source[eligible],-scores[a+eligible,0]))]
        if len(primary):
            last_id=primary[-1]['candidate_index'];stop=int(np.flatnonzero(ids[local_order]==last_id)[0])+1
            leading=ids[local_order[:stop]]
            first_formula=conn.execute('SELECT formula FROM structures WHERE idx=?',(int(primary[0]['candidate_index']),)).fetchone()[0]
        else:stop=0;leading=np.array([],dtype=int);first_formula=None
        prefix_duplicates=0;prefix_unkeyed=0
        if len(leading):
            placeholders=','.join('?' for _ in leading)
            normals=dict(conn.execute('SELECT idx,normalized FROM structures WHERE idx IN ('+placeholders+')',tuple(int(v) for v in leading)))
            cache=sqlite3.connect(FINE/'canonical_keys.sqlite')
            seen=set()
            for idx in leading:
                found=cache.execute('SELECT metric_key FROM keys WHERE normalized=?',(normals[int(idx)],)).fetchone()
                assert found is not None
                key=found[0]
                if not key:prefix_unkeyed+=1
                elif key in seen:prefix_duplicates+=1
                else:seen.add(key)
            cache.close()
            assert len(seen)==len(primary)
        rows.append(dict(molecule_id=row.molecule_id,key=label['key'],outside_old_context=bool(row.expanded_pool_rank==0),
            raw_window_size=len(window),raw_proposal_size=len(ids),supported_proposal_size=int(support[ids].sum()),
            verified_index_window_truth=bool(window_hit.any()),verified_index_truth_in_beam=bool(proposal_hit.any()),
            verified_index_truth_supported_in_beam=bool(np.any(proposal_hit&support[ids])),
            best_verified_raw_coarse_rank=int(truth_positions[0]+1) if len(truth_positions) else 0,
            final_true_rank=true_rank,primary_top25=bool(0<true_rank<=25),primary_top100=bool(true_rank>0),
            leading_raw_rows=stop,leading_metric_identities=len(primary),leading_alias_duplicates=prefix_duplicates,
            leading_failed_keys=prefix_unkeyed,leader_same_formula=bool(first_formula==label['formula']),leader_correct=bool(true_rank==1)))
    conn.close();df=pd.DataFrame(rows)
    assert len(df)==512 and int(df.outside_old_context.sum())==133
    assert int(df.primary_top25.sum())==result['metrics']['fp_mass16']['top25_count']
    def summarize(frame):
        return dict(queries=len(frame),index_window_lower_bound=int(frame.verified_index_window_truth.sum()),
            index_beam_lower_bound=int(frame.verified_index_truth_in_beam.sum()),
            index_truth_lost_at_coarse=int((frame.verified_index_window_truth&~frame.verified_index_truth_in_beam).sum()),
            known_in_beam_but_not_final25=int((frame.verified_index_truth_supported_in_beam&~frame.primary_top25).sum()),
            final_top25=int(frame.primary_top25.sum()),final_top100=int(frame.primary_top100.sum()),
            correct_leaders=int(frame.leader_correct.sum()),wrong_leader_right_formula=int((~frame.leader_correct&frame.leader_same_formula).sum()),
            primary_prefix_raw_rows=int(frame.leading_raw_rows.sum()),primary_prefix_alias_duplicates=int(frame.leading_alias_duplicates.sum()),
            primary_prefix_failed_keys=int(frame.leading_failed_keys.sum()),
            supported_proposal_size_quantiles=np.quantile(frame.supported_proposal_size,[0,.25,.5,.75,1]).tolist())
    df.to_parquet(HERE/'POST_AUDIT_DIAGNOSTIC_ONLY.parquet',index=False)
    record=dict(status='POST_PREDICTION_DIAGNOSTIC_COMPLETE',utc=utc(),seconds=time.monotonic()-started,
        all=summarize(df),outside_old_context=summarize(df[df.outside_old_context]),
        source_domain_counts=read(HERE/'FEATURES_COMPLETE.json')['support_counts'],
        oracle_source_lookup_only_after_prediction_freeze=True,predictions_changed=False,sealed_reserves_opened=False,
        limits=['Raw index matches are a verified lower bound, not exhaustive metric-alias coverage',
            'No weights or proposal policy selected from this diagnostic','All R10 cases are observed development'],free_disk_gib=disk())
    save(HERE/'POST_AUDIT.json',record)
    assert sha(HERE/'RESULTS.json')==review['results_sha256']
    print(__import__('json').dumps(record,indent=2),flush=True)

if __name__=='__main__':main()
