"""Verify live FRNet predictions and exact combined rankings on all three replays."""

import os
from pathlib import Path
import sys

import pandas as pd
import torch


HERE = Path(__file__).resolve().parent
EXP64 = HERE.parent
ROOT = EXP64.parent
EXP19 = ROOT/'exp19'
EXP53 = ROOT/'exp53'
os.environ.setdefault('NUMBA_CACHE_DIR',str(EXP64/'numba_cache'))
sys.path[:0] = [str(EXP64),str(EXP19/'competition_candidate'),str(EXP19),str(EXP53),str(EXP53/'competition_candidate')]
from compare_layers import PANELS, digest, read, seal
from build import runtime_modules
from prepare import BANK, blind_queries
from replicate import DOCS, notebook_functions, official
import policy
from packed_overlay import load_bank
from frnet_vote import collect_votes
from merge_votes import apply_with_votes


def main():
    torch.set_num_threads(4)
    runtime = dict(__name__='exp64_test_exp19',__file__=str(HERE/'embedded_exp19.py'))
    relay = runtime_modules()['runtime.py']
    exec(compile(relay,runtime['__file__'],'exec'),runtime)
    parent = runtime['metadata'](BANK)
    path = EXP19/'catalogue_cache/bank_full'
    bank,valid,attempted = load_bank(path,parent,runtime,True)
    scope,ff,nets,cfg = notebook_functions()
    grade = policy.scorer(scope,ff,nets)
    docs = scope['knowledge'](pd.read_parquet(DOCS,columns=['scorer_key','kingdoms','n_organisms','n_references']))
    blinded = EXP64/'blind.json'
    stamp = read(EXP64/'freeze.json')
    if digest(blinded)!=stamp['blind'] or any(digest(ROOT/p)!=h for p,h in stamp['inputs'].items()):
        raise ValueError('Frozen blind composition changed')
    frozen = read(blinded)
    expected_conflicts = [r for r in read(EXP64/'results.json')['conflicts']]
    outputs = {}
    for panel,(source,replay) in PANELS.items():
        panel_dir,replay_dir = ROOT/source,ROOT/replay
        votes = frozen[panel]
        source_path = replay_dir/'replay_ranked.csv'
        base = pd.read_csv(source_path,keep_default_na=False,dtype=str)
        snapshots = policy.read_lists(replay_dir/'submission_pre_n1c.csv')
        rows = policy.read_lists(source_path)
        evidence = pd.read_parquet(replay_dir/'frozen_candidate_evidence.parquet',columns=['molecule_id','library_max'])
        lib = policy.supports(evidence)
        spec = scope['_f3_spectra'](pd.read_parquet(panel_dir/'blind/casmi_blind_panel.parquet'))
        donors_path = ROOT/'exp43'/f'{panel}_donors.json'
        donors = {mid:row['donor'] for mid,row in read(donors_path).items()}
        scans,_ = blind_queries(panel)
        original_rank_path = EXP19/'run/blind'/panel/'isdb_ranked.parquet'
        previous_ranks = read(EXP19/'run/blind/prediction_freeze.json')['panels'][panel]['files']
        if digest(original_rank_path)!=previous_ranks[original_rank_path.name]:
            raise ValueError('Frozen exact-window ISDB scores changed')
        isdb_rank = pd.read_parquet(original_rank_path)
        isdb = runtime['leaders'](isdb_rank)
        top = isdb_rank[isdb_rank.score.gt(0)&isdb_rank.rank_high.le(5)]
        tails = {mid:set(g.metric_key) for mid,g in top.groupby('molecule_id')}
        pending,status = runtime['select'](scans,isdb,parent,runtime['base_keys'](base,True),tails)
        outputs[panel] = {}
        for mode,source_views in [('actual',None),('donor',donors)]:
            values,audit = collect_votes(rows,snapshots,lib,spec,scope,cfg,docs,grade,official,vars(policy),float('inf'),source_views)
            expected = {mid:r[mode]['frnet_winner'] for mid,r in votes.items() if r[mode]['frnet_winner']}
            if {mid:official(smiles) for mid,smiles in values.items()}!=expected:
                raise ValueError(f'Live FRNet vote differs in {panel}/{mode}')
            final,merge = apply_with_votes(base,scans,bank,valid,attempted,runtime,isdb,pending,status.copy(),isdb_rank,values)
            observed = {mid:list(map(runtime['canonical'],policy.split(ss))) for mid,ss in final.itertuples(index=False,name=None)}
            if observed!={mid:rec[mode]['frnet_ice_tail'] for mid,rec in votes.items()}:
                raise ValueError(f'Combined ranking differs in {panel}/{mode}')
            conflicts = [r for r in expected_conflicts if r['panel']==panel and r['mode']==mode]
            for conflict in conflicts:
                mid = conflict['mid']
                if official(values[mid])!=conflict['frnet'] or observed[mid][0]!=conflict['frnet']:
                    raise ValueError(f'FRNet did not win frozen conflict in {panel}/{mode}')
            outputs[panel][mode] = dict(audit=audit,merge=merge,exact_lists=len(observed),conflict_lists=len(conflicts))
        print(panel,outputs[panel],flush=True)
    seal(HERE/'verification.json',dict(inputs=stamp['blind'],bank=digest(path/'bank.json'),panels=outputs,
                                       code={n:digest(HERE/n) for n in ('frnet_vote.py','merge_votes.py','verify.py','notebook_votes.py')}))


if __name__=='__main__':
    main()
