"""Exp84: verify that the arm-1 merge (FRNet head + Exp19 tail, no ICE heads) reproduces the frozen
Exp64 'frnet_tail' lists on all three replays, for both real and donor spectra.
Same inputs and live FRNet scoring as exp64/competition_candidate/verify.py."""

import json
import os
from pathlib import Path
import sys

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXP64 = ROOT/'exp64'
EXP19 = ROOT/'exp19'
EXP53 = ROOT/'exp53'
os.environ.setdefault('NUMBA_CACHE_DIR',str(EXP64/'numba_cache'))
sys.path[:0] = [str(HERE),str(EXP64),str(EXP64/'competition_candidate'),str(EXP19/'competition_candidate'),
                str(EXP19),str(EXP53),str(EXP53/'competition_candidate')]
from compare_layers import PANELS, digest, read
from build import runtime_modules
from prepare import BANK, blind_queries
from replicate import DOCS, notebook_functions, official
import policy
from packed_overlay import load_bank
from frnet_vote import collect_votes
from merge_votes_arm1 import apply_with_votes


def main():
    torch.set_num_threads(4)
    runtime = dict(__name__='exp84_test_exp19',__file__=str(HERE/'embedded_exp19.py'))
    exec(compile(runtime_modules()['runtime.py'],runtime['__file__'],'exec'),runtime)
    parent = runtime['metadata'](BANK)
    path = EXP19/'catalogue_cache/bank_full'
    bank,valid,attempted = load_bank(path,parent,runtime,True)
    scope,ff,nets,cfg = notebook_functions()
    grade = policy.scorer(scope,ff,nets)
    docs = scope['knowledge'](pd.read_parquet(DOCS,columns=['scorer_key','kingdoms','n_organisms','n_references']))
    blinded = EXP64/'blind.json'
    stamp = read(EXP64/'freeze.json')
    if digest(blinded)!=stamp['blind']:
        raise ValueError('Frozen blind composition changed')
    frozen = read(blinded)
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
        donors = {mid:row['donor'] for mid,row in read(ROOT/'exp43'/f'{panel}_donors.json').items()}
        scans,_ = blind_queries(panel)
        isdb_rank = pd.read_parquet(EXP19/'run/blind'/panel/'isdb_ranked.parquet')
        isdb = runtime['leaders'](isdb_rank)
        top = isdb_rank[isdb_rank.score.gt(0)&isdb_rank.rank_high.le(5)]
        tails = {mid:set(g.metric_key) for mid,g in top.groupby('molecule_id')}
        pending,status = runtime['select'](scans,isdb,parent,runtime['base_keys'](base,True),tails)
        outputs[panel] = {}
        for mode,source_views in [('actual',None),('donor',donors)]:
            values,audit = collect_votes(rows,snapshots,lib,spec,scope,cfg,docs,grade,official,vars(policy),float('inf'),source_views)
            final,merge = apply_with_votes(base,scans,bank,valid,attempted,runtime,isdb,pending,status.copy(),isdb_rank,values)
            observed = {mid:list(map(runtime['canonical'],policy.split(ss))) for mid,ss in final.itertuples(index=False,name=None)}
            expected = {mid:rec[mode]['frnet_tail'] for mid,rec in votes.items()}
            bad = [mid for mid in expected if observed.get(mid)!=expected[mid]]
            native = {mid:list(map(runtime['canonical'],policy.split(ss))) for mid,ss in base.itertuples(index=False,name=None)}
            first_changed = sum(observed[m][0]!=native[m][0] for m in observed)
            outputs[panel][mode] = dict(audit=audit,merge=merge,lists=len(observed),mismatches=len(bad),
                                        mismatch_ids=bad[:10],first_place_changed=first_changed)
            print(panel,mode,outputs[panel][mode],flush=True)
    (HERE/'verification_arm1.json').write_text(json.dumps(outputs,indent=2,default=str)+'\n',encoding='utf-8')
    total = sum(o['mismatches'] for p in outputs.values() for o in p.values())
    print('TOTAL_MISMATCHES',total,flush=True)


if __name__=='__main__':
    main()
