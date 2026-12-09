"""CPU pilot controller. Each completed query is sealed before starting the next."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

HERE=Path(__file__).resolve().parent
EXPECTED_WEIGHTS='2e245330da46d83ba9501c62ee680e686aa2aae3809fdcc32a4f6d6a6bd245f6'
INPUTS=HERE/'inputs.json'


def digest(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def worker(args):
    from score import CKPT, obtain_model, score_entry, torch, write_json

    if digest(CKPT)!=EXPECTED_WEIGHTS:
        raise ValueError('The checkpoint differs from the audited public file')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    model, cfg=obtain_model()
    print('Strict state restoration, parameters',sum(p.numel() for p in model.parameters()),flush=True)
    frozen_hash=digest(INPUTS)
    score_hash=digest(HERE/'score.py')
    queries=json.loads(INPUTS.read_bytes())['queries']
    if args.smoke:
        queries=[next(row for row in queries if row['panel']=='ciead' and row['adduct']==adduct)
                 for adduct in ('[M+H]+','[M-H]-')]
    out=HERE/('smoke' if args.smoke else 'runs')
    out.mkdir(exist_ok=True)
    dags=HERE/'dag_cpu'
    dags.mkdir(exist_ok=True)
    for entry in queries:
        path=out/(entry['molecule_id']+'.json')
        scope=dict(inputs_sha256=frozen_hash,weights_sha256=EXPECTED_WEIGHTS,score_sha256=score_hash,
                   panel=entry['panel'],adduct=entry['adduct'],molecule_id=entry['molecule_id'])
        if path.exists():
            cached=json.loads(path.read_bytes())
            if any(cached.get(k)!=v for k,v in scope.items()):
                raise ValueError('Stored predictions were produced with different inputs or runtime')
            continue
        result=score_entry(entry,model,cfg,dags,args.batch_size)
        write_json(path,dict(**scope,**result))
        print(entry['panel'],entry['molecule_id'],entry['adduct'],len(result['scores']),
              result['dag_seconds'],result.get('scoring_seconds'),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--minutes',type=float,default=30)
    p.add_argument('--threads',type=int,choices=(1,2,3,4),default=2)
    p.add_argument('--batch-size',type=int,default=6)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    args=p.parse_args()
    if args.worker:
        return worker(args)
    if args.minutes<=0 or args.batch_size<1:
        p.error('Minutes and batch size must be positive')
    command=[sys.executable,'-u',str(Path(__file__).resolve()),*sys.argv[1:],'--worker']
    log=HERE/('smoke.log' if args.smoke else 'run.log')
    start=monotonic()
    with log.open('a',encoding='utf-8') as stream:
        print(f'\nCPU run with {args.threads} threads and {args.minutes:.1f} minute limit',file=stream,flush=True)
        try:
            result=subprocess.run(command,cwd=HERE.parent,stdout=stream,stderr=subprocess.STDOUT,
                                  timeout=args.minutes*60)
        except subprocess.TimeoutExpired:
            print(f'Paused at {monotonic()-start:.1f} s. Sealed queries can be resumed. {log}',flush=True)
            return
    print(f'Returned {result.returncode} in {monotonic()-start:.1f} s. {log}',flush=True)
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__=='__main__':
    main()
