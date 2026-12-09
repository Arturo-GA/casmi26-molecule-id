"""Bounded local scoring runner with one atomic receipt per Exp82 query."""

import argparse
import bz2
import json
import msvcrt
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic

from prepare_inputs import EXP78, HERE, INPUTS, ROOT, dag_filename, digest, read

WEIGHTS_SHA256 = '2e245330da46d83ba9501c62ee680e686aa2aae3809fdcc32a4f6d6a6bd245f6'
SCORE_SHA256 = '232f35ee50677f5a67dcbfece53185398f8dba8f4a7645473daef77543df1819'
INPUTS_SHA256 = 'dc55a095e79d0f47b7a2e3f56da50c4adce2aba258afb52c08e4820f19f6af15'


def check_assets():
    if digest(INPUTS) != INPUTS_SHA256:
        raise ValueError('Exp82 frozen input hash differs')
    if digest(EXP78/'score.py') != SCORE_SHA256:
        raise ValueError('The validated Exp78 scorer changed')
    for file in (EXP78/'deploy/fragnnet_e018.ckpt', EXP78/'site', ROOT/'exp15/site',
                 EXP78/'upstream/fragnnet/src/fragnnet/frag/compute_frags.cp312-win_amd64.pyd',
                 EXP78/'upstream/fragnnet/src/fragnnet/frag/multi_cut_bfs.cp312-win_amd64.pyd',
                 EXP78/'upstream/fragnnet/src/fragnnet/massformer/algos.cp312-win_amd64.pyd'):
        if not file.exists():
            raise FileNotFoundError(file)
    if digest(EXP78/'deploy/fragnnet_e018.ckpt') != WEIGHTS_SHA256:
        raise ValueError('The validated checkpoint changed')


def scope(entry):
    return dict(inputs_sha256=INPUTS_SHA256,weights_sha256=WEIGHTS_SHA256,score_sha256=SCORE_SHA256,
                panel=entry['panel'],adduct=entry['adduct'],molecule_id=entry['molecule_id'])


def seed_cache(queries, target, save):
    source = EXP78/'dag_cpu'
    receipts = {}
    if save.is_file():
        receipts = read(save)
    names = {dag_filename(smi) for entry in queries for smi in entry['candidates'].values()}
    for name in sorted(names):
        origin, cached = source/name, target/name
        if not origin.is_file():
            continue
        if cached.is_file() and name in receipts:
            if digest(cached) != receipts[name]:
                raise ValueError(f'Corrupt imported Exp78 DAG {name}')
            continue
        if cached.is_file():
            continue
        with bz2.open(origin,'rb') as stream:
            if stream.read(1)!=b'\x80':
                raise ValueError(f'Invalid trusted DAG {name}')
            while stream.read(131072):
                pass
        temporary = target/('.import-'+name)
        shutil.copyfile(origin,temporary)
        verified = digest(origin)
        if digest(temporary)!=verified:
            raise ValueError(f'The copied DAG differs for {name}')
        temporary.replace(cached)
        receipts[name]=verified
    from score import write_json
    write_json(save,receipts)


def worker(args):
    from score import obtain_model, score_entry, torch, write_json

    check_assets()
    queries = [q for q in read(INPUTS)['queries'] if q['ready']]
    if args.smoke:
        queries = [min((q for q in queries if q['adduct']==mode and q['tail_status']=='eligible'
                        and q['mass_eligible_omissions'] and any(not (EXP78/'dag_cpu'/dag_filename(s)).is_file()
                                                                for s in q['candidates'].values())),
                       key=lambda q:(len(q['candidates']),q['molecule_id']))
                   for mode in ('[M+H]+','[M-H]-')]
    out = HERE/('smoke' if args.smoke else 'runs')
    out.mkdir(exist_ok=True)
    dags = HERE/'dag_cpu'
    dags.mkdir(exist_ok=True)
    expected = {q['molecule_id'] for q in queries}
    if any(p.stem not in expected for p in out.glob('*.json')):
        raise ValueError('Unexpected query receipt')
    todo = []
    for q in queries:
        path = out/f"{q['molecule_id']}.json"
        if path.is_file():
            info=read(path)
            if any(info.get(k)!=v for k,v in scope(q).items()):
                raise ValueError(f'Invalid prior receipt {path.name}')
        else:
            todo.append((q,path))
    if not todo:
        print(f'All {len(queries)} query receipts already complete',flush=True)
        return
    seed_cache(queries,dags,HERE/'dag_import_manifest.json')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    model,cfg = obtain_model()
    print(f'{len(todo)}/{len(queries)} pending; {sum(p.numel() for p in model.parameters())} strict parameters',flush=True)
    for entry,path in todo:
        result = score_entry(entry,model,cfg,dags,args.batch_size)
        write_json(path,dict(**scope(entry),**result))
        print(entry['panel'],entry['molecule_id'],entry['adduct'],len(result['scores']),
              f"DAG {result['dag_seconds']:.2f}s",f"score {result.get('scoring_seconds',0):.2f}s",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--minutes',type=float,default=150)
    parser.add_argument('--threads',type=int,choices=(1,2,3,4),default=2)
    parser.add_argument('--batch-size',type=int,default=6)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    if not 0<args.minutes<=150 or args.batch_size<1:
        parser.error('Minutes must be in (0,150] and batch size must be positive')
    if args.check:
        check_assets()
        print(json.dumps(read(INPUTS)['counts'],sort_keys=True),flush=True)
        return
    if args.worker:
        return worker(args)
    check_assets()
    began=monotonic()
    command=[sys.executable,'-u',str(Path(__file__).resolve()),*sys.argv[1:],'--worker']
    log=HERE/('smoke.log' if args.smoke else 'run.log')
    with (HERE/'runner.lock').open('a+b') as lock, log.open('a',encoding='utf-8') as stream:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as exc:
            raise RuntimeError('An Exp82 runner is already active') from exc
        print(f'\nLocal CPU with {args.threads} threads, limit {args.minutes:g} min',file=stream,flush=True)
        try:
            result=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=args.minutes*60)
        except subprocess.TimeoutExpired:
            print(f'Paused after {monotonic()-began:.1f} s. Restart the same command to resume. {log}',flush=True)
            return
    print(f'Returned {result.returncode} in {monotonic()-began:.1f} s. {log}',flush=True)
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__=='__main__':
    main()
