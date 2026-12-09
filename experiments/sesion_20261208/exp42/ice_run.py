"""Reuse verified ICE triplets and simulate missing structures in guarded local batches."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from ice_prepare import RUN
from index import EXP38, HERE, ROOT, digest


RUNNER = ROOT/'exp09/runtime/simulate.py'
PACKAGE = ROOT/'exp01/competition_candidate/audit'
WEIGHTS = {'gen.pt':'deef0451c1870d2125653bb212c9d95c5b5d9bf80156dfa9b22fedda7db49bea',
           'inten.pt':'c49e330e049d3a8b0095026ed694fcf70045c24305354853732aaa5f89d55068'}
BATCH = 384


def read(path):
    return json.loads(path.read_bytes())


def write(path, rows):
    path.write_text(json.dumps(rows,separators=(',',':'),sort_keys=True)+'\n',encoding='utf-8')


def reused_profiles(wanted):
    profiles = {}
    files = {}
    sources = []
    for exp in ('exp37','exp41'):
        root = ROOT/exp
        for stamp in sorted(root.glob('profiles_*.receipt.json')):
            path = root/stamp.name.replace('.receipt','')
            receipt = read(stamp)
            if receipt['runner']==digest(RUNNER) and (exp=='exp41' or receipt['weights']==WEIGHTS):
                if exp=='exp41' and read(root/'freeze.json')['code']!=digest(root/'forward.py'):
                    continue
                inputs = root/stamp.name.replace('profiles_','batch_').replace('.receipt','')
                sources.append((inputs,path,receipt['input'],receipt['output']))
    catalogue = ROOT/'exp19/catalogue_cache'
    plan = read(catalogue/'plan.json') if (catalogue/'plan.json').is_file() else {}
    early = ROOT/'exp19/run/inference_freeze.json'
    if plan and early.is_file() and plan.get('source_sha256')==digest(early):
        expected = read(early).get('files',{})
        runtime_ok = digest(RUNNER) in expected.values() and all(value in expected.values() for value in WEIGHTS.values())
        if runtime_ok:
            for stamp in sorted((catalogue/'profiles').glob('*.receipt.json')):
                receipt = read(stamp)
                name = stamp.name.replace('.receipt','')
                if plan['batches'].get(name)==receipt['input_sha256']:
                    sources.append((catalogue/'inputs'/name,catalogue/'profiles'/name,
                                    receipt['input_sha256'],receipt['sha256']))
    for inputs,path,guide,stamp in sources:
        assert digest(inputs)==guide
        overlap = set(read(inputs)) & (wanted - profiles.keys())
        if not overlap:
            continue
        assert digest(path)==stamp
        rows = read(path)
        reused = {s:rows[s] for s in overlap if rows[s] is not None}
        if reused:
            profiles.update(reused)
            files[path.relative_to(ROOT).as_posix()] = dict(sha256=stamp,reused=len(reused))
    return profiles,files


def wait_for_gpu(max_wait):
    started = time.monotonic()
    while True:
        raw = subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
        free = int(raw.splitlines()[0].strip())
        if free>=5120:
            return free
        if time.monotonic()-started>=max_wait:
            raise RuntimeError(f'Only {free} MiB GPU free after {max_wait} seconds')
        time.sleep(10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-seconds',type=int,default=120)
    parser.add_argument('--reuse-only',action='store_true')
    args = parser.parse_args()
    frozen = read(RUN/'inputs_freeze.json')
    assert frozen['target_sha']==digest(RUN/'targets.json') and frozen['protocol']==digest(HERE/'ICE.md')
    assert frozen['exp38']==digest(EXP38/'freeze.json') and frozen['code']==digest(HERE/'ice_prepare.py')
    assert all(digest(PACKAGE/'ckpt'/name)==value for name,value in WEIGHTS.items())
    wanted = set(read(RUN/'targets.json'))
    saved = RUN/'reused_profiles.json'
    prior = RUN/'reused_receipt.json'
    if saved.is_file() and prior.is_file():
        receipt = read(prior)
        assert receipt['target_sha']==frozen['target_sha'] and receipt['reuse_sha']==digest(saved)
        profiles, files = read(saved),receipt['sources']
    else:
        profiles, files = reused_profiles(wanted)
        write(saved,profiles)
        write(prior,dict(target_sha=frozen['target_sha'],reuse_sha=digest(saved),sources=files))
    missing = sorted(wanted-profiles.keys())
    print(f'ICE request {len(wanted)} structures, {len(profiles)} verified reusable triplets, {len(missing)} pending',flush=True)
    if args.reuse_only:
        return
    hashes = {}
    for i in range(0,len(missing),BATCH):
        subset = missing[i:i+BATCH]
        inp = RUN/f'batch_{i}.json'
        out = RUN/f'profiles_{i}.json'
        stamp = out.with_suffix('.receipt.json')
        write(inp,subset)
        expected = dict(input=digest(inp),runner=digest(RUNNER),weights=WEIGHTS)
        if not stamp.is_file():
            memory = wait_for_gpu(args.wait_seconds)
            pending = out.with_suffix('.partial.json')
            print(f'ICE batch at {i}, {len(subset)} structures, free GPU memory {memory} MiB',flush=True)
            with (RUN/f'gpu_{i}.log').open('wb') as log:
                subprocess.run([sys.executable,'-B',str(RUNNER),str(PACKAGE),str(inp),str(pending),
                                str(PACKAGE/'site'),'cuda:0','600'],check=True,stdout=log,stderr=subprocess.STDOUT)
            assert set(read(pending))==set(subset)
            pending.replace(out)
            write(stamp,dict(expected,output=digest(out)))
        assert read(stamp)==dict(expected,output=digest(out))
        hashes[out.name] = read(stamp)
        profiles.update(read(out))
    assert set(profiles)==wanted
    path = RUN/'complete_profiles.json'
    write(path,profiles)
    write(RUN/'profiles_freeze.json',dict(profile_sha=digest(path),targets=len(wanted),complete=sum(v is not None for v in profiles.values()),
                                        input=digest(RUN/'inputs_freeze.json'),reused=files,batches=hashes))


if __name__=='__main__':
    main()
