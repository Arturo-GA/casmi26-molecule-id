"""Reuse verified public ICEBERG predictions, and simulate only uncovered train structures."""

from argparse import ArgumentParser
from pathlib import Path
import subprocess
import sys

from cohort import HERE, ROOT, digest, freeze, read


OUTPUT = HERE/'profiles'
EXP19 = ROOT/'exp19'
EXP57 = ROOT/'exp57'
RUNTIME = ROOT/'exp09/runtime'
PACKAGE = ROOT/'exp01/competition_candidate/audit'


def sources():
    original = EXP19/'run'
    stamp = read(original/'simulation_receipt.json')
    if digest(original/'inference_freeze.json')!=stamp['inference_sha256']:
        raise ValueError('Unverified native Exp19 simulation inventory')
    for name, info in stamp['batches'].items():
        yield original/'batches'/name, info['input_sha256'], original/'profiles'/name, info['profiles_sha256']
    previous = read(EXP57/'simulations.json')
    if previous['cohort']!=read(EXP57/'cohort.json')['selection']:
        raise ValueError('The Exp57 copied profiles target a different cohort')
    for name, info in previous['files'].items():
        yield EXP57/'profiles'/name.replace('profile_','batch_'), info['input'], EXP57/'profiles'/name, info['output']
    cache = EXP19/'catalogue_cache'
    plan = read(cache/'plan.json')
    for stamp in sorted((cache/'profiles').glob('*.receipt.json')):
        info = read(stamp)
        name = stamp.name.replace('.receipt.json','.json')
        if info['input_sha256']!=plan['batches'][name]:
            raise ValueError('An ICEBERG cache receipt differs from the catalogue plan')
        yield cache/'inputs'/name, info['input_sha256'], cache/'profiles'/name, info['sha256']


def training():
    src = HERE/'groups.json'
    stamp = read(HERE/'cohort.json')
    if digest(src)!=stamp['groups_sha']:
        raise ValueError('Frozen training group inventory changed')
    return {c['smiles'] for group in read(src).values() for c in group['candidates']}


def reuse(wanted):
    found = {}
    reused = {}
    for inp, expected_in, out, expected_out in sources():
        new = wanted.difference(found).intersection(read(inp))
        if not new:
            continue
        if digest(inp)!=expected_in or digest(out)!=expected_out:
            raise ValueError(f'Cached profile input or output changed: {out}')
        candidate = read(out)
        if not new <= set(candidate):
            raise ValueError(f'Cached predictions missing from {out}')
        available = {s:candidate[s] for s in new if candidate[s] is not None}
        found.update(available)
        if available:
            reused[out.relative_to(ROOT).as_posix()] = dict(sha256=expected_out, profiles=len(available))
    return found,reused


def plan():
    OUTPUT.mkdir(exist_ok=True)
    input_receipt = read(EXP19/'run/inference_freeze.json')['files']
    files = [PACKAGE/'ice_runner.py', PACKAGE/'ckpt/gen.pt', PACKAGE/'ckpt/inten.pt',RUNTIME/'simulate.py']
    hashes = {p.relative_to(ROOT).as_posix():digest(p) for p in files}
    if any(input_receipt[k]!=v for k,v in hashes.items()):
        raise ValueError('The frozen public ICEBERG runtime changed')
    wanted = training()
    frozen_cache, receipts = reuse(wanted)
    freeze(OUTPUT/'cached.json',frozen_cache)
    missing = sorted(wanted.difference(frozen_cache))
    batches = {}
    for i in range(0,len(missing),450):
        path = OUTPUT/f'input_{i//450:02}.json'
        spec = missing[i:i+450]
        freeze(path,spec)
        batches[path.name] = dict(count=len(spec),sha=digest(path))
    freeze(OUTPUT/'plan.json',dict(cache_file=digest(OUTPUT/'cached.json'),sources=receipts,
                                   groups=digest(HERE/'groups.json'),wanted=len(wanted),reused=len(frozen_cache),
                                   new=len(missing),batches=batches,runtime=hashes))
    print(dict(structures=len(wanted),reused=len(frozen_cache),new=len(missing),batches=len(batches)),flush=True)


def run(device):
    spec = read(OUTPUT/'plan.json')
    if digest(HERE/'groups.json')!=spec['groups'] or any(digest(ROOT/p)!=h for p,h in spec['runtime'].items()):
        raise ValueError('Frozen simulation inputs or weights changed')
    for name, stamp in spec['batches'].items():
        src = OUTPUT/name
        dst = OUTPUT/name.replace('input_','predicted_')
        receipt = dst.with_suffix('.receipt.json')
        if digest(src)!=stamp['sha']:
            raise ValueError('Frozen training batch changed')
        if receipt.is_file():
            if read(receipt)['output']!=digest(dst):
                raise ValueError('Frozen batch simulation changed')
            continue
        temporary = dst.with_suffix('.partial.json')
        print('Simulating',name,stamp['count'],flush=True)
        with dst.with_suffix('.log').open('wb') as log:
            subprocess.run([sys.executable,'-B',str(RUNTIME/'simulate.py'),str(PACKAGE),str(src),str(temporary),
                            str(PACKAGE/'site'),device,'2400'],stdout=log,stderr=subprocess.STDOUT,check=True)
        result = read(temporary)
        if set(result)!=set(read(src)):
            raise ValueError('Native ICEBERG simulation emitted an incomplete set of keys')
        temporary.replace(dst)
        freeze(receipt,dict(output=digest(dst),input=digest(src),complete=sum(p is not None for p in result.values())))


def load():
    plan = read(OUTPUT/'plan.json')
    path = OUTPUT/'cached.json'
    if digest(path)!=plan['cache_file']:
        raise ValueError('Copied reusable profiles changed')
    merged = read(path)
    for name, item in plan['batches'].items():
        src = OUTPUT/name
        dst = OUTPUT/name.replace('input_','predicted_')
        stamp = read(dst.with_suffix('.receipt.json'))
        if digest(src)!=item['sha'] or stamp['input']!=item['sha'] or stamp['output']!=digest(dst):
            raise ValueError(f'Cached batch {name} changed')
        raw = read(dst)
        if set(raw)&set(merged):
            raise ValueError('Duplicates in training profile inventory')
        merged.update(raw)
    if set(merged)!=training():
        raise ValueError('Profiles and structures are no longer one to one')
    return merged


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('plan','run'))
    cli.add_argument('--device',default='cuda:0')
    args = cli.parse_args()
    plan() if args.stage=='plan' else run(args.device)
