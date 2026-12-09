"""Pack all frozen Exp57 rival rows from already verified ICEBERG simulations."""

from pathlib import Path

import numpy as np

from cohort import HERE, digest, freeze, read
from heldout import BANK, EXP19, EXP57, metadata_catalogue
from fragment_features import profile


def batch_plan():
    cache = EXP19/'catalogue_cache'
    run = EXP19/'run'
    plan_path = cache/'plan.json'
    plan = read(plan_path)
    previous = run/'simulation_receipt.json'
    if digest(previous)!=plan['reusable_outputs_sha256']:
        raise ValueError('The original simulation receipt changed')
    if digest(run/'inference_freeze.json')!=plan['source_sha256'] or digest(BANK/'par_smiles.json')!=plan['registry_sha256']:
        raise ValueError('The catalogue inference or parent registry changed')
    for name,received in read(previous)['batches'].items():
        yield run/'batches'/name,run/'profiles'/name,received['input_sha256'],received
    for name,expected in plan['batches'].items():
        result = cache/'profiles'/name
        yield cache/'inputs'/name,result,expected,None


def main():
    challenge = EXP57/'isomer_candidates.json'
    cert = read(EXP57/'isomer_freeze.json')
    if digest(challenge)!=cert['selection']:
        raise ValueError('Frozen challenge changed')
    bench = read(challenge)
    needed = {r for g in bench.values() for r in g['candidates'].values()}
    cat = metadata_catalogue()
    lookup = {cat.smiles[r]:r for r in needed}
    if len(lookup)!=len(needed) or any(cat.offset[r+1]<=cat.offset[r] for r in needed):
        raise ValueError('Expected unique, historically eligible catalogue rows')
    receipts, found = {},{}
    for manifest,result,expected,receipt in batch_plan():
        if digest(manifest)!=expected:
            raise ValueError(f'Changed batch inputs {manifest}')
        inventory = set(read(manifest))
        intersection = inventory & lookup.keys()
        if not intersection:
            continue
        if receipt is None:
            receipt = read(result.with_suffix('.receipt.json'))
        out_hash = receipt.get('profiles_sha256',receipt.get('sha256'))
        if receipt['input_sha256']!=expected or digest(result)!=out_hash:
            raise ValueError(f'Changed predicted profiles {result}')
        data = read(result)
        if set(data)!=inventory:
            raise ValueError(f'Changed prediction inventory {result}')
        for s in intersection:
            row = lookup[s]
            if row in found:
                raise ValueError(f'Repeated catalogue row {row}')
            found[row] = profile(data[s],float(cat.mass[row]))
        receipts[result.relative_to(EXP19).as_posix()] = dict(input=expected, profiles=out_hash, selected=len(intersection))
    if set(found)!=needed:
        raise ValueError('Some of the frozen rival rows were never attempted')
    counts = np.zeros(len(cat.mass),dtype=np.int64)
    attempted = np.zeros(len(cat.mass),dtype=bool)
    accepted = []
    for r,p in sorted(found.items()):
        attempted[r] = True
        if p is None:
            continue
        mz, w = p
        bins = np.rint(mz*100).astype(np.uint32)
        if not np.array_equal(mz,bins.astype(np.float64)/100) or w.dtype!=np.float64:
            raise ValueError(f'Precision changed for row {r}')
        accepted.append((bins,w))
        counts[r] = len(bins)
    bank = HERE/'challenge_bank'
    bank.mkdir(exist_ok=True)
    arrays = dict(offset=np.r_[np.int64(0),counts.cumsum()], attempted=attempted,
                  mz_centi=np.concatenate([p[0] for p in accepted]),weights=np.concatenate([p[1] for p in accepted]))
    for name,arr in arrays.items():
        path = bank/f'{name}.npy'
        tmp = path.with_suffix('.tmp.npy')
        np.save(tmp,arr,allow_pickle=False)
        tmp.replace(path)
    freeze(bank/'bank.json',dict(challenge_sha256=digest(challenge), complete_original_catalogue=False,
                                 all_challenge_rivals_attempted=True,attempted=len(found),usable=len(accepted),
                                 sha256={f'{k}.npy':digest(bank/f'{k}.npy') for k in arrays}, batch_sources=receipts,
                                 source_catalogue={k:digest(BANK/k) for k in ('par_mass.npy','par_off.npy','par_smiles.json')},
                                 code=digest(Path(__file__))))
    print('Challenge bank',len(receipts),'batches,',len(found),'attempted,',len(accepted),'usable rivals',flush=True)


if __name__=='__main__':
    main()
