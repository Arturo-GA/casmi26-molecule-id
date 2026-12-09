"""Resume independent verification of MFSA members after transient network failures."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from extract import HERE, SOURCE, process, read


def run(limit):
    cohort=read(HERE/'selection_freeze.json')
    remaining=[r for r in cohort['records'] if not r['exclusion']
               and not (HERE/'members'/f"{r['sample_id']}.json").is_file()]
    print('Remaining eligible vouchers',len(remaining),flush=True)
    index={}
    for path in SOURCE.glob('zip_index_15503081_*.json'):
        data=read(path)
        for member in data['members']:
            p=Path(member['name'])
            if p.suffix.casefold()=='.mzml':
                index[p.name.split('_',1)[0]]=(data['source'],member)
    failures=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs={pool.submit(process,r,index):r['sample_id'] for r in remaining[:limit]}
        for task in as_completed(jobs):
            try:
                task.result()
            except (OSError, ValueError) as error:
                failures.append(jobs[task])
                detail=error.__cause__ or error
                print(jobs[task],type(error).__name__,str(detail)[:200],flush=True)
    print('Batch failures',sorted(failures),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--limit',type=int,default=25)
    run(ap.parse_args().limit)
