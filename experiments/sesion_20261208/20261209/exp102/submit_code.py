"""Submit a KERNEL to this code competition, which is the only route that actually scores it.

Why this exists: the commit run of this pipeline writes a placeholder submission.csv - 388 of its 400
rows carry a single candidate, and only the 12 "visible smoke" molecules get full lists (the kernel log
says so outright). Every one of our four previously scored kernels has exactly the same 1.72-candidate
average in its output, so those 0.532 / 0.531 / 0.529 scores were NEVER produced by uploading that file:
Kaggle re-ran each notebook on the hidden test. Uploading the file is both pointless and, as it turned
out, rejected with 400.

Usage: submit_code.py <owner/slug> "<message>" [version]
"""
import sys

from kaggle.api.kaggle_api_extended import KaggleApi

COMP = 'enveda-CASMI26-molecule-id-mass-spectra'


def main():
    slug, message = sys.argv[1], sys.argv[2]
    version = int(sys.argv[3]) if len(sys.argv) > 3 else None
    api = KaggleApi()
    api.authenticate()
    kw = dict(file_name='submission.csv', message=message, competition=COMP, kernel=slug)
    if version is not None:
        kw['kernel_version'] = version
    try:
        r = api.competition_submit_code(**kw)
    except Exception as e:
        resp = getattr(e, 'response', None)
        print(f'FAILED {type(e).__name__}: {e}')
        if resp is not None:
            print(f'  status {resp.status_code}')
            print(f'  body   {resp.text[:1200]}')
        return 1
    print('response:', r)
    for attr in ('ref', 'message', 'error', 'url', 'id'):
        if hasattr(r, attr):
            print(f'  {attr} = {getattr(r, attr)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
