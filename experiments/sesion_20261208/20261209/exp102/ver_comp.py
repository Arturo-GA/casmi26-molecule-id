"""EXP102: why did «kaggle competitions submit -f» return 400 for CASMI26?

The suspicion is that this is a code competition, where submissions are made from a notebook version
and a file upload is refused outright. If so, C cannot be submitted from this machine's CLI at all,
and that has to be said plainly instead of retried.
"""
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from kaggle.api.kaggle_api_extended import KaggleApi  # noqa: E402

a = KaggleApi()
a.authenticate()
r = a.competitions_list(search='CASMI26')
items = getattr(r, 'competitions', None) or getattr(r, 'items', None) or []
for x in items:
    d = {k: v for k, v in vars(x).items() if not k.startswith('_')}
    print('---', d.get('ref'))
    for k in sorted(d):
        v = d[k]
        if any(t in k.lower() for t in ('submission', 'kernel', 'deadline', 'enabled',
                                        'type', 'category', 'reward')):
            print(f'   {k} = {v}')
