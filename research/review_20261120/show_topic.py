import json, sys, re
from pathlib import Path
ROOT = Path(__file__).resolve().parent / 'snap'
lim = int(sys.argv[1])
def clean(s):
    s = s or ''
    s = re.sub(r'<[^>]+>', ' ', s)
    s = re.sub(r'[ \t]+', ' ', s)
    s = re.sub(r'\n\s*\n+', '\n', s)
    return s.strip()
def show(c, depth=0):
    pad = '  ' * depth
    print(f"{pad}- [{c.get('author_name')}] {str(c.get('post_date'))[:16]} votes={c.get('votes')}")
    print(pad + '  ' + clean(c.get('content'))[:lim].replace('\n', '\n' + pad + '  '))
    for r in c.get('replies', []) or []:
        show(r, depth + 1)
for tid in sys.argv[2:]:
    d = json.loads((ROOT / f'topic_{tid}.json').read_text(encoding='utf-8'))
    t = d['topic']
    print('=' * 100)
    print(tid, '|', t.get('title'), '|', t.get('author_name'), '|', str(t.get('post_date'))[:16], '| votes', t.get('votes'))
    print(clean(t.get('content'))[:lim])
    for c in d['comments']:
        show(c, 1)
