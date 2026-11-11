"""Blindness audit: scan analyst transcripts for forbidden file access or forbidden online sources.

Usage: python -I audit_blindness.py <workflow_transcript_dir> <out_json>
Each agent-*.jsonl is matched to its case by the 'caso Kxx' text in its first user prompt.
Flags every tool call whose input mentions a forbidden path/pattern. WebSearch/WebFetch calls are
listed for manual review.
"""
import sys, json, re
from pathlib import Path

tdir = Path(sys.argv[1]); out = Path(sys.argv[2])
FORBID = [r'r10_r8', r'r53_', r'r55_', r'r66', r'r67', r'r68', r'labels', r'curator', r'ANSWERS', r'ciego_private',
          r'[\\/]research[\\/]', r'[\\/]data[\\/]', r'train\.parquet', r'submissions', r'per_query', r'queries\.parquet',
          r'scratchpad', r'PANEL_MANIFEST', r'curate\.py', r'score\.py', r'audit_blindness']
ONLINE = [r'gnps', r'massbank', r'mona\b', r'mzcloud', r'hmdb', r'nist', r'metlin', r'massbank\.eu']
rows = []
for f in sorted(tdir.glob('agent-*.jsonl')):
    case = None; calls = []; flagged = []; web = []
    for line in f.read_text(encoding='utf-8', errors='replace').splitlines():
        try:
            ev = json.loads(line)
        except Exception:
            continue
        msg = ev.get('message') or {}
        content = msg.get('content')
        if case is None and msg.get('role') == 'user':
            text = content if isinstance(content, str) else ' '.join(c.get('text', '') for c in (content or []) if isinstance(c, dict))
            m = re.search(r'el caso (K\d\d)', text)
            if m:
                case = m.group(1)
        if isinstance(content, list):
            for c in content:
                if isinstance(c, dict) and c.get('type') == 'tool_use':
                    name = c.get('name'); inp = json.dumps(c.get('input'), ensure_ascii=False)
                    calls.append(name)
                    own = case or ''
                    # other packets than the agent's own
                    others = [k for k in re.findall(r'K\d\d', inp) if own and k != own]
                    hits = [p for p in FORBID if re.search(p, inp, re.I)]
                    if others:
                        hits.append('otro_paquete:' + ','.join(sorted(set(others))))
                    if name in ('WebSearch', 'WebFetch') or 'curl' in inp or 'http' in inp:
                        web.append(inp[:300])
                        hits += ['online:' + p for p in ONLINE if re.search(p, inp, re.I)]
                    if hits:
                        flagged.append(dict(tool=name, hits=hits, input=inp[:400]))
    rows.append(dict(file=f.name, case=case, n_tool_calls=len(calls), flagged=flagged, web_calls=web))
res = dict(transcripts=len(rows), cases=sorted(r['case'] for r in rows if r['case']),
           cases_with_flags=sorted({r['case'] for r in rows if r['flagged']}), detail=rows)
out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding='utf-8')
print('transcripts', len(rows), '| casos', len(res['cases']), '| con marcas', res['cases_with_flags'])
for r in rows:
    if r['flagged']:
        print(r['case'], r['file'])
        for x in r['flagged'][:6]:
            print('   ', x['tool'], x['hits'], x['input'][:200])
