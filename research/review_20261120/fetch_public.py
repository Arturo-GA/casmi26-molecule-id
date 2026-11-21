"""Read-only Kaggle snapshots for the 2026-11-20 review. No executions or submissions."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parent / 'snap'
SLUG = 'enveda-CASMI26-molecule-id-mass-spectra'
api = KaggleApi()
api.authenticate()


def pack(obj):
    fields = ('id', 'title', 'content', 'author_name', 'author_id', 'post_date', 'votes',
              'comment_count', 'is_pinned')
    result = {k: getattr(obj, k) for k in fields if hasattr(obj, k)}
    if getattr(obj, 'replies', None):
        result['replies'] = [pack(x) for x in obj.replies]
    return result


def save(name, obj):
    (ROOT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding='utf-8')


cmd = sys.argv[1]
if cmd == 'topics':
    seen = {}
    for sort in ('recent', 'hot', 'votes'):
        for page in (1, 2, 3, 4, 5):
            try:
                result = api.competition_list_topics(SLUG, sort_by=sort, page=page)
            except Exception as exc:  # noqa: BLE001
                print('ERR', sort, page, repr(exc)[:200])
                break
            if not result.topics:
                break
            for x in result.topics:
                seen[x.id] = pack(x)
    save('topics_all.json', {'checked_utc': datetime.now(timezone.utc).isoformat(), 'topics': list(seen.values())})
    for t in sorted(seen.values(), key=lambda d: str(d.get('post_date')), reverse=True):
        print(t['id'], str(t.get('post_date'))[:16], t.get('votes'), t.get('comment_count'), '|', t.get('author_name'), '|', t['title'])
elif cmd == 'kernels':
    fields = ('ref', 'title', 'author', 'last_run_time', 'total_votes', 'public_score', 'current_version_number')
    out = {}
    for sort in ('scoreDescending', 'dateRun', 'voteCount', 'hotness'):
        rows = []
        for page in (1, 2, 3):
            try:
                result = api.kernels_list(competition=SLUG, sort_by=sort, page_size=50, page=page)
            except Exception as exc:  # noqa: BLE001
                print('ERR', sort, page, repr(exc)[:200])
                break
            if not result:
                break
            rows += [{k: getattr(x, k) for k in fields if hasattr(x, k)} for x in result]
        out[sort] = rows
        print('==', sort, len(rows))
        for r in rows[:60]:
            print(r.get('public_score'), str(r.get('last_run_time'))[:16], r.get('total_votes'), r.get('ref'), '|', r.get('title'))
    save('kernels.json', {'checked_utc': datetime.now(timezone.utc).isoformat(), 'lists': out})
elif cmd == 'topic':
    for topic_id in map(int, sys.argv[2:]):
        try:
            topic, comments, token = api.forums_topic_show(topic_id)
        except Exception as exc:  # noqa: BLE001
            print('ERR', topic_id, repr(exc)[:200])
            continue
        payload = {'checked_utc': datetime.now(timezone.utc).isoformat(), 'topic': pack(topic),
                   'comments': [pack(x) for x in comments], 'next_page_token': token}
        save(f'topic_{topic_id}.json', payload)
        print(topic_id, topic.title, len(comments), 'comments')
elif cmd == 'leaderboard':
    lb = api.competition_leaderboard_view(SLUG)
    rows = [{k: getattr(x, k) for k in ('team_id', 'team_name', 'submission_date', 'score') if hasattr(x, k)} for x in lb]
    save('leaderboard.json', {'checked_utc': datetime.now(timezone.utc).isoformat(), 'rows': rows})
    for i, r in enumerate(rows[:60], 1):
        print(i, r.get('score'), str(r.get('submission_date'))[:16], r.get('team_name'))
    print('total rows', len(rows))
