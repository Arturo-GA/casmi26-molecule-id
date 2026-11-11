"""Read only public competition text, not datasets, labels or predictions."""
import json
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

out = Path(__file__).resolve().parent / 'primary_class3'
out.mkdir(exist_ok=True)
api = KaggleApi()
api.authenticate()

def pack(obj):
    fields = ('id', 'name', 'title', 'content', 'author_name', 'post_date')
    d = {k: getattr(obj, k) for k in fields if hasattr(obj, k)}
    if getattr(obj, 'replies', None):
        d['replies'] = [pack(x) for x in obj.replies]
    return d

for topic_id in (742274, 741404, 753724):
    topic, comments, token = api.forums_topic_show(topic_id)
    payload = dict(topic=pack(topic), comments=[pack(x) for x in comments], next_page_token=token)
    (out / f'topic_{topic_id}.json').write_text(json.dumps(payload, indent=2, default=str, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(payload, default=str, ensure_ascii=True))

pages = api.competition_list_pages('enveda-CASMI26-molecule-id-mass-spectra')
print('PAGES TYPE', type(pages).__name__)
for page in pages:
    payload = pack(page)
    (out / f'page_{getattr(page, "name", getattr(page, "id", "unknown"))}.json').write_text(json.dumps(payload, indent=2, default=str, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(payload, default=str, ensure_ascii=True))
