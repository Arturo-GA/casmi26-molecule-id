"""Read public Kaggle discussion bodies/comments without CLI truncation."""
import json,sys
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi
root=Path(__file__).resolve().parent
api=KaggleApi();api.authenticate()
def pack(obj):
    fields=('id','title','content','author_name','author_id','post_date','votes','comment_count','is_pinned')
    d={k:getattr(obj,k) for k in fields if hasattr(obj,k)}
    if getattr(obj,'replies',None):d['replies']=[pack(x) for x in obj.replies]
    return d
for topic_id in map(int,sys.argv[1:]):
    topic,comments,token=api.forums_topic_show(topic_id)
    payload=dict(topic=pack(topic),comments=[pack(x) for x in comments],next_page_token=token)
    (root/f'topic_{topic_id}_full.json').write_text(json.dumps(payload,indent=2,default=str,ensure_ascii=False),encoding='utf-8')
    print(topic_id,len(comments),'comments',len(topic.content or ''),'body chars',flush=True)
