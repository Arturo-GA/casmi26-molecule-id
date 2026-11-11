"""Read-only public competition/leaderboard snapshot for planning."""
import json,math
from pathlib import Path
from datetime import datetime,timezone
from kaggle.api.kaggle_api_extended import KaggleApi,ApiGetLeaderboardRequest

slug='enveda-CASMI26-molecule-id-mass-spectra'
api=KaggleApi();api.authenticate()
competition=next(c for c in api.competitions_list(search='CASMI').competitions if c.ref.rstrip('/').endswith(slug))
fields=('id','ref','title','category','team_count','user_rank','deadline','new_entrant_deadline','merger_deadline','awards_points','max_daily_submissions','max_team_size')
meta={k:getattr(competition,k) for k in fields}
rows=[];token=None
with api.build_kaggle_client() as client:
    for _ in range(2):
        req=ApiGetLeaderboardRequest();req.competition_name=slug;req.override_public=True;req.page_size=200;req.page_token=token
        response=client.competitions.competition_api_client.get_leaderboard(req)
        rows.extend(dict(team_id=r.team_id,score=r.score) for r in response.submissions)
        token=response.next_page_token
        if not token:break
assert len({r['team_id'] for r in rows})==len(rows),'Page overlap'
assert all(float(a['score'])>=float(b['score']) for a,b in zip(rows,rows[1:]))
limit=math.floor(meta['team_count']*.05)
summary=dict(checked_utc=datetime.now(timezone.utc).isoformat(),competition=meta,
    estimated_silver_or_better_rank_under_current_rule=limit,
    rule='Top 5% for 1000+ teams; final participation/eligibility/private ranking determine actual medals',
    public_rows=len(rows),positions={str(n):rows[n-1]['score'] for n in (1,50,100,150,200,limit,250,300,400) if n<=len(rows)},
    public_leaderboard=rows)
out=Path(__file__).with_name('silver_target_snapshot.json');out.write_text(json.dumps(summary,indent=2,default=str),encoding='utf-8')
print(json.dumps({k:v for k,v in summary.items() if k!='public_leaderboard'},indent=2,default=str))
