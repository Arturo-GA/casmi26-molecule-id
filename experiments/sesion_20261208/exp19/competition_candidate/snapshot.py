"""Archive existing Kaggle receipts through the read-only submission endpoint."""
import argparse
import json
from pathlib import Path
import time

from kaggle.api.kaggle_api_extended import KaggleApi

HERE=Path(__file__).resolve().parent


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("ref",type=int)
    parser.add_argument("--watch",action="store_true")
    args=parser.parse_args()
    control=args.ref==59547690
    api=KaggleApi()
    api.authenticate()
    last=None
    while True:
        try:
            row=api.get_submission(args.ref)
        except Exception:
            if not args.watch:
                raise
            time.sleep(90)
            continue
        state=row.status.name
        saved=dict(ref=args.ref,description=row.description,status=state,error=row.error_description,
                   publicScore=row.public_score,privateScore=row.private_score,date=str(row.date))
        if not row.description.startswith("Paired control," if control else "Exp19 "):
            raise ValueError("Unexpected competition receipt description")
        folder=HERE.parents[1]/"baseline/team_control_0531" if control else HERE
        path=folder/f"official_{args.ref}.json"
        if saved!=last:
            tmp=path.with_suffix(".partial")
            tmp.write_text(json.dumps(saved,indent=2),encoding="utf-8")
            tmp.replace(path)
            print(args.ref,state,row.error_description,row.public_score,flush=True)
            last=saved
        if not args.watch or state in {"COMPLETE","ERROR","CANCELLED","CANCELED"}:
            break
        time.sleep(90)
