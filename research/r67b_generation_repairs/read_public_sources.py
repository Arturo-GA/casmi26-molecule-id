"""Read only public Kaggle discussions and kernel metadata; no model/data pulls."""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(__file__).resolve().parent / "primary_snapshots"
OUT.mkdir(parents=True, exist_ok=True)
COMP = "enveda-CASMI26-molecule-id-mass-spectra"
api = KaggleApi()
api.authenticate()


def pack(obj):
    fields = ("id", "name", "title", "content", "author_name", "post_date")
    data = {key: getattr(obj, key) for key in fields if hasattr(obj, key)}
    if getattr(obj, "replies", None):
        data["replies"] = [pack(item) for item in obj.replies]
    return data


manifest = {"retrieved_utc": datetime.now(timezone.utc).isoformat(), "files": []}


def save(name, payload, source):
    path = OUT / name
    path.write_text(json.dumps(payload, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
    manifest["files"].append({"name": name, "bytes": path.stat().st_size,
                              "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                              "source": source})
    print(name, path.stat().st_size, flush=True)


for topic_id in (750241, 751300, 741659, 743254):
    topic, comments, token = api.forums_topic_show(topic_id)
    save(f"topic_{topic_id}.json",
         {"topic": pack(topic), "comments": [pack(item) for item in comments],
          "next_page_token": token},
         f"https://www.kaggle.com/competitions/{COMP}/discussion/{topic_id}")

for sort in ("dateCreated", "scoreDescending"):
    kernels = api.kernels_list(competition=COMP, sort_by=sort, page=1, page_size=50)
    rows = []
    for kernel in kernels:
        fields = ("id", "ref", "title", "author", "last_run_time", "lastRunTime",
                  "total_votes", "totalVotes", "is_private", "isPrivate",
                  "current_version_number", "currentVersionNumber", "url")
        row = {key: getattr(kernel, key) for key in fields if hasattr(kernel, key)}
        if hasattr(kernel, "to_dict"):
            row = kernel.to_dict()
        rows.append(row)
    save(f"kernels_{sort}_page1.json", rows,
         f"KaggleApi.kernels_list(competition={COMP},sort_by={sort},page=1,page_size=50)")

(OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
