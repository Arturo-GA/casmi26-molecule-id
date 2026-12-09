"""Select every remaining query that shares a fully cached two-simulator window."""

from pathlib import Path
import json
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "exp70"))
from cohort import first, select
from download import cached


def pin_windows():
    result = {}
    known = [ROOT / folder / "cohort.json" for folder in ("exp61","exp62","exp70")]
    pairs = {(r["formula"],r["sign"]) for path in known for g in first.read(path).values() for r in g.values()}
    recent = {m:first.read(ROOT/"exp70"/(m+"_downloads.json")) for m in ("iceberg","glacier")}
    for f,s in sorted(pairs):
        stem=f+"_"+s
        entries={}
        for m in recent:
            rec=recent[m].get(stem) or cached(m,(f,s))
            if rec and rec["state"]=="complete":
                entries[m]=dict(file=rec["file"],sha256=rec["sha256"])
        if len(entries)==2:
            result[stem]=entries
    return result


def main():
    prior=[ROOT / run / "cohort.json" for run in ("exp61","exp62","exp70")]
    excluded={mid for path in prior for group in first.read(path).values() for mid in group}
    windows=pin_windows()
    selected,denom={},{}
    for panel in ("rypar","ciead","myco"):
        q=ROOT/first.PANELS[panel]/"blind/casmi_blind_panel.parquet"
        assert first.sha(q)==first.read(q.parent/"blind_manifest.json")["sha256"]
        spectra=pd.read_parquet(q)
        smi,base,_=first.lists(panel)
        selected[panel]={}
        eligible=seen=0
        for mid,view in spectra.groupby("molecule_id",sort=True):
            if mid in excluded:
                continue
            seen+=1
            assert [first.key(s) for s in smi[mid][:3]]==base[mid][:3]
            row=select(mid,view,spectra,smi[mid])
            if row:
                eligible+=1
                if row["formula"]+"_"+row["sign"] in windows:
                    selected[panel][mid]=row
        denom[panel]=dict(unexposed=seen,eligible=eligible,shared=len(selected[panel]),query_sha=first.sha(q))
    out=dict(protocol=first.sha(HERE/"PROTOCOL.md"),base=first.sha(ROOT/"exp64/blind.json"),
             code=first.sha(Path(__file__)),excluded=[first.sha(p) for p in prior],denominators=denom,
             windows=windows,cohort=selected)
    (HERE/"cohort_freeze.json").write_text(json.dumps(out,indent=2),encoding="utf8")
    print(len(windows),denom,flush=True)


if __name__=="__main__":
    main()
