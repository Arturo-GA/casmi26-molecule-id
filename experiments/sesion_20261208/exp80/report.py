"""Seal all decisions and then score the paired, complete native lists."""

import json
from pathlib import Path
from statistics import mean

from cohort import first
from rank_panel import common, guards, unique_top

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def finish(c,cohort_hash,errors):
    def write(path, data):
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf8')
        tmp.replace(path)

    basefile=ROOT/"exp64/blind.json"
    assert first.sha(basefile)==c["base"]
    baseline=first.read(basefile)
    locked=guards()
    selections={}
    for panel,group in c["cohort"].items():
        for mid,r in group.items():
            base=baseline[panel][mid]["actual"]["frnet_ice_tail"]
            tops,available={},{}
            for model in ("iceberg","glacier"):
                p=HERE/("ranks_"+model)/((r["formula"]+"_"+r["sign"]) if r else "_none")
                p=p.with_suffix(".json")
                record=first.read(p) if p.exists() else None
                if record: assert record["cohort"]==cohort_hash
                available[model]=bool(record and record["available"])
                tops[model]=record["rows"][mid] if record else {"real":{},"donor":{}}
            arms={}
            for origin in ("real","donor"):
                ice,glacier=[tops[m][origin] for m in ("iceberg","glacier")]
                for method,ratings in (("ice",[ice]),("glacier",[glacier]),("consensus",[ice,glacier])):
                    additions=common.select(base,*ratings)
                    leaders=[unique_top(t) for t in ratings]
                    pick=leaders[0] if len(set(leaders))==1 and mid not in locked and leaders[0] in base[1:5] else None
                    arms[origin+"_"+method]=dict(head=pick,tail=additions)
            selections[mid]=dict(panel=panel,base=base,available=available,arms=arms)
    decision_file=HERE/"decisions.json"
    write(decision_file,dict(cohort=cohort_hash,rows=selections,errors=errors))
    rows=[]
    for panel in c["cohort"]:
        for lab in first.read(ROOT/first.PANELS[panel]/"labels.json"):
            mid=lab["molecule_id"]
            if mid not in selections:
                continue
            s=selections[mid]
            base=s["base"]
            key=lab["truth_metric_key"]
            def rank(items):
                return 1+items.index(key) if key in items else 0
            arms={}
            for a,choices in s["arms"].items():
                k,tail=choices["head"],choices["tail"]
                arms[a]=dict(head=rank([k]+[v for v in base if v!=k]) if k else rank(base),
                             tail=rank(base[:25-len(tail)]+tail),head_changed=bool(k),tail_changed=bool(tail))
            rows.append(dict(mid=mid,name=lab["name"],panel=panel,base=rank(base),available=s["available"],arms=arms))
    assert len(rows)==len(selections)
    def stats(group):
        if not group: return dict(n=0)
        out=dict(n=len(group),base_misses=sum(r["base"]==0 for r in group),
                 base_ranks_2_to_5=sum(2<=r["base"]<=5 for r in group),arms={})
        for name in group[0]["arms"]:
            metrics={}
            for policy in ("head","tail"):
                pairs=[(r["base"],r["arms"][name][policy]) for r in group]
                metrics[policy]=dict(changed=sum(r["arms"][name][policy+"_changed"] for r in group),
                    first_gain=sum(a!=1 and b==1 for a,b in pairs),first_loss=sum(a==1 and b!=1 for a,b in pairs),
                    rescued=sum(a==0 and b>0 for a,b in pairs),lost=sum(a>0 and b==0 for a,b in pairs),
                    delta_mrr=mean((1/b if b else 0)-(1/a if a else 0) for a,b in pairs))
            out["arms"][name]=metrics
        return out
    result=dict(all=stats(rows),both_covered=stats([r for r in rows if all(r["available"].values())]),
                by_source={p:stats([r for r in rows if r["panel"]==p]) for p in c["cohort"]},errors=errors,
                predictions_sha=first.sha(decision_file),rows=rows)
    write(HERE/"results.json",result)
    lines = [
        "# Rescates y primeros puestos de ICEBERG y GLACIER",
        "",
        f"Se evaluaron {len(rows)} moléculas. Ambos atlas cubrieron {result['both_covered']['n']}. "
        "Las consultas sin evidencia suficiente conservaron la lista de Exp64.",
        "",
        "| Panel | Moléculas | Omitidas por la base | Rescates reales | Aciertos perdidos | Rescates donante | Primeros ganados / perdidos | Primeros ganados / perdidos con donante |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for panel, summary in [("Total", result["all"]), *result["by_source"].items()]:
        real = summary["arms"]["real_consensus"]
        donor = summary["arms"]["donor_consensus"]
        lines.append(f"| {panel} | {summary['n']} | {summary['base_misses']} | "
                     f"{real['tail']['rescued']} | {real['tail']['lost']} | {donor['tail']['rescued']} | "
                     f"{real['head']['first_gain']} / {real['head']['first_loss']} | "
                     f"{donor['head']['first_gain']} / {donor['head']['first_loss']} |")
    for label, predicate in [
        ("Identidades recuperadas por el consenso", lambda r: not r["base"] and r["arms"]["real_consensus"]["tail"]),
        ("Aciertos desplazados por el consenso", lambda r: r["base"] and not r["arms"]["real_consensus"]["tail"]),
    ]:
        names = [r["name"] for r in rows if predicate(r)]
        lines.extend(["", f"**{label}**", "", ", ".join(names) if names else "Ninguna identidad."])
    lines.extend(["", "Cada atlas por separado, los cambios de MRR y las incidencias de descarga "
                  "se conservan en los [resultados desglosados](results.json). "
                  "Las [decisiones por consulta](decisions.json) se guardaron antes de leer las etiquetas.", ""])
    tmp = HERE/"RESULTADOS.md.tmp"
    tmp.write_text("\n".join(lines), encoding="utf8")
    tmp.replace(HERE/"RESULTADOS.md")
    print("Final",result["all"]["n"],"both covered",result["both_covered"]["n"],result["all"]["arms"]["real_consensus"],flush=True)
