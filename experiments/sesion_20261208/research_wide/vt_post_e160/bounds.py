"""Evaluate exact VT membership and bound MRR without imputing missing model scores."""

import argparse
from functools import cache
import json
from pathlib import Path

from rdkit import Chem

from replay import HERE, ROOT, PANELS, CELLS, by_formula, formula, metric_key, load_json, sha256, write_frozen


@cache
def key(s):
    return metric_key(s)


@cache
def heavy(s):
    m = Chem.MolFromSmiles(s)
    return tuple(sorted(a.GetAtomicNum() for a in m.GetAtoms() if a.GetAtomicNum() > 1)) if m is not None else None


def exact_positions(candidates, label):
    truth, composition = label["truth_metric_key"], heavy(label["smiles"])
    return [i for i,s in enumerate(candidates,1) if heavy(s) == composition and key(s) == truth]


def rr(rank):
    return 1.0 / rank if rank else 0.0


def slots(candidates, exact, order_known):
    if not exact:
        return [0]
    if order_known or exact[0] == 1:
        return exact[:1]
    groups = by_formula(candidates)
    possible = []
    for i in exact:
        group = groups[formula(candidates[i-1])]
        possible.extend(group if len(group) > 2 else [i])
    return sorted(set(possible))


def swap_slots(candidates, possible, order_known, guard):
    if not possible[0] or guard or len(candidates) < 2 or candidates[0] in {"C", "CC", "CCC", ""}:
        return possible
    lead, groups = candidates[0], by_formula(candidates)
    same_formula = [(i,s) for i,s in enumerate(candidates[1:],2) if formula(s) and formula(s) == formula(lead)
                    and s not in {"C", "CC", "CCC", ""}]
    if not same_formula:
        return possible
    prospective = set(possible)
    if possible == [1]:
        return [1,2]
    for i in possible:
        for j, _ in same_formula:
            opts = [j] if order_known or len(groups[formula(lead)]) <= 2 else groups[formula(lead)]
            for k in opts:
                prospective.add(1 if i == k else i + int(i < k))
    return sorted(prospective)


def caps(rows, limit):
    floor = sum(rr(max(r["pre_c2"])) for r in rows)
    ceiling = sum(rr(min(r["pre_c2"])) for r in rows)
    possible_down = [rr(max(r["post_c2"])) - rr(max(r["pre_c2"])) for r in rows]
    possible_up = [rr(min(r["post_c2"])) - rr(min(r["pre_c2"])) for r in rows]
    return ((floor + sum(sorted(possible_down)[:limit])) / len(rows),
            (ceiling + sum(sorted(possible_up,reverse=True)[:limit])) / len(rows))


def score(panel):
    blind = HERE / f"{panel}_blind.json"
    data = load_json(blind)
    for p,digest in data["hashes"].items():
        assert sha256(ROOT / p) == digest
    paneldir, folder, n = PANELS[panel]
    labels = {row["molecule_id"]:row for row in load_json(paneldir / "labels.json")}
    nbase = data["native_final"]
    nstrat = data["native_after_strat"]
    base, strat = ({mid:rr(next(iter(exact_positions(c,labels[mid])),0)) for mid,c in original.items()}
                   for original in (nbase,nstrat))
    weak = set(data["weak"])
    cap = load_json(folder / "c2a_real_audit.json")["cap"]
    summary, detail = {}, {}
    for arm, afc in data["after_fc_an2"].items():
        if arm == "native":
            continue
        audit_rows = []
        for mid, fc in afc.items():
            original = data["after_agree"]["native"][mid]
            alt = data["after_agree"][arm][mid]
            unaffected = alt == original
            order_known = mid in weak or unaffected
            q = alt if mid in weak else nstrat[mid] if unaffected else fc
            strict = alt if mid in weak else fc
            label = labels[mid]
            exact = exact_positions(q,label)
            pre = slots(q,exact,order_known)
            pre_wide = slots(strict,exact_positions(strict,label),mid in weak)
            guard = data["highest_library_scores"].get(mid,0) >= .825
            post = swap_slots(q,pre,order_known,guard)
            post_wide = swap_slots(strict,pre_wide,mid in weak,guard)
            audit_rows.append(dict(molecule_id=mid, name=label["name"], affected=not unaffected,
                weak=mid in weak, base_final_rr=base[mid], base_pre_c2_rr=strat[mid],
                pre_c2=pre, post_c2=post, pre_c2_all_unknown=pre_wide, post_c2_all_unknown=post_wide))
        lo,hi = caps(audit_rows,cap)
        wide = caps([{"pre_c2":r["pre_c2_all_unknown"],"post_c2":r["post_c2_all_unknown"]} for r in audit_rows],cap)
        pre_lo,pre_hi = caps(audit_rows,0)
        base_mean, strat_mean = sum(base.values())/n, sum(strat.values())/n
        rescued = [r["name"] for r in audit_rows if not r["base_final_rr"] and r["post_c2"][0]]
        lost = [r["name"] for r in audit_rows if r["base_final_rr"] and not r["post_c2"][0]]
        summary[arm] = dict(n=n, changed_e160_inputs=sum(r["affected"] for r in audit_rows),
            exact_top25_after_c2=sum(bool(r["post_c2"][0]) for r in audit_rows), rescued=rescued, lost=lost,
            exact_ranks_strat_conditioned=sum(len(r["pre_c2"])==1 for r in audit_rows), base_pre_c2_mrr=strat_mean,
            base_final_mrr=base_mean, pre_c2_mrr_bound_conditioned=[pre_lo,pre_hi],
            pre_c2_delta_bound_conditioned=[pre_lo-strat_mean,pre_hi-strat_mean],
            final_delta_bound_conditioned=[lo-base_mean,hi-base_mean], final_delta_bound_global=[wide[0]-base_mean,wide[1]-base_mean])
        detail[arm] = audit_rows
    result = dict(prediction_sha256=sha256(blind), summary=summary, ranks=detail)
    write_frozen(HERE / f"{panel}_bounds.json",result)
    print(panel,json.dumps(summary),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel",choices=PANELS)
    score(p.parse_args().panel)
