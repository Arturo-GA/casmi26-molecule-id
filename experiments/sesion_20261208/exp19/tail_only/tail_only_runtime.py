"""Select exact full-window ICEBERG work after the ISDB vote and promote the agreement."""

import argparse
from collections import Counter
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np
import pandas as pd
from rdkit import rdBase

from metric_key import metric_key
from run import WEIGHTS, merge_profiles
from sim_core import Catalogue, consensus, make_queries, rank_catalogue

HERE = Path(__file__).resolve().parent
FIELDS = ["molecule_id", "smiles", "mode", "score"]
QUERY_FIELDS = ["molecule_id", "spectrum_id", "precursor_mz", "adduct", "ms2_mzs", "ms2_normalized_intensities"]
BATCH_SIZE = 1750
canonical = lru_cache(maxsize=None)(metric_key)


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")


def metadata(ice):
    def array(stem):
        return np.load(ice / f"par_{stem}.npy", mmap_mode="r", allow_pickle=False)
    return Catalogue(array("mass"), json.loads((ice / "par_smiles.json").read_bytes()), array("off"), None, None)


def lotus(index, mode):
    folder = index / f"lotus_{mode}"

    def array(stem):
        return np.load(folder / f"{stem}.npy", mmap_mode="r", allow_pickle=False)

    smiles = pd.read_parquet(folder / "identities.parquet", columns=["smiles"]).smiles.to_list()
    return Catalogue(array("mass"), smiles, array("offset"), array("mz"), array("weight"))


def prepared_queries(frame, repo):
    raw = frame[QUERY_FIELDS].to_dict("records")
    for row in raw:
        row["inchikey14"] = row.pop("molecule_id")
        row["normalized_smiles"] = None
    return make_queries(raw, repo)[0]


def base_keys(base, with_tail):
    result = {}
    for mid, value in base.itertuples(index=False):
        smiles = value.split(";") if with_tail else [value.partition(";")[0]]
        result[mid] = [canonical(s.strip()) for s in smiles]
    return result


def select(queries, isdb, parent, original, tail_keys):
    choices, status = {}, {}
    for mid, (mass, views) in queries.items():
        isdb_key = isdb.get(mid, {}).get("metric_key")
        head = isdb_key is not None and isdb_key != original[mid][0]
        new_tail = tail_keys.get(mid, set()).difference(original[mid])
        if "pos" not in views or not np.isfinite(mass):
            status[mid] = "no_positive_view"
        elif not head and not new_tail:
            status[mid] = "no_unique_isdb_leader" if isdb_key is None else "already_first"
        else:
            rows = parent.window(mass)
            rows = rows[parent.offset[rows + 1] > parent.offset[rows]]
            identities = {canonical(parent.smiles[row]) for row in rows}
            if None in identities:
                status[mid] = "unreadable_metric_identity"
            elif (head and isdb_key in identities) or new_tail.intersection(identities):
                choices[mid] = rows.tolist()
            else:
                status[mid] = "no_eligible_isdb_identity_in_ice_window"
    return choices, status


def simulations(smiles, package, work, site, expiry):
    for name, expected in WEIGHTS.items():
        if digest(package / "ckpt" / name) != expected:
            raise ValueError(f"Unexpected ICEBERG weights in {name}")
    data = dict.fromkeys(smiles)
    attempted = set()
    receipts = []
    for start in range(0, len(smiles), BATCH_SIZE):
        left = expiry - monotonic() - 60
        if left <= 20:
            receipts.append(dict(start=start, error="InsufficientRemainingBudget"))
            break
        lot = smiles[start:start + BATCH_SIZE]
        source = work / f"batch_{start}.json"
        destination = work / f"profiles_{start}.json"
        write_json(source, lot)
        try:
            subprocess.run([sys.executable, "-B", str(HERE / "simulate.py"), str(package), str(source),
                            str(destination), site, "cuda:0", str(left - 20)],
                           timeout=max(1, left), check=True)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
            receipts.append(dict(start=start, structures=len(lot), complete=0, error=type(error).__name__))
            break
        partial = json.loads(destination.read_bytes())
        if set(partial) != set(lot):
            raise ValueError(f"Inference output differs from batch {start}")
        data.update(partial)
        attempted.update(partial)
        receipts.append(dict(start=start, structures=len(lot), complete=sum(v is not None for v in partial.values()),
                             input_sha256=digest(source), output_sha256=digest(destination)))
    return data, attempted, receipts


def priority_order(parent, choices):
    """Keep each query's new structures contiguous, starting with the smallest windows."""
    order = {}
    for mid in sorted(choices, key=lambda key: (len(choices[key]), key)):
        order.update(dict.fromkeys(sorted({parent.smiles[row] for row in choices[mid]})))
    return list(order)


def vote(queries, isdb, parent, choices, status, profiles, isdb_ranked=None):
    if not any(profiles.get(parent.smiles[row]) is not None for rows in choices.values() for row in rows):
        status.update({mid: "incomplete_fresh_profiles" for mid in choices})
        return {}, {}, Counter()
    try:
        fresh, failed = build_fresh_catalogue(parent, {"runtime": choices}, profiles)
    except ValueError as error:
        if str(error) != "No usable fresh profiles":
            raise
        status.update({mid: "incomplete_fresh_profiles" for mid in choices})
        return {}, {}, Counter({"no_usable_profiles": sum(map(len, choices.values()))})
    complete = {mid: queries[mid] for mid, rows in choices.items() if all(row not in failed for row in rows)}
    scores = rank_source(complete, {"pos": fresh})
    if scores.groupby("molecule_id").size().to_dict() != {mid: len(choices[mid]) for mid in complete}:
        raise ValueError("A selected window was truncated by runtime inference")
    ranked = by_identity(scores)
    fresh_leads = leaders(ranked)
    heads = {}
    for mid in choices:
        if mid not in complete:
            status[mid] = "incomplete_fresh_profiles"
        elif mid not in fresh_leads:
            status[mid] = "no_unique_fresh_leader"
        elif mid not in isdb or fresh_leads[mid]["metric_key"] != isdb[mid]["metric_key"]:
            status[mid] = "leader_disagreement"
        else:
            status[mid] = "agreement"
            heads[mid] = isdb[mid]["smiles"]
    tails = {}
    if isdb_ranked is not None:
        shared = consensus(isdb_ranked, ranked)
        shared["key"] = shared.smiles.map(canonical)
        for mid, rows in shared.sort_values(["rank", "key"]).groupby("molecule_id"):
            tails[mid] = [list(zip(group.key, group.smiles, strict=True)) for _, group in rows.groupby("rank")]
    return heads, tails, Counter(failed.values())


def promote(base, proposals, tail_groups, no_head=False):
    if no_head:
        proposals = {}
    final = base.copy()
    changes = {}
    for i, (mid, raw) in enumerate(base.itertuples(index=False)):
        if mid not in proposals and mid not in tail_groups:
            continue
        guesses = [smiles.strip() for smiles in raw.split(";") if smiles.strip()]
        identities = [canonical(smiles) for smiles in guesses]
        proposal = proposals.get(mid)
        target = canonical(proposal) if proposal else None
        head = guesses
        head_key = None
        if target is not None and identities[0] != target:
            keep = [smiles for smiles, key in zip(guesses, identities, strict=True) if key != target]
            selected = guesses[identities.index(target)] if target in identities else proposal
            head = [selected, *keep][:25]
            head_key = target
        present = {canonical(smiles) for smiles in head}
        appended = {}
        for group in tail_groups.get(mid, ()):
            new = {key: smiles for key, smiles in group if key not in present and key not in appended}
            if len(new) > 3 - len(appended):
                break
            appended.update(new)
        if head_key is not None or appended:
            final.at[i, "smiles"] = ";".join(head[:25-len(appended)] + list(appended.values()))
            changes[mid] = dict(head=head_key, tail=list(appended))
    return final, changes


def choose(queries, base, parent, index, with_tail=False):
    pos_queries = {mid: query for mid, query in queries.items() if "pos" in query[1]}
    isdb_ranked = by_identity(rank_source(pos_queries, {mode: lotus(index, mode) for mode in ("pos", "neg")}))
    isdb = leaders(isdb_ranked)
    tail_keys = {}
    if with_tail:
        top = isdb_ranked[isdb_ranked.score.gt(0) & isdb_ranked.rank_high.le(5)]
        tail_keys = {mid: set(rows.metric_key) for mid, rows in top.groupby("molecule_id")}
    decisions, status = select(queries, isdb, parent, base_keys(base, with_tail), tail_keys)
    return isdb, decisions, status, isdb_ranked if with_tail else None


def run(args):
    started = monotonic()
    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Unexpected RDKit metric build")
    scans = pd.read_parquet(args.query, columns=QUERY_FIELDS)
    base = pd.read_csv(args.base, dtype=str, keep_default_na=False)
    if (not scans.spectrum_id.is_unique or not base.molecule_id.is_unique or list(base) != ["molecule_id", "smiles"]
            or set(base.molecule_id) != set(scans.molecule_id)
            or not base.smiles.str.split(";").str.len().between(1, 25).all()):
        raise ValueError("Unexpected query or base schema")
    queries = prepared_queries(scans, args.repo)
    parent = metadata(args.ice_structure_data)
    isdb, decisions, status, isdb_ranked = choose(queries, base, parent, args.lotus, args.tail)
    smiles = priority_order(parent, decisions)
    print(f"[exp19] {len(decisions)} complete candidate windows selected, {len(smiles)} unique structures", flush=True)
    profiles, attempted, batches = simulations(smiles, args.ice_package, args.output, args.site, started + args.budget)
    proposals, tails, failures = vote(queries, isdb, parent, decisions, status, profiles, isdb_ranked)
    after, changes = promote(base, proposals, tails, args.no_head)
    output = args.output / "submission.csv"
    output.write_bytes(after.to_csv(index=False, lineterminator="\n").encode() if changes else args.base.read_bytes())
    out_votes = args.output / "promotions.json"
    write_json(out_votes, changes)
    write_json(args.output / "receipt.json", dict(query_sha256=digest(args.query), base_sha256=digest(args.base),
               output_sha256=digest(output), promotions_sha256=digest(out_votes), queries=len(queries),
               selected_queries=len(decisions), selected_smiles=len(smiles), simulated=sum(v is not None for v in profiles.values()),
               structures_not_completed_by_batch=len(smiles) - len(attempted),
               windows_with_unattempted_profiles=sum(any(parent.smiles[row] not in attempted for row in rows)
                                                      for rows in decisions.values()),
               windows_abstained_incomplete=sum(v == "incomplete_fresh_profiles" for v in status.values()),
               changed=len(changes), with_tail=args.tail, no_head=args.no_head,
               head_proposals_ignored=len(proposals) if args.no_head else 0, heads_changed=sum(v["head"] is not None for v in changes.values()),
               tail_changed=sum(bool(v["tail"]) for v in changes.values()),
               status_counts=dict(Counter(status.values())), failed_rows=dict(failures),
               elapsed_seconds=round(monotonic() - started, 2), batches=batches))



def build_fresh_catalogue(meta, selection, profiles):
    used = sorted({row for panel in selection.values() for rows in panel.values() for row in rows})
    kept, offsets, masses, weights, failed = [], [0], [], [], {}
    for row in used:
        smiles = meta.smiles[row]
        triplet = profiles[smiles]
        if triplet is None:
            failed[row] = "missing_ce_triplet"
            continue
        if len(triplet) != 3 or any(
            len(mz) != len(it) or not len(mz) or not np.isfinite(mz).all() or not np.isfinite(it).all()
            or np.any(np.asarray(it) < 0) for mz, it in triplet
        ):
            failed[row] = "invalid_raw_profile"
            continue
        mz, weight = merge_profiles(triplet, float(meta.mass[row]))
        if not len(mz) or not np.isfinite(weight).all():
            failed[row] = "empty_or_invalid_merged_profile"
            continue
        if canonical(smiles) is None:
            failed[row] = "unreadable_metric_identity"
            continue
        kept.append(row)
        masses.append(mz)
        weights.append(weight)
        offsets.append(offsets[-1] + len(mz))
    if not kept:
        raise ValueError("No usable fresh profiles")
    cat = Catalogue(meta.mass[kept], [meta.smiles[i] for i in kept], np.asarray(offsets, dtype=np.int64),
                    np.concatenate(masses), np.concatenate(weights))
    return cat, failed

def rank_source(queries, cats):
    rows = []
    rank_catalogue(queries, cats, rows.append)
    return pd.DataFrame(rows, columns=FIELDS)

def by_identity(raw):
    # Same aggregation as the historical global ISDB before deduplicating metric keys.
    scores = raw.groupby(["molecule_id", "smiles", "mode"], as_index=False).score.max()
    scores = scores.groupby(["molecule_id", "smiles"], as_index=False).score.mean()
    scores["metric_key"] = scores.smiles.map(canonical)
    scores = scores.dropna(subset=["metric_key"]).sort_values(["score", "smiles"], ascending=[False, True], kind="stable")
    scores = scores.drop_duplicates(["molecule_id", "metric_key"]).copy()
    scores["rank_low"] = scores.groupby("molecule_id").score.rank(method="min", ascending=False).astype(int)
    scores["rank_high"] = scores.groupby("molecule_id").score.rank(method="max", ascending=False).astype(int)
    return scores.sort_values(["molecule_id", "rank_low", "metric_key"], kind="stable")

def leaders(scores):
    return scores[scores.rank_high.eq(1) & scores.score.gt(0)].set_index("molecule_id").to_dict("index")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("query", "base", "lotus", "ice-structure-data", "ice-package", "repo", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--site", required=True)
    parser.add_argument("--budget", type=float, required=True)
    parser.add_argument("--tail", action="store_true")
    parser.add_argument("--no-head", action="store_true",
                        help="ignore head proposals; only tail additions may change a list")
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    run(arguments)
