"""Freeze conservative VT counterfactuals through exact CPU FC, AN2, and STRAT."""

import argparse
import ast
import base64
from collections import Counter, defaultdict
from functools import cache
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory
import time
import types
import zlib

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "research_wide"), str(ROOT / "exp01/competition_candidate/runtime")]
from coverage_trace import PANELS, load_json, sha256
from metric_key import metric_key
from vt_overlay_replay import eligible_queries, fill_at_end, get_lists, merge_source


CELLS = ROOT / "baseline/kaggle_v1/source_decoded"
POP = HERE / "pubchemlite_annotations.parquet"
POOL = ROOT / "research_wide/catalogue_inputs/casmi26-v2-pool/pool_meta.parquet"
CHEM = ROOT / "baseline/fpnet_assets/casmi26-v4b-models/code/casmi/chem.py"
GL_FUSE = HERE / "gl_fuse_candidate.py"
PRED = ("native", "skip_fill_keep_first", "fill_at_end_keep_first", "reduced_fill_keep_first")


def write_frozen(path, value):
    data = (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()
    if path.is_file() and path.read_bytes() != data:
        raise ValueError(f"Changed frozen result at {path}")
    if not path.is_file():
        path.write_bytes(data)


def literal_assignment(tree, name):
    return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))


def load_pieces(folder):
    inventory = load_json(folder / "v43_mounted_input_hashes.json")
    assets = [POOL, POP, CHEM, GL_FUSE] + [HERE / f"pool_{f}.npy" for f in ("lsid", "lpmid", "lotus_refs", "np", "src_mask")]
    for p in assets:
        basename = "gl_fuse.py" if p == GL_FUSE else p.name
        entry = [x for x in inventory if x["path"].endswith("/"+basename)]
        if p.name == "chem.py":
            entry = [x for x in entry if "/casmi26-v4b-models/code/casmi/" in x["path"]]
        if p == POP:
            entry = [x for x in entry if "/casmi26-pubchem-popularity-prior/" in x["path"]]
        assert entry and len({x["bytes"] for x in entry}) == 1
        row = entry[0]
        assert p.stat().st_size == row["bytes"]
        if row["full"]:
            assert sha256(p) == row["sha256"]
        else:
            from hashlib import sha256 as hash_bytes
            with p.open("rb") as f:
                start = f.read(4 * 1024 * 1024)
                f.seek(-4 * 1024 * 1024, os.SEEK_END)
                end = f.read()
            assert hash_bytes(start + end).hexdigest() == row["sha256_head_tail"]
    stage = ast.parse((CELLS / "cell_37.py").read_text(encoding="utf-8-sig"))
    e160 = zlib.decompress(base64.b64decode(literal_assignment(stage,"_E160_CELL35_Z"))).decode()
    selected = {"_FC_MASSES", "_W_SPEC_FC", "_FC_SCALE", "_fc_formula_mass", "_fc_evidence_order", "_fc_catalogue"}
    elements = [n for n in ast.parse(e160).body if (isinstance(n, ast.FunctionDef) and n.name in selected)
                or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in selected for t in n.targets))]
    env = dict(_ig_pd=pd, _ig_np=np, _ig_re=re, _ig_Path=Path, _ig_math=math, _ig_Counter=Counter)
    exec(compile(ast.Module(body=elements, type_ignores=[]), "frozen e160", "exec"), env)
    chem = {}
    exec(compile(CHEM.read_text(encoding="utf-8-sig"), str(CHEM), "exec"), chem)
    return env, chem, assets


def run_agreement(folder, current, rule, merge):
    source = CELLS / "cell_35.py"
    tree = ast.parse(source.read_text(encoding="utf-8-sig"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_vt_agree")
    constants = {k: literal_assignment(tree, k) for k in ("AGREE_W", "AGREE_DIRECT_TAU", "AGREE_MIN_PRED", "AGREE_TOWER")}
    env = dict(os=os, time=time, pd=pd, VT_RULE=rule, IS_RERUN=True, **constants)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), env)
    with TemporaryDirectory(dir=HERE) as tmp:
        dest = Path(tmp)
        for n in ("vt_lists.json", "analog_cands.json", "submission_before_vt.csv"):
            shutil.copyfile(folder / n, dest / n)
        pd.DataFrame([(m,";".join(c)) for m,c in current.items()], columns=["molecule_id", "smiles"]).to_csv(dest / "submission.csv", index=False)
        mod = types.ModuleType("vt_core")
        mod.merge = merge
        old = sys.modules.get("vt_core")
        sys.modules["vt_core"] = mod
        try:
            env["_vt_agree"](work=str(dest))
        finally:
            if old is None:
                del sys.modules["vt_core"]
            else:
                sys.modules["vt_core"] = old
            sys.path.remove(str(dest / "vt_channel"))
        return get_lists(dest / "submission.csv")


def prepare(folder, paneldir):
    native_merge, native, _ = merge_source()
    before = get_lists(folder / "submission_before_vt.csv")
    raw = load_json(folder / "vt_lists.json")
    eligible, _ = eligible_queries(paneldir,folder,before)
    skip = {**native, "fill": [], "pmin": 2}
    reduced = {**native, "fill": [native["fill"][0], 3], "pmin": 2}

    def at_end(tower, data, rule):
        return fill_at_end(tower, data, rule, native_merge)

    arms = {"native": (native,native_merge), "skip_fill_keep_first": (skip,native_merge),
            "fill_at_end_keep_first": (native,at_end), "reduced_fill_keep_first": (reduced,native_merge)}
    all_outputs = {}
    for arm, (rule, merge) in arms.items():
        placed = {mid: merge(c,raw[mid],rule) if mid in raw and mid in eligible else c for mid,c in before.items()}
        if arm == "native":
            assert placed == get_lists(folder / "submission_before_agree.csv"), "Native VT parity failed"
        after = run_agreement(folder, placed, rule, merge)
        if arm == "native":
            assert after == get_lists(folder / "submission_pre_overlay.csv") == get_lists(folder / "submission_pre_e160.csv"), "Native agreement parity failed"
        all_outputs[arm] = after
    return before, all_outputs, eligible


def an2(folder, ids):
    analog = load_json(folder / "analog_cands.json")
    eligible = []
    for mid in ids:
        a = analog.get(mid)
        if not a or float(a.get("direct",1.0)) >= .80 or not a.get("cands"):
            continue
        key, score = max(a["cands"].items(), key=lambda kv:kv[1])
        s = (a.get("smiles") or {}).get(key)
        if s and ";" not in s and float(score) >= -.5:
            eligible.append((float(score),mid,str(key),str(s)))
    eligible.sort(reverse=True)
    return {m:(k,s) for _,m,k,s in eligible[:int(round(.5 * len(eligible)))]}


@cache
def formula(s):
    mol = Chem.MolFromSmiles(s)
    return rdMolDescriptors.CalcMolFormula(mol) if mol is not None else ""


def fc_an2(rows, catalogue, neutral, order_fc, identify, chosen):
    result = {}
    for mid, top in rows.items():
        if len(top) < 2:
            result[mid] = top
            continue
        docs = [(formula(s), *catalogue.get(identify(s), (0,0,0,0,0))) for s in top]
        order = order_fc(docs, neutral.get(mid), None, lock_r1=False, is_virt=None, w_spec=0.0)
        ranked = [top[p] for p in order]
        if mid in chosen:
            k, analog = chosen[mid]
            k = identify(analog) or k
            keys = [identify(s) for s in ranked]
            if k not in keys[:2] and analog not in ranked[:2]:
                if k in keys:
                    analog = ranked.pop(keys.index(k))
                elif analog in ranked:
                    ranked.remove(analog)
                ranked = (ranked[:1] + [analog] + ranked[1:])[:25]
                assert len(ranked) == len(set(ranked))
        result[mid] = ranked
    return result


def weak_group(folder, scans, before):
    meta = pd.read_parquet(folder / "frozen_candidate_evidence.parquet", columns=["molecule_id", "library_max"])
    maxima = meta.groupby("molecule_id").library_max.max()
    pre = get_lists(folder / "submission_pre_apex_extlib.csv")
    pu = folder / "submission_pre_uniq.csv"
    uniq = get_lists(pu) if pu.is_file() else {}
    pos = scans.assign(pos=scans.ionization_mode.str.lower().str.startswith("pos")).groupby("molecule_id").pos.all()
    weak = {m for m,t in before.items() if not maxima.get(m,0)>=.825
            and pre.get(m,t)[0] == uniq.get(m,t)[0] and pos.get(m,False)}
    return weak, maxima.to_dict()


def by_formula(rows):
    groups = defaultdict(list)
    for i, s in enumerate(rows[1:], 2):
        groups[formula(s)].append(i)
    return groups


def check_snapshots(folder, before_six, overlay, weak):
    six = get_lists(folder / "submission_pre_strat.csv")
    for mid, expected in before_six.items():
        actual = six[mid]
        assert Counter(expected) == Counter(actual) and expected[:1] == actual[:1], (mid, expected, actual)
        assert all(formula(a) == formula(b) for a,b in zip(expected,actual,strict=True)), mid
        for idx in by_formula(expected).values():
            if len(idx) <= 2:
                assert all(expected[i-1] == actual[i-1] for i in idx), (mid, idx)
    restored = {mid:overlay[mid] if mid in weak else candidates for mid,candidates in six.items()}
    assert restored == get_lists(folder / "submission_pre_c2probe.csv"), "STRAT snapshot mismatch"
    observed = get_lists(folder / "replay_ranked.csv")
    recorded = {r["mid"]: (r["lead"],r["chal"]) for r in load_json(folder / "c2a_real_audit.json")["fired"]}
    after = {m: [recorded[m][1],c[0],*[s for s in c[1:] if s != recorded[m][1]]] if m in recorded else c
             for m,c in restored.items()}
    assert observed == after, "Native C2 snapshot mismatch"
    return observed, restored, six


def predict(panel):
    (paneldir, folder, n) = PANELS[panel]
    fc, chem, inputs = load_pieces(folder)
    blind = paneldir / "blind/casmi_blind_panel.parquet"
    receipt = load_json(folder / "replay_audit.json")
    assert sha256(blind) == receipt["query_sha"] and sha256(folder / "replay_ranked.csv") == receipt["final_sha"]
    scans = pd.read_parquet(blind, columns=["molecule_id", "adduct", "precursor_mz", "ionization_mode"])
    masses = scans.assign(neutral=chem["neutral_mass"](scans.precursor_mz,scans.adduct)).groupby("molecule_id").neutral.median().dropna().to_dict()

    @cache
    def identify(s):
        m = Chem.MolFromSmiles(s)
        return (chem["score_key"](s) or Chem.MolToInchiKey(m)[:14]) if m is not None else ""

    before, overlays, eligible = prepare(folder,paneldir)
    assert len(before) == n
    chosen = an2(folder,before)
    e160_audit = load_json(folder / "e160_0524_strat_k1_6p_h1n1_audit.json")
    assert e160_audit["an2"]["chosen"] == len(chosen) and e160_audit["status"] == "applied"
    wanted = {identify(s) for rows in overlays.values() for candidates in rows.values() for s in candidates} - {""}
    catalogue = fc["_fc_catalogue"](POOL,POP,wanted)
    ranked = {arm:fc_an2(rows,catalogue,masses,fc["_fc_evidence_order"],identify,chosen) for arm,rows in overlays.items()}
    weak, maxima = weak_group(folder,scans,before)
    observed, restored, six = check_snapshots(folder,ranked["native"],overlays["native"],weak)
    extra = [CELLS / f"cell_{i:02}.py" for i in (34,35,37,38,39,40)]
    file_names = ("replay_audit.json", "vt_lists.json", "analog_cands.json", "v43_mounted_input_hashes.json",
                  "submission_before_vt.csv", "submission_before_agree.csv", "submission_pre_overlay.csv",
                  "submission_pre_e160.csv", "submission_pre_strat.csv", "submission_pre_c2probe.csv",
                  "submission_pre_apex_extlib.csv", "e160_0524_strat_k1_6p_h1n1_audit.json",
                  "c2a_real_audit.json", "frozen_candidate_evidence.parquet", "replay_ranked.csv")
    paths = [*inputs, *extra, *(folder / f for f in file_names), blind]
    hashes = {str(p.relative_to(ROOT)):sha256(p) for p in paths}
    write_frozen(HERE / f"{panel}_blind.json", dict(n=n, eligible=sorted(eligible), weak=sorted(weak),
        highest_library_scores=maxima, after_agree=overlays, after_fc_an2=ranked, native_after_e160=six,
        native_after_strat=restored, native_final=observed, hashes=hashes))
    print(panel, "native-stage parity", n, "weak", len(weak), "eligible", len(eligible), "AN2", len(chosen), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=PANELS)
    a = p.parse_args()
    assert rdBase.rdkitVersion == "2026.03.3"
    predict(a.panel)
