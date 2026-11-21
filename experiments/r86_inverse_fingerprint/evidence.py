"""Generate candidate identities and replacement proposals from anonymous spectra."""
from collections import defaultdict

import joblib
import numpy as np
import pandas as pd
import torch
from torch.nn.functional import normalize

from shared import CACHE85, EXP, R85, RESULTS, WORK, read, save, sha
from catalog_trial import candidate_sets
from compare import ADDUCT_MASS
from controls_compare import endpoints
from experiment import choose, predictions
from features import condition_pair, fingerprint, spectrum_vector
from conditions import energy_values, setting
from measurements import features_for
from policy import apply_action
from protected import model
from shortlists import normalized_readouts, projected, queries, short
from train import FingerprintNet


@torch.inference_mode()
def inverse_vectors(scans, structures):
    path = WORK / "fingerprint.pt"
    assert sha(path) == read(RESULTS / "training.json")["model"]
    weights = torch.load(path, weights_only=True, map_location="cuda")
    network = FingerprintNet(len(weights["names"])).cuda().eval()
    network.load_state_dict(weights["model"])
    prior = weights["prior"]
    scale = (prior*(1.-prior)).clamp_min(.015).sqrt()
    names = {s:i for i,s in enumerate(weights["names"])}
    spectra, codes, owners = [], [], []
    for q, rows in scans.items():
        for row in rows:
            ev = energy_values(row["collision_energy_ev"], row["collision_energy_orig"], row["collision_energy_orig_units"])
            code = names.get(setting(row["adduct"], ev))
            if code is None or row["instrument_type"] != "timsTOF":
                continue
            if not bool(row["adduct"].endswith("-")) == (row["ionization_mode"] == "negative"):
                continue
            v = spectrum_vector(row["precursor_mz"], row["ms2_mzs"], row["ms2_normalized_intensities"])
            if v is not None:
                spectra.append(v)
                codes.append(code)
                owners.append((q, code))
    groups = defaultdict(list)
    if spectra:
        x = torch.as_tensor(np.stack(spectra), device="cuda")
        c = torch.tensor(codes, device="cuda")
        p = torch.cat([network(a, b).sigmoid() for a,b in zip(x.split(512), c.split(512))]).cpu().numpy()
        for i, name in enumerate(owners):
            groups[name].append(i)
    per_query = defaultdict(list)
    for (q, _), ix in groups.items():
        per_query[q].append(p[ix].mean(axis=0))
    query_vectors = {}
    for q, views in per_query.items():
        avg = torch.as_tensor(np.mean(views, axis=0), device="cuda")
        query_vectors[q] = normalize((avg-prior)/scale, dim=0)
    encoded = torch.empty((len(structures), len(prior)), device="cuda")
    for a in range(0, len(structures), 512):
        bits = np.stack([fingerprint(s) for s in structures[a:a+512]])
        mat = torch.as_tensor(bits, device="cuda", dtype=torch.float32)
        encoded[a:a+len(mat)] = normalize((mat-prior)/scale, dim=1)
    return encoded, query_vectors, {q:len(g) for q,g in per_query.items()}


def mass_donors(cohort, masses, paired, usable):
    """Swap adjacent measured masses, using a cycle for the last three if necessary."""
    bins = defaultdict(list)
    for q in cohort:
        if q in usable:
            bins[q in paired].append(q)
    out = {}
    for members in bins.values():
        ranked = sorted(members, key=lambda q:(masses[q], q))
        if len(ranked) < 2:
            continue
        if len(ranked) % 2:
            a, b, c = ranked[-3:]
            out.update({a:b, b:c, c:a})
            ranked = ranked[:-3]
        for a, b in zip(ranked[::2], ranked[1::2]):
            out[a], out[b] = b, a
    assert all(q != d for q,d in out.items()) and len(set(out.values())) == len(out)
    return out


def standard(scores):
    scores = np.asarray(scores, dtype=np.float64)
    return (scores-scores.mean()) / max(float(scores.std()), 1.e-7)


def mix(inverse, anchors):
    if inverse is None:
        return None
    if anchors is None:
        return standard(inverse)
    return .65*standard(inverse) + .35*standard(anchors)


def propose(base, scores):
    if scores is None or len(scores) <= 25:
        return None
    outside = np.array([i for i in range(25, len(scores)) if i not in base], dtype=int)
    allowed = [j for j in range(10, len(base)) if base[j] < 25]
    if not len(outside) or not allowed:
        return None
    scores = np.asarray(scores)
    if not np.isfinite(scores).all():
        return None
    best = int(outside[np.argmax(scores[outside])])
    victim = min(allowed, key=lambda j:(scores[base[j]], -j))
    others = outside[outside != best]
    second = float(max(scores[others])) if len(others) else -np.inf
    unique = scores[best]-second > 1.e-7
    return dict(new=best, slot=int(victim), confidence=float(scores[best]-max(max(scores[base]), second)),
                supported=bool(unique and scores[best]-scores[base[victim]] >= .3))


def baseline(scans, lists):
    cfg = read(R85 / "model_lock.json")
    assert sha(CACHE85 / "confidence.joblib") == cfg["model"]
    nets = joblib.load(CACHE85 / "confidence.joblib")
    proposals = {q:r for q,r in lists.items() if r["eligible"]}
    f = features_for(proposals, scans) if proposals else pd.DataFrame()
    p = predictions(nets, f)
    output = {}
    for q, row in lists.items():
        original = list(range(row["n"]))
        action = choose("full", row, p.get(q), cfg["parameters"]["full"])
        output[q] = apply_action(original, row["proposal"], action)
    return output


def build_evidence():
    panel = read(RESULTS / "panel.json")
    training = read(RESULTS / "training.json")
    assert panel["protocol"] == training["protocol"] == sha(EXP/"PROTOCOL.txt")
    assert sha(WORK/"fresh_queries.parquet") == panel["queries"]
    refs = read(R85/"references.json")
    assert sha(CACHE85/"reference_queries.parquet") == refs["reference_queries"]
    split = pd.read_csv(CACHE85/"reference_truth.csv", usecols=["query","split"])
    cal_ids = set(split.loc[split.split.eq("cal"), "query"])
    cal = {q:v for q,v in queries(CACHE85/"reference_queries.parquet").items() if q in cal_ids}
    fresh = queries(WORK/"fresh_queries.parquet")
    assert len(cal) == 695 and not set(cal).intersection(fresh) and len(fresh) == panel["scaffolds"]
    scans = {**cal, **fresh}
    pairs = {q:p for q,v in scans.items() if (p:=condition_pair(v)) is not None}
    masses = {q:(pairs[q][0]-ADDUCT_MASS["[M+H]+"] if q in pairs else
                 float(np.median([r["precursor_mz"]-ADDUCT_MASS[r["adduct"]] for r in rows]))) for q,rows in scans.items()}
    candidates, identify = candidate_sets(masses)
    structures = sorted({s for g in candidates.values() for s in g})
    index = {s:i for i,s in enumerate(structures)}
    print("catálogo", len(scans), "consultas", len(structures), "estructuras únicas", flush=True)
    factors, inverse, conditions = inverse_vectors(scans, structures)
    anchors, _ = model()
    latent = normalized_readouts(structures, anchors)
    observations = {q:endpoints(scans[q]) for q in pairs}
    donors = {**mass_donors(cal, masses, pairs, inverse), **mass_donors(fresh, masses, pairs, inverse)}
    lists, fused, two, swap, keys = {}, {}, {}, {}, {}
    for q, items in candidates.items():
        ids = [index[s] for s in items]
        keys[q] = [identify(s) for s in items]
        if q in observations and items:
            mat = projected(latent, ids, anchors, observations[q])
            lists[q] = short(items, keys[q], mat, masses[q])
            two[q] = mat.mean(axis=1)
        else:
            lists[q] = dict(smiles=items[:25], keys=keys[q][:25], n=min(25, len(items)), eligible=False, proposal=None)
            two[q] = None
        if not items or q not in inverse:
            fused[q] = swap[q] = None
            continue
        local = factors[ids]
        fused[q] = mix((local @ inverse[q]).cpu().numpy(), two[q])
        d = donors.get(q)
        if d:
            foreign = projected(latent, ids, anchors, observations[d]).mean(1) if d in observations else None
            swap[q] = mix((local @ inverse[d]).cpu().numpy(), foreign)
        else:
            swap[q] = None
    base = baseline(scans, lists)
    paths = {}
    for label, cohort in (("cal",cal), ("fresh",fresh)):
        output = {}
        for q in cohort:
            b = base[q]
            row = dict(keys=keys[q], base=b, paired=q in pairs, conditions=conditions.get(q,0),
                       donor=donors.get(q), donor_delta_da=abs(masses[q]-masses[donors[q]]) if q in donors else None)
            row["inverse"] = propose(b, fused[q])
            row["two"] = propose(b, standard(two[q]) if two[q] is not None else None)
            row["swap"] = propose(b, swap[q])
            output[q] = row
        path = WORK / (label+"_evidence.json")
        save(path, output)
        paths[label] = sha(path)
    save(RESULTS/"evidence_lock.json", dict(**paths, training=training["model"], panel=panel["queries"],
         protocol=panel["protocol"], generator=sha(EXP/"evidence.py"), baseline=sha(R85/"model_lock.json")))
    print("Propuestas guardadas", paths, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(2)
    build_evidence()
