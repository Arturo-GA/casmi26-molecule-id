"""Freeze the R86 reference, common competitors and measured spectra before fitting any decision threshold."""
import numpy as np
import pandas as pd
import torch
from torch.nn.functional import normalize

from inputs import CACHE85, HERE, R85, R86, RESULTS, WORK, WORK86, peak_tokens, read, save, sha
from common import R80_CACHE
from catalog_trial import candidate_sets
from confirmation import views
from conditions import energy_values, setting
from evidence import baseline, inverse_vectors, mass_donors, mix, propose, standard
from features import fingerprint, spectrum_vector
from protected import model
from run import admitted, materialize
from shortlists import normalized_readouts, projected, queries, short


def observed_features(scans, names):
    code = {s:i for i,s in enumerate(names)}
    owner,condition,spectrum,peaks = [],[],[],[]
    for q, rows in scans.items():
        for r in rows:
            ev = energy_values(r["collision_energy_ev"],r["collision_energy_orig"],r["collision_energy_orig_units"])
            c = code.get(setting(r["adduct"],ev))
            if c is None or r["instrument_type"]!="timsTOF" or r["adduct"].endswith("-")!=(r["ionization_mode"]=="negative"):
                continue
            v = spectrum_vector(r["precursor_mz"],r["ms2_mzs"],r["ms2_normalized_intensities"])
            if v is not None:
                owner.append(q)
                condition.append(c)
                spectrum.append(v)
                peaks.append(peak_tokens(r["precursor_mz"],r["ms2_mzs"],r["ms2_normalized_intensities"]))
    return dict(owner=np.asarray(owner),condition=np.asarray(condition,dtype=np.int64),spec=np.stack(spectrum),peaks=np.stack(peaks))


@torch.inference_mode()
def structure_inputs(structures, prior):
    packed = np.empty((len(structures),256),np.uint8)
    scale = (prior*(1.-prior)).clamp_min(.015).sqrt()
    encoded = torch.empty((len(structures),len(prior)),device="cuda")
    for a in range(0,len(structures),512):
        batch = np.stack([fingerprint(s) for s in structures[a:a+512]])
        packed[a:a+len(batch)] = np.packbits(batch,axis=1)
        bits = torch.as_tensor(batch,device="cuda",dtype=torch.float32)
        encoded[a:a+len(bits)] = normalize((bits-prior)/scale,dim=1)
    np.save(WORK/"fingerprints.npy",packed,allow_pickle=False)
    return encoded


def prepare():
    r86 = read(R86/"results/training.json")
    assert sha(WORK86/"fingerprint.pt")==r86["model"]
    previous = read(R86/"results/evidence_lock.json")
    assert sha(WORK86/"cal_evidence.json")==previous["cal"]
    reserve_lock = read(R86/"results/confirmation_lock.json")
    assert sha(WORK86/"r80_spectral_bank.json")==reserve_lock["bank"]
    hold_manifest = read(RESULTS/"panel.json")
    assert sha(WORK/"hold_queries.parquet")==hold_manifest["queries"]
    refs = read(R85/"references.json")
    assert sha(CACHE85/"reference_queries.parquet")==refs["reference_queries"]
    split = pd.read_csv(CACHE85/"reference_truth.csv",usecols=["query","split"])
    cal_ids = set(split.loc[split.split.eq("cal"),"query"])
    cal = {q:v for q,v in queries(CACHE85/"reference_queries.parquet").items() if q in cal_ids}
    hold = queries(WORK/"hold_queries.parquet")
    reserve = queries(R80_CACHE/"queries.parquet")
    assert len(cal)==695 and len(hold)==hold_manifest["scaffolds"] and len(reserve)==500
    anonymous = {**cal,**hold}
    all_scans = {**anonymous,**reserve}
    assert len(all_scans)==len(cal)+len(hold)+len(reserve)
    energies,masses = views(anonymous)
    groups,key = candidate_sets(masses)
    saved = read(WORK86/"r80_spectral_bank.json")
    structures = sorted({s for items in groups.values() for s in items} | {s for row in saved.values() for s,_,_ in row["pool"]})
    index = {s:i for i,s in enumerate(structures)}
    print("Catálogo ciego",len(structures),"estructuras",flush=True)
    frozen = torch.load(WORK86/"fingerprint.pt",map_location="cuda",weights_only=True)
    encoded = structure_inputs(structures,frozen["prior"])
    obs = observed_features(all_scans,frozen["names"])
    np.savez(WORK/"observed.npz",**obs)
    _,inv,conditions = inverse_vectors(anonymous,[])
    donors = {**mass_donors(cal,masses,energies,inv), **mass_donors(hold,masses,energies,inv)}
    anchors,_ = model()
    usable = sorted({s for q,items in groups.items() if q in energies for s in items})
    old_index = {s:i for i,s in enumerate(usable)}
    factors = normalized_readouts(usable,anchors)
    rows,lists = {},{}
    for q,items in groups.items():
        ids = [index[s] for s in items]
        keys = [key(s) for s in items]
        two = foreign = reverse = None
        if items and q in energies:
            ix = [old_index[s] for s in items]
            arr = projected(factors,ix,anchors,energies[q])
            lists[q] = short(items,keys,arr,masses[q])
            two = arr.mean(1)
            if q in donors:
                foreign = projected(factors,ix,anchors,energies[donors[q]]).mean(1)
        else:
            lists[q] = dict(smiles=items[:25],keys=keys[:25],n=min(25,len(items)),eligible=False,proposal=None)
        if q in inv and items:
            reverse = (encoded[ids] @ inv[q]).cpu().numpy()
        rows[q] = dict(ids=ids,keys=keys,two=two.tolist() if two is not None else None,
                       swaptwo=foreign.tolist() if foreign is not None else None,inv=reverse,donor=donors.get(q),
                       cohort="cal" if q in cal else "hold",conditions=conditions.get(q,0))
    base85 = baseline(anonymous,lists)
    historical = read(WORK86/"cal_evidence.json")
    original_params = read(R86/"results/calibration.json")
    for q,r in rows.items():
        base = base85[q]
        two = standard(r["two"]) if r["two"] else None
        old_two = admitted(propose(base,two),original_params["two"]["chosen"]["threshold"])
        hybrid = mix(r.pop("inv"),r["two"])
        a = admitted(propose(base,hybrid),original_params["inverse"]["chosen"]["threshold"])
        base86 = materialize(dict(base=base,keys=r["keys"]),a)
        if q in cal:
            h = historical[q]
            assert base==h["base"] and r["keys"]==h["keys"]
            assert a==admitted(h["inverse"],original_params["inverse"]["chosen"]["threshold"])
            assert old_two==admitted(h["two"],original_params["two"]["chosen"]["threshold"])
        r.update(base=base86,base85=base)
        nxt = propose(base86,two)
        r["two_next"] = nxt
        r["union"] = nxt if old_two and nxt and nxt["supported"] and old_two[1]==nxt["new"] and old_two[1] not in base86 else None
    for q,row in saved.items():
        p = row["pool"]
        vals = [raw[1] for s,k,raw in p]
        rows[q] = dict(cohort="reserve",keys=[k for s,k,raw in p],ids=[index[s] for s,k,raw in p],
                       two=vals if vals and vals[0] is not None else None)
    out = WORK/"benchmark.json"
    save(out,rows)
    save(RESULTS/"bank_lock.json",dict(bank=sha(out),fingerprints=sha(WORK/"fingerprints.npy"),
         observed=sha(WORK/"observed.npz"),protocol=sha(HERE/"PROTOCOL.txt"),generator=sha(HERE/"bank.py"),
         unique_catalogue=len(structures),cal_reproduced=len(cal),hold=len(hold),reserve=len(reserve),
         original_params=sha(R86/"results/calibration.json"),r80=reserve_lock["bank"],hold_queries=hold_manifest["queries"]))
    print("Listas R86 reproducidas",len(cal),"calibración",len(hold),"prueba",flush=True)


if __name__=="__main__":
    torch.set_float32_matmul_precision("highest")
    prepare()
