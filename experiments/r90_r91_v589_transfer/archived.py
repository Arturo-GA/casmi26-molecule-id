"""Recreate the allowed catalogue, leaving the frozen archived baseline untouched."""
import ast
import base64
import hashlib
import os
import shutil
import sys
import zlib

import pandas as pd

from public_scorer import EXP, R74, ROOT, WORK, read, sha

UPLOAD = EXP/"r69_fresh_mass_confirmation/consumers/upload"
R78 = EXP/"r78_v589_fresh_confirmation"
LOOKUP_SHA = "226de34b0f85317a3c40bcd73ad5167f72af24775f717d23a44d02e157c1cdf9"
R78_MASK_SHA = "91a88b55aadc2bf2d7d9942c71bbd93db31287864930d3bdf6603297f9dd5cbc"


def recover_r78():
    import json
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest

    spec = read(R78/"launch_receipt.json")
    req = ApiGetKernelRequest()
    req.user_name, req.kernel_slug = spec["ref"].split("/")
    api = KaggleApi()
    api.authenticate()
    with api.build_kaggle_client() as client:
        src = client.kernels.kernels_api_client.get_kernel(req).blob.source
    body = src.encode() if isinstance(src, str) else src
    assert hashlib.sha256(body).hexdigest() == spec["kernel_sha256"]
    first = ast.parse(body).body[0]
    assert isinstance(first, ast.Assign) and first.targets[0].id == "PACK"
    data = json.loads(zlib.decompress(base64.b64decode(ast.literal_eval(first.value))))["data"]
    assert hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",",":")).encode()).hexdigest() == spec["inputs_commitment"]
    (WORK/"r78_queries.parquet").write_bytes(base64.b64decode(data["query"]))
    (WORK/"r78_mask.json").write_bytes(json.dumps(data["mask"], sort_keys=True).encode())


def archive_inputs(panel):
    assert sha(UPLOAD/"reference_identity_lookup.parquet") == LOOKUP_SHA
    if panel == "r74":
        query = R74/"run/input/mass-spectra/test.parquet"
        assert sha(query) == read(R74/"slice/r74_extract.json")["query_sha"]
        ranking = R74/"run/submission.csv"
        assert sha(ranking) == read(R74/"run/control_lock.json")["sha256"]
        assert sha(UPLOAD/"reference_mask.json") == "bd5467c3ab30c116e243c9d808b1de93bb55d578898489ba2f12eb0e2b7b06cf"
        mask_dir = UPLOAD
    else:
        query = WORK/"r78_queries.parquet"
        if not query.exists() or not (WORK/"r78_mask.json").exists():
            recover_r78()
        assert sha(query) == read(R78/"launch_receipt.json")["query_sha256"]
        assert sha(WORK/"r78_mask.json") == R78_MASK_SHA
        ranking = R78/"R78_LISTAS_ANTES_DE_EXTLIB.csv"
        commit = read(R78/"R78_KAGGLE_PREDICCIONES.json")
        assert not commit["labels_used"] and sha(ranking) == commit["pre_ext_sha"] and commit["extlib"]["hits"] == 0
        mask_dir = WORK/"r78_mask"
        mask_dir.mkdir(exist_ok=True)
        shutil.copyfile(WORK/"r78_mask.json", mask_dir/"reference_mask.json")
        target = mask_dir/"reference_identity_lookup.parquet"
        if not target.exists():
            os.link(UPLOAD/target.name, target)
        assert sha(target) == LOOKUP_SHA
    frame = pd.read_csv(ranking, dtype=str, keep_default_na=False)
    assert len(frame) == frame.molecule_id.nunique() == frame.smiles.nunique() == 40
    base = {q:[s.strip() for s in seq.split(";") if s.strip()] for q,seq in frame.itertuples(index=False, name=None)}
    return query, ranking, mask_dir, base


def allowed_catalogue(masses, mask_dir):
    from features import fingerprint
    sys.path.append(str(UPLOAD))
    sys.path.append(str(EXP/"r79_v589_candidate_audit"))
    from audit import identities, load_pool, mass_window
    from component_mask import RetrievalMask

    guard = RetrievalMask(mask_dir)
    _, key_of = identities()
    data = load_pool()
    data = data[((data.src.to_numpy() & 2) != 0) | data.pubchem_cid.gt(0)]
    pools, exclusions = {}, {}
    for q,mass in masses.items():
        window = mass_window(data, mass).sort_values(["pop","pid"], ascending=[False,True])
        entries, seen, denied = [], set(), 0
        for row in window[["smiles","key"]].itertuples(index=False):
            if guard.forbidden(row.smiles, row.key):
                denied += 1
                continue
            key = key_of(row.smiles)
            if key and key not in seen and fingerprint(row.smiles) is not None:
                assert key not in guard.keys and key not in guard.raw
                entries.append((row.smiles,key))
                seen.add(key)
            if len(entries) == 256:
                break
        pools[q], exclusions[q] = entries, denied
    return pools, exclusions
