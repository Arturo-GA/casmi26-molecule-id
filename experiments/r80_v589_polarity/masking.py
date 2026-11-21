"""Kaggle adapter. Spectral exclusions and catalogue exclusions have distinct scopes."""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from legacy_component import RetrievalMask as LegacyMask


@lru_cache(maxsize=1)
def identity_lookup(path):
    rows = pq.read_table(path, use_threads=False).to_pylist()
    return {r["normalized_smiles"]: (r["group_token"], r["metric_key"]) for r in rows}


class RetrievalMask(LegacyMask):
    def __init__(self, payload, section="train_only"):
        self.payload = Path(payload)
        raw = (self.payload / "mask.json").read_bytes()
        spec = json.loads(raw)[section]
        self.groups = set(spec["groups"])
        self.keys = set(spec["keys"])
        self.raw = set(spec["raw"])
        self.smiles_hashes = {hashlib.sha256(v.encode()).hexdigest() for v in spec["smiles"]}
        self.lookup = identity_lookup(self.payload / "reference_identity_lookup.parquet")
        self.report = dict(scope=section, mask_sha256=hashlib.sha256(raw).hexdigest(),
                           lookup_sha256=os.environ["R80_LOOKUP_SHA"])
        self.window_calls = []


@lru_cache(maxsize=2)
def mask(section):
    return RetrievalMask(os.environ["R68_PAYLOAD"], section)


def mask_reference_caches(scope):
    m = mask("spectra")
    m.mask_caches(scope)
    Path("r80_main_spectral.json").write_text(json.dumps(m.report), encoding="utf-8")


def mask_main_candidates(scope):
    m = mask("train_only")
    m.install_pool(scope)
    st = pq.read_table(Path("work/train_structs.parquet"), columns=["sid", "smiles"]).to_pandas()
    full = mask("spectra")
    excluded, groups, _ = full.blocked_smiles(st.smiles)
    assert groups == len(full.groups)
    assert not np.isin(scope["L"].sid, st.sid[excluded]).any()


def install_engine2_mask(namespace, library, pool, *, payload, audit_path):
    from engine2_mask import Engine2Mask
    from legacy_mask import compact_arrays

    class SplitMask(Engine2Mask):
        def _compact_library(self, source, compact):
            structural = self.identity_mask
            self.identity_mask = mask("spectra")
            try:
                return super()._compact_library(source, compact)
            finally:
                self.identity_mask = structural
                self.forbidden_pid.cache_clear()

    guard = SplitMask(namespace, library, pool, mask("train_only"), audit_path, compact_arrays)
    return guard.masked_library, guard
