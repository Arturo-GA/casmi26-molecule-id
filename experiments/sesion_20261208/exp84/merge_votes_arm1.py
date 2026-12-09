"""Exp64 arm 1: FRNet protected head + Exp19 tail. ICEBERG+ISDB head proposals are ignored."""

import json
import os
from pathlib import Path

from packed_overlay import apply_packed


def apply_with_votes(base,queries,bank,valid,attempted,runtime,isdb,choices,status,isdb_ranked,frnet):
    native = dict(base.itertuples(index=False,name=None))
    for mid,smiles in frnet.items():
        entries = native[mid].split(';')
        if smiles not in entries or runtime['canonical'](smiles)==runtime['canonical'](entries[0]):
            raise ValueError('An FRNet vote is not a promotion of a native candidate')

    audit = dict(native_frnet_votes=len(frnet),consistent_heads=0,conflicting_heads=0,ice_fallback_heads=0,
                 ice_heads_ignored=0)

    def promote(current,ice,groups):
        k = runtime['canonical']
        shared = ice.keys()&frnet.keys()
        audit['consistent_heads'] = sum(k(ice[mid])==k(frnet[mid]) for mid in shared)
        audit['conflicting_heads'] = sum(k(ice[mid])!=k(frnet[mid]) for mid in shared)
        audit['ice_heads_ignored'] = sum(k(ice[mid])!=k(native[mid].split(';')[0]) for mid in ice.keys()-frnet.keys())
        return runtime['promote'](current,dict(frnet),groups)

    result, stats = apply_packed(base,queries,bank,valid,attempted,dict(runtime,promote=promote),
                                 isdb,choices,status,isdb_ranked)
    return result,stats | audit


def apply_with_private_votes(base,queries,bank,valid,attempted,runtime,isdb,choices,status,isdb_ranked):
    path = Path(os.environ['CASMI_EXP64_FRNET_VOTES'])
    data = json.loads(path.read_bytes())
    if data['native_rows'] != len(base):
        raise ValueError('FRNet vote and compact ranking scopes disagree')
    return apply_with_votes(base,queries,bank,valid,attempted,runtime,isdb,choices,status,isdb_ranked,data['votes'])
