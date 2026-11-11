"""Global retrieval exclusion only; generated proposals are not vetoed."""
from functools import lru_cache
from collections.abc import Mapping
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

class IdentityGuardedIndex(Mapping):
    """Keep original pids; check identity on every direct dictionary lookup."""
    def __init__(self, original, pool, forbidden):
        self.original,self.pool,self.forbidden=original,pool,forbidden
    def __getitem__(self,key):
        pid=self.original[key]
        if self.forbidden(str(self.pool.smiles[pid]),str(self.pool.key[pid])):
            raise KeyError(key)
        return pid
    def __iter__(self):
        for key in self.original:
            try:self[key]
            except KeyError:continue
            yield key
    def __len__(self):
        return sum(1 for _ in self)

class RetrievalMask:
    def __init__(self, payload):
        self.payload = Path(payload)
        spec = json.loads((self.payload/'reference_mask.json').read_text())
        assert spec['query_count']==40 and spec['withdrawn_count']==24
        assert spec['allow_legitimate_generated_targets'] is True
        assert spec['query_to_identity_mapping_included'] is False
        self.groups = set(spec['blocked_group_tokens'])
        self.keys = set(spec['forbidden_metric_keys'])
        self.raw = set(spec['forbidden_raw_keys'])
        self.smiles_hashes = set(spec['forbidden_smiles_sha256'])
        table = pq.read_table(self.payload/'reference_identity_lookup.parquet',use_threads=False)
        self.lookup = {r['normalized_smiles']:(r['group_token'],r['metric_key']) for r in table.to_pylist()}
        self.report = dict(protocol='R67B_GENERATION_RECOVERY_MASK_V1',scope='ENGINE1_ONLY',
                           all_full_baseline_channels_run=False,query_mapping_loaded=False,
                           mask_sha256=hashlib.sha256((self.payload/'reference_mask.json').read_bytes()).hexdigest(),
                           lookup_sha256=hashlib.sha256((self.payload/'reference_identity_lookup.parquet').read_bytes()).hexdigest())
        self.window_calls=[]
        self.seed_checks=[]
        self.candidate_checks=[]

    @lru_cache(maxsize=200000)
    def forbidden(self, smiles, raw_key=''):
        if raw_key in self.raw or raw_key in self.keys:
            return True
        if hashlib.sha256(smiles.encode()).hexdigest() in self.smiles_hashes:
            return True
        known=self.lookup.get(smiles)
        if known is not None:
            return known[0] in self.groups or known[1] in self.keys
        from metric_key import metric_key
        key=metric_key(smiles)
        assert key,'Unidentifiable recovered structure; refusing silent acceptance'
        return key in self.keys or key in self.raw

    def blocked_smiles(self, values):
        values=list(map(str,values))
        mask=np.asarray([self.forbidden(s) for s in values],bool)
        groups={self.lookup[s][0] for s,b in zip(values,mask) if b and s in self.lookup and self.lookup[s][0] in self.groups}
        return mask,len(groups),sum(s not in self.lookup for s in set(values))

    def mask_caches(self, scope):
        # Preserve the audited CSR compactor byte-for-byte, overriding only the
        # mask provider and report sink. It operates on fresh writable caches.
        import legacy_mask
        legacy_mask.blocked_smiles=self.blocked_smiles
        legacy_mask.expected_count=lambda:len(self.groups)
        def record(channel, data):
            self.report['reference_caches']=data
            self.report['main_library']=dict(data['main'],status='PASS')
            self.report['external_library']=dict(data['external'],status='PASS')
            print('R67B_MASK',channel,json.dumps(data),flush=True)
        legacy_mask.record=record
        legacy_mask.mask_main_caches(scope)

    def install_pool(self, scope):
        P,L=scope['P'],scope['L']
        original=P.window
        def filtered_window(target, ppm):
            pids=original(target,ppm)
            keep=np.asarray([not self.forbidden(str(P.smiles[i]),str(P.key[i])) for i in pids],bool)
            admitted=pids[keep]
            assert not any(self.forbidden(str(P.smiles[i]),str(P.key[i])) for i in admitted)
            self.window_calls.append(dict(rows_before=len(pids),removed=int((~keep).sum()),rows_after=len(admitted),remaining_forbidden=0))
            return admitted
        P.window=filtered_window
        # Unused in the audited route, but close alias bypasses in direct lookups.
        P.key2pid=IdentityGuardedIndex(P.key2pid,P,self.forbidden)
        st=pq.read_table(Path('work')/'train_structs.parquet',columns=['sid','smiles'],use_threads=False)
        self.sid_smiles={int(r['sid']):str(r['smiles']) for r in st.to_pylist()}
        self.blocked_sids={sid for sid,s in self.sid_smiles.items() if self.forbidden(s)}
        assert not set(map(int,L.sid)) & self.blocked_sids
        self.report['loaded_library']=dict(rows_after=len(L.sid),remaining_forbidden=0)

    def audit_run(self,E,C,query_id,arm):
        analogs=E._last_an or []
        generated=E._last_gen or []
        sids=[int(a[0]) for a in analogs]+[int(g['parent']) for g in generated]
        assert not set(sids)&self.blocked_sids
        assert not any(self.forbidden(self.sid_smiles[s]) for s in sids)
        pids=np.asarray(C.pid)
        assert not any(self.forbidden(str(C.smiles[i]),str(C.key[i])) for i in np.flatnonzero(pids>=0))
        self.seed_checks.append(dict(query_id=str(query_id),arm=arm,analog_count=len(analogs),generated_count=len(generated),remaining_forbidden=0))
        self.candidate_checks.append(dict(query_id=str(query_id),arm=arm,rows_after=int((pids>=0).sum()),remaining_forbidden=0))

    def save(self,path):
        self.report['main_pool']=dict(status='PASS',windows=self.window_calls,candidate_checks=self.candidate_checks,remaining_forbidden=0)
        self.report['analog_seeds']=dict(status='PASS',checks=self.seed_checks,remaining_forbidden=0)
        self.report['status']='PASS_ENGINE1_ONLY'
        Path(path).write_text(json.dumps(self.report,indent=2))
