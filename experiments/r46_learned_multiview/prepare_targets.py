"""Remove canonical-identity aliases from fit negatives without changing frozen views."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def main():
    assert not (HERE/'inputs/fit_negatives_alias_filtered.npy').exists()
    v=loadz(HERE/'inputs/fit_views.npz');original=v['negatives'];ids=v['identity_indices']
    meta=pd.read_parquet(R32/'data/training_identities.parquet',columns=['identity_group','formula'])
    valid=original>=0;safe=np.maximum(original,0);groups=meta.identity_group.to_numpy();formula=meta.formula.to_numpy()
    alias=(groups[safe]==groups[ids,None])&valid
    assert np.all((formula[safe]==formula[ids,None])|~valid)
    clean=original.copy();clean[alias]=-1
    np.save(HERE/'inputs/fit_negatives_alias_filtered.npy',clean)
    rows,columns=np.where(alias)
    save(HERE/'checks/negative_alias_audit.json',dict(utc=utc(),original_valid=int(valid.sum()),removed_alias_pairs=int(alias.sum()),
        affected_queries=int(alias.any(1).sum()),remaining_valid=int((clean>=0).sum()),rows=rows.tolist(),slots=columns.tolist(),
        original_views_unchanged=True,training_started=False,why='Canonical identity_group aliases cannot be negatives for chemical identity ranking.',
        source_sha256=sha(HERE/'inputs/fit_views.npz'),filtered_sha256=sha(HERE/'inputs/fit_negatives_alias_filtered.npy')))

if __name__=='__main__':main()
