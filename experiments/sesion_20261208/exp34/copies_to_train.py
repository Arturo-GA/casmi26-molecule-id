"""Check prospective source spectra for measured copies in prior frozen stores."""

from collections import Counter
import sys

import pandas as pd

from inventory import HERE, REPO, ROOT, digest, query_panels, read, windows, write

sys.path.insert(0,str(ROOT/'exp29'))
from copy_audit import REF, audit, vector


def main():
    source=pd.concat([pd.read_parquet(HERE/name) for name in ('source_spectra.parquet','extra_spectra.parquet')],ignore_index=True)
    exact,_,_=windows(source,query_panels())
    tracking=dict(zip(source.TITLE,source.track,strict=True))
    queries=sorted((r.PRECURSOR_MZ,r.metric_key,r.TITLE,*vector(r.mz,r.intensity))
                   for r in source[exact].itertuples(index=False))
    targets={
        'train':(REPO/'data/train.parquet',('precursor_mz','ms2_mzs','ms2_normalized_intensities','inchikey')),
        'massbank':(REF/'spectra.parquet',('precursor_mz','mzs','intensities','spectrum_id')),
        'delta':(REF/'external_reference_spectra/external_delta.parquet',
                 ('precursor_mz','ms2_mzs','ms2_normalized_intensities','record_id')),
    }
    results={}
    for label,(file,columns) in targets.items():
        result=audit(file,columns,queries)
        affected={row['spectrum_id'] for row in result['matches']}
        result['distinct_source_spectra_affected']=len(affected)
        result['affected_by_source']=dict(Counter(tracking[title] for title in affected))
        results[label]=result
        print(label,len(affected),result['affected_by_source'],flush=True)
    write(HERE/'copies_to_prior.json',dict(source_spectra=len(queries),gnps_full_peaks_in_scope=False,
          tests=results,threshold_source='exp18/mfsa_panel/audit_profiles.py',
          blind_freeze_sha256=digest(HERE/'blind_freeze.json')))


if __name__=='__main__':
    main()
