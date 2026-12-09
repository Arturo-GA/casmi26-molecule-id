"""Normalize the Elix measured lichen library and audit frozen accession overlap."""

from collections import Counter
import numpy as np
import pandas as pd

from inventory import ADDUCTS, HERE, ROOT, digest, read, structure, write


def main():
    raw=HERE/'elixdb.json'
    records=read(raw)
    external=ROOT/'baseline/replay_reference_census/ext_meta.parquet'
    known=set(pd.read_parquet(external,columns=['source_id']).source_id)
    rows=[]
    stats=Counter()
    for record in records:
        info=record['metadata']
        accession=info['SPECTRUMID']
        stats['index_accession_overlap']+=accession in known
        adduct=info['ADDUCT']
        if adduct not in ADDUCTS or str(info.get('MSLEVEL'))!='2':
            stats['unsupported_ion_or_level']+=1
            continue
        raw_prec=info.get('PEPMASS_EXPERIMENTAL')
        if raw_prec is None:
            stats['missing_measured_precursor']+=1
            continue
        measured=float(raw_prec)
        neutral,key=structure(info.get('SMILES'))
        if key is None or not np.isfinite(measured) or abs(neutral+ADDUCTS[adduct]-measured)>measured*1e-5:
            stats['rejected_structure_or_mass']+=1
            continue
        mz,intensity=zip(*record['peaks'])
        rows.append(dict(TITLE=accession,SOURCE='ELIXDB',SMILES=info['SMILES'],ADDUCT=adduct,PRECURSOR_MZ=measured,
                         metric_key=key,track='lichen_elixdb',NUM_PEAKS=len(mz),mz=list(mz),intensity=list(intensity)))
    destination=HERE/'extra_spectra.parquet'
    pd.DataFrame(rows).to_parquet(destination,index=False)
    write(HERE/'extra_receipt.json',dict(source_url='https://library.gnps2.org/api/libraries/ELIXDB-LICHEN-DATABASE/json',
          doi='https://doi.org/10.1038/s41597-025-04488-w',attribution='Bracegirdle et al., Australian National Herbarium Elix collection',
          licensing='CC BY 4.0 primary article and public GNPS library distribution',sha256=digest(destination),
          raw_sha256=digest(raw),mounted_gnps_metadata_sha256=digest(external),source_rows=len(records),
          usable_measured_rows=len(rows),unique_connectivities=len({r['metric_key'] for r in rows}),stats=stats))
    print(len(records),len(rows),stats,flush=True)


if __name__=='__main__':
    main()
