"""Inspect external spectra from the already evaluated MFSA cases."""

import gzip
import json

import pandas as pd

from inventory import public, save
from transfer import HERE, ROOT, cohort
from score import align, choose_scan, peaks


def main():
    rank = json.loads(gzip.decompress((HERE/'sealed.json.gz').read_bytes()))['mfsa']
    adduct = '[M+H]+'
    source = HERE/'files/enpkg_data_with_threshold.tsv.gz'
    catalog = pd.read_csv(source,sep='\t')
    labels = cohort.read(ROOT/'exp29/labels.json')
    spectra = pd.read_parquet(ROOT/'exp29/blind/casmi_blind_panel.parquet').set_index('spectrum_id',drop=False)
    filtered = [r for r in labels if r['name'].casefold() in {'pimelea factor p2','yuanhuajine'}]
    assert len(filtered)==2
    output = {}
    for label in filtered:
        mid, name = label['molecule_id'],label['name']
        query = rank[mid]['case']
        related = catalog[catalog.inchikey.isin({label['query_raw_key'],label['truth_metric_key']}) &
                          catalog.confidence_score.ge(.5)&catalog.adduct.eq(adduct)]
        targets = []
        real,other = [choose_scan(spectra, q) for q in (query,query['donor'])]
        qpeaks,dpeaks = [peaks(r.ms2_mzs,r.ms2_normalized_intensities,r.precursor_mz) for r in (real,other)]
        for index,row in enumerate(related.itertuples(),1):
            accession = row.feature_id.removeprefix('lcms_feature_')
            tag = f'exploratory_{mid}_{index}'
            _,trace = public(tag,'https://metabolomics-usi.gnps2.org/json/',{'usi':accession})
            trace.update(usi=accession,species=row.wikidata_species_id,confidence=row.confidence_score)
            if trace.get('file'):
                r = cohort.read(HERE/trace['file'])
                mz = float(r['precursor_mz'])
                candidates = list(zip(*r['peaks'],strict=True))
                profile = peaks(*candidates,mz)
                trace.update(real=align(profile,qpeaks),donor=align(profile,dpeaks),peaks=len(r['peaks']),
                             precursor=mz,ppm_rel_query=(mz/query['precursor']-1)*1e6)
            targets.append(trace)
        output[name] = targets
    save('observed_controls.json',output)
    print(output,flush=True)


if __name__ == '__main__':
    main()
