"""Resolve the published isolate-linked Pristimera extract observations."""

from concurrent.futures import ThreadPoolExecutor
import pandas as pd

from inventory import HERE, public, save


ISOLATES = {'pristimerin':'JFACETXYABVHFD','zeylasteral':'HFOZJSCLBUTFCX'}
PROTON = 1.007276466621
NEUTRAL = {'pristimerin':464.292659768, 'zeylasteral':494.266838936}
ADDUCTS = {'[M+H]+':PROTON,'[M-H]-':-PROTON,'[M+Na]+':22.989220701}
RESOLVER = 'https://metabolomics-usi.gnps2.org/json/'


def main():
    source = HERE/'files/enpkg_data_with_threshold.tsv.gz'
    table = pd.read_csv(source,sep='\t')
    plant = table[table.wikidata_species_id.eq('Q11075650')]
    base = dict(taxon='Q11075650', features=len(plant), archive='MSV000087728', indexes={})
    workloads = []
    for name,key in ISOLATES.items():
        rows = plant[plant.inchikey.eq(key)]
        base['indexes'][name] = list(rows[['feature_id','adduct','confidence_score']].to_dict('records'))
        for entry in base['indexes'][name]:
            usi = entry['feature_id'].removeprefix('lcms_feature_')
            tag = 'pristimera_'+usi.split(':')[2].split('_')[1]+'_'+usi.split(':')[2].split('_')[-1].split('.')[0]+'_'+usi.split(':')[-1]
            workloads.append((tag,RESOLVER,{'usi':usi}))
            entry['tag'] = tag
    with ThreadPoolExecutor(max_workers=2) as pool:
        resolved = dict(pool.map(lambda item: public(*item),workloads))
    base['resolve'] = resolved
    for name in base['indexes']:
        for entry in base['indexes'][name]:
            rec = resolved[entry['tag']]
            if rec.get('file'):
                import json
                spectrum = json.loads((HERE/rec['file']).read_bytes())
                measured = spectrum.get('precursor_mz') if isinstance(spectrum,dict) else None
                if measured is not None:
                    expected = NEUTRAL[name] + ADDUCTS[entry['adduct']]
                    entry.update(precursor=float(measured), peaks=len(spectrum.get('peaks',[])),
                                 ppm=(float(measured)/expected-1)*1e6)
    save('pristimera_extract_trace.json',base)
    print(base,flush=True)


if __name__ == '__main__':
    main()
