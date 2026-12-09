"""Measure usable profiles by energy and score a labeled 40 eV sensitivity."""

import gzip
import json
from collections import Counter

import numpy as np

from evaluate import HERE,ROOT,ENERGIES,binned,order,official_rank,read,save,digest,scans,scorer


def main():
    stamp=read(HERE/'profiles_freeze.json')
    source=HERE/'fixture_freeze.json'
    path=HERE/'profiles.json.gz'
    assert digest(path)==stamp['profiles'] and digest(source)==stamp['fixture']
    profiles=json.loads(gzip.decompress(path.read_bytes()))
    spec=read(source)
    data=scans(ROOT/'exp03/panel/blind/casmi_blind_panel.parquet')
    counts={mode:{e:Counter() for e in ENERGIES} for mode in spec['modes']}
    packets=[]
    for query in spec['queries']:
        mid=query['molecule_id']
        row,donor=data.loc[mid],data.loc[query['donor_id']]
        precursor=float(row.precursor_mz)
        real=binned(row.ms2_mzs,row.ms2_normalized_intensities,precursor)
        donated=binned(np.asarray(donor.ms2_mzs)+precursor-donor.precursor_mz,
                       donor.ms2_normalized_intensities,precursor)
        scores={'real':[],'donor':[]}
        native=[c['smiles'] for c in query['candidates']]
        for c in query['candidates']:
            for mode in spec['modes']:
                for energy in ENERGIES:
                    item=profiles[f'{c["token"]}_{mode}_{energy}']
                    vector=binned(item['mz'],item['intensity'],precursor)
                    n=int(np.count_nonzero(vector)) if vector is not None else 0
                    counts[mode][energy].update(total=1,one=n>=1,three=n>=3)
                    if energy==40 and mode=='negative':
                        for arm,reference in [('real',real),('donor',donated)]:
                            scores[arm].append(float(np.dot(vector,reference)) if reference is not None and vector is not None else None)
        packets.append(dict(mid=mid,native=native,orders={arm:order(native,values) for arm,values in scores.items()},
                            usable=all(x is not None for x in scores['real'])))
    output=HERE/'energy_blind.json'
    save(output,dict(predictions=digest(path),counts=counts,rows=packets))
    labels={r['molecule_id']:r['smiles'] for r in read(ROOT/'exp03/panel/labels.json')}
    official=scorer()['score']
    outcomes=[]
    for item in packets:
        ranks={arm:official_rank(official,item['mid'],labels[item['mid']],smiles)
               for arm,smiles in dict(item['orders'],native=item['native']).items()}
        outcomes.append(dict(molecule_id=item['mid'],usable=item['usable'],ranks=ranks))
    summary={arm:dict(top1=sum(r['ranks'][arm]==1 for r in outcomes),
                      mrr=sum(1/r['ranks'][arm] for r in outcomes if r['ranks'][arm])/len(outcomes))
             for arm in ('native','real','donor')}
    save(HERE/'energy_results.json',dict(sealed=digest(output),summary=summary,counts=counts,
                                       complete=sum(r['usable'] for r in outcomes),results=outcomes))
    print('40 eV sensitivity',summary,'complete',sum(r['usable'] for r in outcomes),flush=True)


if __name__=='__main__':
    main()
