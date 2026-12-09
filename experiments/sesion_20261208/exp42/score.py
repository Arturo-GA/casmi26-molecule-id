"""Score residual core fragments on the complete frozen Exp38 spectral-positive set."""

from collections import Counter
from itertools import chain
import json
from math import sqrt

import numpy as np

from index import ADDUCTS, EXP38, HERE, digest, input_snapshot
from census import ELECTRON, OH, PROTON, WATER, PANELS, donor_map, evidence, queries


def diagnostic_ions(precursor, acyl, adduct):
    neutral = acyl + OH
    products = (acyl-ELECTRON, neutral+PROTON) if adduct=='[M+H]+' else (neutral-PROTON,)
    return products + (precursor-neutral, precursor-neutral+WATER)


def filtered_peaks(mases, values, mask, limit):
    selected = {}
    for mz, value in zip(mases,values,strict=True):
        if mz < limit and all(abs(mz-x) > .02 for x in mask):
            key = round(mz,4)
            if key not in selected or selected[key][1] < value:
                selected[key] = (mz,value)
    return np.asarray(sorted(selected.values()),dtype=float).reshape(-1,2)


def align(reference, query):
    if len(reference)<4 or len(query)<4:
        return 0.,0.,0
    ri,qi = np.nonzero(np.abs(reference[:,None,0]-query[None,:,0]) <= .02)
    ranked = sorted(zip(ri,qi,strict=True),key=lambda pair: (-reference[pair[0],1]*query[pair[1],1],pair))
    seen_r,seen_q = set(),set()
    dot = 0.
    for r,q in ranked:
        if r in seen_r or q in seen_q:
            continue
        seen_r.add(r)
        seen_q.add(q)
        dot += sqrt(reference[r,1]*query[q,1])
    if not seen_q:
        return 0.,0.,0
    matched_intensity = float(query[list(seen_q),1].sum())
    return dot/sqrt(float(reference[:,1].sum())*matched_intensity), matched_intensity/float(query[:,1].sum()),len(seen_q)


def compare_view(view, reference, core_ion, acyls, congener):
    q_mask = tuple(chain((core_ion,),*(diagnostic_ions(view.precursor,a,view.adduct) for a in acyls)))
    r_mask = tuple(chain((core_ion,),*(diagnostic_ions(reference['precursor'],a,view.adduct) for a in acyls)))
    q_limit = min(view.precursor-.05,core_ion-.05) if congener else view.precursor-.05
    r_limit = min(reference['precursor']-.05,core_ion-.05) if congener else reference['precursor']-.05
    left = filtered_peaks(reference['mz'],reference['intensity'],r_mask,r_limit)
    right = filtered_peaks(view.mz,view.intensity,q_mask,q_limit)
    cosine, coverage, n = align(left,right)
    if n < 4 or cosine < .65 or coverage < .15:
        return None
    return round(cosine,6),n,round(coverage,6),view.id,reference['id']


def load_library(filename, receipt, protocol):
    stamp = json.loads((HERE/receipt).read_bytes())
    path = HERE/filename
    assert stamp['library_sha'] == digest(path)
    assert stamp['protocol'] == digest(HERE/protocol)
    assert stamp['exp38_freeze'] == digest(EXP38/'freeze.json')
    return json.loads(path.read_bytes())


def available_references(mode, libraries, core_index, adduct, acyl_mass):
    genin,congeners = libraries
    key = genin['cores'][str(core_index)]['key']
    if mode=='genin':
        for reference in genin['library'].get(key,{}).get(adduct,()):
            yield key,(acyl_mass,),reference
    else:
        for identity in congeners['by_core'].get(str(core_index),()):
            if abs(identity['acyl_mass']-acyl_mass)<.02:
                continue
            for reference in congeners['references'][identity['key']].get(adduct,()):
                yield identity['key'],(acyl_mass,identity['acyl_mass']),reference


def score_path(mode, libraries, core_index, path_acyl, scans, donors, core_mass):
    best = None
    donor_best = None
    supported = set()
    has_reference = False
    acyl_mass = path_acyl['mass']
    compound_mass = core_mass + acyl_mass
    capped_mass = libraries[0]['cores'][str(core_index)]['mass']
    for scan in scans:
        if scan.adduct not in ADDUCTS or abs(scan.precursor-ADDUCTS[scan.adduct]-compound_mass)>compound_mass*1e-5:
            continue
        if not evidence(scan,acyl_mass):
            continue
        core_ion = capped_mass + ADDUCTS[scan.adduct]
        donor = donors.get(scan.id)
        for key, acyls, reference in available_references(mode,libraries,core_index,scan.adduct,acyl_mass):
            has_reference = True
            real = compare_view(scan,reference,core_ion,acyls,mode=='congener')
            if real:
                supported.add(key)
                if best is None or real > best:
                    best = real
            if donor is not None:
                control = compare_view(donor,reference,core_ion,acyls,mode=='congener')
                if control is not None and (donor_best is None or control > donor_best):
                    donor_best = control
    return has_reference,best,donor_best,len(supported)


def main():
    libraries = (load_library('library.json','index_receipt.json','PROTOCOL.md'),
                 load_library('congener_library.json','congener_receipt.json','CONGENERES.md'))
    frozen,parts,_ = input_snapshot()
    results = {}
    for panel, folder in PANELS.items():
        path = EXP38/f'{panel}_blind.jsonl'
        assert digest(path)==frozen['panels'][panel]['proposals_sha']
        scans = queries(folder/'blind/casmi_blind_panel.parquet')
        donors = donor_map(scans)
        counters = {mode:Counter(queries=len(scans)) for mode in ('genin','congener')}
        out = HERE/f'{panel}_scores.jsonl'
        with out.open('w',encoding='utf-8') as handle:
            for line in path.read_bytes().splitlines():
                row = json.loads(line)
                mid = row['molecule_id']
                eyes = [path for path in row['paths'] if path[2]>0]
                data = dict(molecule_id=mid,paths=len(eyes))
                for mode,count in counters.items():
                    passed = []
                    for ci,ai,_,_ in eyes:
                        available, real, donor, supports = score_path(mode,libraries,ci,parts['acyls'][ai],
                                                                       scans[mid],donors,parts['cores'][ci]['mass'])
                        if available:
                            passed.append([ci,ai,real,donor,supports])
                    count.update(acyl_queries=bool(eyes),paths=len(eyes),paths_with_reference=len(passed),
                                 queries_with_reference=bool(passed),
                                 real_queries=any(x[2] is not None for x in passed),
                                 donor_queries=any(x[3] is not None for x in passed),
                                 real_paths=sum(x[2] is not None for x in passed),
                                 donor_paths=sum(x[3] is not None for x in passed),
                                 paths_two_products=sum(x[4]>=2 for x in passed))
                    data[mode] = passed
                handle.write(json.dumps(data,separators=(',',':'),sort_keys=True)+'\n')
        results[panel] = dict(counters,output_sha=digest(out))
        print(panel,counters,flush=True)
    receipt = dict(panels=results, exp38=digest(EXP38/'freeze.json'),
                   index=digest(HERE/'index_receipt.json'), congeners=digest(HERE/'congener_receipt.json'),
                   code=digest(HERE/'score.py'))
    (HERE/'freeze.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
