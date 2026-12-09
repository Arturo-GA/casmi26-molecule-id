"""Describe the residual threshold failures without changing frozen rankings."""

from collections import Counter
from functools import lru_cache
import json

from ice_run import RUN, read, write
from ice_score import merge_profiles
from index import EXP38, cap, digest
from census import PANELS, PROTON, queries
from score import align, diagnostic_ions, filtered_peaks


def main():
    predicted = read(RUN/'profiles_freeze.json')
    outfile = RUN/'complete_profiles.json'
    assert predicted['profile_sha']==digest(outfile)
    profiles = read(outfile)
    parts = read(EXP38/'parts.json')
    groups = read(RUN/'inputs_freeze.json')
    ceiling = read(RUN/'coverage_ceiling.json')

    @lru_cache(None)
    def simulated(smiles,mass):
        mz,weight = merge_profiles(profiles[smiles],mass)
        return mz,weight*weight

    report = {}
    for panel, source in PANELS.items():
        path = RUN/f'{panel}_groups.jsonl'
        assert digest(path)==groups['panels'][panel]['sha256']
        exact = {row['molecule_id']:row['truth'] for row in ceiling[panel]['eligible_truth']}
        spectra = queries(source/'blind/casmi_blind_panel.parquet')
        attempts = Counter()
        truth = {}
        for line in path.read_bytes().splitlines():
            case = json.loads(line)
            mid = case['molecule_id']
            available = {s.id:s for s in spectra[mid]}
            seen = set()
            for row in case['group']:
                acyl = parts['acyls'][row['acyl']]['mass']
                core = cap(parts['cores'][row['core']]['smiles'])[1]+PROTON
                precursor = row['mass']+PROTON
                mz,v = simulated(row['smiles'],row['mass'])
                ref_mask = (core,)+diagnostic_ions(precursor,acyl,'[M+H]+')
                left = filtered_peaks(mz,v,ref_mask,min(precursor-.05,core-.05))
                for sid,_ in row['views']:
                    scan = available[sid]
                    exp_mask = (core,)+diagnostic_ions(scan.precursor,acyl,'[M+H]+')
                    right = filtered_peaks(scan.mz,scan.intensity,exp_mask,min(scan.precursor-.05,core-.05))
                    cosine,coverage,n = align(left,right)
                    attempts['path_view_pairs'] += 1
                    attempts['reference_peaks_ge4'] += len(left)>=4
                    attempts['both_peak_counts_ge4'] += min(len(left),len(right))>=4
                    for name, passed in [('four_matches',n>=4),('cosine_after_four',n>=4 and cosine>=.65),
                                         ('coverage_after_cosine',n>=4 and cosine>=.65 and coverage>=.15)]:
                        if passed:
                            attempts[name] += 1
                            seen.add(name)
                    if exact.get(mid)==row['key']:
                        values = dict(spectrum=sid,residual_model=len(left),residual_query=len(right),
                                      matched=n,cosine=cosine,coverage=coverage)
                        truth.setdefault(mid,[]).append(values)
            for name in seen:
                attempts['queries_'+name] += 1
        report[panel] = dict(attempts,exact_eligible=truth)
    write(RUN/'diagnostics.json',report)
    print(json.dumps(report['mfsa'],indent=2),flush=True)


if __name__=='__main__':
    main()
