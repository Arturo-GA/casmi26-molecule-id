"""Compare eight published files; no physics calculation or fitted parameters."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import collections,hashlib,json,math,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/g0_novelty_20261116'))
from inventory_sources import windows_cpu_affinity,peak_working_set_bytes
import numpy as np
from scipy.optimize import linear_sum_assignment
MASS={'C':12.,'H':1.00782503223,'N':14.00307400443}
ELECTRON=0.000548579909065
PRECURSOR=5*MASS['C']+10*MASS['H']+3*MASS['N']-ELECTRON
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,obj):
    p=HERE/name;assert not p.exists(),str(p);p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');return p
def parse(path):
    rows=[];headers=[]
    for index,line in enumerate(path.read_text().splitlines(),1):
        if not line.strip():continue
        values=line.split(',')
        if len(values)!=2:raise ValueError('Ambiguous columns')
        try:m,i=map(float,values)
        except ValueError:
            assert index==1 and values[0].strip().lower() in ('m/z','mz') and 'int' in values[1].lower()
            headers.append(line);continue
        assert math.isfinite(m) and math.isfinite(i) and m>0 and i>=0
        rows.append((m,i))
    kept=[(m,i) for m,i in rows if m>50 and i>0];acc=collections.defaultdict(float)
    for m,i in kept:acc[m]+=i
    masses=np.array(sorted(acc));intensities=np.array([acc[m] for m in masses])
    assert len(masses)>0 and intensities.sum()>0
    ii=intensities/intensities.sum()
    return masses,ii,dict(numeric_rows=len(rows),header_lines=headers,discarded_mz_le50=sum(m<=50 for m,i in rows),
        discarded_zero_intensity=sum(i==0 for m,i in rows),duplicate_masses_summed=len(kept)-len(acc),
        resulting_peaks=len(masses),raw_intensity_sum=float(intensities.sum()),
        precursor_neighborhood_fraction=float(ii[np.abs(masses-PRECURSOR)<=.01].sum()),
        maximum_mz=float(masses.max()))
def similarity(sm,si,tm,ti):
    allowed=np.abs(sm[:,None]-tm[None,:])<=.01
    weights=np.where(allowed,np.sqrt(si[:,None]*ti[None,:]),0.)
    aa,bb=linear_sum_assignment(weights,maximize=True);mask=allowed[aa,bb];aa,bb=aa[mask],bb[mask]
    score=float(weights[aa,bb].sum());assert -1e-12<=score<=1+1e-12
    return dict(cosine=score,matched_peaks=len(aa),simulated_intensity_matched=float(si[aa].sum()),
        measured_intensity_matched=float(ti[bb].sum()),matches=[dict(simulated_mz=float(sm[a]),measured_mz=float(tm[b]),
            difference_Da=float(sm[a]-tm[b])) for a,b in zip(aa,bb)])
def elemental(masses):
    pool=[]
    for c in range(6):
        for h in range(11):
            for n in range(4):
                if c+h+n==0:continue
                mass=c*MASS['C']+h*MASS['H']+n*MASS['N']-ELECTRON
                pool.append((mass,[c,h,n]))
    out=[]
    for mz in masses:
        close=[(abs(mz-m),m,v) for m,v in pool if abs(mz-m)<=.005]
        closest=min(((abs(mz-m),m,v) for m,v in pool),key=lambda x:x[0])
        out.append(dict(mz=float(mz),compatible_subinventory_formula_count=len(close),
            nearest_elemental_counts_CHN=closest[2],nearest_delta_Da=float(mz-closest[1]),
            complement_CHN=[5-closest[2][0],10-closest[2][1],3-closest[2][2]],
            above_assumed_precursor=bool(mz>PRECURSOR+.005)))
    return dict(assumed_charge=1,verified_charge_or_structure=False,precursor_inventory='C5H10N3',
        theoretical_precursor_mz=PRECURSOR,formula_tolerance_Da=.005,
        all_peaks_have_elemental_subinventory=all(r['compatible_subinventory_formula_count']>0 for r in out),
        no_peak_exceeds_assumed_precursor=not any(r['above_assumed_precursor'] for r in out),peaks=out,
        interpretation='Algebraic elemental feasibility under +1, not valence/radical/mechanism/protomer identification')
def main():
    cpu=time.process_time();wall=time.monotonic();affinity=windows_cpu_affinity()
    freeze=json.loads((HERE/'CASE_FREEZE.json').read_text());assert freeze['protocol_sha256']==sha(HERE/'COMPARISON_PROTOCOL.txt')
    assert freeze['total_downloaded_bytes']<=20_000_000 and len(freeze['files'])==8
    parsed={};formats={};balances={}
    for r in freeze['files']:
        p=HERE/'data/source'/r['path'];assert p.stat().st_size==r['bytes'] and sha(p)==r['sha256']
        mz,ii,fmt=parse(p);parsed[r['path']]=(mz,ii);formats[r['path']]=fmt;balances[r['path']]=elemental(mz)
    # Matching collisions cannot reuse a measured peak or exceed unity.
    fixture=similarity(np.array([100.,100.005]),np.array([.5,.5]),np.array([100.]),np.array([1.]))
    assert fixture['matched_peaks']==1 and abs(fixture['cosine']-math.sqrt(.5))<1e-12
    rows=[]
    for mode,energy,measured in [('CID',.3,'histamine/exp_cid25.dat.csv'),('HCD',.45,'histamine/exp_hcd70.dat.csv')]:
        for protomer in [1,2,3]:
            simulated=f'histamine/{protomer}/qcxms2_wb97x3c_gfn2_{energy}eV_mthr50.csv'
            result=similarity(*parsed[simulated],*parsed[measured])
            rows.append(dict(mode=mode,protomer=protomer,primary_protomer=protomer==1,
                simulation_energy_eV_per_atom=energy,measured_collision_energy_eV=25 if mode=='CID' else 70,
                simulated_file=simulated,measured_file=measured,
                simulated_format=formats[simulated],measured_format=formats[measured],**result))
    scores=save('data/PH02_SCORES.json',dict(comparisons=rows,formats=formats,elemental_checks=balances))
    save('SCORES_FREEZE.json',dict(scores_sha256=sha(scores),case_freeze_sha256=sha(HERE/'CASE_FREEZE.json'),
        protocol_sha256=sha(HERE/'COMPARISON_PROTOCOL.txt'),code_sha256=sha(Path(__file__)),comparisons=6,
        primary_protomer=1,parameters_fitted=0,remote_code_executed=False,physics_recomputed=False))
    result=dict(status='PUBLISHED_OUTPUT_FORMAT_COMPARISON_COMPLETE',commit=freeze['commit'],
        repository_license='UNKNOWN',comparisons=[{k:v for k,v in r.items() if k not in ('matches','simulated_format','measured_format')} for r in rows],
        per_file_peak_counts={k:v['resulting_peaks'] for k,v in formats.items()},
        measured_precursor_fractions={k:v['precursor_neighborhood_fraction'] for k,v in formats.items() if '/exp_' in k},
        all_eight_files_elementally_admissible_under_assumption=all(v['all_peaks_have_elemental_subinventory'] and v['no_peak_exceeds_assumed_precursor'] for v in balances.values()),
        experimental_isomer_pairs=0,physical_qm_reproduced=False,local_simulator_runtime_benchmarked=False,
        competitive_improvement_measured=False,parameters_fitted=0,total_downloaded_bytes=freeze['total_downloaded_bytes'],
        limits=['One published compound and three protomers; not different structural isomers',
            'Six fixed comparisons; no posthoc winning protomer or energy selected',
            'Conditional elemental accounting is not a mechanism or confirmed charge assignment',
            'Published measured files are sparse and may be precursor-dominated; not raw acquisitions',
            'Cosine defined here is not paper ESS; no direct comparison to published aggregate accuracy',
            'License absent in repository API/files; no spectra/XYZ redistribution or training'],
        resources=dict(cpu_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall,
            peak_working_set_bytes=peak_working_set_bytes(),affinity=affinity,gpu_hours=0,rental_usd=0))
    assert result['resources']['cpu_seconds']<600 and result['resources']['peak_working_set_bytes']<1024**3
    save('SUMMARY.json',result);print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
