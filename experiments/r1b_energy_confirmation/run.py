"""New-structure confirmation of frozen R1 models; no fitting or C selection."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import hashlib, json, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits, threadpool_info

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R1 = HERE.parent/'r1_energy_isomers'
MODEL_RUN = R1/'runs/20261029T201320Z_ranking'
CACHE = HERE/'cache'
RUN = Path(os.environ.get('CASMI_RUN_DIR', HERE/'results'))
sys.path.insert(0, str(R1))
import prepare as prep
import features as feat
# This file is __main__; import the original evaluator using an explicit name.
import importlib.util
spec = importlib.util.spec_from_file_location('r1_evaluator', R1/'run.py')
r1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(r1)
T0 = time.monotonic()

def log(s): print(f'[{time.monotonic()-T0:.1f}s] {s}', flush=True)
def save(path, value): Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')

def prepare_panel():
    old_panel, _, _ = feat.load_inputs()
    excluded = {f: {r[f] for r in old_panel} for f in ('key','formula','scaffold')}
    old_ids = {r['key'] for r in json.loads((ROOT/'experiments/patterns_pilot/run_v3/split_manifest.json').read_text())['molecules']}
    old_ids.update(r['key'] for r in json.loads((ROOT/'experiments/b0_e01_panels/results/per_query.json').read_text()))
    old_ids |= excluded['key']
    mk = pq.read_table(ROOT/'experiments/b0_e00_metric_key/results/metric_keys.parquet',use_threads=False).to_pandas()
    key_of = dict(zip(mk.normalized_smiles, mk.metric_key)); del mk
    structures, pool, groups = {}, defaultdict(set), defaultdict(dict)
    pf = pq.ParquetFile(ROOT/'data/train.parquet')
    cols = ['normalized_smiles','molecular_formula','ingest_lib','adduct','instrument_type',
            'collision_energy_ev','collision_energy_orig_units','precursor_mz','num_peaks','base_peak_intensity']
    offset = 0
    for batch in pf.iter_batches(batch_size=65536,columns=cols,use_threads=False):
        d = {c:batch.column(c).to_pylist() for c in cols}
        for i, smi in enumerate(d['normalized_smiles']):
            k = key_of.get(smi)
            if not k: continue
            formula = d['molecular_formula'][i]
            structures.setdefault(k,smi); pool[formula].add(k)
            source = d['ingest_lib'][i]
            if source not in ('enveda-180','riken') or k in old_ids: continue
            if formula in excluded['formula'] or d['adduct'][i] != '[M+H]+': continue
            if source == 'enveda-180' and prep.stable('query:'+k)%100 >= 10: continue
            ce = prep.energy(d['collision_energy_ev'][i],d['collision_energy_orig_units'][i])
            ins = d['instrument_type'][i]; prec = d['precursor_mz'][i]; npk = d['num_peaks'][i]
            if ce is None or not isinstance(ins,str) or not ins.strip(): continue
            if not np.isfinite(prec) or not npk or npk < 5: continue
            bpi = d['base_peak_intensity'][i]
            quality = (int(npk),float(bpi) if bpi is not None and np.isfinite(bpi) else 0.,-(offset+i))
            g = groups[(k,source,ins)]
            if ce not in g or quality > g[ce]['quality']:
                g[ce] = dict(row=offset+i,prec=float(prec),quality=quality)
        offset += len(batch)
    log(f'{len(groups)} metadata groups before frozen exclusions/scaffold checks')
    props = {}
    def prop(k):
        if k not in props: props[k] = prep.properties(structures[k])
        return props[k]
    best = {}
    for (k,source,ins),g in groups.items():
        if len(g)<2: continue
        low,high = min(g),max(g)
        if high-low<15: continue
        p = prop(k)
        if p is None or p['formula'] in excluded['formula'] or p['scaffold'] in excluded['scaffold']: continue
        if any(abs(g[e]['prec']-1.007276466621-p['mass'])/p['mass']*1e6>10 for e in (low,high)): continue
        if len(pool[p['formula']])<8: continue
        row = dict(key=k,source=source,instrument=ins,low=low,high=high,low_row=g[low]['row'],
                   high_row=g[high]['row'],formula=p['formula'],scaffold=p['scaffold'],mass=p['mass'])
        quality = (high-low,ins,low,-g[low]['row']); bk = (k,source)
        if bk not in best or quality>best[bk][0]: best[bk] = (quality,row)
    rows = sorted([v[1] for v in best.values()],key=lambda r:prep.stable('selection:'+r['key']+r['source']))
    candidates, selected, used, counts = {}, [], set(), Counter()
    for row in rows:
        source = row['source']; limit = 1000 if source=='enveda-180' else 150
        if counts[source]>=limit or row['key'] in used: continue
        formula = row['formula']
        if formula not in candidates:
            arr = []
            for k in sorted(pool[formula],key=lambda k:prep.stable('candidate:'+k)):
                p = prop(k)
                if p is not None and p['formula']==formula: arr.append(k)
                if len(arr)>=32: break
            candidates[formula] = arr
        arr = list(candidates[formula])
        if row['key'] not in arr: arr = arr[:31]+[row['key']]
        if len(arr)<8: continue
        selected.append(dict(row,candidates=sorted(arr,key=lambda k:prep.stable('candidate_order:'+k)),
                             split='confirmation' if source=='enveda-180' else 'riken_confirmation'))
        counts[source]+=1; used.add(row['key'])
    log(f'Frozen metadata selection: {dict(counts)}')
    wanted = np.array(sorted({r[s+'_row'] for r in selected for s in ('low','high')}),np.int64)
    spectra = {}; offset = 0
    for batch in pf.iter_batches(batch_size=8192,columns=['ms2_mzs','ms2_normalized_intensities','precursor_mz'],use_threads=False):
        lo,hi = np.searchsorted(wanted,[offset,offset+len(batch)])
        if hi>lo:
            ids = wanted[lo:hi]
            for rid,r in zip(ids,batch.take(pa.array(ids-offset)).to_pylist()):
                mz,it = np.asarray(r['ms2_mzs']),np.asarray(r['ms2_normalized_intensities']); prec=float(r['precursor_mz'])
                ok = np.isfinite(mz)&np.isfinite(it)&(it>0)&(mz>10)&(mz<prec-1.5)
                mz,it = mz[ok],it[ok]
                ix = np.argsort(-it,kind='stable')[:128]; ix=ix[np.argsort(mz[ix])]
                mz,it = mz[ix],it[ix]
                if len(it): it = it/it.max()
                spectra[str(rid)] = dict(mz=mz.tolist(),it=it.tolist(),prec=prec)
        offset += len(batch)
    panel = [r for r in selected if min(len(spectra[str(r[s+'_row'])]['mz']) for s in ('low','high'))>=5]
    assert sum(r['split']=='confirmation' for r in panel)>=200
    for f in excluded: assert not {r[f] for r in panel}&excluded[f]
    bank = {k:prop(k) for r in panel for k in r['candidates']}
    save(CACHE/'panel.json',panel); save(CACHE/'candidates.json',bank); save(CACHE/'spectra.json',spectra)
    save(CACHE/'READY.json',dict(protocol_sha256=feat.digest(HERE/'PROTOCOL.txt'),
         files={f:feat.digest(CACHE/f) for f in ('panel.json','candidates.json','spectra.json')},
         models_sha256=feat.digest(MODEL_RUN/'models.json'),
         exclusions={f:len(v) for f,v in excluded.items()}))
    log(f'Clean frozen panel: {dict(Counter(r["split"] for r in panel))}')
    return panel,bank,spectra

def main():
    pa.set_cpu_count(1); threadpool_limits(limits=1)
    CACHE.mkdir(exist_ok=True); RUN.mkdir(exist_ok=True,parents=True)
    if (CACHE/'READY.json').exists() or (RUN/'metrics.json').exists():
        raise RuntimeError('Frozen confirmation already exists; do not repeat evaluations')
    models_sha_before = feat.digest(MODEL_RUN/'models.json')
    panel,bank,spectra = prepare_panel()
    levels = {}
    for i,(key,p) in enumerate(bank.items()):
        levels[key] = feat.engine.fragment_levels(p['smiles'],max_breaks=2,max_bonds_2=65)
        assert abs(levels[key][0][0]-p['mass'])<.001
        if (i+1)%5000==0: log(f'Fragments {i+1}/{len(bank)}')
    phases,structure,offsets,truth = [],[],[0],[]
    for i,row in enumerate(panel):
        phases.append(feat.extract_query(row,spectra,levels))
        structure.extend([[bank[k]['heavy'],bank[k]['bonds'],bank[k]['rings'],
                           np.log1p(len(levels[k][1])),np.log1p(len(levels[k][2]))] for k in row['candidates']])
        offsets.append(offsets[-1]+len(row['candidates'])); truth.append(row['candidates'].index(row['key']))
    phase,structure,offsets,truth = np.concatenate(phases),np.array(structure),np.array(offsets),np.array(truth)
    models = json.loads((MODEL_RUN/'models.json').read_text())
    scores = {'fixed_heuristic':phase[:,:,0].mean(axis=1)+.6*phase[:,:,1].mean(axis=1)}
    for arm,m in models.items():
        signs = None; kind = arm
        if arm.startswith('random_direction_'):
            kind = 'random_direction'; seed = int(arm.rsplit('_',1)[1])
            signs = np.repeat([r1.stable_sign(r['key'],seed) for r in panel],np.diff(offsets))
        x,names = feat.encode(phase,structure,kind,signs)
        assert names == m['features']
        def score(a): return ((a-np.array(m['scaler_mean']))/np.array(m['scaler_scale']))@np.array(m['coefficients'])
        scores[arm] = score(x)
        if arm=='ordered': scores['ordered_swapped_inference'] = score(feat.encode(phase[:,::-1],structure,'ordered')[0])
    ranking = {a:r1.ranks_for(s,offsets,truth) for a,s in scores.items()}
    metrics = dict(experiment='R1B-CE-ISO',oracle_isomer_diagnostic=True,models_frozen=True,panels={})
    for split in ('confirmation','riken_confirmation'):
        ix = np.array([i for i,r in enumerate(panel) if r['split']==split],int)
        if not len(ix): continue
        arms = {a:r1.summary(rr[ix],tt[ix]) for a,(rr,tt) in ranking.items()}
        comps = {}
        for a in ('unordered','aggregate','random_direction_0','random_direction_1','random_direction_2','ordered_swapped_inference'):
            delta = r1.reciprocal(ranking['ordered'][0][ix])-r1.reciprocal(ranking[a][0][ix])
            comps['ordered_minus_'+a] = r1.cluster_interval(delta,[panel[i]['scaffold'] for i in ix],seed=20261030)
        metrics['panels'][split] = dict(arms=arms,comparisons=comps,
            n_formulas=len({panel[i]['formula'] for i in ix}),n_scaffolds=len({panel[i]['scaffold'] for i in ix}))
        log(split+' '+json.dumps(metrics['panels'][split]))
    main_result = metrics['panels']['confirmation']
    metrics['primary'] = main_result['comparisons']['ordered_minus_unordered']
    metrics['confirmation_gate'] = dict(
        primary_ci_positive=metrics['primary']['ci95'][0]>0,
        beats_three_random=all(main_result['arms']['ordered']['mrr25']>main_result['arms'][f'random_direction_{i}']['mrr25'] for i in range(3)))
    metrics['confirmation_gate']['passed'] = all(metrics['confirmation_gate'].values())
    assert feat.digest(MODEL_RUN/'models.json')==models_sha_before
    metrics['elapsed_seconds'] = time.monotonic()-T0
    metrics['hashes'] = dict(models=models_sha_before,protocol=feat.digest(HERE/'PROTOCOL.txt'),
                             run_py=feat.digest(__file__),r1_features=feat.digest(R1/'features.py'),
                             r1_prepare=feat.digest(R1/'prepare.py'),r1_evaluator=feat.digest(R1/'run.py'),
                             input_manifest=feat.digest(CACHE/'READY.json'))
    metrics['threadpools'] = threadpool_info(); assert all(p['num_threads']==1 for p in metrics['threadpools'])
    per_query = [dict(key=r['key'],split=r['split'],scaffold=r['scaffold'],formula=r['formula'],
                     ranks={a:int(rr[i]) for a,(rr,tt) in ranking.items()}) for i,r in enumerate(panel)]
    save(RUN/'per_query.json',per_query); save(RUN/'metrics.json',metrics)
    np.savez_compressed(RUN/'scores.npz',offsets=offsets,truth=truth,**scores)
    (HERE/'LATEST_RESULT.txt').write_text(str(RUN.relative_to(HERE))+'\n',encoding='utf-8')
    log('PRIMARY '+json.dumps(metrics['primary']))
    log('CONFIRMATION GATE '+json.dumps(metrics['confirmation_gate']))

if __name__=='__main__': main()
