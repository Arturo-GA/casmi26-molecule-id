"""Transfer the frozen Exp57 intensity models to the complete blind MFSA windows."""

from collections import defaultdict
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MFSA = ROOT/'exp29'
EXP57 = HERE.parent
os.environ['NUMBA_CACHE_DIR'] = str(HERE/'numba_cache')
sys.path.insert(0, str(EXP57))
from learn import features
from prepare import BANK, REPO, metadata_catalogue
from run import merge_profiles
from score_blind import by_identity, leaders
from sim_core import PROTON, compare_rows, consensus, make_queries, prepare_scan
from compare import apply, key, rank, summarize


canonical = lru_cache(maxsize=None)(key)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def freeze(path, obj):
    payload = (json.dumps(obj, sort_keys=True, indent=2)+'\n').encode('utf8')
    if path.is_file() and path.read_bytes() != payload:
        raise ValueError(f'Already frozen with different content: {path}')
    tmp = path.with_suffix('.partial.json')
    tmp.write_bytes(payload)
    tmp.replace(path)


def inputs():
    full = MFSA/'exp19_full'
    prior = read(full/'freeze.json')
    native = ROOT/'exp49/mfsa'
    reference = read(native/'freeze.json')
    charts = dict(query=MFSA/'blind/casmi_blind_panel.parquet', isdb=MFSA/'transfer/isdb.parquet',
                  base=MFSA/'local_control/full1_pool_top25.csv', fresh=full/'fresh.parquet',
                  heads=full/'heads.json', tails=full/'tails.parquet',
                  profiles=full/'profiles.json', coverage=full/'coverage.json',
                  selection=full/'smiles.json', native=native/'decisions.json')
    expected = dict(reference['files'], profiles=prior['profiles'], coverage=prior['artifacts']['coverage.json'],
                    selection=prior['inputs'], native=reference['decisions'])
    if expected['query'] != prior['panel'] or expected['isdb'] != prior['isdb']:
        raise ValueError('MFSA frozen panel has contradictory input hashes')
    if any(digest(charts[k]) != h for k,h in expected.items()):
        raise ValueError('MFSA frozen native input changed')
    if expected['base'] != read(MFSA/'local_control/full1_freeze.json')['artifacts']['full1_pool_top25.csv']:
        raise ValueError('MFSA local Full1 source is unverified')
    catalogue_freeze = read(ROOT/'exp19/run/inference_freeze.json')['files']
    for name in ('par_mass.npy', 'par_off.npy', 'par_smiles.json'):
        path = BANK/name
        h = catalogue_freeze[path.relative_to(ROOT).as_posix()]
        if digest(path) != h:
            raise ValueError(f'Pinned parent catalogue changed: {name}')
        expected[name] = h
    return charts, expected


def prepare(charts):
    frame = pd.read_parquet(charts['query'])
    rows = frame.assign(inchikey14=frame.molecule_id, normalized_smiles=None).to_dict('records')
    queries, _ = make_queries(rows, REPO)
    meta = metadata_catalogue()
    coverage = read(charts['coverage'])
    triplets = read(charts['profiles'])
    valid_profiles = read(charts['selection'])
    if set(triplets) != set(valid_profiles):
        raise ValueError('Frozen profile inventory no longer matches selection')
    views = defaultdict(list)
    for row in frame[frame.adduct.eq('[M+H]+')].itertuples():
        obs = prepare_scan(row.precursor_mz, row.ms2_mzs, row.ms2_normalized_intensities)
        values = np.asarray(row.collision_energy_ev, dtype=float).ravel() if row.collision_energy_ev is not None else np.array([])
        energy = float(np.median(values)) if len(values) else np.nan
        if len(obs[0]):
            views[row.molecule_id].append((energy, obs))
    windows = {}
    for mid, (mass, modes) in queries.items():
        count = coverage[mid]
        if len(views[mid]) != len(modes.get('pos', [])):
            raise ValueError(f'Original positive views differ for {mid}')
        indices = meta.window(mass) if np.isfinite(mass) and 'pos' in modes else np.array([], dtype=int)
        indices = indices[meta.offset[indices+1] > meta.offset[indices]]
        if len(indices) != count['eligible_rows']:
            raise ValueError(f'Original ICEBERG window differs for {mid}')
        if not count['complete']:
            continue
        smiles = [meta.smiles[i] for i in indices]
        masses = meta.mass[indices]
        profiles = [merge_profiles(triplets[s], float(m)) for s,m in zip(smiles, masses, strict=True)]
        if not all(len(mz) and np.isfinite(w).all() for mz,w in profiles):
            raise ValueError(f'Invalid merged profiles for {mid}')
        coords, weights = zip(*profiles, strict=True)
        offsets = np.r_[0,np.cumsum([len(w) for w in weights])].astype(np.int64)
        windows[mid] = dict(mass=mass, views=views[mid], smiles=smiles, masses=masses, coords=coords, weights=weights,
                            mz=np.concatenate(coords), native=np.concatenate(weights), off=offsets,
                            indices=np.arange(len(indices),dtype=np.int64))
    sizes = dict(panel_queries=len(queries), protonated_queries=sum(bool(v) for v in views.values()),
                 protonated_spectra=sum(map(len,views.values())), eligible_queries=sum(bool(v['eligible_rows']) for v in coverage.values()),
                 complete_windows=len(windows), incomplete_windows=sum(bool(v['eligible_rows']) and not v['complete'] for v in coverage.values()),
                 without_positive_view=sum(not v['positive_view'] for v in coverage.values()),
                 without_parent_candidates=sum(v['positive_view'] and not v['eligible_rows'] for v in coverage.values()),
                 candidate_rows=sum(len(w['smiles']) for w in windows.values()),
                 scored_spectra=sum(len(w['views']) for w in windows.values()),
                 scored_spectra_missing_energy=sum(not np.isfinite(e) for w in windows.values() for e,_ in w['views']))
    return windows, sizes


def spectra_ranks(windows, model=None):
    records = []
    for mid, w in windows.items():
        values = np.zeros(len(w['smiles']))
        off = w['off']
        native = w['native']
        if model is not None:
            templ = np.vstack([features(mz,intensity,mass,np.nan)
                               for mz,intensity,mass in zip(w['coords'],w['weights'],w['masses'],strict=True)])
        for energy, (obs_mz, obs_w) in w['views']:
            weights = native
            if model is not None:
                templ[:,5] = energy
                prediction = np.maximum(0.,model.predict(templ))
                norms = np.sqrt(np.add.reduceat(prediction**2,off[:-1])).clip(min=1e-12)
                weights = native + prediction/np.repeat(norms,np.diff(off))
            values += compare_rows(w['indices'],off,w['mz'],weights,obs_mz,obs_w,w['mass']+PROTON-1.5)
        records.extend((mid,s,'pos',v) for s,v in zip(w['smiles'],values/len(w['views']),strict=True))
    return by_identity(pd.DataFrame(records,columns=['molecule_id','smiles','mode','score']))


def exact_lists(base, forward, isdb):
    a,b = leaders(forward),leaders(isdb)
    heads = {mid:a[mid]['metric_key'] for mid in a.keys()&b.keys() if a[mid]['metric_key']==b[mid]['metric_key']}
    tails = consensus(isdb,forward)
    tails['metric_key'] = tails.smiles.map(canonical)
    by_mid = {mid:[g.metric_key.tolist() for _,g in group.groupby('rank',sort=True)]
              for mid,group in tails.groupby('molecule_id')}
    return {mid:apply(seq,dict(ice=heads.get(mid),tail=by_mid.get(mid,[])),'ice_tail') for mid,seq in base.items()}


def run():
    sources, source_hashes = inputs()
    windows, sizes = prepare(sources)
    isdb = pd.read_parquet(sources['isdb'])
    baseline = pd.read_csv(sources['base'],keep_default_na=False,dtype=str)
    base = {mid:[canonical(s) for s in smiles.split(';') if s] for mid,smiles in baseline.itertuples(index=False)}
    native = spectra_ranks(windows)
    archived = pd.read_parquet(sources['fresh'])
    sort = ['molecule_id','metric_key']
    current = native.sort_values(sort).reset_index(drop=True)
    expected = archived.sort_values(sort).reset_index(drop=True)
    pd.testing.assert_frame_equal(current.drop(columns='score'), expected.drop(columns='score'),check_exact=True)
    np.testing.assert_allclose(current.score,expected.score,rtol=1e-9,atol=1e-12)
    fixed = exact_lists(base,native,isdb)
    if fixed != read(sources['native'])['native']:
        raise ValueError('Rebuilt native MFSA lists do not match Exp49')
    source_hashes.update(code=digest(Path(__file__)), training_features=digest(EXP57/'learn.py'),
                         comparison=digest(ROOT/'exp23/compare.py'), simulator_scoring=digest(ROOT/'exp19/score_blind.py'))
    parity = dict(lists=len(fixed), score_max_delta=float(abs(current.score-expected.score).max()), coverage=sizes,
                  inputs=source_hashes, native_source=digest(sources['native']))
    freeze(HERE/'native_parity.json', parity)
    print('Exact native list parity',len(fixed),sizes,flush=True)
    modelpath = EXP57/'intensity.joblib'
    receipt = read(EXP57/'learning.json')
    if digest(modelpath) != receipt['training_model_sha256'] or source_hashes['training_features'] != receipt['code']:
        raise ValueError('Exp57 frozen intensity model or its feature code changed')
    adapted, permuted = joblib.load(modelpath)
    rankings = dict(native=native,adapted=spectra_ranks(windows,adapted),shuffled=spectra_ranks(windows,permuted))
    output = dict(native=fixed,**{arm:exact_lists(base,forward,isdb) for arm,forward in rankings.items() if arm!='native'})
    arrays = pd.concat([df.assign(arm=arm) for arm,df in rankings.items()],ignore_index=True)
    arrays.to_parquet(HERE/'forward_blind.parquet',index=False)
    freeze(HERE/'blind_lists.json',output)
    freeze(HERE/'blind_freeze.json',dict(parity=digest(HERE/'native_parity.json'),model=digest(modelpath),
                                         learning=digest(EXP57/'learning.json'),forward=digest(HERE/'forward_blind.parquet'),
                                         lists=digest(HERE/'blind_lists.json')))


if __name__ == '__main__':
    with threadpool_limits(limits=3):
        run()
