"""Compare V8 with mass/adduct controlled donor views on a fixed external inventory."""

import ast
from collections import Counter
import importlib.util
from pathlib import Path
from shutil import copyfile
import sys

import numpy as np
import pandas as pd
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/'exp64'))
from compare_layers import PANELS, csv_keys, digest, key, rank, read, seal, summarize

MODEL = ROOT/'research_wide/leaders_1208/above_0531/v8'
MODEL_SHA = '46167adad14a248e620a8139f63517a9e18ba19b99d347d1a4924af56a1b7b5c'
TRAIN_SHA = '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
CELL = ROOT/'baseline/kaggle_v1/source_decoded/cell_07.py'
EXP64 = ROOT/'exp64'
EXP19 = ROOT/'exp19/run/blind'
WORK = HERE/'work'
MODES = ('actual','donor')
QUERY_FIELDS = ['molecule_id','spectrum_id','precursor_mz','adduct','ionization_mode','collision_energy_ev',
                'ms2_mzs','ms2_normalized_intensities']


def generic():
    statements = ast.parse(CELL.read_text(encoding='utf8')).body
    selected = [s.value.value for s in statements if isinstance(s,ast.Assign) and isinstance(s.targets[0],ast.Subscript)
                and isinstance(s.targets[0].slice,ast.Constant) and s.targets[0].slice.value=='neural_scores.py']
    if len(selected)!=1:
        raise ValueError('Expected the archived generic neural scoring module')
    namespace = dict(__name__='exp73_generic_baseline')
    exec(compile(selected[0],'archived_neural_scores.py','exec'),namespace)
    return namespace


def native_features():
    spec = importlib.util.spec_from_file_location('exp73_upstream_features',MODEL/'features.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def valid_views(frame,features,cfg):
    for rec in frame.to_dict('records'):
        try:
            _,n = features.peaks(rec['ms2_mzs'],rec['ms2_normalized_intensities'],rec['precursor_mz'],cfg['max_peaks'])
        except (TypeError,ValueError):
            continue
        if n>=cfg['min_peaks'] and np.isfinite(rec['precursor_mz']) and rec['precursor_mz']>0:
            yield rec


def donor_views(frame,features,cfg):
    candidates = pd.DataFrame(valid_views(frame,features,cfg),columns=frame.columns)
    per_adduct = {a:list(g.to_dict('records')) for a,g in candidates.groupby('adduct',dropna=False)}
    variants, choice, unmatched = [],{},[]
    for mid,queries in candidates.groupby('molecule_id'):
        scans, descriptions = [],[]
        for native in queries.to_dict('records'):
            adduct, mz = native['adduct'], native['precursor_mz']
            peers = [v for v in per_adduct.get(adduct,[]) if v['molecule_id']!=mid]
            if not peers:
                break
            donor = min(peers,key=lambda v:(abs(v['precursor_mz']-mz),v['spectrum_id']))
            changed = dict(native,ms2_mzs=donor['ms2_mzs'],ms2_normalized_intensities=donor['ms2_normalized_intensities'])
            scans.extend((dict(native,molecule_id='actual/'+mid),dict(changed,molecule_id='donor/'+mid)))
            descriptions.append(dict(target_spectrum=native['spectrum_id'],donor_spectrum=donor['spectrum_id'],
                                     adduct=adduct, target_precursor=mz, donor_precursor=donor['precursor_mz'],
                                     source_difference_ppm=1e6*abs(donor['precursor_mz']-mz)/mz))
        if len(scans)!=2*len(queries):
            unmatched.append(mid)
            continue
        variants.extend(scans)
        choice[mid] = descriptions
    return variants,choice,unmatched


def preflight():
    cfg = read(MODEL/'config_used.json')
    audit = read(MODEL/'data_audit.json')
    if digest(MODEL/'final_model.pt')!=MODEL_SHA or cfg['external_paths'] or audit['competition_identities']!=277174:
        raise ValueError('Expected pinned official-train-only V8 checkpoint')
    if [item['sha256'] for item in audit['sources']]!=[TRAIN_SHA]:
        raise ValueError('Unexpected V8 training input')
    panel_source = EXP64/'blind.json'
    if digest(panel_source)!=read(EXP64/'freeze.json')['blind']:
        raise ValueError('Exp64 blind decisions changed')
    histories = read(panel_source)
    receipt = read(EXP19/'prediction_freeze.json')
    features = native_features()
    rooms, cases, queries, out, pins = {},[],[],{},{}
    for panel,(source,replay) in PANELS.items():
        replay_dir = ROOT/replay
        source_dir = ROOT/source
        proof = read(replay_dir/'replay_audit.json')
        native_path = replay_dir/'replay_ranked.csv'
        blind_path = source_dir/'blind/casmi_blind_panel.parquet'
        for path,expected in ((native_path,proof['final_sha']),(blind_path,proof['query_sha'])):
            if digest(path)!=expected:
                raise ValueError(f'Native replay input changed: {path}')
            pins[path.relative_to(ROOT).as_posix()] = expected
        all_views = pd.read_parquet(blind_path,columns=QUERY_FIELDS)
        matched,matches,unmatched = donor_views(all_views,features,cfg)
        missing = len(histories[panel])-len(matches)-len(unmatched)
        out[panel] = dict(matched=matches,without_donor=unmatched,without_usable_spectrum=missing)
        queries.extend(matched)
        evidence = pd.read_parquet(replay_dir/'frozen_candidate_evidence.parquet',columns=['smiles','metric_key']).drop_duplicates()
        smi_to_key = dict(zip(evidence.smiles,evidence.metric_key,strict=True))
        original = csv_keys(native_path,smi_to_key)
        native = pd.read_csv(native_path,dtype=str,keep_default_na=False).set_index('molecule_id').smiles.to_dict()
        by_fresh, by_isdb = {},{}
        for name,by_id in (('fresh',by_fresh),('isdb',by_isdb)):
            path = EXP19/panel/f'{name}_ranked.parquet'
            expected = receipt['panels'][panel]['files'][path.name]
            if digest(path)!=expected:
                raise ValueError(f'Frozen {name} changed for {panel}')
            pins[path.relative_to(ROOT).as_posix()] = expected
            frame = pd.read_parquet(path)
            for mid,part in frame.groupby('molecule_id'):
                by_id[mid] = part.to_dict('records')
        rooms[panel] = {}
        for mid,entry in histories[panel].items():
            current = entry['actual']['frnet_ice_tail']
            if original[mid]!=entry['baseline']:
                raise ValueError('Exp64 native order changed')
            dim = {r['metric_key']:r['smiles'] for r in by_fresh.get(mid,[])}
            for r in by_isdb.get(mid,[]):
                if r['metric_key'] in current:
                    dim[r['metric_key']] = r['smiles']
            for k,s in reversed(list(zip(original[mid],native[mid].split(';'),strict=True))):
                dim[k] = s
            space = list(dict.fromkeys([*current,*[r['metric_key'] for r in by_fresh.get(mid,[])]]))
            if any(k not in dim for k in space):
                raise ValueError('No SMILES for an Exp64 connectivity')
            rooms[panel][mid] = dict(exp64=current,protected=entry['protected'] or current[0]!=original[mid][0],
                                    ice_eligible={r['metric_key']:r['rank_high'] for r in by_fresh.get(mid,[])
                                                  if r['score']>0 and r['rank_high']<=5},window=bool(by_fresh.get(mid)),
                                    universe_count=len(space),paired=mid in matches)
            if mid in matches:
                for mode in MODES:
                    cases.extend(dict(molecule_id=mode+'/'+mid,metric_key=k,smiles=dim[k],processed=True,baseline_rank=i)
                                 for i,k in enumerate(space,1))
    WORK.mkdir(exist_ok=True)
    evidence_path, scans_path = WORK/'candidates.parquet',WORK/'queries.parquet'
    pd.DataFrame(cases).to_parquet(evidence_path,index=False)
    pd.DataFrame(queries,columns=QUERY_FIELDS).to_parquet(scans_path,index=False)
    seal(HERE/'room.json',rooms)
    seal(HERE/'donors.json',out)
    seal(HERE/'input_freeze.json',dict(exp64=digest(panel_source), inputs=pins, room=digest(HERE/'room.json'),
                                      donors=digest(HERE/'donors.json'),protocol=digest(HERE/'PROTOCOL.md'),
                                      v8={p:digest(MODEL/p) for p in ('model.py','features.py','config_used.json','final_model.pt','data_audit.json')},
                                      generic=digest(CELL),candidates=digest(evidence_path),queries=digest(scans_path)))
    print('Frozen Exp73',len(cases),'paired candidate rows,',len(queries),'spectral rows',flush=True)


@torch.inference_mode()
def verify_formula(api,bundle,output):
    model,features,cfg = api['load_model'](bundle,'final_model.pt','cpu')
    result = pd.read_parquet(output)
    selected = result.loc[result.neural_ok].iloc[0]
    q = pd.read_parquet(WORK/'queries.parquet').query('molecule_id == @selected.molecule_id')
    spectra = [features.peaks(v.ms2_mzs,v.ms2_normalized_intensities,v.precursor_mz,cfg['max_peaks']) for v in q.itertuples()]
    x,lengths = zip(*spectra,strict=True)
    meta,idx = zip(*(features.metadata(v.precursor_mz,v.adduct,v.ionization_mode,v.collision_energy_ev) for v in q.itertuples()),strict=True)
    fp = torch.tensor(features.structure(selected.smiles,cfg['fp_bits'])[-1],dtype=torch.float32)[None]
    z,p = model.encode_spectra(torch.tensor(np.stack(x)),torch.tensor(lengths),torch.tensor(np.stack(meta)),torch.tensor(idx))
    cosine = (z @ model.encode_molecules(fp).T).mean().item()
    product = (p @ fp.T).mean().item()/cfg['fp_bits']
    recomputed = cosine/cfg['temperature']+cfg['fp_score_weight']*product
    recorded = float(selected.neural_score)
    difference = abs(recomputed-recorded)
    if difference>1e-5:
        raise ValueError('A direct model calculation does not match the generic scoring function')
    return dict(recorded=recorded,recomputed=recomputed,abs_difference=difference)


def score(reuse=False):
    receipt = read(HERE/'input_freeze.json')
    for p in ('candidates','queries'):
        if digest(WORK/(p+'.parquet'))!=receipt[p]:
            raise ValueError('Scoring inputs changed')
    if digest(CELL)!=receipt['generic'] or any(digest(MODEL/p)!=v for p,v in receipt['v8'].items()):
        raise ValueError('V8 scorer or model changed')
    bundle = WORK/'bundle'
    bundle.mkdir(exist_ok=True)
    for src in ('final_model.pt','model.py','features.py','config_used.json'):
        copyfile(MODEL/src,bundle/('config.json' if src=='config_used.json' else src))
    api = generic()
    out = WORK/'scores.parquet'
    if reuse:
        fields = ['molecule_id','metric_key','smiles','baseline_rank','processed']
        original = pd.read_parquet(WORK/'candidates.parquet',columns=fields)
        existing = pd.read_parquet(out,columns=fields)
        if not existing.equals(original):
            raise ValueError('Saved scores do not cover the exact frozen inputs in order')
    else:
        api['score'](bundle,'final_model.pt',WORK/'candidates.parquet',WORK/'queries.parquet',out,'cpu')
    diagnostic = verify_formula(api,bundle,out)
    seal(HERE/'score_freeze.json',dict(inputs=digest(HERE/'input_freeze.json'),output=digest(out),
                                      failures=digest(Path(str(out)+'.errors.json')),direct=diagnostic))


def modified_tail(before,winner):
    return (before[:24]+[winner]) if winner else before


def head(before,winner):
    return [winner]+[k for k in before if k!=winner] if winner else before


def single_best(candidates):
    ordered = sorted(candidates,reverse=True)
    if not ordered or (len(ordered)>1 and ordered[0][0]==ordered[1][0]):
        return None
    return ordered[0][1]


def layered(room,scored):
    initial = room['exp64']
    available = room['ice_eligible']
    outside = {k:v for k,v in available.items() if k not in initial}
    starter = dict(head=initial,tail=initial,full={},all_scored=False)
    if scored is None or len(scored)!=room['universe_count'] or not scored.neural_ok.all():
        return starter
    table = scored.set_index('metric_key').neural_score
    top = single_best([(table[k],k) for k in initial]) if not room['protected'] else None
    leading = top if top in initial[1:3] else None
    ranks = table.rank(ascending=False,method='max').astype(int).to_dict()
    options = [(1/(10+i)+1/(10+ranks[k]),k) for k,i in outside.items() if ranks[k]<=5 and table[k]>table[initial[-1]]]
    rescue = single_best(options)
    return dict(head=head(initial,leading),tail=modified_tail(initial,rescue),full=ranks,all_scored=True)


def decide():
    room_path = HERE/'room.json'
    score_path = WORK/'scores.parquet'
    inputs = read(HERE/'input_freeze.json')
    score_stamp = read(HERE/'score_freeze.json')
    if (digest(room_path)!=inputs['room'] or digest(HERE/'input_freeze.json')!=score_stamp['inputs']
            or digest(score_path)!=score_stamp['output']):
        raise ValueError('Frozen V8 rankings changed')
    frame = pd.read_parquet(score_path)
    grouped = {mid:group for mid,group in frame.groupby('molecule_id')}
    rooms = read(room_path)
    policies = {}
    for panel,data in rooms.items():
        policies[panel] = {}
        for mid,room in data.items():
            leading_ice = single_best([(-i,k) for k,i in room['ice_eligible'].items() if k not in room['exp64']])
            arms = {mode:layered(room,grouped.get(f'{mode}/{mid}')) for mode in MODES}
            ice = modified_tail(room['exp64'],leading_ice if all(arm['all_scored'] for arm in arms.values()) else None)
            if any(not arm['all_scored'] for arm in arms.values()):
                arms = {mode:layered(room,None) for mode in MODES}
            policies[panel][mid] = dict(exp64=room['exp64'],ice_only=ice,window=room['window'],**arms)
    seal(HERE/'blind.json',policies)
    seal(HERE/'prediction_freeze.json',dict(blind=digest(HERE/'blind.json'),score=digest(HERE/'score_freeze.json'),code=digest(Path(__file__))))


def evaluate():
    path = HERE/'blind.json'
    receipt = read(HERE/'prediction_freeze.json')
    if digest(path)!=receipt['blind'] or digest(Path(__file__))!=receipt['code']:
        raise ValueError('Blind V8 predictions changed')
    blind = read(path)
    names = ['actual_head','donor_head','actual_tail','donor_tail','ice_only']
    outcomes, records = {},[]
    for panel,(source,_) in PANELS.items():
        gold_path = ROOT/source/'labels.json'
        labels = {r['molecule_id']:r for r in read(gold_path)}
        coverage = Counter()
        for mid,votes in blind[panel].items():
            truth = labels[mid]['truth_metric_key']
            native = votes['exp64']
            row = dict(panel=panel,mid=mid,name=labels[mid]['name'],base_rank=rank(native,truth))
            for mode in MODES:
                result = votes[mode]
                coverage[f'{mode}_complete'] += result['all_scored']
                row[f'{mode}_full'] = result['full'].get(truth,0)
                for method in ('head','tail'):
                    row[f'{mode}_{method}'] = rank(result[method],truth)
                    row[f'{mode}_{method}_change'] = result[method]!=native
            coverage['fresh_window'] += votes['window']
            row['ice_only'] = rank(votes['ice_only'],truth)
            row['ice_only_change'] = votes['ice_only']!=native
            records.append(row)
        outcomes[panel] = dict(coverage=dict(coverage),labels=digest(gold_path))
    all_rows = pd.DataFrame(records)
    for panel,table in [*all_rows.groupby('panel'),('all',all_rows)]:
        results = {}
        for arm in names:
            rows = pd.DataFrame(dict(original_rank=table.base_rank,final_rank=table[arm],insertions=table[arm+'_change']))
            m = summarize(rows)
            m['first_gained'] = int((rows.original_rank.ne(1)&rows.final_rank.eq(1)).sum())
            m['first_lost'] = int((rows.original_rank.eq(1)&rows.final_rank.ne(1)).sum())
            results[arm] = m
        for method in ('head','tail'):
            rows = pd.DataFrame(dict(original_rank=table['donor_'+method],final_rank=table['actual_'+method],
                                     insertions=(table['donor_'+method+'_change']|table['actual_'+method+'_change'])))
            results['real_minus_donor_'+method] = summarize(rows)
        outcomes.setdefault(panel,{})['variants'] = results
        outcomes[panel]['forward_rank'] = {mode:dict(top1=int(table[mode+'_full'].eq(1).sum()),
                                                   top25=int(table[mode+'_full'].between(1,25).sum()),
                                                   mrr25=float((1/table[mode+'_full'].where(table[mode+'_full'].between(1,25),np.inf)).mean()))
                                           for mode in MODES}
        print(panel,{n:round(m['delta_mrr'],6) for n,m in results.items()},flush=True)
    all_rows.to_csv(HERE/'paired.csv',index=False)
    seal(HERE/'results.json',dict(freeze=digest(HERE/'prediction_freeze.json'),panels=outcomes))


if __name__=='__main__':
    {'prepare':preflight,'score':score,'seal_scores':lambda:score(reuse=True),
     'decide':decide,'evaluate':evaluate}[sys.argv[1]]()
