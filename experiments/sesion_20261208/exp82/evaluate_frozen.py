"""Seal every Exp82 decision before measuring top-25 rescues and losses."""

import argparse
from collections import Counter
import json
from math import isfinite

from prepare_inputs import EXP78, HERE, INPUTS, PANELS, ROOT, digest, read
from run_cpu import check_assets, scope
from evaluate import EPS, decision, rank25, summarize
from score import write_json


def seal(entries, allow_partial):
    folder = HERE/'runs'
    work = [q for q in entries if q['ready']]
    wanted = {q['molecule_id'] for q in work}
    completed = {p.stem for p in folder.glob('*.json')}
    if not completed <= wanted:
        raise ValueError('Unexpected result in the Exp82 run directory')
    complete = completed == wanted
    coverage = dict(status='complete' if complete else 'partial', baseline_queries=len(entries),
                    scoring_queries_expected=len(wanted), scoring_queries_completed=len(completed),
                    scoring_queries_pending=len(wanted-completed),
                    candidate_pairs_expected=sum(len(q['candidates']) for q in work),
                    candidate_pairs_requested_by_finished_queries=sum(len(q['candidates']) for q in work if q['molecule_id'] in completed),
                    by_panel={p:dict(expected=sum(q['panel']==p for q in work),
                                     completed=sum(q['panel']==p and q['molecule_id'] in completed for q in work))
                              for p in PANELS})
    write_json(HERE/'progress.json',coverage)
    if not complete and (not allow_partial or not completed):
        print(f'Exp82 partial: {len(completed)}/{len(wanted)} queries scored. Labels stay unopened.',flush=True)
        return None

    hashes, decisions, qc = {}, {}, Counter()
    for entry in entries:
        mid = entry['molecule_id']
        qc['baseline_queries']+=1
        if mid in completed:
            path = folder/f'{mid}.json'
            record = read(path)
            hashes[path.name] = digest(path)
            if any(record.get(k)!=v for k,v in scope(entry).items()):
                raise ValueError(f'Mismatched receipt for {mid}')
            pairs = record['scores']
            missing = {k for k,_,_ in record['failures']}
            if set(pairs)&missing or (set(pairs)|missing)!=set(entry['candidates']):
                raise ValueError(f'Unexpected candidate coverage for {mid}')
            for result in pairs.values():
                if set(result)!= {'real','donor'}:
                    raise ValueError('Unpaired prediction')
                a,b = (result[arm]['cos_sim_0.01'] for arm in ('real','donor'))
                if not all(isfinite(v) and 0<=v<=1+EPS for v in (a,b)):
                    raise ValueError('Invalid FraGNNet cosine')
                qc['paired_candidate_scores']+=1
                qc['different_real_donor']+=abs(a-b)>EPS
                qc['real_nonzero']+=a>EPS
                qc['donor_nonzero']+=b>EPS
            qc['candidate_errors']+=len(missing)
            qc['queries_scored']+=1
        else:
            pairs,missing={},set()
        decisions[mid] = {mode:decision(entry,pairs,mode) for mode in ('real','donor')}
        decisions[mid].update(scored=sorted(pairs),n_failures=len(missing),
                              status=('pending_as_abstention' if entry['ready'] and mid not in completed else entry['reason']),
                              comparable=len(entry['baseline'])==25 and entry['baseline'][-1] in pairs
                              and set(pairs)==set(entry['candidates']) and bool(entry['mass_eligible_omissions']))
        if any(len(d['ranked'])!=len(entry['baseline']) or d['ranked'][:-1]!=entry['baseline'][:-1]
               for d in (decisions[mid]['real'],decisions[mid]['donor'])):
            raise ValueError('A decision modified places 1–24')
    frozen = dict(input_sha256=digest(INPUTS),protocol_sha256=digest(HERE/'PROTOCOL.md'),
                  evaluator_sha256=digest(HERE/'evaluate_frozen.py'),
                  original_decision_sha256=digest(EXP78/'evaluate.py'),scores=hashes,qc=qc,decisions=decisions,
                  coverage=coverage)
    out = HERE if complete else HERE/'partial'/f'{len(completed):03d}_of_{len(wanted):03d}'
    out.mkdir(parents=True,exist_ok=True)
    path = out/'decision_freeze.json'
    if path.is_file():
        if read(path)!=json.loads(json.dumps(frozen)):
            raise ValueError('New decisions differ from the previously sealed decisions')
    else:
        write_json(path,frozen)
    return frozen,out


def outcome(entry,state,label):
    key = label['truth_metric_key']
    row = dict(molecule_id=entry['molecule_id'],panel=entry['panel'],adduct=entry['adduct'],
               name=label.get('name'),truth_metric_key=key,reason=state['status'],tail_status=entry['tail_status'],
               base_rank=rank25(entry['baseline'],key),comparable=state['comparable'],n_failures=state['n_failures'],
               schedule_omission=key in entry['schedule_omissions'],
               eligible_omission=key in entry['mass_eligible_omissions'],
               frozen_truth_omission=key in entry['candidates'] and key not in entry['baseline'],
               scored_truth_omission=key in dict((k,v) for v,k in state['real']['outside']))
    for arm in ('real','donor'):
        selected = state[arm]
        scores = {k:v for v,k in selected['outside']}
        omitted_rank = sum(v>=scores[key]-EPS for v in scores.values()) if key in scores else None
        row[arm] = dict(rank=rank25(selected['ranked'],key),changed=selected['changed'],
                       omission_rank=omitted_rank,omission_top1=key==selected['strict_winner'],
                       inserted=selected['ranked'][-1] if selected['changed'] else None,
                       displaced=entry['baseline'][-1] if selected['changed'] else None)
    return row


def audit_group(rows):
    data = summarize(rows)
    data['oracles'] = dict(baseline_misses=sum(r['base_rank'] is None for r in rows),
                           exp79_ice_omissions=sum(r['schedule_omission'] for r in rows),
                           with_exp78_view_mass_match=sum(r['eligible_omission'] for r in rows),
                           with_eligible_view_and_donor=sum(r['frozen_truth_omission'] for r in rows),
                           scored=sum(r['scored_truth_omission'] for r in rows),
                           completable_tail=sum(r['scored_truth_omission'] and r['comparable'] for r in rows))
    return data


def cases(rows,mode,status):
    results = []
    for r in rows:
        change = (r['base_rank'] is None,r[mode]['rank'] is None)
        if change != ((True,False) if status=='rescued' else (False,True)):
            continue
        results.append({k:r[k] for k in ('panel','molecule_id','name','truth_metric_key','base_rank')}
                       | dict(new_rank=r[mode]['rank'],inserted=r[mode]['inserted'],displaced=r[mode]['displaced']))
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial',action='store_true',help='Seal a separate partial snapshot, leaving pending queries as abstentions')
    args=parser.parse_args()
    check_assets()
    entries = read(INPUTS)['queries']
    current = seal(entries,args.partial)
    if current is None:
        return
    frozen,out = current
    labels, label_hashes = {}, {}
    for panel,(directory, *_ ) in PANELS.items():
        path = ROOT/directory/'labels.json'
        labels[panel] = {r['molecule_id']:r for r in read(path)}
        label_hashes[panel] = digest(path)

    rows = [outcome(q,frozen['decisions'][q['molecule_id']],labels[q['panel']][q['molecule_id']]) for q in entries]
    groups = {'all':rows,'paired_scorer_cohort':[r for r in rows if r['reason']=='scheduled']}
    groups.update({p:[r for r in rows if r['panel']==p] for p in PANELS})
    groups.update({a:[r for r in rows if r['adduct']==a and r['reason']=='scheduled'] for a in ('[M+H]+','[M-H]-')})
    incidents = {mode:{state:cases(rows,mode,state) for state in ('rescued','lost')} for mode in ('real','donor')}
    report = dict(qc=frozen['qc'],coverage=frozen['coverage'],groups={k:audit_group(v) for k,v in groups.items() if v},
                  incidents=incidents,label_hashes=label_hashes,decision_sha256=digest(out/'decision_freeze.json'),rows=rows)
    write_json(out/'results.json',report)

    summary = report['groups']['all']
    ceiling = summary['oracles']
    lines = ['# Exp82. FraGNNet sobre el repertorio completo de omisiones', '',
             f"Se analizaron {summary['queries']} consultas con {ceiling['baseline_misses']} omisiones reales de Exp64. "
             f"El conjunto de Exp79 contenía {ceiling['exp79_ice_omissions']} verdades omitidas. "
             f"Tras el filtro de vista, masa y donante quedaron {ceiling['with_eligible_view_and_donor']}. "
             f"FraGNNet puntuó {ceiling['scored']} y la regla de la plaza 25 podía alcanzar como máximo {ceiling['completable_tail']}.",
             '', '| Brazo | Cambios | Rescates | Pérdidas | ΔMRR@25 |', '| --- | ---: | ---: | ---: | ---: |']
    if frozen['coverage']['status']=='partial':
        coverage=frozen['coverage']
        lines[2:2]=[f"**Corte parcial.** {coverage['scoring_queries_completed']}/{coverage['scoring_queries_expected']} consultas puntuadas. "
                    f"Las {coverage['scoring_queries_pending']} pendientes conservan Exp64 en ambos brazos.",'']
    for arm,value in (('Real',summary['real']),('Donante',summary['donor'])):
        lines.append(f"| {arm} | {value['changed']} | {value['rescued']} | {value['lost']} | {value['delta_mrr']:+.6f} |")
    for arm,label in (('real','Real'),('donor','Donante')):
        for status,word in (('rescued','rescates'),('lost','pérdidas')):
            found=incidents[arm][status]
            if found:
                lines.extend(['',f'**{label}, {word}**', ''])
                lines.extend(f"- {r['name'] or r['truth_metric_key']} ({r['panel']}, {r['molecule_id']})" for r in found)
    lines.extend(['','[Resultados por panel y consulta](results.json) · [Decisiones ciegas selladas](decision_freeze.json)'])
    (out/'RESUMEN.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(summary,flush=True)


if __name__=='__main__':
    main()
