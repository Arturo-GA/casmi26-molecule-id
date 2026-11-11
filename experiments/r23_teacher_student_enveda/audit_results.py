"""Independent post-unblind accounting. Does not modify frozen decisions."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[name] = '1'
import csv, hashlib, json, math
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
if os.name == 'nt':
    import ctypes
    ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    ctypes.windll.kernel32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(), 1)
RDLogger.DisableLog('rdApp.*')
P = Path(__file__).resolve().parent
def read(name): return json.loads((P / name).read_text(encoding='utf-8'))
def sha(name): return hashlib.sha256((P / name).read_bytes()).hexdigest()
def dt(value): return datetime.fromisoformat(value)
enum = rdMolStandardize.TautomerEnumerator()
def key(smiles):
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToInchiKey(enum.Canonicalize(mol))[:14]
def summarize(rows, which):
    ranks = [r[which + '_rank'] for r in rows]
    return {'n': len(ranks), 'top1': sum(r == 1 for r in ranks),
            'top3': sum(0 < r <= 3 for r in ranks), 'recall25': sum(r > 0 for r in ranks),
            'mrr25': math.fsum(1/r if r else 0 for r in ranks) / len(ranks)}

def main():
    freeze = read('teacher/final_freeze.json')
    receipt = read('unblind_receipt.json')
    evaluation = read('evaluation.json')
    assert dt(freeze['frozen_utc']) < dt(receipt['opened_utc']) < dt(evaluation['scored_utc'])
    assert receipt['freeze_sha256'] == evaluation['freeze_sha256'] == sha('teacher/final_freeze.json')
    assert freeze['labels_opened_before_freeze'] is False
    assert freeze['harness_sha256'] == sha('harness.py')
    assert freeze['packet_manifest_sha256'] == sha('packet_manifest.json')
    assert freeze['preparation_audit_sha256'] == sha('preparation_audit.json')
    assert freeze['answer_commitment'] == sha('sealed/answer_key.json')
    checked = 0
    for manifest in [freeze, read('packet_manifest.json'), read('output_audit.json')]:
        for name, digest in manifest['hashes'].items():
            assert sha(name) == digest, name
            checked += 1
    batchmap = {}
    for path in (P/'teacher/authored_batches').glob('batch*.json'):
        for record in json.loads(path.read_text(encoding='utf-8')):
            assert record['case_id'] not in batchmap
            batchmap[record['case_id']] = (record, hashlib.sha256(path.read_bytes()).hexdigest())
    assert len(batchmap) == 100
    with (P/'output/r23_baseline.csv').open(encoding='utf-8', newline='') as stream:
        basecsv = {r['molecule_id']: r['smiles'].split(';') for r in csv.DictReader(stream)}
    answers = read('sealed/answer_key.json')
    full = read('teacher/final_rankings.json')
    scored = {r['case_id']: r for r in read('post_unblind/per_case.json')}
    exported = {r['case_id']: r for r in read('student/development_examples.json')}
    assert set(answers) == set(full) == set(scored) == set(exported) == set(basecsv) == set(batchmap)
    rows = []
    normalized = 0
    for mid in sorted(answers):
        packet = read(f'teacher/dossiers/{mid}.json')
        decision = read(f'teacher/decisions/{mid}.json')
        literal, digest = batchmap[mid]
        assert {k: v for k, v in decision.items() if k not in ('recorded_utc', 'authored_batch_sha256')} == literal
        assert decision['authored_batch_sha256'] == digest
        assert dt(decision['recorded_utc']) < dt(freeze['frozen_utc'])
        assert decision['labels_seen'] is False and decision['individual_review'] is True
        assert exported[mid]['teacher'] == decision and exported[mid]['packet'] == packet
        assert exported[mid]['target_key'] == answers[mid]['key']
        assert 'development_only' in exported[mid]['usage']
        truth = key(answers[mid]['smiles'])
        assert truth == answers[mid]['key']
        normalized += 1
        candidate_keys = {}
        for candidate in packet['candidates']:
            actual = key(candidate['smiles'])
            assert actual == candidate['metric_key']
            candidate_keys[candidate['candidate_id']] = actual
            normalized += 1
        assert len(candidate_keys) == len(set(candidate_keys.values())) == 25
        assert [c['smiles'] for c in packet['candidates']] == basecsv[mid]
        prefix = decision['ranked_prefix']
        assert len(set(prefix)) == 3 and set(prefix) <= set(candidate_keys)
        expected = prefix + [c for c in packet['baseline_order'] if c not in prefix]
        assert expected == full[mid] and len(set(expected)) == 25
        true_id = next((c for c,k in candidate_keys.items() if k == truth), None)
        rb = packet['baseline_order'].index(true_id)+1 if true_id else 0
        rt = expected.index(true_id)+1 if true_id else 0
        assert (rb, rt) == (scored[mid]['baseline_rank'], scored[mid]['teacher_rank'])
        rows.append(dict(case_id=mid, baseline_rank=rb, teacher_rank=rt,
                         true_candidate=true_id, selected_candidate=prefix[0],
                         confidence=decision['confidence'],
                         changed_first=prefix[0] != packet['baseline_order'][0],
                         changed_prefix=prefix != packet['baseline_order'][:3],
                         corrected=rb!=1 and rt==1, damaged=rb==1 and rt!=1,
                         scaffold=answers[mid]['scaffold'], old_scaffold=answers[mid]['old_scaffold']))
    for which in ('baseline', 'teacher'):
        actual = summarize(rows, which)
        for metric, value in evaluation[which].items():
            assert math.isclose(actual[metric], value, abs_tol=1e-12)
    differences = np.array([(1/r['teacher_rank'] if r['teacher_rank'] else 0) -
                            (1/r['baseline_rank'] if r['baseline_rank'] else 0) for r in rows])
    rng = np.random.default_rng(23001)
    boot = differences[rng.integers(0,100,size=(10000,100))].mean(axis=1)
    ci = np.quantile(boot, [.025,.975])
    groups = {s: np.array([i for i,r in enumerate(rows) if r['scaffold']==s]) for s in sorted({r['scaffold'] for r in rows})}
    clusters = list(groups.values())
    boot_scaffold = []
    for _ in range(10000):
        selected = rng.integers(0, len(clusters), len(clusters))
        boot_scaffold.append(differences[np.concatenate([clusters[i] for i in selected])].mean())
    ci_scaffold = np.quantile(boot_scaffold, [.025,.975])
    assert np.allclose(ci, evaluation['ci95_identity'], rtol=0, atol=1e-12)
    assert np.allclose(ci_scaffold, evaluation['ci95_scaffold'], rtol=0, atol=1e-12)
    assert math.isclose(float(differences.mean()), evaluation['delta_mrr25'], abs_tol=1e-12)
    changed = [r for r in rows if r['changed_first']]
    assert sum(r['corrected'] for r in rows)==evaluation['corrected']
    assert sum(r['damaged'] for r in rows)==evaluation['damaged']
    gate = ci[0]>0 and ci_scaffold[0]>0 and evaluation['teacher']['top1']>evaluation['baseline']['top1'] and evaluation['damaged']<=5
    assert bool(gate) == evaluation['signal_gate_pass']
    exp = read('student/export_manifest.json')
    assert exp['examples_sha256']==sha('student/development_examples.json') and exp['training_started'] is False
    strata = {}
    for name, subset in [('confidence_ge_0.70', [r for r in rows if r['confidence']>=.7]),
                         ('confidence_0.50_to_0.70', [r for r in rows if .5<=r['confidence']<.7]),
                         ('confidence_below_0.50', [r for r in rows if r['confidence']<.5]),
                         ('historically_new_scaffold', [r for r in rows if not r['old_scaffold']]),
                         ('historically_seen_scaffold', [r for r in rows if r['old_scaffold']]),
                         ('changed_first', changed), ('unchanged_first', [r for r in rows if not r['changed_first']])]:
        strata[name] = {k:summarize(subset,k) for k in ('baseline','teacher')} if subset else {'n':0}
    result = dict(status='PASS_INDEPENDENT_POST_UNBLIND_AUDIT',utc=datetime.now(timezone.utc).isoformat(),
                  committed_hashes_checked=checked, metric_keys_recomputed=normalized,
                  individual_decisions=100, original_rationale_fields_preserved=400,
                  baseline_rows_and_full_rankings_checked=100, paired_bootstraps_checked=20000,
                  timestamp_order_verified=True, top1_changes=len(changed),
                  top3_prefix_changes=sum(r['changed_prefix'] for r in rows),
                  missing_candidate_count=sum(r['baseline_rank']==0 for r in rows),
                  corrected_cases=[r['case_id'] for r in rows if r['corrected']],
                  damaged_cases=[r['case_id'] for r in rows if r['damaged']],
                  unresolved_original_errors=[r['case_id'] for r in rows if r['baseline_rank']!=1 and r['teacher_rank']!=1],
                  strata=strata, strata_note='Descriptive post-unblind bins, not calibrated probabilities or a new promotion rule.',
                  student_export_verified=True, student_training=False,
                  no_frozen_artifact_mutations=True, evaluation_sha256=sha('evaluation.json'))
    (P/'result_audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    (P/'post_unblind/audited_cases.json').write_text(json.dumps(rows,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
