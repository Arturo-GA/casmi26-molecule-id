"""End-to-end synthetic harness test. Never touches R23 cases, decisions or answers."""
import contextlib,copy,io,json,uuid
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import harness as h

def main():
    original=h.HERE;root=original/'checks/harness_synthetic';root.mkdir(parents=True,exist_ok=True)
    fixture=root/('synthetic_'+uuid.uuid4().hex[:12]);fixture.mkdir();h.HERE=fixture
    try:
        ids=[f'FIXTURE{i:03d}' for i in range(100)];h.save(fixture/'query_ids.json',ids)
        outputs=fixture/'outputs';out=outputs/'teacher_features';(out/'inputs').mkdir(parents=True)
        smiles=['CCC','CCO','CCCC'];molecules=[dict(smiles=s,canonical=s,supported=True,reason=None) for s in smiles]
        h.save(out/'inputs/molecules.json',molecules);np.savez(out/'inputs/fragments.npz',mass=np.array([44.0626,46.0419,58.0783]),cuts=np.array([0,0,0]),mask=np.array([7,7,15]),offsets=np.arange(4))
        view=dict(adduct='[M+H]+',precursor=47.0492,energy=20.,mz=[29.039,31.018,45.034],amplitude=[1.,.4,.2])
        h.save(out/'bundle_index.json',[dict(molecule_id=mid,smiles=smiles,views=[view]) for mid in ids]);np.savez(out/'bundle_features.npz',features=np.zeros((100,25,12)))
        h.save(outputs/'pipeline_complete.json',dict(status='BASELINE_AND_EVIDENCE_READY'));h.save(outputs/'r10_baseline_integrity.json',dict(status='PASS'))
        (outputs/'r23_baseline.csv').write_text('molecule_id,smiles\n'+''.join(mid+','+';'.join(smiles)+'\n' for mid in ids))
        (fixture/'upload').mkdir();pq.write_table(pa.Table.from_pylist([dict(molecule_id=mid,spectrum_id=mid+'_S',adduct='[M+H]+',precursor_mz=47.0492,ms2_mzs=view['mz'],ms2_normalized_intensities=view['amplitude']) for mid in ids]),fixture/'upload/queries.parquet')
        pq.write_table(pa.Table.from_pylist([dict(molecule_id=mid,metric_key=h.metric_key(s),library_max=.3,neural_score=0.) for mid in ids for s in smiles]),outputs/'neural_candidate_features.parquet')
        with contextlib.redirect_stdout(io.StringIO()):h.pack(outputs)
        assert len(list((fixture/'teacher/dossiers').glob('*.json')))==100
        try:h.evaluate();raise AssertionError('Unblind without freeze was allowed')
        except FileNotFoundError:pass
        assert not (fixture/'unblind_receipt.json').exists()
        packet=h.read(fixture/'teacher/dossiers'/f'{ids[0]}.json')
        d=dict(case_id=ids[0],ranked_prefix=['C02','C01','C03'],individual_review=True,labels_seen=False,confidence=.5,evidence_summary='SYNTHETIC FIXTURE ONLY: deterministic dummy evidence.',rival_comparison='SYNTHETIC FIXTURE ONLY: rival comparison placeholder.',counterevidence='SYNTHETIC FIXTURE ONLY: no claim about real chemistry.',uncertainty='SYNTHETIC FIXTURE ONLY: not a real teacher decision.',observations=[dict(candidate_id='C02',view_id='V1',observation='Synthetic mass observation for software testing only.')])
        h.validate_decision(d,packet);rejects=0
        for field,value in [('ranked_prefix',['C01','C01','C03']),('ranked_prefix',['C02','C01','C99']),('labels_seen',True),('individual_review',False),('confidence',1.1),('uncertainty','')]:
            bad=copy.deepcopy(d);bad[field]=value
            try:h.validate_decision(bad,packet);raise RuntimeError('Invalid teacher record accepted')
            except AssertionError:rejects+=1
        try:h.freeze();raise AssertionError('Incomplete100 decisions accepted')
        except FileNotFoundError:pass
        assert not (fixture/'teacher/final_freeze.json').exists()
        answers={}
        for i,mid in enumerate(ids):
            decision=copy.deepcopy(d);decision['case_id']=mid;h.save(fixture/'teacher/decisions'/f'{mid}.json',decision)
            answers[mid]=dict(key=h.metric_key('CCO' if i<50 else 'CCC' if i<90 else 'B'),scaffold=f'SYNTHETIC_GROUP_{i%7}')
        h.save(fixture/'sealed/answer_key.json',answers);h.save(fixture/'preparation_audit.json',dict(answer_commitment=h.sha(fixture/'sealed/answer_key.json')))
        with contextlib.redirect_stdout(io.StringIO()):h.freeze()
        path=fixture/'teacher/decisions'/f'{ids[0]}.json';original_bytes=path.read_bytes();path.write_bytes(original_bytes+b' ')
        try:h.evaluate();raise RuntimeError('Changed frozen decision accepted')
        except AssertionError:pass
        assert not (fixture/'unblind_receipt.json').exists();path.write_bytes(original_bytes)
        with contextlib.redirect_stdout(io.StringIO()):h.evaluate();h.export_student()
        e=h.read(fixture/'evaluation.json');assert e['baseline']['top1']==40 and e['teacher']['top1']==50 and e['corrected']==50 and e['damaged']==40
        assert e['baseline']['recall25']==90 and e['teacher']['recall25']==90 and abs(e['delta_mrr25']-.05)<1e-12 and not e['signal_gate_pass']
        assert h.read(fixture/'student/export_manifest.json')['training_started'] is False
        report=dict(status='PASS_SYNTHETIC_ONLY',fixture=str(fixture),real_cases_read=0,real_teacher_decisions_created=0,packets_checked=100,invalid_decisions_rejected=rejects,unblind_without_freeze_rejected=True,incomplete_freeze_rejected=True,modified_frozen_decision_rejected=True,metrics_match_known_fixture=True,student_export_only_after_evaluation=True)
        h.save(root/'check.json',report);print(json.dumps(report,indent=2))
    finally:h.HERE=original
if __name__=='__main__':main()
