# E9 postprocessing: one fixed, bounded change after the original V29 fusion.
import importlib.util as _iu
_spec=_iu.spec_from_file_location('e9_evidence','/kaggle/working/e9_evidence.py')
_ev=_iu.module_from_spec(_spec);_spec.loader.exec_module(_ev)
_before=pd.read_csv('submission.csv');_before.to_csv('submission_v29_control.csv',index=False)
_rows=[];_diag=[];_canary=[]
_byid={str(mid):sub for mid,sub in te.groupby('molecule_id',sort=False)}
for _r in _before.itertuples():
    _mid=str(_r.molecule_id);_smis=_r.smiles.split(';');_sub=_byid.get(_mid)
    if _sub is None:
        _rows.append((_r.molecule_id,_r.smiles));continue
    _spectra=[dict(mz=r.ms2_mzs,it=r.ms2_normalized_intensities,adduct=r.adduct,prec=float(r.precursor_mz)) for r in _sub.itertuples()]
    _lib=BASE.get(_r.molecule_id,([],[],0.))[2]
    _new,_detail=_ev.rerank(_smis,_spectra,_lib)
    if len(_canary)<2:
        _forced,_proof=_ev.rerank(_smis,_spectra,_lib,force=True)
        _canary.append(dict(molecule_id=_mid,**_proof))
    assert sorted(_new)==sorted(_smis) and _new[10:]==_smis[10:]
    _diag.append(dict(molecule_id=_mid,lib_max=float(_lib),changed=_new!=_smis,**_detail))
    _rows.append((_r.molecule_id,';'.join(_new)))
pd.DataFrame(_rows,columns=['molecule_id','smiles']).to_csv('submission.csv',index=False)
json.dump(_diag,open('e9_diagnostics.json','w'),indent=2)
json.dump(_canary,open('e9_canary.json','w'),indent=2)
assert any(any(v is not None for v in c.get('scores',{}).values()) for c in _canary), 'E9_CANARY_NO_CANDIDATE_EVIDENCE'
json.dump(dict(status='PASS',changed=sum(r['changed'] for r in _diag),evaluated=len(_diag),weight=.20,two_cut_weight=.6),open('e9_validation.json','w'),indent=2)
print('E9_FINAL',len(_diag),sum(r['changed'] for r in _diag),flush=True)
