import json as _n480_json
from pathlib import Path as _N480_Path
import pandas as _n480_pd
_n480_submission=_N480_Path('/kaggle/working/submission.csv')
if not _n480_submission.is_file():
    raise RuntimeError('portfolio did not produce submission.csv')
_n480_final=_n480_pd.read_csv(_n480_submission,dtype=str,keep_default_na=False)
if list(_n480_final.columns)!=['molecule_id','smiles']:
    raise RuntimeError('final submission columns drift')
if _n480_final.molecule_id.astype(str).tolist()!=_n480_sample_ids.tolist():
    raise RuntimeError('final output order differs from mounted sample submission')
if not _n480_final.molecule_id.is_unique:
    raise RuntimeError('final output molecule IDs are duplicated')
_n480_lists=_n480_final.smiles.astype(str).str.split(';')
_n480_widths=_n480_lists.map(len)
if not _n480_widths.between(1,25).all():
    raise RuntimeError('final candidate-list width invalid')
if not _n480_lists.map(lambda values:all(value.strip() for value in values) and len(values)==len(set(values))).all():
    raise RuntimeError('final candidate list contains blank or duplicate tokens')
_n480_result=_n480_json.loads(_result_path.read_text(encoding='utf-8'))
if N480_EXECUTE_FULL:
    _n480_parent=_n480_pd.read_csv(
        _N480_Path('/kaggle/working/neural480_exact_parent.csv'),
        dtype=str,keep_default_na=False,
    )
    if not _n480_final.smiles.str.split(';').str[0].equals(
        _n480_parent.smiles.str.split(';').str[0]
    ):
        raise RuntimeError('rank one changed')
_n480_result.update({
    'final_schema_audit':'PASS',
    'variant':'n50_control',
    'rows':int(len(_n480_final)),
    'minimum_width':int(_n480_widths.min()),
    'maximum_width':int(_n480_widths.max()),
    'output_id_signature':N480_OUTPUT_ID_SIGNATURE,
    'submission_sha256':_n480_sha(_n480_submission),
    'parent_runtime_guards_restored':True,
    'no_internal_runtime_limits':False,
    'sample_test_id_set_asserted':False,
})
_result_path.write_text(
    _n480_json.dumps(_n480_result,indent=2,sort_keys=True)+'\n',encoding='utf-8'
)
print(_n480_json.dumps(_n480_result,indent=2,sort_keys=True))
