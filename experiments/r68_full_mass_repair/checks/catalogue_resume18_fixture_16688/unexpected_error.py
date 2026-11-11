import importlib.util,json,sys
from pathlib import Path
from types import SimpleNamespace
sys.dont_write_bytecode=True
p=Path('C:\\Kaggle\\CASMI 2026\\experiments\\r68_full_mass_repair\\pubchem_catalogue_preflight_v3.py')
s=importlib.util.spec_from_file_location('v3_child',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
original=m.validate_resume
def validate(*args,**kwargs):return original(*args,expected_sha='72cf481cb375d740a4bdcd6cc3bb62ff1f86835e890eef6529b82b69331003b4',**kwargs)
m.validate_resume=validate
def fail(*args,**kwargs):raise RuntimeError('intentional unexpected synthetic fault')
m.inspect_candidate=fail
m.main(SimpleNamespace(payload='C:\\Kaggle\\CASMI 2026\\experiments\\r68_full_mass_repair\\checks\\catalogue_resume18_fixture_16688\\payload',input_root='C:\\Kaggle\\CASMI 2026\\experiments\\r68_full_mass_repair\\checks\\catalogue_diagnostic_fixture_5984\\input',output_root='C:\\Kaggle\\CASMI 2026\\experiments\\r68_full_mass_repair\\checks\\catalogue_resume18_fixture_16688\\unexpected_error',resume_report='C:\\Kaggle\\CASMI 2026\\experiments\\r68_full_mass_repair\\checks\\catalogue_resume18_fixture_16688\\prior18.json',max_seconds=30))
