"""Validate manually named chemical hypotheses; never read answer files or rank."""
import json,urllib.parse,urllib.request,time,hashlib
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import Descriptors,rdMolDescriptors

R=Path(__file__).resolve().parent
P=R.parent/'packets'
def key(s):
    m=Chem.MolFromSmiles(s)
    if not m: return None
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)

hypotheses=[('A28','N-p-coumaroyltyramine'),('A30','allocryptopine'),('A31','papaverine'),('A33','ononin'),('A35','yohimbine'),('A36','cefaclor'),('A38','zeatin'),('A40','reserpine')]
out=[]
for case,name in hypotheses:
    url='https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/'+urllib.parse.quote(name)+'/property/ConnectivitySMILES,MolecularFormula,ExactMass,InChIKey/JSON'
    r={'case_id':case,'manually_proposed_name':name,'url':url,'retrieved_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    try:
        raw=urllib.request.urlopen(url,timeout=30).read()
        r['response_sha256']=hashlib.sha256(raw).hexdigest()
        r['response']=json.loads(raw)
        props=r['response']['PropertyTable']['Properties'][0]
        s=props['ConnectivitySMILES']
        m=Chem.MolFromSmiles(s)
        x=json.loads((P/(case+'.json')).read_text(encoding='utf-8'))
        r['rdkit_formula']=rdMolDescriptors.CalcMolFormula(m)
        r['rdkit_exact_mass']=Descriptors.ExactMolWt(m)
        neutral=x['mass_inference']['neutral_mass_median_from_observed_precursor_da']
        r['mass_error_ppm']=(r['rdkit_exact_mass']-neutral)/neutral*1e6
        r['same_nonstereo_connectivity_candidate_ids']=[c['candidate_id'] for c in x['candidates'] if key(c['smiles'])==key(s)]
    except Exception as e:
        r['error']=str(e)
    out.append(r)
    print(json.dumps({k:v for k,v in r.items() if k!='response'},ensure_ascii=False))
    time.sleep(.3)
(R/'analyst_c_external_validations.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
