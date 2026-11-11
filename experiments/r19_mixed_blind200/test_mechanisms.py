"""Small meaningful non-data tests before development-label calibration."""
from common import *
from exact_formula import composition,heavy_table,similarity,HM,EM,view_score
from retrieve import retrieve,tie
import itertools
tests=[]
# Exact table vs independent exhaustive formulas including hydrogen.
comp=(('C',2),('H',6),('O',1))
for ad in AD:
    tab,why=heavy_table(comp,ad);assert not why
    counts=dict(comp)
    if ad=='[M+H]+':counts['H']+=1
    elif ad=='[M-H]-':counts['H']-=1
    elif ad=='[M+Na]+':counts['Na']=1
    else:counts['H']+=4;counts['N']=1
    from rdkit import Chem
    pt=Chem.GetPeriodicTable();es=list(counts);charge=EM if ad=='[M-H]-' else -EM
    brute=np.array([sum(n*pt.GetMostCommonIsotopeMass(e) for e,n in zip(es,nn))+charge for nn in itertools.product(*[range(counts[e]+1) for e in es])])
    xx=np.r_[brute[::3]+.0003,np.linspace(10,80,21)];delta=np.abs(xx[:,None]-brute).min(1);expected=np.exp(-.5*(delta/np.maximum(.001,xx*2e-6))**2)
    np.testing.assert_allclose(similarity(xx,tab),expected,atol=1e-10);tests.append('exhaustive_composition_'+ad)
# Formula-only signal identical across structural isomers, but B and Si retain exact masses.
assert composition('CCO')==composition('COC')
for smi,element in [('OB(O)c1ccccc1','B'),('C[Si](C)(C)O','Si')]:
    comp=composition(smi);tab,why=heavy_table(comp,'[M+H]+');assert not why
    x=np.array([Chem.GetPeriodicTable().GetMostCommonIsotopeMass(element)+HM-EM]);assert similarity(x,tab)[0]>.999999
tests+=['isomer_formula_equivalence','boron_silicon_exact_masses']
# Retrieval: rounding and dehydrated precursor, without using any real answer.
cat=[dict(smiles='m'+str(i),mass=x) for i,x in enumerate([300.,300.005,318.010564684,400.])];order=np.arange(4);masses=np.array([c['mass'] for c in cat]);rr=retrieve(cat,masses,order,[300.],'synthetic')
assert {c['index'] for c in rr['policies']['R0']['candidates']}=={0}
assert {c['index'] for c in rr['policies']['R2']['candidates']}=={0,1}
assert {c['index'] for c in rr['policies']['R4']['candidates']}=={0,1,2}
tests+=['precursor_rounding_expansion','water_loss_retrieval']
save(HERE/'mechanism_tests.json',dict(status='PASS',tests=tests,labels_read=False,config_sha256=sha(HERE/'technical_config.json')))
print('PASS',len(tests),'mechanism checks')
