"""Port-preserving terminal replacement. No catalogue, query structure or learned product score."""
import collections,hashlib,importlib.util,json,math,sys
from pathlib import Path
from rdkit import Chem,rdBase
from rdkit.Chem import rdMolDescriptors

ROOT=Path(__file__).resolve().parents[2]
BASE_PATH=ROOT/'experiments/structural_transform_pairs_20261117/census.py'
BASE_SHA='a8924f0c313654b6e35c410738bc02007fead25d5b5a27cd5d1a1df561d7a71a'
assert hashlib.sha256(BASE_PATH.read_bytes()).hexdigest()==BASE_SHA
spec=importlib.util.spec_from_file_location('tg01_cuts',BASE_PATH);cuts=importlib.util.module_from_spec(spec);spec.loader.exec_module(cuts)
sys.path.insert(0,str(ROOT/'tools'));import metric_key
ELECTRON=0.0005485799090441
ADDUCTS={
    '[M+H]+':({1:1},1),'[M-H]-':({1:-1},-1),
    '[M+Na]+':({11:1},1),'[M+K]+':({19:1},1),
    '[M+NH4]+':({7:1,1:4},1),'[M+Cl]-':({17:1},-1),
    '[M+CH2O2-H]-':({6:1,1:1,8:2},-1)}
MAX_ANCHORS=25;MAX_ATTEMPTS=4096;MAX_PRODUCTS=25
PT=Chem.GetPeriodicTable()

class OutsideDomain(ValueError):pass

def digest(value):return hashlib.sha256(value.encode()).hexdigest()

def neutral_inventory(smiles):
    try:parent,mol=cuts.canonical(smiles)
    except Exception as e:raise OutsideDomain('INVALID_SMILES') from e
    if mol is None:raise OutsideDomain('DISCONNECTED_OR_DUMMY')
    if any(a.GetIsotope() for a in mol.GetAtoms()):raise OutsideDomain('EXPLICIT_ISOTOPE')
    if any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):raise OutsideDomain('RADICAL')
    if sum(a.GetFormalCharge() for a in mol.GetAtoms())!=0:raise OutsideDomain('NET_CHARGE')
    mol=Chem.AddHs(mol)
    composition=collections.Counter(a.GetAtomicNum() for a in mol.GetAtoms())
    mass=sum(PT.GetMostCommonIsotopeMass(z)*n for z,n in composition.items())
    assert abs(mass-rdMolDescriptors.CalcExactMolWt(mol))<1e-6
    return parent,dict(composition),mass

def offset(adduct):
    if adduct not in ADDUCTS:raise OutsideDomain('UNKNOWN_ADDUCT')
    delta,charge=ADDUCTS[adduct]
    return sum(PT.GetMostCommonIsotopeMass(z)*n for z,n in delta.items())-charge*ELECTRON

def ion_mz(composition,adduct):
    if adduct not in ADDUCTS:raise OutsideDomain('UNKNOWN_ADDUCT')
    delta,charge=ADDUCTS[adduct];out=dict(composition)
    for z,n in delta.items():out[z]=out.get(z,0)+n
    if any(n<0 for n in out.values()):raise OutsideDomain('NEGATIVE_ION_COMPOSITION')
    return sum(PT.GetMostCommonIsotopeMass(z)*n for z,n in out.items())-charge*ELECTRON

def mass_context(observations):
    if not observations:raise OutsideDomain('NO_PRECURSOR_OBSERVATION')
    checked=[];neutral=[]
    for obs in observations:
        adduct=obs.get('adduct');mz=float(obs.get('precursor_mz',float('nan')))
        if not math.isfinite(mz) or mz<=0:raise OutsideDomain('INVALID_PRECURSOR')
        off=offset(adduct);tolerance=max(.01,1e-5*mz)
        checked.append((adduct,mz,tolerance));neutral.append(mz-off)
    ordered=sorted(neutral);n=len(ordered);median=(ordered[(n-1)//2]+ordered[n//2])/2
    if median<=0 or any(abs(m-median)>tol for m,(_,_,tol) in zip(neutral,checked)):
        raise OutsideDomain('INCONSISTENT_NEUTRAL_MASS')
    return checked,median

def generate(anchors,observations,rules,guard=lambda:None):
    """Ranked anchors are external known structures; product alternatives inherit that rank.

    rules entries: source_variable,target_variable,frequency_train_pairs.
    Returns products plus all abstention/truncation counts; never accepts truth.
    """
    assert rdBase.rdkitVersion=='2026.03.3';cuts.guard=guard
    counts=collections.Counter();products={};attempts=0;truncated=False
    try:checked,_=mass_context(observations)
    except OutsideDomain as e:return {'products':[],'abstention':str(e),'counts':{},'attempts':0,'truncated':False}
    by_source=collections.defaultdict(list)
    for rule in rules:
        if rule['source_variable']==rule['target_variable']:continue
        by_source[rule['source_variable']].append(rule)
    for rank,anchor in enumerate(anchors[:MAX_ANCHORS]):
        guard()
        try:parent,_,_=neutral_inventory(anchor['smiles'])
        except OutsideDomain as e:counts[str(e)]+=1;continue
        anchor_key=metric_key.metric_key(parent)
        if anchor_key is None:counts['ANCHOR_METRIC_UNKNOWN']+=1;continue
        inventory=cuts.describe(parent);candidates=[]
        for core,variable in inventory['decompositions']:
            for rule in by_source.get(variable,()):
                candidates.append(( -rule['frequency_train_pairs'],digest(core+'|'+variable+'|'+rule['target_variable']),core,rule))
        for _,_,core,rule in sorted(candidates,key=lambda r:(r[0],r[1])):
            guard()
            if attempts>=MAX_ATTEMPTS:truncated=True;break
            attempts+=1
            try:
                text=cuts.reconstruct(core,rule['target_variable'])
                product,composition,_=neutral_inventory(text)
            except OutsideDomain as e:counts[str(e)]+=1;continue
            except Exception as e:counts['RECONSTRUCTION_'+type(e).__name__]+=1;continue
            try:errors=[abs(ion_mz(composition,adduct)-mz)/tol for adduct,mz,tol in checked]
            except OutsideDomain as e:counts[str(e)]+=1;continue
            if max(errors)>1:counts['MASS_INCOMPATIBLE']+=1;continue
            key=metric_key.metric_key(product)
            if key is None:counts['PRODUCT_METRIC_UNKNOWN']+=1;continue
            if key==anchor_key:counts['UNCHANGED_IDENTITY']+=1;continue
            score=(rank,max(errors),-rule['frequency_train_pairs'],digest(key+'|'+product))
            candidate={'smiles':product,'metric_key':key,'anchor_rank':rank,
                       'max_normalized_mass_error':max(errors),'frequency_train_pairs':rule['frequency_train_pairs'],
                       'source_variable':rule['source_variable'],'target_variable':rule['target_variable'],'order':score}
            if key not in products or score<products[key]['order']:products[key]=candidate
        if truncated:break
    if len(anchors)>MAX_ANCHORS:counts['ANCHORS_BEYOND_FIXED_25']=len(anchors)-MAX_ANCHORS
    ordered=sorted(products.values(),key=lambda p:p['order']);counts['VALID_PRODUCTS_BEYOND_FIXED_25']=max(0,len(ordered)-MAX_PRODUCTS)
    return {'products':ordered[:MAX_PRODUCTS],'counts':dict(counts),'attempts':attempts,'truncated':truncated,
            'abstention':None if ordered else 'NO_VALID_GENERATED_PRODUCT','product_specific_spectral_score':False}

def synthetic_checks():
    core='[1*]CCCCCCCCCC';va='[1*]O';vb='[1*]N'
    source=cuts.reconstruct(core,va);target=cuts.reconstruct(core,vb)
    assert source==cuts.canonical('CCCCCCCCCCO')[0] and target==cuts.canonical('CCCCCCCCCCN')[0]
    isotope=cuts.reconstruct(core,'[1*][18OH]');assert '[18OH]' in isotope
    _,composition,mass=neutral_inventory(target)
    assert abs(ion_mz(composition,'[M+H]+')-(mass+offset('[M+H]+')))<1e-9
    observations=[{'precursor_mz':ion_mz(composition,a),'adduct':a,'collision_energy_ev':[20.]} for a in ADDUCTS]
    checked,recovered=mass_context(observations);assert len(checked)==7 and abs(recovered-mass)<1e-9
    # Independent formula fixtures for the target C10H23N ion composition.
    assert composition=={6:10,7:1,1:23}
    for a,(delta,z) in ADDUCTS.items():
        expected=(10+delta.get(6,0))*12+(23+delta.get(1,0))*PT.GetMostCommonIsotopeMass(1)
        expected+=(1+delta.get(7,0))*PT.GetMostCommonIsotopeMass(7)
        expected+=sum(n*PT.GetMostCommonIsotopeMass(k) for k,n in delta.items() if k not in (1,6,7))-z*ELECTRON
        assert abs(ion_mz(composition,a)-expected)<1e-9
    rules=[{'source_variable':va,'target_variable':vb,'frequency_train_pairs':2}]
    generated=generate([{'smiles':source}],observations,rules)
    assert len(generated['products'])==1 and generated['products'][0]['smiles']==target
    assert generated==generate([{'smiles':source}],observations,rules)
    assert len(generate([{'smiles':source}]*30,observations,rules)['products'])<=25
    for text,reason in [('C[NH3+]','NET_CHARGE'),('CCO.[Na+]','DISCONNECTED_OR_DUMMY'),('[13CH3]CO','EXPLICIT_ISOTOPE')]:
        try:neutral_inventory(text);raise AssertionError('Expected domain abstention')
        except OutsideDomain as e:assert str(e)==reason
    assert generate([{'smiles':source}],[{'precursor_mz':100.,'adduct':'[M+2H]2+'}],rules)['abstention']=='UNKNOWN_ADDUCT'
    bad=[dict(observations[0]),dict(observations[1])];bad[1]['precursor_mz']+=1.
    assert generate([{'smiles':source}],bad,rules)['abstention']=='INCONSISTENT_NEUTRAL_MASS'
    try:ion_mz({6:1},'[M-H]-');raise AssertionError('Negative hydrogen must abstain')
    except OutsideDomain as e:assert str(e)=='NEGATIVE_ION_COMPOSITION'
    return {'port_reconstruction':True,'isotope_preserved_but_outside_generator_domain':True,
            'seven_adduct_composition_mass':True,'no_hplus_assumption':True,'deterministic_toy_generation':True,
            'charged_salt_isotope_unknown_adduct_and_mass_conflict_abstain':True,'heldout_structures_used':False}
