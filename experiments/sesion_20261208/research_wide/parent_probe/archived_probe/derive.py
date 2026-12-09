"""Generador propio de derivados de un paso (linea A, prueba de extremo a extremo). Ver PROTOCOL.txt.

Para un padre y un paso de formula (grupo, signo) devuelve las estructuras que resultan de agregar (signo +1) o quitar
(signo -1) ese grupo con reglas quimicas simples escritas a priori. Solo se conservan los productos en un solo fragmento
cuya formula es exactamente la del padre mas o menos el grupo. No usa nada de la consulta.

    derivatives(mol_padre, nombre, signo) -> {inchikey14: smiles}
"""
import sys
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors

RDLogger.DisableLog('rdApp.*')
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'parent_evidence_g0_20261205'))
import lib as L  # noqa: E402

MAXP = 4000
OH, NH, NAR, CH, CAR = '[OX2H1:1]', '[NX3;!H0:1]', '[nH1:1]', '[#6;!H0:1]', '[c;!H0:1]'


class Rx:
    """Regla como SMARTS de reaccion de un reactivo y un producto."""
    def __init__(self, smarts):
        self.smarts = smarts
        self.rxn = AllChem.ReactionFromSmarts(smarts)
        assert self.rxn.GetNumReactantTemplates() == 1 and self.rxn.GetNumProductTemplates() == 1, smarts

    def __call__(self, mol):
        out = []
        for prods in self.rxn.RunReactants((mol,), maxProducts=MAXP):
            out.append(Chem.Mol(prods[0]))
        return out


def attach(frag, hosts=(OH,)):
    """Reglas que unen `frag` (SMILES que empieza en el atomo de union) a cada tipo de atomo anfitrion con H."""
    rules = []
    for h in hosts:
        if h == NAR:
            rules.append(Rx(f'{h}>>[nH0:1]{frag}'))
        else:
            sym = {OH: 'O', NH: 'N', CH: '#6', CAR: 'c'}[h]
            rules.append(Rx(f'{h}>>[{sym}:1]{frag}'))
    return rules


def hydrolyze_ring(mol):
    """+H2O: abre lactonas, anhidridos ciclicos y lactamas (rompe el enlace C(=O)-X del anillo y pone OH en el C)."""
    out = []
    patt = Chem.MolFromSmarts('[CX3](=[OX1])-;@[OX2,NX3]')
    for c, _, x in mol.GetSubstructMatches(patt):
        em = Chem.RWMol(mol)
        em.RemoveBond(c, x)
        o = em.AddAtom(Chem.Atom(8)); em.AddBond(c, o, Chem.BondType.SINGLE)
        out.append(em.GetMol())
    return out


def lactonize(mol):
    """-H2O: cierra un acido con un hidroxilo (o un N-H) de la misma molecula en anillos de 5 a 7."""
    out = []
    acids = mol.GetSubstructMatches(Chem.MolFromSmarts('[CX3](=[OX1])[OX2H1]'))
    donors = [m[0] for m in mol.GetSubstructMatches(Chem.MolFromSmarts('[OX2H1;!$(O-C=O)]'))]
    donors += [m[0] for m in mol.GetSubstructMatches(Chem.MolFromSmarts('[NX3;!H0;!$(N-C=O)]'))]
    if not acids or not donors:
        return out
    dm = Chem.GetDistanceMatrix(mol)
    for c, _, oh in acids:
        for d in donors:
            if 4 <= dm[c][d] <= 6:
                em = Chem.RWMol(mol)
                em.AddBond(c, d, Chem.BondType.SINGLE)
                em.RemoveAtom(oh)
                out.append(em.GetMol())
    return out


def reduce_heteroaromatic(mol):
    """+H2: satura un doble enlace C=C de un anillo aromatico con heteroatomo (flavona -> flavanona, cumarina, indol)."""
    out = []
    km = Chem.Mol(mol)
    try:
        Chem.Kekulize(km, clearAromaticFlags=True)
    except Exception:
        return out
    ri = mol.GetRingInfo()
    hetero_rings = [set(r) for r in ri.AtomRings() if any(mol.GetAtomWithIdx(i).GetAtomicNum() != 6 for i in r)]
    for b in km.GetBonds():
        if b.GetBondType() != Chem.BondType.DOUBLE:
            continue
        a, c = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        ob = mol.GetBondWithIdx(b.GetIdx())
        if not ob.GetIsAromatic() or ri.NumBondRings(b.GetIdx()) != 1:
            continue
        if km.GetAtomWithIdx(a).GetAtomicNum() != 6 or km.GetAtomWithIdx(c).GetAtomicNum() != 6:
            continue
        if not any(a in r and c in r for r in hetero_rings):
            continue
        em = Chem.RWMol(km)
        em.GetBondBetweenAtoms(a, c).SetBondType(Chem.BondType.SINGLE)
        out.append(em.GetMol())
    return out


def _acyl(frag_add, patt_rem, amide=True):
    add = attach(frag_add, (OH, NH) if amide else (OH,))
    rem = [Rx(f'[#8,#7:1]-{patt_rem}>>[*:1]')]
    return add, rem


def _sugar(frag, patts, c_glyc=False):
    add = attach(frag, (OH, CAR) if c_glyc else (OH,))
    rem = [Rx(f'[#8,#6:1]-{p}>>[*:1]') for p in patts]
    return add, rem


ADD, REM = {}, {}

ADD['metilo'] = attach('C', (OH, NH, NAR, CH)) + [Rx('[#6:1]-;!@[#6:2]>>[#6:1]C[#6:2]')]
REM['metilo'] = [Rx('[#8,#7,#6,#16:1]-[CH3]>>[*:1]'), Rx('[n:1]-[CH3]>>[nH:1]'), Rx('[*:1]-[CH2;!R]-[*:2]>>[*:1]-[*:2]')]

ADD['hidroxilo'] = attach('O', (CH,)) + [Rx('[NX3;H0;!$(N-[#6]=[O,S,N]);!$(N-[O,N,S]):1]>>[N+:1][O-]'), Rx('[nX2:1]>>[n+:1][O-]'),
                                         Rx('[C:1]=[C:2]>>[C:1]1[C:2]O1'), Rx('[SX2:1]>>[S:1]=O')]
REM['hidroxilo'] = [Rx('[#6:1]-[OX2H1]>>[#6:1]'), Rx('[N+:1]-[O-]>>[N+0:1]'), Rx('[n+:1]-[O-]>>[n+0:1]'),
                    Rx('[C:1]1[C:2]O1>>[C:1]=[C:2]'), Rx('[SX3:1]=O>>[S:1]')]

ADD['H2'] = [Rx('[C:1]=[C:2]>>[C:1]-[C:2]'), Rx('[CX3;!$(C-[O,N,S]):1]=[OX1:2]>>[C:1]-[O:2]'), Rx('[C:1]=[N:2]>>[C:1]-[N:2]'),
             Rx('[C:1]#[C:2]>>[C:1]=[C:2]'), reduce_heteroaromatic]
REM['H2'] = [Rx('[C;!H0:1]-[C;!H0:2]>>[C:1]=[C:2]'), Rx('[C;!H0:1]-[OX2H1:2]>>[C:1]=[O:2]')]

ADD['H2O'] = [Rx('[C:1]=[C:2]>>[C:1]-[C:2]O'), Rx('[C:1]1[C:2]O1>>[C:1](O)-[C:2]O'), hydrolyze_ring]
REM['H2O'] = [Rx('[C;!H0:1]-[C:2]-[OX2H1]>>[C:1]=[C:2]'), lactonize]

ADD['acetilo'] = attach('C(C)=O', (OH, NH, CAR))
REM['acetilo'] = [Rx('[#8,#7:1]-C(=O)[CH3]>>[*:1]'), Rx('[c:1]-C(=O)[CH3]>>[c:1]')]

ADD['hexosa'], REM['hexosa'] = _sugar('C1OC(CO)C(O)C(O)C1O',
                                      ['[CH1]1-O-[CH1](-[CH2]-[OX2H1])-[CH1](-[OX2H1])-[CH1](-[OX2H1])-[CH1]-1-[OX2H1]'], c_glyc=True)
ADD['desoxihexosa'], REM['desoxihexosa'] = _sugar('C1OC(C)C(O)C(O)C1O',
                                                  ['[CH1]1-O-[CH1](-[CH3])-[CH1](-[OX2H1])-[CH1](-[OX2H1])-[CH1]-1-[OX2H1]'])
ADD['pentosa'], REM['pentosa'] = _sugar('C1OCC(O)C(O)C1O', ['[CH1]1-O-[CH2]-[CH1](-[OX2H1])-[CH1](-[OX2H1])-[CH1]-1-[OX2H1]',
                                                           '[CH1]1-O-[CH1](-[CH2]-[OX2H1])-[CH1](-[OX2H1])-[CH1]-1-[OX2H1]'])
ADD['pentosa'] += attach('C1OC(CO)C(O)C1O', (OH,))
ADD['glucuronido'], REM['glucuronido'] = _sugar('C1OC(C(=O)O)C(O)C(O)C1O',
                                                ['[CH1]1-O-[CH1](-C(=O)-[OX2H1])-[CH1](-[OX2H1])-[CH1](-[OX2H1])-[CH1]-1-[OX2H1]'])

ADD['prenilo'] = attach('CC=C(C)C', (OH, CAR, NAR)) + attach('C(C)(C)C=C', (CAR,)) + [Rx('[CH3:1]>>[C:1]CC=C(C)C')]
REM['prenilo'] = [Rx('[#8,#6,#7:1]-[CH2]-[CH1]=C([CH3])[CH3]>>[*:1]'), Rx('[c:1]-C([CH3])([CH3])-[CH1]=[CH2]>>[c:1]')]

ADD['CO2'] = attach('C(=O)O', (CH,))
REM['CO2'] = [Rx('[#6:1]-C(=O)[OX2H1]>>[#6:1]')]

ADD['CH2O'] = attach('OC', (CH,)) + attach('CO', (CH,))
REM['CH2O'] = [Rx('[#6:1]-[OX2]-[CH3]>>[#6:1]'), Rx('[#6:1]-[CH2]-[OX2H1]>>[#6:1]')]

ADD['malonilo'], REM['malonilo'] = _acyl('C(=O)CC(=O)O', 'C(=O)-[CH2]-C(=O)-[OX2H1]', amide=False)
ADD['galoilo'], REM['galoilo'] = _acyl('C(=O)c1cc(O)c(O)c(O)c1', 'C(=O)-c1cc([OX2H1])c([OX2H1])c([OX2H1])c1', amide=False)
ADD['cafeoilo'], REM['cafeoilo'] = _acyl('C(=O)C=Cc1ccc(O)c(O)c1', 'C(=O)-[CH1]=[CH1]-c1ccc([OX2H1])c([OX2H1])c1')
ADD['cumaroilo'], REM['cumaroilo'] = _acyl('C(=O)C=Cc1ccc(O)cc1', 'C(=O)-[CH1]=[CH1]-c1ccc([OX2H1])cc1')
ADD['feruloilo'], REM['feruloilo'] = _acyl('C(=O)C=Cc1ccc(O)c(OC)c1', 'C(=O)-[CH1]=[CH1]-c1ccc([OX2H1])c(O[CH3])c1')
_a, _r = _acyl('C(=O)C=Cc1ccc(OC)c(O)c1', 'C(=O)-[CH1]=[CH1]-c1ccc(O[CH3])c([OX2H1])c1')
ADD['feruloilo'] += _a; REM['feruloilo'] += _r

ADD['SO3'] = attach('S(=O)(=O)O', (OH,))
REM['SO3'] = [Rx('[#8:1]-S(=O)(=O)-[OX2H1]>>[*:1]')]

ADD['etilo'] = attach('CC', (OH, NH, CH)) + [Rx('[#6:1]-;!@[#6:2]>>[#6:1]CC[#6:2]')]
REM['etilo'] = [Rx('[#8,#7,#6:1]-[CH2]-[CH3]>>[*:1]'), Rx('[*:1]-[CH2;!R]-[CH2;!R]-[*:2]>>[*:1]-[*:2]')]

ADD['CO'] = attach('C=O', (OH, NH, CH))
REM['CO'] = [Rx('[#8,#7,#6:1]-[CH1]=O>>[*:1]')]

ADD['NH'] = attach('N', (CH,))
REM['NH'] = [Rx('[#6:1]-[NX3H2]>>[#6:1]')]

GROUPS = {name: grp for name, sign, grp, gm in L.edit_table() if sign > 0}
assert set(GROUPS) == set(ADD) == set(REM), (sorted(set(GROUPS) ^ set(ADD)), sorted(set(GROUPS) ^ set(REM)))


def derivatives(mol, name, sign):
    """{inchikey14: smiles} de los productos validos de aplicar el paso (name, sign) al padre `mol`."""
    out = {}
    if mol is None:
        return out
    fp = L.parse_formula(rdMolDescriptors.CalcMolFormula(mol))
    grp = GROUPS[name]
    for rule in (ADD if sign > 0 else REM)[name]:
        try:
            prods = rule(mol)
        except Exception:
            continue
        for p in prods:
            try:
                Chem.SanitizeMol(p)
            except Exception:
                continue
            if len(Chem.GetMolFrags(p)) != 1:
                continue
            smi = Chem.MolToSmiles(p)
            m2 = Chem.MolFromSmiles(smi)
            if m2 is None:
                continue
            if not L.formula_step(L.parse_formula(rdMolDescriptors.CalcMolFormula(m2)), fp, grp, sign):
                continue
            key = Chem.MolToInchiKey(m2)
            if key:
                out.setdefault(key[:14], Chem.MolToSmiles(m2))
    return out


def self_test():
    """Casos minimos: cada par (padre, paso) debe producir la estructura esperada."""
    cases = [('Oc1ccccc1', 'metilo', 1, 'COc1ccccc1'), ('COc1ccccc1', 'metilo', -1, 'Oc1ccccc1'),
             ('c1ccc2[nH]ccc2c1', 'metilo', 1, 'Cn1ccc2ccccc21'), ('Cn1ccc2ccccc21', 'metilo', -1, 'c1ccc2[nH]ccc2c1'),
             ('CCCC(=O)O', 'metilo', 1, 'CCCCC(=O)O'), ('CCCCC(=O)O', 'metilo', -1, 'CCCC(=O)O'),
             ('c1ccccc1', 'hidroxilo', 1, 'Oc1ccccc1'), ('Oc1ccccc1', 'hidroxilo', -1, 'c1ccccc1'),
             ('C=CC', 'hidroxilo', 1, 'CC1CO1'), ('CN(C)C', 'hidroxilo', 1, 'C[N+](C)(C)[O-]'),
             ('O=c1cc(-c2ccccc2)oc2ccccc12', 'H2', 1, 'O=C1CC(c2ccccc2)Oc2ccccc21'),
             ('O=C1CC(c2ccccc2)Oc2ccccc21', 'H2', -1, 'O=c1cc(-c2ccccc2)oc2ccccc12'),
             ('CC(=O)C', 'H2', 1, 'CC(O)C'), ('CC(O)C', 'H2', -1, 'CC(=O)C'), ('C=CCO', 'H2', 1, 'CCCO'),
             ('O=C1CCCO1', 'H2O', 1, 'OCCCC(=O)O'), ('OCCCC(=O)O', 'H2O', -1, 'O=C1CCCO1'), ('CC(O)CC', 'H2O', -1, 'CC=CC'),
             ('Oc1ccccc1', 'acetilo', 1, 'CC(=O)Oc1ccccc1'), ('CC(=O)Oc1ccccc1', 'acetilo', -1, 'Oc1ccccc1'),
             ('Oc1ccccc1', 'hexosa', 1, 'OCC1OC(Oc2ccccc2)C(O)C(O)C1O'), ('OCC1OC(Oc2ccccc2)C(O)C(O)C1O', 'hexosa', -1, 'Oc1ccccc1'),
             ('Oc1ccccc1', 'desoxihexosa', 1, 'CC1OC(Oc2ccccc2)C(O)C(O)C1O'), ('CC1OC(Oc2ccccc2)C(O)C(O)C1O', 'desoxihexosa', -1, 'Oc1ccccc1'),
             ('Oc1ccccc1', 'pentosa', 1, 'OC1COC(Oc2ccccc2)C(O)C1O'), ('OC1COC(Oc2ccccc2)C(O)C1O', 'pentosa', -1, 'Oc1ccccc1'),
             ('Oc1ccccc1', 'glucuronido', 1, 'O=C(O)C1OC(Oc2ccccc2)C(O)C(O)C1O'), ('O=C(O)C1OC(Oc2ccccc2)C(O)C(O)C1O', 'glucuronido', -1, 'Oc1ccccc1'),
             ('Oc1ccccc1', 'prenilo', 1, 'CC(C)=CCOc1ccccc1'), ('CC(C)=CCc1ccccc1O', 'prenilo', -1, 'Oc1ccccc1'),
             ('c1ccccc1', 'CO2', 1, 'O=C(O)c1ccccc1'), ('O=C(O)c1ccccc1', 'CO2', -1, 'c1ccccc1'),
             ('c1ccccc1', 'CH2O', 1, 'COc1ccccc1'), ('COc1ccccc1', 'CH2O', -1, 'c1ccccc1'), ('OCc1ccccc1', 'CH2O', -1, 'c1ccccc1'),
             ('OCC', 'malonilo', 1, 'CCOC(=O)CC(=O)O'), ('CCOC(=O)CC(=O)O', 'malonilo', -1, 'OCC'),
             ('OCC', 'galoilo', 1, 'CCOC(=O)c1cc(O)c(O)c(O)c1'), ('CCOC(=O)c1cc(O)c(O)c(O)c1', 'galoilo', -1, 'OCC'),
             ('OCC', 'cafeoilo', 1, 'CCOC(=O)C=Cc1ccc(O)c(O)c1'), ('CCOC(=O)C=Cc1ccc(O)c(O)c1', 'cafeoilo', -1, 'OCC'),
             ('OCC', 'cumaroilo', 1, 'CCOC(=O)C=Cc1ccc(O)cc1'), ('CCOC(=O)C=Cc1ccc(O)cc1', 'cumaroilo', -1, 'OCC'),
             ('OCC', 'feruloilo', 1, 'CCOC(=O)C=Cc1ccc(O)c(OC)c1'), ('CCOC(=O)C=Cc1ccc(O)c(OC)c1', 'feruloilo', -1, 'OCC'),
             ('NCCc1ccc(O)cc1', 'feruloilo', 1, 'COc1cc(C=CC(=O)NCCc2ccc(O)cc2)ccc1O'),
             ('Oc1ccccc1', 'SO3', 1, 'O=S(=O)(O)Oc1ccccc1'), ('O=S(=O)(O)Oc1ccccc1', 'SO3', -1, 'Oc1ccccc1'),
             ('Oc1ccccc1', 'etilo', 1, 'CCOc1ccccc1'), ('CCOc1ccccc1', 'etilo', -1, 'Oc1ccccc1'), ('CCCCCC(=O)O', 'etilo', -1, 'CCCC(=O)O'),
             ('c1ccccc1', 'CO', 1, 'O=Cc1ccccc1'), ('O=Cc1ccccc1', 'CO', -1, 'c1ccccc1'),
             ('c1ccccc1', 'NH', 1, 'Nc1ccccc1'), ('Nc1ccccc1', 'NH', -1, 'c1ccccc1')]
    bad = []
    for parent, name, sign, want in cases:
        got = derivatives(Chem.MolFromSmiles(parent), name, sign)
        k = Chem.MolToInchiKey(Chem.MolFromSmiles(want))[:14]
        if k not in got:
            bad.append((parent, name, sign, want, len(got)))
    return len(cases), bad


if __name__ == '__main__':
    n, bad = self_test()
    for b in bad:
        print('FALLA', b)
    print(f'autoprueba del generador: {n - len(bad)} de {n} casos')
    sys.exit(1 if bad else 0)
