"""Enumerate one formula-preserving oxygen ring closure or opening from spectral seeds."""
import argparse
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys

import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp03'))
from evaluate_rescues import key

SINGLE, DOUBLE = Chem.BondType.SINGLE, Chem.BondType.DOUBLE
OH = Chem.MolFromSmarts('[OX2H1+0;!$([O]-[C,S,P]=O)]')
ALKENE = Chem.MolFromSmarts('[C+0;!a]=!@[C+0;!a]')
CARBONYL = Chem.MolFromSmarts('[CX3+0;!$([C]([O,N,S])=O)]=[OX1+0]')


def change(mol, oxygen, carbon, partner, opening):
    graph = Chem.RWMol(mol)
    if opening:
        graph.RemoveBond(oxygen, carbon)
    else:
        graph.AddBond(oxygen, carbon, SINGLE)
    graph.GetBondBetweenAtoms(carbon, partner).SetBondType(DOUBLE if opening else SINGLE)
    for idx in (oxygen, carbon, partner):
        atom = graph.GetAtomWithIdx(idx)
        atom.SetNumExplicitHs(0)
        atom.SetNoImplicit(False)
    try:
        Chem.SanitizeMol(graph)
        if len(Chem.GetMolFrags(graph)) == 1:
            return graph.GetMol()
    except (ValueError, RuntimeError):
        pass
    return None


def openings(mol):
    for ring in mol.GetRingInfo().AtomRings():
        if len(ring) not in (5, 6):
            continue
        for pos, oxygen in enumerate(ring):
            donor = mol.GetAtomWithIdx(oxygen)
            if donor.GetAtomicNum() != 8 or donor.GetDegree() != 2 or donor.GetIsAromatic():
                continue
            for carbon in (ring[pos-1], ring[(pos+1) % len(ring)]):
                c = mol.GetAtomWithIdx(carbon)
                if c.GetAtomicNum() != 6 or c.GetIsAromatic() or c.GetHybridization() != Chem.HybridizationType.SP3:
                    continue
                for b in c.GetBonds():
                    n = b.GetOtherAtom(c)
                    if b.GetBondType() != SINGLE or n.GetIdx() == oxygen or n.GetIsAromatic() or n.GetTotalNumHs() == 0:
                        continue
                    if n.GetAtomicNum() == 6:
                        kind = 'alkene_open'
                    elif n.GetAtomicNum() == 8 and n.GetDegree() == 1:
                        kind = 'carbonyl_open'
                    else:
                        continue
                    yield kind, oxygen, carbon, n.GetIdx()


def closures(mol):
    hydroxyls = [x[0] for x in mol.GetSubstructMatches(OH)]
    if not hydroxyls:
        return
    distances = Chem.GetDistanceMatrix(mol)
    for pattern, kind in ((ALKENE, 'alkene_close'), (CARBONYL, 'carbonyl_close')):
        for left, right in mol.GetSubstructMatches(pattern):
            ends = ((left, right), (right, left)) if kind == 'alkene_close' else ((left, right),)
            for carbon, partner in ends:
                for oxygen in hydroxyls:
                    if distances[oxygen, carbon] in (4, 5):
                        yield kind, oxygen, carbon, partner


@lru_cache(maxsize=24000)
def products(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or Chem.GetFormalCharge(mol) != 0 or len(Chem.GetMolFrags(mol)) != 1:
        return {}
    Chem.RemoveStereochemistry(mol)
    formula = rdMolDescriptors.CalcMolFormula(mol)
    original = Chem.MolToSmiles(mol)
    values = defaultdict(set)
    for kind, o, c, p in (*closures(mol), *openings(mol)):
        result = change(mol, o, c, p, kind.endswith('open'))
        if result is not None and rdMolDescriptors.CalcMolFormula(result) == formula:
            value = Chem.MolToSmiles(result)
            if value != original:
                values[value].add(kind)
    return dict(values)


def smoke():
    for label, before, after in [('alkene','Oc1ccccc1CC=C(C)C','CC1(C)CCc2ccccc2O1'),
                                 ('carbonyl','O=CCCCO','OC1CCCO1')]:
        a, b = [Chem.MolToSmiles(Chem.MolFromSmiles(v)) for v in (before, after)]
        assert label+'_close' in products(a).get(b, set()), (label, a, b)
        assert label+'_open' in products(b).get(a, set()), (label, b, a)
    assert not products('CCO') and not products('C1CCCCC1')


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def generate(panel):
    selected = []
    hashes = {}
    for name in ('lotus', 'ice'):
        path = ROOT/'exp01/results/novel'/f'{panel}_{name}_ranked.parquet'
        hashes[path.name] = sha(path)
        rows = pd.read_parquet(path)
        rows = rows[rows.score.gt(0)].copy()
        ranks = rows.groupby('molecule_id').score.rank(method='max', ascending=False)
        selected.append(rows[ranks.le(25)][['molecule_id','smiles']])
    seeds = pd.concat(selected).drop_duplicates()
    records = []
    with rdBase.BlockLogs():
        for mid, smiles in seeds.itertuples(index=False):
            for new, edits in products(smiles).items():
                records.append((mid, smiles, new, '+'.join(sorted(edits))))
    frame = pd.DataFrame(records, columns=['molecule_id','seed_smiles','smiles','edits'])
    mapping = {s:key(s) for s in frame.smiles.unique()}
    frame['metric_key'] = frame.smiles.map(mapping)
    if frame.metric_key.isna().any():
        raise ValueError('Unscorable generated connectivity')
    folder = HERE/'predictions'
    folder.mkdir(exist_ok=True)
    dest = folder/f'{panel}.parquet'
    if dest.exists():
        pd.testing.assert_frame_equal(pd.read_parquet(dest),frame)
    else:
        frame.to_parquet(dest,index=False)
    stamp = dict(panel=panel,seeds=len(seeds),seed_queries=seeds.molecule_id.nunique(),
                 unique_smiles=seeds.smiles.nunique(),generated_distinct=len(mapping),
                 inputs=hashes,code_sha256=sha(Path(__file__)),protocol_sha256=sha(HERE/'PROTOCOL.md'),output_sha256=sha(dest))
    dest.with_suffix('.json').write_text(json.dumps(stamp,indent=2),encoding='utf-8')
    print(json.dumps(stamp),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['smoke','rypar','ciead','myco'])
    arg = parser.parse_args().action
    smoke()
    if arg != 'smoke':
        generate(arg)
