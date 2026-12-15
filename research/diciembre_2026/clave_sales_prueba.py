from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
enum=rdMolStandardize.TautomerEnumerator()
unch=rdMolStandardize.Uncharger()
lfc=rdMolStandardize.LargestFragmentChooser()
def key(s,strip=False,neutral=False):
    m=Chem.MolFromSmiles(s)
    if m is None: return "ILEGIBLE"
    if strip: m=lfc.choose(m)
    if neutral: m=unch.uncharge(m)
    try: return Chem.MolToInchiKey(enum.Canonicalize(m))[:14]
    except Exception: return "FALLA"
pairs=[
 ("acido benzoico","c1ccccc1C(=O)O"),
 ("benzoato de sodio","c1ccccc1C(=O)[O-].[Na+]"),
 ("benzoato anion","c1ccccc1C(=O)[O-]"),
 ("quinina base","COc1ccc2nccc([C@@H](O)[C@H]3C[C@@H]4CCN3C[C@@H]4C=C)c2c1"),
 ("quinina clorhidrato","COc1ccc2nccc([C@@H](O)[C@H]3C[C@@H]4CCN3C[C@@H]4C=C)c2c1.Cl"),
 ("berberina cation","COc1ccc2cc3[n+](cc2c1OC)CCc1cc2OCOc2cc1-3"),
 ("berberina cloruro","COc1ccc2cc3[n+](cc2c1OC)CCc1cc2OCOc2cc1-3.[Cl-]"),
 ("glicina neutra","NCC(=O)O"),
 ("glicina zwitterion","[NH3+]CC(=O)[O-]"),
]
print(f"{'estructura':24s} {'tal cual':15s} {'+ mayor fragmento':17s} {'+ neutralizada':15s}")
for nm,s in pairs:
    print(f"{nm:24s} {key(s):15s} {key(s,strip=True):17s} {key(s,strip=True,neutral=True):15s}")
