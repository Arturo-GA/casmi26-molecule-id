"""Compile 12 prespecified literature cards from previously saved PubChem responses."""

import hashlib
import json
import sys
from pathlib import Path
from urllib.parse import quote


HERE = Path(__file__).resolve().parent
R71 = HERE.parent
sys.path.insert(0, str(R71.parent / "r69_fresh_mass_confirmation" / "upload"))
from metric_key import metric_key
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt


# Keep precision as printed. In particular, integer nominal fragments do not
# become high-resolution product masses. The panel was used to nominate names.
PUBLISHED = [
    ("paxilline", ["130", "182"], "https://pmc.ncbi.nlm.nih.gov/articles/PMC3901201/", "paxilline_pubchem.json"),
    ("corydaline", ["192.1", "165.1"], "https://www.mdpi.com/1420-3049/23/8/1925", "corydaline_pubchem.json"),
    ("huperzine A", ["226.12", "210.09"], "https://pmc.ncbi.nlm.nih.gov/articles/PMC3337887/", "huperzine_A_pubchem.json"),
    ("ochratoxin A", ["239", "358"], "https://www.scielo.br/j/qn/a/hrhtR7SntHKkkWYHmB6yp9B/", "ochratoxin_A_pubchem.json"),
    ("herniarin", ["121.065", "103.055", "91.055", "77.039"], "https://doi.org/10.22159/ajpcr.2020.v13i7.38249", "herniarin_pubchem.json"),
    ("harmine", ["198", "170"], "https://www.frontiersin.org/journals/pharmacology/articles/10.3389/fphar.2025.1588105/full", "harmine_pubchem.json"),
    ("enalaprilat", ["206", "160", "117"], "https://www.mdpi.com/2297-8739/12/9/243", "enalaprilat_pubchem.json"),
    ("yohimbine", ["212", "144"], "https://pubmed.ncbi.nlm.nih.gov/21818972/", "analyst_c_external_validations.json"),
    ("catharanthine", ["173.1", "144.1"], "https://pure.mpg.de/rest/items/item_3017812_5/component/file_3017815/content", "A16_catharanthine.json"),
    ("phloretin", ["107.049", "169.049"], "https://camp.bmrb.io/Washington_State_Univ/BML00573", "A18_phloretin.json"),
    ("anisomycin", ["121.1", "206.1", "188.1"], "https://www.scielo.br/pdf/bjps/v54n2/2175-9790-bjps-54-02-e17491.pdf", "A19_anisomycin.json"),
    ("N-p-coumaroyltyramine", ["147", "121"], "https://www.mdpi.com/1420-3049/24/8/1585", "analyst_c_external_validations.json"),
]


def retrieve_copy(name, filename):
    if filename == "analyst_c_external_validations.json":
        path = R71 / "reviews" / filename
        records = json.loads(path.read_bytes())
        entry, = (r for r in records if r["manually_proposed_name"].casefold() == name.casefold())
        return path, entry["response"], entry["url"]
    if filename.endswith("_pubchem.json"):
        path = R71 / "external_sources" / filename
        entry = json.loads(path.read_bytes())
        assert entry["status_code"] == 200
        return path, entry["response"], entry["url"]
    path = R71 / "reviews" / "analyst_b_external" / filename
    url = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/" + quote(name)
           + "/property/CanonicalSMILES,IsomericSMILES,ExactMass,MolecularFormula/JSON")
    return path, json.loads(path.read_bytes()), url


def build():
    cards = []
    for name, products, literature_url, filename in PUBLISHED:
        path, response, structure_url = retrieve_copy(name, filename)
        prop, = response["PropertyTable"]["Properties"]
        smiles = prop["ConnectivitySMILES"]
        mass = float(prop["ExactMass"])
        key = metric_key(smiles)
        assert key and abs(ExactMolWt(Chem.MolFromSmiles(smiles)) - mass) < 0.00001
        for i, a in enumerate(products):
            for b in products[:i]:
                assert abs(float(a) - float(b)) > 1, "Distinct, non-overlapping product windows required"
        cards.append({"name": name, "smiles": smiles, "metric_key": key, "formula": prop["MolecularFormula"],
                      "exact_mass_da": mass, "products_mz_as_published": products,
                      "product_source_url": literature_url, "pubchem_cid": prop["CID"],
                      "structure_source_url": structure_url,
                      "cached_pubchem_response_file_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    assert len(cards) == len({card["metric_key"] for card in cards}) == 12
    result = {"schema": 1, "scope": "Twelve named cards selected after inspecting this panel. "
              "Literature ions fixed before applying rules. Capability demonstration only.", "cards": cards}
    target = HERE / "cards.json"
    if target.exists():
        assert json.loads(target.read_bytes()) == result
    else:
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    build()
