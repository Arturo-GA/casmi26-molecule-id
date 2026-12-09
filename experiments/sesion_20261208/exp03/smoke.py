"""Exercise the spectral gates and chemical generation with constructed MS/MS traces."""

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

from chemistry import PROTON, WATER, blocks, component_fragments, products
from retrieve import free_masses, ion_masses, recover, shuffled_blocks
from spectra import Parent, close_indices, make_spectrum


def make(sid, precursor, mzs):
    return make_spectrum(sid, "[M+H]+", precursor, mzs, [1.0] * len(mzs), 64)


def free_peaks(smiles, precursor):
    mass = np.unique(np.round(free_masses(smiles) + PROTON, 6))
    return mass[(mass >= 55) & (mass < precursor - 0.05)]


def test():
    blocks_by_name = {block.name: block for block in blocks()}
    b = blocks_by_name["tyrosine"]
    donor = blocks_by_name["aspartate"]
    a_smiles = "O=C(O)/C=C/c1ccc(O)c(O)c1"
    a = Chem.MolFromSmiles(a_smiles)
    mass_a = Descriptors.ExactMolWt(a)
    expected_mass = mass_a + b.mass - WATER
    [(expected, product, linkage)] = list(products(a, b))
    assert abs(Descriptors.ExactMolWt(product) - expected_mass) < 1e-7

    a_mz = free_peaks(a_smiles, mass_a + PROTON)
    b_mz = free_peaks(b.smiles, b.mass + PROTON)
    a_mz = sorted(set(a_mz) - set(b_mz))[:2]
    b_mz = sorted(set(b_mz) - set(a_mz))[:2]
    assert len(a_mz) == len(b_mz) == 2
    refs = {(b.key, "+"): [make("synthetic:B", b.mass + PROTON, b_mz)],
            (donor.key, "+"): [make("synthetic:shuffled_B", donor.mass + PROTON, [67.12345, 89.12345])]}
    index = {"+": (np.asarray([mass_a]), [Parent(a_smiles, Chem.MolToInchiKey(a)[:14], mass_a,
                                                 make("synthetic:A", mass_a + PROTON, a_mz))])}
    shifted = shuffled_blocks([b, donor], refs)
    precursor = expected_mass + PROTON
    free = ion_masses(np.concatenate((free_masses(a_smiles), free_masses(b.smiles))), (PROTON,))
    linked = component_fragments(product, linkage) + PROTON
    own = [linked[i] for i in range(len(linked)) if i not in close_indices(linked, free)
           and linked[i] < precursor - 50 and linked[i] >= 55]
    assert own

    positive = recover([make("positive", precursor, a_mz + b_mz + own)], [b], index, refs, shifted)
    assert any(candidate["smiles"] == expected for candidate in positive["dual"]["candidates"]), positive
    assert positive["shuffled_b"]["status"] == "no_independent_b_support", positive
    without_b = recover([make("without_B", precursor, a_mz + own)], [b], index, refs, shifted)
    assert without_b["dual"]["status"] == "no_independent_b_support", without_b
    without_residual = recover([make("without_residual", precursor, a_mz + b_mz)], [b], index, refs, shifted)
    assert without_residual["dual"]["status"] == "no_link_retaining_residual_peak", without_residual

    for family, parent, component in (
        ("ester", "CC(=O)O", "glycerol"),
        ("glycoside", "Oc1ccc(O)cc1", "glucose"),
    ):
        block = blocks_by_name[component]
        mol = Chem.MolFromSmiles(parent)
        candidates = list(products(mol, block))
        assert len(candidates) >= 2, family
        assert all(abs(Descriptors.ExactMolWt(m) - (Descriptors.ExactMolWt(mol) + block.mass - WATER)) < 1e-7
                   for _, m, _ in candidates), family


if __name__ == "__main__":
    test()
    print("Synthetic MS/MS positive, two negative controls, shuffled B and chemistry checks passed.")
