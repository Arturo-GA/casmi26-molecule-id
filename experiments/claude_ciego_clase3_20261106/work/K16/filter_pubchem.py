"""Filtra candidatas PubChem C8H10N2OS de K16 con criterios estructurales explicitos.

Criterios (derivados del espectro):
  A) tiofeno aromatico presente (C5H5S+ 97.0106; perdida C4H4S 84.0038)
  B) tiofeno monosustituido (la perdida de C4H4S deja C4H7N2O+ con todo lo demas)
  C) grupo carbonilo C=O (perdida de CO 27.9953 desde el precursor, ion intenso 155.0637 sin O)
  D) el atomo unido al tiofeno es C(sp3)-H unido a N, CH2 unido a N, o N  (ion C5H6NS+ 112.0215 = Ar-CH=NH2+ / Ar-NH=CH2+)
  E) carbonilo en alfa a un C que lleva N (acilio alfa-amino -> iminio tras perder CO)
"""
import csv
import sys
from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

path = sys.argv[1]
rows = list(csv.DictReader(open(path, encoding="utf-8")))

thio = Chem.MolFromSmarts("c1ccsc1")
carbonyl = Chem.MolFromSmarts("[CX3]=[OX1]")
alpha_amino_co = Chem.MolFromSmarts("[NX3][CX4][CX3](=O)")
alpha_amino_co2 = Chem.MolFromSmarts("[NX3][CX4][CX3](=O)[NX3]")

out = []
for r in rows:
    m = Chem.MolFromSmiles(r["SMILES"])
    if m is None:
        continue
    flags = {}
    matches = m.GetSubstructMatches(thio)
    flags["A"] = len(matches) > 0
    mono = False
    attach_type = ""
    if matches:
        ring = set(matches[0])
        subs = []
        for a in ring:
            for nb in m.GetAtomWithIdx(a).GetNeighbors():
                if nb.GetIdx() not in ring:
                    subs.append((a, nb))
        mono = len(subs) == 1
        if mono:
            nb = subs[0][1]
            sym = nb.GetSymbol()
            hyb = str(nb.GetHybridization())
            nbr_syms = sorted(x.GetSymbol() for x in nb.GetNeighbors() if x.GetIdx() not in ring)
            attach_type = f"{sym}{'H'+str(nb.GetTotalNumHs()) if nb.GetTotalNumHs() else ''}:{hyb[-3:]}:{''.join(nbr_syms)}"
    flags["B"] = mono
    flags["C"] = m.HasSubstructMatch(carbonyl)
    flags["D"] = False
    if mono:
        nb = subs[0][1]
        if nb.GetSymbol() == "N":
            flags["D"] = True
        elif nb.GetSymbol() == "C" and nb.GetHybridization() == Chem.HybridizationType.SP3 and nb.GetTotalNumHs() >= 1:
            if any(x.GetSymbol() == "N" for x in nb.GetNeighbors()):
                flags["D"] = True
    flags["E"] = m.HasSubstructMatch(alpha_amino_co)
    nflags = sum(flags.values())
    out.append((nflags, flags, r, attach_type))

out.sort(key=lambda t: (-t[0], -int(t[2]["PatentCount"] or 0) - int(t[2]["LiteratureCount"] or 0), -float(t[2]["frag"] or 0)))

n_total = len(out)
nA = sum(1 for t in out if t[1]["A"])
nAB = sum(1 for t in out if t[1]["A"] and t[1]["B"])
nABC = sum(1 for t in out if t[1]["A"] and t[1]["B"] and t[1]["C"])
nABCD = sum(1 for t in out if t[1]["A"] and t[1]["B"] and t[1]["C"] and t[1]["D"])
nABCDE = sum(1 for t in out if all(t[1].values()))
print(f"total {n_total}; A tiofeno {nA}; +B monosust {nAB}; +C carbonilo {nABC}; +D union Ar-C(H)N/Ar-N {nABCD}; +E alfa-amino C=O {nABCDE}")
print("--- candidatas A+B+C ---")
for nflags, flags, r, att in out:
    if flags["A"] and flags["B"] and flags["C"]:
        fl = "".join(k for k, v in flags.items() if v)
        print(f"{fl:6s} CID {r['CID']:>10s} pat {r['PatentCount']:>4s} lit {r['LiteratureCount']:>3s} frag {float(r['frag']):.3f} att {att:14s} {r['ConnectivitySMILES']}  | {r['Title'][:60]}")
