"""Esqueletos de anillo (scaffold_group de Gluzdov) y Murcko por fold para el panel E180-H. Un hilo, 2 s.
Uso: .venv\\Scripts\\python.exe -I research\\claude_parallel_r25_validation\\count_scaffolds.py [DOCS]
"""
import json, os, sys
from pathlib import Path
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
DOCS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("CASMI_PUBLIC_DOCS", r"C:\Users\Arturo\AppData\Local\Temp\claude\C--Kaggle-CASMI-2026\bb6026ce-3bad-4533-b013-dad300af9a83\scratchpad\kaggle_docs"))
f = pd.read_parquet(next(DOCS.rglob("structures.parquet")))
mol = pd.read_parquet(ROOT / "experiments/r10_r8_confirmation_0479_gpu/cache/public_neural/molecules.parquet")
val = set(mol.key[mol.split == "validation"])
base = f[f.scorer_key.isin(val) & f.libs.astype(str).str.contains("enveda-180")].drop_duplicates("scorer_key")
out = {"base": dict(identities=int(len(base)), scaffold_groups=int(base.scaffold_group.nunique()), identity_groups=int(base.identity_group.nunique()),
                    largest_scaffold_group=int(base.scaffold_group.value_counts().iloc[0]), singleton_scaffold_groups=int((base.scaffold_group.value_counts() == 1).sum()))}
for k, g in base.groupby("fold_identity"):
    fc = g.groupby("formula").size()
    out[f"fold_identity_{int(k)}"] = dict(identities=int(len(g)), scaffold_groups=int(g.scaffold_group.nunique()),
                                          largest_scaffold_group=int(g.scaffold_group.value_counts().iloc[0]),
                                          identities_with_formula_sibling=int(fc[fc >= 2].sum()),
                                          scaffold_groups_among_siblings=int(g[g.formula.isin(fc[fc >= 2].index)].scaffold_group.nunique()),
                                          sibling_pairs_same_scaffold_group=int(sum(gg.scaffold_group.nunique() < len(gg) for _, gg in g[g.formula.isin(fc[fc >= 2].index)].groupby("formula"))))
# hermanos de igual formula FUERA del panel (en la biblioteca, no enmascarados): por formula y por formula+esqueleto
allf = f.drop_duplicates("scorer_key")
allf_env = allf[allf.n_enveda_spectra.fillna(0) > 0]
by_formula = allf.groupby("formula").size(); by_formula_env = allf_env.groupby("formula").size()
by_fs = allf.groupby(["formula", "scaffold_group"]).size(); by_fs_env = allf_env.groupby(["formula", "scaffold_group"]).size()
for k, g in base.groupby("fold_identity"):
    in_panel_f = g.groupby("formula").size(); in_panel_fs = g.groupby(["formula", "scaffold_group"]).size()
    lib_f = g.formula.map(by_formula).fillna(0) - g.formula.map(in_panel_f).fillna(0)
    lib_f_env = g.formula.map(by_formula_env).fillna(0) - g.formula.map(in_panel_f).fillna(0)
    key_fs = list(zip(g.formula, g.scaffold_group))
    lib_fs = pd.Series([by_fs.get(x, 0) for x in key_fs], index=g.index) - pd.Series([in_panel_fs.get(x, 0) for x in key_fs], index=g.index)
    lib_fs_env = pd.Series([by_fs_env.get(x, 0) for x in key_fs], index=g.index) - pd.Series([in_panel_fs.get(x, 0) for x in key_fs], index=g.index)
    out[f"fold_identity_{int(k)}"].update(
        library_siblings_same_formula=dict(identities_with_1plus=int((lib_f >= 1).sum()), identities_with_5plus=int((lib_f >= 5).sum()), median=float(lib_f.median())),
        library_siblings_same_formula_timstof=dict(identities_with_1plus=int((lib_f_env >= 1).sum()), identities_with_5plus=int((lib_f_env >= 5).sum())),
        library_siblings_same_formula_same_scaffold=dict(identities_with_1plus=int((lib_fs >= 1).sum()), identities_with_3plus=int((lib_fs >= 3).sum())),
        library_siblings_same_formula_same_scaffold_timstof=dict(identities_with_1plus=int((lib_fs_env >= 1).sum()), identities_with_3plus=int((lib_fs_env >= 3).sum())))
(HERE / "counts_scaffolds.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=1))
