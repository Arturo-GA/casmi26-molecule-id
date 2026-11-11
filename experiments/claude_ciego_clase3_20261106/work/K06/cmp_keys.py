import pandas as pd
T = r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index"
ids = pd.read_parquet(T + "/identities.parquet")
sub = ids[ids.formula == 'C13H16N2O3']
cat = set(open('cat_train_keys.txt').read().split())
print('train analog-index identities C13H16N2O3:', len(sub), ' catalog train keys:', len(cat))
for r in sub.itertuples():
    flag = 'IN_CAT' if r.inchikey14 in cat else 'MISSING_FROM_CATALOG'
    if flag != 'IN_CAT':
        print(flag, r.inchikey14, r.smiles)
print('catalog keys not in analog index:', sorted(cat - set(sub.inchikey14)))
