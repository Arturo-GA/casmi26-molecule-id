import pandas as pd
df = pd.read_csv(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K18/pubchem_C13H21NO3_all.csv")
keys = set(df['key'].astype(str))
cands = """SORWYJCYCFMXFU Ile
MESNKFOMPGRLOQ Leu
ILCJCOSSZKUBBY Nle
HVEYHMRGXGMVII tLeu
PJJAEGLVUJQUQE aMeVal
VFOOYAPZYPXMQR Et2Gly
YKDACKQVYTWPCN aMeNva
VGFXQBZWDAKCBN Ile-3F
OKVQQSGOGUKOTM Leu-3F
IIFXATVBTMLZGT Nle-3F
KAWNCESKMSWSGE NEt-Abu
KSKTWYTYJINRTQ NMe-Nva
QKMOFVVPQPZWNN NMe-Val
PATZTZISVCBCGA NPr-Ala
DZPHTLILSOZDQD NiPr-Ala
FXCJYBGCNYAZQH NBu-Gly
FYIMBIMGBIQDHY NiBu-Gly
BBATXSAREPUAOW NsBu-Gly
CMHMACPWOPEOAQ NtBu-Gly
KJECKXWFRNKJKL NEt-Aib
PQBPQFMQWBHQPO NBu-FurAla
OTGVFMAHIXTRRE NiBu-FurAla""".split('\n')
for line in cands:
    k, n = line.split()
    hit = df[df['key'].astype(str)==k]
    print(n, k, 'PUBCHEM' if len(hit) else '-', hit[['CID','Title','PatentCount','LiteratureCount']].values.tolist()[:2] if len(hit) else '')
