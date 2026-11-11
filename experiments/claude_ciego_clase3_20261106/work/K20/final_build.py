import csv
rows = [l.rstrip('\n').split('\t') for l in open(r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K20/cands.tsv')]
lut = {(r[0], r[1]): r[2] for r in rows}
order = [
 ('3S7OH','acylureaDMAP'), ('3S12OH','acylureaDMAP'), ('3S7OH','acylureaEt'), ('3S12OH','acylureaEt'),
 ('3S6OH','acylureaDMAP'), ('7S3OH','acylureaDMAP'), ('12S3OH','acylureaDMAP'), ('3S6OH','acylureaEt'),
 ('3S7OH','Oacylisourea'), ('7S3OH','acylureaEt'), ('3S12OH','Oacylisourea'), ('6S3OH','acylureaDMAP'),
 ('12S3OH','acylureaEt'), ('3S7OH','B_quat_acrylamide'), ('3S7OH','Q_carbamoylethylDMAP'), ('7S12OH','acylureaDMAP'),
 ('12S7OH','acylureaDMAP'), ('3S1OH','acylureaDMAP'), ('3S15OH','acylureaDMAP'), ('3S12OH','B_quat_acrylamide'),
 ('3S12OH','Q_carbamoylethylDMAP'), ('3S7OH','A_AlaDMAPA'), ('6S3OH','acylureaEt'), ('3S6OH','Oacylisourea'),
 ('3S7OH','A2_bAlaDMAPA'),
]
with open(r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K20/final25.txt','w') as f:
    for k in order:
        f.write(lut[k] + '\n')
for i,k in enumerate(order,1): print(i, k, lut[k])
