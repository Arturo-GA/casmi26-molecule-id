import pandas as pd
F=pd.read_csv('feats.csv')
pd.set_option('display.width',250); pd.set_option('display.max_colwidth',75); pd.set_option('display.max_rows',500)
est = F[(F.cEster>0)|(F.carbam>0)]
e2 = est[(est.aOMe + est.aNMe + est.NMe)==1]
print(e2[['cid','pop','aOMe','aNMe','NMe','aCMe','acidicH','smi']].sort_values('pop',ascending=False).to_string())
