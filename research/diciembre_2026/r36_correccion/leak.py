"""Fuga del simulador en nuestro propio panel: cruza overlap_census (in_train y
filas de referencia en gnps/massbank) con la posicion de la verdad medida en la ronda 27."""
import json,pickle,csv,collections
B='/home/user/casmi26-molecule-id/experiments/sesion_20261208/exp03/'
cen={c['key']:c for c in json.load(open(B+'panel/overlap_census.json'))}
labels={l['molecule_id']:l for l in json.load(open(B+'panel/labels.json'))}
miss=dict((m,p) for m,p,*_ in pickle.load(open('/tmp/r27/miss.pkl','rb')))
rows=list(csv.DictReader(open(B+'base531/results/replay_ranked.csv')))
print("censo total:",len(cen),"| seleccionadas:",sum(1 for c in cen.values() if c.get('selected')))
cnt=collections.Counter(); tab=[]
for r in rows:
    mid=r['molecule_id']; lab=labels.get(mid)
    if not lab: continue
    key=lab.get('truth_metric_key') or lab.get('key')
    c=cen.get(key)
    pos=miss.get(mid,1)   # ausente del dict de fallos = acierto en puesto 1
    intr = c.get('in_train') if c else None
    rr=(c or {}).get('reference_rows') or {}
    gn=rr.get('gnps',0); mb=rr.get('massbank',0)
    pub = (gn+mb)>0
    estado = 'acierto' if pos==1 else ('recuperable' if pos>0 else 'ausente')
    cnt[(estado, 'en_train' if intr else 'fuera_train', 'ref_publica' if pub else 'sin_ref')]+=1
    tab.append((mid[:10],estado,intr,gn,mb))
print()
print("%-13s %-12s %-14s %s"%("estado","train","referencia","n"))
for k,v in sorted(cnt.items()): print("%-13s %-12s %-14s %d"%(k[0],k[1],k[2],v))
print()
tot=len(tab)
print("de las 43:")
for est in ('acierto','recuperable','ausente'):
    g=[t for t in tab if t[1]==est]
    print("  %-12s n=%2d | en train %2d | con referencia gnps/massbank %2d"%(
      est,len(g),sum(1 for t in g if t[2]),sum(1 for t in g if (t[3]+t[4])>0)))
