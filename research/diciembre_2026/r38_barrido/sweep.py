import re,glob,os
pat_ic=re.compile(r'\[\s*([+-]?0[,.]\d{3,6})\s*,\s*([+-]?0[,.]\d{3,6})\s*\]')
out=[]
for f in sorted(glob.glob('exp*/RESULTADOS.md'))+sorted(glob.glob('exp*/*/RESULTADOS.md'))+['RESULTADOS_20261208.md','CIERRE_20261208.md']:
    if not os.path.exists(f): continue
    txt=open(f,encoding='utf-8',errors='replace').read()
    for sent in re.split(r'(?<=[.])\s+', txt):
        for m in pat_ic.finditer(sent):
            lo=float(m.group(1).replace(',','.')); hi=float(m.group(2).replace(',','.'))
            if lo>0 and hi>0:
                out.append((f,lo,hi,' '.join(sent.split())[:300]))
print("intervalos enteramente positivos encontrados:",len(out))
for f,lo,hi,s in out:
    print("\n--- %s  IC [%+.5f, %+.5f]"%(f,lo,hi)); print("   ",s)
