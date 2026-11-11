import csv, sys
rows = list(csv.DictReader(open("pubchem_C8H10N2OS.csv", encoding="utf-8")))
bykey = {}
for r in rows:
    bykey.setdefault(r["key"], r)
for line in open(sys.argv[1], encoding="utf-8"):
    parts = line.split()
    if len(parts) < 7 or not parts[0].startswith("frag"):
        continue
    key = parts[8]; smi = parts[9]
    r = bykey.get(key)
    if r:
        print(f"{key} {smi:28s} PubChem CID {r['CID']} pat {r['PatentCount']} lit {r['LiteratureCount']} {r['Title'][:50]}")
    else:
        print(f"{key} {smi:28s} NO en PubChem (formula C8H10N2OS)")
