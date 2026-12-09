"""Recover exact crosslinks and compare paper structures with frozen CASMI banks."""

from collections import Counter, defaultdict
from io import BytesIO
import sqlite3
import unicodedata
from zipfile import ZipFile

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

from measured import HERE, ROOT, digest, read, structure, write

CAT=ROOT/'research_wide/catalogue_inputs'
SUB=HERE/'article_supplement.zip'
FS=HERE/'FsTool-1.2.0.zip'
LMSD=HERE/'lmsd_flavonoids.tsv'
BANK=ROOT/'exp01/data/ice'
PROTON=1.007276466621


def source_rows():
    with ZipFile(FS) as archive:
        name=next(n for n in archive.namelist() if n.endswith('/flavonoidsearch.jar'))
        with ZipFile(BytesIO(archive.read(name))) as embedded:
            table=next(n for n in embedded.namelist() if n.endswith('160115.txt'))
            source=embedded.read(table).decode('cp932')
    raw=[]
    for line in source.splitlines()[9:]:
        cols=line.split('\t')
        if len(cols)!=284:
            raise ValueError('Inconsistent FsDatabase row width')
        raw.append(dict(row=int(cols[0]),viewer_id=cols[1],name=cols[6],formula=cols[11],
                        theoretical_ion_mass=float(cols[13]),
                        predicted_fragment_rules=any(c in ('1','1.0') for c in cols[17:])))
    if len(raw)!=6867:
        raise ValueError('FsDatabase source census changed')
    return raw


def clean_name(value):
    name=unicodedata.normalize('NFKC',value).casefold().replace('′',"'").replace('’',"'")
    return ''.join(c for c in name if not c.isspace()).strip()


def lmsd_table():
    lines=LMSD.read_text(encoding='utf-8').splitlines()
    header=lines[1].split('\t')
    data=[]
    for line in lines[2:]:
        row=line.split('\t')
        if len(row)==len(header)+1 and row[1]=='LMPK12110795':
            # The source export has one literal tab inside Cannflavin B's synonyms.
            row=row[:4]+[' '.join(row[4:6])]+row[6:]
        if len(row)!=len(header):
            raise ValueError('Unexpected LMSD export row width')
        data.append(row)
    rows=pd.DataFrame(data,columns=header)
    return rows[rows.lm_id.str.fullmatch(r'LMPK12\d{6}')]


def standards():
    import sys
    sys.path.insert(0,str(HERE/'site'))
    import xlrd
    out=[]
    with ZipFile(SUB) as archive:
        for number,table in ((2,'S1'),(9,'S9')):
            name=next(q for q in archive.namelist() if q.endswith(f'MOESM{number}_ESM.xls'))
            ws=xlrd.open_workbook(file_contents=archive.read(name)).sheet_by_index(0)
            for i in range(3,ws.nrows):
                compound,f,cas,vendor,category,viewer,kna,used,*other=ws.row_values(i)
                if not (compound and f and vendor and (str(cas).startswith('CAS:') or str(kna).startswith('C0') or str(viewer).startswith('FL'))):
                    continue
                out.append(dict(table=table,name=compound,formula=f,viewer_id=viewer,knapsack_id=kna,
                                cas=str(cas).removeprefix('CAS:'),viewer_spectrum_id=used if table=='S1' else None))
    return out


def accept_smiles(smiles,expected):
    if not smiles:
        return None
    mol=Chem.MolFromSmiles(smiles)
    if mol is None or rdMolDescriptors.CalcMolFormula(mol)!=expected:
        return None
    raw,key,_,mass=structure(smiles)
    return dict(smiles=smiles,key=key,raw_key=raw[:14],neutral_mass=mass) if key else None


def crosslink_estimates(raw,lmsd):
    mapping=defaultdict(list)
    for row in lmsd.itertuples(index=False):
        for name in (row.name,row.sys_name, *row.synonyms.split(';')):
            if name:
                mapping[(row.formula,clean_name(name))].append(row)
    hints={}
    for row in raw:
        matches={}
        for item in mapping[(row['formula'],clean_name(row['name']))]:
            neutral=float(item.exactmass) if item.exactmass else 0.
            if item.smiles and abs(neutral+PROTON-row['theoretical_ion_mass'])<=row['theoretical_ion_mass']*1e-5:
                matches[item.lm_id]=dict(lm_id=item.lm_id,viewer_id=row['viewer_id'],smiles=item.smiles,
                                        formula=row['formula'],raw_key=item.inchi_key[:14],neutral_mass=neutral)
        if matches:
            hints[row['viewer_id']]=list(matches.values())
    return hints


def frozen_membership(compounds):
    """Cover tautomer-sensitive keys in mass windows, with raw keys kept only as corroboration."""
    masses=np.sort(np.unique([v['neutral_mass'] for v in compounds]))
    targets={v['key'] for v in compounds}
    result={}
    cache=ROOT/'exp01/results/metric_keys.sqlite'
    with sqlite3.connect(cache.as_uri()+'?mode=ro',uri=True) as db:
        known=dict(db.execute('SELECT s,k FROM metric'))

    def canonical(s):
        if s not in known:
            known[s]=structure(s)[1]
        return known[s]

    sources={
        'pool':(CAT/'casmi26-v2-pool/pool_meta.parquet','mass',None),
        'natural_products':(CAT/'natural_products.parquet','mono_mass','scorer_key'),
        'chebi_lmsd':(CAT/'casmi-chebi-lmsd-structures/bio_structures.parquet','monoisotopic_mass',None),
    }
    def window(array):
        l=np.searchsorted(masses,array-np.abs(array)*1e-5)
        r=np.searchsorted(masses,array+np.abs(array)*1e-5,side='right')
        return l<r
    for name,(path,mass,verified_key) in sources.items():
        selected=pd.read_parquet(path,columns=[mass,verified_key or 'smiles'])
        column=selected.loc[window(selected[mass].to_numpy()),verified_key or 'smiles'].dropna().unique()
        keys=set(column) if verified_key else {canonical(s) for s in column}
        result[name]=keys&targets
    m=np.load(BANK/'par_mass.npy',mmap_mode='r')
    smiles=read(BANK/'par_smiles.json')
    result['parent_ice']={canonical(smiles[i]) for i in np.flatnonzero(window(m))}&targets
    return result


def primary_standards(entries):
    path=HERE/'knapsack_core.csv'
    if not path.exists():
        return []
    frame=pd.read_csv(path,compression='zip',dtype=str,keep_default_na=False)
    headers={c.strip().lower().replace(' ','').replace('_',''):c for c in frame}
    ids=headers['knapsackcid']
    smiles=headers['smiles']
    by_id=frame.groupby(ids)[smiles].unique().to_dict()
    out=[]
    for e in entries:
        molecules={c['key']:c for s in by_id.get(e['knapsack_id'],[]) if (c:=accept_smiles(s,e['formula']))}
        if len(molecules)==1:
            out.append(dict(**e,**next(iter(molecules.values())),evidence='Published KNApSAcK accession and exact formula'))
    return out


def prioritized_xrefs(hints):
    frozen=pd.read_parquet(CAT/'casmi-chebi-lmsd-structures/bio_structures.parquet',columns=['source_id','inchikey14'])
    prior_ids=dict(frozen[['source_id','inchikey14']].itertuples(index=False,name=None))
    candidates={r['lm_id']:r for rows in hints.values() for r in rows}
    raw_union=set(frozen.inchikey14)
    for path,column in ((CAT/'casmi26-v2-pool/pool_meta.parquet','key'),
                        (CAT/'natural_products.parquet','ik14'),(BANK/'parents.parquet','key')):
        raw_union.update(pd.read_parquet(path,columns=[column])[column])
    missing=sorted(r['lm_id'] for r in candidates.values() if r['raw_key'] not in raw_union)
    changed=sorted(r['lm_id'] for r in candidates.values() if prior_ids.get(r['lm_id'])!=r['raw_key'])
    covered=sorted(set(candidates)-set(changed))
    controls=[covered[i] for i in np.rint(np.linspace(0,len(covered)-1,min(12,len(covered)))).astype(int)]
    picks=[missing[i] for i in np.rint(np.linspace(0,len(missing)-1,min(32,len(missing)))).astype(int)]
    return dict(potential_new_or_changed_lmsd_records=len(changed),missing_raw_structure_matches=len(missing),
                missing_raw_structure_candidates_sample=picks,covered_controls=controls)


def known_exp36():
    stats=read(ROOT/'exp36/results.json')
    names=set(stats['rypar']['base']['real']['missed_novel'])
    records=read(ROOT/'exp03/panel/labels.json')
    known={r['name']:dict(**structure_record(r['smiles']),molecule_id=r['molecule_id']) for r in records if r['name'] in names}
    if set(known)!=names:
        raise ValueError('Published Exp36 gaps did not resolve to canonical labels')
    return known


def structure_record(smiles):
    raw,key,_,mass=structure(smiles)
    return dict(key=key,raw_key=raw[:14],smiles=smiles,neutral_mass=mass)


def main():
    RDLogger.DisableLog('rdApp.*')
    raw=source_rows()
    entries=standards()
    lmsd=lmsd_table()
    exact=primary_standards(entries)
    hints=crosslink_estimates(raw,lmsd)
    selected=prioritized_xrefs(hints)
    write(HERE/'xref_selection.json',selected)
    write(HERE/'provisional_structures.json',hints)
    write(HERE/'published_standard_structures.json',exact)
    print('Provisional source IDs',len(hints),'exact paper standards',len(exact),
          'potential changed LMSD records',selected['potential_new_or_changed_lmsd_records'],flush=True)
    coverage=frozen_membership(exact)
    union=set.union(*coverage.values())
    structure_scope={}
    for name,compound in known_exp36().items():
        neutral=compound['neutral_mass']
        mass_rows=[x for x in raw if abs(x['theoretical_ion_mass']-PROTON-neutral)<=neutral*1e-5]
        by_lipid=[]
        for row in lmsd.itertuples(index=False):
            if not row.exactmass or abs(float(row.exactmass)-neutral)>neutral*1e-5:
                continue
            if (m:=accept_smiles(row.smiles,row.formula)) and m['key']==compound['key']:
                by_lipid.append(row.lm_id)
        structure_scope[name]=dict(**compound,source_exact_mass_rows=len(mass_rows),
              source_exact_mass_ids=[x['viewer_id'] for x in mass_rows],lmsd_exact_structure_ids=by_lipid,
              paper_standard_exact=any(x['key']==compound['key'] for x in exact),
              provisional_fsv_candidate_ids=sorted(k for k,vals in hints.items()
                                                      if any(r['raw_key']==compound['raw_key'] for r in vals)))
    res=dict(fsdatabase_records=len(raw),fsdatabase_distinct_viewer_ids=len({r['viewer_id'] for r in raw}),
             fsdatabase_structure_strings_present=False,source_fragment_predictions=True,
             lmsd_reference_records=len(lmsd),provisional_viewer_ids=len(hints),
             provisional_distinct_raw_structure_keys=len({r['raw_key'] for vals in hints.values() for r in vals}),
             publication_standards=dict(by_table=Counter(r['table'] for r in entries),resolved_rows=len(exact),
                                        resolved_distinct_structures=len({x['key'] for x in exact}),
                                        outside_frozen_union=sum(k not in union for k in {x['key'] for x in exact})),
             catalogue_membership={k:sorted(v) for k,v in coverage.items()},exp36_gaps=structure_scope,
             checksums={p.name:digest(p) for p in (SUB,FS,LMSD,HERE/'protocol.json')})
    write(HERE/'structural_inventory.json',res)
    print({k:res[k] for k in ('fsdatabase_records','lmsd_reference_records','provisional_viewer_ids',
                               'provisional_distinct_raw_structure_keys','publication_standards')},flush=True)
    print({k:(v['source_exact_mass_rows'],v['lmsd_exact_structure_ids']) for k,v in structure_scope.items()},flush=True)


if __name__=='__main__':
    main()
