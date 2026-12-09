"""Inventory published measured references against the three blind precursor sets."""

from collections import defaultdict
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
REPO=Path(r'C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id')
sys.path.insert(0,str(REPO/'tools'))
from metric_key import metric_key

PANELS={'rypar':ROOT/'exp03/panel','ciead':ROOT/'exp03/panel/ciead','myco':ROOT/'exp07/myco_panel'}
BASE={'rypar':ROOT/'exp03/base531/results','ciead':ROOT/'exp03/base531/ciead/results','myco':ROOT/'exp07/base531/results'}
META=HERE/'spectraverse-1.0.3.csv.gz'
MD5='6b0b20e5b358b6900f369da82e84b08c'
PROTON=1.007276466621
ADDUCTS={'[M+H]+':PROTON,'[M-H]-':-PROTON}
PRIMARY={
    'Beisken et al., Sci. Data 2014':'tomato_standards',
    'Olivier-Jimenez et al., Sci. Data 2019':'lichen_ldb',
    'Popov et al., Metabolites 2023':'sea_cucumber',
    'Li et al., Metabolites 2023':'li_standards',
    'Narayanaswamy et al., Mol. Omics 2020':'metabokit_standards',
}
KEY=lru_cache(None)(metric_key)


def digest(path,algorithm='sha256'):
    with path.open('rb') as handle:
        return file_digest(handle,algorithm).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path,value):
    with path.open('w',encoding='utf-8',newline='\n') as handle:
        json.dump(value,handle,indent=2,ensure_ascii=False,allow_nan=False)
        handle.write('\n')


def query_panels():
    queries={}
    for name,path in PANELS.items():
        p=path/'blind/casmi_blind_panel.parquet'
        stamp=read(p.with_name('blind_manifest.json'))
        if digest(p)!=stamp['sha256']:
            raise ValueError(f'Modified blind parquet: {p}')
        queries[name]=pd.read_parquet(p)
    return queries


@lru_cache(None)
def structure(smiles):
    mol=Chem.MolFromSmiles(smiles) if isinstance(smiles,str) else None
    if mol is None or len(Chem.GetMolFrags(mol))!=1 or Chem.GetFormalCharge(mol)!=0:
        return np.nan,None
    return Descriptors.ExactMolWt(mol),KEY(smiles)


def windows(frame,queries):
    exact=np.zeros(len(frame),dtype=bool)
    analog=np.zeros(len(frame),dtype=bool)
    records=defaultdict(set)
    masses=frame.PRECURSOR_MZ.to_numpy()
    adducts=frame.ADDUCT.to_numpy()
    for panel,scans in queries.items():
        for row in scans[scans.adduct.isin(ADDUCTS)].itertuples(index=False):
            errors=np.abs(masses-row.precursor_mz)
            mode=adducts==row.adduct
            direct=mode & (errors<=row.precursor_mz*1e-5)
            exact|=direct
            analog|=mode & (errors<=50.)
            for i in np.flatnonzero(direct):
                records[i].add((panel,row.molecule_id))
    return exact,analog,records


def main():
    if digest(META,'md5')!=MD5:
        raise ValueError('Spectraverse metadata MD5 discrepancy')
    queries=query_panels()
    input_frame=pd.read_csv(META,usecols=['TITLE','SOURCE','SMILES','INCHIKEY','ADDUCT','PRECURSOR_MZ',
                                         'MS_LEVEL','NUM_PEAKS','COMPOUND_NAME','INSTRUMENT_TYPE'],low_memory=False)
    frame=input_frame[input_frame.ADDUCT.isin(ADDUCTS) & input_frame.MS_LEVEL.eq('MS2') & input_frame.NUM_PEAKS.ge(6)]
    frame=frame.reset_index(drop=True)
    exact,analog,records=windows(frame,queries)
    frame['exact']=exact
    frame['analogue']=analog
    frame['track']=frame.SOURCE.map(PRIMARY)
    ids=frame.TITLE.str.removeprefix('SPECTRAVERSE').astype(int)
    # Plant-specialized blocks identified from intentionally separate RIKEN source segments.
    # Their mixed MSI assignments stay in the inventory unless verified against the primary records.
    riken=frame.SOURCE.eq('RIKEN') & (ids.between(237850,238436) | ids.between(546900,547104))
    frame.loc[riken,'track']='riken_plant_census_only'
    outcomes=[]
    for source,rows in frame.groupby('SOURCE'):
        candidates=rows[rows.exact]
        pairs={a for i in candidates.index for a in records[i]}
        outcomes.append(dict(source=source,metadata_rows=int(input_frame.SOURCE.eq(source).sum()),
                             precursor_candidates=len(candidates),precursor_raw_connectivities=int(candidates.INCHIKEY.str[:14].nunique()),
                             queries={panel:sum(x[0]==panel for x in pairs) for panel in PANELS}))
    primary=frame[frame.track.notna() & frame.analogue].copy()
    primary[['neutral_mass','metric_key']]=pd.DataFrame(primary.SMILES.map(structure).tolist(),index=primary.index)
    expected=primary.neutral_mass+primary.ADDUCT.map(ADDUCTS)
    primary['chemistry_qa']=primary.metric_key.notna() & ((expected-primary.PRECURSOR_MZ).abs()<=expected*1e-5)
    primary.to_parquet(HERE/'candidate_metadata.parquet',index=False)
    by_track=primary.groupby('track').apply(lambda x:dict(analogue_rows=int(x.chemistry_qa.sum()),
                    exact_rows=int((x.exact & x.chemistry_qa).sum()),exact_keys=int(x[x.exact & x.chemistry_qa].metric_key.nunique())),
                    include_groups=False).to_dict()
    write(HERE/'source_inventory.json',dict(protocol_sha256=digest(HERE/'protocol.json'),csv_md5=MD5,
          source_version='https://doi.org/10.5281/zenodo.23745627',total_ms2_rows=len(input_frame),
          sources=outcomes,candidate_tracks=by_track,candidate_metadata_sha256=digest(HERE/'candidate_metadata.parquet')))
    print(by_track,flush=True)


if __name__=='__main__':
    main()
