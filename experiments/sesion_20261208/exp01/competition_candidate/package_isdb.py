"""Package only the two CC BY ISDB indices and their attribution for offline scoring."""
import hashlib
import json
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'data'
OUTPUT = HERE / 'dataset'
UPSTREAM = 'https://doi.org/10.5281/zenodo.14887271'
MODES = {'pos':'c025e3365ca913b46ec4f6637d381911', 'neg':'030bafb2b7b17b4ce49aa4d6ed9d2ef3'}
MEMBERS = ('mass.npy','offset.npy','mz.npy','weight.npy','identities.parquet','complete.json')


def digest(path, algorithm='sha256'):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle,algorithm).hexdigest()


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    collection = {'source':UPSTREAM,'version':'5.0.0','license':'CC BY 4.0',
                  'authors':['Pierre-Marie Allard','Jonathan Bisson','Adriano Rutz'],
                  'changes':'Indexed LOTUS energySum records by exact mass and polarity, removed precursor peaks, took square roots of intensities.',
                  'original_md5':MODES,'index_sha256':{}}
    dest = OUTPUT / 'casmi_isdb_lotus_v5.npz'
    temp = dest.with_suffix('.partial')
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for mode, checksum in MODES.items():
            if digest(DATA/f'isdb_lotus_{mode}_energySum.mgf','md5') != checksum:
                raise ValueError(f'Unexpected upstream {mode} digest')
            for name in MEMBERS:
                path = DATA / f'lotus_{mode}' / name
                rel = f'lotus_{mode}/{name}'
                collection['index_sha256'][rel] = digest(path)
                z.write(path,rel)
        z.writestr('source.json',json.dumps(collection,indent=2))
    temp.replace(dest)
    metadata = {'id':'jarturo/casmi26-isdb-lotus-v5-index','title':'CASMI26 ISDB LOTUS v5 index',
                'licenses':[{'name':'CC-BY-4.0'}],
                'description':'Mass-indexed derivative of ISDB v5.0.0 LOTUS energySum by Pierre-Marie Allard, Jonathan Bisson, and Adriano Rutz. Source '+UPSTREAM+'. CC BY 4.0. Filtered precursor peaks and square-root intensity weights. Includes positive and negative ions.'}
    (OUTPUT/'dataset-metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    report = {'file':dest.name,'bytes':dest.stat().st_size,'sha256':digest(dest),**collection}
    (HERE/'isdb_manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(report['bytes'],report['sha256'],flush=True)


if __name__=='__main__':
    main()
