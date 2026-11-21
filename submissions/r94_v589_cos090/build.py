"""Build the private CASMI competition notebook from the V589 used in R94."""
import ast
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import nbformat


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UPSTREAM = ROOT / 'research/r74_v589_audit/upstream'
PARENT = UPSTREAM / 'casmi26-v589-alex0484-extlib.ipynb'
PACKAGE = HERE / 'kaggle'
NOTEBOOK = PACKAGE / 'casmi26-r94-v589-cos090.ipynb'
PUBLIC_SHA = '5ca30854be8f92e84a1510996ba71504537b849d3e7e2e77fd7c50ae2c1bf69c'
OUTER = PACKAGE / 'kernel-metadata.json'
ARCHIVE = HERE / 'casmi26-r94-v589-cos090.zip'
CELL = 24
# Kaggle datasetVersion IDs resolved from the public data actually attached to V589.
DATA = {
    'samartalwar/casmi-2026-spectral-library-massbankharmonized': 19749666,
    'sanpier/casmi-spectrum-model-v1': 21146315,
    'dmitriigluzdov/casmi26-fold-safe-fpnet': 21057797,
    'dmitriigluzdov/casmi26-natural-product-knowledge-table': 21147023,
    'dmitriigluzdov/casmi26-natural-product-panel-benchmark': 21021253,
    'dmitriigluzdov/casmi26-pubchem-popularity-prior': 21320784,
    'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets': 21343139,
    'takumuhata/casmi26-extlib': 20273470,
    'sanpier/catalogue-experiment-saner': 21177404,
    'metric/rdkit-2026-3-3-wheel': 19518628,
}


def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1) + '\n', encoding='utf-8', newline='\n')


def build():
    assert sha(PARENT) == PUBLIC_SHA
    nb = json.loads(PARENT.read_bytes())
    meta = json.loads((UPSTREAM / 'kernel-metadata.json').read_bytes())
    assert set(meta['dataset_sources']) == set(DATA)
    assert meta['kernel_sources'] == ['popwenman/casmi26-scorer-train-v80']
    assert meta['competition_sources'] == ['enveda-CASMI26-molecule-id-mass-spectra']
    raw = nb['cells'][CELL]['source']
    old = '    TAU = 0.80          # Minimum cosine similarity for direct Rank-1 hit'
    assert raw.count(old) == 1
    new = raw.replace(old, old.replace('0.80', '0.90')).replace('cosine >= 0.85,', 'cosine >= 0.90,')
    new = new.replace('0.500 APEX OVERLAY:', 'R94 EXTERNAL COSINE 0.90:')
    original_tree = ast.parse(raw)
    threshold = [n for n in ast.walk(original_tree) if isinstance(n, ast.Assign)
                 and any(isinstance(target, ast.Name) and target.id == 'TAU' for target in n.targets)]
    assert len(threshold) == 1 and threshold[0].value.value == .80
    threshold[0].value.value = .90
    assert ast.dump(original_tree) == ast.dump(ast.parse(new))
    nb['cells'][CELL]['source'] = new
    nb['cells'][0]['source'] = (
        '# CASMI 2026 · V589 con coseno externo mínimo de 0,90\n\n'
        'R94 aplica el umbral de 0,90 en la última búsqueda de referencias MS/MS. '
        'El notebook produce `submission.csv` a partir de los datos que Kaggle monta en cada ejecución. '
        '[V589 original y créditos](https://www.kaggle.com/code/guhongbin/casmi26-v589-alex0484-extlib)\n\n'
        'El ranking de V589 utiliza dos archivos de terceros, `rank_train.npz` y `sim_rank_rows_nofp.npz`. '
        'Quedan por verificar pasos de generación de ambos archivos. '
        '[Aclaración del organizador sobre reproducibilidad]'
        '(https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/753662#3553097)\n\n'
        '---\n\n' + nb['cells'][0]['source'])
    embedded = nb['metadata']['kaggle']
    embedded.update(isGpuEnabled=True, isInternetEnabled=False, accelerator='nvidiaTeslaT4')
    embedded['dataSources'] = ([{'sourceType': 'competition', 'sourceId': 143318}]
                               + [{'sourceType': 'datasetVersion', 'sourceId': DATA[s]} for s in meta['dataset_sources']]
                               + [{'sourceType': 'kernelVersion', 'sourceId': 366017954}])
    del meta['id_no']  # A new private notebook must never target the owner's public kernel ID.
    meta.update(id='jarturo/casmi26-r94-v589-cos090', title='CASMI26 R94 V589 Cos090',
                code_file=NOTEBOOK.name, is_private=True, enable_internet=False, enable_gpu=True)
    assert meta['machine_shape'] == 'NvidiaTeslaT4'
    # V589 includes cell IDs, which belong to notebook format 4.5.
    nb['nbformat_minor'] = 5
    for i, cell in enumerate(nb['cells']):
        cell.setdefault('id', f'r94-cell-{i}')
        if cell['cell_type'] == 'code':
            compile(cell['source'], f'V589_cell_{i}', 'exec')
    nbformat.validate(nbformat.reads(json.dumps(nb), as_version=4))
    PACKAGE.mkdir(exist_ok=True)
    save(NOTEBOOK, nb)
    save(OUTER, meta)
    with ZipFile(ARCHIVE, 'w') as bundle:
        for path in (NOTEBOOK, OUTER):
            bundle.writestr(ZipInfo(path.name), path.read_bytes(), compress_type=ZIP_DEFLATED)
    print(NOTEBOOK.name, sha(NOTEBOOK))


if __name__ == '__main__':
    build()
