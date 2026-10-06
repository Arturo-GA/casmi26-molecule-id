"""Bounded E1 pilot. Training data only; no competition submission or NIST.

Arms: metadata baseline, supervised spectra, masked-spectrum pretraining + supervision.
Labels are functional motifs, NOT a comprehensive chemical family taxonomy.
One molecule = one training example; np-examples reserved across all source libraries.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
import copy
import glob
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

START = time.monotonic()
SEED = 20261004
OUT = Path(os.environ.get('CASMI_OUTPUT', '/kaggle/working' if Path('/kaggle/working').exists() else 'pilot_output'))
OUT.mkdir(parents=True, exist_ok=True)

def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')

def log(s):
    print(f'[{time.monotonic()-START:.1f}s] {s}', flush=True)

def stable(s):
    return int.from_bytes(hashlib.sha256(str(s).encode()).digest()[:8], 'big')

def prepare_inputs(x, metadata, counts, target, device):
    """Normalize metadata without NumPy int-division promoting inputs to float64."""
    import numpy as np
    import torch
    counts = np.asarray(counts, dtype=np.float32)
    if counts.ndim != 1 or len(counts) != len(x) or np.any(counts <= 0):
        raise ValueError('One positive spectrum count required per molecule')
    averaged = np.asarray(metadata, dtype=np.float32) / counts[:, None]
    values = np.concatenate([np.asarray(x, dtype=np.float32), averaged], axis=1)
    labels = np.asarray(target, dtype=np.float32)
    if len(labels) != len(values) or not np.isfinite(values).all() or not np.isfinite(labels).all():
        raise ValueError('Invalid model inputs or labels')
    return (torch.tensor(values, dtype=torch.float32, device=device),
            torch.tensor(labels, dtype=torch.float32, device=device))

def install_rdkit():
    try:
        import rdkit
        if rdkit.__version__ == '2026.03.3':
            return
    except ImportError:
        pass
    wheels = sorted(glob.glob('/kaggle/input/**/rdkit-2026.3.3-*.whl', recursive=True)
                    + glob.glob('/kaggle/input/**/rdkit-2026.03.3-*.whl', recursive=True))
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename
    supported=set(sys_tags())
    wheels=[w for w in wheels if parse_wheel_filename(Path(w).name)[3] & supported]
    if not wheels:
        raise RuntimeError('Required offline RDKit 2026.03.3 wheel absent')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps',
                    '--force-reinstall', wheels[0]], check=True)
    # Avoid retaining an already imported older RDKit in this Python process.
    if os.environ.get('CASMI_RDKIT_RESTARTED') == '1':
        raise RuntimeError('Pinned RDKit still unavailable after restart')
    os.environ['CASMI_RDKIT_RESTARTED']='1'
    os.execv(sys.executable, [sys.executable, __file__])

def main():
    install_rdkit()
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    import torch
    import rdkit
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors, rdFingerprintGenerator
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from sklearn.metrics import average_precision_score, roc_auc_score
    RDLogger.DisableLog('rdApp.*')
    assert rdkit.__version__ == '2026.03.3', rdkit.__version__
    smoke = os.environ.get('CASMI_CPU_SMOKE') == '1'
    torch.set_num_threads(1 if smoke else 2)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    device = 'cpu' if smoke else 'cuda' if torch.cuda.is_available() else 'cpu'
    prepare_only = os.environ.get('CASMI_PREPARE_ONLY') == '1'
    if not prepare_only and not smoke:
        assert device == 'cuda', 'GPU pilot must not silently train on CPU'
    path = os.environ.get('CASMI_TRAIN_PATH')
    if not path:
        path = sorted(glob.glob('/kaggle/input/**/train.parquet', recursive=True))[0]
    log('Reading identity and source columns only')
    meta = pq.read_table(path, columns=['inchikey14','normalized_smiles','ingest_lib']).to_pandas()
    identities = meta.drop_duplicates('inchikey14').set_index('inchikey14')['normalized_smiles'].to_dict()
    np_raw = set(meta.loc[meta.ingest_lib.eq('enveda-np-examples'),'inchikey14'])
    # Stratified deterministic selection across source libraries, no spectra loaded yet.
    selected = set(np_raw)
    for src, group in meta.groupby('ingest_lib'):
        keys = sorted(set(group.inchikey14.dropna()), key=stable)
        selected.update(keys[:4000 if src == 'enveda-180' else 1000])
    canon = rdMolStandardize.TautomerEnumerator()
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=256)
    motifs = {
        'aromatic_ring':'a1aaaaa1', 'hydroxyl':'[OX2H]',
        'carbonyl':'[CX3]=[OX1]', 'carboxylic_acid':'[CX3](=O)[OX2H1]',
        'ester':'[CX3](=O)[OX2][#6]', 'amide':'[NX3][CX3](=[OX1])',
        'amine_nonamide':'[NX3;!$(N-C=O)]', 'ether':'[OD2]([#6])[#6]',
        'nitrile':'[C]#[N]', 'halogen':'[F,Cl,Br,I]',
        'sulfur':'[#16]', 'phosphorus':'[#15]',
    }
    patterns = [Chem.MolFromSmarts(v) for v in motifs.values()]
    mapping, molecules = {}, {}
    for raw in sorted(selected):
        mol = Chem.MolFromSmiles(identities.get(raw,''))
        if mol is None: continue
        Chem.RemoveStereochemistry(mol)
        mol = canon.Canonicalize(mol)
        key = Chem.MolToInchiKey(mol).split('-')[0]
        if len(key) != 14: continue
        mapping[raw] = key
        if key not in molecules:
            molecules[key] = dict(smiles=Chem.MolToSmiles(mol),
                formula=rdMolDescriptors.CalcMolFormula(mol), mass=Descriptors.ExactMolWt(mol),
                labels=[float(mol.HasSubstructMatch(p)) for p in patterns],
                fingerprint=np.array(fpgen.GetFingerprintAsNumPy(mol), dtype=np.float32))
    reserved = {mapping[k] for k in np_raw if k in mapping}
    keys = sorted(molecules)
    index = {k:i for i,k in enumerate(keys)}
    split = {k:('np_eval' if k in reserved else
                 'validation' if stable(k)%10 == 0 else
                 'evaluation' if stable(k)%10 == 1 else 'train') for k in keys}
    save('split_manifest.json', dict(seed=SEED, key_definition='stereo removed; RDKit tautomer canonicalization; InChIKey14',
        rdkit=rdkit.__version__, source_path=path,
        molecules=[dict(key=k, split=split[k], smiles=molecules[k]['smiles']) for k in keys]))
    log(f'Canonical molecules: {len(keys)}; reserved natural products: {len(reserved)}')
    # Full scan in bounded batches; up to three source rows per selected molecule.
    bins = 1500
    x = np.zeros((len(keys), bins*2), np.float32)
    metadata = np.zeros((len(keys), 5), np.float32)
    counts = np.zeros(len(keys), np.int32)
    origins = [set() for _ in keys]
    energy_audit = {'single':0,'merged':0,'missing':0}
    columns = ['inchikey14','ms2_mzs','ms2_normalized_intensities','precursor_mz',
               'collision_energy_ev','ionization_mode','adduct','ingest_lib']
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=columns):
        df = batch.to_pandas()
        df = df[df.inchikey14.isin(mapping)]
        for row in df.itertuples(index=False):
            k = mapping[row.inchikey14]; i = index[k]
            # np evaluation queries use only instrument-matched np-examples spectra.
            if k in reserved and row.ingest_lib != 'enveda-np-examples': continue
            if counts[i] >= 3: continue
            mz = np.asarray(row.ms2_mzs, dtype=float)
            intensity = np.asarray(row.ms2_normalized_intensities, dtype=float)
            valid = np.isfinite(mz)&np.isfinite(intensity)&(intensity>0)&(mz>=0)
            mz=mz[valid]; intensity=intensity[valid]
            if not len(mz) or not np.isfinite(row.precursor_mz): continue
            w=np.sqrt(intensity / intensity.max())
            for values, offset in [(mz,0),(row.precursor_mz-mz,bins)]:
                ok=(values>=0)&(values<bins)
                np.maximum.at(x[i],values[ok].astype(int)+offset,w[ok])
            ce = row.collision_energy_ev
            ce = [] if ce is None else np.asarray(ce,dtype=float).reshape(-1)
            ce = [float(v) for v in ce if np.isfinite(v)]
            energy_audit['missing' if not ce else 'single' if len(ce)==1 else 'merged']+=1
            metadata[i] += [row.precursor_mz/1500, float(row.ionization_mode=='negative'),
                            np.mean(ce)/100 if len(ce)==1 else 0, float(len(ce)==1), float(len(ce)>1)]
            counts[i]+=1; origins[i].add(str(row.ingest_lib))
    keep = counts>0
    keys=[k for k,ok in zip(keys,keep) if ok]
    x=x[keep]; metadata=metadata[keep]
    origins=[s for s,ok in zip(origins,keep) if ok]
    x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)
    y=np.array([molecules[k]['labels'] for k in keys],np.float32)
    fp=np.array([molecules[k]['fingerprint'] for k in keys],np.float32)
    target=np.concatenate([y,fp],axis=1)
    groups={s:np.array([i for i,k in enumerate(keys) if split[k]==s])
            for s in ['train','validation','evaluation','np_eval']}
    if smoke:
        groups={s:ids for s,ids in groups.items() if len(ids)>0}
        assert all(s in groups for s in ['train','validation','evaluation'])
    else:
        assert all(len(v)>0 for v in groups.values())
    assert not set(groups['train']) & set(groups.get('np_eval',[]))
    save('data_audit.json',dict(counts={s:len(v) for s,v in groups.items()}, energy=energy_audit,
        selected_raw_structures=len(selected), spectra_used=int(counts.sum()),
        motifs=motifs, limitations=['source-row capped at 3 spectra; not random spectrum sampling',
        '1 Da binning loses high-resolution detail','motifs are not chemical family taxonomy',
        'single pilot seed; hash structure split, not scaffold-disjoint',
        'formula ranking uses sampled candidate pool only; not competition MRR']))
    log(f'Data ready { {s:len(v) for s,v in groups.items()} }')
    # Persist prepared CPU data before any GPU training. A failure must not force
    # repeating the expensive chemistry and parquet scan to recover these features.
    tx,ty=prepare_inputs(x,metadata,counts[keep],target,'cpu')
    np.savez_compressed(OUT/'prepared_data.npz', inputs=tx.numpy(), targets=ty.numpy(),
                        keys=np.array(keys), **groups)
    if prepare_only:
        save('status.json',dict(status='PREPARED_ONLY',elapsed_seconds=time.monotonic()-START))
        return
    tx=tx.to(device); ty=ty.to(device)
    nlabels=target.shape[1]
    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder=torch.nn.Sequential(torch.nn.Linear(bins*2+5,256),torch.nn.ReLU(),
                                             torch.nn.Linear(256,128),torch.nn.ReLU())
            self.head=torch.nn.Linear(128,nlabels)
            self.decoder=torch.nn.Linear(128,bins*2)
        def forward(self,z): return self.head(self.encoder(z))
    predictions={}
    trainidx=groups['train']; valididx=groups['validation']
    def metrics(ids,p):
        truth=y[ids]; scores=p[ids,:len(motifs)]
        valid=[j for j in range(len(motifs)) if 0<truth[:,j].sum()<len(ids)]
        return dict(n=len(ids),macro_ap=float(np.mean([average_precision_score(truth[:,j],scores[:,j]) for j in valid])),
            macro_auc=float(np.mean([roc_auc_score(truth[:,j],scores[:,j]) for j in valid])),
            per_motif={list(motifs)[j]:dict(ap=float(average_precision_score(truth[:,j],scores[:,j])),
                      positive=int(truth[:,j].sum())) for j in valid})
    results={}
    for arm in ['metadata_only','supervised_spectra','masked_pretraining']:
        torch.manual_seed(SEED)
        model=Net().to(device)
        inputs=tx.clone()
        if arm=='metadata_only': inputs[:,:bins*2]=0
        optimizer=torch.optim.AdamW(model.parameters(),lr=0.001)
        if arm=='masked_pretraining':
            # Self-supervision ONLY on training molecules, including during masking.
            for epoch in range(1 if smoke else 8):
                for ids in np.array_split(np.random.default_rng(SEED+epoch).permutation(trainidx),max(1,(len(trainidx)+255)//256)):
                    b=inputs[ids]; mask=torch.rand_like(b[:,:bins*2])<0.30
                    masked=b.clone(); masked[:,:bins*2]*=~mask
                    reconstructed=model.decoder(model.encoder(masked))
                    loss=((reconstructed-b[:,:bins*2])**2*(1+50*(b[:,:bins*2]>0))*mask).sum()/mask.sum().clamp_min(1)
                    optimizer.zero_grad(); loss.backward(); optimizer.step()
        best=1e9; best_state=None
        for epoch in range(1 if smoke else 18):
            model.train()
            for ids in np.array_split(np.random.default_rng(SEED+epoch).permutation(trainidx),max(1,(len(trainidx)+255)//256)):
                logits=model(inputs[ids]); labels=ty[ids]
                loss=torch.nn.functional.binary_cross_entropy_with_logits(logits[:,:len(motifs)],labels[:,:len(motifs)])
                loss+=torch.nn.functional.binary_cross_entropy_with_logits(logits[:,len(motifs):],labels[:,len(motifs):])
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            model.eval()
            with torch.no_grad(): val=float(torch.nn.functional.binary_cross_entropy_with_logits(model(inputs[valididx]),ty[valididx]))
            if val<best: best=val; best_state=copy.deepcopy(model.state_dict())
            if time.monotonic()-START>1500: break
        model.load_state_dict(best_state); model.eval()
        with torch.no_grad(): p=torch.sigmoid(model(inputs)).cpu().numpy()
        predictions[arm]=p
        results[arm]={s:metrics(ids,p) for s,ids in groups.items() if s!='train'}
        torch.save(dict(state_dict={k:v.cpu() for k,v in model.state_dict().items()},
                        motifs=list(motifs), seed=SEED, arm=arm), OUT/f'{arm}.pt')
        log(f'{arm}: {results[arm]}')
        save('metrics.json',results)
    # Paired bootstrap of molecule-averaged binary cross entropy on held-out data.
    comparisons={}
    for panel in ['evaluation','np_eval']:
        if panel not in groups: continue
        ids=groups[panel]; truth=y[ids]
        losses={a:-(truth*np.log(np.clip(p[ids,:len(motifs)],1e-6,1-1e-6))+
                   (1-truth)*np.log(np.clip(1-p[ids,:len(motifs)],1e-6,1-1e-6))).mean(axis=1)
                for a,p in predictions.items()}
        comparisons[panel]={}
        for a,b in [('supervised_spectra','metadata_only'),('masked_pretraining','supervised_spectra')]:
            delta=losses[b]-losses[a]
            rng=np.random.default_rng(SEED)
            boot=[float(rng.choice(delta,len(delta),replace=True).mean()) for _ in range(50 if smoke else 1000)]
            comparisons[panel][a+'_vs_'+b]=dict(bce_improvement=float(delta.mean()),ci95=np.quantile(boot,[.025,.975]).tolist())
    save('comparisons.json',comparisons)
    np.savez_compressed(OUT/'predictions.npz',keys=np.array(keys),truth=y,**predictions)
    save('status.json',dict(status='CPU_SMOKE_COMPLETE' if smoke else 'COMPLETE',elapsed_seconds=time.monotonic()-START,
        device='cpu' if smoke else torch.cuda.get_device_name(0),seed=SEED,
        scientific_result=not smoke,upstream_commit='58bcf01dfedfccee57e9c019c5881debb8960c68'))
    log('COMPLETE. No submission.csv generated; this is an experiment only.')

if __name__=='__main__':
    try: main()
    except Exception as e:
        save('status.json',dict(status='FAILED',error=str(e),elapsed_seconds=time.monotonic()-START))
        raise
