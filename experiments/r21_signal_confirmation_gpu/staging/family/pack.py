"""Only observed spectra and proposed candidate structures enter this packer."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors, rdFingerprintGenerator
from pack_views import pack_views

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--queries', required=True)
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--out', required=True)
    args=parser.parse_args(); out=Path(args.out); out.mkdir(exist_ok=True, parents=True)
    assert rdBase.rdkitVersion == '2026.03.3', rdBase.rdkitVersion
    base=pd.read_csv(args.baseline,dtype=str,keep_default_na=False)
    assert list(base.columns)==['molecule_id','smiles'] and base.molecule_id.is_unique
    assert len(base)>0 and base.molecule_id.str.len().min()>0
    ids=base.molecule_id.tolist(); lists=[s.split(';') for s in base.smiles]
    assert all(1<=len(c)<=25 and all(c) for c in lists)
    # Explicit projection: query SMILES/formulas/identities cannot become model features.
    columns=['molecule_id','adduct','precursor_mz','ms2_mzs','ms2_normalized_intensities',
             'collision_energy_ev','collision_energy_orig_units','base_peak_intensity']
    frame=pd.read_parquet(args.queries,columns=columns)
    frame['molecule_id']=frame.molecule_id.astype(str)
    assert set(ids)<=set(frame.molecule_id)
    spectra,metadata,valid,audit=pack_views(frame,ids)
    unique=list(dict.fromkeys(s for c in lists for s in c)); lookup={s:i for i,s in enumerate(unique)}
    generator=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    bits=[]; supported=[]
    for s in unique:
        mol=Chem.MolFromSmiles(s)
        ok=mol is not None and len(Chem.GetMolFrags(mol))==1 and Chem.GetFormalCharge(mol)==0
        if ok:
            mass=rdMolDescriptors.CalcExactMolWt(mol)
            ok=8<=mol.GetNumHeavyAtoms()<=55 and mol.GetNumBonds()<=65 and 150<=mass<=750
        supported.append(bool(ok))
        # Unsupported rows are placeholders for tensor shape only and cannot move.
        bits.append(np.packbits(generator.GetFingerprintAsNumPy(mol)) if ok else np.zeros(256,np.uint8))
    offsets=np.r_[0,np.cumsum([len(c) for c in lists])]
    np.savez_compressed(out/'inference_arrays.npz',spectra=spectra,metadata=metadata,view_valid=valid,
                        offsets=offsets,cids=np.array([lookup[s] for c in lists for s in c],np.int64),
                        fp_bits=np.stack(bits),supported=np.array(supported,bool))
    (out/'inference_rows.json').write_text(json.dumps(dict(ids=ids,candidates=lists,unique_smiles=unique)),encoding='utf-8')
    report=dict(queries=len(ids),candidates=len(unique),supported_candidates=sum(supported),
                supported_queries=int(valid.any(1).sum()),views=audit,rdkit=rdBase.rdkitVersion,
                query_label_columns_used=False,molecule_id_used_only_for_alignment=True)
    (out/'packing_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('R14 PACK',len(ids),'queries',sum(supported),'supported candidates',flush=True)

if __name__=='__main__':main()
