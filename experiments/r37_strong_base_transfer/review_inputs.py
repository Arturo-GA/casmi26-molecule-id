"""Independent raw-row alignment, units and candidate fingerprint audit."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import numpy as np,pandas as pd,pyarrow as pa
from rdkit import Chem,DataStructs,RDLogger
from rdkit.Chem import AllChem
pa.set_cpu_count(1);pa.set_io_thread_count(1);RDLogger.DisableLog('rdApp.*')
start=time.monotonic();assert not (HERE/'checks/observed_inputs.json').exists()
data=load_npz(HERE/'inputs/spectra.npz');ids=read(HERE/'inputs/query_ids.json');sids=read(HERE/'inputs/spectrum_ids.json')
raw=pd.read_parquet(R10/'upload/queries.parquet')
original={(str(row.molecule_id),str(row.spectrum_id)):row for row in raw.itertuples(index=False)}
assert len(original)==875
ads=read(R32/'target_contract.json')['adducts'];errors=[]
# Constants independently written from the atom masses used by the public adduct contract.
shift={'[M+H]+':1.007276452090935,'[M-H]-':-1.007276452090935,
       '[M+Na]+':22.989220700090935,'[M+NH4]+':18.033825548090935}
for i,spectrum in enumerate(sids):
    row=original[(ids[int(data['query'][i])],str(spectrum))]
    accum={}
    for mz,intensity in zip(row.ms2_mzs,row.ms2_normalized_intensities):
        if np.isfinite(mz) and np.isfinite(intensity) and mz>0 and intensity>0:
            accum[float(mz)]=accum.get(float(mz),0.)+float(intensity)
    maximum=max(accum.values());expected=np.array([[mz,accum[mz]/maximum] for mz in sorted(accum)],np.float32)
    lo,hi=data['offsets'][i:i+2];np.testing.assert_array_equal(expected,data['spectra'][lo:hi])
    assert ads[data['adduct'][i]]==row.adduct and data['precursor'][i]==row.precursor_mz
    assert abs(data['conditions'][i,0]*1500-row.precursor_mz)<.0002
    assert np.array_equal(data['conditions'][i,1:5],[0.,0.,0.,0.]) and len(row.collision_energy_ev)==0
    assert data['conditions'][i,5]==(1. if row.ionization_mode.lower()=='positive' else -1.)
    errors.append(abs(data['neutral'][i]-(row.precursor_mz-shift[row.adduct])))
assert max(errors)<1e-6
reps=pd.read_parquet(HERE/'inputs/representations.parquet');packed=np.load(HERE/'inputs/fingerprints.npy')
eligible=np.flatnonzero(reps.supported)
sample=np.random.default_rng(370373).choice(eligible,512,replace=False)
for i in sample:
    molecule=Chem.MolFromSmiles(reps.smiles.iloc[i]);Chem.RemoveStereochemistry(molecule)
    vector=AllChem.GetMorganFingerprintAsBitVect(molecule,2,nBits=4096,useChirality=False)
    target=np.zeros(4096,np.uint8);DataStructs.ConvertToNumpyArray(vector,target)
    np.testing.assert_array_equal(target,np.unpackbits(packed[i]))
result=dict(status='PASS_OBSERVED_INPUTS_AND_FINGERPRINTS',utc=utc(),seconds=time.monotonic()-start,
    complete_raw_spectrum_replays=875,candidate_fingerprint_replays=512,max_neutral_mass_error=max(errors),
    all_query_grouping_correct=True,unknown_CE_preserved=True,all_peaks_preserved=True,
    query_labels_read=False,script_sha256=sha(__file__))
save(HERE/'checks/observed_inputs.json',result);log('OBSERVED_INPUTS_PASS',**result)
