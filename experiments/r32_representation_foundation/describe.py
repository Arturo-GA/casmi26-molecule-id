"""Final coverage after cleaning; metadata/fit-development only, no sealed outcomes."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)


def main():
    data=HERE/'data';ids=pd.read_parquet(data/'training_identities.parquet');meta=pd.read_parquet(data/'packed_metadata.parquet')
    stats=read(data/'fit_statistics.json');contract=read(HERE/'target_contract.json')
    sources=['enveda-180','pluskal_ms2','riken','gnps','massbank','mona','spectraverse','msdial','drug_plus','enveda-np-examples','masaryk']
    instruments=['missing','timsTOF','Orbitrap/Q Exactive','other TOF','other reported']
    symbols=['B','C','N','O','F','Si','P','S','Cl','Se','Br','I'];out={}
    for role,code in [('fit',0),('development',1)]:
        s=ids[ids.role==role];m=meta[meta.role==code];counts=m.groupby('molecule_index').size()
        out[role]=dict(identities=len(s),spectra=len(m),scaffolds=int(s.scaffold_group.nunique()),
            elements={symbol:int(s.elements.str.split(',').map(lambda values:str(z) in values).sum()) for symbol,z in zip(symbols,contract['elements'])},
            source_spectra={sources[int(k)]:int(v) for k,v in m.source.value_counts().items()},
            instrument_spectra={instruments[int(k)]:int(v) for k,v in m.instrument.value_counts().items()},
            adduct_spectra={contract['adducts'][int(k)]:int(v) for k,v in m.adduct.value_counts().items()},
            energy_known=int(m.ce_known.sum()),energy_missing=int((~m.ce_known).sum()),
            identities_with_multiple_records=int((counts>1).sum()),
            identity_view_quantiles=np.quantile(counts,[0,.5,.9,1]).tolist(),
            paired_epoch_presentations=int(len(s)*2),eight_paired_epoch_presentations=int(len(s)*16),
            unique_records_seen_in_eight_paired_epochs_rotating_by_two=int(np.minimum(counts,16).sum()))
    peaks=np.load(data/'spectra.npy',mmap_mode='r');over=0
    for lo in range(0,len(peaks),1000000):over+=int((peaks[lo:lo+1000000,0]>=1500).sum())
    support=(np.load(data/'properties_train.npy',mmap_mode='r')[ids.role.to_numpy()=='fit']>0).sum(0)
    out['properties']={name:dict(positive_fit_identities=int(n),active=bool(active)) for name,n,active in zip(contract['property_names'],support,stats['property_active'])}
    out['fingerprint']=dict(bits=4096,constant_zero_bits=int((np.array(stats['fingerprint_frequency'])==0).sum()),
        constant_one_bits=int((np.array(stats['fingerprint_frequency'])==1).sum()))
    out['mass_reconstruction']=dict(all_peaks=int(len(peaks)),peaks_outside_1500_bin_decoder=over,
        out_of_range_peaks_retained_as_input=True,out_of_range_masses_never_selected_as_masked_mass_target=True)
    out['new_experiment_disk_gib']=sum(p.stat().st_size for p in HERE.rglob('*') if p.is_file())/1024**3
    out['free_disk_gib']=check_disk();out['utc']=utc();out['code_sha256']=sha(Path(__file__))
    save(HERE/'coverage.json',out)
    print(json.dumps({k:v for k,v in out.items() if k!='properties'},indent=2))


if __name__=='__main__':main()
