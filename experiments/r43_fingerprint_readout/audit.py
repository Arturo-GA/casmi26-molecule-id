import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
def main():
    result=read(HERE/'INTERNAL_RESULTS.json');freeze=read(HERE/'INPUT_FREEZE.json')
    for p,h in freeze['files'].items():assert sha(ROOT/p)==h,p
    assert sha(HERE/'internal_scores.npz')==read(HERE/'SCORE_FREEZE.json')['scores_sha256']
    old=read(R36/'evaluation/internal_B/results.json')['arms']['mass_distance']['metrics']
    for k in METRICS:assert abs(result['reference_B'][k]-old[k])<1e-12
    assert result['selection']['selected']=='loglikelihood_mass', 'This closure is for the observed negative selection'
    assert result['status']=='READOUT_INCREMENT_NOT_ESTABLISHED'
    records=loadz(HERE/'calibration_metrics.npz');scores=loadz(HERE/'internal_scores.npz')
    meta=pd.read_parquet(R32/'data/training_identities.parquet').iloc[np.load(R34/'inputs/internal_ids.npy')];lookup={k:i for i,k in enumerate(read(R35/'ranking/identity_keys.json'))}
    checked=0
    for j,q in enumerate(records['rows']):
        lo,hi=scores['offsets'][q:q+2];hit=np.flatnonzero(scores['keys'][lo:hi]==lookup[meta.iloc[q].key])
        for c in range(6):
            v=np.zeros(4)
            if len(hit):
                s=scores['scores'][lo:hi,c];y=s[hit[0]];before=np.count_nonzero(s>y+1e-6);nt=np.count_nonzero(abs(s-y)<=1e-6)
                v=np.mean([[1/r if r<=25 else 0,r==1,r<=3,r<=25] for r in range(before+1,before+nt+1)],axis=0)
            np.testing.assert_allclose(v,records['metrics'][c,j],atol=1e-12,rtol=0);checked+=1
    review=dict(status='COMPLETE_AUDITED_NEGATIVE',utc=utc(),source_pins=len(freeze['files']),reconstructed_rankings=checked,
      prior_R36_reference_reproduced=True,scientific_status=result['status'],no_gpu=True,no_new_training=True,no_outer_development=True,no_external_test=True,no_sealed_access=True)
    save(HERE/'COMPLETED_REVIEW.json',review);state('COMPLETE_AUDITED_NEGATIVE',active_process=False,pid=None)
    (HERE/'REVIEWED_RESULTS.txt').write_text('R43 completo: lecturas alternativas no mejoran el control de R36.\n'
      'En A2095: MRR loglikelihood+masa .486576; coseno+masa .427367; Tanimoto+masa .425928.\n'
      'Se conserva la referencia. No se evalua otra receta sobre B ni se abre desarrollo externo.\n'
      'CPU16.84s; cero GPU y entrenamiento nuevo. Seleccion y12570rankings recalculados.\n'
      'El sesgo descriptivo de R41 no se corrige con estas dos lecturas. No refuta toda calibracion posible.\n'
      'Siguiente hipotesis: complementariedad real entre mediciones/energias antes de aprender una combinacion.\n',encoding='utf8')
    log('AUDIT_PASS',**review)
if __name__=='__main__':main()
