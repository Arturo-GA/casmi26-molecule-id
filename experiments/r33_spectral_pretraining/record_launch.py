"""Record observed training progress; never launch or retry a process."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r33_common import *

def main():
    s=read(HERE/'state.json');assert s['stage']=='TRAINING' and s['active_process'] and s['step']>=100
    receipt=read(HERE/'launch_receipt.json');receipt.update(confirmed_worker_pid=s['pid'],
        confirmed_utc=utc(),confirmed_step=s['step'],observed_seconds_per_step=s['seconds_per_step'])
    save(HERE/'launch_receipt.json',receipt)
    entry=(f'\n\n{utc()} R33 SCIENTIFIC TRAINING STARTED AND VERIFIED: explicit user authorization to start '
        'R33 now, external rare-molecule specialist deferred. Local RTX5070Ti, CPU1, FP32, GPU cap6GiB. '
        'Fresh seed32033; 16,417,911 total / 13,450,510 trainable parameters (structural heads reserved for R34), '
        'plus independent acquisition-only control675038 parameters. R32 data unchanged:113228fit identities, '
        '631801spectra,4096development,1024confirmation untouched.8full identity epochs,2rotating views,'
        '1811648presentations,57467steps. SmokePASS:worstpair62840peaks,exactresume both optimizers, '
        'metadata control ignores peaks, evaluation/training loss agreement. '
        f'Worker PID{s["pid"]}, launcher PID{receipt["pid"]}, fresh start{receipt["launched_utc"]}; '
        f'actual step{s["step"]}, {s["seconds_per_step"]:.3f}s/step, '
        f'remaining compute projection{s["remaining_step_hours"]:.2f}h; retain6-8h full execution estimate,10hcap. '
        'Initial validation and initial/last checkpoints written; checkpoint every1000steps+epochs. '
        'ONE process holds training.lock; no automatic retries. Read R33state/training_error/receipt before actions. '
        'No Kaggle launch/submission/newexternaldata/NIST; reserved R27/R21/R22 unopened. '
        'On completion inspect TRAINING_COMPLETE.json and learning_curve; structural probe still required, '
        'no molecular-identification claim from pretext losses. External source plan in R33/EXTERNAL_RARE_NEXT.txt.\n')
    for path in [ROOT/'experiments/STATUS.txt',ROOT/'CLAUDE.md']:
        assert 'R33 SCIENTIFIC TRAINING STARTED AND VERIFIED' not in path.read_text(encoding='utf-8-sig')
        with path.open('a',encoding='utf-8') as f:f.write(entry)
    (HERE/'LAUNCH_STATUS.txt').write_text(
        'R33 está entrenando en la GPU local. Inicio: '+receipt['launched_utc']+'\n'
        'Recibo verificado contra pasos reales, no solo contra la existencia del proceso.\n'
        'Consultar state.json y training_error.log; no duplicar train.py.\n'
        'La ejecución guarda last cada1000pasos y al terminar cada época.\n'
        'Al completar ocho épocas, termina automáticamente y deja TRAINING_COMPLETE.json.\n'
        'Al llegar a10h guarda y se detiene; no relanzar sin reconciliar checkpoint/estado.\n'
        'R33 mide aprendizaje de representaciones. La sonda estructural y controles de\n'
        'recuperación se revisan después; no hay submission ni confirmación en esta corrida.\n'
        'Fuentes externas: plan documentado, todavía no incorporadas.\n',encoding='utf-8')
    print(json.dumps(receipt,indent=2))

if __name__=='__main__':main()
