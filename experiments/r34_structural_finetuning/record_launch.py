"""Record an already running trainer, never start or retry it."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r34_common import *
from datetime import timedelta

s=read(HERE/'state.json');assert s['stage']=='TRAINING' and s['active_process'] and s['step']>=100
receipt=read(HERE/'launch_receipt.json');assert receipt['status']=='PROCESS_CREATED_PENDING_STEP_VERIFICATION'
assert (HERE/'models/initial.pt').exists() and (HERE/'models/last.pt').exists()
receipt.update(status='TRAINING_VERIFIED',confirmed_worker_pid=s['pid'],confirmed_utc=utc(),confirmed_step=s['step'],
    observed_seconds_per_step=s['seconds_per_step'],observed_remaining_step_hours=s['remaining_step_hours'],estimated_total_hours=[8,10])
save(HERE/'launch_receipt.json',receipt)
entry=(f'\n\n{utc()} R34 SCIENTIFIC TRAINING STARTED AND VERIFIED: explicit launch request. LocalRTX5070Ti,CPU1,FP32,6GiBcap; '
    '106531supervisedfit identities/63819scaffolds,4096internal selection,4096observed outerdevelopment; exclude6697R32fit identities sharing internal scaffolds. '
    '89246fit with nonidentical-fingerprint formula rivals,4472with close same-scaffold rivals. Two spectral arms: R33 initialization vs original random initialization, '
    '15,545,113trainable parameters each; independent acquisition-only control3,078,121parameters. Full spectral encoder plusFP4096/property105/true-formula candidate loss, '
    '8identityepochs,54062pairedsteps,1704496viewpresentations perarm. No formula/ID/source as predictor input. '
    'Inputaudit4,322,752negative targets/17sourcepins; technical reciprocal4formula-pairs learned8/8R33 and7/8scratch (FIT only,notgeneralization); '
    'CPU/GPU,metadata invariance,candidate-order invariance,exactresume,worst62840peakspair,and24evaluation ranking replays PASS. '
    'Technical weights not used scientifically. Benchmark0.5108s/pairedstep projects7.67h; retain8-10h total execution estimate,16h save-and-stopcap. '
    f'LauncherPID{receipt["pid"]},workerPID{s["pid"]},actualstep{s["step"]},observed{s["seconds_per_step"]:.3f}s/step,remainingcompute{s["remaining_step_hours"]:.2f}h. '
    'One training.lock,checkpoint every1000steps, no automatic retry. Best checkpoint selected only by internalMRR/BCE; outerdevelopment onceaftertraining, '
    'then fixed metrics saved pending independent audit. R33 saw internal identities in unsupervised pretraining; outerdevelopment already observed,notconfirmation. '
    'No Kaggle/submission/externaldata/NIST/automation; R32confirmation/R27fold0/R21R22 untouched. Read experiments/r34_structural_finetuning/state.json and receipt before further actions.\n')
for path in [ROOT/'experiments/STATUS.txt',ROOT/'CLAUDE.md']:
    assert 'R34 SCIENTIFIC TRAINING STARTED AND VERIFIED' not in path.read_text(encoding='utf-8-sig')
    with path.open('a',encoding='utf-8') as f:f.write(entry)
start=datetime.fromisoformat(receipt['launched_utc'].replace('Z','+00:00'));peru=timezone(timedelta(hours=-5))
start_peru=start.astimezone(peru);end_a=(start+timedelta(hours=8)).astimezone(peru);end_b=(start+timedelta(hours=10)).astimezone(peru)
(HERE/'LAUNCH_STATUS.txt').write_text(
    f'R34 esta entrenando en la RTX5070Ti local. Inicio: {start_peru:%Y-%m-%d %H:%M} Peru.\n'
    f'Estimacion de ejecucion:8-10h; ventana {end_a:%Y-%m-%d %H:%M} a {end_b:%H:%M} Peru.\n'
    'Lanzamiento verificado mediante pasos reales. No duplicar train.py ni reiniciar automaticamente.\n'
    f'Confirmacion paso{s["step"]};{s["seconds_per_step"]:.3f}s por paso conjunto; calculo restante{s["remaining_step_hours"]:.2f}h.\n'
    'Dos codificadores espectrales completos y un control de adquisicion, mismos lotes y presupuesto supervisado.\n'
    'Los15,5M parametros activos de cada codificador espectral incluyen sus cabezas de huella y propiedades.\n'
    'Se guardan checkpoints reanudables cada1000pasos. Mejor checkpoint por brazo: validacion interna.\n'
    'Al terminar: TRAINING_COMPLETE.json, inferencia en desarrollo ya observado, development_results.json\n'
    'y RUN_COMPLETE.json. La conclusion cientifica queda pendiente de revision independiente de calculos.\n'
    'Si aparece RUN_ERROR o TIME_LIMIT_SAVED, inspeccionar ultimo checkpoint y fase antes de decidir reanudar.\n'
    'No hay submission ni apertura de confirmacion; esta corrida no inicia otras automaticamente.\n',encoding='utf-8')
print(json.dumps(receipt,indent=2))
