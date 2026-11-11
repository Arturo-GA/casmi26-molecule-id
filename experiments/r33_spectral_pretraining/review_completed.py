"""Replay saved development metrics and report R33 without new model fitting."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r33_common import *
import numpy as np

def bootstrap_difference(values,scaffolds,seed=33008):
    unique,inverse,count=np.unique(scaffolds,return_inverse=True,return_counts=True)
    sums=np.zeros(len(unique));np.add.at(sums,inverse,values)
    if len(unique)<2:return None
    rng=np.random.default_rng(seed);samples=[]
    for lo in range(0,5000,100):
        pick=rng.integers(len(unique),size=(min(100,5000-lo),len(unique)))
        samples.extend((sums[pick].sum(1)/count[pick].sum(1)).tolist())
    return np.quantile(samples,[.025,.975]).tolist()

def main():
    dest=HERE/'PRETRAINING_REVIEW.json';assert not dest.exists()
    done=read(HERE/'TRAINING_COMPLETE.json');checkpoint=read(HERE/'checks/completed_checkpoint_audit.json')
    assert checkpoint['status']=='PASS_COMPLETED_CHECKPOINT_AUDIT'
    freeze=read(HERE/'RUN_FREEZE.json');curve=read(HERE/'learning_curve.json');groups=read(HERE/'inputs/groups.json')
    normalizers=np.array(curve['normalizers']);history=[];pins={}
    planned=np.load(HERE/'inputs/train_pairs.npy');assert planned.size==done['presentations']
    assert len(np.unique(planned))==done['expected_unique_records']
    previous_rows=None
    for e in range(9):
        label='epoch00_initial' if e==0 else f'epoch{e:02d}'
        path=HERE/f'evaluation/{label}_per_query.npz';a=np.load(path);j=read(HERE/f'evaluation/{label}.json')
        pins[path.relative_to(HERE).as_posix()]=sha(path)
        values=a['values'].astype(float);mol=a['molecules'];rows=a['rows']
        assert values.shape==(8192,9) and np.isfinite(values).all()
        ids,inverse,count=np.unique(mol,return_inverse=True,return_counts=True);assert len(ids)==4096 and (count==2).all()
        sums=np.zeros((len(ids),9));np.add.at(sums,inverse,values);byid=sums/count[:,None];means=byid.mean(0)
        np.testing.assert_allclose(means,j['strata']['all']['values'],rtol=1e-10,atol=1e-10)
        score=float(np.sum(means[:4]/normalizers))
        np.testing.assert_allclose(score,curve['history'][e]['score'],rtol=1e-10,atol=1e-10)
        if previous_rows is not None:assert np.array_equal(rows,previous_rows)
        previous_rows=rows.copy()
        history.append(dict(epoch=e,main_mass=float(means[0]),control_mass=float(means[4]),
            prior_mass=float(means[8]),main_contrast=float(means[3]),control_contrast=float(means[7]),selection_score=score))
    assert int(np.argmin([r['selection_score'] for r in history]))==8
    scaffold=np.array([groups[str(i)]['scaffold'] for i in ids]);rare=np.array([groups[str(i)]['rare'] for i in ids])
    close=np.array([groups[str(i)]['close'] for i in ids]);strata={'all':np.ones(len(ids),bool),'rare':rare,'common':~rare,'close_isomer':close}
    results={}
    for name,select in strata.items():
        v=byid[select];diff=v[:,0]-v[:,4]
        results[name]=dict(identities=len(v),scaffolds=len(np.unique(scaffold[select])),main_mass_loss=float(v[:,0].mean()),
            control_mass_loss=float(v[:,4].mean()),relative_mass_loss_reduction_percent=float(100*(1-v[:,0].mean()/v[:,4].mean())),
            mean_main_minus_control=float(diff.mean()),descriptive_scaffold_bootstrap_ci95=bootstrap_difference(diff,scaffold[select]),
            improved_identities=int((diff<0).sum()),worsened_identities=int((diff>0).sum()))
    log=[json.loads(line) for line in (HERE/'logs/train_attempt1.jsonl').read_text().splitlines() if line.strip()]
    steps=[r['step'] for r in log];assert steps==sorted(set(steps)) and steps[-1]==57467
    assert log[-1]['presentations']==1811648 and (HERE/'training_error.log').stat().st_size==0
    initial=history[0];final=history[-1]
    result=dict(status='PRETRAINING_AUDITED_POSITIVE_AUXILIARY_SIGNAL_STRUCTURAL_PROBE_PENDING',utc=utc(),
        epochs=8,steps=57467,presentations=1811648,unique_records_in_replayed_plan=len(np.unique(planned)),
        elapsed_seconds=done['elapsed_seconds'],development_identities=4096,development_scaffolds=len(np.unique(scaffold)),
        metric_replays=9,checkpoint_audit='PASS',training_log_events=len(log),history=history,strata=results,
        structural_head_training=False,structural_probe_executed=False,molecular_identification_accuracy_measured=False,
        Kaggle_submission=False,confirmation_access=False,external_data_added=False,
        limitations=['One seed; development selected the checkpoint; confidence intervals are descriptive, not confirmation.',
            'Acquisition control has fewer parameters; no claim of a matched-capacity ablation.',
            'Contrastive negatives are not restricted to same-formula isomers.',
            'Rare development:110P,16I,2Si,1Se,0B; subgroup average does not establish B/Si/Se robustness.',
            'Pretext objectives do not predict a molecule ranking or a leaderboard score.'],
        files=pins,code_sha256=sha(Path(__file__)))
    save(dest,result)
    text=(
        'R33 — Resultado del preentrenamiento, 3 de noviembre de 2026\n\n'
        'Terminó correctamente a las 05:31 UTC / 00:31 de Perú, en 4 h 29 min.\n'
        'Ocho épocas completas por identidad, 57.467 pasos y 1.811.648 presentaciones.\n'
        '113.228 moléculas de entrenamiento; 4.096 de desarrollo con esqueletos\n'
        'separados. El plan reproducido cubre 606.596 registros espectrales únicos.\n\n'
        'RESULTADO REAL\n'
        f'Pérdida de masas ocultas: {initial["main_mass"]:.4f} inicialmente → {final["main_mass"]:.4f} al finalizar.\n'
        f'Control de adquisición sin picos: {final["control_mass"]:.4f}; prior global: {final["prior_mass"]:.4f}.\n'
        f'Reducción frente al control: {results["all"]["relative_mass_loss_reduction_percent"]:.2f}%. Esto es reducción de pérdida,\n'
        'no un porcentaje de estructuras correctamente identificadas.\n'
        f'En 129 moléculas del grupo raro: {results["rare"]["relative_mass_loss_reduction_percent"]:.2f}% menos pérdida.\n'
        f'En 258 con isómero cercano: {results["close_isomer"]["relative_mass_loss_reduction_percent"]:.2f}% menos pérdida.\n'
        'Ese último resultado reconstruye picos de esas consultas; NO mide elegir\n'
        'la estructura correcta entre sus isómeros.\n\n'
        f'Pérdida de contraste entre vistas: {final["main_contrast"]:.4f} frente a {final["control_contrast"]:.4f} del control.\n'
        'Los negativos no están restringidos a moléculas de igual fórmula: no usar\n'
        'esa mejora como tasa de reconocimiento de isómeros o de moléculas del test.\n'
        'El criterio compuesto de desarrollo mejoró en las ocho épocas; la octava\n'
        'fue la mejor. El avance final fue menor: no demuestra una convergencia total.\n\n'
        'AUDITORÍA Y ARTEFACTOS\n'
        'Hashes de código/planes y checkpoints correctos. Pesos iniciales y finales\n'
        'coinciden con los hashes registrados en sus evaluaciones. Último y mejor\n'
        'checkpoint tienen los mismos pesos finales. Se verificaron los dos\n'
        'optimizadores/schedulers y las 9 agregaciones de métricas de desarrollo.\n'
        'Logs sin errores. GPU liberada al terminar; no se lanzó otra ejecución.\n'
        'Se añadieron intervalos descriptivos por remuestreo de esqueletos en el JSON;\n'
        'no son confirmación independiente, porque el checkpoint se eligió en desarrollo.\n\n'
        'LO QUE SIGUE SIN ESTAR DEMOSTRADO\n'
        'Las cabezas de huellas moleculares y de 105 propiedades siguen sin entrenar,\n'
        'como estaba previsto para R33. Lo obtenido es un codificador preentrenado.\n'
        'Falta la sonda estructural: comparar el codificador congelado con su versión\n'
        'aleatoria y con adquisición solamente, usando el mismo lector de propiedades.\n'
        'Después corresponde medir recuperación y ranking entre isómeros.\n'
        'La confirmación de 1.024 moléculas permanece reservada. No hay submission\n'
        'nueva, puntuación Kaggle ni estimación de medalla derivable de estas pérdidas.\n'
        'B/Si/Se siguen sin tamaño suficiente para conclusiones; los raros son\n'
        'principalmente fósforo. Datos externos y especialista continúan como etapa\n'
        'posterior documentada en EXTERNAL_RARE_NEXT.txt.\n')
    (HERE/'RESULTS_PRETRAINING.txt').write_text(text,encoding='utf-8')
    entry=(f'\n\n{utc()} R33 PRETRAINING COMPLETED AND AUDITED: finished2026-11-03T05:31UTC/00:31Peru, '
        '4h29m,8epochs,57467steps,1811648presentations,606596unique records in replayed plan. '
        '4096development identities/3519scaffolds. Final masked-mass loss5.179276 vs acquisition5.561986 '
        f'({results["all"]["relative_mass_loss_reduction_percent"]:.2f}% reduction), rare129 '
        f'{results["rare"]["relative_mass_loss_reduction_percent"]:.2f}%, close258 '
        f'{results["close_isomer"]["relative_mass_loss_reduction_percent"]:.2f}%. These are pretext losses, NOT identification accuracy. '
        'Final contrast.074714 vs1.116815; negatives not restricted to isomers. Best epoch8. '
        'Checkpoint/code/plan hashes and9metric aggregations PASS; no training errors. '
        'No active process/GPU free. Structural heads untrained and structural probe PENDING; '
        'no new GPU run, Kaggle submission, external data or confirmation access. '
        'See R33/RESULTS_PRETRAINING.txt and PRETRAINING_REVIEW.json. Do not restart completed train.py.\n')
    for path in [ROOT/'experiments/STATUS.txt',ROOT/'CLAUDE.md']:
        assert 'R33 PRETRAINING COMPLETED AND AUDITED' not in path.read_text(encoding='utf-8-sig')
        with path.open('a',encoding='utf-8') as file:file.write(entry)
    print(json.dumps({k:v for k,v in result.items() if k not in ['files','history']},indent=2))

if __name__=='__main__':main()
