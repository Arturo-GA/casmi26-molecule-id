"""Audit artifact consistency and close R32 without starting any next experiment."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *


def main():
    dest=HERE/'DAY1_FREEZE.json';assert not dest.exists()
    inp=read(HERE/'checks/input_audit.json');pre=read(HERE/'checks/preflight.json')
    bench=read(HERE/'checks/two_view_benchmark.json');obj=read(HERE/'checks/objective_audit.json')
    cover=read(HERE/'coverage.json');config=read(HERE/'config.json')
    assert inp['status']=='PASS_INPUT_AUDIT' and pre['status']=='PASS_PREFLIGHT'
    assert bench['status']=='PASS_TWO_VIEW_BENCHMARK' and obj['status']=='PASS_OBJECTIVE_AUDIT'
    assert inp['prepared_manifest_sha256']==sha(HERE/'prepared_manifest.json')
    assert inp['code_sha256']==sha(HERE/'audit_inputs.py')
    assert cover['code_sha256']==sha(HERE/'describe.py')
    for artifact in [pre,obj]:
        for name,digest in artifact['code'].items():assert sha(HERE/name)==digest,name
    assert bench['code_sha256']==sha(HERE/'benchmark_views.py')
    assert bench['preflight_sha256']==sha(HERE/'checks/preflight.json')
    assert config['model']==pre['architecture'] and config['parameters']==pre['configuration']['parameters']
    assert cover['fit']['identities']==113228 and cover['fit']['spectra']==631801
    assert cover['fit']['eight_paired_epoch_presentations']==1811648
    assert obj['gpu_cumulative_seconds']<1800 and cover['new_experiment_disk_gib']<15
    data_manifest=read(HERE/'prepared_manifest.json')
    for path in config['training_data_allowlist']:assert path in data_manifest['files']
    assert not config['main_training_started'] and not config['confirmation_access']
    smallfiles=['PROTOCOL.txt','PREPARATION_AMENDMENT.txt','MODEL_AND_DATA.txt','R33_PROTOCOL.txt','RESULTS.txt','config.json',
        'common.py','census.py','prepare.py','audit_inputs.py','foundation_model.py','training_io.py','preflight.py',
        'benchmark_views.py','scientific_objective.py','audit_objective.py','describe.py','finalize.py',
        'census_freeze.json','census.json','target_contract.json','panel_freeze.json','prepared_manifest.json','coverage.json',
        'checks/input_audit.json','checks/preflight.json','checks/two_view_benchmark.json','checks/objective_audit.json','resource_inventory.json']
    stamp=utc();summary=dict(status='DAY1_COMPLETE_AUDITED_TECHNICAL',completed_utc=stamp,
        scope='R32 data, model implementation, bounded technical tests, measured estimates and next-stage protocol',
        scientific_improvement_claimed=False,R33_started=False,Kaggle_notebooks_launched=0,submissions=0,
        model_parameters=16417911,fit_identities=113228,fit_spectra=631801,development_identities=4096,
        confirmation_identities_reserved=1024,gpu_cumulative_seconds=obj['gpu_cumulative_seconds'],
        GPU_peak_allocated_gib=pre['peak_allocated_gib'],GPU_peak_reserved_gib=pre['peak_reserved_gib'],
        local_R33_estimate_hours=[6,8],local_eight_epoch_compute_projection_hours=bench['eight_identity_epochs_hours'],
        Kaggle_GPU_remaining_hours_at_inventory=20.5,free_disk_gib=check_disk(),
        files={name:sha(HERE/name) for name in smallfiles},
        training_array_pins={name:data_manifest['files'][name] for name in config['training_data_allowlist']})
    save(dest,summary)
    old=read(HERE/'state.json');save(HERE/'checks/state_before_closeout.json',old)
    save(HERE/'state.json',dict(experiment='R32',stage='DAY1_COMPLETE_AUDITED_TECHNICAL',updated_utc=stamp,
        active_process=False,pid=None,main_training_started=False,next_stage='R33_PLAN_NOT_STARTED',
        gpu_cumulative_seconds=obj['gpu_cumulative_seconds'],freeze_sha256=sha(dest),
        incident_record='RESULTS.txt and checks/ archives; no pending technical failures'))
    entry=(f'\n\n{stamp} R32 DAY1 COMPLETE_AUDITED_TECHNICAL: 113228 fit identities / 631801 spectra; '
        '4096 development / 22139 spectra; 1024 own confirmation reserved. Identity/scaffold disjoint. '
        '16,417,911 parameter hierarchical spectrum encoder, 4096-bit + 105-property heads. '
        'Input audit, CPU/GPU FP32, masked-channel/layout invariance, controlled learning, exact resume, '
        '56400-peak backward and per-query objective audit PASS. '
        f'GPU technical sessions {obj["gpu_cumulative_seconds"]:.3f}s total (<30min); '
        'peak allocated 0.924GiB / reserved 1.256GiB, CPU1. '
        '8192-identity / 16384-view benchmark projects 4.59h for 8 identity epochs; plan 6-8h R33 local, '
        'not a measured Kaggle ETA. Kaggle 20.50h available at inventory; no remote launches/submissions. '
        'Rare support P1986 / I158 / B15 / Si15 / Se2; no generalization claim. '
        'R27/R21/R22 reserves unopened; one protected spectral duplicate identity excluded. '
        'R33 NOT STARTED; technical weights discarded/not reusable as scientific initialization. '
        'See experiments/r32_representation_foundation/RESULTS.txt, R33_PROTOCOL.txt, DAY1_FREEZE.json. '
        'No active R32 process; current authorization was day1.\n')
    for path in [ROOT/'experiments/STATUS.txt',ROOT/'CLAUDE.md']:
        assert 'R32 DAY1 COMPLETE_AUDITED_TECHNICAL' not in path.read_text(encoding='utf-8-sig')
        with path.open('a',encoding='utf-8') as f:f.write(entry)
    with (ROOT/'docs/CRONOGRAMA_REPRESENTACIONES_R32_20261102.txt').open('a',encoding='utf-8') as f:
        f.write('\n\nACTUALIZACIÓN TRAS R32 — '+stamp+'\n'
            'Día 1 completado y auditado; ver experiments/r32_representation_foundation/RESULTS.txt.\n'
            'Preparación terminada antes del rango inicial de 8–16 h. No se prolongó artificialmente.\n'
            'Datos: 113.228 moléculas fit / 631.801 espectros; 4.096 desarrollo; 1.024 reservadas.\n'
            'Modelo implementado: 16.417.911 parámetros. Pruebas GPU: 3 min 23 s acumulados.\n'
            'R33 local: 6–8 h de ejecución previstas, más implementación/revisión de controles;\n'
            'benchmark proyecta 4,59 h de cálculo en 8 épocas de identidad con dos vistas.\n'
            'Planificar 8–12 h para la etapa completa R33; antes se habían previsto 12–24 h.\n'
            'Cada época recorre todas las identidades; no todos los registros. Ocho épocas: 1.811.648 vistas.\n'
            'Ver protocolo congelado y rotación de vistas; no reutilizar pesos del smoke.\n'
            'Cuota Kaggle verificada: 20,50 h al inventario. No hay medición T4/P100 del nuevo modelo.\n'
            'Las estimaciones de R34–R37 se mantienen provisionales; no se infieren de este benchmark.\n'
            'R33 no iniciado. Ningún notebook o submission lanzado durante R32.\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['files','training_array_pins']},indent=2))


if __name__=='__main__':main()
