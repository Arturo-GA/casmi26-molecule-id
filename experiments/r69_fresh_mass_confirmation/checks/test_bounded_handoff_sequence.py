"""Offline finite-sequence tests using a fake SDK; no actual Kaggle calls."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
from types import SimpleNamespace, ModuleType
from contextlib import contextmanager, redirect_stdout
from unittest.mock import patch
import hashlib, importlib.util, io, json, shutil, sys, uuid

CHECKS = Path(__file__).resolve().parent
EXP = CHECKS.parent
SOURCE = EXP / 'bounded_handoff.py'
PIN = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
spec = importlib.util.spec_from_file_location('r69_sequence_review', SOURCE)
controller = importlib.util.module_from_spec(spec); spec.loader.exec_module(controller)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def scenario(mode):
    base = CHECKS / ('sequence_fixture_' + uuid.uuid4().hex); base.mkdir()
    cons = base / 'consumers'; upload = cons / 'upload'; upload.mkdir(parents=True)
    (upload / 'payload.txt').write_text('synthetic; no data/model', encoding='utf-8')
    manifest = dict(files={'payload.txt': controller.sha(upload / 'payload.txt')})
    write(upload / 'launch_manifest.json', manifest)
    write(cons / 'remote_verify/launch_manifest.json', manifest)
    write(cons / 'remote_verify/dataset-metadata.json', {'info': {'isPrivate': True}})
    launches = {}
    for arm in ('baseline_observer', 'mass_delta_only'):
        folder = cons / 'launch' / arm; folder.mkdir(parents=True)
        (folder / 'kernel.py').write_text('pass # synthetic fixture', encoding='utf-8')
        meta = dict(id='fixture/' + arm, title='Fixture ' + arm, is_private=True, enable_gpu=True, enable_internet=False)
        write(folder / 'kernel-metadata.json', meta)
        launches[arm] = dict(ref=meta['id'], kernel_sha256=controller.sha(folder / 'kernel.py'),
                             metadata_sha256=controller.sha(folder / 'kernel-metadata.json'))
    build = dict(manifest_sha256=controller.sha(upload / 'launch_manifest.json'), launches=launches)
    write(cons / 'BUILD.json', build)
    cpu_build = base / 'pubchem_preflight/revisions/v2/BUILD.json'; write(cpu_build, {'synthetic': True})
    write(base / 'review.json', dict(status='PASS_SYNTHETIC_SEQUENCE_FIXTURE_ONLY', controller_sha256=PIN))
    config = dict(status='READY_FOR_BOUNDED_R69_HANDOFF', coordinator_sha256=PIN,
        consumer_build_sha256=controller.sha(cons / 'BUILD.json'),
        cpu_build_relative_path=cpu_build.relative_to(base).as_posix(), cpu_build_sha256=controller.sha(cpu_build),
        review_path='review.json', review_sha256=controller.sha(base / 'review.json'),
        consumer_manifest_sha256=build['manifest_sha256'], cpu_kernel='fixture/cpu', cpu_version=3)
    write(base / 'HANDOFF_READY.json', config)
    pushes = []; downloads = []; events = []

    class API:
        def authenticate(self):
            if mode == 'auth_error': raise RuntimeError('simulated authentication failure')
        def kernels_status(self, ref):
            events.append(('status', ref))
            if mode == 'new_script_then_complete' and not getattr(self, 'seen_new_script', False):
                self.seen_new_script = True
                return SimpleNamespace(status='KernelWorkerStatus.NEW_SCRIPT')
            failed = (mode == 'control_error' and ref == 'fixture/baseline_observer') or (mode == 'mass_error' and ref == 'fixture/mass_delta_only')
            return SimpleNamespace(status='KernelWorkerStatus.ERROR' if failed else 'KernelWorkerStatus.COMPLETE')
        def kernels_list(self, **kwargs):
            return [SimpleNamespace(ref='fixture/existing')] if mode == 'existing_remote' else []
        def kernels_push(self, folder, timeout):
            arm = Path(folder).name
            assert (cons / ('launch_' + arm + '.json')).exists(), 'Push occurred before durable intent'
            assert controller.read(cons / ('launch_' + arm + '.json'))['status'] == 'PUSH_INTENT'
            pushes.append(arm); events.append(('push', arm))
            assert timeout == '11100'
            if mode == 'ambiguous_push': return None
            ref = '/code/fixture/wrong' if mode == 'wrong_ref' else '/code/fixture/' + arm
            return SimpleNamespace(to_dict=lambda: dict(versionNumber=1, ref=ref))
        @contextmanager
        def build_kaggle_client(self):
            hours = 6.1 if mode == 'low_quota' else 12
            quota = SimpleNamespace(total_time_allowed=timedelta(hours=hours), time_used=timedelta(), time_reserved=timedelta())
            service = SimpleNamespace(get_accelerator_quota_statistics=lambda _: SimpleNamespace(gpu_quota=quota))
            yield SimpleNamespace(kernels=SimpleNamespace(kernels_api_client=service))

    fake_api = ModuleType('kaggle.api.kaggle_api_extended'); fake_api.KaggleApi = API
    fake_types = ModuleType('kagglesdk.kernels.types.kernels_api_service')
    fake_types.ApiGetAcceleratorQuotaStatisticsRequest = lambda: object()

    def fetch(api, ref, version, folder, name, expected=None):
        downloads.append((ref, version, name)); path = Path(folder) / name
        if mode == 'partial_download' and ref == 'fixture/baseline_observer': raise OSError('simulated incomplete download')
        if name == 'r69_cpu_complete.json':
            write(path, dict(status='COMPLETE_VALIDATED', report_sha256='synthetic'))
        elif name == 'r69_pubchem_preflight.json':
            write(path, dict(synthetic=True))
        elif name == 'r68_complete.json':
            write(path, dict(files={}))
        else: raise AssertionError('Unexpected synthetic download')
        return path

    def cpu_gate(*args):
        if mode == 'cpu_gate_failure': raise AssertionError('simulated failed CPU gate')
        return dict(status='PASS_REAL40_CPU_RELEASE_GATE')

    def consumer_gate(folder, arm, build):
        events.append(('consumer_gate', arm))
        if mode == 'control_gate_failure' and arm == 'baseline_observer': raise AssertionError('simulated failed control integrity')
        return dict(status='PASS_CONSUMER_HANDOFF_TECHNICAL_GATE', complete_sha256=controller.sha(Path(folder) / 'r68_complete.json'))

    error = None
    fake_modules = {'kaggle.api.kaggle_api_extended': fake_api, 'kagglesdk.kernels.types.kernels_api_service': fake_types}
    with patch.dict(sys.modules, fake_modules), patch.object(controller, 'HERE', base), patch.object(controller, 'CONSUMERS', cons), \
         patch.object(controller, 'fetch', fetch), patch.object(controller, 'validate_cpu', cpu_gate), \
         patch.object(controller, 'validate_cpu_completion', lambda *args: None), \
         patch.object(controller, 'validate_consumer', consumer_gate), patch.object(controller.time, 'sleep', lambda _: None), redirect_stdout(io.StringIO()):
        try: controller.main(controller.sha(base / 'HANDOFF_READY.json'))
        except (AssertionError, RuntimeError, OSError) as exc: error = type(exc).__name__
        count = len(pushes)
        # A second call with the same durable lock must not dispatch anything.
        try: controller.main(controller.sha(base / 'HANDOFF_READY.json'))
        except FileExistsError: pass
        else: raise AssertionError('Second coordinator did not stop at existing lock')
        assert len(pushes) == count
    state = controller.read(base / 'handoff_state.json')
    assert (base / 'handoff.lock').exists() and (base / 'handoff_exit.json').exists()
    expected = 2 if mode in ('success', 'new_script_then_complete', 'mass_error') else 0 if mode in ('auth_error', 'cpu_gate_failure', 'low_quota', 'existing_remote') else 1
    assert len(pushes) == expected, (mode, pushes)
    if mode in ('success', 'new_script_then_complete'):
        assert error is None and state['status'] == 'BOTH_ARMS_COMPLETE_FROZEN_AWAITING_BLIND_EVALUATION'
        assert events.index(('consumer_gate', 'baseline_observer')) < events.index(('push', 'mass_delta_only'))
    else:
        assert error and state['status'] == 'STOPPED_RECONCILE_BEFORE_ANY_RETRY'
    assert all(version == (3 if ref == 'fixture/cpu' else 1) for ref, version, _ in downloads)
    assert state['labels_loaded'] is False and state['submission'] is False
    result = dict(scenario=mode, status='PASS', gpu_push_calls_simulated=len(pushes),
                  repeat_coordinator_blocked=True, terminal_state=state['status'], network_used=False)
    assert base.resolve().parent == CHECKS.resolve() and base.name.startswith('sequence_fixture_')
    shutil.rmtree(base)
    return result


cases = [scenario(mode) for mode in ('success', 'new_script_then_complete', 'cpu_gate_failure', 'low_quota', 'existing_remote',
    'ambiguous_push', 'wrong_ref', 'control_error', 'control_gate_failure', 'mass_error', 'partial_download', 'auth_error')]
assert controller.sha(SOURCE) == PIN, 'Coordinator changed during testing; rerun final bytes'
report = dict(utc=datetime.now(timezone.utc).isoformat(), status='PASS_BOUNDED_HANDOFF_SEQUENCE_TESTS',
    controller_sha256=PIN, test_sha256=controller.sha(Path(__file__)), cases=cases,
    pure_validation_functions_mocked_to_isolate_orchestration=True,
    actual_Kaggle_calls=0, actual_GPU_jobs=0, labels_read=False, reminders_created=False,
    scope='Finite orchestration and durable intents only; scientific/technical data gates tested separately.')
write(CHECKS / 'BOUNDED_HANDOFF_SEQUENCE_TESTS.json', report)
print(json.dumps(report, indent=2))
