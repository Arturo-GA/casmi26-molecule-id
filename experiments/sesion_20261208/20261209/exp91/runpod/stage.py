"""EXP91 stage: send exp91/stage/in to /workspace/c0/in (sha256-verified), then start setup.sh -> run_exp91.sh detached.
Binary pipe done with subprocess (PowerShell 5.1 pipes would corrupt the tar). No credentials are sent."""
import hashlib, shlex, subprocess, sys, tarfile, io
from pathlib import Path

HERE = Path(__file__).resolve().parent
IN = HERE.parent / 'stage' / 'in'
PY = sys.executable
ssh = shlex.split(subprocess.check_output([PY, '-B', str(HERE / 'pod_ctl.py'), 'sshcmd'], text=True).strip())
R = '/workspace/c0'

files = sorted(p for p in IN.rglob('*') if p.is_file())
lines = []
for p in files:
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    lines.append(f'{h}  {p.relative_to(IN).as_posix()}')
(HERE / 'PAYLOAD_SHA256').write_text('\n'.join(lines) + '\n', encoding='utf-8')
buf = io.BytesIO()
remote = (f"mkdir -p {R}/in {R}/logs {R}/markers && tar --no-same-owner -xf - -C {R}/in && cd {R}/in && "
          f"sha256sum -c --quiet PAYLOAD_SHA256 && sed -i 's/\\r$//' *.sh && chmod +x *.sh && date -u +%FT%TZ > PAYLOAD_OK && echo PAYLOAD PASS")
proc = subprocess.Popen(ssh + [remote], stdin=subprocess.PIPE)
with tarfile.open(fileobj=proc.stdin, mode='w|') as tf:
    for p in files:
        tf.add(p, arcname=p.relative_to(IN).as_posix())
    data = (HERE / 'PAYLOAD_SHA256').read_bytes()
    ti = tarfile.TarInfo('PAYLOAD_SHA256'); ti.size = len(data)
    tf.addfile(ti, io.BytesIO(data))
proc.stdin.close()
rc = proc.wait()
print('transfer rc', rc, 'files', len(files), flush=True)
if rc != 0:
    sys.exit(rc)
start = (f"cd {R} && setsid -f nohup bash -c 'bash {R}/in/setup.sh > {R}/logs/setup_stdout.log 2>&1; "
         f"bash {R}/in/run_exp91.sh > {R}/logs/run_stdout.log 2>&1' > /dev/null 2>&1 < /dev/null; echo started")
print(subprocess.run(ssh + [start], capture_output=True, text=True, timeout=90).stdout.strip())
