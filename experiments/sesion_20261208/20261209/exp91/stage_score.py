"""Send score_in/*.json + score_exp91.sh to the pod and start the scorer detached (waits for DONE)."""
import io, shlex, subprocess, sys, tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
ssh = shlex.split(subprocess.check_output([sys.executable, '-B', str(HERE / 'pod_ctl.py'), 'sshcmd'], text=True).strip())
R = '/workspace/c0/in'
p = subprocess.Popen(ssh + [f"mkdir -p {R}/score_in && tar --no-same-owner -xf - -C {R} && sed -i 's/\\r$//' {R}/score_exp91.sh && echo OK"],
                     stdin=subprocess.PIPE)
with tarfile.open(fileobj=p.stdin, mode='w|') as tf:
    for f in sorted((E / 'score_in').glob('runner_*.json')):
        tf.add(f, arcname=f'score_in/{f.name}')
    tf.add(E / 'pod' / 'score_exp91.sh', arcname='score_exp91.sh')
p.stdin.close(); print('rc', p.wait())
st = "setsid -f nohup bash /workspace/c0/in/score_exp91.sh > /workspace/c0/logs/score_stdout.log 2>&1 < /dev/null; echo started"
print(subprocess.run(ssh + [st], capture_output=True, text=True, timeout=90).stdout.strip())
