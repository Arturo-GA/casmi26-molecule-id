"""Notify locally once each process in this finite batch has stopped."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from time import sleep
import sys
import psutil

HERE = Path(__file__).resolve().parent
JOBS = ("rrc2", "fragnnet", "atlas", "fragnnet_amplio")
TERMINAL = {"finished", "timed_out", "failed"}

def read(name):
    state = json.loads((HERE / (name + ".json")).read_bytes())
    if state["status"] == "running":
        now = datetime.now(timezone.utc)
        heartbeat = datetime.fromisoformat(state.get("heartbeat_utc", state["started_utc"]))
        if (now - heartbeat).total_seconds() >= 75:
            try:
                pid = psutil.Process(state["supervisor_pid"])
                started = datetime.fromisoformat(state["started_utc"]).timestamp()
                alive = pid.create_time() <= started + 5 and pid.is_running()
            except psutil.NoSuchProcess:
                alive = False
            except psutil.AccessDenied:
                alive = True
            if not alive and state.get("kill_on_close"):
                state.update(status="failed", ended_utc=now.isoformat())
    return state

def main():
    while True:
        jobs = {name: read(name) for name in JOBS}
        if all(job["status"] in TERMINAL for job in jobs.values()):
            break
        sleep(12)
    rows = ["# Cierre del lote CASMI", "",
            "Todos los cálculos supervisados de este lote se han detenido. "
            "Puedes apagar la PC si no la necesitas para otro trabajo.", "",
            "| Cálculo | Resultado de Windows | Fin UTC |",
            "|---|---|---|"]
    names = {"rrc2":"Exp79 RRC2", "fragnnet":"Exp78 FraGNNet", "atlas":"Exp80 atlas",
             "fragnnet_amplio":"Exp82 FraGNNet con inventario ampliado"}
    states = {"finished":"Terminado", "failed":"Falló", "timed_out":"Límite de tiempo"}
    for key, job in jobs.items():
        rows.append(f"| {names[key]} | {states[job['status']]} | {job['ended_utc']} |")
    atlas = HERE.parent / "exp80/results.json"
    if atlas.exists():
        report = json.loads(atlas.read_bytes())
        all_queries = report["all"]
        real = all_queries["arms"]["real_consensus"]
        donor = all_queries["arms"]["donor_consensus"]
        rows += ["", f"El consenso de los atlas recuperó **{real['tail']['rescued']} de "
                 f"{all_queries['base_misses']} omisiones** y perdió {real['tail']['lost']} aciertos. "
                 f"El donante recuperó {donor['tail']['rescued']}. La promoción a primer puesto ganó "
                 f"{real['head']['first_gain']} primeros y perdió {real['head']['first_loss']}. "
                 f"Ambos atlas cubrieron {report['both_covered']['n']} de {all_queries['n']} consultas. "
                 "[Resultados por panel](../exp80/RESULTADOS.md)"]
    frag_dir = HERE.parent / "exp82"
    frag = frag_dir / "results.json"
    if not frag.exists():
        frag = next(iter(sorted(frag_dir.glob("partial/*/results.json"), reverse=True)), frag)
    if frag.exists():
        report = json.loads(frag.read_bytes())
        result = report["groups"]["all"]
        link = "../" + (frag.parent / "RESUMEN.md").relative_to(HERE.parent).as_posix()
        rows += ["", f"FraGNNet ampliado recuperó **{result['real']['rescued']} de "
                 f"{result['oracles']['baseline_misses']} omisiones** y perdió {result['real']['lost']} aciertos. "
                 f"El donante recuperó {result['donor']['rescued']}. Entre las candidatas puntuadas estaban "
                 f"{result['oracles']['scored']} de las identidades omitidas. "
                 f"Se completaron {report['qc']['queries_scored']} de 248 consultas programadas. "
                 f"[Evaluación de FraGNNet]({link})"]
    rows += ["", "Los ensayos terminados conservan sus conclusiones y los ensayos interrumpidos conservan los recibos parciales. "
             "Consulta el [índice del lote](ESTADO.md) para ver los resultados por experimento.", ""]
    tmp = HERE / "CIERRE.md.tmp"
    tmp.write_text("\n".join(rows), encoding="utf8")
    tmp.replace(HERE / "CIERRE.md")
    msg = ("Los cálculos locales terminaron. Puedes apagar la PC si no tienes otros trabajos. "
           "El informe está en CASMI, carpeta nocturno.")
    results = subprocess.run(["powershell.exe","-NoProfile","-ExecutionPolicy","Bypass","-File",
                              str(HERE/"aviso.ps1"),"-Texto",msg],capture_output=True,
                             timeout=20,creationflags=subprocess.CREATE_NO_WINDOW)
    when = datetime.now(timezone.utc).isoformat()
    print(when, "Notificación local solicitada", results.returncode, flush=True)
    if results.returncode:
        print(results.stderr.decode(errors="replace")[-500:], file=sys.stderr, flush=True)
    return results.returncode

if __name__ == "__main__":
    raise SystemExit(main())

