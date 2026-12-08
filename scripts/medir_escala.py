"""
mide el sistema con 1, 2 y 3 replicas y arma la tabla para el informe.

  python scripts/medir_escala.py --clave SU_CLAVE                 (usa 10 usuarios durante 60 s por configuracion)
  python scripts/medir_escala.py --clave SU_CLAVE --usuarios 20 --segundos 90
  python scripts/medir_escala.py --solo-resumen                   (solo rearma la tabla con los CSV ya medidos)

Para cada configuracion (modelo=N, api=N):
  1. docker-compose up -d --build --scale modelo=N --scale api=N   (con LIMITE_POR_MINUTO muy alto)
  2. espera a que https://localhost:8443/salud responda
  3. corre Locust (pruebas/locustfile.py) y guarda resultados/carga_Nrep_*.csv
  4. guarda 'docker stats' en resultados/docker_stats_Nrep.txt (uso de CPU y memoria durante la prueba)
Al final escribe resultados/tabla_escalado.md. Necesita: Docker, y  pip install locust requests
"""
import argparse
import csv
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests
import urllib3

urllib3.disable_warnings()
RAIZ = Path(__file__).resolve().parent.parent
RES = RAIZ / "resultados"
URL = "https://localhost:8443"


def correr(cmd, **kw):
    print("  $", " ".join(cmd))
    return subprocess.run(cmd, cwd=RAIZ, check=True, **kw)


def esperar_api(clave, maximo=240):
    t0 = time.time()
    while time.time() - t0 < maximo:
        try:
            if requests.get(f"{URL}/salud", verify=False, timeout=3).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(3)
    sys.exit("La API no respondio a tiempo. Revise: docker compose ps  y  docker compose logs")


def replicas_que_responden(clave, n=30):
    vistas = set()
    for _ in range(n):
        try:
            vistas.add(requests.get(f"{URL}/salud", verify=False, timeout=3).json().get("replica"))
        except requests.RequestException:
            pass
    return len(vistas)


def muestrear_docker_stats(destino: Path, parar: threading.Event):
    with open(destino, "w", encoding="utf-8") as f:
        while not parar.is_set():
            out = subprocess.run(["docker", "stats", "--no-stream", "--format",
                                  "{{.Name}}\t{{.CPUPerc}}\t{{.MemUsage}}"], capture_output=True, text=True).stdout
            f.write(f"# {time.strftime('%H:%M:%S')}\n{out}\n")
            f.flush()
            parar.wait(5)


def cpu_promedio(archivo: Path, servicio: str) -> str:
    """Promedio de CPU% de los contenedores cuyo nombre contiene el servicio (suma por muestra / n muestras)."""
    por_muestra, actual = [], 0.0
    for linea in archivo.read_text(encoding="utf-8").splitlines():
        if linea.startswith("#"):
            if actual:
                por_muestra.append(actual)
            actual = 0.0
        elif f"-{servicio}-" in linea.split("\t")[0]:
            try:
                actual += float(linea.split("\t")[1].strip("%"))
            except (IndexError, ValueError):
                pass
    if actual:
        por_muestra.append(actual)
    return f"{sum(por_muestra) / len(por_muestra):.0f}%" if por_muestra else "n/d"


def fila_de_csv(n: int):
    ruta = RES / f"carga_{n}rep_stats.csv"
    if not ruta.exists():
        return None
    with open(ruta, newline="", encoding="utf-8") as f:
        filas = {r["Name"]: r for r in csv.DictReader(f)}
    post, tot = filas.get("POST /v1/revisiones"), filas.get("Aggregated")
    if not post or not tot:
        return None
    errores = 100 * int(tot["Failure Count"]) / max(1, int(tot["Request Count"]))
    return {"n": n, "p50": post["50%"], "p95": post["95%"], "p99": post["99%"],
            "rps": f"{float(tot['Requests/s']):.1f}", "err": f"{errores:.1f}%",
            "cpu_modelo": cpu_promedio(RES / f"docker_stats_{n}rep.txt", "modelo") if (RES / f"docker_stats_{n}rep.txt").exists() else "n/d",
            "cpu_api": cpu_promedio(RES / f"docker_stats_{n}rep.txt", "api") if (RES / f"docker_stats_{n}rep.txt").exists() else "n/d"}


def escribir_tabla():
    filas = [f for f in (fila_de_csv(n) for n in (1, 2, 3)) if f]
    if not filas:
        sys.exit("No hay CSV en resultados/. Corra primero la medicion.")
    md = ["| Replicas (modelo, api) | p50 ms | p95 ms | p99 ms | req/s | % errores | CPU modelo (suma) | CPU api (suma) |",
          "|---|---|---|---|---|---|---|---|"]
    md += [f"| {f['n']}, {f['n']} | {f['p50']} | {f['p95']} | {f['p99']} | {f['rps']} | {f['err']} | {f['cpu_modelo']} | {f['cpu_api']} |"
           for f in filas]
    (RES / "tabla_escalado.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md) + "\n\nGuardada en resultados/tabla_escalado.md (latencias de POST /v1/revisiones).")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clave", help="API_KEY del sistema (la misma de su .env)")
    ap.add_argument("--usuarios", type=int, default=10)
    ap.add_argument("--segundos", type=int, default=60)
    ap.add_argument("--configuraciones", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--solo-resumen", action="store_true")
    a = ap.parse_args()
    RES.mkdir(exist_ok=True)
    if a.solo_resumen:
        return escribir_tabla()
    if not a.clave:
        sys.exit("Falta --clave.")
    entorno = {**os.environ, "API_KEY": a.clave, "LIMITE_POR_MINUTO": "100000"}  # sin 429 durante la medicion
    for n in a.configuraciones:
        print(f"\n=== {n} replica(s) de modelo y de api ===")
        correr(["docker", "compose", "up", "-d", "--build", "--scale", f"modelo={n}", "--scale", f"api={n}"], env=entorno)
        esperar_api(a.clave)
        time.sleep(10)  # deja que nginx descubra las replicas nuevas (resolver cada 5 s)
        print(f"  replicas de api que responden por el gateway: {replicas_que_responden(a.clave)} (esperado {n})")
        parar = threading.Event()
        hilo = threading.Thread(target=muestrear_docker_stats, args=(RES / f"docker_stats_{n}rep.txt", parar), daemon=True)
        hilo.start()
        try:
            subprocess.run([sys.executable, "-m", "locust", "-f", "pruebas/locustfile.py", "--host", URL, "--headless",
                            "-u", str(a.usuarios), "-r", str(max(1, a.usuarios // 5)), "-t", f"{a.segundos}s",
                            "--csv", f"resultados/carga_{n}rep", "--only-summary"],
                           cwd=RAIZ, check=True, env=entorno)
        finally:
            parar.set()
            hilo.join(timeout=10)
    escribir_tabla()


if __name__ == "__main__":
    main()
