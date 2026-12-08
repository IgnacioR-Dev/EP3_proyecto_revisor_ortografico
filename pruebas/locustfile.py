"""
Sube imagenes reales de datos/imagenes a POST /v1/revisiones.

Con el sistema levantado y su clave en la variable API_KEY:
  locust -f pruebas/locustfile.py --host https://localhost:8443 --headless -u 10 -r 2 -t 60s --csv resultados/carga
  (o use scripts/medir_escala.py, que prueba 1, 2 y 3 replicas y arma la tabla)
Con interfaz web:  locust -f pruebas/locustfile.py --host https://localhost:8443   -> http://localhost:8089

Ojo: suba LIMITE_POR_MINUTO (por ejemplo 100000) al medir, o la prueba solo medira respuestas 429.
"""
import os
import random
from pathlib import Path

from locust import HttpUser, between, task

CLAVE = {"X-API-Key": os.getenv("API_KEY", "")}
IMAGENES = sorted((Path(__file__).resolve().parent.parent / "datos" / "imagenes").glob("*.png"))
# Se cargan en memoria una sola vez: asi se mide el sistema y no la lectura de disco del generador de carga.
MUESTRA = [(p.name, p.read_bytes()) for p in random.Random(42).sample(IMAGENES, min(20, len(IMAGENES)))]


class Revisor(HttpUser):
    wait_time = between(0.2, 1)

    def on_start(self):
        self.client.verify = False  # certificado autofirmado de la prueba local

    @task(8)
    def revisar_pieza(self):
        nombre, datos = random.choice(MUESTRA)
        self.client.post("/v1/revisiones", headers=CLAVE, files={"archivo": (nombre, datos, "image/png")},
                         name="POST /v1/revisiones")

    @task(1)
    def historial(self):
        self.client.get("/v1/revisiones", headers=CLAVE, name="GET /v1/revisiones")

    @task(1)
    def salud(self):
        self.client.get("/salud", name="GET /salud")
