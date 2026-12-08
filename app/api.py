"""
API REST del sistema de revision ortografica de piezas graficas (EP3, IE7).

Recibe una imagen, la reenvia al modelo (contrato SageMaker: POST /invocations) y devuelve la decision
con el detalle de cada palabra marcada. Aqui viven la seguridad y la operacion:
  - clave en el encabezado X-API-Key (comparada en tiempo constante)
  - validaciones: tipo (415), imagen valida (400), tamano (413), archivo presente (422)
  - limite de solicitudes por minuto por clave (429)
  - historial reciente y metricas de latencia (p50, p95, p99)
  - error 502 si el modelo no responde

Se configura por variables de entorno (nunca con valores escritos en el codigo):
  API_KEY (obligatoria) · LIMITE_POR_MINUTO · MAX_MB · BACKEND (http | local) · MODELO_URL
El TLS (https) lo entrega el gateway (nginx), no esta API.
"""
from __future__ import annotations

import io
import os
import secrets
import socket
import time
import uuid
from collections import defaultdict, deque
from datetime import datetime, timezone
from threading import Lock

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

Image.MAX_IMAGE_PIXELS = 25_000_000  # evita "bombas de descompresion": imagenes chicas en bytes pero enormes en pixeles

TIPOS_PERMITIDOS = {"image/png": "PNG", "image/jpeg": "JPEG"}
REPLICA = socket.gethostname()  # en Docker es el id del contenedor: sirve para ver que replica respondio


# ----------------------------------------------------------------------------- esquemas (salen en Swagger)
class Caja(BaseModel):
    x: int
    y: int
    ancho: int
    alto: int


class Falta(BaseModel):
    model_config = ConfigDict(extra="allow")
    palabra: str
    sugerencias: list[str] = Field(default_factory=list)
    motivo: str
    caja: Caja
    tipo: str | None = Field(None, description="tilde | letras | desconocida")
    confianza_ocr: float | None = None


class Dudosa(BaseModel):
    model_config = ConfigDict(extra="allow")
    palabra: str
    motivo: str
    caja: Caja
    confianza_ocr: float | None = None


class Resumen(BaseModel):
    palabras_leidas: int
    palabras_revisadas: int
    faltas: int
    dudosas: int


class RespuestaRevision(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str = Field(description="Identificador de la revision")
    fecha: str
    latencia_ms: float = Field(description="Tiempo total en la API, incluido el modelo")
    decision: str = Field(description="APROBAR | CORREGIR | REVISION_MANUAL")
    motivo_decision: str
    resumen: Resumen
    faltas: list[Falta]
    dudosas: list[Dudosa]
    texto_detectado: str


ERRORES = {
    400: {"description": "El archivo no es una imagen valida"},
    401: {"description": "Falta la clave X-API-Key o es incorrecta"},
    413: {"description": "La imagen supera el tamano maximo (5 MB)"},
    415: {"description": "Tipo de archivo no soportado (solo PNG o JPEG)"},
    422: {"description": "Falta el campo de archivo 'archivo'"},
    429: {"description": "Demasiadas solicitudes por minuto"},
    502: {"description": "El modelo no responde"},
}


# ----------------------------------------------------------------------------- conexion con el modelo
class ModeloNoResponde(Exception):
    pass


class ImagenRechazadaPorModelo(Exception):
    pass


class BackendHttp:
    """Llama al contenedor del modelo (mismo contrato que un endpoint de SageMaker)."""
    nombre = "http"

    def __init__(self, url: str, timeout: float = 60.0):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def predecir(self, datos: bytes, content_type: str) -> dict:
        import requests
        try:
            # Sin requests.Session a proposito: cada llamada abre una conexion nueva y Docker reparte
            # los nombres "modelo" entre las replicas (con una conexion reutilizada todo iria a la misma).
            r = requests.post(f"{self.url}/invocations", data=datos, headers={"Content-Type": content_type},
                              timeout=self.timeout)
        except requests.RequestException as e:
            raise ModeloNoResponde(type(e).__name__) from e
        if r.status_code in (400, 415):
            raise ImagenRechazadaPorModelo(r.text)
        if r.status_code != 200:
            raise ModeloNoResponde(f"el modelo respondio {r.status_code}")
        try:
            return r.json()
        except ValueError as e:
            raise ModeloNoResponde("respuesta del modelo no es JSON") from e


class BackendLocal:
    """Carga el modelo dentro del mismo proceso. Sirve para pruebas y para correr sin Docker."""
    nombre = "local"

    def __init__(self):
        from app.modelo import RevisorOrtografico
        self.m = RevisorOrtografico.cargar()

    def predecir(self, datos: bytes, content_type: str) -> dict:
        return self.m.revisar(Image.open(io.BytesIO(datos)))


# ----------------------------------------------------------------------------- utilidades
def percentil(valores, p: float) -> float:
    if not valores:
        return 0.0
    v = sorted(valores)
    return round(v[min(len(v) - 1, int(round(p / 100 * (len(v) - 1))))], 1)


def crear_app(backend, api_key: str, limite_por_minuto: int = 60, max_mb: float = 5.0) -> FastAPI:
    if not api_key:
        raise ValueError("API_KEY no puede estar vacia")
    max_bytes = int(max_mb * 1024 * 1024)
    app = FastAPI(
        title="API de revision ortografica de piezas graficas",
        version="1.0.0",
        description=("Recibe un afiche o banner (PNG o JPEG), lee su texto con OCR y responde **APROBAR**, "
                     "**CORREGIR** o **REVISION_MANUAL**, explicando por que marco cada palabra.\n\n"
                     "Las rutas `/v1/...` exigen el encabezado `X-API-Key` (boton *Authorize*)."),
    )
    lock = Lock()
    est = {"ok": 0, "e4": 0, "e5": 0, "lat": deque(maxlen=5000), "hist": deque(maxlen=200),
           "ventanas": defaultdict(deque)}

    def contar(clave: str, n: int = 1):
        with lock:
            est[clave] += n

    # --- seguridad: clave + limite por minuto (se aplica a todas las rutas /v1)
    def autenticar(request: Request):
        clave = request.headers.get("x-api-key", "")
        if not secrets.compare_digest(clave.encode(), api_key.encode()):
            contar("e4")
            raise HTTPException(401, "Falta la clave X-API-Key o es incorrecta.")
        ahora = time.time()
        with lock:
            v = est["ventanas"][clave]
            while v and ahora - v[0] > 60:
                v.popleft()
            excedido = len(v) >= limite_por_minuto
            if not excedido:
                v.append(ahora)
        if excedido:
            contar("e4")
            raise HTTPException(429, "Demasiadas solicitudes por minuto.", headers={"Retry-After": "60"})

    def rechazar(codigo: int, detalle: str):
        contar("e4" if codigo < 500 else "e5")
        raise HTTPException(codigo, detalle)

    # --- rutas
    @app.get("/salud", tags=["operacion"], summary="Estado de la API (sin clave)")
    def salud():
        return {"estado": "ok", "backend": backend.nombre, "replica": REPLICA}

    @app.post("/v1/revisiones", tags=["revision"], summary="Revisar la ortografia de una imagen",
              response_model=RespuestaRevision, responses=ERRORES, dependencies=[Depends(autenticar)])
    def revisar(archivo: UploadFile = File(..., description="Imagen PNG o JPEG de hasta 5 MB")):
        tipo = (archivo.content_type or "").lower()
        if tipo not in TIPOS_PERMITIDOS:
            rechazar(415, f"Tipo de archivo no soportado ({tipo or 'desconocido'}). Use PNG o JPEG.")
        datos = archivo.file.read(max_bytes + 1)
        if len(datos) > max_bytes:
            rechazar(413, f"La imagen supera {max_mb:g} MB.")
        try:
            with Image.open(io.BytesIO(datos)) as img:
                formato = img.format
                img.verify()
        except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError):
            rechazar(400, "El archivo no es una imagen valida.")
        if formato not in TIPOS_PERMITIDOS.values():
            rechazar(415, f"Formato {formato} no soportado. Use PNG o JPEG.")

        t0 = time.perf_counter()
        try:
            res = backend.predecir(datos, "image/png" if formato == "PNG" else "image/jpeg")
        except ImagenRechazadaPorModelo:
            rechazar(400, "El modelo no pudo leer la imagen.")
        except Exception as e:  # noqa: BLE001  (cualquier falla del modelo se informa como 502)
            rechazar(502, f"El modelo no respondio: {type(e).__name__}")
        ms = (time.perf_counter() - t0) * 1000

        res = {"id": uuid.uuid4().hex[:12], "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "latencia_ms": round(ms, 1), **res}
        with lock:
            est["ok"] += 1
            est["lat"].append(ms)
            est["hist"].appendleft({"id": res["id"], "fecha": res["fecha"], "archivo": archivo.filename,
                                    "decision": res["decision"], "faltas": res["resumen"]["faltas"],
                                    "latencia_ms": res["latencia_ms"]})
        return res

    @app.get("/v1/revisiones", tags=["revision"], summary="Historial reciente de revisiones",
             responses={401: ERRORES[401], 429: ERRORES[429]}, dependencies=[Depends(autenticar)])
    def historial(limite: int = Query(20, ge=1, le=200)):
        with lock:
            return list(est["hist"])[:limite]

    @app.get("/v1/metricas", tags=["operacion"], summary="Latencia y errores de ESTA replica",
             responses={401: ERRORES[401], 429: ERRORES[429]}, dependencies=[Depends(autenticar)])
    def metricas():
        with lock:
            lat, ok, e4, e5 = list(est["lat"]), est["ok"], est["e4"], est["e5"]
        total = ok + e4 + e5
        return {"replica": REPLICA, "solicitudes_ok": ok, "errores_4xx": e4, "errores_5xx": e5,
                "tasa_error": round((e4 + e5) / total, 4) if total else 0.0,
                "latencia_ms": {"p50": percentil(lat, 50), "p95": percentil(lat, 95), "p99": percentil(lat, 99)}}

    return app


def crear_app_desde_entorno() -> FastAPI:
    api_key = os.environ.get("API_KEY", "")
    if not api_key:
        raise SystemExit("Defina la variable de entorno API_KEY (no se escribe en el codigo ni en el repositorio).")
    if os.getenv("BACKEND", "http") == "local":
        backend = BackendLocal()
    else:
        backend = BackendHttp(os.getenv("MODELO_URL", "http://modelo:8080"))
    return crear_app(backend, api_key, int(os.getenv("LIMITE_POR_MINUTO", "60")), float(os.getenv("MAX_MB", "5")))
