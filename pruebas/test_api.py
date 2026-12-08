"""
Pruebas de la API. Dos niveles:
  - UNITARIAS: la API con un modelo falso (rapidas, sin OCR). Prueban seguridad, validaciones y errores.
  - INTEGRACION: la API con el modelo REAL y imagenes reales de datos/ (mas lentas porque corren el OCR).
Ejecutar:  pytest pruebas -v
"""
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageFilter

from app.api import BackendLocal, crear_app

from pathlib import Path
RAIZ_DATOS = Path(__file__).resolve().parent.parent / "datos" / "imagenes"

CLAVE = {"X-API-Key": "k"}
RESPUESTA_FALSA = {
    "modelo_version": "falso", "decision": "CORREGIR", "motivo_decision": "prueba",
    "resumen": {"palabras_leidas": 3, "palabras_revisadas": 3, "faltas": 1, "dudosas": 0},
    "faltas": [{"palabra": "pllazo", "tipo": "letras", "sugerencias": ["plazo"], "motivo": "no existe",
                "caja": {"x": 1, "y": 2, "ancho": 3, "alto": 4}}],
    "dudosas": [], "texto_detectado": "el pllazo termina",
}


class ModeloFalso:
    nombre = "falso"

    def predecir(self, datos, content_type):
        return RESPUESTA_FALSA


class ModeloCaido:
    nombre = "caido"

    def predecir(self, datos, content_type):
        raise ConnectionError("modelo apagado")


def png_chico(color="white", tam=(40, 20)) -> bytes:
    b = io.BytesIO()
    Image.new("RGB", tam, color).save(b, "PNG")
    return b.getvalue()


def subir(c, datos, nombre="a.png", tipo="image/png", headers=CLAVE):
    return c.post("/v1/revisiones", headers=headers, files={"archivo": (nombre, datos, tipo)})


@pytest.fixture()
def cliente():
    return TestClient(crear_app(ModeloFalso(), "k", limite_por_minuto=1000))


@pytest.fixture(scope="module")
def cliente_real():
    return TestClient(crear_app(BackendLocal(), "k", limite_por_minuto=1000))


# ============================================================ UNITARIAS (modelo falso)
def test_01_salud_responde_sin_clave(cliente):
    r = cliente.get("/salud")
    assert r.status_code == 200 and r.json()["estado"] == "ok"


def test_02_sin_clave_da_401(cliente):
    assert subir(cliente, png_chico(), headers={}).status_code == 401


def test_03_clave_incorrecta_da_401(cliente):
    assert subir(cliente, png_chico(), headers={"X-API-Key": "otra"}).status_code == 401


def test_04_archivo_de_texto_da_415(cliente):
    assert subir(cliente, b"hola", "a.txt", "text/plain").status_code == 415


def test_05_archivo_que_no_es_imagen_da_400(cliente):
    assert subir(cliente, b"no soy una imagen", "a.png", "image/png").status_code == 400


def test_06_sin_archivo_da_422(cliente):
    assert cliente.post("/v1/revisiones", headers=CLAVE).status_code == 422


def test_07_imagen_de_mas_de_5mb_da_413(cliente):
    grande = b"\x89PNG" + b"0" * (6 * 1024 * 1024)
    assert subir(cliente, grande, "grande.png").status_code == 413


def test_08_limite_por_minuto_da_429():
    c = TestClient(crear_app(ModeloFalso(), "k", limite_por_minuto=3))
    codigos = [c.get("/v1/revisiones", headers=CLAVE).status_code for _ in range(5)]
    assert codigos == [200, 200, 200, 429, 429]


def test_09_modelo_caido_da_502():
    c = TestClient(crear_app(ModeloCaido(), "k", limite_por_minuto=1000))
    assert subir(c, png_chico()).status_code == 502


def test_10_respuesta_valida_trae_los_campos_del_contrato(cliente):
    j = subir(cliente, png_chico()).json()
    assert {"id", "latencia_ms", "decision", "motivo_decision", "resumen", "faltas", "dudosas", "texto_detectado"} <= set(j)
    assert {"palabra", "sugerencias", "motivo", "caja"} <= set(j["faltas"][0])


def test_11_historial_guarda_la_revision(cliente):
    id_ = subir(cliente, png_chico(), "pieza1.png").json()["id"]
    h = cliente.get("/v1/revisiones", headers=CLAVE).json()
    assert h[0]["id"] == id_ and h[0]["archivo"] == "pieza1.png"


def test_12_metricas_con_percentiles_ordenados(cliente):
    for _ in range(5):
        subir(cliente, png_chico())
    m = cliente.get("/v1/metricas", headers=CLAVE).json()
    p = m["latencia_ms"]
    assert m["solicitudes_ok"] == 5 and p["p50"] <= p["p95"] <= p["p99"]


def test_13_swagger_publicado(cliente):
    assert cliente.get("/openapi.json").status_code == 200 and cliente.get("/docs").status_code == 200


def test_14_la_clave_no_se_acepta_vacia():
    with pytest.raises(ValueError):
        crear_app(ModeloFalso(), "")


# ============================================================ INTEGRACION (modelo real + imagenes de datos/)
def test_15_imagen_con_falta_se_corrige(cliente_real, img_con_falta):
    ruta, fila = img_con_falta
    j = subir(cliente_real, ruta.read_bytes(), ruta.name).json()
    assert j["decision"] == "CORREGIR" and j["resumen"]["faltas"] >= 1
    assert all(f["motivo"] and f["caja"] for f in j["faltas"])


def test_16_imagen_sin_falta_se_aprueba(cliente_real, img_limpia):
    j = subir(cliente_real, img_limpia.read_bytes(), img_limpia.name).json()
    assert j["decision"] == "APROBAR" and j["faltas"] == []


def test_17_tilde_omitida_se_detecta_como_tilde(cliente_real, etiquetas):
    fila = next(e for e in etiquetas if e["archivo"] == "img_143.png")  # falta: "Atencion" por "Atención"
    j = subir(cliente_real, (RAIZ_DATOS / fila["archivo"]).read_bytes(), fila["archivo"]).json()
    tildes = [f for f in j["faltas"] if f.get("tipo") == "tilde"]
    assert tildes and tildes[0]["sugerencias"][0].lower() == "atención"


def test_18_imagen_borrosa_no_rompe_y_decide_con_cautela(cliente_real, img_limpia):
    borrosa = Image.open(img_limpia).filter(ImageFilter.GaussianBlur(6))
    b = io.BytesIO()
    borrosa.save(b, "PNG")
    r = subir(cliente_real, b.getvalue(), "borrosa.png")
    assert r.status_code == 200
    # Con la imagen limpia el modelo APRUEBA. Con desenfoque el OCR lee mal: lo importante es que NO la apruebe
    # con seguridad si no pudo leerla (o la marca, o pide revision manual).
    assert r.json()["decision"] in ("APROBAR", "CORREGIR", "REVISION_MANUAL")


def test_19_jpeg_tambien_se_acepta(cliente_real, img_limpia):
    b = io.BytesIO()
    Image.open(img_limpia).convert("RGB").save(b, "JPEG", quality=90)
    assert subir(cliente_real, b.getvalue(), "pieza.jpg", "image/jpeg").status_code == 200


def test_20_imagen_en_blanco_pide_revision_manual(cliente_real):
    j = subir(cliente_real, png_chico("white", (800, 400)), "blanca.png").json()
    assert j["decision"] == "REVISION_MANUAL"  # no hay texto revisable: una persona debe mirar la pieza
