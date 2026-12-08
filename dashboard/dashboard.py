"""Dashboard (Streamlit) de revision ortografica. Llama a la API, NUNCA al modelo.
Variables de entorno: API_URL, API_KEY, API_VERIFY_TLS (false con el certificado autofirmado de la prueba)."""
import io
import os

import pandas as pd
import requests
import streamlit as st
import urllib3
from PIL import Image, ImageDraw, ImageFont

API_URL = os.getenv("API_URL", "https://localhost:8443").rstrip("/")
VERIFICAR_TLS = os.getenv("API_VERIFY_TLS", "true").lower() != "false"
CABECERA = {"X-API-Key": os.getenv("API_KEY", "")}
if not VERIFICAR_TLS:
    urllib3.disable_warnings()

SEMAFORO = {
    "APROBAR": ("🟢", "APROBAR: se puede publicar", "success"),
    "CORREGIR": ("🔴", "CORREGIR: hay faltas de ortografia, no publicar todavia", "error"),
    "REVISION_MANUAL": ("🟡", "REVISION MANUAL: el sistema no leyo con seguridad, una persona debe mirar la pieza", "warning"),
}
ROJO, AMARILLO = (220, 38, 38), (245, 158, 11)


def llamar(metodo, ruta, **kw):
    return requests.request(metodo, f"{API_URL}{ruta}", headers=CABECERA, timeout=90, verify=VERIFICAR_TLS, **kw)


def dibujar_cajas(datos: bytes, faltas: list, dudosas: list) -> Image.Image:
    """Dibuja un rectangulo y un numero sobre cada palabra marcada, con las coordenadas 'caja' que devuelve la API."""
    img = Image.open(io.BytesIO(datos)).convert("RGB")
    d = ImageDraw.Draw(img)
    grosor = max(2, img.width // 400)
    fuente = ImageFont.load_default(size=max(14, img.width // 45))  # numero legible aunque la imagen sea grande
    for lista, color, prefijo in ((faltas, ROJO, ""), (dudosas, AMARILLO, "?")):
        for n, item in enumerate(lista, 1):
            c = item["caja"]
            d.rectangle([c["x"] - 3, c["y"] - 3, c["x"] + c["ancho"] + 3, c["y"] + c["alto"] + 3], outline=color, width=grosor)
            d.text((c["x"], max(0, c["y"] - fuente.size - 6)), f"{prefijo}{n}", fill=color, font=fuente)
    return img


st.set_page_config(page_title="Revision ortografica de piezas", layout="wide")
st.title("Revision ortografica de piezas graficas")
st.caption("Suba un afiche o banner (PNG o JPEG). El sistema lee el texto y decide si se puede publicar.")

archivo = st.file_uploader("Pieza grafica", type=["png", "jpg", "jpeg"])
if archivo is not None and st.button("Revisar pieza", type="primary"):
    datos = archivo.getvalue()
    try:
        r = llamar("POST", "/v1/revisiones", files={"archivo": (archivo.name, datos, archivo.type or "image/png")})
    except requests.RequestException as e:
        st.error(f"No se pudo llamar a la API: {e}")
        st.stop()
    if r.status_code != 200:
        st.error(f"La API respondio {r.status_code}: {r.json().get('detail', r.text) if r.headers.get('content-type', '').startswith('application/json') else r.text}")
        st.stop()
    j = r.json()
    icono, titulo, tipo = SEMAFORO[j["decision"]]
    getattr(st, tipo)(f"{icono} {titulo}")
    st.write(j["motivo_decision"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Palabras revisadas", j["resumen"]["palabras_revisadas"])
    c2.metric("Faltas", j["resumen"]["faltas"])
    c3.metric("Dudosas", j["resumen"]["dudosas"])
    c4.metric("Latencia (ms)", j["latencia_ms"])

    izq, der = st.columns([3, 2])
    with izq:
        st.image(dibujar_cajas(datos, j["faltas"], j["dudosas"]), caption="Rojo: falta · Amarillo (?): lectura dudosa", width="stretch")
    with der:
        if j["faltas"]:
            st.markdown("**Palabras con falta**")
            st.dataframe(pd.DataFrame([{"n": i, "palabra": f["palabra"], "sugerencia": ", ".join(f["sugerencias"]) or "(sin sugerencia)",
                                        "motivo": f["motivo"]} for i, f in enumerate(j["faltas"], 1)]),
                         hide_index=True, width="stretch")
        if j["dudosas"]:
            st.markdown("**Palabras que el sistema no leyo con seguridad**")
            st.dataframe(pd.DataFrame([{"n": f"?{i}", "palabra": f["palabra"], "motivo": f["motivo"]} for i, f in enumerate(j["dudosas"], 1)]),
                         hide_index=True, width="stretch")
        if not j["faltas"] and not j["dudosas"]:
            st.info("No hay palabras marcadas.")
        with st.expander("Texto leido por el OCR"):
            st.write(j["texto_detectado"] or "(sin texto)")

st.markdown("### Historial reciente")
try:
    h = llamar("GET", "/v1/revisiones", params={"limite": 10})
    if h.status_code == 200 and h.json():
        st.dataframe(pd.DataFrame(h.json()), hide_index=True, width="stretch")
    else:
        st.info("Sin revisiones todavia." if h.status_code == 200 else f"Historial no disponible ({h.status_code}).")
except requests.RequestException:
    st.info("Historial no disponible.")
