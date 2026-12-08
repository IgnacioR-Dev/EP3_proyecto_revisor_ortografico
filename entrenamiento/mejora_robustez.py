"""
Mejora medida: que pasa con piezas BORROSAS y como ayuda subir 'conf_ocr_min'.

  python entrenamiento/mejora_robustez.py

Idea: con imagenes nitidas el modelo funciona muy bien, pero el OCR pierde seguridad cuando la imagen esta borrosa.
'conf_ocr_min' es el umbral de confianza del OCR: si una palabra sospechosa se leyo con menos confianza que ese
umbral, el modelo no dice "falta": la marca como DUDOSA y la pieza va a REVISION_MANUAL.
Se prueba la particion TEST nitida y la misma particion con desenfoque (GaussianBlur). Se mide, por imagen:
accuracy, precision, recall y F1 (positivo = "no publicar todavia", o sea CORREGIR o REVISION_MANUAL), y por palabra,
la precision (cuantas palabras acusadas de falta realmente la tenian). Tambien cuantas piezas CON falta se aprobaron
por error (el error mas grave: publicar una pieza con faltas).
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from comun import calcular_metricas, cargar_etiquetas  # noqa: E402
from PIL import Image, ImageFilter  # noqa: E402

from app.modelo import RevisorOrtografico, leer_palabras  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
DESENFOQUES = (0, 3, 5)           # 0 = imagen original
UMBRALES = (0, 40, 60, 80)        # conf_ocr_min: 0 = valor actual del modelo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--particion", default="test", choices=["train", "test"])
    a = ap.parse_args()
    base = RevisorOrtografico.cargar()
    filas = cargar_etiquetas(RAIZ / "datos", a.particion)
    salida = []
    print(f"Particion {a.particion}: {len(filas)} imagenes. OCR una vez por imagen y desenfoque.\n")
    for blur in DESENFOQUES:
        ocr = {}
        for f in filas:
            img = Image.open(RAIZ / "datos" / "imagenes" / f["archivo"])
            if blur:
                img = img.filter(ImageFilter.GaussianBlur(blur))
            ocr[f["archivo"]] = leer_palabras(img, base.params["idioma_ocr"], base.params["psm"])
        for umbral in UMBRALES:
            base.params["conf_ocr_min"] = umbral   # se lee en cada llamada: no hace falta reconstruir el modelo
            rev = base
            m = calcular_metricas(rev, filas, ocr)["todas"]
            decisiones = Counter(rev.revisar_palabras(ocr[f["archivo"]])["decision"] for f in filas)
            img, pal = m["imagen"], m["palabra"]
            salida.append({"desenfoque": blur, "conf_ocr_min": umbral,
                           "img_accuracy": img["accuracy"], "img_precision": img["precision"],
                           "img_recall": img["recall"], "img_f1": img["f1"],
                           "con_falta_aprobadas": img["matriz"].get("FN", 0),
                           "palabra_precision": pal["precision"], "palabra_recall": pal["recall"], "palabra_f1": pal["f1"],
                           "palabras_acusadas_sin_falta": pal["fp"],
                           "CORREGIR": decisiones["CORREGIR"], "REVISION_MANUAL": decisiones["REVISION_MANUAL"],
                           "APROBAR": decisiones["APROBAR"]})
    cols = list(salida[0])
    print(" | ".join(c[:14] for c in cols))
    for s in salida:
        print(" | ".join(str(s[c]).rjust(len(c[:14])) for c in cols))
    out = RAIZ / "resultados" / f"mejora_robustez_{a.particion}.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(salida)
    print(f"\nGuardado en {out}")


if __name__ == "__main__":
    main()
