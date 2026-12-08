# EP3 · Sistema de revisión ortográfica de piezas gráficas (ITY1102)

Un afiche o banner entra por una API segura, un modelo de IA lee su texto (OCR) y responde **APROBAR**, **CORREGIR**
o **REVISION_MANUAL**, explicando por qué marcó cada palabra. Todo corre en Docker, sin AWS.

```
Dashboard (:8501) --https--> Gateway nginx (:8443, TLS) --> API FastAPI (xN) --> Modelo OCR + corrector (xN, contrato SageMaker)
curl / Postman / Locust --https:8443-->  (mismo gateway)
```

## Levantarlo en tres pasos (PowerShell, dentro de esta carpeta)
1. `copy .env.example .env` y **cambie `API_KEY`** en el archivo `.env` (no se sube a GitHub).
2. `docker compose up --build`  (la primera vez tarda por la descarga de imágenes).
3. Abra el dashboard en **http://localhost:8501**, Swagger en **https://localhost:8443/docs** (el navegador avisa del
   certificado autofirmado: es esperado) y pruebe `curl.exe -k https://localhost:8443/salud`.

| Qué | URL |
|---|---|
| API (https) | https://localhost:8443 |
| Swagger / OpenAPI | https://localhost:8443/docs |
| Dashboard | http://localhost:8501 |
| http sin TLS | http://localhost:8081 → redirige a https, no entrega datos de la API |

## Comprobar cada hito
| Hito | Comando |
|---|---|
| 1. Modelo solo | `docker compose -f docker-compose.hito1.yml up --build` y luego `curl.exe http://localhost:8080/ping` y `curl.exe -X POST --data-binary "@datos/imagenes/img_000.png" -H "Content-Type: image/png" http://localhost:8080/invocations` |
| 2-3. Contrato de la API | `pip install -r requirements-dev.txt` y `python verificar_contrato.py --url https://localhost:8443 --clave SU_CLAVE` |
| 4. Dashboard | Suba una imagen con faltas y otra limpia en http://localhost:8501 (por ejemplo `datos/imagenes/img_000.png` y una con `tiene_faltas = 0` en `datos/etiquetas.csv`) |
| 5. Escala y carga | `python scripts/medir_escala.py --clave SU_CLAVE` (mide con 1, 2 y 3 réplicas y arma `resultados/tabla_escalado.md`) |
| 6. Pruebas y métricas | `pytest pruebas -v` · `python entrenamiento/evaluar.py` · `python entrenamiento/mejora_robustez.py` |
| 7. Costos | `python scripts/calcular_costos.py --help` |

Escalar a mano: `docker compose up -d --scale modelo=2 --scale api=2`. Ver recursos: `docker stats`.
Para depurar la API sin gateway: `docker compose -f docker-compose.yml -f docker-compose.api-directa.yml up --build` (http://localhost:8000).

## Qué hay en cada carpeta
| Ruta | Contenido |
|---|---|
| `app/api.py` | **API REST** (clave, límite por minuto, validaciones, historial, métricas, Swagger) |
| `app/modelo.py`, `app/servidor_modelo.py`, `modelo/` | Modelo entregado (no se modifica) |
| `gateway/` | nginx con TLS autofirmado y reparto entre réplicas |
| `dashboard/dashboard.py` | Streamlit: semáforo, cajas sobre la imagen, tabla de motivos |
| `pruebas/` | `test_api.py` (20 casos), `test_modelo.py` (10), `locustfile.py` (carga) |
| `entrenamiento/`, `datos/`, `resultados/` | Entrenamiento, 160 imágenes y evaluación (más `mejora_robustez.py`) |
| `scripts/` | `medir_escala.py` (hito 5), `calcular_costos.py` (hito 7) |
| `docs/` | Diagrama de secuencia, problema de las réplicas, preguntas de la defensa, borrador del informe |

## Seguridad
- La clave llega por variable de entorno (`.env`, ignorado por git). Compose se niega a arrancar si no está definida.
- Comparación de clave en tiempo constante, límite por minuto por clave (429), validación de tipo, tamaño y contenido de la imagen.
- TLS 1.2/1.3 en el gateway, cabeceras de seguridad, contenedores de API y dashboard sin usuario root.
- `modelo` y `api` no se publican al PC: solo se entra por el gateway.

## Límites conocidos
Certificado autofirmado; cada réplica de la API lleva su propio contador de límite, historial y métricas
(ver `docs/replicas.md`); el modelo no detecta errores que forman otra palabra válida y pierde calidad con imágenes borrosas.
Vocabulario de la librería `wordfreq` (CC BY-SA 4.0).
