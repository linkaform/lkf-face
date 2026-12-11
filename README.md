# lkf-face

Servicio de reconocimiento facial de Clave10 (POC). Lo consume `lkf-sanic-app`
para el kiosko facial: identificar a un guardia y abrirle el turno.

**No guarda nada.** No almacena caras, imágenes ni huellas, y no sabe de cuentas.
Recibe una imagen y regresa la huella (embedding). Si además le llegan candidatos,
dice cuál coincide. Las huellas viven en cada cuenta y Sanic las manda en cada llamada.

Son datos biométricos: las imágenes y las huellas solo deben viajar por la red
interna, y el servicio nunca se expone a internet (no tiene autenticación).

## Modelos

- **YuNet**: detección de caras.
- **SFace**: huella de 128 dimensiones, normalizada (similitud coseno).
- **MiniFASNet** (anti-spoofing): solo corre cuando hay match. Regresa `live.real`,
  la probabilidad de que sea una cara real y no una foto o una pantalla. Está en modo
  auditoría: se reporta pero no bloquea.

YuNet y SFace se bajan durante el build de la imagen. Los `.onnx` de anti-spoofing
están en `models/`, y [models/README.md](models/README.md) explica cómo se regeneran.
Las licencias están en [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

## Levantarlo en local

Necesita la red externa `sanic`, la misma que usa el stack de `clave10-sdk`:

```bash
docker network create sanic   # solo si no existe
docker compose up -d --build
curl -s localhost:8020/health
```

Sanic lo alcanza en `http://lkf-face:8020`. El puerto del host solo escucha en
`127.0.0.1`, y es para probar con curl. El compose monta `app.py`, así que un
cambio de código solo pide `docker compose restart`. Si cambia `requirements.txt`
o el `Dockerfile`, hay que hacer rebuild.

## API

### `GET /health`

```json
{"status": "ok", "models": ["yunet", "sface", "antispoof"], "threshold": 0.363}
```

### `POST /embed`

Entrada: `{"image_b64": "..."}`. Acepta base64 puro o un data URL (`data:image/jpeg;base64,...`).

Regresa la huella de la cara más grande:

```json
{"ok": true, "faces": 1, "ms": 42.1, "embedding": [128 floats],
 "box": [x, y, w, h], "box_rel": [x, y, w, h], "det_score": 0.93, "face_ratio": 0.31}
```

- `box_rel` va de 0 a 1 respecto a la imagen, para dibujar la caja sobre el video.
- `face_ratio` sirve para pedir "acércate" cuando la cara sale muy chica.
- Sin cara: `ok: false, faces: 0`.

### `POST /identify`

```json
{
  "image_b64": "...",
  "threshold": 0.363,
  "candidates": [{"id": "...", "name": "...", "vectors": [[128 floats], ...]}]
}
```

Compara contra todos los vectores de cada candidato y se queda con el mejor puntaje.
Regresa `best` siempre que haya cara, y `match` solo si el puntaje llega al umbral.
Cuando hay match también incluye `live`:

```json
{"faces": 1, "threshold": 0.363, "best": {"id": "...", "name": "...", "score": 0.61},
 "match": {"id": "...", "name": "...", "score": 0.61},
 "live": {"real": 0.97, "probs": [0.01, 0.97, 0.02], "ms": 8.3},
 "box": [...], "box_rel": [...], "face_ratio": 0.31, "ms": 51.0}
```

Los candidatos con vectores que no son de 128 dimensiones, o que vienen mal
formados, se ignoran. Si la entrada está mal (falta imagen, base64 inválido,
imagen ilegible o muy grande, `threshold` que no es número, `candidates` que no es
lista), responde 400 con `{"error": "..."}`.

## Configuración

| Variable | Default | Qué controla |
| --- | --- | --- |
| `PORT` | `8020` | puerto HTTP |
| `FACE_THRESHOLD` | `0.363` | umbral de coseno de SFace (el recomendado por opencv_zoo) |
| `FACE_MAX_IMAGE_BYTES` | `2097152` (2 MB) | tamaño máximo de la imagen decodificada |
| `FACE_MAX_IMAGE_PIXELS` | `16777216` (4096×4096) | píxeles máximos al decodificar; frena imágenes chicas en bytes pero enormes al abrirse |
| `FACE_LOG_LIVE` | `0` | con `1`, loguea el resultado anti-spoofing de cada match (solo el `id`, nunca el nombre) |
| `FACE_MODELS_DIR` | `/srv/models` | carpeta de los `.onnx` |

El cuerpo de la petición puede pesar hasta el doble de `FACE_MAX_IMAGE_BYTES`, y ahí
tienen que caber la imagen y todos los candidatos. Con 2 MB, eso da para unos
2,500 vectores.
