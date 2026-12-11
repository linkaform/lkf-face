"""lkf-face: servicio de reconocimiento facial para Clave10 (POC).

Sin estado: no guarda caras ni huellas, no sabe de cuentas. Recibe una imagen
y regresa la huella (embedding) o, con candidatos, quién es. Las huellas viven
en cada cuenta y las manda Sanic en cada llamada.

Modelos: YuNet (detección, MIT) + SFace (huella 128-d, Apache 2.0), de opencv_zoo.
Anti-spoofing: MiniFASNet (Silent-Face, Apache 2.0); con match, `live.real` = prob. de
cara real (no foto ni pantalla). Solo se reporta (modo auditoría), no bloquea.

Rutas:
  GET  /health
  POST /embed     {image_b64}                      -> huella de la cara más grande
  POST /identify  {image_b64, candidates, threshold} -> mejor candidato
       candidates = [{"id": "...", "name": "...", "vectors": [[128 floats], ...]}]
"""
import base64
import os
import threading
import time

# Tope de píxeles al decodificar (antes de importar cv2, que lo lee de aquí): un PNG
# de pocos KB puede declarar 50000x50000 y reventar la RAM al abrirse.
MAX_IMAGE_PIXELS = int(os.getenv("FACE_MAX_IMAGE_PIXELS", str(4096 * 4096)))
os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(MAX_IMAGE_PIXELS)

import cv2
import numpy as np
from sanic import Sanic
from sanic.response import json

MODELS = os.getenv("FACE_MODELS_DIR", "/srv/models")
DEFAULT_THRESHOLD = float(os.getenv("FACE_THRESHOLD", "0.363"))
MAX_IMAGE_BYTES = int(os.getenv("FACE_MAX_IMAGE_BYTES", str(2 * 1024 * 1024)))
LOG_LIVE = os.getenv("FACE_LOG_LIVE", "0") == "1"

app = Sanic("lkf_face")
app.config.REQUEST_MAX_SIZE = MAX_IMAGE_BYTES * 2

# Los objetos de OpenCV no son seguros entre hilos: uno por hilo del executor.
_local = threading.local()


def models():
    if not hasattr(_local, "det"):
        _local.det = cv2.FaceDetectorYN.create(f"{MODELS}/yunet.onnx", "", (320, 320), 0.9, 0.3, 5000)
        _local.rec = cv2.FaceRecognizerSF.create(f"{MODELS}/sface.onnx", "")
    return _local.det, _local.rec


# Anti-spoofing (MiniFASNet de Silent-Face): dos redes que ven la cara con distinto margen
# alrededor (2.7x y 4x la caja). Salida de 3 clases; la 1 es "cara real", 0 y 2 son
# falsas (foto / pantalla). Se promedian las dos. Sin los archivos, no se calcula.
LIVE_MODELS = [("antispoof_2.7.onnx", 2.7), ("antispoof_4.0.onnx", 4.0)]


def live_models():
    if not hasattr(_local, "live"):
        _local.live = [(cv2.dnn.readNetFromONNX(f"{MODELS}/{f}"), s)
                       for f, s in LIVE_MODELS if os.path.exists(f"{MODELS}/{f}")]
    return _local.live


def _crop_scaled(img, box, scale, size=80):
    """Recorte de la cara agrandado `scale` veces, centrado y sin salirse de la imagen (como Silent-Face)."""
    h, w = img.shape[:2]
    x, y, bw, bh = box
    if bw <= 0 or bh <= 0:
        return None
    scale = min((h - 1) / bh, (w - 1) / bw, scale)
    nw, nh = bw * scale, bh * scale
    cx, cy = x + bw / 2, y + bh / 2
    x1, y1 = max(0, cx - nw / 2), max(0, cy - nh / 2)
    x2, y2 = min(w - 1, cx + nw / 2), min(h - 1, cy + nh / 2)
    if x1 == 0:
        x2 = nw
    if y1 == 0:
        y2 = nh
    if x2 == w - 1:
        x1 = w - 1 - nw
    if y2 == h - 1:
        y1 = h - 1 - nh
    crop = img[int(y1):int(y2) + 1, int(x1):int(x2) + 1]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (size, size))


def liveness(img, box):
    """Probabilidad de que la cara sea real (no foto ni pantalla). None si no hay modelos."""
    nets = live_models()
    if not nets:
        return None
    t0 = time.perf_counter()
    probs = np.zeros(3, dtype=np.float64)
    for net, scale in nets:
        crop = _crop_scaled(img, box, scale)
        if crop is None:
            return None
        # Silent-Face entrena con BGR 0-255 sin normalizar, en NCHW
        blob = crop.astype(np.float32).transpose(2, 0, 1)[None]
        net.setInput(blob)
        logits = net.forward()[0].astype(np.float64)
        e = np.exp(logits - logits.max())
        probs += e / e.sum()
    probs /= len(nets)
    return {"real": round(float(probs[1]), 4), "probs": [round(float(p), 4) for p in probs],
            "ms": round((time.perf_counter() - t0) * 1000, 1)}


class BadRequest(Exception):
    pass


def decode_image(b64):
    if not b64:
        raise BadRequest("Falta image_b64")
    if "," in b64[:100]:  # data:image/jpeg;base64,....
        b64 = b64.split(",", 1)[1]
    try:
        raw = base64.b64decode(b64)
    except Exception:
        raise BadRequest("image_b64 no es base64 válido")
    if len(raw) > MAX_IMAGE_BYTES:
        raise BadRequest("Imagen demasiado grande")
    try:
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        img = None
    if img is None:
        raise BadRequest("No se pudo leer la imagen (formato inválido o más de "
                         f"{MAX_IMAGE_PIXELS} píxeles)")
    return img


def embed(img):
    """Huella de la cara más grande. Regresa (dict con datos de la cara | None, n_caras, ms)."""
    det, rec = models()
    t0 = time.perf_counter()
    h, w = img.shape[:2]
    det.setInputSize((w, h))
    _, faces = det.detect(img)
    if faces is None or len(faces) == 0:
        return None, 0, (time.perf_counter() - t0) * 1000
    face = max(faces, key=lambda f: f[2] * f[3])
    feat = rec.feature(rec.alignCrop(img, face))[0]
    feat = feat / np.linalg.norm(feat)
    x, y, fw, fh = [int(v) for v in face[:4]]
    x, y = max(0, x), max(0, y)
    info = {
        "_img": img,
        "embedding": [round(float(v), 6) for v in feat],
        "box": [x, y, fw, fh],
        "det_score": round(float(face[14]), 3),
        # tamaño relativo de la cara: sirve para pedir "acércate" si es muy chica
        "face_ratio": round(fw / w, 3),
        # caja relativa al tamaño de la imagen (0–1), para dibujarla sobre el video
        "box_rel": [round(x / w, 4), round(y / h, 4), round(fw / w, 4), round(fh / h, 4)],
    }
    return info, len(faces), (time.perf_counter() - t0) * 1000


def do_embed(body):
    info, n, ms = embed(decode_image(body.get("image_b64")))
    (info or {}).pop("_img", None)
    return {"ok": info is not None, "faces": n, "ms": round(ms, 1), **(info or {})}


def do_identify(body):
    raw_threshold = body.get("threshold")
    try:
        threshold = DEFAULT_THRESHOLD if raw_threshold is None else float(raw_threshold)
    except (TypeError, ValueError):
        raise BadRequest("threshold debe ser un número")
    candidates = body.get("candidates") or []
    if not isinstance(candidates, list):
        raise BadRequest("candidates debe ser una lista")
    info, n, ms = embed(decode_image(body.get("image_b64")))
    out = {"faces": n, "threshold": threshold, "match": None, "best": None}
    if info is None:
        out["ms"] = round(ms, 1)
        return out
    t0 = time.perf_counter()
    feat = np.array(info["embedding"], dtype=np.float32)
    best = None
    for c in candidates:
        if not isinstance(c, dict):
            continue
        try:
            vecs = np.array(c.get("vectors") or [], dtype=np.float32)
        except (TypeError, ValueError):
            continue  # vectores chuecos (filas de distinto largo o no numéricos)
        if vecs.ndim != 2 or vecs.shape[1] != feat.shape[0]:
            continue
        score = float(np.max(vecs @ feat))
        if best is None or score > best["score"]:
            best = {"id": c.get("id"), "name": c.get("name"), "score": round(score, 4)}
    out["best"] = best
    if best and best["score"] >= threshold:
        out["match"] = best
        # Solo si hay match: es para auditar el turno, no hace falta en cada cuadro
        out["live"] = liveness(info["_img"], info["box"])
        if out["live"] and LOG_LIVE:
            # solo el id: el nombre de la persona no va a los logs
            print(f"[live] id={best['id']}: real={out['live']['real']} probs={out['live']['probs']} "
                  f"({out['live']['ms']} ms)", flush=True)
    out.update({"box": info["box"], "box_rel": info["box_rel"], "face_ratio": info["face_ratio"],
                "ms": round(ms + (time.perf_counter() - t0) * 1000, 1)})
    return out


async def run_blocking(fn, body):
    # El cálculo es CPU: fuera del event loop para no frenar las demás peticiones.
    import asyncio
    loop = asyncio.get_running_loop()
    try:
        return await loop.run_in_executor(None, fn, body), 200
    except BadRequest as e:
        return {"error": str(e)}, 400


@app.get("/health")
async def health(_request):
    det, rec = models()
    live = ["antispoof"] if live_models() else []
    return json({"status": "ok", "models": ["yunet", "sface"] + live, "threshold": DEFAULT_THRESHOLD})


@app.post("/embed")
async def route_embed(request):
    res, status = await run_blocking(do_embed, request.json or {})
    return json(res, status=status)


@app.post("/identify")
async def route_identify(request):
    res, status = await run_blocking(do_identify, request.json or {})
    return json(res, status=status)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8020")), single_process=True, access_log=False)
