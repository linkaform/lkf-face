FROM python:3.12-slim

# libgl/glib: dependencias de runtime de opencv aun en su versión headless
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Modelos de opencv_zoo (Apache 2.0). Se bajan en el build para no versionarlos.
RUN mkdir -p /srv/models \
    && curl -fsSL -o /srv/models/yunet.onnx https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx \
    && curl -fsSL -o /srv/models/sface.onnx https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx

# Anti-spoofing: MiniFASNet (minivision-ai/Silent-Face-Anti-Spoofing, Apache 2.0) ya en ONNX
COPY models/antispoof_*.onnx /srv/models/
COPY app.py .
EXPOSE 8020
HEALTHCHECK --interval=10s --timeout=5s --retries=3 CMD curl -fs http://localhost:8020/health || exit 1
CMD ["python", "app.py"]
