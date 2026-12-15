FROM python:3.12-slim

# libgl/glib: dependencias de runtime de opencv aun en su versión headless
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Modelos de opencv_zoo (Apache 2.0). Se bajan en el build para no versionarlos.
# Fijados a un commit y verificados por sha256: si cambiara SFace, las huellas
# ya registradas en cada cuenta dejarian de coincidir.
ARG OPENCV_ZOO_COMMIT=48b10fa505aeb51fbd127fc60a5c660040e823b7
ARG YUNET_SHA256=8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4
ARG SFACE_SHA256=0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79
RUN mkdir -p /srv/models \
    && curl -fsSL -o /srv/models/yunet.onnx https://github.com/opencv/opencv_zoo/raw/${OPENCV_ZOO_COMMIT}/models/face_detection_yunet/face_detection_yunet_2023mar.onnx \
    && curl -fsSL -o /srv/models/sface.onnx https://github.com/opencv/opencv_zoo/raw/${OPENCV_ZOO_COMMIT}/models/face_recognition_sface/face_recognition_sface_2021dec.onnx \
    && echo "${YUNET_SHA256}  /srv/models/yunet.onnx" | sha256sum -c - \
    && echo "${SFACE_SHA256}  /srv/models/sface.onnx" | sha256sum -c -

# Anti-spoofing: MiniFASNet (minivision-ai/Silent-Face-Anti-Spoofing, Apache 2.0) ya en ONNX
COPY models/antispoof_*.onnx /srv/models/
COPY app.py .
EXPOSE 8020
HEALTHCHECK --interval=10s --timeout=5s --retries=3 CMD curl -fs http://localhost:8020/health || exit 1
CMD ["python", "app.py"]
