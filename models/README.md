# Modelos anti-spoofing

`antispoof_2.7.onnx` y `antispoof_4.0.onnx` son MiniFASNetV2 (2.7x) y MiniFASNetV1SE (4.0x)
de [minivision-ai/Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing)
(Apache 2.0), convertidos de `.pth` a ONNX. YuNet y SFace no viven aquí: el Dockerfile los baja.

Para regenerarlos, desde la raíz del repo (PyTorch solo hace falta aquí, no en la imagen):

```bash
python3 -m venv /tmp/as && /tmp/as/bin/pip install torch onnx
R=https://raw.githubusercontent.com/minivision-ai/Silent-Face-Anti-Spoofing/master
mkdir -p /tmp/as/dl && cd /tmp/as/dl
curl -fsSLO $R/src/model_lib/MiniFASNet.py
curl -fsSL -o m27.pth $R/resources/anti_spoof_models/2.7_80x80_MiniFASNetV2.pth
curl -fsSL -o m40.pth $R/resources/anti_spoof_models/4_0_0_80x80_MiniFASNetV1SE.pth
/tmp/as/bin/python "$OLDPWD/models/convertir_antispoof.py" /tmp/as/dl "$OLDPWD/models"
```

Entrada: recorte BGR 80x80 sin normalizar (0-255), NCHW. Salida: 3 logits; clase 1 = real.
