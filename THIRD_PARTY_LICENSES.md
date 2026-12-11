# Licencias de terceros

lkf-face usa modelos preentrenados de terceros. Cada uno conserva su licencia original.

| Modelo | Uso | Origen | Licencia | ¿En este repo? |
| --- | --- | --- | --- | --- |
| YuNet (`face_detection_yunet_2023mar`) | detección de caras | [opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | MIT, © 2020 Shiqi Yu | No: lo baja el Dockerfile |
| SFace (`face_recognition_sface_2021dec`) | huella facial 128-d | [opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) | Apache 2.0 | No: lo baja el Dockerfile |
| MiniFASNetV2 (2.7x), MiniFASNetV1SE (4.0x) | anti-spoofing | [minivision-ai/Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing) | Apache 2.0 | Sí: `models/antispoof_*.onnx` |

## Modificaciones (Apache 2.0, sección 4)

`models/antispoof_2.7.onnx` y `models/antispoof_4.0.onnx` se derivan de los pesos
`2.7_80x80_MiniFASNetV2.pth` y `4_0_0_80x80_MiniFASNetV1SE.pth` de Silent-Face-Anti-Spoofing.
El único cambio es el formato: se exportaron de PyTorch a ONNX (opset 13) con
`models/convertir_antispoof.py`, sin reentrenar ni alterar los pesos.

Texto completo de las licencias:

- Apache 2.0: https://www.apache.org/licenses/LICENSE-2.0
- MIT (YuNet): https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE
