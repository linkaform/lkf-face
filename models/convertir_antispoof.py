import sys, torch
sys.path.insert(0, sys.argv[1])
from MiniFASNet import MiniFASNetV2, MiniFASNetV1SE
dl, out = sys.argv[1], sys.argv[2]
for pth, fn, name in (('m27.pth', MiniFASNetV2, 'antispoof_2.7.onnx'), ('m40.pth', MiniFASNetV1SE, 'antispoof_4.0.onnx')):
    m = fn(conv6_kernel=(5, 5))           # 80x80 -> kernel ((80+15)//16,)*2
    sd = torch.load(f'{dl}/{pth}', map_location='cpu', weights_only=True)
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    m.load_state_dict(sd); m.eval()
    torch.onnx.export(m, torch.zeros(1, 3, 80, 80), f'{out}/{name}', input_names=['input'], output_names=['logits'], opset_version=13, dynamo=False)
    print('ok', name)
