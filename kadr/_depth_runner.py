"""Run by the Python that has onnxruntime (DirectML / CUDA / CPU) or torch + transformers (kadr/depth.py finds it):
python _depth_runner.py MODEL EDGE REGIONS SRC OUT [SRC OUT …] → one JSON line."""
import json, os, sys, time
import numpy as np
from PIL import Image

model, edge, regions, pairs = sys.argv[1], float(sys.argv[2]), json.loads(sys.argv[3]), sys.argv[4:]
t0 = time.time()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _depth_smooth import smooth                               # numpy and Pillow only: tests call it without the model

ONNX_MODEL = os.path.expanduser('~/.kadr/models/depth_anything_v2_vits.onnx')
use_onnx = os.path.exists(ONNX_MODEL)
sess = None
dev = 'cpu'

if use_onnx:
    try:
        import onnxruntime as ort
        avail = ort.get_available_providers()
        provs = [p for p in ('CUDAExecutionProvider', 'CoreMLExecutionProvider', 'DmlExecutionProvider', 'CPUExecutionProvider') if p in avail] or avail
        sess = ort.InferenceSession(ONNX_MODEL, providers=provs)
        active = sess.get_providers()[0]
        dev = 'cuda' if 'CUDA' in active else 'coreml' if 'CoreML' in active else 'dml' if 'Dml' in active else 'cpu'
    except Exception:
        use_onnx = False

if not use_onnx:
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        dev = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
        proc = AutoImageProcessor.from_pretrained(model, local_files_only=True)
        net = AutoModelForDepthEstimation.from_pretrained(model, local_files_only=True).to(dev).eval()
    except Exception as e:
        print(json.dumps({'error': f'модели {model} нет на этом компьютере ({type(e).__name__}): kadr depth --download'}))
        sys.exit(2)

loaded, done = time.time() - t0, []
MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]

for src, out in zip(pairs[0::2], pairs[1::2]):
    t1 = time.time()
    im = Image.open(src).convert('RGB')
    if use_onnx:
        scale = 518.0 / min(im.width, im.height)
        nw = max(14, int(round(im.width * scale / 14.0)) * 14)
        nh = max(14, int(round(im.height * scale / 14.0)) * 14)
        resized = im.resize((nw, nh), Image.BICUBIC)
        x = (np.asarray(resized, np.float32).transpose(2, 0, 1) / 255.0 - MEAN) / STD
        pred = sess.run(None, {'pixel_values': x[None]})[0][0].astype(np.float32)
        d = np.asarray(Image.fromarray(pred, mode='F').resize((im.width, im.height), Image.BICUBIC), np.float32)
    else:
        import torch
        inputs = proc(images=im, return_tensors='pt').to(dev)
        with torch.no_grad():
            d = net(**inputs).predicted_depth
        d = torch.nn.functional.interpolate(d[:, None].float(), size=(im.height, im.width), mode='bicubic', align_corners=False)[0, 0].cpu().numpy()
    lo, hi = np.percentile(d, 0.5), np.percentile(d, 99.5)     # the picture's own range, a few stray pixels aside
    n = np.clip((d - lo) / max(hi - lo, 1e-9), 0, 1)
    rng = np.random.default_rng(7)
    agreed = [round(smooth(n, r['pts'], 2, rng), 2) for r in regions]
    g = Image.fromarray(np.round(n * 255).astype(np.uint8), 'L')     # white is near — what the parallax effect reads
    if edge > 0:
        from PIL import ImageFilter
        r = max(1, int(round(edge * im.width / 1000)))
        g = g.filter(ImageFilter.MaxFilter(2 * r + 1)).filter(ImageFilter.GaussianBlur(max(0.6, r / 3)))
    g.save(out)
    done.append({'src': src, 'out': out, 'size': [im.width, im.height], 'seconds': round(time.time() - t1, 2), 'agreed': agreed})
print(json.dumps({'device': dev, 'load_seconds': round(loaded, 2), 'maps': done}))
