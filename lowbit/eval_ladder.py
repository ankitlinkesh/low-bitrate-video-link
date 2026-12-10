# Baseline for "send very little video, rebuild it on the ground": how many of the detections found on the ORIGINAL
# frames are still found after low-res / low-fps / low-bitrate x265 + plain bicubic upscaling?
# NOTE: this compares against detections on the original video (not ground truth), so it measures what the
# compression loses, not absolute accuracy.
# usage: python eval_ladder.py [ladder_dir] [upscaler: bicubic | <path/to/sr_model.pth>]
import sys, glob, os, re, json
import numpy as np, cv2
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
LADDER = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "ladder")
UP = sys.argv[2] if len(sys.argv) > 2 else "bicubic"
MODEL = r".\final_model\person_26n.pt"
CONF, W, H = 0.30, 720, 1280
model = YOLO(MODEL)


def read_all(path):
    c = cv2.VideoCapture(path); fr = []
    while True:
        ok, f = c.read()
        if not ok: break
        fr.append(f)
    return fr


def detect(frames):
    out = []
    for i in range(0, len(frames), 8):
        for r in model.predict(frames[i:i + 8], imgsz=1280, conf=CONF, verbose=False, device=0):
            out.append(r.boxes.xyxy.cpu().numpy())
    return out


def iou(a, b):
    ix = np.maximum(0, np.minimum(a[2], b[:, 2]) - np.maximum(a[0], b[:, 0])); iy = np.maximum(0, np.minimum(a[3], b[:, 3]) - np.maximum(a[1], b[:, 1]))
    i = ix * iy; u = (a[2]-a[0])*(a[3]-a[1]) + (b[:, 2]-b[:, 0])*(b[:, 3]-b[:, 1]) - i
    return i / np.maximum(u, 1e-9)


def upscale(f):
    if UP == "bicubic":
        return cv2.resize(f, (W, H), interpolation=cv2.INTER_CUBIC)
    return SR(f)  # defined below when an SR model is given


if UP != "bicubic":
    import torch, spandrel
    desc = spandrel.ModelLoader().load_from_file(UP); net = desc.model.cuda().half().eval(); scale = desc.scale

    def SR(f):
        t = torch.from_numpy(f[:, :, ::-1].copy()).permute(2, 0, 1)[None].cuda().half() / 255
        with torch.no_grad(): y = net(t).clamp(0, 1)
        y = (y[0].permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)[:, :, ::-1]
        return cv2.resize(y, (W, H), interpolation=cv2.INTER_AREA if y.shape[1] > W else cv2.INTER_CUBIC)

orig = read_all(os.path.join(HERE, "droneshot.mp4")); print("original frames", len(orig), orig[0].shape)
odet = detect(orig); print("detections/frame on original: %.1f" % np.mean([len(d) for d in odet]))
rows = []
for p in sorted(glob.glob(os.path.join(LADDER, "r*.mp4"))):
    m = re.search(r"r(\d+)x(\d+)_f(\d+)_b(\d+)", os.path.basename(p)); fps = int(m.group(3))
    fr = read_all(p)
    idx = [min(len(orig) - 1, int(round(i * 25.0 / fps))) for i in range(len(fr))]
    up = [upscale(f) for f in fr]
    dd = detect(up)
    tp = n_o = n_d = 0; psnr = []
    for k, i in enumerate(idx):
        a, b = odet[i], dd[k]; n_o += len(a); n_d += len(b)
        used = set()
        for x in a:
            if len(b) == 0: break
            v = iou(x, b); v[list(used)] = 0
            j = int(v.argmax())
            if v[j] >= 0.5: tp += 1; used.add(j)
        mse = np.mean((orig[i].astype(np.float32) - up[k].astype(np.float32)) ** 2); psnr.append(10 * np.log10(255 ** 2 / max(mse, 1e-9)))
    size = os.path.getsize(p); dur = len(fr) / fps if fps else 0
    rows.append((os.path.basename(p)[:-4], size * 8 / 10.0 / 1000, tp / max(n_o, 1), tp / max(n_d, 1), float(np.mean(psnr))))
    print("%-22s %6.1f kbps | recall %.2f precision %.2f | PSNR %.2f dB" % rows[-1], flush=True)
json.dump(rows, open(os.path.join(HERE, "results_%s.json" % ("bicubic" if UP == "bicubic" else os.path.basename(UP))), "w"))
