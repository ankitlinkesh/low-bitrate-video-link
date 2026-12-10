# Held-out evaluation: bicubic vs pretrained Real-ESRGAN vs fine-tuned. Football test = coded frames 100-140 (never trained on);
# aerial val = frames 500-589 (never trained on). Detector survival uses the night YOLO on the football test frames.
import os, json, numpy as np, cv2, torch, spandrel
from ultralytics import YOLO
HERE = os.path.dirname(os.path.abspath(__file__)); LB = r".\lowbit\models"
BASE, FT = LB + r"\realesr-general-x4v3.pth", LB + r"\finetuned_vp8_x4v3.pth"; YM = r".\final_model\person_26n.pt"
BR = (30, 60)
load = lambda p: spandrel.ModelLoader().load_from_file(p).model.cuda().half().eval()
NETS = {"pretrained": load(BASE), "fine-tuned": load(FT)}

def sr(net, f):
    t = torch.from_numpy(f[:, :, ::-1].copy()).permute(2, 0, 1)[None].cuda().half() / 255
    with torch.no_grad(): y = net(t).clamp(0, 1)
    return (y[0].permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)[:, :, ::-1]
def bic(f): return cv2.resize(f, (f.shape[1] * 4, f.shape[0] * 4), interpolation=cv2.INTER_CUBIC)
METH = {"bicubic": bic, "pretrained": lambda f: sr(NETS["pretrained"], f), "fine-tuned": lambda f: sr(NETS["fine-tuned"], f)}
def psnr(a, b): return 10 * np.log10(255 ** 2 / max(float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)), 1e-9))
def ssim(a, b):
    a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float64); b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float64)
    C1, C2 = 6.5025, 58.5225; k = (11, 11); m1, m2 = cv2.GaussianBlur(a, k, 1.5), cv2.GaussianBlur(b, k, 1.5)
    s1 = cv2.GaussianBlur(a * a, k, 1.5) - m1 ** 2; s2 = cv2.GaussianBlur(b * b, k, 1.5) - m2 ** 2; s12 = cv2.GaussianBlur(a * b, k, 1.5) - m1 * m2
    return float(np.mean(((2 * m1 * m2 + C1) * (2 * s12 + C2)) / ((m1 ** 2 + m2 ** 2 + C1) * (s1 + s2 + C2))))
ld = lambda n, k: np.load(os.path.join(HERE, f"{n}_{k}.npy"))
out = {}
for name, idxs in (("aerial val (frames 500-589)", range(500, 590, 4)), ("football test (frames 100-140)", range(100, 141))):
    key = "aerial" if name.startswith("aerial") else "football"; hr = ld(key, "hr")
    for kb in BR:
        lr = ld(key, f"lr_{kb}k")
        for m, fn in METH.items():
            P, S = [], []
            for i in idxs:
                r = cv2.resize(fn(lr[i]), (hr.shape[2], hr.shape[1]), interpolation=cv2.INTER_AREA); P.append(psnr(hr[i], r)); S.append(ssim(hr[i], r))
            out[f"{name} | {kb} kbps | {m}"] = (float(np.mean(P)), float(np.mean(S)))
            print("%-32s %2d kbps  %-11s PSNR %.2f dB  SSIM %.4f" % (name, kb, m, np.mean(P), np.mean(S)), flush=True)

# detector survival on football test (reference = YOLO on the ORIGINAL frames, scaled 2x; NOT ground truth)
yolo = YOLO(YM); hr = ld("football", "hr"); T = list(range(100, 141))
def det(frames):
    res = []
    for k in range(0, len(frames), 8):
        for r in yolo.predict(frames[k:k + 8], imgsz=1280, conf=0.30, verbose=False, device=0): res.append(r.boxes.xyxy.cpu().numpy())
    return res
ref = [b * 2 for b in det([hr[i] for i in T])]
def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / max((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i, 1e-9)
print("\nDetector survival on football test: original has %d detections over %d frames (%.1f/frame)" % (sum(len(b) for b in ref), len(T), np.mean([len(b) for b in ref])))
for kb in BR:
    lr = ld("football", f"lr_{kb}k")
    for m, fn in METH.items():
        rc = det([fn(lr[i]) for i in T])
        for thr in (0.5,):
            tp = nr = nd = 0
            for a, b in zip(ref, rc):
                nr += len(a); nd += len(b); used = set()
                for x in a:
                    best, bj = 0.0, -1
                    for j, y in enumerate(b):
                        if j in used: continue
                        v = iou(x, y)
                        if v > best: best, bj = v, j
                    if best >= thr: tp += 1; used.add(bj)
            out[f"survival | {kb} kbps | {m}"] = (tp / max(nr, 1), nd)
            print("  %2d kbps %-11s found %3d of %3d original detections (recall %.2f) | made %3d boxes (IoU>=0.5)" % (kb, m, tp, nr, tp / max(nr, 1), nd), flush=True)

# comparison video (football test, 60 kbps): original | bicubic | pretrained | fine-tuned
lr = ld("football", "lr_60k"); H4, W4 = 1280, 720
def lab(img, t):
    img = img.copy(); cv2.rectangle(img, (0, 0), (W4, 44), (0, 0, 0), -1); cv2.putText(img, t, (10, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA); return img
vw = cv2.VideoWriter(os.path.join(HERE, "football_test_compare.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (2 * W4, 2 * H4))
for i in T:
    big = cv2.resize(hr[i], (W4, H4), interpolation=cv2.INTER_CUBIC); f = lr[i]
    vw.write(np.vstack([np.hstack([lab(big, "ORIGINAL (enlarged 2x)"), lab(bic(f), "VP8 58 kbps + bicubic 4x")]),
                        np.hstack([lab(METH["pretrained"](f), "Real-ESRGAN pretrained"), lab(METH["fine-tuned"](f), "Real-ESRGAN FINE-TUNED")])]))
vw.release()
cv2.imwrite(os.path.join(HERE, "football_test_frame120.png"), np.vstack([np.hstack([cv2.resize(hr[120], (W4, H4), interpolation=cv2.INTER_CUBIC), bic(lr[120])]), np.hstack([METH["pretrained"](lr[120]), METH["fine-tuned"](lr[120])])]))
json.dump(out, open(os.path.join(HERE, "eval_results.json"), "w"), indent=1); print("EVAL DONE")
