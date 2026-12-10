# Beach clip: encoded on the Jetson (x265, 320x180, 10 fps, ~30 / ~58 kbps), decoded + AI-upscaled here on the laptop.
# 2x2 grid: original | 30 kbps + Real-ESRGAN / 60 kbps plain bicubic | 60 kbps + Real-ESRGAN.  No detector.
import os, time, cv2, numpy as np, torch, spandrel
HERE = os.path.dirname(os.path.abspath(__file__)); W, H = 640, 360; OW, OH = 1280, 720  # output panels are 4x the 320x180 that was sent
net = spandrel.ModelLoader().load_from_file(os.path.join(HERE, "models", "realesr-general-x4v3.pth")).model.cuda().half().eval()

def read_all(p):
    c = cv2.VideoCapture(p); out = []
    while True:
        ok, f = c.read()
        if not ok: break
        out.append(f)
    return out

def sr(f):
    t = torch.from_numpy(f[:, :, ::-1].copy()).permute(2, 0, 1)[None].cuda().half() / 255
    with torch.no_grad(): y = net(t).clamp(0, 1)
    y = (y[0].permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)[:, :, ::-1]
    return y  # native 4x output, not shrunk

def label(img, text):
    img = img.copy(); cv2.rectangle(img, (0, 0), (OW, 40), (0, 0, 0), -1)
    cv2.putText(img, text, (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA); return img

def psnr(a, b): return 10 * np.log10(255 ** 2 / max(float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)), 1e-9))

orig = read_all(os.path.join(HERE, "beach.mp4")); a = read_all(os.path.join(HERE, "beach", "b30.mp4")); b = read_all(os.path.join(HERE, "beach", "b60.mp4"))
n = min(len(a), len(b)); print("orig", len(orig), "coded frames", n, a[0].shape)
out = os.path.join(HERE, "beach_reconstruction_max.mp4"); vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 10, (2 * OW, 2 * OH))
ps = {"sr30": [], "sr60": [], "bi60": []}; t_sr = 0.0
for i in range(n):
    c0 = int(round(i * 29.97 / 10)); bi = cv2.resize(b[i], (W, H), interpolation=cv2.INTER_CUBIC)
    # frame-rate conversion drops frames, so align: pick the original frame (within +-3) closest to this coded frame
    cand = [j for j in range(c0 - 3, c0 + 4) if 0 <= j < len(orig)]
    o = orig[max(cand, key=lambda j: psnr(orig[j], bi))]
    t0 = time.time(); s30 = sr(a[i]); s60 = sr(b[i]); torch.cuda.synchronize(); t_sr += time.time() - t0
    b60 = cv2.resize(b[i], (OW, OH), interpolation=cv2.INTER_CUBIC); big_o = cv2.resize(o, (OW, OH), interpolation=cv2.INTER_CUBIC)
    ps["sr30"].append(psnr(o, cv2.resize(s30, (W, H), interpolation=cv2.INTER_AREA))); ps["sr60"].append(psnr(o, cv2.resize(s60, (W, H), interpolation=cv2.INTER_AREA))); ps["bi60"].append(psnr(o, cv2.resize(b60, (W, H), interpolation=cv2.INTER_AREA)))
    top = np.hstack([label(big_o, "ORIGINAL 640x360 (shown enlarged 2x)"), label(s30, "30 kbps x265 + Real-ESRGAN 4x (1280x720)")])
    bot = np.hstack([label(b60, "58 kbps x265 + plain bicubic 4x"), label(s60, "58 kbps x265 + Real-ESRGAN 4x (1280x720)")])
    vw.write(np.vstack([top, bot]))
vw.release()
print("PSNR vs original (dB): 30k+SR %.2f | 58k+bicubic %.2f | 58k+SR %.2f" % tuple(np.mean(ps[k]) for k in ("sr30", "bi60", "sr60")))
print("Real-ESRGAN time on laptop GPU: %.1f ms per 320x180 frame (measured over %d frames, 2 frames per loop)" % (1000 * t_sr / (2 * n), n))
print("wrote", out, os.path.getsize(out) // 1024, "KB")
