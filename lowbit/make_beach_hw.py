# Hardware (Jetson nvv4l2h265enc) vs software (x265) at ~30 and ~60 kbps, both decoded + Real-ESRGAN-upscaled on the laptop.
import os, time, cv2, numpy as np, torch, spandrel
HERE = os.path.dirname(os.path.abspath(__file__)); W, H = 640, 360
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
    return cv2.resize(y, (W, H), interpolation=cv2.INTER_AREA)
def label(img, text):
    img = img.copy(); cv2.rectangle(img, (0, 0), (W, 26), (0, 0, 0), -1)
    cv2.putText(img, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA); return img
def psnr(a, b): return 10 * np.log10(255 ** 2 / max(float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)), 1e-9))
up = lambda f: cv2.resize(f, (W, H), interpolation=cv2.INTER_CUBIC)
orig = read_all(os.path.join(HERE, "beach.mp4"))
S = {"sw30": read_all(os.path.join(HERE, "beach", "b30.mp4")), "sw58": read_all(os.path.join(HERE, "beach", "b60.mp4")),
     "hw32": read_all(os.path.join(HERE, "beach_hw", "hw30.mp4")), "hw61": read_all(os.path.join(HERE, "beach_hw", "hw60.mp4"))}
# The hardware clips come out shifted in time vs the software ones: find that offset (in 10 fps frames) and remove it.
OFF = {}
for k in ("hw32", "hw61"):
    best = max(range(-8, 9), key=lambda d: np.mean([psnr(S[k][i], S["sw58"][i + d]) for i in range(10, 250, 6) if 0 <= i + d < len(S["sw58"])]))
    OFF[k] = best; print(k, "best time offset vs software clip:", best, "frames (= %.2f s)" % (best / 10.0))
# hw[j] matches sw[j+d]  ->  aligned[i] = hw[i-d]: delay the hardware clip by d frames (repeat its first frame)
for k, d in OFF.items(): S[k] = ([S[k][0]] * d + S[k]) if d >= 0 else S[k][-d:]
n = min(len(v) for v in S.values()) - 1; print("frames used", n, {k: len(v) for k, v in S.items()})
out = os.path.join(HERE, "beach_hw_vs_sw.mp4"); vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 10, (2 * W, 2 * H))
P = {k: [] for k in S}; PB = {k: [] for k in S}
for i in range(n):
    c0 = int(round(i * 29.97 / 10)); ref = up(S["sw58"][i])
    cand = [j for j in range(c0 - 3, c0 + 4) if 0 <= j < len(orig)]
    o = orig[max(cand, key=lambda j: psnr(orig[j], ref))]
    rec = {k: sr(S[k][i]) for k in S}
    for k in S: P[k].append(psnr(o, rec[k])); PB[k].append(psnr(o, up(S[k][i])))
    top = np.hstack([label(o, "ORIGINAL 640x360"), label(rec["hw32"], "HARDWARE H.265 32 kbps + Real-ESRGAN")])
    bot = np.hstack([label(rec["sw30"], "software x265 30 kbps + Real-ESRGAN"), label(rec["hw61"], "HARDWARE H.265 61 kbps + Real-ESRGAN")])
    vw.write(np.vstack([top, bot]))
vw.release()
print("PSNR vs original, dB   (Real-ESRGAN | plain bicubic)")
for k, nm in (("sw30", "software x265 30.2 kbps"), ("hw32", "hardware H.265 31.9 kbps"), ("sw58", "software x265 58.5 kbps"), ("hw61", "hardware H.265 61.0 kbps")):
    print("  %-26s %.2f | %.2f" % (nm, np.mean(P[k]), np.mean(PB[k])))
print("wrote", out, os.path.getsize(out) // 1024, "KB")
