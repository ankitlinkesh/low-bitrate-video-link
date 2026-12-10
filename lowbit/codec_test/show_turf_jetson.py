# Jetson-encoded (hardware H.265 + SVT-AV1 preset 12) turf clips, decoded on the laptop. Original = the same 100 frames.
import os, numpy as np, cv2, torch, lpips
H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, "work", "turf_demo"); J = os.path.join(D, "jetson")
y4m = open(os.path.join(D, "turf_640x360.y4m"), "rb").read(); hdr = y4m.index(b"\n") + 1; fs = 640 * 360 * 3 // 2; REF = []
for k in range(100):
    off = hdr + k * (fs + 6) + 6; REF.append(cv2.cvtColor(np.frombuffer(y4m[off:off + fs], np.uint8).reshape(540, 640), cv2.COLOR_YUV2BGR_I420))
REF = np.stack(REF)
def dec(p):
    c = cv2.VideoCapture(p); o = []
    while True:
        ok, f = c.read()
        if not ok: break
        o.append(f)
    return o
kb = lambda p: os.path.getsize(p) * 8 / 10000.0
psnr = lambda a, b: 10 * np.log10(255 ** 2 / max(float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)), 1e-9))
lp = lpips.LPIPS(net="vgg", verbose=False).cuda().eval(); tl = lambda a: torch.from_numpy(np.ascontiguousarray(a[..., ::-1])).permute(2, 0, 1)[None].float().cuda() / 127.5 - 1
out = {}
for t in (40, 60):
    for name, f in (("HW H.265", "hw_%d.mp4" % t), ("AV1 p12", "av1p12_%d.ivf" % t)):
        p = os.path.join(J, f); d = dec(p); n = min(len(d), 100)
        P = [psnr(REF[i], d[i]) for i in range(n)]
        with torch.no_grad(): L = [float(lp(tl(d[i]), tl(REF[i]))) for i in range(n)]
        out[(name, t)] = (d, kb(p)); print("%-9s (target %d) -> %.1f kbps | PSNR %.2f dB | LPIPS %.4f | %d frames" % (name, t, kb(p), np.mean(P), np.mean(L), n), flush=True)
def lab(img, t):
    img = img.copy(); cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1); cv2.putText(img, t, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA); return img
vp = os.path.join(D, "turf_jetson_hw265_vs_av1.mp4"); vw = cv2.VideoWriter(vp, cv2.VideoWriter_fourcc(*"mp4v"), 10, (1920, 720))
for i in range(100):
    row = lambda t: np.hstack([lab(REF[i], "ORIGINAL"), lab(out[("HW H.265", t)][0][i], "Jetson HW H.265 %.0f kbps" % out[("HW H.265", t)][1]), lab(out[("AV1 p12", t)][0][i], "Jetson AV1 p12 %.0f kbps" % out[("AV1 p12", t)][1])])
    vw.write(np.vstack([row(40), row(60)]))
vw.release(); print("wrote", vp)
i = 50; g = cv2.cvtColor(REF[i], cv2.COLOR_BGR2GRAY).astype(np.float32); best = (0, 0, 0)
for y in range(0, 360 - 100, 20):
    for x in range(0, 640 - 160, 20):
        s = float(g[y:y + 100, x:x + 160].std())
        if s > best[0]: best = (s, y, x)
_, y, x = best
def crop(img, t): return lab(cv2.resize(img[y:y + 100, x:x + 160], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST), t)
rows = [np.hstack([crop(REF[i], "ORIGINAL"), crop(out[("HW H.265", t)][0][i], "Jetson HW H.265 %.0f kbps" % out[("HW H.265", t)][1]), crop(out[("AV1 p12", t)][0][i], "Jetson AV1 p12 %.0f kbps" % out[("AV1 p12", t)][1])]) for t in (40, 60)]
cv2.imwrite(os.path.join(D, "turf_jetson_zoom.png"), np.vstack(rows)); print("wrote zoom")
