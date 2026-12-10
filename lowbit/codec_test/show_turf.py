# Turf-match segment (never the night clip): 640x360, 10 fps, 100 frames -> H.265 (x265 medium) and AV1 (SVT-AV1 preset 8) at 40 and 60 kbps. Laptop encodes.
import os, subprocess, numpy as np, cv2
H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, "work", "turf_demo")
SV = os.path.join(H, "src", "svtav1", "Bin", "Release", "SvtAv1EncApp.exe"); X = os.path.join(H, "src", "x265", "build_short", "x265.exe")
ENV = dict(os.environ, PATH=r"C:\mingw64\bin;" + os.environ["PATH"])
src = cv2.VideoCapture(r"data\Beautiful Drone Shots of Turf Football Full Match.mp4"); n = int(src.get(7)); start = int(n * 0.46); src.set(1, start); fr = []; i = 0
while len(fr) < 100:
    ok, f = src.read()
    if not ok: break
    if i % 6 == 0: fr.append(cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA))
    i += 1
REF = np.stack(fr); y4m = os.path.join(D, "turf_640x360.y4m")
with open(y4m, "wb") as f:
    f.write(b"YUV4MPEG2 W640 H360 F10:1 Ip A1:1 C420jpeg\n")
    for s in REF: f.write(b"FRAME\n"); f.write(cv2.cvtColor(s, cv2.COLOR_BGR2YUV_I420).tobytes())
def dec(p):
    c = cv2.VideoCapture(p); o = []
    while True:
        ok, f = c.read()
        if not ok: break
        o.append(f)
    return o
out = {}
for kb in (40, 60):
    h = os.path.join(D, "h265_%d.hevc" % kb); a = os.path.join(D, "av1_%d.ivf" % kb)
    subprocess.run([X, "--input", y4m, "--bitrate", str(kb), "--vbv-maxrate", str(kb), "--vbv-bufsize", str(2 * kb), "--keyint", "40", "--bframes", "0", "--preset", "medium", "--output", h], capture_output=True, env=ENV)
    want = os.path.getsize(h) * 8 / 10000.0; best = None   # AV1 rate control overshoots: search the target whose ACTUAL bitrate is closest to what H.265 used
    for t in sorted(set([8, 12, 16, 20, 24, 28, 32, 36, 40, 45, 50, 55, 60])):
        tmp = os.path.join(D, "tmp_av1.ivf"); subprocess.run([SV, "-i", y4m, "-b", tmp, "--rc", "2", "--tbr", str(t), "--keyint", "40", "--preset", "8", "--pred-struct", "1", "--lookahead", "0"], capture_output=True, env=ENV)
        act = os.path.getsize(tmp) * 8 / 10000.0
        if best is None or abs(act - want) < best[0]: best = (abs(act - want), t, act); os.replace(tmp, a)
    print("AV1 for %d: chose target %d -> actual %.1f kbps (H.265 used %.1f)" % (kb, best[1], best[2], want))
    out[("h265", kb)] = (dec(h), os.path.getsize(h) * 8 / 10000.0); out[("av1", kb)] = (dec(a), os.path.getsize(a) * 8 / 10000.0)
psnr = lambda a, b: 10 * np.log10(255 ** 2 / max(float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)), 1e-9))
for k, (d, kbps) in out.items(): print("%-6s target %d -> actual %.1f kbps | PSNR %.2f dB | %d frames" % (k[0].upper(), k[1], kbps, np.mean([psnr(REF[i], d[i]) for i in range(min(len(d), 100))]), len(d)))
def lab(img, t):
    img = img.copy(); cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1); cv2.putText(img, t, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA); return img
vp = os.path.join(D, "turf_h265_vs_av1.mp4"); vw = cv2.VideoWriter(vp, cv2.VideoWriter_fourcc(*"mp4v"), 10, (1920, 720))
for i in range(100):
    row = lambda kb: np.hstack([lab(REF[i], "ORIGINAL"), lab(out[("h265", kb)][0][i], "H.265 %.0f kbps" % out[("h265", kb)][1]), lab(out[("av1", kb)][0][i], "AV1 %.0f kbps" % out[("av1", kb)][1])])
    vw.write(np.vstack([row(40), row(60)]))
vw.release(); print("wrote", vp)
# zoom on the busiest region (players) at frame 50
i = 50; g = cv2.cvtColor(REF[i], cv2.COLOR_BGR2GRAY).astype(np.float32); best = (0, 0, 0)
for y in range(0, 360 - 100, 20):
    for x in range(0, 640 - 160, 20):
        s = float(g[y:y + 100, x:x + 160].std())
        if s > best[0]: best = (s, y, x)
_, y, x = best; z = 3
def crop(img, t): c = cv2.resize(img[y:y + 100, x:x + 160], None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST); return lab(c, t)
rows = [np.hstack([crop(REF[i], "ORIGINAL"), crop(out[("h265", kb)][0][i], "H.265 %.0f kbps" % out[("h265", kb)][1]), crop(out[("av1", kb)][0][i], "AV1 %.0f kbps" % out[("av1", kb)][1])]) for kb in (40, 60)]
cv2.imwrite(os.path.join(D, "turf_zoom.png"), np.vstack(rows)); print("wrote zoom at y=%d x=%d" % (y, x))
