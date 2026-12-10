# Frame-rate up-conversion experiment on real 60 fps turf footage (ground truth for every in-between frame).
# Sender: downscale to 320x180, send every S-th frame (S=6 -> 10 fps, S=4 -> 15 fps), x265 at 40/60 kbps (laptop, software) or no codec (control).
# Receiver: rebuild 20/30 fps by (hold | blend | DIS optical-flow interpolation) at 320x180, then bicubic x2 to 640x360. Metrics on the SYNTHETIC frames only.
import os, subprocess, sys, numpy as np, cv2, torch, lpips
H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, "work", "interp"); os.makedirs(D, exist_ok=True)
X = os.path.join(H, "src", "x265", "build_short", "x265.exe"); ENV = dict(os.environ, PATH="C:\\mingw64\\bin;" + os.environ["PATH"])
SRC = "data\\Beautiful Drone Shots of Turf Football Full Match.mp4"
N = 600  # 10 s at 60 fps
cap = cv2.VideoCapture(SRC); total = int(cap.get(7)); cap.set(1, int(total * 0.46)); GT = []
while len(GT) < N:
    ok, f = cap.read()
    if not ok: break
    GT.append(cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA))
N = len(GT); print("ground-truth frames (60 fps, 640x360):", N)
small = lambda f: cv2.resize(f, (320, 180), interpolation=cv2.INTER_AREA)
up = lambda f: cv2.resize(f, (640, 360), interpolation=cv2.INTER_CUBIC)
def dec(path):
    c = cv2.VideoCapture(path); o = []
    while True:
        ok, f = c.read()
        if not ok: break
        o.append(f)
    return o
def sent_frames(S, kb):
    fr = [small(GT[i]) for i in range(0, N, S)]
    if kb is None: return fr
    y4m = os.path.join(D, "s%d.y4m" % S); fps = 60 // S
    with open(y4m, "wb") as f:
        f.write(("YUV4MPEG2 W320 H180 F%d:1 Ip A1:1 C420jpeg\n" % fps).encode())
        for s in fr: f.write(b"FRAME\n"); f.write(cv2.cvtColor(s, cv2.COLOR_BGR2YUV_I420).tobytes())
    out = os.path.join(D, "s%d_%d.hevc" % (S, kb))
    subprocess.run([X, "--input", y4m, "--bitrate", str(kb), "--vbv-maxrate", str(kb), "--vbv-bufsize", str(2 * kb), "--keyint", str(2 * fps), "--bframes", "0", "--preset", "medium", "--output", out], capture_output=True, env=ENV)
    d = dec(out); print("   codec %d kbps, %d fps: %d -> %d frames, actual %.1f kbps" % (kb, fps, len(fr), len(d), os.path.getsize(out) * 8 / (len(fr) / fps) / 1000)); return d
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
def flow_interp(A, B, t):
    ga, gb = cv2.cvtColor(A, cv2.COLOR_BGR2GRAY), cv2.cvtColor(B, cv2.COLOR_BGR2GRAY)
    fab = dis.calc(ga, gb, None); fba = dis.calc(gb, ga, None); h, w = ga.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    wa = cv2.remap(A, gx - t * fab[..., 0], gy - t * fab[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)           # A pulled forward to time t
    wb = cv2.remap(B, gx - (1 - t) * fba[..., 0], gy - (1 - t) * fba[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)  # B pulled back to time t
    return cv2.addWeighted(wa, 1 - t, wb, t, 0)
METH = {"hold": lambda A, B, t: A, "blend": lambda A, B, t: cv2.addWeighted(A, 1 - t, B, t, 0), "flow": flow_interp}

import time
sys.path.insert(0, os.path.join(H, "src", "rife"))
from train_log.RIFE_HDv3 import Model
_rm = Model(); _rm.load_model(os.path.join(H, "src", "rife", "train_log"), -1); _rm.eval(); _rm.device()
def _rife(A, B, t):
    h, w = A.shape[:2]; ph, pw = ((h - 1) // 128 + 1) * 128, ((w - 1) // 128 + 1) * 128
    pad = lambda im: torch.nn.functional.pad(torch.from_numpy(im.copy()).permute(2, 0, 1)[None].float().cuda() / 255., (0, pw - w, 0, ph - h))
    with torch.no_grad(): o = _rm.inference(pad(A), pad(B), t, 1.0)
    return (o[0, :, :h, :w].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
rife_small = lambda A, B, t: _rife(A, B, t)
rife_big = lambda A, B, t: _rife(up(A), up(B), t)
fit = lambda x: x if x.shape[1] == 640 else up(x)
METH["rife@320x180"] = rife_small; METH["rife@640x360"] = rife_big; TIMES = {}
psnr = lambda a, b: 10 * np.log10(255 ** 2 / max(float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)), 1e-9))
lp = lpips.LPIPS(net="vgg", verbose=False).cuda().eval(); tl = lambda a: torch.from_numpy(np.ascontiguousarray(a[..., ::-1])).permute(2, 0, 1)[None].float().cuda() / 127.5 - 1
def motion_psnr(gt, ref):
    g = cv2.cvtColor(gt, cv2.COLOR_BGR2GRAY).astype(np.float32); r = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.float32)
    m = cv2.dilate((np.abs(g - r) > 15).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)   # pixels that move between the neighbouring REAL frames
    return None if m.sum() < 30 else 10 * np.log10(255 ** 2 / max(float(np.mean((gt.astype(np.float32)[m] - ref.astype(np.float32)[m]) ** 2)), 1e-9))
def run(S, step, kb):
    sent = sent_frames(S, kb); res = {m: ([], [], []) for m in METH}; real = []
    for idx in range(0, N - S, step):
        k, r = divmod(idx, S)
        if k + 1 >= len(sent): break
        if r == 0: real.append(psnr(GT[idx], up(sent[k]))); continue
        t = r / S; gt = GT[idx]; ref = GT[k * S]
        for m, fn in METH.items():
            _t0 = time.perf_counter(); out = fit(fn(sent[k], sent[k + 1], t)); torch.cuda.synchronize(); TIMES.setdefault(m, []).append(time.perf_counter() - _t0); P = psnr(gt, out); mp = motion_psnr(gt, ref)
            with torch.no_grad(): L = float(lp(tl(out), tl(gt)))
            res[m][0].append(P); res[m][1].append(L)
            if mp is not None: res[m][2].append(motion_psnr_out(gt, out, ref))
    return res, np.mean(real) if real else float("nan")
def motion_psnr_out(gt, out, ref):
    g = cv2.cvtColor(gt, cv2.COLOR_BGR2GRAY).astype(np.float32); r = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.float32)
    m = cv2.dilate((np.abs(g - r) > 15).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    return 10 * np.log10(255 ** 2 / max(float(np.mean((gt.astype(np.float32)[m] - out.astype(np.float32)[m]) ** 2)), 1e-9))
cases = [("10 -> 20 fps", 6, 3), ("10 -> 30 fps", 6, 2), ("15 -> 30 fps", 4, 2)]
for name, S, step in cases:
    for kb in (None, 40, 60):
        print("\n== %s | %s" % (name, "no codec (control)" if kb is None else "x265 %d kbps" % kb), flush=True)
        res, real = run(S, step, kb)
        print("   real (transmitted) frames, bicubic x2: PSNR %.2f dB" % real)
        for m, (P, L, MP) in res.items(): print("   %-6s synthetic frames (%d): PSNR %.2f dB | LPIPS %.4f | PSNR on moving pixels %.2f dB" % (m, len(P), np.mean(P), np.mean(L), np.mean(MP) if MP else float("nan")), flush=True)
# comparison video: 10 -> 30 fps, x265 60 kbps: ground truth | hold | blend | flow  (each 640x360, 30 fps)
S, step, kb = 6, 2, 60; sent = sent_frames(S, kb)
def lab(img, t):
    img = img.copy(); cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1); cv2.putText(img, t, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA); return img
vp = os.path.join(D, "interp_rife_10to30_60kbps.mp4"); vw = cv2.VideoWriter(vp, cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720))
for idx in range(0, N - S, step):
    k, r = divmod(idx, S)
    if k + 1 >= len(sent): break
    t = r / S; outs = {m: fit(fn(sent[k], sent[k + 1], t)) for m, fn in METH.items()}
    vw.write(np.vstack([np.hstack([lab(GT[idx], "GROUND TRUTH 30 fps"), lab(outs["blend"], "blend")]), np.hstack([lab(outs["flow"], "optical flow (OpenCV)"), lab(outs["rife@640x360"], "RIFE 4.26 (at 640x360)")])]))
vw.release(); print("\nwrote", vp)
