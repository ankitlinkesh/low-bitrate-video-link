# Codec comparison on the night-pitch clip (droneshot.mp4 -> 360x640, 10 fps, 100 frames, keyint 40, no B-frames / low delay).
# Quality is measured at the encoded resolution (no upscaling) against the downscaled original. Encode times are for THIS laptop (x86), not the Jetson.
import os, sys, time, subprocess, json, numpy as np, cv2, torch, lpips
H = os.path.dirname(os.path.abspath(__file__)); W = os.path.join(H, "work")
Y4M = os.path.join(W, "night_360x640.y4m"); REF = np.load(os.path.join(W, "night_360x640_ref.npy"))
SV = os.path.join(H, "src", "svtav1", "Bin", "Release", "SvtAv1EncApp.exe"); X265 = os.path.join(H, "src", "x265", "build_short", "x265.exe")
CODECS = {}
def add(name, ext, fn): CODECS[name] = (ext, fn)
add("x265 medium", "hevc", lambda kb, out: [X265, "--input", Y4M, "--bitrate", str(kb), "--vbv-maxrate", str(kb), "--vbv-bufsize", str(2 * kb), "--keyint", "40", "--bframes", "0", "--preset", "medium", "--output", out])
for p in (8, 5):
    add(f"SVT-AV1 preset {p}", "ivf", lambda kb, out, p=p: [SV, "-i", Y4M, "-b", out, "--rc", "2", "--tbr", str(kb), "--keyint", "40", "--preset", str(p), "--pred-struct", "1", "--lookahead", "0"])
EXTRA = os.path.join(H, "extra_codecs.py")
if os.path.exists(EXTRA): exec(open(EXTRA).read())   # rav1e / VVenC entries are added here when built
only = sys.argv[1:]  # optional codec-name filters
psnr = lambda a, b: 10 * np.log10(255 ** 2 / max(float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)), 1e-9))
lp = lpips.LPIPS(net="vgg", verbose=False).cuda().eval()
tl = lambda a: torch.from_numpy(np.ascontiguousarray(a[..., ::-1])).permute(2, 0, 1)[None].float().cuda() / 127.5 - 1
def decode(path):
    c = cv2.VideoCapture(path); o = []
    while True:
        ok, f = c.read()
        if not ok: break
        o.append(f)
    return o
rows = []
for name, (ext, fn) in CODECS.items():
    if only and not any(o.lower() in name.lower() for o in only): continue
    for kb in (20, 40, 80):
        out = os.path.join(W, "%s_%d.%s" % (name.replace(" ", "_"), kb, ext))
        if os.path.exists(out): os.remove(out)
        t0 = time.time(); r = subprocess.run(fn(kb, out), capture_output=True, text=True, env=dict(os.environ, PATH="C:\\mingw64\\bin;" + os.environ["PATH"])); dt = time.time() - t0
        if r.returncode != 0 or not os.path.exists(out): print("%-18s %2d kbps: ENCODE FAILED rc=%s %s" % (name, kb, r.returncode, (r.stderr or r.stdout)[-200:])); continue
        size = os.path.getsize(out); dec = decode(out); n = min(len(dec), len(REF))
        if n == 0: print("%-18s %2d kbps: decoded 0 frames (size %d)" % (name, kb, size)); continue
        P = [psnr(REF[i], dec[i]) for i in range(n)]; L = []
        for i in range(n):
            with torch.no_grad(): L.append(float(lp(tl(dec[i]), tl(REF[i]))))
        rows.append((name, kb, size * 8 / 10.0 / 1000, float(np.mean(P)), float(np.mean(L)), dt, n))
        print("%-18s target %2d -> actual %5.1f kbps | PSNR %.2f dB | LPIPS %.4f | encode %.1f s (%d frames)" % rows[-1], flush=True)
json.dump(rows, open(os.path.join(W, "results%s.json" % ("_" + "_".join(only) if only else "")), "w"), indent=1)
