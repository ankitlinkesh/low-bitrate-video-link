# How fast can BasicVSR++ / RealBasicVSR go at the live size (320x180 in -> 1280x720 out) with half precision and shorter windows?
# Same data and scoring as vsr_bench.py variant B (hw_60 clip, ground truth 640x360, output area-downscaled 2x). Prints ms per OUTPUT frame, VRAM, PSNR, and PSNR against the fp32 result.
import os, sys, time, numpy as np, cv2, torch, torch.nn.functional as F
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import vsr_models as V
D = os.path.join(H, "..", "codec_test", "work", "turf_demo"); T = int(sys.argv[1]) if len(sys.argv) > 1 else 60
d = open(os.path.join(D, "turf_640x360.y4m"), "rb").read(); i = d.index(b"\n") + 1; fs = 640 * 360 * 3 // 2; REF = []
while i < len(d) and len(REF) < T:
    i = d.index(b"\n", i) + 1; REF.append(cv2.cvtColor(np.frombuffer(d[i:i + fs], np.uint8).reshape(540, 640), cv2.COLOR_YUV2RGB_I420)); i += fs
c = cv2.VideoCapture(os.path.join(D, "jetson", "hw_60.mp4")); DEC = []
while len(DEC) < T:
    ok, f = c.read()
    if not ok: break
    DEC.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
X = torch.from_numpy(np.stack([cv2.resize(f, (320, 180), interpolation=cv2.INTER_AREA) for f in DEC])).permute(0, 3, 1, 2).float() / 255.
G = torch.from_numpy(np.stack(REF[:len(DEC)])).permute(0, 3, 1, 2).float() / 255.
torch.backends.cudnn.benchmark = True
def psnr(a, b): return float(np.mean([10 * np.log10(1 / max(float(torch.mean((a[k] - b[k]) ** 2)), 1e-9)) for k in range(len(a))]))
def run(m, S, M, half):
    outs = []; secs = 0.0; torch.cuda.reset_peak_memory_stats()
    for s in range(0, len(X), S):
        lo = max(0, s - M); hi = min(len(X), s + S + M); inp = X[lo:hi][None].cuda()
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=half): y = m(inp)[0].float()
        torch.cuda.synchronize(); secs += time.perf_counter() - t0
        k0 = s - lo; outs.append(F.avg_pool2d(y[k0:k0 + min(S, len(X) - s)].clamp(0, 1), 2).cpu()); del y
    return torch.cat(outs), 1000 * secs / len(X), torch.cuda.max_memory_allocated() / 1e6
for name in ("basicvsrpp", "realbasicvsr"):
    m = V.load(name, os.path.join(H, "weights")).cuda(); run(m, 4, 1, True); run(m, 4, 1, False)       # warm-up
    base = None; print("\n%s  (%d frames)" % (name, len(X)))
    for S, M, half in ((6, 2, False), (6, 2, True), (4, 1, True), (2, 1, True), (2, 0, True)):
        run(m, S, M, half)                       # first pass only lets cuDNN tune this window shape; the second pass is timed
        o, ms, vram = run(m, S, M, half)
        if base is None: base = o
        print("  keep %d +-%d %s | %6.1f ms/frame | VRAM %5.0f MB | PSNR vs truth %.2f dB | vs fp32 result %.1f dB" % (S, M, "fp16" if half else "fp32", ms, vram, psnr(o, G[:len(o)]), psnr(o, base) if base is not o else float("inf")), flush=True)
    del m; torch.cuda.empty_cache()
