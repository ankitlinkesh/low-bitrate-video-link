# Benchmark: bicubic | run2 (our fine-tuned Real-ESRGAN-compact) | BasicVSR++ | RealBasicVSR on the Jetson HARDWARE-encoded turf clips (ground truth = original 640x360 frames).
# Variant A: input = the decoded 640x360 clip, x4 -> 2560x1440, area-downscaled back to 640x360 and compared with the ground truth  (measures compression-damage removal only)
# Variant B: input = the clip area-downscaled to 320x180 (the live stream's size), x4 -> 1280x720, area-downscaled 2x and compared                (SR + restoration at the live resolution)
# Variant C: sanity check of the port: ground truth bicubic-downscaled 4x -> x4 -> compare directly (clean degradation these models were trained on)
# Usage: python vsr_bench.py hw_60 [A B C]
import os, sys, time, numpy as np, cv2, torch, torch.nn.functional as F, lpips, spandrel
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import vsr_models as V
LB = os.path.abspath(os.path.join(H, ".."))
D = os.path.join(LB, "codec_test", "work", "turf_demo"); OUT = os.path.join(H, "out"); os.makedirs(OUT, exist_ok=True)
clip = sys.argv[1]; variants = sys.argv[2:] or ["A", "B", "C"]
def read_y4m(p, w=640, h=360):
    d = open(p, "rb").read(); i = d.index(b"\n") + 1; fs = w * h * 3 // 2; fr = []
    while i < len(d):
        i = d.index(b"\n", i) + 1; fr.append(cv2.cvtColor(np.frombuffer(d[i:i + fs], np.uint8).reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_I420)); i += fs
    return fr
def read_vid(p):
    c = cv2.VideoCapture(p); o = []
    while True:
        ok, f = c.read()
        if not ok: break
        o.append(f)
    return o
REF = read_y4m(os.path.join(D, "turf_640x360.y4m")); DEC = read_vid(os.path.join(D, "jetson", clip + ".mp4")); T = min(len(REF), len(DEC)); REF, DEC = REF[:T], DEC[:T]
print("clip %s: %d frames, %dx%d, file %d bytes" % (clip, T, DEC[0].shape[1], DEC[0].shape[0], os.path.getsize(os.path.join(D, "jetson", clip + ".mp4"))), flush=True)
lp = lpips.LPIPS(net="vgg", verbose=False).cuda().eval()
psnr = lambda a, b: 10 * np.log10(255 ** 2 / max(float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)), 1e-9))
tl = lambda a: torch.from_numpy(np.ascontiguousarray(a[..., ::-1])).permute(2, 0, 1)[None].float().cuda() / 127.5 - 1
def score(outs):   # outs: list of BGR uint8 at 640x360
    P = [psnr(REF[i], outs[i]) for i in range(T)]
    with torch.no_grad(): L = [float(lp(tl(outs[i]), tl(REF[i]))) for i in range(T)]
    return np.mean(P), np.mean(L)
def to_t(frames): return torch.from_numpy(np.stack([f[..., ::-1] for f in frames]).copy()).permute(0, 3, 1, 2).float() / 255.   # T,3,h,w RGB
def to_u8(y): return (y.clamp(0, 1).permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)[..., ::-1]
mods = {}
def get(name):
    if name not in mods: mods[name] = V.load(name, os.path.join(H, "weights")).cuda()
    return mods[name]
run2 = spandrel.ModelLoader().load_from_file(os.path.join(LB, "models", "finetuned_multiscene_visdrone_x4v3.pth")).model.cuda().half().eval()
KEEP = 50; saved = {}
def run_video(name, X, down, window=(6, 2, False)):
    """X: T,3,h,w CPU float RGB. Returns list of BGR uint8 outputs downscaled by `down` (1 = none), total model seconds, peak VRAM MB, the 4x frame KEEP."""
    S, M, half = window; m = get(name); outs = [None] * len(X); big = None; secs = 0.0; torch.cuda.reset_peak_memory_stats()
    for s in range(0, len(X), S):
        lo = max(0, s - M); hi = min(len(X), s + S + M); inp = X[lo:hi][None].cuda()
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=half): y = m(inp)[0].float()
        torch.cuda.synchronize(); secs += time.perf_counter() - t0
        for j in range(s, min(s + S, len(X))):
            f = y[j - lo]; outs[j] = to_u8(F.avg_pool2d(f[None], down)[0] if down > 1 else f)
            if j == KEEP: big = to_u8(f)
        del y, inp
    return outs, secs, torch.cuda.max_memory_allocated() / 1e6, big
def try_run(name, X, down):
    for w in [(6, 2, False), (4, 1, False), (4, 1, True), (2, 1, True)]:
        try:
            r = run_video(name, X, down, w); return r + (w,)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); print("   (out of memory with window %s, retrying smaller)" % (w,), flush=True)
    return None
def run_run2(X, down):
    outs = []; secs = 0.0; big = None
    for i in range(len(X)):
        t = X[i][None].cuda().half(); torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad(): y = run2(t).clamp(0, 1)
        torch.cuda.synchronize(); secs += time.perf_counter() - t0; f = y[0].float()
        outs.append(to_u8(F.avg_pool2d(f[None], down)[0] if down > 1 else f))
        if i == KEEP: big = to_u8(f)
    return outs, secs, 0.0, big
rows = []
def report(var, label, outs, secs, vram, w=None):
    p, l = score(outs); ms = 1000 * secs / T if secs else float("nan")
    line = "%s | %-22s | PSNR %.2f dB | LPIPS %.4f | %s | VRAM %s%s" % (var, label, p, l, ("%.0f ms/frame" % ms) if secs else "(cpu/instant)", ("%.0f MB" % vram) if vram else "-", (" | window keep %d +-%d%s" % (w[0], w[1], " fp16" if w[2] else "")) if w else "")
    print(line, flush=True); rows.append(line)
# warm-up (kernel selection) so timings are fair
with torch.no_grad(): get("basicvsrpp")(torch.rand(1, 4, 3, 96, 96).cuda()); get("realbasicvsr")(torch.rand(1, 4, 3, 96, 96).cuda())
for var in variants:
    if var == "A": X = to_t(DEC); down = 4; base = [cv2.resize(DEC[i], (2560, 1440), interpolation=cv2.INTER_CUBIC) for i in range(0)]; GT_NOTE = "input 640x360 (as decoded)"
    elif var == "B": small = [cv2.resize(f, (320, 180), interpolation=cv2.INTER_AREA) for f in DEC]; X = to_t(small); down = 2; GT_NOTE = "input 320x180"
    else: small = [cv2.resize(f, (160, 90), interpolation=cv2.INTER_CUBIC) for f in REF]; X = to_t(small); down = 1; GT_NOTE = "input 160x90 (clean bicubic of ground truth)"
    print("\n=== variant %s: %s ===" % (var, GT_NOTE), flush=True)
    if var == "A": report(var, "decoded clip, untouched", DEC, 0, 0)
    if var == "A": pass
    else:
        up = [cv2.resize(s, (640, 360), interpolation=cv2.INTER_CUBIC) for s in (small)]; report(var, "bicubic upscale", up, 0, 0)
    saved[var] = {}
    o, s, v, big = run_run2(X, down); report(var, "run2 (current model)", o, s, v); saved[var]["run2"] = big
    for name, label in (("basicvsrpp", "BasicVSR++"), ("realbasicvsr", "RealBasicVSR")):
        r = try_run(name, X, down)
        if r is None: print("%s | %s: could not run (out of memory)" % (var, label), flush=True); continue
        o, s, v, big, w = r; report(var, label, o, s, v, w); saved[var][name] = big
    if var in ("A", "B"):
        # crop of the busiest region (players) at frame KEEP, shown at the models' 4x scale (B: 2x)
        g = cv2.cvtColor(REF[KEEP], cv2.COLOR_BGR2GRAY).astype(np.float32); best = (0, 0, 0)
        for y in range(0, 360 - 100, 20):
            for x in range(0, 640 - 160, 20):
                sd = float(g[y:y + 100, x:x + 160].std())
                if sd > best[0]: best = (sd, y, x)
        _, y0, x0 = best; sc = 4 if var == "A" else 2; ow, oh = 160 * sc, 100 * sc
        def cr(img, scale): return img[y0 * scale:(y0 + 100) * scale, x0 * scale:(x0 + 160) * scale]
        def lab(img, t): img = img.copy(); cv2.rectangle(img, (0, 0), (img.shape[1], 22), (0, 0, 0), -1); cv2.putText(img, t, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA); return img
        src = DEC[KEEP] if var == "A" else small[KEEP]; sscale = 1 if var == "A" else 0.5
        s0 = cv2.resize(src[int(y0 * sscale):int((y0 + 100) * sscale), int(x0 * sscale):int((x0 + 160) * sscale)], (ow, oh), interpolation=cv2.INTER_NEAREST)
        bic = cv2.resize(src, (640 * sc, 360 * sc), interpolation=cv2.INTER_CUBIC)
        tiles = [lab(cv2.resize(REF[KEEP][y0:y0 + 100, x0:x0 + 160], (ow, oh), interpolation=cv2.INTER_NEAREST), "ground truth (pixels x%d)" % sc), lab(s0, "received (pixels)"), lab(cr(bic, sc), "bicubic")]
        for k, t in (("run2", "run2 (current)"), ("basicvsrpp", "BasicVSR++"), ("realbasicvsr", "RealBasicVSR")):
            if saved[var].get(k) is not None: tiles.append(lab(cr(saved[var][k], sc), t))
        rowsimg = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
        w3 = max(r.shape[1] for r in rowsimg); rowsimg = [np.pad(r, ((0, 0), (0, w3 - r.shape[1]), (0, 0))) for r in rowsimg]
        cv2.imwrite(os.path.join(OUT, "%s_%s_players.png" % (clip, var)), np.vstack(rowsimg)); print("   wrote %s_%s_players.png (crop at y=%d x=%d)" % (clip, var, y0, x0), flush=True)
open(os.path.join(OUT, "results_%s.txt" % clip), "w").write("\n".join(rows) + "\n"); print("\nresults written", flush=True)
