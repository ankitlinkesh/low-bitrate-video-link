# Side-by-side comparison videos on the Jetson hardware-encoded turf clip (hw_60, 60 kbps), at the live size: 320x180 in -> 1280x720 out.
# Panels: ground truth | bicubic | stock Real-ESRGAN (pretrained) | run2 (our fine-tune) | BasicVSR++ | RealBasicVSR.   BasicVSR++/RealBasicVSR run in fp16, windows of 4 frames +-1.
# Writes out/compare_overview.mp4 (whole frame) and out/compare_zoom.mp4 (crop around the players, enlarged), plus one still of each.
import os, sys, numpy as np, cv2, torch, spandrel
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import vsr_models as V
LB = os.path.abspath(os.path.join(H, "..")); D = os.path.join(LB, "codec_test", "work", "turf_demo"); OUT = os.path.join(H, "out"); clip = sys.argv[1] if len(sys.argv) > 1 else "hw_60"
d = open(os.path.join(D, "turf_640x360.y4m"), "rb").read(); i = d.index(b"\n") + 1; fs = 640 * 360 * 3 // 2; REF = []
while i < len(d):
    i = d.index(b"\n", i) + 1; REF.append(cv2.cvtColor(np.frombuffer(d[i:i + fs], np.uint8).reshape(540, 640), cv2.COLOR_YUV2BGR_I420)); i += fs
c = cv2.VideoCapture(os.path.join(D, "jetson", clip + ".mp4")); DEC = []
while True:
    ok, f = c.read()
    if not ok: break
    DEC.append(f)
T = min(len(REF), len(DEC)); REF, DEC = REF[:T], DEC[:T]; small = [cv2.resize(f, (320, 180), interpolation=cv2.INTER_AREA) for f in DEC]
X = torch.from_numpy(np.stack([f[..., ::-1] for f in small]).copy()).permute(0, 3, 1, 2).float() / 255.
u8 = lambda y: (y.clamp(0, 1).permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)[..., ::-1]
def per_frame(net):
    o = []
    for k in range(T):
        with torch.no_grad(): o.append(u8(net(X[k][None].cuda().half())[0]))
    return o
def windowed(name, S=4, M=1):
    m = V.load(name, os.path.join(H, "weights")).cuda(); o = []
    for s in range(0, T, S):
        lo = max(0, s - M); hi = min(T, s + S + M)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16): y = m(X[lo:hi][None].cuda())[0].float()
        o += [u8(y[j - lo]) for j in range(s, min(s + S, T))]
    return o
ld = lambda fn: spandrel.ModelLoader().load_from_file(os.path.join(LB, "models", fn)).model.cuda().half().eval()
res = {"ground truth": [cv2.resize(f, (1280, 720), interpolation=cv2.INTER_CUBIC) for f in REF], "bicubic": [cv2.resize(f, (1280, 720), interpolation=cv2.INTER_CUBIC) for f in small]}
res["stock model (Real-ESRGAN)"] = per_frame(ld("realesr-general-x4v3.pth")); print("stock done", flush=True)
res["run2 (our fine-tune)"] = per_frame(ld("finetuned_multiscene_visdrone_x4v3.pth")); print("run2 done", flush=True)
res["BasicVSR++"] = windowed("basicvsrpp"); print("BasicVSR++ done", flush=True)
res["RealBasicVSR"] = windowed("realbasicvsr"); print("RealBasicVSR done", flush=True)
names = list(res)
def lab(img, t): img = img.copy(); cv2.rectangle(img, (0, 0), (img.shape[1], 24), (0, 0, 0), -1); cv2.putText(img, t, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA); return img
X0, Y0, CW, CH = 200, 100, 240, 150          # crop in 640x360 coordinates (around the players); the models' output is 2x that
def overview(k): return np.vstack([np.hstack([lab(cv2.resize(res[n][k], (640, 360), interpolation=cv2.INTER_AREA), n) for n in names[r * 3:r * 3 + 3]]) for r in range(2)])
def zoom(k): return np.vstack([np.hstack([lab(cv2.resize(res[n][k][Y0 * 2:(Y0 + CH) * 2, X0 * 2:(X0 + CW) * 2], (640, 400), interpolation=cv2.INTER_CUBIC), n) for n in names[r * 3:r * 3 + 3]]) for r in range(2)])
for nm, fn, size in (("overview", overview, (1920, 720)), ("zoom", zoom, (1920, 800))):
    w = cv2.VideoWriter(os.path.join(OUT, "compare_%s.mp4" % nm), cv2.VideoWriter_fourcc(*"mp4v"), 10, size)
    for k in range(T): w.write(fn(k))
    w.release(); cv2.imwrite(os.path.join(OUT, "compare_%s_frame50.png" % nm), fn(min(50, T - 1))); print("wrote compare_%s.mp4 (%d frames, 10 fps)" % (nm, T), flush=True)
