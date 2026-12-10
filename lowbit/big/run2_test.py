# Run-2 model (videos + VisDrone, trained on Kaggle) vs pretrained vs bicubic.
# UNSEEN: droneshot.mp4 (never in any training set), real x265 files encoded on the Jetson (360x640, 10 fps).
# SEEN (for reference only): football clip frames 100-137 -- the whole football clip WAS in the Kaggle training data.
import os, time, numpy as np, cv2, torch, spandrel, lpips
R = r".\lowbit"; M = R + r"\models"; OUT = R + r"\big"
load = lambda p: spandrel.ModelLoader().load_from_file(p).model.cuda().half().eval()
N = {"pretrained": load(M + r"\realesr-general-x4v3.pth"), "run2 (VisDrone)": load(M + r"\finetuned_multiscene_visdrone_x4v3.pth")}
def sr(net, f):
    t = torch.from_numpy(f[:, :, ::-1].copy()).permute(2, 0, 1)[None].cuda().half() / 255
    with torch.no_grad(): y = net(t).clamp(0, 1)
    return (y[0].permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)[:, :, ::-1]
bic = lambda f: cv2.resize(f, (f.shape[1] * 4, f.shape[0] * 4), interpolation=cv2.INTER_CUBIC)
METH = {"bicubic": bic, **{k: (lambda f, n=n: sr(n, f)) for k, n in N.items()}}
def rd(p):
    c = cv2.VideoCapture(p); o = []
    while True:
        ok, f = c.read()
        if not ok: break
        o.append(f)
    return o
psnr = lambda a, b: 10 * np.log10(255 ** 2 / max(float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)), 1e-9))
lp = lpips.LPIPS(net="vgg", verbose=False).cuda().eval()
tl = lambda a: torch.from_numpy(np.ascontiguousarray(a[..., ::-1])).permute(2, 0, 1)[None].float().cuda() / 127.5 - 1
def flick(outs, refs): return float(np.mean([np.abs(outs[i].astype(np.float32) - outs[i-1].astype(np.float32)).mean() for i in range(1, len(outs))]) - np.mean([np.abs(refs[i].astype(np.float32) - refs[i-1].astype(np.float32)).mean() for i in range(1, len(refs))]))
def evaluate(label, refs, lrs):
    n = len(lrs)
    for m, fn in METH.items():
        outs = [cv2.resize(fn(lrs[i]), (refs[0].shape[1], refs[0].shape[0]), interpolation=cv2.INTER_AREA) for i in range(n)]
        P = [psnr(refs[i], outs[i]) for i in range(n)]; L = []
        for i in range(n):
            with torch.no_grad(): L.append(float(lp(tl(outs[i]), tl(refs[i]))))
        print("%-34s %-16s PSNR %.2f dB  LPIPS %.4f  flicker excess %+.2f  (%d frames)" % (label, m, np.mean(P), np.mean(L), flick(outs, refs), n), flush=True)
orig = rd(R + r"\droneshot.mp4"); print("droneshot original frames", len(orig), orig[0].shape)
for b, kb in (("b20", "~21 kbps"), ("b40", "~41 kbps"), ("b80", "~76 kbps")):
    lr = rd(R + rf"\ladder\r360x640_f10_{b}.mp4"); refs = [orig[min(len(orig) - 1, int(round(i * 2.5)))] for i in range(len(lr))]
    evaluate(f"UNSEEN droneshot {kb} (Jetson x265)", refs, lr)
T2 = R + r"\train2"; hr = np.load(T2 + r"\football_hr.npy"); IDX = list(range(100, 138))
for kb in (30, 60):
    lr = np.load(T2 + rf"\football_lr_{kb}k.npy"); evaluate(f"SEEN football {kb} kbps (VP8)", [hr[i] for i in IDX], [lr[i] for i in IDX])
# latency for run2 model, 360x640 input (droneshot size) and 180x320 (football size)
for name, f in (("360x640", rd(R + r"\ladder\r360x640_f10_b40.mp4")[0]), ("180x320", np.load(T2 + r"\football_lr_60k.npy")[100])):
    for _ in range(10): sr(N["run2 (VisDrone)"], f)
    ts = []
    for _ in range(30):
        torch.cuda.synchronize(); t0 = time.perf_counter(); sr(N["run2 (VisDrone)"], f); torch.cuda.synchronize(); ts.append(1000 * (time.perf_counter() - t0))
    print("run2 upscale latency, input %s: mean %.1f ms  p95 %.1f ms" % (name, np.mean(ts), np.percentile(ts, 95)))
# comparison video + frame on droneshot ~41 kbps, native 4x -> shown at 720x1280 per panel
lr = rd(R + r"\ladder\r360x640_f10_b40.mp4"); W, H = 720, 1280
def lab(img, t):
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA).copy(); cv2.rectangle(img, (0, 0), (W, 40), (0, 0, 0), -1); cv2.putText(img, t, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA); return img
def grid(i):
    return np.vstack([np.hstack([lab(orig[min(len(orig) - 1, int(round(i * 2.5)))], "ORIGINAL"), lab(bic(lr[i]), "41 kbps + bicubic")]), np.hstack([lab(sr(N["pretrained"], lr[i]), "pretrained"), lab(sr(N["run2 (VisDrone)"], lr[i]), "RUN 2 (VisDrone)")])])
vw = cv2.VideoWriter(OUT + r"\run2_droneshot_41k.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 10, (2 * W, 2 * H))
for i in range(len(lr)): vw.write(grid(i))
vw.release(); cv2.imwrite(OUT + r"\run2_droneshot_frame.png", grid(len(lr) // 2)); print("wrote video + frame")
