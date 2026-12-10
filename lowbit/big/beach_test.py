# Unseen-scene test on the beach clip: real x265 files (encoded on the Jetson, 320x180, 10 fps, ~30/~58 kbps), none of it used in training.
# Alignment: best-matching original frame within +-3 (chosen with the bicubic frame, which slightly favours bicubic).
import os, numpy as np, cv2, torch, spandrel, lpips
R = r".\lowbit"; M = R + r"\models"; OUT = R + r"\big"; W, H = 640, 360
load = lambda p: spandrel.ModelLoader().load_from_file(p).model.cuda().half().eval()
N = {"compact": load(M + r"\realesr-general-x4v3.pth"), "L1 fine-tuned": load(M + r"\finetuned_vp8_x4v3.pth"), "perceptual": load(M + r"\finetuned_percep_x4v3.pth")}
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
orig = rd(R + r"\beach.mp4"); print("orig frames", len(orig), orig[0].shape)
sel = {}; OUTS = {}
for kb, f in ((30, "b30"), (60, "b60")):
    cod = rd(R + rf"\beach\{f}.mp4"); n = len(cod)
    al = []
    for i in range(n):
        bi = cv2.resize(cod[i], (W, H), interpolation=cv2.INTER_CUBIC); c0 = int(round(i * 29.97 / 10))
        cand = [j for j in range(c0 - 3, c0 + 4) if 0 <= j < len(orig)]; al.append(max(cand, key=lambda j: psnr(orig[j], bi)))
    sel[kb] = (cod, al); print(kb, "kbps coded frames", n, cod[0].shape)
    for m, fn in METH.items():
        P, L, outs = [], [], []
        for i in range(n):
            r = cv2.resize(fn(cod[i]), (W, H), interpolation=cv2.INTER_AREA); outs.append(r); o = orig[al[i]]; P.append(psnr(o, r))
            with torch.no_grad(): L.append(float(lp(tl(r), tl(o))))
        # flicker proxy: mean |frame-to-frame change| of the output minus that of the aligned originals (0 = same temporal behaviour; large = shimmer)
        fl = np.mean([np.abs(outs[i].astype(np.float32) - outs[i - 1].astype(np.float32)).mean() for i in range(1, n)]) - np.mean([np.abs(orig[al[i]].astype(np.float32) - orig[al[i - 1]].astype(np.float32)).mean() for i in range(1, n)])
        OUTS[(kb, m)] = outs; print("%2d kbps %-14s PSNR %.2f dB  LPIPS %.4f  flicker excess %+.2f" % (kb, m, np.mean(P), np.mean(L), fl), flush=True)
cod, al = sel[60]; WW, HH = 1280, 720
def lab(img, t):
    img = cv2.resize(img, (WW, HH), interpolation=cv2.INTER_CUBIC) if img.shape[1] != WW else img.copy(); cv2.rectangle(img, (0, 0), (WW, 40), (0, 0, 0), -1)
    cv2.putText(img, t, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA); return img
vw = cv2.VideoWriter(OUT + r"\beach_perceptual_60k.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 10, (2 * WW, 2 * HH))
def g(i):
    return np.vstack([np.hstack([lab(orig[al[i]], "ORIGINAL"), lab(bic(cod[i]), "58 kbps x265 + bicubic")]), np.hstack([lab(sr(N["L1 fine-tuned"], cod[i]), "L1 fine-tuned"), lab(sr(N["perceptual"], cod[i]), "PERCEPTUAL + GAN")])])
for i in range(len(cod)): vw.write(g(i))
vw.release(); mid = len(cod) // 2; cv2.imwrite(OUT + r"\beach_frame_percep.png", g(mid)); print("wrote video + frame", mid)
