# Compare: original | bicubic | compact | L1 fine-tuned | perceptual fine-tuned, held-out football frames 100-137, 60 kbps, native 4x. Also LPIPS (lower = closer in appearance) + PSNR + latency.
import os, time, numpy as np, cv2, torch, spandrel, lpips
R = r".\lowbit"; M = R + r"\models"; T2 = R + r"\train2"; OUT = R + r"\big"
load = lambda p: spandrel.ModelLoader().load_from_file(p).model.cuda().half().eval()
N = {"compact": load(M + r"\realesr-general-x4v3.pth"), "L1 fine-tuned": load(M + r"\finetuned_vp8_x4v3.pth"), "perceptual": load(M + r"\finetuned_percep_x4v3.pth")}
def sr(net, f):
    t = torch.from_numpy(f[:, :, ::-1].copy()).permute(2, 0, 1)[None].cuda().half() / 255
    with torch.no_grad(): y = net(t).clamp(0, 1)
    return (y[0].permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)[:, :, ::-1]
bic = lambda f: cv2.resize(f, (f.shape[1] * 4, f.shape[0] * 4), interpolation=cv2.INTER_CUBIC)
M_ = {"bicubic": bic, **{k: (lambda f, n=n: sr(n, f)) for k, n in N.items()}}
lp = lpips.LPIPS(net="vgg", verbose=False).cuda().eval()
tl = lambda a: torch.from_numpy(np.ascontiguousarray(a[..., ::-1])).permute(2, 0, 1)[None].float().cuda() / 127.5 - 1
psnr = lambda a, b: 10 * np.log10(255 ** 2 / max(float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)), 1e-9))
hr = np.load(T2 + r"\football_hr.npy"); IDX = list(range(100, 138))
for kb in (30, 60):
    lr = np.load(T2 + rf"\football_lr_{kb}k.npy")
    for m, fn in M_.items():
        P, L = [], []
        for i in IDX:
            r = cv2.resize(fn(lr[i]), (hr.shape[2], hr.shape[1]), interpolation=cv2.INTER_AREA); P.append(psnr(hr[i], r))
            with torch.no_grad(): L.append(float(lp(tl(r), tl(hr[i]))))
        print("%2d kbps %-14s PSNR %.2f dB  LPIPS %.4f" % (kb, m, np.mean(P), np.mean(L)), flush=True)
lr = np.load(T2 + r"\football_lr_60k.npy"); n = N["perceptual"]
for _ in range(10): sr(n, lr[100])
ts = []
for i in IDX:
    torch.cuda.synchronize(); t0 = time.perf_counter(); sr(n, lr[i]); torch.cuda.synchronize(); ts.append(1000 * (time.perf_counter() - t0))
print("perceptual model upscale: mean %.1f ms p95 %.1f ms" % (np.mean(ts), np.percentile(ts, 95)))
W, H = 720, 1280
def lab(img, t):
    img = img.copy(); cv2.rectangle(img, (0, 0), (W, 36), (0, 0, 0), -1); cv2.putText(img, t, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA); return img
def grid(i):
    o = cv2.resize(hr[i], (W, H), interpolation=cv2.INTER_CUBIC)
    return np.vstack([np.hstack([lab(o, "ORIGINAL"), lab(bic(lr[i]), "60 kbps + bicubic")]),
                      np.hstack([lab(sr(N["L1 fine-tuned"], lr[i]), "L1 fine-tuned"), lab(sr(N["perceptual"], lr[i]), "PERCEPTUAL + GAN")])])
vw = cv2.VideoWriter(OUT + r"\perceptual_60k.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 10, (2 * W, 2 * H))
for i in IDX: vw.write(grid(i))
vw.release(); cv2.imwrite(OUT + r"\frame120_percep.png", grid(120)); print("wrote video + frame")
