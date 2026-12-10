# Big model (RealESRGAN_x4plus, 16.7M params) vs compact (1.2M) vs fine-tuned compact vs bicubic, on held-out football frames 100-137
# (3 black end frames excluded). VP8 stand-in damage at 30/60 kbps. Also times each stage on this laptop (RTX 5070 Laptop).
import os, time, json, numpy as np, cv2, torch, spandrel
R = r".\lowbit"; M = R + r"\models"; T2 = R + r"\train2"; OUT = R + r"\big"
load = lambda p: spandrel.ModelLoader().load_from_file(p).model.cuda().half().eval()
NETS = {"compact": load(M + r"\realesr-general-x4v3.pth"), "compact fine-tuned": load(M + r"\finetuned_vp8_x4v3.pth"), "big x4plus": load(M + r"\RealESRGAN_x4plus.pth")}
def sr_raw(net, f):
    t = torch.from_numpy(f[:, :, ::-1].copy()).permute(2, 0, 1)[None].cuda().half() / 255
    with torch.no_grad(): y = net(t).clamp(0, 1)
    return (y[0].permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)[:, :, ::-1]
bic = lambda f: cv2.resize(f, (f.shape[1] * 4, f.shape[0] * 4), interpolation=cv2.INTER_CUBIC)
METH = {"bicubic": bic, **{k: (lambda f, n=n: sr_raw(n, f)) for k, n in NETS.items()}}
def psnr(a, b): return 10 * np.log10(255 ** 2 / max(float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)), 1e-9))
def ssim(a, b):
    a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float64); b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float64)
    C1, C2 = 6.5025, 58.5225; k = (11, 11); m1, m2 = cv2.GaussianBlur(a, k, 1.5), cv2.GaussianBlur(b, k, 1.5)
    s1 = cv2.GaussianBlur(a * a, k, 1.5) - m1 ** 2; s2 = cv2.GaussianBlur(b * b, k, 1.5) - m2 ** 2; s12 = cv2.GaussianBlur(a * b, k, 1.5) - m1 * m2
    return float(np.mean(((2 * m1 * m2 + C1) * (2 * s12 + C2)) / ((m1 ** 2 + m2 ** 2 + C1) * (s1 + s2 + C2))))
hr = np.load(T2 + r"\football_hr.npy"); IDX = list(range(100, 138)); res = {}
for kb in (30, 60):
    lr = np.load(T2 + rf"\football_lr_{kb}k.npy")
    for m, fn in METH.items():
        P, S = [], []
        for i in IDX:
            r = cv2.resize(fn(lr[i]), (hr.shape[2], hr.shape[1]), interpolation=cv2.INTER_AREA); P.append(psnr(hr[i], r)); S.append(ssim(hr[i], r))
        res[f"{kb}k {m}"] = (float(np.mean(P)), float(np.mean(S))); print("%2d kbps %-19s PSNR %.2f dB SSIM %.4f" % (kb, m, *res[f"{kb}k {m}"]), flush=True)
# per-frame upscale latency (GPU, fp16, 180x320 input, includes upload + download + uint8 conversion), after warm-up
lr = np.load(T2 + r"\football_lr_60k.npy"); lat = {}
for k, n in NETS.items():
    for _ in range(10): sr_raw(n, lr[100])
    ts = []
    for i in range(100, 138):
        torch.cuda.synchronize(); t0 = time.perf_counter(); sr_raw(n, lr[i]); torch.cuda.synchronize(); ts.append(1000 * (time.perf_counter() - t0))
    lat[k] = (float(np.mean(ts)), float(np.percentile(ts, 95)), float(np.max(ts))); print("upscale %-19s mean %.1f ms  p95 %.1f  max %.1f  -> %.1f fps" % (k, *lat[k], 1000 / lat[k][0]))
# decode latency per frame (VP8 webm -> BGR) on this laptop
cap = cv2.VideoCapture(T2 + r"\football_60k.webm"); ts = []
while True:
    t0 = time.perf_counter(); ok, _ = cap.read()
    if not ok: break
    ts.append(1000 * (time.perf_counter() - t0))
print("VP8 decode (cv2) mean %.2f ms/frame over %d frames" % (np.mean(ts), len(ts)))
json.dump({"quality": res, "upscale_ms": lat, "decode_ms": float(np.mean(ts))}, open(OUT + r"\big_results.json", "w"), indent=1)
# comparison video at 60 kbps, native 4x output (720x1280 each, 2x2 grid): original | bicubic / compact | big
W, H = 720, 1280
def lab(img, t):
    img = img.copy(); cv2.rectangle(img, (0, 0), (W, 36), (0, 0, 0), -1); cv2.putText(img, t, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA); return img
vw = cv2.VideoWriter(OUT + r"\big_vs_compact_60k.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 10, (2 * W, 2 * H))
for i in IDX:
    o = cv2.resize(hr[i], (W, H), interpolation=cv2.INTER_CUBIC)
    vw.write(np.vstack([np.hstack([lab(o, "ORIGINAL (source)"), lab(bic(lr[i]), "60 kbps + bicubic")]),
                        np.hstack([lab(sr_raw(NETS["compact"], lr[i]), "60 kbps + compact (1.2M)"), lab(sr_raw(NETS["big x4plus"], lr[i]), "60 kbps + BIG x4plus (16.7M)")])]))
vw.release(); print("wrote video")
cv2.imwrite(OUT + r"\frame120_big.png", np.vstack([np.hstack([lab(cv2.resize(hr[120], (W, H)), "ORIGINAL"), lab(bic(lr[120]), "bicubic")]), np.hstack([lab(sr_raw(NETS["compact"], lr[120]), "compact"), lab(sr_raw(NETS["big x4plus"], lr[120]), "BIG")])]))
