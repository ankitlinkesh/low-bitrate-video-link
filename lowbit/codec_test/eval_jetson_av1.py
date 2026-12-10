import os, numpy as np, cv2, torch, lpips, json
H = os.path.dirname(os.path.abspath(__file__)); W = os.path.join(H, "work"); REF = np.load(os.path.join(W, "night_360x640_ref.npy"))
psnr = lambda a, b: 10 * np.log10(255 ** 2 / max(float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)), 1e-9))
lp = lpips.LPIPS(net="vgg", verbose=False).cuda().eval(); tl = lambda a: torch.from_numpy(np.ascontiguousarray(a[..., ::-1])).permute(2, 0, 1)[None].float().cuda() / 127.5 - 1
def dec(p):
    c = cv2.VideoCapture(p); o = []
    while True:
        ok, f = c.read()
        if not ok: break
        o.append(f)
    return o
for p in (12, 10, 8):
    for kb in (20, 40, 80):
        f = os.path.join(W, "jetson_av1", "av1_p%d_%d.ivf" % (p, kb)); d = dec(f); n = min(len(d), len(REF)); size = os.path.getsize(f)
        P = [psnr(REF[i], d[i]) for i in range(n)]; L = [float(lp(tl(d[i]), tl(REF[i]))) for i in range(n)]
        print("Jetson SVT-AV1 preset %2d target %2d -> %5.1f kbps | PSNR %.2f dB | LPIPS %.4f | %d frames" % (p, kb, size * 8 / 10000.0, np.mean(P), np.mean(L), n), flush=True)
