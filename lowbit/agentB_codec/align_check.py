# Diagnostic only: is the +-4 source-frame alignment window too small? Re-align with +-12 and compare quality numbers.
import os, numpy as np, cv2, torch, spandrel
OUT = os.path.dirname(os.path.abspath(__file__)); SRC = r"data\videoplayback.mp4"
MODEL = r".\lowbit\models\realesr-general-x4v3.pth"
def read_all(p):
    c = cv2.VideoCapture(p); o = []
    while True:
        ok, f = c.read()
        if not ok: break
        o.append(f)
    return o
def psnr(a, b): return 10 * np.log10(255 ** 2 / max(float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)), 1e-9))
def ssim(a, b):
    a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float64); b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float64)
    C1, C2 = 6.5025, 58.5225; k = (11, 11)
    m1, m2 = cv2.GaussianBlur(a, k, 1.5), cv2.GaussianBlur(b, k, 1.5)
    s1 = cv2.GaussianBlur(a*a, k, 1.5)-m1**2; s2 = cv2.GaussianBlur(b*b, k, 1.5)-m2**2; s12 = cv2.GaussianBlur(a*b, k, 1.5)-m1*m2
    return float(np.mean(((2*m1*m2+C1)*(2*s12+C2))/((m1**2+m2**2+C1)*(s1+s2+C2))))
src = read_all(SRC); d30 = read_all(os.path.join(OUT, "vp8_30k.webm")); d60 = read_all(os.path.join(OUT, "vp8_60k.webm")); n = len(d60)
net = spandrel.ModelLoader().load_from_file(MODEL).model.cuda().half().eval()
def sr(f):
    t = torch.from_numpy(f[:, :, ::-1].copy()).permute(2, 0, 1)[None].cuda().half() / 255
    with torch.no_grad(): y = net(t).clamp(0, 1)
    return (y[0].permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)[:, :, ::-1]
down = lambda f: cv2.resize(f, (360, 640), interpolation=cv2.INTER_AREA)
up4 = lambda f: cv2.resize(f, (720, 1280), interpolation=cv2.INTER_CUBIC)
for W in (4, 12):
    offs = []; M = {k: ([], []) for k in ("ai30", "ai60", "bi30", "bi60")}
    for i in range(n):
        c0 = 3 * i; bi60 = down(up4(d60[i])); cand = [j for j in range(c0 - W, c0 + W + 1) if 0 <= j < len(src)]
        j = max(cand, key=lambda j: psnr(src[j], bi60)); offs.append(j - c0); o = src[j]
        ims = {"ai30": down(sr(d30[i])), "ai60": down(sr(d60[i])), "bi30": down(up4(d30[i])), "bi60": bi60}
        for k, im in ims.items(): M[k][0].append(psnr(o, im)); M[k][1].append(ssim(o, im))
    offs = np.array(offs)
    print("window +-%d: offset mean %.1f, |offset| mean %.1f, frames at window edge %d/%d, offsets 10/50/90 pct %s" % (W, offs.mean(), np.abs(offs).mean(), int((np.abs(offs) == W).sum()), n, np.percentile(offs, [10, 50, 90]).tolist()))
    for k in M: print("   %-5s PSNR %.2f dB  SSIM %.3f" % (k, np.mean(M[k][0]), np.mean(M[k][1])))
# 1:1 crop of players for the aligned (+-12) mid frame
i = n // 2; c0 = 3 * i; bi60 = down(up4(d60[i])); j = max(range(max(0, c0 - 12), min(len(src), c0 + 13)), key=lambda j: psnr(src[j], bi60))
o = cv2.resize(src[j], (720, 1280), interpolation=cv2.INTER_CUBIC); a60 = sr(d60[i]); b60 = up4(d60[i]); a30 = sr(d30[i])
box = (slice(480, 920), slice(100, 520))
strip = np.hstack([x[box] for x in (o, b60, a60, a30)]); cv2.imwrite(os.path.join(OUT, "players_crop_1to1.png"), strip); print("crop", strip.shape, "aligned source frame", j, "(coded frame", i, ")")
