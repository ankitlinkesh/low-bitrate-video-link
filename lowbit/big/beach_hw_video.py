# Same comparison on a DIFFERENT clip: the beach flight (never in the Kaggle training data), encoded by the Jetson's HARDWARE H.265 encoder (320x180, 10 fps, ~58 kbps).
# The hardware clip is time-shifted vs the source, so each coded frame is matched to the best original frame within +-8 (matched with the bicubic frame).
import numpy as np, cv2, torch, spandrel, lpips
R = r".\lowbit"; M = R + r"\models"
load = lambda p: spandrel.ModelLoader().load_from_file(p).model.cuda().half().eval()
net_p, net_r = load(M + r"\realesr-general-x4v3.pth"), load(M + r"\finetuned_multiscene_visdrone_x4v3.pth")
def sr(net, f):
    t = torch.from_numpy(f[:, :, ::-1].copy()).permute(2, 0, 1)[None].cuda().half() / 255
    with torch.no_grad(): y = net(t).clamp(0, 1)
    return (y[0].permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)[:, :, ::-1]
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
orig = rd(R + r"\beach.mp4"); lr = rd(R + r"\beach_hw\hw60.mp4"); print("orig", len(orig), orig[0].shape, "coded", len(lr), lr[0].shape)
W, H = 1280, 720
def lab(img, t):
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA if img.shape[1] > W else cv2.INTER_CUBIC).copy(); cv2.rectangle(img, (0, 0), (W, 40), (0, 0, 0), -1)
    cv2.putText(img, t, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA); return img
out = R + r"\jetson_tests\beach_hw60_reconstruction.mp4"; vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 10, (2 * W, 2 * H))
S = {"bicubic": [], "pretrained": [], "run2": []}; L = {"bicubic": [], "pretrained": [], "run2": []}
for i in range(len(lr)):
    b = cv2.resize(lr[i], (640, 360), interpolation=cv2.INTER_CUBIC); c0 = int(round(i * 29.97 / 10)); cand = [j for j in range(c0 - 8, c0 + 9) if 0 <= j < len(orig)]
    o = orig[max(cand, key=lambda j: psnr(orig[j], b))]
    outs = {"bicubic": cv2.resize(lr[i], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC), "pretrained": sr(net_p, lr[i]), "run2": sr(net_r, lr[i])}
    for k, v in outs.items():
        r = cv2.resize(v, (640, 360), interpolation=cv2.INTER_AREA); S[k].append(psnr(o, r))
        with torch.no_grad(): L[k].append(float(lp(tl(r), tl(o))))
    vw.write(np.vstack([np.hstack([lab(o, "ORIGINAL (beach, never trained on)"), lab(outs["bicubic"], "Jetson HW H.265 ~58 kbps + bicubic")]), np.hstack([lab(outs["pretrained"], "pretrained upscaler"), lab(outs["run2"], "RUN 2 upscaler")])]))
vw.release()
for k in S: print("%-11s PSNR %.2f dB  LPIPS %.4f  (%d frames)" % (k, np.mean(S[k]), np.mean(L[k]), len(S[k])))
print("wrote", out)
