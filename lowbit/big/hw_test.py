# Jetson HARDWARE-encoded (nvv4l2h265enc) night-pitch clips -> laptop upscalers. droneshot.mp4 was never in any training set.
# Each coded frame is matched to the best original frame within +-4 (chosen with the bicubic frame, which slightly favours bicubic).
import numpy as np, cv2, torch, spandrel, lpips
R = r".\lowbit"; M = R + r"\models"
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
orig = rd(R + r"\droneshot.mp4"); print("original", len(orig), orig[0].shape)
for kb in (20, 40, 80):
    lr = rd(R + rf"\jetson_tests\hw_night\hw{kb}.mp4"); n = len(lr); al = []
    for i in range(n):
        b = cv2.resize(bic(lr[i]), (720, 1280), interpolation=cv2.INTER_AREA); c0 = int(round(i * 2.5)); cand = [j for j in range(c0 - 4, c0 + 5) if 0 <= j < len(orig)]
        al.append(max(cand, key=lambda j: psnr(orig[j], b)))
    print("hw%d: %d coded frames %s, mean alignment offset %+.1f original frames" % (kb, n, lr[0].shape, np.mean([al[i] - round(i * 2.5) for i in range(n)])))
    for m, fn in METH.items():
        outs = [cv2.resize(fn(lr[i]), (720, 1280), interpolation=cv2.INTER_AREA) for i in range(n)]
        P = [psnr(orig[al[i]], outs[i]) for i in range(n)]; L = []
        for i in range(n):
            with torch.no_grad(): L.append(float(lp(tl(outs[i]), tl(orig[al[i]]))))
        fl = float(np.mean([np.abs(outs[i].astype(np.float32) - outs[i - 1].astype(np.float32)).mean() for i in range(1, n)]) - np.mean([np.abs(orig[al[i]].astype(np.float32) - orig[al[i - 1]].astype(np.float32)).mean() for i in range(1, n)]))
        print("  hw%d %-16s PSNR %.2f dB  LPIPS %.4f  flicker excess %+.2f" % (kb, m, np.mean(P), np.mean(L), fl), flush=True)
