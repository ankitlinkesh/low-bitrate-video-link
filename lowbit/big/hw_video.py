# 2x2 comparison on the Jetson HARDWARE-encoded night clip (40 kbps): original | bicubic / pretrained | run2. Each panel 720x1280.
import numpy as np, cv2, torch, spandrel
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
orig = rd(R + r"\droneshot.mp4"); lr = rd(R + r"\jetson_tests\hw_night\hw40.mp4"); W, H = 720, 1280
def lab(img, t):
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA).copy(); cv2.rectangle(img, (0, 0), (W, 40), (0, 0, 0), -1)
    cv2.putText(img, t, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA); return img
out = R + r"\jetson_tests\hw40_night_reconstruction.mp4"; vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 10, (2 * W, 2 * H))
for i in range(len(lr)):
    b = cv2.resize(lr[i], (W, H), interpolation=cv2.INTER_CUBIC); c0 = int(round(i * 2.5)); cand = [j for j in range(c0 - 4, c0 + 5) if 0 <= j < len(orig)]
    o = orig[max(cand, key=lambda j: psnr(orig[j], b))]
    bi = cv2.resize(lr[i], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    vw.write(np.vstack([np.hstack([lab(o, "ORIGINAL (night pitch)"), lab(bi, "Jetson HW H.265 40 kbps + bicubic")]), np.hstack([lab(sr(net_p, lr[i]), "pretrained upscaler"), lab(sr(net_r, lr[i]), "RUN 2 upscaler")])]))
vw.release(); print("wrote", out)
