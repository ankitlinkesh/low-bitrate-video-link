import os, sys, numpy as np, cv2, torch, torch.nn.functional as F
H = sys.argv[1]; sys.path.insert(0, H); import vsr_models as V
D = os.path.join(H, "..", "codec_test", "work", "turf_demo")
d = open(os.path.join(D, "turf_640x360.y4m"), "rb").read(); i = d.index(b"\n") + 1; fs = 640 * 360 * 3 // 2; fr = []
while i < len(d) and len(fr) < 30:
    i = d.index(b"\n", i) + 1; fr.append(cv2.cvtColor(np.frombuffer(d[i:i + fs], np.uint8).reshape(540, 640), cv2.COLOR_YUV2RGB_I420)); i += fs
gt = torch.from_numpy(np.stack(fr)).permute(0, 3, 1, 2).float().cuda() / 255.
psnr = lambda a, b: float(np.mean([10 * np.log10(1 / max(float(torch.mean((a[k] - b[k]) ** 2)), 1e-9)) for k in range(len(a))]))
for label, lr in (("antialiased bicubic (what the models were trained on)", F.interpolate(gt, size=(90, 160), mode="bicubic", antialias=True).clamp(0, 1)),
                  ("area average", F.interpolate(gt, size=(90, 160), mode="area"))):
    bic = F.interpolate(lr, scale_factor=4, mode="bicubic").clamp(0, 1); print(label); print("   bicubic upscale      %.2f dB" % psnr(bic, gt))
    for n in ("basicvsrpp", "realbasicvsr"):
        m = V.load(n, H + "/weights").cuda(); outs = []
        with torch.no_grad():
            for s in range(0, 30, 10): outs.append(m(lr[s:s + 10][None])[0].clamp(0, 1))
        print("   %-20s %.2f dB" % (n, psnr(torch.cat(outs), gt))); del m
