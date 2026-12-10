import numpy as np, torch, torch.nn.functional as F, spandrel
LB = r".\lowbit\models"
nets = {k: spandrel.ModelLoader().load_from_file(LB + "\\" + p).model.cuda().eval() for k, p in (("pre", "realesr-general-x4v3.pth"), ("ft", "finetuned_vp8_x4v3.pth"))}
tt = lambda a: torch.from_numpy(np.ascontiguousarray(a[..., ::-1])).permute(2, 0, 1).float() / 255
ps = lambda a, b: float(10 * torch.log10(1.0 / F.mse_loss(a, b).clamp_min(1e-10)))
for set_name, key, frames in (("football test, frames 100-137 (black end frames excluded)", "football", range(100, 138)), ("football test, ONLY black frames 138-140", "football", range(138, 141))):
    hr = np.load(f"{key}_hr.npy")
    for kb in (30, 60):
        lr = np.load(f"{key}_lr_{kb}k.npy"); bi = []; pre = []; ft = []
        for i in frames:
            x = tt(lr[i])[None].cuda(); y = tt(hr[i])[None].cuda()
            with torch.no_grad():
                pre.append(ps(F.avg_pool2d(nets["pre"](x).clamp(0, 1), 2), y)); ft.append(ps(F.avg_pool2d(nets["ft"](x).clamp(0, 1), 2), y))
                bi.append(ps(F.interpolate(x, scale_factor=2, mode="bicubic", align_corners=False).clamp(0, 1), y))
        d = np.array(ft) - np.array(pre); print("   per-frame diff (ft-pre): min %+.2f median %+.2f max %+.2f" % (d.min(), np.median(d), d.max()), end="  ")
        print("%-46s %2d kbps | PSNR bicubic %.2f  pretrained %.2f  fine-tuned %.2f | fine-tuned minus pretrained: mean %+.2f dB (+-%.2f s.e.), better on %d of %d frames" % (set_name, kb, np.mean(bi), np.mean(pre), np.mean(ft), d.mean(), d.std() / np.sqrt(len(d)), (d > 0).sum(), len(d)))
