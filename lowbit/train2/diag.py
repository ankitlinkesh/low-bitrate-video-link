import numpy as np, torch, torch.nn.functional as F, spandrel, cv2
BASE = r".\lowbit\models\realesr-general-x4v3.pth"; FT = r".\lowbit\models\finetuned_vp8_x4v3.pth"
hr = np.load("aerial_hr.npy"); lr = np.load("aerial_lr_30k.npy")
tt = lambda a: torch.from_numpy(np.ascontiguousarray(a[..., ::-1])).permute(2, 0, 1).float() / 255
def ps(a, b): return float(10 * torch.log10(1.0 / F.mse_loss(a, b).clamp_min(1e-10)))
for label, path in (("pretrained", BASE), ("fine-tuned", FT)):
    n32 = spandrel.ModelLoader().load_from_file(path).model.cuda().eval()
    n16 = spandrel.ModelLoader().load_from_file(path).model.cuda().half().eval()
    for frames_name, frames in (("every 8th (training-val frames)", range(500, 590, 8)), ("every 4th (eval frames)", range(500, 590, 4))):
        r = {"fp32": [], "bf16 autocast": [], "fp16 half": [], "fp16 half, uint8-rounded": []}
        for i in frames:
            x = tt(lr[i])[None].cuda(); y = tt(hr[i])[None].cuda()
            with torch.no_grad():
                o32 = n32(x).clamp(0, 1)
                with torch.autocast("cuda", dtype=torch.bfloat16): ob = n32(x).float().clamp(0, 1)
                o16 = n16(x.half()).float().clamp(0, 1)
            r["fp32"].append(ps(F.avg_pool2d(o32, 2), y)); r["bf16 autocast"].append(ps(F.avg_pool2d(ob, 2), y)); r["fp16 half"].append(ps(F.avg_pool2d(o16, 2), y))
            q = (o16 * 255).round() / 255; r["fp16 half, uint8-rounded"].append(ps(F.avg_pool2d(q, 2), y))
        print("%-11s %-34s %s" % (label, frames_name, "  ".join("%s %.2f" % (k, np.mean(v)) for k, v in r.items())))
