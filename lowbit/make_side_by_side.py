# Side-by-side: original | x265 ~41 kbps + Real-ESRGAN | x265 ~76 kbps + Real-ESRGAN  (no detector involved).
# The two coded clips were encoded on the Jetson (360x640, 10 fps) and decoded + upscaled here on the laptop.
import os, cv2, numpy as np, torch, spandrel
HERE = os.path.dirname(os.path.abspath(__file__)); W, H = 720, 1280
net_d = spandrel.ModelLoader().load_from_file(os.path.join(HERE, "models", "realesr-general-x4v3.pth"))
net = net_d.model.cuda().half().eval()

def read_all(p):
    c = cv2.VideoCapture(p); out = []
    while True:
        ok, f = c.read()
        if not ok: break
        out.append(f)
    return out

def sr(f):
    t = torch.from_numpy(f[:, :, ::-1].copy()).permute(2, 0, 1)[None].cuda().half() / 255
    with torch.no_grad(): y = net(t).clamp(0, 1)
    y = (y[0].permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)[:, :, ::-1]
    return cv2.resize(y, (W, H), interpolation=cv2.INTER_AREA)

def label(img, text):
    cv2.rectangle(img, (0, 0), (W, 44), (0, 0, 0), -1)
    cv2.putText(img, text, (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return img

orig = read_all(os.path.join(HERE, "droneshot.mp4"))
a = read_all(os.path.join(HERE, "ladder", "r360x640_f10_b40.mp4"))
b = read_all(os.path.join(HERE, "ladder", "r360x640_f10_b80.mp4"))
n = min(len(a), len(b)); print("frames", n)
out_path = os.path.join(HERE, "reconstruction_side_by_side.mp4")
vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (3 * W, H))
for i in range(n):
    o = orig[min(len(orig) - 1, int(round(i * 2.5)))].copy()
    row = [label(o, "ORIGINAL (720p, raw)"), label(sr(a[i]), "x265 41 kbps + Real-ESRGAN"), label(sr(b[i]), "x265 76 kbps + Real-ESRGAN")]
    vw.write(np.hstack(row))
vw.release(); print("wrote", out_path, os.path.getsize(out_path) // 1024, "KB")
