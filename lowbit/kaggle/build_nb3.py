import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)})

md("""
# Low-bitrate video upscaler: fine-tune on many scenes + VisDrone + a full turf match (Kaggle GPU)
Fine-tunes the compact Real-ESRGAN (`realesr-general-x4v3`) so a ~320x180, 30-60 kbps H.265 feed can be rebuilt on the ground station.
**Held out:** the LAST video in the dataset is never trained on, so the final table is an honest "new scene" test.
Needs: GPU on, Internet on, THREE inputs: lowbit-upscaler-videos, visdrone-person (still aerial images -> pan clips) and turf-football-clips. Held out: every video named 98_* or 99_* (night pitch + beach).
""")
code("""
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "spandrel", "lpips"], check=True)
import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU")
print(subprocess.run("ffmpeg -hide_banner -encoders | grep -E 'libx265|libx264'", shell=True, capture_output=True, text=True).stdout)
""")
code("""
import os, glob, urllib.request
os.makedirs("/kaggle/working/models", exist_ok=True)
W0 = "/kaggle/working/models/realesr-general-x4v3.pth"
if not os.path.exists(W0):
    urllib.request.urlretrieve("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth", W0)
print(os.path.getsize(W0))
VIDS = sorted(p for e in ("mp4","mkv","webm","mov","avi") for p in glob.glob(f"/kaggle/input/**/*.{e}", recursive=True))
print(len(VIDS), "videos"); [print(" ", v) for v in VIDS]
assert len(VIDS) >= 2, "need at least 2 videos (the last one is held out)"
""")
code("""
# ---- data: HR frames (short side 360, 10 fps) + x265-damaged LR frames (half size) at several bitrates ----
import numpy as np, json
BR = (30, 45, 60, 90); MAXF = 1200; FPS = 10
def probe(p):
    o = subprocess.run(["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=width,height","-of","json",p], capture_output=True, text=True).stdout
    s = json.loads(o)["streams"][0]; return s["width"], s["height"]
def read_raw(cmd, w, h):
    pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL); fr = []; n = w*h*3
    while True:
        b = pr.stdout.read(n)
        if len(b) < n: break
        fr.append(np.frombuffer(b, np.uint8).reshape(h, w, 3).copy())
    pr.wait(); return fr
def prep(path, tag):
    w, h = probe(path); s = 360 / min(w, h); W_, H_ = int(round(w*s/4))*4, int(round(h*s/4))*4   # multiples of 4 -> LR is exactly half
    hr = read_raw(["ffmpeg","-v","error","-i",path,"-vf",f"fps={FPS},scale={W_}:{H_}:flags=lanczos","-frames:v",str(MAXF),"-f","rawvideo","-pix_fmt","rgb24","-"], W_, H_)
    if len(hr) < 60: return None
    return encode_clip(hr, tag)
def encode_clip(hr, tag):
    H_, W_ = hr[0].shape[:2]
    raw = f"/tmp/{tag}_hr.rgb"; np.stack(hr).tofile(raw); out = {}
    for kb in BR:
        mp4 = f"/tmp/{tag}_{kb}.mp4"
        subprocess.run(["ffmpeg","-y","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W_}x{H_}","-r",str(FPS),"-i",raw,
            "-vf",f"scale={W_//2}:{H_//2}:flags=area","-c:v","libx265","-preset","medium","-b:v",f"{kb}k","-maxrate",f"{kb}k","-bufsize",f"{2*kb}k",
            "-x265-params",f"keyint={4*FPS}:bframes=0:log-level=error","-pix_fmt","yuv420p",mp4], check=True)
        out[kb] = np.stack(read_raw(["ffmpeg","-v","error","-i",mp4,"-f","rawvideo","-pix_fmt","rgb24","-"], W_//2, H_//2))
    n = min([len(hr)] + [len(out[k]) for k in BR]); out = {k: out[k][:n] for k in BR}; out["hr"] = np.stack(hr[:n])
    os.remove(raw); return out
DATA = []
for i, v in enumerate(VIDS):
    try: d = prep(v, f"v{i}")
    except Exception as e: print("skip", v, e); continue
    if d is None: print("too short", v); continue
    DATA.append((os.path.basename(v), d)); print("ok", os.path.basename(v), d["hr"].shape, "->", d[60].shape, flush=True)
HELD = [(n, d) for n, d in DATA if n.startswith(("98_", "99_"))]; VID_DATA = [(n, d) for n, d in DATA if not n.startswith(("98_", "99_"))]
TURF = [(n, d) for n, d in VID_DATA if n.startswith("turf_")]; OLD = [(n, d) for n, d in VID_DATA if not n.startswith("turf_")]
assert len(HELD) >= 1 and len(TURF) >= 1, (len(HELD), len(TURF))
# ---- VisDrone: still aerial images -> 60-frame pseudo-clips with a slow camera pan (so x265 gets real motion), then the same x265 damage ----
import cv2, random
IMGS = sorted(p for e in ("jpg","jpeg","png") for p in glob.glob(f"/kaggle/input/**/visdrone_person/**/*.{e}", recursive=True))
print(len(IMGS), "VisDrone images found"); random.Random(0).shuffle(IMGS); NCLIP = 80; VIS = []
for p in IMGS:
    if len(VIS) >= NCLIP: break
    im = cv2.imread(p)
    if im is None or im.shape[0] < 500 or im.shape[1] < 800: continue
    h0, w0 = im.shape[:2]; big = cv2.resize(im, (int(round(w0 * 432 / h0)), 432), interpolation=cv2.INTER_AREA)[:, :, ::-1]
    if big.shape[1] < 768: continue
    rr = random.Random(len(VIS)); WX, WY = big.shape[1] - 640, 432 - 360      # free room to pan inside the 1.2x-zoomed frame
    xa, ya = rr.uniform(0, WX), rr.uniform(0, WY); xb = float(np.clip(xa + rr.choice([-1, 1]) * min(WX, 160), 0, WX)); yb = float(np.clip(ya + rr.choice([-1, 1]) * WY * 0.8, 0, WY))
    fr = [cv2.warpAffine(big, np.float32([[1, 0, -(xa + (xb - xa) * t / 59.0)], [0, 1, -(ya + (yb - ya) * t / 59.0)]]), (640, 360), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for t in range(60)]
    d = encode_clip(fr, f"vd{len(VIS)}"); VIS.append((os.path.basename(p), d))
print("VisDrone pseudo-clips:", len(VIS), "x 60 frames")
TRAIN = OLD + VIS + TURF
GROUP = [0] * len(OLD) + [1] * len(VIS) + [2] * len(TURF)   # 0 = old real videos, 1 = VisDrone clips, 2 = turf match clips
print("old videos:", [n for n, _ in OLD], "| VisDrone clips:", len(VIS), "| turf clips:", len(TURF), "| HELD-OUT:", [n for n, _ in HELD])
""")
code("""
# ---- training: L1 (+ small LPIPS) on downscale2x(model(LR)) vs HR, starting from the pretrained weights ----
import time, torch.nn.functional as F, spandrel, lpips
dev = "cuda"; STEPS = 12000; P, B = 64, 16; WL1, WP = 1.0, 0.1
rng = np.random.RandomState(0); torch.manual_seed(0)
net = spandrel.ModelLoader().load_from_file(W0).model.to(dev).train()
lp = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval()
for p in lp.parameters(): p.requires_grad_(False)
opt = torch.optim.Adam(net.parameters(), lr=1e-4, betas=(0.9, 0.99)); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=1e-5)
scaler = torch.amp.GradScaler()
tt = lambda a: torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float() / 255
sizes = np.array([len(d["hr"]) for _, d in TRAIN], float); G = np.array(GROUP); pv = np.zeros(len(TRAIN)); GW = {0: 0.3, 1: 0.3, 2: 0.4}
for g in (0, 1, 2):
    m = G == g
    if m.any(): pv[m] = GW[g] * sizes[m] / sizes[m].sum()
pv = pv / pv.sum(); print("sampling weight per group:", {g: round(float(pv[G == g].sum()), 3) for g in (0, 1, 2)})
def sample():
    d = TRAIN[rng.choice(len(TRAIN), p=pv)][1]; i = rng.randint(len(d["hr"])); kb = BR[rng.randint(len(BR))]
    lr, hr = d[kb][i], d["hr"][i]; h, w = lr.shape[:2]; best = None
    for _ in range(6):
        y, x = rng.randint(0, h-P+1), rng.randint(0, w-P+1); s = hr[2*y:2*y+2*P, 2*x:2*x+2*P].std()
        if best is None or s > best[0]: best = (s, y, x)
    _, y, x = best; a, b = lr[y:y+P, x:x+P], hr[2*y:2*y+2*P, 2*x:2*x+2*P]
    if rng.rand() < .5: a, b = a[:, ::-1], b[:, ::-1]
    if rng.rand() < .5: a, b = a[::-1], b[::-1]
    k = rng.randint(4); return tt(np.rot90(a, k)), tt(np.rot90(b, k))
psnr = lambda a, b: float(10*torch.log10(1.0/F.mse_loss(a, b).clamp_min(1e-10)))
@torch.no_grad()
def evaluate(model, kb, d, step=4, up="net"):
    P_, L_ = [], []
    for i in range(0, len(d["hr"]), step):
        x = tt(d[kb][i])[None].to(dev); y = tt(d["hr"][i])[None].to(dev)
        if up == "bicubic": o = F.interpolate(x, scale_factor=2, mode="bicubic", align_corners=False).clamp(0, 1)
        else:
            with torch.autocast("cuda", dtype=torch.float16): o = F.avg_pool2d(model(x).float().clamp(0, 1), 2)
        P_.append(psnr(o, y)); L_.append(float(lp(o*2-1, y*2-1)))
    return float(np.mean(P_)), float(np.mean(L_))
net.eval(); BASE = {hn: {kb: {"bicubic": evaluate(None, kb, hd, up="bicubic"), "pretrained": evaluate(net, kb, hd)} for kb in (30, 60)} for hn, hd in HELD}; net.train()
for hn in BASE: print("HELD-OUT", hn, "(PSNR dB, LPIPS) before training:", BASE[hn], flush=True)
t0 = time.time()
for step in range(1, STEPS+1):
    xs, ys = zip(*[sample() for _ in range(B)]); x, y = torch.stack(xs).to(dev), torch.stack(ys).to(dev)
    with torch.autocast("cuda", dtype=torch.float16): o = net(x)
    o = F.avg_pool2d(o.float(), 2); l1 = F.l1_loss(o, y); lv = lp(o.clamp(0, 1)*2-1, y*2-1).mean(); loss = WL1*l1 + WP*lv
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
    if step % 200 == 0: print("step %5d L1 %.4f LPIPS %.4f  %.1f steps/s" % (step, l1.item(), lv.item(), step/(time.time()-t0)), flush=True)
    if step % 2000 == 0:
        net.eval()
        for hn, hd in HELD: print("  held-out %-28s step %5d (PSNR, LPIPS) 30k:" % (hn, step), evaluate(net, 30, hd), "60k:", evaluate(net, 60, hd), flush=True)
        net.train()
torch.save({"params": net.state_dict()}, "/kaggle/working/finetuned_turf_x4v3.pth"); print("saved")
""")
code("""
# ---- final honest test on the held-out videos (never trained on) ----
import cv2
net.eval(); rows = []
for hn, hd in HELD:
    for kb in (30, 60):
        for name, r in (("bicubic", BASE[hn][kb]["bicubic"]), ("pretrained", BASE[hn][kb]["pretrained"]), ("fine-tuned (this run)", evaluate(net, kb, hd))):
            rows.append((hn, kb, name, r[0], r[1])); print("%-28s %2d kbps %-22s PSNR %.2f dB  LPIPS %.4f" % (hn, kb, name, r[0], r[1]))
    i = len(hd["hr"]) // 2; x = tt(hd[60][i])[None].to(dev)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16): o = net(x).float().clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
    bi = cv2.resize(hd[60][i], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC); hr4 = cv2.resize(hd["hr"][i], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    cv2.imwrite("/kaggle/working/heldout_frame_%s.png" % hn.split(".")[0], cv2.cvtColor(np.vstack([np.hstack([hr4, bi]), np.hstack([(o*255).astype(np.uint8), np.zeros_like(bi)])]), cv2.COLOR_RGB2BGR))
json.dump(rows, open("/kaggle/working/heldout_results.json", "w")); print("wrote heldout_results.json + one comparison frame per held-out video (original | bicubic / fine-tuned)")
""")
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(os.path.join(HERE, "lowbit_upscaler_turf_kaggle.ipynb"), "w"), indent=1); print("ok", len(cells))
