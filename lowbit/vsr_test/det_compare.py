# How many players does the Aerial person detector still find in each model's output?  Same clip and settings as make_compare.py (hw_60 or hw_40, 320x180 in -> 1280x720 out).
# Reference = detections on the ground-truth frames (upscaled 2x).  For every method: recall = share of reference detections that are still found (centre within 12 px), extras = detections with no reference match.
# This is a relative check against the detector's own view of the ground truth, NOT a hand-labelled accuracy measure.
import os, sys, numpy as np, cv2, torch, spandrel
from ultralytics import YOLO
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import vsr_models as V
LB = os.path.abspath(os.path.join(H, "..")); D = os.path.join(LB, "codec_test", "work", "turf_demo"); ROOT = os.path.abspath(os.path.join(H, "..", ".."))
clip = sys.argv[1] if len(sys.argv) > 1 else "hw_60"; CONF = float(sys.argv[2]) if len(sys.argv) > 2 else 0.30
d = open(os.path.join(D, "turf_640x360.y4m"), "rb").read(); i = d.index(b"\n") + 1; fs = 640 * 360 * 3 // 2; REF = []
while i < len(d):
    i = d.index(b"\n", i) + 1; REF.append(cv2.cvtColor(np.frombuffer(d[i:i + fs], np.uint8).reshape(540, 640), cv2.COLOR_YUV2BGR_I420)); i += fs
c = cv2.VideoCapture(os.path.join(D, "jetson", clip + ".mp4")); DEC = []
while True:
    ok, f = c.read()
    if not ok: break
    DEC.append(f)
T = min(len(REF), len(DEC)); REF, DEC = REF[:T], DEC[:T]; small = [cv2.resize(f, (320, 180), interpolation=cv2.INTER_AREA) for f in DEC]
X = torch.from_numpy(np.stack([f[..., ::-1] for f in small]).copy()).permute(0, 3, 1, 2).float() / 255.
u8 = lambda y: (y.clamp(0, 1).permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)[..., ::-1]
def per_frame(net):
    o = []
    for k in range(T):
        with torch.no_grad(): o.append(u8(net(X[k][None].cuda().half())[0]))
    return o
def windowed(name, S=4, M=1):
    m = V.load(name, os.path.join(H, "weights")).cuda(); o = []
    for s in range(0, T, S):
        lo = max(0, s - M); hi = min(T, s + S + M)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16): y = m(X[lo:hi][None].cuda())[0].float()
        o += [u8(y[j - lo]) for j in range(s, min(s + S, T))]
    return o
ld = lambda fn: spandrel.ModelLoader().load_from_file(os.path.join(LB, "models", fn)).model.cuda().half().eval()
res = {"ground truth (reference)": [cv2.resize(f, (1280, 720), interpolation=cv2.INTER_CUBIC) for f in REF], "received, bicubic": [cv2.resize(f, (1280, 720), interpolation=cv2.INTER_CUBIC) for f in small]}
res["stock model"] = per_frame(ld("realesr-general-x4v3.pth")); res["run2 (our fine-tune)"] = per_frame(ld("finetuned_multiscene_visdrone_x4v3.pth"))
res["BasicVSR++"] = windowed("basicvsrpp"); res["RealBasicVSR"] = windowed("realbasicvsr"); print("outputs ready", flush=True)
det = YOLO(os.path.join(ROOT, "final_model", "person_26n.pt"))
def centres(frames):
    out = []
    for r in det.predict(frames, imgsz=1280, conf=CONF, verbose=False, half=True, batch=8):
        b = r.boxes.xyxy.cpu().numpy(); out.append(np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], 1) if len(b) else np.zeros((0, 2)))
    return out
D_ = {n: centres(f) for n, f in res.items()}; ref = D_["ground truth (reference)"]; nref = sum(len(r) for r in ref)
print("\nclip %s, %d frames, detector conf %.2f. Reference detections on the ground truth: %d (%.1f per frame)\n" % (clip, T, CONF, nref, nref / T))
print("%-26s %10s %10s %10s" % ("method", "found", "recall", "extras"))
for n, ds in D_.items():
    hit = 0; extra = 0
    for r, q in zip(ref, ds):
        used = set()
        for p in q:
            dist = np.linalg.norm(r - p, axis=1) if len(r) else np.array([])
            j = int(np.argmin(dist)) if len(dist) else -1
            if j >= 0 and dist[j] <= 12 and j not in used: used.add(j); hit += 1
            else: extra += 1
    print("%-26s %10d %9.1f%% %10d" % (n, sum(len(q) for q in ds), 100 * hit / max(nref, 1), extra))
