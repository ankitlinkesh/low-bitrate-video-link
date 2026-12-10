# 3 panels, each with the YOLO boxes found ON THAT PANEL's pixels:
# original (enlarged 2x to 720x1280) | 58 kbps VP8 + Real-ESRGAN | 58 kbps VP8 + bicubic.  Frame i of the 10 fps recon <-> source frame 3*i.
import collections, cv2, numpy as np
def load(p, mul=1.0, keep=lambda f: True, fmap=lambda f: f):
    d = collections.defaultdict(list)
    for l in open(p):
        if l.startswith("frame"): continue
        f, x1, y1, x2, y2, s = l.strip().split(","); f = int(f)
        if keep(f): d[fmap(f)].append((float(x1)*mul, float(y1)*mul, float(x2)*mul, float(y2)*mul, float(s)))
    return d
ref = load("agentA_yolo/dets_1280.csv", 2.0, lambda f: f % 3 == 0, lambda f: f // 3)
ai = load("combined/dets_recon_ai_60k.csv"); bi = load("combined/dets_recon_bicubic_60k.csv")
W, H = 720, 1280
def read(p):
    c = cv2.VideoCapture(p); out = []
    while True:
        ok, f = c.read()
        if not ok: break
        out.append(f)
    return out
src = read(r"data\videoplayback.mp4"); A = read("agentB_codec/recon_ai_60k.mp4"); B = read("agentB_codec/recon_bicubic_60k.mp4")
def panel(img, dets, title):
    img = img.copy()
    for x1, y1, x2, y2, s in dets: cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 90, 0), 2)
    cv2.rectangle(img, (0, 0), (W, 64), (0, 0, 0), -1)
    cv2.putText(img, title, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, "YOLO boxes found: %d" % len(dets), (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 220, 255), 2, cv2.LINE_AA)
    return img
n = min(len(A), len(B), len(src) // 3)
out = "combined/yolo_on_reconstruction.mp4"; vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 10, (3 * W, H))
for i in range(n):
    o = cv2.resize(src[3 * i], (W, H), interpolation=cv2.INTER_CUBIC)
    vw.write(np.hstack([panel(o, ref.get(i, []), "ORIGINAL (2x) + YOLO"), panel(A[i], ai.get(i, []), "58 kbps + Real-ESRGAN + YOLO"), panel(B[i], bi.get(i, []), "58 kbps + bicubic + YOLO")]))
vw.release(); print("frames", n, "->", out)
