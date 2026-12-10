# Of the detections the YOLO finds on the ORIGINAL videoplayback.mp4 (imgsz 1280, conf 0.30), how many are still found on each reconstruction?
# Reference = detections on the original (NOT ground truth). Recon frame i <-> source frame 3*i; original boxes scaled 2x to 720x1280.
import collections, numpy as np
def load(p, mul=1.0, fmap=lambda f: f):
    d = collections.defaultdict(list)
    for l in open(p):
        if l.startswith("frame"): continue
        f, x1, y1, x2, y2, s = l.strip().split(","); d[fmap(int(f))].append((float(x1)*mul, float(y1)*mul, float(x2)*mul, float(y2)*mul, float(s)))
    return d
def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1])); i = ix*iy
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i
    return i/u if u > 0 else 0.0
ref = {}
for l in open("agentA_yolo/dets_1280.csv"):
    if l.startswith("frame"): continue
    f, x1, y1, x2, y2, s = l.strip().split(","); f = int(f)
    if f % 3 == 0: ref.setdefault(f // 3, []).append((2*float(x1), 2*float(y1), 2*float(x2), 2*float(y2), float(s)))
N = 141
for thr in (0.5, 0.3):
    print("IoU >= %.1f" % thr)
    for name in ("recon_ai_30k", "recon_ai_60k", "recon_bicubic_60k"):
        rc = load("combined/dets_%s.csv" % name)
        tp = nr = nd = 0
        for i in range(N):
            a, b = ref.get(i, []), rc.get(i, []); nr += len(a); nd += len(b); used = set()
            for x in a:
                best, bj = 0.0, -1
                for j, y in enumerate(b):
                    if j in used: continue
                    v = iou(x, y)
                    if v > best: best, bj = v, j
                if best >= thr: tp += 1; used.add(bj)
        print("  %-20s found %4d of %4d original detections (recall %.2f) | recon made %4d boxes, %.2f of them match an original box" % (name, tp, nr, tp / max(nr, 1), nd, tp / max(nd, 1)))
