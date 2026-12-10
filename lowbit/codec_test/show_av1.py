import os, numpy as np, cv2
H = os.path.dirname(os.path.abspath(__file__)); W = os.path.join(H, "work"); REF = np.load(os.path.join(W, "night_360x640_ref.npy"))
def dec(p):
    c = cv2.VideoCapture(p); o = []
    while True:
        ok, f = c.read()
        if not ok: break
        o.append(f)
    return o
sz = lambda p: os.path.getsize(p) * 8 / 10000.0
A = {k: os.path.join(W, "jetson_av1", "av1_p12_%d.ivf" % k) for k in (20, 40, 80)}
X = {k: os.path.join(W, "x265_medium_%d.hevc" % k) for k in (20, 40, 80)}
av1 = {k: dec(p) for k, p in A.items()}; x265 = {k: dec(p) for k, p in X.items()}
def lab(img, t, s=2):
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST).copy(); cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(img, t, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA); return img
names = {20: "AV1 %.0f kbps" % sz(A[20]), 40: "AV1 %.0f kbps" % sz(A[40]), 80: "AV1 %.0f kbps" % sz(A[80])}
out = os.path.join(W, "av1_bitrates_night.mp4"); vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 10, (4 * 720, 1280))
for i in range(min(len(REF), *[len(v) for v in av1.values()])):
    vw.write(np.hstack([lab(REF[i], "ORIGINAL (360x640)"), lab(av1[20][i], names[20] + " (preset 12)"), lab(av1[40][i], names[40] + " (preset 12)"), lab(av1[80][i], names[80] + " (preset 12)")]))
vw.release(); print("wrote", out)
# zoomed crop on the players, frame 50
i = 50; y0, y1, x0, x1 = 200, 310, 30, 300; z = 3
def crop(img, t): return lab(img[y0:y1, x0:x1], t, z)
row1 = np.hstack([crop(REF[i], "ORIGINAL"), crop(av1[80][i], "AV1 %.0f kbps" % sz(A[80]))])
row2 = np.hstack([crop(av1[40][i], "AV1 %.0f kbps" % sz(A[40])), crop(av1[20][i], "AV1 %.0f kbps" % sz(A[20]))])
row3 = np.hstack([crop(x265[40][i], "x265 %.0f kbps" % sz(X[40])), crop(x265[20][i], "x265 %.0f kbps" % sz(X[20]))])
cv2.imwrite(os.path.join(W, "av1_zoom_players.png"), np.vstack([row1, row2, row3])); print("wrote zoom")
