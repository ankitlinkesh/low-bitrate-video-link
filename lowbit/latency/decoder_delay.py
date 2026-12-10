# Feeds a recorded timestamped H.265 stream over local TCP at 10 fps and measures how long OpenCV/FFmpeg holds each frame.
import os, sys, socket, threading, time
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "fflags;nobuffer|flags;low_delay|threads;1|analyzeduration;0|probesize;65536|max_delay;0|rw_timeout;5000000"
import numpy as np, cv2
data = open("stamp_test.h265", "rb").read(); MARK = b"\x00\x00\x00\x01\x4e\x01\x05\x20FRAMELATENCY-v1!"
cuts = []; i = data.find(MARK)
while i >= 0: cuts.append(i); i = data.find(MARK, i + 1)
aus = [data[a:b] for a, b in zip(cuts, cuts[1:] + [len(data)])]
def stamp(f):
    v = f[174:178, :, 1].astype(np.float32); w = 0
    for k in range(40): w = (w << 1) | int(v[:, k * 8 + 2:k * 8 + 6].mean() > 126)
    return w >> 8
ids = [int((int(a[24:40]) // 1000) & 0xFFFFFFFF) for a in aus]
def run(label, params, port):
    srv = socket.socket(); srv.bind(("127.0.0.1", port)); srv.listen(1); sent = {}
    def feed():
        c, _ = srv.accept(); t = time.perf_counter()
        for k, a in enumerate(aus):
            time.sleep(max(0, t + k * 0.1 - time.perf_counter()))
            sent[k] = time.perf_counter()
            try: c.sendall(a)
            except OSError: break
        time.sleep(3); c.close()
    th = threading.Thread(target=feed, daemon=True); th.start()
    cap = cv2.VideoCapture("tcp://127.0.0.1:%d" % port, cv2.CAP_FFMPEG, params)
    d = []; n = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        t = time.perf_counter(); s = stamp(f)
        k = min(range(len(ids)), key=lambda j: abs(ids[j] - s))
        if abs(ids[k] - s) <= 2 and k in sent: d.append((k, (t - sent[k]) * 1000))
        n += 1
    cap.release(); srv.close()
    late = np.array([x for k, x in d if k >= 60])
    print("%-34s decoded %d of %d | hold after the first 6 s: median %.0f ms, max %.0f" % (label, n, len(aus), np.median(late), late.max()), flush=True)
print("logical CPUs:", os.cpu_count(), "| frames in clip:", len(aus))
run("current viewer settings", [], 5101)
run("decoder forced to 1 thread", [cv2.CAP_PROP_N_THREADS, 1], 5102)
