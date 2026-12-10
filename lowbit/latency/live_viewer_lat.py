# Live viewer: connects to the Jetson's H.265 stream (Matroska over TCP), decodes it, upscales it 4x on the laptop GPU and shows it.
# A small playout buffer releases frames at a steady rate so network bursts (Wi-Fi etc.) don't make the picture jerky.
# Keys:  1 bicubic   2 pretrained   3 run2 (VisDrone)   4 turf   |  j smoothing on/off   +/- buffer size   s screenshot   r record   q quit
# Usage: python live_viewer.py [host] [port]        python live_viewer.py --selftest 24      (no window: prints timings, saves sample frames)
# Frame-rate up-conversion: --fps 10 --interp 3  (stream arrives at 10 fps, 30 fps is shown; --flow = simple motion method instead of RIFE; keys i = on/off, m = switch method)
# Test without a radio: --src some_clip.mp4 --fps 10 --interp 3
import os, sys, time, threading, collections
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "fflags;nobuffer|flags;low_delay|threads;1|analyzeduration;0|probesize;65536|max_delay;0|rw_timeout;5000000")
import numpy as np, cv2, torch, spandrel
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import clock
OFFSET = float(sys.argv[sys.argv.index("--offset") + 1]); PHASE = float(sys.argv[sys.argv.index("--phase") + 1])
def read_stamp(f):
    h, w = f.shape[:2]
    if (h, w) != (180, 320): return None
    v = f[h - 6:h - 2, :, 1].astype(np.float32); word = 0
    for i in range(40): word = (word << 1) | int(v[:, i * 8 + 2:i * 8 + 6].mean() > 126)
    val, chk = word >> 8, word & 0xFF
    return val if ((val >> 24) ^ (val >> 16) ^ (val >> 8) ^ val ^ 0xA5) & 0xFF == chk else None
M = os.path.join(H, "..", "models"); OUT = os.path.join(H, "captures"); os.makedirs(OUT, exist_ok=True)
args = ["127.0.0.1", "5000"]; SELF = "--selftest" in sys.argv
HOST = args[0] if len(args) > 0 else "127.0.0.1"; PORT = int(args[1]) if len(args) > 1 else 5000
SELF_SECS = int(sys.argv[sys.argv.index("--selftest") + 1]) if SELF else 0
def _opt(flag, default):
    i = sys.argv.index(flag) + 1 if flag in sys.argv else 0
    return sys.argv[i] if i and i < len(sys.argv) and not sys.argv[i].startswith("--") else default
FPS = float(_opt("--fps", 15)); SRC = _opt("--src", None); KFAC = int(_opt("--interp", 2)) if "--interp" in sys.argv else 1   # FPS = rate of the RECEIVED stream, KFAC = frame-rate multiplier (3 -> 10 fps shown at 30)
URL = SRC if SRC else "tcp://%s:%d" % (HOST, PORT)
NETS = {}
for key, name, fn in (("2", "pretrained", "realesr-general-x4v3.pth"), ("3", "run2 (VisDrone)", "finetuned_multiscene_visdrone_x4v3.pth"), ("4", "turf", "finetuned_turf_x4v3.pth")):
    p = os.path.join(M, fn)
    if os.path.exists(p): NETS[key] = (name, spandrel.ModelLoader().load_from_file(p).model.cuda().half().eval())
torch.backends.cudnn.benchmark = True
for _k, (_n, _net) in NETS.items():
    with torch.no_grad():
        for _ in range(4): _net(torch.zeros(1, 3, 180, 320, device="cuda", dtype=torch.half))
torch.cuda.synchronize()
# learned frame generation (RIFE 4.26): builds the frame halfway between two received frames -> 15 fps stream shown at 30 fps (key i)
RIFE = None
try:
    sys.path.insert(0, os.path.join(H, "..", "codec_test", "src", "rife")); from train_log.RIFE_HDv3 import Model
    _rm = Model(); _rm.load_model(os.path.join(H, "..", "codec_test", "src", "rife", "train_log"), -1); _rm.eval(); _rm.device(); RIFE = _rm
except Exception as _e: print("RIFE not available:", _e)
def rife_mid(A, B, t=0.5):
    h, w = A.shape[:2]; ph, pw = ((h - 1) // 128 + 1) * 128, ((w - 1) // 128 + 1) * 128
    pad = lambda im: torch.nn.functional.pad(torch.from_numpy(im.copy()).permute(2, 0, 1)[None].float().cuda() / 255., (0, pw - w, 0, ph - h))
    with torch.no_grad(): o = RIFE.inference(pad(A), pad(B), t, 1.0)
    return (o[0, :, :h, :w].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
# simple motion method: measure how far every pixel moved between the two frames (optical flow), shift both frames part of the way to time t, and average them
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
def flow_mid(A, B, t=0.5):
    ga, gb = cv2.cvtColor(A, cv2.COLOR_BGR2GRAY), cv2.cvtColor(B, cv2.COLOR_BGR2GRAY); fab = dis.calc(ga, gb, None); fba = dis.calc(gb, ga, None); h, w = ga.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    wa = cv2.remap(A, gx - t * fab[..., 0], gy - t * fab[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    wb = cv2.remap(B, gx - (1 - t) * fba[..., 0], gy - (1 - t) * fba[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.addWeighted(wa, 1 - t, wb, t, 0)
def make_mid(A, B, t): return rife_mid(A, B, t) if (method == "rife" and RIFE is not None) else flow_mid(A, B, t)
if RIFE is not None and KFAC > 1:             # warm-up at the stream's size (cuDNN tunes on the first call; without this the picture freezes for seconds when the stream starts)
    _z = np.zeros((180, 320, 3), np.uint8)
    for _t in (0.5, 0.33, 0.67): rife_mid(_z, _z, _t)
    torch.cuda.synchronize()
def upscale(frame, mode):
    if mode == "1" or mode not in NETS: return cv2.resize(frame, (frame.shape[1] * 4, frame.shape[0] * 4), interpolation=cv2.INTER_CUBIC), "bicubic"
    name, net = NETS[mode]
    t = torch.from_numpy(frame[:, :, ::-1].copy()).permute(2, 0, 1)[None].cuda().half() / 255
    with torch.no_grad(): y = net(t).clamp(0, 1)
    return (y[0].permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)[:, :, ::-1], name
# --- capture thread: decoded frames go into a FIFO (newest kept if it overflows)
fifo = collections.deque(maxlen=12); lock = threading.Lock(); stop = False; rx = {"n": 0, "first": None}
def reader():
    while not stop:
        cap = cv2.VideoCapture(URL, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])   # 1 decoder thread: each extra FFmpeg frame thread holds back one frame (1.6 s at 10 fps on this 24-CPU laptop); the "threads;1" option above does not reach the decoder
        if not cap.isOpened(): time.sleep(1.5); continue
        while not stop:
            ok, f = cap.read()
            if not ok: break
            if SRC: time.sleep(1.0 / FPS)          # a file is read at the stream's own pace (test mode)
            with lock:
                fifo.append(f); rx["n"] += 1
                if rx["first"] is None: rx["first"] = time.time()
        cap.release()
threading.Thread(target=reader, daemon=True).start()
mode = "3" if "3" in NETS else "1"; smooth = True; target = 3; rec = None; interp = KFAC > 1; method = "flow" if (RIFE is None or "--flow" in sys.argv) else "rife"; pending = collections.deque(); prev_real = None
cur = None; big = None; name = "bicubic"; ms = 0.0; shown_new = 0; repeats = 0; dropped = 0; played = []; per_mode = {}; samples = {}; t_start = None
print("connecting to", URL, "| upscalers:", ["bicubic"] + [v[0] for v in NETS.values()], "| keys 1-4, j, +/-, s, r, q")
if not SELF: cv2.namedWindow("Live (Jetson > laptop)", cv2.WINDOW_NORMAL); cv2.resizeWindow("Live (Jetson > laptop)", 1280, 720)
next_t = time.perf_counter(); order = ["1"] + list(NETS.keys())
PHASES = [("as before: smoothing on (buffer 3) + interpolation", True, True, 3), ("smoothing on (buffer 3), no interpolation", True, False, 3),
          ("smoothing on (buffer 1), no interpolation", True, False, 1), ("smoothing off, no interpolation", False, False, 0),
          ("smoothing off + interpolation", False, True, 0)]
ph = -1; ph_t = None; res = []; bad = 0; last_lat = 0.0
def summary(i):
    a = np.array(res)
    if len(a) == 0: print("PHASE %s | no readable stamps (unreadable %d)" % (PHASES[i][0], bad), flush=True); return
    print("PHASE %s | frames %d | median %.0f ms | p90 %.0f | min %.0f | max %.0f | unreadable %d" % (PHASES[i][0], len(a), np.median(a), np.percentile(a, 90), a.min(), a.max(), bad), flush=True)
while True:
    now = time.perf_counter()
    if now < next_t:
        time.sleep(min(0.004, next_t - now));
        if not SELF and cv2.waitKey(1) & 0xFF == ord("q"): break
        continue
    if rx["first"] is not None and (ph_t is None or time.time() - ph_t >= PHASE):
        if ph >= 0: summary(ph)
        ph += 1
        if ph >= len(PHASES): break
        _, smooth, interp, target = PHASES[ph]; pending.clear(); prev_real = None; ph_t = time.time(); res = []; bad = 0
    period = 1.0 / FPS / (KFAC if interp else 1)
    next_t += period
    if next_t < now - 0.5: next_t = now + period
    new = None; real_shown = None
    if interp and pending:                      # frames already planned for this stream interval: generated ones are computed only when their turn comes
        kind = pending.popleft(); new = make_mid(kind[1], kind[2], kind[3]) if kind[0] == "mid" else kind[1]
        if kind[0] == "real": real_shown = new
        with lock: fill = len(fifo)
    else:
        with lock:
            if smooth:
                while len(fifo) > target + 2: fifo.popleft(); dropped += 1          # latency bound: drop the oldest if too much piled up
                new = fifo.popleft() if len(fifo) > (0 if cur is not None else target) else None   # wait for the buffer to fill once, then play steadily
            else:
                new = fifo[-1] if fifo else None; dropped += max(0, len(fifo) - 1); fifo.clear()
            fill = len(fifo)
        if new is not None and (not interp or prev_real is None): real_shown = new
        if interp and new is not None:          # a new REAL frame arrived: show the first generated frame between the previous real frame and this one, queue the rest, then this one
            real = new
            if prev_real is None: new = real
            else:
                pending.extend([("mid", prev_real, real, j / KFAC) for j in range(2, KFAC)] + [("real", real)]); new = make_mid(prev_real, real, 1.0 / KFAC)
            prev_real = real
    if SELF and t_start is None and rx["first"] is not None: t_start = time.time()
    if SELF and t_start is not None:
        slot = SELF_SECS / len(order); idx = min(int((time.time() - t_start) / slot), len(order) - 1); mode = order[idx]
        if time.time() - t_start > SELF_SECS: break
    if new is not None:
        cur = new; t0 = time.perf_counter(); big, name = upscale(cur, mode); torch.cuda.synchronize(); ms = 1000 * (time.perf_counter() - t0); shown_new += 1; played.append(time.perf_counter())
        if SELF: per_mode.setdefault(mode, []).append(ms); samples.setdefault(mode, big) if len(per_mode[mode]) == 6 else None
    elif cur is not None: repeats += 1
    if big is None: continue
    if SELF: continue
    hud = "%s | %dx%d -> %dx%d | upscale %.0f ms | buffer %d (target %d) | new %d, repeated %d, dropped %d | smooth %s | frame gen %s %s" % (name, cur.shape[1], cur.shape[0], big.shape[1], big.shape[0], ms, fill, target, shown_new, repeats, dropped, "ON" if smooth else "off", ("x%d %s -> %.0f fps" % (KFAC, method, FPS * KFAC)) if interp else "off", "REC" if rec else "") + " | latency %.0f ms, test %d/%d" % (last_lat, ph + 1, len(PHASES))
    view = big.copy(); cv2.rectangle(view, (0, 0), (view.shape[1], 28), (0, 0, 0), -1); cv2.putText(view, hud, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if rec: rec.write(view)
    cv2.imshow("Live (Jetson > laptop)", view); key = cv2.waitKey(1) & 0xFF
    if real_shown is not None and ph_t is not None and time.time() - ph_t > 5:     # skip 5 s after each change of setting
        st_ms = read_stamp(real_shown)
        if st_ms is None: bad += 1
        else:
            d_ms = (int((clock.now() + OFFSET) * 1000) - st_ms) & 0xFFFFFFFF
            if d_ms < 60000: res.append(d_ms); last_lat = d_ms
            else: bad += 1
    if key == ord("q"): break
    elif key in (ord("1"), ord("2"), ord("3"), ord("4")) and chr(key) in order: mode = chr(key)
    elif key == ord("j"): smooth = not smooth
    elif key == ord("i") and KFAC > 1: interp = not interp; pending.clear(); prev_real = None
    elif key == ord("m") and RIFE is not None: method = "flow" if method == "rife" else "rife"
    elif key in (ord("+"), ord("=")): target = min(target + 1, 8)
    elif key in (ord("-"), ord("_")): target = max(target - 1, 0)
    elif key == ord("s"): p = os.path.join(OUT, "shot_%d.png" % time.time()); cv2.imwrite(p, big); print("saved", p)
    elif key == ord("r"):
        if rec: rec.release(); rec = None; print("recording stopped")
        else: p = os.path.join(OUT, "rec_%d.mp4" % time.time()); rec = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (big.shape[1], big.shape[0])); print("recording to", p)
stop = True
if rec: rec.release()
if SELF:
    dur = time.time() - (t_start or time.time()); d = np.diff(played) * 1000 if len(played) > 2 else np.array([0.0])
    print("self-test (smoothing %s, buffer %d): %.1f s | frames decoded %d | new frames shown %d | repeated %d | dropped %d" % ("ON" if smooth else "off", target, dur, rx["n"], shown_new, repeats, dropped))
    print("   interval between newly shown frames (ms): p50 %.0f | p90 %.0f | p99 %.0f | max %.0f  (ideal %.0f)" % (np.percentile(d, 50), np.percentile(d, 90), np.percentile(d, 99), d.max(), 1000 / FPS))
    for k, v in per_mode.items(): print("   upscale %-16s mean %.1f ms (p95 %.1f) over %d frames" % ("bicubic" if k == "1" else NETS[k][0], np.mean(v), np.percentile(v, 95), len(v)))
    for k, v in samples.items(): cv2.imwrite(os.path.join(OUT, "selftest_%s.png" % k), v)
cv2.destroyAllWindows()
