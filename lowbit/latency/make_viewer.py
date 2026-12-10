# Builds live_viewer_lat.py from live/live_viewer.py: same pipeline, plus reading the time strip at the moment each REAL frame is shown.
# extra args: --offset S (Jetson - laptop clock, seconds)  --phase S (seconds per setting)
import os
here = os.path.dirname(os.path.abspath(__file__))
s = open(os.path.join(here, "..", "live", "live_viewer.py"), encoding="utf-8").read()
def sub(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)

sub('H = os.path.dirname(os.path.abspath(__file__)); ', '''H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import clock
OFFSET = float(sys.argv[sys.argv.index("--offset") + 1]); PHASE = float(sys.argv[sys.argv.index("--phase") + 1])
def read_stamp(f):
    h, w = f.shape[:2]
    if (h, w) != (180, 320): return None
    v = f[h - 6:h - 2, :, 1].astype(np.float32); word = 0
    for i in range(40): word = (word << 1) | int(v[:, i * 8 + 2:i * 8 + 6].mean() > 126)
    val, chk = word >> 8, word & 0xFF
    return val if ((val >> 24) ^ (val >> 16) ^ (val >> 8) ^ val ^ 0xA5) & 0xFF == chk else None
''')
sub('M = os.path.join(H, "..", "models"); OUT = os.path.join(H, "captures")', 'M = os.path.join(H, "..", "models"); OUT = os.path.join(H, "captures")') if False else None
sub('args = [a for a in sys.argv[1:] if not a.startswith("--") and not a.isdigit()]', 'args = ["127.0.0.1", "5000"]')
sub('sys.path.insert(0, os.path.join(H, "..", "codec_test", "src", "rife"))', 'sys.path.insert(0, os.path.join(H, "..", "codec_test", "src", "rife"))')
sub('next_t = time.perf_counter(); order = ["1"] + list(NETS.keys())\n', '''next_t = time.perf_counter(); order = ["1"] + list(NETS.keys())
PHASES = [("as before: smoothing on (buffer 3) + interpolation", True, True, 3), ("smoothing on (buffer 3), no interpolation", True, False, 3),
          ("smoothing on (buffer 1), no interpolation", True, False, 1), ("smoothing off, no interpolation", False, False, 0),
          ("smoothing off + interpolation", False, True, 0)]
ph = -1; ph_t = None; res = []; bad = 0; last_lat = 0.0
def summary(i):
    a = np.array(res)
    if len(a) == 0: print("PHASE %s | no readable stamps (unreadable %d)" % (PHASES[i][0], bad), flush=True); return
    print("PHASE %s | frames %d | median %.0f ms | p90 %.0f | min %.0f | max %.0f | unreadable %d" % (PHASES[i][0], len(a), np.median(a), np.percentile(a, 90), a.min(), a.max(), bad), flush=True)
''')
sub('    period = 1.0 / FPS / (KFAC if interp else 1)\n', '''    if rx["first"] is not None and (ph_t is None or time.time() - ph_t >= PHASE):
        if ph >= 0: summary(ph)
        ph += 1
        if ph >= len(PHASES): break
        _, smooth, interp, target = PHASES[ph]; pending.clear(); prev_real = None; ph_t = time.time(); res = []; bad = 0
    period = 1.0 / FPS / (KFAC if interp else 1)
''')
sub('    new = None\n    if interp and pending:', '    new = None; real_shown = None\n    if interp and pending:')
sub('        kind = pending.popleft(); new = make_mid(kind[1], kind[2], kind[3]) if kind[0] == "mid" else kind[1]\n', '''        kind = pending.popleft(); new = make_mid(kind[1], kind[2], kind[3]) if kind[0] == "mid" else kind[1]
        if kind[0] == "real": real_shown = new
''')
sub('        if interp and new is not None:          # a new REAL', '''        if new is not None and (not interp or prev_real is None): real_shown = new
        if interp and new is not None:          # a new REAL''')
sub('    cv2.imshow("Live (Jetson > laptop)", view); key = cv2.waitKey(1) & 0xFF\n', '''    cv2.imshow("Live (Jetson > laptop)", view); key = cv2.waitKey(1) & 0xFF
    if real_shown is not None and ph_t is not None and time.time() - ph_t > 5:     # skip 5 s after each change of setting
        st_ms = read_stamp(real_shown)
        if st_ms is None: bad += 1
        else:
            d_ms = (int((clock.now() + OFFSET) * 1000) - st_ms) & 0xFFFFFFFF
            if d_ms < 60000: res.append(d_ms); last_lat = d_ms
            else: bad += 1
''')
sub('"REC" if rec else "")', '"REC" if rec else "") + " | latency %.0f ms, test %d/%d" % (last_lat, ph + 1, len(PHASES))')
open(os.path.join(here, "live_viewer_lat.py"), "w", encoding="utf-8").write(s.replace('H = os.path.dirname', 'H = os.path.dirname', 1))
print("written")
