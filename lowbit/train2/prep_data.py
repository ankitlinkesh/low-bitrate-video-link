# Build (damaged LR, clean HR) training pairs. Link damage = 2x area downscale -> 10 fps -> VP8 (stand-in for H.265) -> decode.
# Coded frame i <-> source frame 3*i (+ a single constant shift per source, found by PSNR on bicubic frames; usually 0).
import os, sys, time, subprocess, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
FF = "ffmpeg"
SOURCES = {"aerial": r"data\vid for training 1.mp4", "football": r"data\videoplayback.mp4"}
BITRATES = (30, 45, 60, 90)

def read_all(p):
    c = cv2.VideoCapture(p); out = []
    while True:
        ok, f = c.read()
        if not ok: break
        out.append(f)
    return out

def encode(frames, kbps, path, tmp):
    with open(tmp, "wb") as fh:
        for f in frames: fh.write(cv2.imencode('.jpg', f, [cv2.IMWRITE_JPEG_QUALITY, 100])[1].tobytes())
    cmd = [FF, "-y", "-v", "error", "-f", "image2pipe", "-c:v", "mjpeg", "-framerate", "10", "-i", tmp, "-c:v", "libvpx", "-b:v", f"{kbps}k", "-minrate", f"{kbps}k",
           "-maxrate", f"{kbps}k", "-bufsize", f"{kbps*2}k", "-g", "40", "-auto-alt-ref", "0", "-lag-in-frames", "0", "-deadline", "good", "-cpu-used", "4", "-pix_fmt", "yuv420p", path]
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode != 0: raise RuntimeError(p.stderr.decode(errors="replace")[-500:])

def psnr(a, b): return 10 * np.log10(255 ** 2 / max(float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)), 1e-9))

for name, path in SOURCES.items():
    src = read_all(path); H, W = src[0].shape[:2]; lw, lh = W // 2, H // 2
    idx = list(range(0, len(src), 3)); lr = [cv2.resize(src[i], (lw, lh), interpolation=cv2.INTER_AREA) for i in idx]
    print(name, "source %dx%d, %d frames -> %d coded frames at %dx%d" % (W, H, len(src), len(lr), lw, lh), flush=True)
    dec = {}
    for kb in BITRATES:
        wp = os.path.join(HERE, f"{name}_{kb}k.webm"); encode(lr, kb, wp, os.path.join(HERE, "tmp.mjpeg"))
        d = read_all(wp); dur = len(lr) / 10.0
        print("  VP8 %3d kbps -> %.1f kbps actual, decoded %d/%d frames" % (kb, os.path.getsize(wp) * 8 / dur / 1000, len(d), len(lr)), flush=True)
        assert len(d) == len(lr); dec[kb] = d
    # one constant source-frame shift (mean over sampled frames) so LR and HR line up
    shifts = []
    for i in range(10, len(lr) - 10, 12):
        bi = cv2.resize(dec[60][i], (W, H), interpolation=cv2.INTER_CUBIC)
        shifts.append(max(range(-3, 4), key=lambda s: psnr(src[min(max(idx[i] + s, 0), len(src) - 1)], bi)) )
    shift = int(np.round(np.median(shifts))); print("  alignment: median shift %+d source frames (all: %s)" % (shift, np.bincount(np.array(shifts) + 3, minlength=7).tolist()), flush=True)
    hr = np.stack([src[min(max(i + shift, 0), len(src) - 1)] for i in idx])
    np.save(os.path.join(HERE, f"{name}_hr.npy"), hr)
    for kb in BITRATES: np.save(os.path.join(HERE, f"{name}_lr_{kb}k.npy"), np.stack(dec[kb]))
    print("  saved", hr.shape, flush=True)
if os.path.exists(os.path.join(HERE, "tmp.mjpeg")): os.remove(os.path.join(HERE, "tmp.mjpeg"))
print("PREP DONE")
