# AGENT B: videoplayback.mp4 -> 2x downscale (180x320) -> 10 fps -> VP8 (stand-in for H.265) ~30/~60 kbps -> decode -> Real-ESRGAN native 4x / bicubic 4x.
import os, sys, json, time, subprocess
import numpy as np, cv2, torch, spandrel

OUT = os.path.dirname(os.path.abspath(__file__))
SRC = r"data\videoplayback.mp4"
FF = "ffmpeg"
MODEL = r".\lowbit\models\realesr-general-x4v3.pth"
LW, LH = 180, 320  # coded size (2x downscale of 360x640)


def read_all(p):
    c = cv2.VideoCapture(p); out = []
    while True:
        ok, f = c.read()
        if not ok: break
        out.append(f)
    return out


def encode(frames, kbps, path):
    # This ffmpeg build has no stdin ("-") and no rawvideo demuxer, only file access + image2pipe + mjpeg decoding:
    # frames are written to one concatenated MJPEG file (cv2 JPEG quality 100) that ffmpeg reads with image2pipe.
    mj = os.path.join(OUT, "coded_input.mjpeg")
    with open(mj, "wb") as fh:
        for f in frames: fh.write(cv2.imencode('.jpg', f, [cv2.IMWRITE_JPEG_QUALITY, 100])[1].tobytes())
    cmd = [FF, "-y", "-v", "error", "-f", "image2pipe", "-c:v", "mjpeg", "-framerate", "10", "-i", mj,
           "-c:v", "libvpx", "-b:v", f"{kbps}k", "-minrate", f"{kbps}k", "-maxrate", f"{kbps}k", "-bufsize", f"{kbps*2}k",
           "-g", "40", "-auto-alt-ref", "0", "-lag-in-frames", "0", "-deadline", "good", "-cpu-used", "4", "-pix_fmt", "yuv420p", path]
    t0 = time.time(); p = subprocess.run(cmd, capture_output=True)
    if p.returncode != 0: raise RuntimeError("ffmpeg failed: " + p.stderr.decode(errors="replace")[-600:])
    return time.time() - t0


src = read_all(SRC); print("source frames", len(src), src[0].shape, flush=True)
idx = [i for i in range(0, len(src), 3)]  # 30 fps -> 10 fps, nearest = every 3rd frame
lr = [cv2.resize(src[i], (LW, LH), interpolation=cv2.INTER_AREA) for i in idx]
n = len(lr); print("coded frames", n, "duration %.1f s" % (n / 10.0), flush=True)

res = {"codec_note": "VP8 (libvpx) stand-in for H.265; VP8 is less efficient, indicative only", "coded_frames": n}
dec = {}
for kb in (30, 60):
    path = os.path.join(OUT, f"vp8_{kb}k.webm")
    t = encode(lr, kb, path)
    size = os.path.getsize(path); dur = n / 10.0
    d = read_all(path)
    print("VP8 target %d kbps: file %d bytes -> actual %.1f kbps | encode %.1f s | decoded by cv2: %d frames %s" % (kb, size, size * 8 / dur / 1000, t, len(d), d[0].shape if d else None), flush=True)
    res[f"vp8_{kb}k"] = {"bytes": size, "actual_kbps": size * 8 / dur / 1000, "encode_wall_s": t, "decoded_frames": len(d)}
    dec[kb] = d
assert all(len(v) == n for v in dec.values()), "decoded frame count mismatch"

net = spandrel.ModelLoader().load_from_file(MODEL).model.cuda().half().eval()


def sr(f):
    t = torch.from_numpy(f[:, :, ::-1].copy()).permute(2, 0, 1)[None].cuda().half() / 255
    with torch.no_grad(): y = net(t).clamp(0, 1)
    return (y[0].permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)[:, :, ::-1]  # native 4x, not shrunk


def psnr(a, b): return 10 * np.log10(255 ** 2 / max(float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)), 1e-9))


def ssim(a, b):
    a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float64); b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float64)
    C1, C2 = 6.5025, 58.5225; k = (11, 11)
    m1, m2 = cv2.GaussianBlur(a, k, 1.5), cv2.GaussianBlur(b, k, 1.5)
    s1 = cv2.GaussianBlur(a * a, k, 1.5) - m1 ** 2; s2 = cv2.GaussianBlur(b * b, k, 1.5) - m2 ** 2; s12 = cv2.GaussianBlur(a * b, k, 1.5) - m1 * m2
    return float(np.mean(((2 * m1 * m2 + C1) * (2 * s12 + C2)) / ((m1 ** 2 + m2 ** 2 + C1) * (s1 + s2 + C2))))


down = lambda f: cv2.resize(f, (360, 640), interpolation=cv2.INTER_AREA)
for _ in range(5): sr(dec[30][0])  # warm-up
torch.cuda.synchronize()

W4, H4 = 720, 1280
mk = lambda name: cv2.VideoWriter(os.path.join(OUT, name), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W4, H4))
w_ai30, w_ai60, w_bi60 = mk("recon_ai_30k.mp4"), mk("recon_ai_60k.mp4"), mk("recon_bicubic_60k.mp4")
w_cmp = cv2.VideoWriter(os.path.join(OUT, "comparison_videoplayback.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (2 * W4, 2 * H4))


def label(img, text):
    img = img.copy(); cv2.rectangle(img, (0, 0), (W4, 44), (0, 0, 0), -1)
    cv2.putText(img, text, (10, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA); return img


M = {k: {"psnr": [], "ssim": []} for k in ("ai30", "ai60", "bi30", "bi60")}
t_sr = 0.0; aligned_offsets = []
for i in range(n):
    c0 = idx[i]
    bi60 = cv2.resize(dec[60][i], (W4, H4), interpolation=cv2.INTER_CUBIC)
    bi30 = cv2.resize(dec[30][i], (W4, H4), interpolation=cv2.INTER_CUBIC)
    cand = [j for j in range(c0 - 4, c0 + 5) if 0 <= j < len(src)]
    j = max(cand, key=lambda j: psnr(src[j], down(bi60)))  # alignment uses the bicubic frame (slightly favours bicubic)
    aligned_offsets.append(j - c0); o = src[j]
    torch.cuda.synchronize(); t0 = time.time(); a30 = sr(dec[30][i]); a60 = sr(dec[60][i]); torch.cuda.synchronize(); t_sr += time.time() - t0
    for k, im in (("ai30", a30), ("ai60", a60), ("bi30", bi30), ("bi60", bi60)):
        d = down(im); M[k]["psnr"].append(psnr(o, d)); M[k]["ssim"].append(ssim(o, d))
    w_ai30.write(a30); w_ai60.write(a60); w_bi60.write(bi60)
    big = cv2.resize(o, (W4, H4), interpolation=cv2.INTER_CUBIC)
    w_cmp.write(np.vstack([np.hstack([label(big, "ORIGINAL 360x640 (enlarged 2x)"), label(a30, "VP8 ~30 kbps + Real-ESRGAN 4x")]),
                           np.hstack([label(bi60, "VP8 ~60 kbps + plain bicubic 4x"), label(a60, "VP8 ~60 kbps + Real-ESRGAN 4x")])]))
    if i == n // 2:
        cv2.imwrite(os.path.join(OUT, "frame_mid_comparison.png"), np.vstack([np.hstack([big, a30]), np.hstack([bi60, a60])]))
for w in (w_ai30, w_ai60, w_bi60, w_cmp): w.release()

res["real_esrgan_ms_per_frame_180x320_to_720x1280"] = 1000 * t_sr / (2 * n)
res["alignment_offset_source_frames"] = {"mean": float(np.mean(aligned_offsets)), "min": int(min(aligned_offsets)), "max": int(max(aligned_offsets))}
res["quality_vs_original_at_360x640"] = {k: {"psnr_db": float(np.mean(v["psnr"])), "ssim": float(np.mean(v["ssim"]))} for k, v in M.items()}
json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=2)
print(json.dumps(res, indent=2))
for nm in ("recon_ai_30k.mp4", "recon_ai_60k.mp4", "recon_bicubic_60k.mp4", "comparison_videoplayback.mp4"):
    print(nm, os.path.getsize(os.path.join(OUT, nm)) // 1024, "KB")
