#!/usr/bin/env python3
# Jetson side of the latency test. Arducam -> 320x180 -> stamp capture time -> hardware H.265 -> stdout.
# Each frame carries its capture time (Jetson wall clock) twice:
#   1) as H.265 SEI "user data unregistered" metadata in front of the frame (16 ASCII digits, microseconds)
#   2) as a strip of 40 black/white 8x8 blocks along the bottom of the picture (32-bit milliseconds + 8-bit check)
# usage: stamp_tx.py [kbps] [fps] [seconds] | python3 serial_tx.py ...
import sys, time, collections
import numpy as np
import gi
gi.require_version("Gst", "1.0")
gi.require_version("GstApp", "1.0")
from gi.repository import Gst, GstApp   # GstApp gives appsink/appsrc methods that release the Python lock while waiting
Gst.init(None)

KBPS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
FPS = int(sys.argv[2]) if len(sys.argv) > 2 else 10
SECS = int(sys.argv[3]) if len(sys.argv) > 3 else 300
W, H = 320, 180
UUID = b"FRAMELATENCY-v1!"

cap = Gst.parse_launch(
    "v4l2src name=cam device=/dev/video0 ! image/jpeg,width=1280,height=720,framerate=120/1 ! identity name=gate "
    "! jpegdec ! videoconvert ! video/x-raw,format=I420 ! nvvidconv ! video/x-raw(memory:NVMM),format=NV12,width=%d,height=%d "
    "! nvvidconv ! video/x-raw,format=I420 "
    "! appsink name=raw sync=false max-buffers=1 drop=true" % (W, H))
enc = Gst.parse_launch(
    "appsrc name=src is-live=true format=time caps=video/x-raw,format=I420,width=%d,height=%d,framerate=%d/1 "
    "! nvvidconv ! video/x-raw(memory:NVMM),format=NV12 "
    "! nvv4l2h265enc bitrate=%d control-rate=1 iframeinterval=%d idrinterval=%d insert-sps-pps=true maxperf-enable=1 "
    "! h265parse config-interval=-1 ! video/x-h265,stream-format=byte-stream,alignment=au "
    "! appsink name=out sync=false emit-signals=true" % (W, H, FPS, KBPS * 1000, FPS * 2, FPS * 2))
src, out, raw = enc.get_by_name("src"), enc.get_by_name("out"), cap.get_by_name("raw")

# keep one camera frame per 1/FPS s, without re-timing it (videorate would move the timestamps)
next_pts = [0]
def gate(pad, info):
    pts = info.get_buffer().pts
    step = Gst.SECOND // FPS
    if pts < next_pts[0]:
        return Gst.PadProbeReturn.DROP
    next_pts[0] = next_pts[0] + step if pts - next_pts[0] < step else pts + step
    return Gst.PadProbeReturn.OK
cap.get_by_name("gate").get_static_pad("src").add_probe(Gst.PadProbeType.BUFFER, gate)

times = collections.OrderedDict()   # encoder pts -> capture wall time
stdout = sys.stdout.buffer
def on_au(sink):
    s = sink.pull_sample()
    b = s.get_buffer()
    data = b.extract_dup(0, b.get_size())
    t = times.pop(b.pts, None)
    if t is not None:
        payload = UUID + ("%016d" % int(t * 1e6)).encode()
        sei = b"\x00\x00\x00\x01\x4e\x01\x05" + bytes([len(payload)]) + payload + b"\x80"
        data = sei + data
    stdout.write(data)
    stdout.flush()
    return Gst.FlowReturn.OK
out.connect("new-sample", on_au)

def stamp(img, ms):
    v = ms & 0xFFFFFFFF
    chk = ((v >> 24) ^ (v >> 16) ^ (v >> 8) ^ v ^ 0xA5) & 0xFF
    word = (v << 8) | chk
    for i in range(40):
        img[(H - 8) * W:H * W].reshape(8, W)[:, i * 8:i * 8 + 8] = 235 if (word >> (39 - i)) & 1 else 16
    for plane in (0, 1):   # neutral colour under the strip
        start = W * H + plane * (W // 2) * (H // 2)
        img[start + (H // 2 - 4) * (W // 2):start + (H // 2) * (W // 2)] = 128

enc.set_state(Gst.State.PLAYING)
cap.set_state(Gst.State.PLAYING)
t_end = time.time() + SECS
n = 0
try:
    while time.time() < t_end:
        s = raw.try_pull_sample(2 * Gst.SECOND)
        if s is None:
            sys.stderr.write("no camera frame for 2 s\n")
            m = cap.get_bus().pop_filtered(Gst.MessageType.ERROR)
            if m is not None:
                err, dbg = m.parse_error()
                sys.exit("camera pipeline error: %s | %s" % (err, dbg))
            if n == 0 and time.time() > t_end - SECS + 15:
                sys.exit("camera gave no frame in 15 s, state %s" % (cap.get_state(0),))
            continue
        b = s.get_buffer()
        running = cap.get_clock().get_time() - cap.get_base_time()
        t_cap = time.time() - (running - b.pts) / 1e9   # wall time of the camera driver's timestamp
        data = b.extract_dup(0, b.get_size())
        if len(data) != W * H * 3 // 2:
            sys.exit("unexpected frame size %d" % len(data))
        img = np.frombuffer(data, np.uint8).copy()
        stamp(img, int(t_cap * 1000))
        nb = Gst.Buffer.new_wrapped(img.tobytes())
        nb.pts = nb.dts = n * Gst.SECOND // FPS
        nb.duration = Gst.SECOND // FPS
        times[nb.pts] = t_cap
        while len(times) > 100:
            times.popitem(last=False)
        if n % 50 == 0:
            sys.stderr.write("frame %d | camera timestamp -> stamped: %.0f ms\n" % (n, (time.time() - t_cap) * 1000))
            sys.stderr.flush()
        src.push_buffer(nb)
        n += 1
finally:
    cap.set_state(Gst.State.NULL)
    enc.set_state(Gst.State.NULL)
