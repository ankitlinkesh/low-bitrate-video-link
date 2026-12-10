# Second listener on the serial bridge: reads the SEI time metadata out of the arriving H.265 bytes.
# Latency here = camera timestamp -> FIRST bytes of that frame reaching the laptop.   usage: python sei_tap.py <offset_s> <seconds>
import socket, sys, time
import numpy as np
import clock

OFF, SECS = float(sys.argv[1]), float(sys.argv[2])
UUID = b"FRAMELATENCY-v1!"
s = socket.create_connection(("127.0.0.1", 5000), timeout=10)
buf, lat, caps, t_end, first = b"", [], [], time.time() + SECS, None
while time.time() < t_end:
    try:
        d = s.recv(4096)
    except socket.timeout:
        continue
    if not d:
        break
    t = clock.now()
    buf += d
    while True:
        i = buf.find(UUID)
        if i < 0 or len(buf) < i + 32:
            break
        digits = buf[i + 16:i + 32]
        if digits.isdigit():
            tc = int(digits) / 1e6
            lat.append((t + OFF - tc) * 1000); caps.append(tc)
        buf = buf[i + 32:]
    buf = buf[-64:]
if not lat:
    sys.exit("no SEI time stamps seen")
a = np.array(lat)
gaps = np.diff(caps)
print("SEI metadata, camera -> laptop (first bytes of frame): %d frames | median %.0f ms | p90 %.0f | p99 %.0f | min %.0f | max %.0f"
      % (len(a), np.median(a), np.percentile(a, 90), np.percentile(a, 99), a.min(), a.max()))
if len(gaps):
    print("time stamps missing (gap > 150 ms between consecutive stamps): %d, about %d frames" % ((gaps > 0.15).sum(), int(sum(round(g * 10) - 1 for g in gaps if g > 0.15))))
