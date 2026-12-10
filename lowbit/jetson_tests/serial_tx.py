#!/usr/bin/env python3
# Reads a raw H.265 (Annex B) stream on stdin and writes it to the radio's serial port.
# Bounded latency: if more than MAXQ seconds of data (at the line rate) are waiting, the OLDEST chunks are dropped (the decoder recovers at the next keyframe).
# Usage: serial_tx.py [port] [requested_baud] [line_bytes_per_s] [maxq_seconds]
# NOTE: through the ESP32 USB-UART bridge the working requested speed is 115200 for a radio set to SERIAL_SPEED=57 (57600 on the wire, ~5760 bytes/s).
import os, sys, termios, threading, time, collections
PORT = sys.argv[1] if len(sys.argv) > 1 else "/dev/ttyUSB0"
BAUD = int(sys.argv[2]) if len(sys.argv) > 2 else 115200
RATE = float(sys.argv[3]) if len(sys.argv) > 3 else 5760.0
MAXQ = float(sys.argv[4]) if len(sys.argv) > 4 else 2.0
B = {57600: termios.B57600, 115200: termios.B115200, 230400: termios.B230400, 460800: termios.B460800}[BAUD]
fd = os.open(PORT, os.O_RDWR | os.O_NOCTTY)
a = termios.tcgetattr(fd); a[0] = 0; a[1] = 0; a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL; a[3] = 0; a[4] = a[5] = B; a[6][termios.VMIN] = 0; a[6][termios.VTIME] = 0
termios.tcsetattr(fd, termios.TCSANOW, a); termios.tcflush(fd, termios.TCIOFLUSH)
q = collections.deque(); qbytes = 0; lock = threading.Lock(); cond = threading.Condition(lock)
st = {"in": 0, "out": 0, "dropped": 0, "dropped_bytes": 0, "maxq": 0}
def writer():
    global qbytes
    while True:
        with cond:
            while not q: cond.wait()
            c = q.popleft(); qbytes -= len(c)
        off = 0
        while off < len(c):
            piece = c[off:off + 256]; t0 = time.perf_counter()
            try: off += os.write(fd, piece)
            except BlockingIOError: time.sleep(0.005); continue
            except OSError: time.sleep(0.05); continue
            wait = len(piece) / (RATE * 0.97) - (time.perf_counter() - t0)    # pace to just under the line rate so nothing overflows inside the USB/tty buffers
            if wait > 0: time.sleep(wait)
        st["out"] += len(c)
threading.Thread(target=writer, daemon=True).start()
def report():
    t0 = time.time(); last = (0, 0)
    while True:
        time.sleep(5)
        dt = 5.0; i, o = st["in"], st["out"]
        sys.stderr.write("%s serial_tx: in %.1f kbps | out %.1f kbps | queued %d B (%.1f s) | dropped %d chunks (%d B) | max queue %.1f s\n" % (time.strftime("%T"), (i - last[0]) * 8 / dt / 1000, (o - last[1]) * 8 / dt / 1000, qbytes, qbytes / RATE, st["dropped"], st["dropped_bytes"], st["maxq"])); sys.stderr.flush()
        last = (i, o)
threading.Thread(target=report, daemon=True).start()
while True:
    d = os.read(0, 65536)
    if not d: break
    with cond:
        q.append(d); qbytes += len(d); st["in"] += len(d)
        while qbytes / RATE > MAXQ and len(q) > 1:
            x = q.popleft(); qbytes -= len(x); st["dropped"] += 1; st["dropped_bytes"] += len(x)
        st["maxq"] = max(st["maxq"], qbytes / RATE)
        cond.notify()
time.sleep(1)
