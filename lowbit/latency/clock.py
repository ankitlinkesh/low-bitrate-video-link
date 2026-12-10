# Precise laptop wall clock, and the Jetson-minus-laptop clock offset measured over one SSH session (no clock is changed).
import ctypes, os, subprocess

class _FT(ctypes.Structure):
    _fields_ = [("lo", ctypes.c_uint32), ("hi", ctypes.c_uint32)]

def now():
    f = _FT()
    ctypes.windll.kernel32.GetSystemTimePreciseAsFileTime(ctypes.byref(f))
    return ((f.hi << 32) | f.lo) / 1e7 - 11644473600.0

def offset(host="jetson@127.0.0.1", n=60):
    """returns (offset_seconds, best_round_trip_seconds); Jetson time = laptop time + offset, error at most half the round trip"""
    key = os.path.join(os.environ["USERPROFILE"], ".ssh", "id_ed25519_jetson")
    p = subprocess.Popen(["ssh", "-i", key, "-o", "BatchMode=yes", host,
                          "python3 -u -c 'import sys,time\nfor l in iter(sys.stdin.readline, \"\"): print(repr(time.time()), flush=True)'"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    best = None
    try:
        for i in range(n + 3):
            t0 = now()
            p.stdin.write(b"x\n"); p.stdin.flush()
            line = p.stdout.readline()
            t1 = now()
            if not line:
                raise RuntimeError("clock sync: the SSH session closed")
            if i >= 3 and (best is None or t1 - t0 < best[1]):
                best = (float(line) - (t0 + t1) / 2, t1 - t0)
    finally:
        p.stdin.close(); p.wait(timeout=10)
    return best

if __name__ == "__main__":
    o, r = offset()
    print("offset %.4f s | best round trip %.1f ms" % (o, r * 1000))
