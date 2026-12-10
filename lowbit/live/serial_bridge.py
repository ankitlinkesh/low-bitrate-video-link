# Laptop side of the radio link: reads the raw H.265 stream coming out of the RFD900x on a COM port and serves it on TCP 127.0.0.1:PORT (viewer connects there).
# No pyserial needed: uses the Windows serial API through ctypes.  Usage: python serial_bridge.py [COM9] [57600] [5000]
import ctypes, ctypes.wintypes as wt, socket, sys, threading, time, select
COM = sys.argv[1] if len(sys.argv) > 1 else "COM9"; BAUD = int(sys.argv[2]) if len(sys.argv) > 2 else 57600; PORT = int(sys.argv[3]) if len(sys.argv) > 3 else 5000
k = ctypes.windll.kernel32
k.CreateFileW.restype = wt.HANDLE
h = k.CreateFileW("\\\\.\\" + COM, 0xC0000000, 0, None, 3, 0, None)
if h in (None, wt.HANDLE(-1).value, 0xFFFFFFFF, -1): sys.exit("cannot open %s (is RFD900 Tools or another program using it?)" % COM)
class DCB(ctypes.Structure):
    _fields_ = [("DCBlength", wt.DWORD), ("BaudRate", wt.DWORD), ("flags", wt.DWORD), ("wReserved", wt.WORD), ("XonLim", wt.WORD), ("XoffLim", wt.WORD), ("ByteSize", wt.BYTE), ("Parity", wt.BYTE), ("StopBits", wt.BYTE), ("XonChar", ctypes.c_char), ("XoffChar", ctypes.c_char), ("ErrorChar", ctypes.c_char), ("EofChar", ctypes.c_char), ("EvtChar", ctypes.c_char), ("wReserved1", wt.WORD)]
d = DCB(); d.DCBlength = ctypes.sizeof(DCB); k.GetCommState(h, ctypes.byref(d)); d.BaudRate = BAUD; d.ByteSize = 8; d.Parity = 0; d.StopBits = 0; d.flags = 1  # fBinary only: no flow control
k.SetCommState(h, ctypes.byref(d))
class TO(ctypes.Structure): _fields_ = [(n, wt.DWORD) for n in ("RI", "RM", "RC", "WM", "WC")]
t = TO(20, 0, 0, 0, 0); k.SetCommTimeouts(h, ctypes.byref(t))     # return after 20 ms of silence
srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); srv.bind(("127.0.0.1", PORT)); srv.listen(2); srv.setblocking(False)
clients = []; total = 0; t0 = time.time(); last = (t0, 0); buf = ctypes.create_string_buffer(4096); n = wt.DWORD()
print("bridge: %s @ %d -> tcp://127.0.0.1:%d" % (COM, BAUD, PORT), flush=True)
while True:
    r, _, _ = select.select([srv], [], [], 0)
    if r:
        c, _ = srv.accept(); c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); clients.append(c); print("viewer connected", flush=True)
    k.ReadFile(h, buf, 4096, ctypes.byref(n), None)
    if n.value:
        data = buf.raw[:n.value]; total += n.value
        for c in list(clients):
            try: c.sendall(data)
            except Exception: clients.remove(c)
    now = time.time()
    if now - last[0] >= 5: print("%s bridge: %.1f kbps from radio (total %d B)" % (time.strftime("%T"), (total - last[1]) * 8 / (now - last[0]) / 1000, total), flush=True); last = (now, total)
