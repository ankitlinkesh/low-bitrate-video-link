#!/usr/bin/env python3
# Reads a Matroska stream on stdin and serves it on a TCP port with TCP_NODELAY (no small-packet batching).
# The stream header (everything before the first Cluster) is kept and sent first to every new client.
import os, socket, sys, select
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); srv.bind(("0.0.0.0", PORT)); srv.listen(2); srv.setblocking(False)
CLUSTER = b"\x1f\x43\xb6\x75"
header = None; pending = b""; clients = []; waiting = []

def send(c, data):
    try: c.sendall(data); return True
    except Exception:
        try: c.close()
        except Exception: pass
        return False

while True:
    r, _, _ = select.select([0, srv], [], [], 1.0)
    if srv in r:
        c, _ = srv.accept(); c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if header is None: waiting.append(c)
        elif send(c, header): clients.append(c)
    if 0 in r:
        d = os.read(0, 65536)
        if not d: break
        if header is None:
            pending += d; i = pending.find(CLUSTER)
            if i < 0: continue
            header = pending[:i]; d = pending[i:]; pending = b""
            for c in waiting:
                if send(c, header): clients.append(c)
            waiting = []
        for c in list(clients):
            if not send(c, d): clients.remove(c)
