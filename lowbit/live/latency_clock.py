# Glass-to-glass latency helper: shows a big running clock (seconds.milliseconds). Point the Jetson camera at this window; the live viewer then shows the camera's picture of the
# clock a little LATER. A screenshot that contains both the real clock and the clock inside the viewer gives: latency = (real clock) - (clock seen inside the viewer).
# Keys: q quit.   Each frame is drawn right after the previous one finishes, so the clock is accurate to about one screen refresh (~17 ms).
import time, numpy as np, cv2
W, H = 900, 300
cv2.namedWindow("CLOCK", cv2.WINDOW_NORMAL); cv2.resizeWindow("CLOCK", W, H); cv2.moveWindow("CLOCK", 0, 0)
while True:
    t = time.time(); s = "%02d.%03d" % (int(t) % 100, int((t % 1) * 1000))
    img = np.full((H, W, 3), 255, np.uint8)
    cv2.putText(img, s, (30, 215), cv2.FONT_HERSHEY_DUPLEX, 6.2, (0, 0, 0), 14, cv2.LINE_AA)
    cv2.imshow("CLOCK", img)
    if cv2.waitKey(1) & 0xFF == ord("q"): break
