# Run the person night-student YOLO on a video; write detections (video pixel coords) and optionally an annotated mp4.
# usage: detect_video.py <video> <out_csv> [out_annotated_mp4|-] [imgsz=1280] [conf=0.30]
import sys, time
import cv2
from ultralytics import YOLO

MODEL = r".\final_model\person_26n.pt"
video, out_csv = sys.argv[1], sys.argv[2]
out_mp4 = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "-" else None
imgsz = int(sys.argv[4]) if len(sys.argv) > 4 else 1280
conf = float(sys.argv[5]) if len(sys.argv) > 5 else 0.30
BATCH = 8

model = YOLO(MODEL)
cap = cv2.VideoCapture(video)
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
frames = []
while True:
    ok, f = cap.read()
    if not ok:
        break
    frames.append(f)
H, W = frames[0].shape[:2]
print("video %dx%d, %d frames, %.2f fps | imgsz %d conf %.2f" % (W, H, len(frames), fps, imgsz, conf), flush=True)

model.predict(frames[:BATCH], imgsz=imgsz, conf=conf, verbose=False, device=0)  # warm-up (not timed)
dets = []
t0 = time.time()
for i in range(0, len(frames), BATCH):
    for r in model.predict(frames[i:i + BATCH], imgsz=imgsz, conf=conf, verbose=False, device=0):
        b = r.boxes
        dets.append([(float(x1), float(y1), float(x2), float(y2), float(s)) for (x1, y1, x2, y2), s in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy())])
dt = time.time() - t0

with open(out_csv, "w") as fh:
    fh.write("frame,x1,y1,x2,y2,score\n")
    for i, d in enumerate(dets):
        for x1, y1, x2, y2, s in d:
            fh.write("%d,%.1f,%.1f,%.1f,%.1f,%.3f\n" % (i, x1, y1, x2, y2, s))

if out_mp4:
    vw = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for f, d in zip(frames, dets):
        f = f.copy()
        for x1, y1, x2, y2, s in d:
            cv2.rectangle(f, (int(x1), int(y1)), (int(x2), int(y2)), (255, 80, 0), 1)
        vw.write(f)
    vw.release()

n = [len(d) for d in dets]
print("detections/frame mean %.1f min %d max %d | total %d | %.1f ms/frame (batch %d, GPU, includes pre/post inside ultralytics)" % (
    sum(n) / len(n), min(n), max(n), sum(n), 1000 * dt / len(frames), BATCH), flush=True)
