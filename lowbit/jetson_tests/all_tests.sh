#!/bin/bash
# Camera-free Jetson test run (GUI off). Each test runs alone; results go to ~/person_bench/results_all.txt
cd ~/person_bench
R=results_all.txt; B=~/rust_pipeline/target/release/jetson_bench
exec > >(tee -a $R) 2>&1
echo "##### START $(date) | GUI: $(systemctl is-active gdm3) | $(free -m | awk 'NR==2{print "RAM used "$3" MB, available "$7" MB"}') | $(nvpmodel -q 2>/dev/null | tail -1)"

echo; echo "##### TEST 1: detector benchmark on droneshot.mp4 (250 frames, 720x1280 source), conf 0.30"
for cfg in "640p_640x384 360 640" "1280x736 720 1280" "1080p_1920x1088 1080 1920"; do
  set -- $cfg
  echo "--- Rust, GPU preprocessing, $1 (frame resized to ${2}x${3}), run 1"
  $B night_n_$1.fp16.engine droneshot.mp4 $2 $3 0.30 2>&1 | grep -E "preprocessing|frames |END-TO-END"
  echo "--- Rust, GPU preprocessing, $1, run 2"
  $B night_n_$1.fp16.engine droneshot.mp4 $2 $3 0.30 2>&1 | grep -E "END-TO-END"
done
echo "--- Rust, CPU preprocessing, 640p"
VP_PRE=cpu $B night_n_640p_640x384.fp16.engine droneshot.mp4 360 640 0.30 2>&1 | grep -E "preprocessing|frames |END-TO-END"
echo "--- Python (OpenCV + TensorRT), 640p"
python3 video_bench.py night_n_640p_640x384.fp16.engine droneshot.mp4 360 640 0.30 2>&1 | grep -E "frames |END-TO-END"
echo "--- Python (OpenCV + TensorRT), 720p"
python3 video_bench.py night_n_1280x736.fp16.engine droneshot.mp4 720 1280 0.30 2>&1 | grep -E "frames |END-TO-END"

echo; echo "##### TEST 2: hardware H.265 encoder (nvv4l2h265enc, CBR) on droneshot.mp4 -> 360x640, 10 fps, keyint 40"
mkdir -p hw_night; rm -f hw_night/*
for kb in 20 40 80; do
  out=hw_night/hw${kb}.mp4
  t0=$(date +%s.%N)
  ffmpeg -v error -i droneshot.mp4 -vf "scale=360:640:flags=area,fps=10" -f rawvideo -pix_fmt yuv420p - 2>hw_night/ff$kb.txt | \
  gst-launch-1.0 -e fdsrc blocksize=345600 ! rawvideoparse width=360 height=640 format=i420 framerate=10/1 \
    ! nvvidconv ! 'video/x-raw(memory:NVMM),format=NV12' \
    ! nvv4l2h265enc bitrate=$((kb*1000)) control-rate=1 iframeinterval=40 idrinterval=40 insert-sps-pps=true \
    ! h265parse ! qtmux ! filesink location=$out > hw_night/log$kb.txt 2>&1
  t1=$(date +%s.%N)
  s=$(stat -c %s $out 2>/dev/null || echo 0); d=$(ffprobe -v error -show_entries format=duration -of csv=p=0 $out 2>/dev/null)
  echo "target ${kb} kbps: size=$s bytes duration=${d}s -> actual $(echo "$s ${d:-1}" | awk '{printf "%.1f", $1*8/$2/1000}') kbps (overshoot $(echo "$s ${d:-1} $kb" | awk '{printf "%+.1f", ($1*8/$2/1000/$3-1)*100}')%) | pipeline wall $(echo "$t1 $t0" | awk '{printf "%.1f", $1-$2}') s for a ${d}s clip"
  ffprobe -v error -select_streams v:0 -show_entries packet=size,flags -of csv=p=0 $out 2>/dev/null | awk -F, -v kb=$kb '{ if ($2 ~ /K/) {k++; ks+=$1; if($1>km)km=$1} else {p++; ps+=$1; if($1>pm)pm=$1} } END{printf "   frames: %d keyframes (avg %d B, max %d B), %d other (avg %d B, max %d B)\n", k, (k?ks/k:0), km, p, (p?ps/p:0), pm}'
done

echo; echo "##### TEST 3: concurrency (detector alone vs with real-time encoder), par_test.sh"
bash par_test.sh 2>&1
echo; echo "##### TEST 4: RAM of each piece, ram_test.sh"
bash ram_test.sh 2>&1
echo; echo "##### ALL DONE $(date)"
