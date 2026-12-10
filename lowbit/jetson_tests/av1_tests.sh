#!/bin/bash
# AV1 (SVT-AV1) on the Jetson Nano: (1) preset sweep, (2) YOLO (Rust+TensorRT 640p) and a REAL-TIME AV1 encode running together.
# Needs: ~/codec_test/svtav1/Bin/Release/SvtAv1EncApp built on the Jetson, ~/codec_test/night_360x640.y4m (100 frames, 10 fps), GUI off for clean numbers.
cd ~/person_bench
SV=~/codec_test/svtav1/Bin/Release/SvtAv1EncApp; Y=~/codec_test/night_360x640.y4m; B=~/rust_pipeline/target/release/jetson_bench; E=night_n_640p_640x384.fp16.engine
R=~/person_bench/results_av1.txt; exec > >(tee -a $R) 2>&1
echo "##### START $(date) | GUI: $(systemctl is-active gdm3) | $($SV --version 2>&1 | head -1) | $(free -m | awk 'NR==2{print "RAM used "$3" MB"}')"
mkdir -p ~/codec_test/out

echo; echo "##### TEST A: SVT-AV1 preset sweep, night clip 360x640 / 10 fps / 100 frames, CBR 40 kbps, keyint 40, low delay"
for p in 5 8 10 12 13; do
  out=~/codec_test/out/av1_p$p.ivf; rm -f $out
  t0=$(date +%s.%N)
  $SV -i $Y -b $out --rc 2 --tbr 40 --keyint 40 --preset $p --pred-struct 1 --lookahead 0 > ~/codec_test/out/log_p$p.txt 2>&1
  t1=$(date +%s.%N); s=$(stat -c %s $out 2>/dev/null || echo 0)
  echo "preset $p: size=$s B -> $(echo "$s" | awk '{printf "%.1f", $1*8/10/1000}') kbps | wall $(echo "$t1 $t0" | awk '{printf "%.2f", $1-$2}') s for 100 frames = $(echo "$t1 $t0" | awk '{printf "%.1f", 100/($1-$2)}') fps (real time needs 10 fps)"
done

rt_enc() { # real-time paced AV1 encode loop at preset $1
  while true; do ffmpeg -v error -re -i $Y -f yuv4mpegpipe - 2>/dev/null | $SV -i stdin -b /dev/null --rc 2 --tbr 40 --keyint 40 --preset $1 --pred-struct 1 --lookahead 0 >/dev/null 2>&1; done; }
run() { # $1 label, $2 preset or none
  echo "=== $1"
  if [ "$2" != none ]; then rt_enc $2 & LP=$!; sleep 5; fi
  vmstat 1 > /tmp/av1_vm.txt & VP=$!
  ( while true; do free -m | awk 'NR==2{print $3, $7}'; sleep 1; done ) > /tmp/av1_mem.txt & MP=$!
  $B $E droneshot.mp4 360 640 0.3 2>&1 | grep -E "END-TO-END"
  kill $VP $MP 2>/dev/null
  if [ "$2" != none ]; then kill $LP 2>/dev/null; pkill -x SvtAv1EncApp; pkill -x ffmpeg; fi
  awk '{u+=$1; a+=$2; n++; if($1>m)m=$1} END{printf "   RAM used avg %d MB (peak %d MB), available avg %d MB", u/n, m, a/n}' /tmp/av1_mem.txt
  awk 'NR>2 && $15 ~ /^[0-9]+$/ {c+=100-$15; n++} END{printf " | CPU busy avg %.0f%% of all 4 cores\n", c/n}' /tmp/av1_vm.txt
  sleep 3
}
echo; echo "##### TEST B: YOLO (Rust, GPU preprocessing, 640p) alone vs together with a real-time AV1 encode"
run "YOLO alone" none
run "YOLO alone (repeat)" none
for p in 13 12 10 8; do run "YOLO + AV1 preset $p (real time, 40 kbps)" $p; done
pkill -x SvtAv1EncApp; pkill -x ffmpeg
echo "##### ALL DONE $(date)"
