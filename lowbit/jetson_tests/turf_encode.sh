#!/bin/bash
# Turf segment (640x360, 10 fps, 100 frames): Jetson HARDWARE H.265 (nvv4l2h265enc, CBR, keyint 40) at 40/60 kbps, then SVT-AV1 preset 12 (real-time preset)
# with the target searched so its ACTUAL bitrate matches what the hardware encoder produced.
cd ~/codec_test; mkdir -p turf_out; rm -f turf_out/*; Y=~/codec_test/turf_640x360.y4m; SV=~/codec_test/svtav1/Bin/Release/SvtAv1EncApp
for kb in 40 60; do
  h=turf_out/hw_$kb.mp4; t0=$(date +%s.%N)
  ffmpeg -v error -i $Y -f rawvideo -pix_fmt yuv420p - 2>/dev/null | gst-launch-1.0 -e fdsrc blocksize=345600 ! rawvideoparse width=640 height=360 format=i420 framerate=10/1 ! nvvidconv ! 'video/x-raw(memory:NVMM),format=NV12' ! nvv4l2h265enc bitrate=$((kb*1000)) control-rate=1 iframeinterval=40 idrinterval=40 insert-sps-pps=true ! h265parse ! qtmux ! filesink location=$h > turf_out/hwlog_$kb.txt 2>&1
  t1=$(date +%s.%N); s=$(stat -c %s $h); want=$(echo $s | awk '{printf "%.1f", $1*8/10/1000}')
  echo "HW H.265 target $kb -> actual $want kbps | pipeline $(echo "$t1 $t0" | awk '{printf "%.1f", $1-$2}') s for 100 frames"
  best=""; bd=999999
  for t in 8 12 16 20 24 28 32 36 40 45 50 55 60; do
    $SV -i $Y -b turf_out/tmp.ivf --rc 2 --tbr $t --keyint 40 --preset 12 --pred-struct 1 --lookahead 0 > /dev/null 2>&1
    act=$(stat -c %s turf_out/tmp.ivf | awk '{printf "%.1f", $1*8/10/1000}'); d=$(echo "$act $want" | awk '{d=$1-$2; if(d<0)d=-d; printf "%d", d*10}')
    if [ "$d" -lt "$bd" ]; then bd=$d; best=$t; bact=$act; cp turf_out/tmp.ivf turf_out/av1p12_$kb.ivf; fi
  done
  echo "AV1 preset 12 for $kb: chose target $best -> actual $bact kbps (hardware H.265 used $want)"
done
rm -f turf_out/tmp.ivf; md5sum turf_out/*.mp4 turf_out/*.ivf; echo ENCODE_DONE
