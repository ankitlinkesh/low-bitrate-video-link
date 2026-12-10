#!/bin/bash
# Live transmit over the radio: Arducam (MJPEG 1280x720) -> $FPS -> hardware H.265 (CBR $KBPS kbps) -> raw Annex-B H.265 (SPS/PPS before every keyframe) -> serial_tx.py -> ESP32 bridge -> RFD900x.
KBPS=${1:-40}; FPS=${2:-15}; W=${3:-320}; H=${4:-180}; SECS=${5:-0}; MAXQ=${6:-2.0}
echo "$(date +%T) starting radio tx: $KBPS kbps, $FPS fps, ${W}x${H}" >&2
[ "$SECS" -gt 0 ] && LIM="timeout $SECS" || LIM=""
$LIM gst-launch-1.0 -q -e v4l2src device=/dev/video0 ! image/jpeg,width=1280,height=720,framerate=120/1 ! videorate drop-only=true ! image/jpeg,framerate=$FPS/1 \
  ! jpegdec ! videoconvert ! video/x-raw,format=I420 ! nvvidconv ! "video/x-raw(memory:NVMM),format=NV12,width=$W,height=$H" \
  ! nvv4l2h265enc bitrate=$((KBPS*1000)) control-rate=1 iframeinterval=$((FPS*2)) idrinterval=$((FPS*2)) insert-sps-pps=true maxperf-enable=1 \
  ! h265parse config-interval=-1 ! video/x-h265,stream-format=byte-stream,alignment=au ! fdsink fd=1 sync=false \
  | python3 $HOME/codec_test/serial_tx.py /dev/ttyUSB0 115200 5760 $MAXQ
