#!/bin/bash
# Live transmit: Arducam (MJPEG 1280x720) -> drop to $FPS -> hardware H.265 (CBR $KBPS kbps) -> Matroska (streamable) over a TCP server on port $PORT (the laptop connects).
KBPS=${1:-60}; FPS=${2:-15}; W=${3:-640}; H=${4:-360}; PORT=${5:-5000}; SECS=${6:-0}
CMD="gst-launch-1.0 -e v4l2src device=/dev/video0 ! image/jpeg,width=1280,height=720,framerate=120/1 ! videorate drop-only=true ! image/jpeg,framerate=$FPS/1 ! jpegdec ! videoconvert ! video/x-raw,format=I420 ! nvvidconv ! video/x-raw(memory:NVMM),format=NV12,width=$W,height=$H ! nvv4l2h265enc bitrate=$((KBPS*1000)) control-rate=1 iframeinterval=$((FPS*2)) idrinterval=$((FPS*2)) insert-sps-pps=true maxperf-enable=1 ! h265parse config-interval=-1 ! video/x-h265,stream-format=hvc1,alignment=au ! matroskamux streamable=true ! tcpserversink host=0.0.0.0 port=$PORT sync=false"
echo "$(date +%T) starting: $KBPS kbps, $FPS fps, ${W}x${H}, port $PORT"
if [ "$SECS" -gt 0 ]; then timeout $SECS $CMD; else $CMD; fi
