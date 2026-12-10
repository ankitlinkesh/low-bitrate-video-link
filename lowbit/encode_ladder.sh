#!/bin/bash
# Encodes the night clip at several (resolution, fps, bitrate cap) points with x265. Run on the Jetson.
# Output: ladder/r<W>x<H>_f<fps>_b<kbps>.mp4 plus ladder/sizes.txt with the ACTUAL bitrate achieved.
cd ~/person_bench && mkdir -p ladder && : > ladder/sizes.txt
for res in 180x320 270x480 360x640; do
 for fps in 5 10; do
  for kb in 20 40 80; do
   f=ladder/r${res}_f${fps}_b${kb}.mp4
   ffmpeg -y -v error -i droneshot.mp4 -vf "scale=${res/x/:}:flags=area" -r $fps -an -c:v libx265 -preset medium \
     -b:v ${kb}k -maxrate ${kb}k -bufsize $((kb*2))k -x265-params "log-level=error:keyint=$((fps*4))" -pix_fmt yuv420p $f
   dur=$(ffprobe -v error -show_entries format=duration -of csv=p=0 $f)
   echo "$f $(stat -c %s $f) $dur" >> ladder/sizes.txt
  done
 done
done
echo done
