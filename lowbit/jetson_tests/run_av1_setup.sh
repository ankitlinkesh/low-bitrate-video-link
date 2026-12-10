#!/bin/bash
# One-shot: turn the GUI off for THIS session only (boot target is NOT changed), install a newer cmake in ~/tools (user space),
# build SVT-AV1 on the Jetson, then run the AV1 preset sweep and the YOLO + AV1 test.  Log: ~/codec_test/setup_log.txt
# Run from a text console (Ctrl+Alt+F3, log in) or from SSH -- NOT from a terminal window inside the desktop (it would die with the GUI).
if [ -n "$DISPLAY" ]; then
  echo "This looks like a terminal INSIDE the desktop. Switching the desktop off would kill this script."
  echo "Press Ctrl+Alt+F3, log in as jetson, and run:  bash ~/run_av1_setup.sh     (or run it over SSH)"; exit 1
fi
mkdir -p ~/codec_test ~/tools; LOG=~/codec_test/setup_log.txt
exec > >(tee -a $LOG) 2>&1
echo "##### $(date) start | default boot target stays: $(systemctl get-default)"
echo "Step 1/4: sudo password (asked once)"; sudo -v || { echo "sudo failed"; exit 1; }
echo "Step 2/4: stopping the desktop for this session (isolate multi-user.target)"; sudo systemctl isolate multi-user.target; sleep 4
echo "   gdm3: $(systemctl is-active gdm3)  | RAM used: $(free -m | awk 'NR==2{print $3}') MB"

echo "Step 3/4: cmake 3.28.3 (official Kitware aarch64 build) -> ~/tools, then build SVT-AV1"
cd ~/tools
CM=~/tools/cmake-3.28.3-linux-aarch64/bin/cmake
if [ ! -x $CM ]; then
  wget -q https://github.com/Kitware/CMake/releases/download/v3.28.3/cmake-3.28.3-linux-aarch64.tar.gz https://github.com/Kitware/CMake/releases/download/v3.28.3/cmake-3.28.3-SHA-256.txt || { echo "download failed"; exit 1; }
  grep "linux-aarch64.tar.gz" cmake-3.28.3-SHA-256.txt | sha256sum -c - || { echo "CHECKSUM MISMATCH - stopping"; exit 1; }
  tar xzf cmake-3.28.3-linux-aarch64.tar.gz
fi
$CM --version | head -1
[ -d ~/codec_test/svtav1 ] || { echo "~/codec_test/svtav1 missing"; exit 1; }
cd ~/codec_test/svtav1 && mkdir -p build_arm && cd build_arm
$CM .. -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF -DBUILD_DEC=OFF -DBUILD_APPS=ON 2>&1 | tail -15
echo "   (building with make -j4, can take 10-25 minutes on the Nano)"
make -j4 2>&1 | tail -15
SV=$(find ~/codec_test/svtav1 -name SvtAv1EncApp -type f | head -1)
if [ -z "$SV" ]; then echo "BUILD FAILED (see the errors above; GCC 7.5 may be too old). Nothing else will run."; exit 2; fi
mkdir -p ~/codec_test/svtav1/Bin/Release && cp "$SV" ~/codec_test/svtav1/Bin/Release/SvtAv1EncApp
echo "   built: $(~/codec_test/svtav1/Bin/Release/SvtAv1EncApp --version 2>&1 | head -1)"

echo "Step 4/4: AV1 tests (preset sweep, then YOLO + AV1 together)"
bash ~/codec_test/av1_tests.sh
echo "##### $(date) finished. Results: ~/person_bench/results_av1.txt   Log: $LOG"
echo "To bring the desktop back now:  sudo systemctl isolate graphical.target     (or just reboot)"
