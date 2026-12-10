#!/bin/bash
# SVT-AV1 plain-C build (COMPILE_C_ONLY=ON: no NEON/SVE) because GCC 7.5 lacks the NEON intrinsics the optimised code needs.
CM=~/tools/cmake-3.28.3-linux-aarch64/bin/cmake
cd ~/codec_test/svtav1 && rm -rf build_c2 && mkdir -p build_c2 && cd build_c2
$CM .. -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF -DBUILD_APPS=ON -DCOMPILE_C_ONLY=ON > ~/codec_test/build_c_log.txt 2>&1
make -j4 >> ~/codec_test/build_c_log.txt 2>&1
SV=$(find ~/codec_test/svtav1/build_c2 -name SvtAv1EncApp -type f | head -1)
if [ -n "$SV" ]; then mkdir -p ~/codec_test/svtav1/Bin/Release && cp "$SV" ~/codec_test/svtav1/Bin/Release/SvtAv1EncApp && echo "BUILD_C_OK $($SV --version 2>&1 | head -1)" >> ~/codec_test/build_c_log.txt; else echo "BUILD_C_FAILED" >> ~/codec_test/build_c_log.txt; fi
