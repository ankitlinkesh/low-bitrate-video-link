# Low Bitrate Video Link

Live video over RFD900x radios at about 100 kbps: hardware H.265 on a Jetson, rebuilt on a laptop GPU with a learned upscaler and optional frame interpolation.

## Video link

`Jetson camera -> nvv4l2h265enc -> serial -> RFD900x ~ RFD900x -> laptop bridge -> viewer`

**Throughput.** At 460800 baud serial and 200 kbps air rate, offering 180 kbps delivered only about 118 kbps. Keep the video target near 100 kbps.

**Latency**, from the camera timestamp to the frame being shown (320x180, 10 fps, 100 kbps, radios on a bench):

| Viewer setting | Median |
|---|---|
| Smoothing buffer + interpolation | 864 ms |
| Smoothing buffer only | 798 ms |
| No smoothing, no interpolation | 498 ms |

The single biggest fix was forcing FFmpeg to decode on one thread. Frame threading held about 16 frames, which is 1.6 s at 10 fps. Tools in `lowbit/latency/` stamp the capture time into H.265 SEI metadata and into a pixel strip.

## Upscaler comparison

320x180 to 1280x720 on an RTX 5070 Laptop, 60 kbps hardware-encoded football clip.

| Method | PSNR | LPIPS (lower is better) | Time per frame |
|---|---|---|---|
| Bicubic | 25.67 dB | 0.385 | - |
| Fine-tuned Real-ESRGAN compact (`run2`) | 28.53 dB | 0.292 | 8 ms |
| BasicVSR++ | 27.58 dB | 0.376 | 175 ms |
| RealBasicVSR | 27.33 dB | 0.301 | 129 ms |

One clip only. Full numbers are in `results/`.

## Run

```bash
# Jetson
PORT=/dev/ttyUSB0 BAUD=460800 LINE=46000 ./lowbit/jetson_tests/live_radio_picam.sh 100 15 320 180
# Laptop
python lowbit/live/serial_bridge.py COM9 460800 5000
python lowbit/live/live_viewer.py 127.0.0.1 5000 --fps 15
```

The viewer also needs `realesr-general-x4v3.pth` from [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) in `lowbit/models/`. `--interp` uses [RIFE](https://github.com/hzwer/Practical-RIFE) if placed in `lowbit/codec_test/src/rife/`, otherwise optical flow. Scripts that run the detector expect `final_model/person_26n.pt` from [aerial-person-detector](https://github.com/ankitlinkesh/aerial-person-detector).

## Radio use

Frequency bands and transmit power limits differ by country. Check what is allowed where you are before transmitting.

## Credits

Upscaler weights are fine-tuned from Real-ESRGAN using [VisDrone](https://github.com/VisDrone/VisDrone-Dataset) among other data. `lowbit/vsr_test/vsr_models.py` is a port of code from [MMagic](https://github.com/open-mmlab/mmagic) (Apache-2.0).

## Samples

Click a picture to open the file.

**Zoomed: fine-tuned vs stock vs BasicVSR++**

<a href="samples/compare_zoom.mp4"><img src="samples/previews/compare_zoom.jpg" width="640" alt="Zoomed: fine-tuned vs stock vs BasicVSR++"></a>

**Full frame: fine-tuned vs stock vs BasicVSR++**

<a href="samples/compare_overview.mp4"><img src="samples/previews/compare_overview.jpg" width="640" alt="Full frame: fine-tuned vs stock vs BasicVSR++"></a>

**Detections on upscaled output (640x360 input)**

<a href="samples/hw_60_A_players.png"><img src="samples/previews/hw_60_A_players.jpg" width="640" alt="Detections on upscaled output (640x360 input)"></a>

**Detections on upscaled output (320x180 input)**

<a href="samples/hw_60_B_players.png"><img src="samples/previews/hw_60_B_players.jpg" width="640" alt="Detections on upscaled output (320x180 input)"></a>

**Football reconstruction, side by side**

<a href="samples/reconstruction_side_by_side.mp4"><img src="samples/previews/reconstruction_side_by_side.jpg" width="640" alt="Football reconstruction, side by side"></a>

**Beach flight reconstruction**

<a href="samples/beach_reconstruction.mp4"><img src="samples/previews/beach_reconstruction.jpg" width="640" alt="Beach flight reconstruction"></a>

**Beach flight reconstruction, larger output**

<a href="samples/beach_reconstruction_max.mp4"><img src="samples/previews/beach_reconstruction_max.jpg" width="640" alt="Beach flight reconstruction, larger output"></a>

**Hardware vs software encode**

<a href="samples/beach_hw_vs_sw.mp4"><img src="samples/previews/beach_hw_vs_sw.jpg" width="640" alt="Hardware vs software encode"></a>

**2x2 codec and upscaler comparison**

<a href="samples/comparison_videoplayback.mp4"><img src="samples/previews/comparison_videoplayback.jpg" width="320" alt="2x2 codec and upscaler comparison"></a>

**Detector run on reconstructed video**

<a href="samples/yolo_on_reconstruction.mp4"><img src="samples/previews/yolo_on_reconstruction.jpg" width="640" alt="Detector run on reconstructed video"></a>

**First fine-tune on a football test clip**

<a href="samples/football_test_compare.mp4"><img src="samples/previews/football_test_compare.jpg" width="320" alt="First fine-tune on a football test clip"></a>

**Large vs compact upscaler, 60 kbps**

<a href="samples/big_vs_compact_60k.mp4"><img src="samples/previews/big_vs_compact_60k.jpg" width="320" alt="Large vs compact upscaler, 60 kbps"></a>

**Perceptual fine-tune, 60 kbps**

<a href="samples/perceptual_60k.mp4"><img src="samples/previews/perceptual_60k.jpg" width="320" alt="Perceptual fine-tune, 60 kbps"></a>

**Perceptual fine-tune on the beach flight**

<a href="samples/beach_perceptual_60k.mp4"><img src="samples/previews/beach_perceptual_60k.jpg" width="640" alt="Perceptual fine-tune on the beach flight"></a>

**run2 on the night clip, 41 kbps**

<a href="samples/run2_droneshot_41k.mp4"><img src="samples/previews/run2_droneshot_41k.jpg" width="320" alt="run2 on the night clip, 41 kbps"></a>

**Jetson hardware encode, night, 40 kbps**

<a href="samples/hw40_night_reconstruction.mp4"><img src="samples/previews/hw40_night_reconstruction.jpg" width="320" alt="Jetson hardware encode, night, 40 kbps"></a>

**Jetson hardware encode, beach, 60 kbps**

<a href="samples/beach_hw60_reconstruction.mp4"><img src="samples/previews/beach_hw60_reconstruction.jpg" width="640" alt="Jetson hardware encode, beach, 60 kbps"></a>

**H.265 vs AV1**

<a href="samples/turf_h265_vs_av1.mp4"><img src="samples/previews/turf_h265_vs_av1.jpg" width="640" alt="H.265 vs AV1"></a>

**Jetson H.265 vs AV1**

<a href="samples/turf_jetson_hw265_vs_av1.mp4"><img src="samples/previews/turf_jetson_hw265_vs_av1.jpg" width="640" alt="Jetson H.265 vs AV1"></a>

**10 fps to 30 fps with RIFE**

<a href="samples/interp_rife_10to30_60kbps.mp4"><img src="samples/previews/interp_rife_10to30_60kbps.jpg" width="640" alt="10 fps to 30 fps with RIFE"></a>
