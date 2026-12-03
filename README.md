# DrawPath

DrawPath follows photographed material speckles through a sequence of measured camera exposures. It retains the sensor window, original grayscale codes and independent mask for every frame. The main reports cover actual material displacement, finite strain, measured time intervals, and appropriately linked independent next-pull readings from the same specimen. The supplied samples are clearly marked procedural teaching material.

## Start

```sh
./start.sh
curl --fail http://127.0.0.1:20680/health
```

Open [the local workbench](http://127.0.0.1:20680) and choose **Open teaching sample**. The default Compose project is `drawpath-280`. It binds only to loopback and the `drawpath-280-recordings` named volume contains originals and findings. Change `DRAWPATH_HOST_PORT` and `DRAWPATH_VOLUME` before starting a second independent instance. `docker compose down` stops the service and retains the volume.

The pinned image and the Python 3.11 wheels allow offline builds. The frozen source ZIP includes a `.wheelhouse` directory so the pinned dependencies can install during `docker compose build` without network access. With a compatible installed interpreter, set `DRAWPATH_DATA` and run `python -m drawpath.web` after installing the locked dependencies. `scripts/offline_env.py` also opens the wheel-installed runtime without taking dependencies from the network.

## Inspect a specimen

| Workbench action | Original input and result |
| --- | --- |
| Native detector read | Point at the source canvas or read a segment. See the raw detector value only where actually observed. Download the original image, mask or sequence archive. |
| Fixture scale | Fit independently surveyed stable marks. A held camera marker checks the result. Shape can use translation, rigid, similarity or affine geometry. |
| Speckle quality | Show coverage, contrast, weaker image-gradient direction and strong repeated texture lags on the source frame. |
| Paired displacement | Select two exposures, track native subsets, and inspect actual target coordinates, confidence, and unavailable marks. |
| Finite strain map | Estimate finite strain in supported raw material neighborhoods and tracked faces. Trace a physical line or compare a cut window through the supported faces. |
| Material trajectories | Follow original locations with a fixed reference or the last supported frame. Keep actually qualified adjacent time intervals and record gaps or re-observations. |
| Virtual extensometers | Track both ends of original gauge lines. Read observed length, engineering and logarithmic strain and support for the strain rate. |
| Strain and load path | Compare local material strain on the actual camera timeline and read independently measured loads using clock brackets. The signed work estimate uses user-declared physical spans and only observed intervals. |
| Camera readout | Measure delay against the actual sensor row height. Inspect independent held calibration trials, native time gaps, and camera exposure-duration support. |
| Independent next pull | Keep earlier optical evidence separate from actual independent later pull results. Where recorded, compare the independent photographed endpoints with the instrument reserve at the same original physical track. |

**Material view coverage** summarizes recorded spatial coverage by frame. **Registered source view**, **Independent clock alignment**, **Fixture drift over time**, **Held displacement witnesses** and **Repeatability of material strain** expose related instrument checks. **Photographed pull span** opens the independent later image and measures the raw observed endpoints. For an end-to-end example select **Independent next pull**, choose **Measure**, check G1 accepts, G2 is rejected, and G3 needs the masked endpoint to be observed. Save the actual result, revisit it from **Saved findings**, and download its CSV or source evidence ZIP. The exported ZIP can be imported into another DrawPath instance. **Recalculate from originals** compares a fresh result to the immutable receipt.

## Original archives

A native ZIP contains `drawpath.json` with schema `drawpath-native/1`, `specimen`, `label`, `sensor`, `start_clock_ns`, `frames`, and optional `instrument_files`, `regions`, `gauges` and `fixture_markers`. `sensor` has width, height, `[x,y]` physical `pitch_mm` and the coordinates of the first detector pixel in `origin_mm`. `frames` name the original grayscale path, distinct mask, original `time_ns` and half-open sensor `roi` in `[x0,y0,x1,y1]`. The optional `exposure_ns` is the recorded integration length. Pull witnesses use role `independent pull`, and remain separate from the normal material-waveform exposure list. Pixel rows increase down the image. Clock timestamps may be decimal strings to preserve integer time resolution. JPG and other lossy representations are unsupported for original 8-bit or 16-bit grayscale pixels. Independent binary PNG masks use 0 for not observed and 255 for observed. An absent mask means all pixels in the declared original exposure were recorded.

The workbench also accepts an NPZ with unsigned `pixels` or `frames`, Boolean or 0/255 `support` or `mask`, and absolute integer `clock_ns`. Provide a JSON sidecard with physical `specimen`, `sensor.pitch_mm`, and explicit synthetic status where relevant. Optional typed `roi` and `exposure_ns` carry recorded per-frame values. The import preserves the exact uploaded NPZ in the original case archive in addition to its lossless decoded camera members. Download the recognition format reference directly from the app’s teaching case ZIP.

The supported ceiling is 160 native exposures, 600,000 points per sensor, 19.2 million original sensor cells across the sequence, and an 80 MiB original upload. A single time tracking run can evaluate up to 13,000 requested correspondences. It reports an explicit error if those limits are exceeded. Coordinate transforms are planar. Unmeasured motion, out-of-plane deformation, and unrecoverable correspondence are outside the qualified result. Finite derivatives and transported face regions use physically compatible original points and are subject to the stated neighborhood model. An independently measured later pull cannot fill an earlier empty image interval or replace a material identity.
