# Chandra archive explorer

Search every Chandra observation near any sky position, preview each full observation, and build an interactive X-ray time-lapse.

## Run it

Two servers, in two terminals, from this folder:

```powershell
.venv\Scripts\python -m uvicorn pipeline.server:app --port 8000
```

```powershell
npm --prefix web run dev
```

Then open http://localhost:5173.

## How it works

1. **Search.** `pipeline/chandra.py` queries NASA HEASARC's copy of the Chandra observation table (`chanmaster`) for observations pointed within a radius of your target. Names are resolved by the CDS Sesame service.
2. **Chip check.** For each public ACIS imaging observation it downloads the small `fov1` file (outlines of the active chips) and tests whether your coordinate lands on a chip.
3. **Preview.** Clicking a row downloads the `evt2` event file and shows the whole observation, with chips and the cutout square marked.
4. **Build.** Selected observations are cut out around your coordinate, binned into 3 energy bands, given an exposure map, and saved to `data/sets/<id>/`. The set is saved after every frame, so you can open a long build before it finishes.

Event files are cached in `data/cache/<obsid>/`, so each downloads once. They are 10 to 600 MB each. Builds download 4 files at once (the archive limits each connection to about 1.4 MB/s), and interrupted downloads resume.

## Exposure maps

`chandra.exposure_map()` works out, for every output pixel, the fraction of the observation it spent on a working detector pixel. It handles chip edges, gaps between chips, small detector windows (subarrays), bad pixels and columns, and the telescope's 16" dither, without needing CIAO. The viewer divides by it (toggle under Image).

## Frame alignment

Chandra's own pointing is accurate to about 0.5 to 1 arcsecond per observation, which shows as jitter when playing. "Align frames to each other" in the viewer runs `pipeline/align.py` (about 30 s for 245 Cas A frames):

1. Smooth each frame's counts and exposure, divide, and take the square root so bright knots don't dominate.
2. Compare with a stack of all frames, using only pixels both have well covered.
3. Find the best whole-pixel shift on half-resolution copies, refine at full resolution, then get the sub-pixel part from a parabola fit.
4. Repeat once with a stack rebuilt from the shifted frames.

Frames that match the stack poorly (correlation below 0.93) are left unshifted and flagged. These are usually observations where the target sat far from the centre of the detector and is blurred. Shifts are saved in `frames.json` and applied by the viewer while drawing.

## Boxes and light curves

Right-click the time-lapse image to put a box on a source. Drag to move it, right-click it (or select and press Delete) to remove it. Each box gets a light curve under the image: brightness per frame, divided by the box's median, with photon-noise error bars. Boxes are saved in `data/sets/<id>/regions.json` with their sky position.

Tick **ref** on sources you expect to be steady. Their error-weighted mean is the reference trend (dashed line). r shows how closely each box follows the trend of the other references.

## Fix frames

One button, **Fix frames**, does every correction that the set supports, in order:

1. Image alignment (below), if the set has none yet.
2. Fine alignment on the ref boxes.
3. Brightness evening-out: with 2 or more ref boxes, each frame is divided by the reference trend. This removes brightness errors shared by all sources, such as calibration drift. Frames where the trend is uncertain by more than 5% are left alone, because the correction would add noise.
4. Leaving blurred frames out of the stack (Frame quality, harm above 1.5).

"Apply fixes" turns all of them off and on together for comparison.

## Align on boxes and stack

"Full stack" (under View) draws total photons ÷ total exposure over every frame, summed in 64-bit floats with each frame's alignment applied.

Fine alignment uses the boxes ticked ref, which should be compact sources that don't change shape:

1. In every frame, find each box's background-subtracted centroid, re-centring until it moves less than 0.002 px. Boxes off the detector, under 90% exposed, or with under 10 net photons are skipped.
2. Each box's stack position is the error-weighted mean of its centroids mapped into the stack.
3. Fit each frame's transform by weighted least squares: shift, shift plus rotation and scale (needs 3 boxes), or full affine with stretch (needs 4). A box more than 5 sigma off is dropped. A richer model is used only when it lowers chi-squared by more than 2 per extra parameter, and rotations over 1° or scale changes over 3% are rejected as noise.
4. Repeat 3 times, then remove the median shift so the set stays on Chandra's position.

On synthetic frames this recovers known shifts to 0.014 px rms. Frames are resampled bilinearly, keeping total counts. The result is saved in `regions.json` and applied by the viewer to the time-lapse, the stack and the light curves.

## Frame quality

With ref boxes ticked, the Frame quality card scores every frame on the boxes' sources:

- **Blur**: rms radius of the box's background-subtracted photons, relative to that box's sharpest quarter of frames. Chandra frames blur mostly when the target sat far from the detector centre, where the mirror's image is wider.
- **Off**: rms distance of the box centres from their stack positions.
- **Harm**: (spread² + offset²) relative to the photon-weighted average. A stack's spread is the photon-weighted mean of each frame's spread² plus offset², so frames above 1 make point sources in the stack wider.

The card predicts the stack's point-source width for any selection. On synthetic frames, the prediction matched the true width (1.74 px predicted against 1.74 px actual). Left-out frames (`stack_exclude` in `regions.json`) only leave the stack and the all-frames average. Playback still shows them.

## Playback and in-between frames

**Real dates** places each observation at the date it was taken, so the video runs at a steady number of years per second. Playback pauses briefly on each real observation, so frames taken days apart don't flash by. **Even steps** shows one observation per step, as before. The date is drawn on the image. Between observations the label says how the frame was made, and it marks gaps over a year as a guess.

In between, **Hold** shows the earlier observation, **Fade** cross-fades, and **Motion** moves material along a measured motion field (`web/src/motion.ts`):

1. Both frames are square-rooted, which evens out photon noise, halved in resolution, and matched in overall brightness.
2. A motion field is fitted coarse-to-fine (Horn–Schunck). Any change must be explained by motion that varies smoothly, with a pull towards no motion at all. Both weights are scaled by the pair's measured photon noise, so a noisy pair needs stronger evidence to move anything.
3. Steady motion: the velocity at each point is a least-squares fit over all pairs within a few months (and under a year long), so features keep their course. Pairs over a year apart are not pooled.
4. The in-between frame carries the earlier frame forward and the later one back along that motion, and cross-fades what motion cannot explain.

Calibration on Poisson re-draws of the Vela stack: with no real motion, the field stays under 0.15 px (the first version, without the pull to stillness, invented 2.5 px). A known 2.2 px move of a 35 px region is found as about 1.8 px, so real motion is slightly underestimated. The Motion card reports the share of the change beyond photon noise that motion accounts for, and a typical speed.

Known issue: on the Vela 2010 observations, the motion arrows point outward all round the nebula's edge. That pattern depends on the frame alignment, so it is probably a registration or blur difference between observations, not real expansion.

"Video of one loop" plays once from the start and saves a WebM of the canvas, labels included.

## Repeat builds

A build reuses frames from any saved set with the same centre, cutout size and alignment mode, so building a target again only processes new observations. The search page also shows saved time-lapses within 1 arcminute of what you searched.

## Not supported yet

- HRC observations (no energy information), grating observations, and continuous-clocking (CC) mode, which gives 1-D images.
- Vignetting and chip type. The exposure map is geometric only. It does not include the mirror's falloff away from the centre, or the different sensitivity of front- and back-illuminated chips, so it is not a full flux calibration.

## Curated Vela set

`pipeline/download.py` and `pipeline/process.py` rebuild the original Vela set (`data/sets/vela-pulsar-curated`), which also corrects for the pulsar's proper motion.

## In-between model (experimental)

The model takes two observations of a field, at t=0 and t=1, and predicts the photons of any observation between them. It is trained on saved time-lapses.

Steps, all in `pipeline/ml/`:

1. `python -m pipeline.ml.epochs <set>` puts every observation on one sky grid (0.492″ pixels, 8 energy bands log-spaced from 0.5 to 8 keV). Observations less than 1.5 days apart become one epoch. Each epoch stores counts, exposure (seconds), off-axis angle, CCD and a pile-up measure in `data/ml/<set>/`.
2. `python -m pipeline.ml.score <set>` scores simple baselines (nearest, static, linear, log-linear and a deep stack). The score is the gain over "static" in bits per target photon.
3. `python -m pipeline.ml.train --name v1` trains the network. Vela and Eta Carinae are held out for testing. Checkpoints and a log go to `data/ml/runs/<name>/`.

How the network works. It predicts a correction, per pixel and band, to a linear in-between of the two endpoints. Its last layer starts at zero, so before training it equals the baseline. The loss is the Poisson likelihood of the target's real photons, given the target's own exposure map.

Different footprints are handled by masking. Each epoch's coverage comes from its exposure map. The loss counts only pixels the target covers, that are not piled up, and that at least one endpoint covers. Coverage and exposure of all three epochs are inputs, so the network can tell "no photons" from "no data".

Two scores are reported for the held-out fields. "vs_s3" compares with the 3 px baseline the network starts from. "vs_best" compares with the linear baseline at whichever smoothing suits that field best, so a network that only sharpens images scores about 0 there.

## Pulsar wind nebula simulator

`pipeline/sim/hybrid/` is an in-house GPU simulator of pulsar wind nebulae that produces synthetic Chandra data for
training. It runs special-relativistic MHD in custom CUDA kernels (compiled at run time with NVRTC through PyTorch),
with nested grids, a particle-acceleration model, and a renderer that turns the 3D state into 8 Chandra energy
bands and simulated exposures.

Bulk training data, many short histories per hour on one GPU:

```powershell
.venv\Scripts\python -m pipeline.sim.hybrid.fastgen 1000 1099 --tier fast --views 4 --years 20 --years-max 100
```

Design notes, measurements and open questions are in `pipeline/sim/hybrid/GOALS.md` and `pipeline/sim/PHYSICS.md`.
Needs an NVIDIA GPU (developed on an RTX 3090) and PyTorch with CUDA.
