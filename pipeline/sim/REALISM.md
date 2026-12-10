# Simulated vs real Chandra frames: spike findings (2026-12-10)

Measured from 869 cached event files (`data/cache`) and 1101 frames in 15 built sets (`data/sets`), with
`python -m pipeline.sim.realstats headers | bkg`. Pictures: `data/realstats/real_montage.png`, `sim_montage.png`.

## Biggest gaps, in order of likely effect on training

1. **Partial coverage is normal in real frames and absent in ours.** Median field coverage is 0.80. 28% of real
   frames cover under half the cutout, and 95% have some edge, gap or strip. Simulated frames are nearly always
   full, because the 256 px field sits inside one chip.
2. **Subarrays: 35% of real observations read only part of a chip** (mostly 128 of 1024 rows, also 300 and 256).
   They look like thin tilted strips (M87, Sgr A*). They are used for bright targets to cut pile-up, which is
   exactly our use case. observe.py has no subarrays.
3. **Exposure is fixed at 40 ks in fastgen. Real livetime is 1.2 to 90 ks (5-95%), median 5.5 ks.** Real counts
   per frame run from 2.6 thousand to 3.3 million (5-95%). Low-count frames, where noise dominates, are missing.
4. **Background is about 4x too high and has no spread.** Real per-pixel background, 8 bands summed, is 4.6e-7
   counts/s (median) against our 19.6e-7. Front-illuminated chips are 2.5-6e-7 and back-illuminated chips (5, 7)
   are 3x higher. Field-to-field spread is large (0 to 95e-7, 5-95%), partly real diffuse emission. The band
   shape also differs: ours rises at both ends, the measured one peaks at 1-2 keV. Uncertain, because the faint
   blocks still hold some diffuse emission on bright extended targets. A blank-field check would settle it.
5. **Frame time.** Real: 3.0-3.2 s in 65%, 0.4 s in 22%, 0.2 s in 6%. Our habits lists are close. The built
   sets store `frametime = 0`, so per-frame streak and pile-up checks against sets need the event headers.
6. **Flares are rare** in this sample: 2% of chips have a 500 s bin over 1.5x the median. Low priority.
7. **Gratings: none** in the cache (all 869 have GRATING = NONE). The downloader keeps imaging only, so grating
   arms are not needed unless the training data will include grating observations.

## Not yet measured

- Readout streak strength and direction against source brightness and frame time (the Crab montage shows
  them clearly).
- Bad columns and hot pixels per chip (from the `bpix1` files, already cached).
- PSF width against off-axis angle from point sources.

## Suggested next step

Sample the observation set-up from the real header table instead of hand-set habits: instrument, chips on,
subarray rows, frame time, livetime and roll together, per real observation. That fixes gaps 1, 2, 3 and 5 in
one change. Then set the background per chip from `bkg.csv`.

## Applied (2026-12-10, measured)

- **Blurred years explained.** The target is often far off-axis: 18% of real frames beyond 6', 7% beyond 10',
  3% beyond 15'. Blur fitted per frame (`realpsf.py`, 969 frames): median 3" at 6.5', 6" at 9.7', 11" at 14.5',
  over 20" past 15'. A visit aimed at something else in a crowded field gives a single smeared year.
  The old simulator put only ~3% of frames past 6'.
- `observe.psf_sigma_px`: off-axis term 0.1 -> 0.08 off^1.9 (old one was ~25% too wide).
- `observe.BKG`: measured level and band shape, back-illuminated chips 3x, per-observation lognormal scale.
- `observe.pointing`: whole focal plane (I and S arrays together), any set of chips on, subarray rows.
- `observe.real_setup` / `RealObserver`: each frame takes a real observation's set-up (`real_setups.csv`, 868
  rows) from one real sky region's programmes (habits differ by target), the target at a real off-axis angle on
  an active chip. Half the epochs repeat the last set-up.
- `fastgen`: real set-ups on by default (`--fixed-obs` restores 40 ks), and saves `expo` (exposure fraction) and
  `livetime` per frame plus `setups.json`.

Checks: field coverage under 0.5 for 34% of 8' fields (real 36%) and 5% of 2' fields (real 12%). Livetime median
5.6 ks. Counts per frame 1.3 thousand to 5 million in the test histories (real 2.6 thousand to 3.3 million,
5-95%). Speed: 9.7 vs 8.8 s per 4-view history on 1 worker (~10% slower).
Picture: `data/realstats/sim_montage_real.png`.

Still open: readout streak strength vs brightness, per-chip bad pixels and hot columns, flares.
Training code must now use `expo` to mask uncovered pixels (0 counts there mean "not observed").
