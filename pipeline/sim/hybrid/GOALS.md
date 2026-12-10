# Hybrid system: goals

Written 2026-12-09. This is the target for the second pulsar-nebula generator. Every change to `pipeline/sim/hybrid/`
should move one of the goals below, or say why not.

## 1. The goal in one line

Generate random, varied, realistic pulsar wind nebulae in which every moving or glowing feature has one physical
cause, a shared flow, or is clearly labelled as an approximation.

The current generator (`pipeline/sim/sky.py`) draws its parts: torus, jets, wisps, haze, walls. They look good but
do not share a flow. The hybrid replaces drawing with one simulation. It must also look as good, or better.

## 2. The design: 2 systems plus the existing camera

| Part | Job | Status |
|---|---|---|
| 1. Backbone (flow) | One 3D MHD solver evolves the wind, the nebula, the ejecta and the surrounding gas together. Tracers mark wind material and electron cooling. | Built. Newtonian MHD, HLL, GLM cleaning, 224^3 uniform grid, 4.3 ms/step at 192^3. |
| 2. Renderer (light) | Synchrotron from the wind (local field, Doppler, cooling cut-off) and thermal X-rays from shocked gas. 8 Chandra bands. | Synchrotron built. Thermal gas: in progress. |
| Camera (existing) | `observe.py`: absorption, dust halo, blur, chip gaps, exposure, Poisson noise. | Unchanged. |

Rules for the backbone:
- Inject the wind inside the expected shock radius. Never inject a shaped jet, torus or wisp. The shock, torus,
  jets, kinks and wisps must come out of the flow.
- The surrounding world is in the same solver: clumpy ejecta, a lopsided reverse shock, dense clouds, a moving
  pulsar. Placement of clouds and clumps is an input. What the flow does with them is a result.
- One electron rule for all wind light. No separate brightness recipes for torus, jet and haze.

## 3. What should emerge (first targets)

1. Equatorial outflow and its projected torus.
2. Polar flow (jets) with broad bends and kinks.
3. Wisps: arcs moving outward, correlated with shock motion.
4. Synchrotron burn-off: the hard X-ray nebula is smaller than the soft one, without a tuned fade.
5. Environment interaction: a nebula pushed lopsided by the reverse shock, a jet splashing on a cloud, hot
   shocked ejecta glowing in soft X-rays.

Not promised: the Crab's inner-ring beads and a bright B1509-like jet tip. Porth et al. 2014 got the flow but not
the brightness. Debug rule: when a feature is missing, inspect the flow before changing the light model. A missing
jet and a dark jet are different bugs.

## 4. Random generation and mass production

- One random draw is a history: wind power and magnetisation, spin-axis tilt, stripe width, ejecta clumpiness,
  reverse-shock asymmetry, clouds, pulsar kick. Changing any of these makes a new history.
- One history gives many samples: every snapshot is an epoch, and view angle, distance, absorption, exposure and
  noise are free at render time.
- Track 2 throughput numbers: independent histories per GPU-hour, and mock observations per GPU-hour.
- Split training and validation by history, never by frame or camera seed.

## 5. Truth labels

Keep 3 labels for each feature: resolved by the flow, supplied by a sub-grid rule, and detectable in this mock
observation. Detail finer than a cell is a model prediction, not ground truth. Check features at 2 resolutions.

## 6. Go/no-go experiment

Build one Crab-like history with no drawn parts. Run it at 2 resolutions. Through `observe.py`, compare with the
current generator and held-out Chandra epochs on:
- wisp motion,
- jet-to-torus brightness,
- half-light radius versus energy.
Record GPU memory and wall time to the first usable time sequence.

Outcomes: right flow, wrong colour means improve the electron model. Features that change with grid size mean
refine locally. Good physics but slow means reuse more epochs and views per history.

## 7. Decisions so far, and where we differ from the 2 external designs

- Built in-house, no AthenaK or other external solver (user decision, 2026-12-05).
- Newtonian MHD, not relativistic, so far. The wind speed is capped at c by construction. Relativistic MHD is a
  later upgrade if Doppler and shock structure need it. (decision, measurement pending)
- Uniform 224^3 grid, not nested grids, so far. The termination shock has about 16 cells across its polar
  radius. Nested or locally refined grids are the next step for sub-Chandra detail near the pulsar.
- HLL, not HLLD, as the default: HLLD locks the jet to the grid more (measurement, SOLVER_BRIEF.md section 13).
- Axis-regular field and total-pressure reconstruction are on (SOLVER_BRIEF.md section 11).

## 8. What "done" looks like for the visual goal

A batch of random histories whose renders a person cannot tell apart, at a glance, from a Chandra gallery:
lopsided, clumpy, with thermal gas, dust halo, field sources and a moving inner nebula. Each comes with a timelapse
and a parameter card.

## 9. Progress log

**2026-12-09, first random batch (gen-0001 to gen-0007).** `generate.py` draws a wind and a messy world per seed,
runs the backbone at 224^3, and renders a hero image and a time-lapse.
- Cost per history: 68-139 s of backbone, about 30 s of rendering (measurement).
- Emerged without drawing: twisted and kinked jets, ringed tori, lopsided nebulae, and a jet splashing on a cloud
  (gen-0004). A nebula pressing on a cloud (gen-0007).
- Disk: the SATA SSDs sustain only about 10-40 MB/s (measurement). Cubes now stay in RAM for rendering, and only
  every 4th goes to disk.
- Known flaws: square-ish nebula edges at low magnetisation (gen-0005, grid imprint). The thermal gas is blurry
  and sits in a round window at the box edge (approximation). Composition is a fixed random field, not carried by
  the flow (approximation).

## 10. Next physics: the user's 3 priorities (2026-12-09)

Ordered cheapest first. Each says what it changes and how we will know it worked.

**A. Reconnection, as a measured source of fresh electrons (renderer and one tracer, about 1-2 days).**
Ideal MHD has no physical resistivity, so field annihilation happens only through numerical smearing and the
striped-zone formula. Two steps:
1. Measure it: the field energy lost per cell per step is the difference between the advected and actual B^2.
   That is the reconnection rate the solver already has. Map it.
2. Use it: where field annihilates, inject fresh electrons (reset the cooling tracer toward 0, weighted by the
   lost field energy). Label: sub-grid prescription.
Test: the equatorial termination shock, where the striped wind meets the shock, should light up in beads or arcs.
The Crab's inner ring knots (Hester et al. 2002) are the target. Porth et al. 2014 missed them with no such source.
Risk: at about 16 cells per shock radius, beads of about 4 cells sit at the grid scale. They will need local
refinement to be trusted.

**B. Re-acceleration in turbulence (tracer change, about 2-3 days).**
Today electrons only age: tau grows with B^2 dt. Add a gain term driven by the local turbulence (velocity shear or
the small-scale field), which lowers tau. Keep 2 tracers if needed: oldest and freshest electrons in a cell.
Test: X-ray size versus energy. Re-acceleration makes the hard nebula larger than pure cooling allows. The real
Crab's half-light radius versus energy is the check (calibrate.py already measures it).

**C. Relativistic MHD (new solver core, about 1-2 weeks).**
Same grid, kernels and march structure. Conserved variables change, and recovering pressure and velocity becomes
an iterative solve that must run in float64 (the main crash risk). Cap the wind Lorentz factor at about 10.
Test: the same history in Newtonian and relativistic runs. Compare the post-shock flow speed (about 0.3-0.7c in the
Crab), the jet-to-torus brightness, and the Doppler contrast between the near and far sides of the torus.
Do this after A and B, because those change the light without touching the flow.

**2026-12-09, live frames, compact storage, quick tests.**
- Time-lapse frames are now rendered from the solver state during the run: 240 frames about 1.5 months apart,
  real motion instead of a cross-fade. Cost about 0.5 s per frame (measurement).
- Cubes are stored as 8-bit plus deflate (`render.save_q`, decision without a separate test): 48-50 MB instead of
  225 MB. Every 2nd cube is kept: 537 MB per history. The spun-up float32 state (spun.pt) is kept for branching.
- `quick.py` for iteration (wall time, measured on gen-0008): renderer-only change 1.6 s plus Python start;
  branch from spun.pt and run 1 code unit (about 2 years) at 224^3 in 8.4 s; fresh spin-up at 128^3 in 6.6 s.

**2026-12-09, particle energisation law in the solver (`diss=1`).**
- Rule: an advected adiabatic-entropy tracer s_a. Where the true entropy rises above it (shocks, numerical field
  annihilation), the extra heat counts as fresh particles of age 0, and the energy-weighted age tau is diluted by
  p_a / p. One rule, no hard-coded places. CUDA matches the torch reference to 2e-6 (march and fused paths).
  Cost: 7.26 vs 6.60 ms per step at 224^3 (+10%). test_fast: all pass.
- Result on gen-0008 (2-year branch, measurement by eye): jet ends and the lobes where jets hit the surroundings
  re-brighten and harden. The inner ring is unchanged: no beads.
- Why not beads yet (guess): the wind reaches the termination shock already fresh (age 0), so the rule adds no
  contrast there. Ring structure is smooth at about 16 cells per shock radius. Next: finer cells at the shock,
  then an efficiency that depends on local shock angle and magnetisation (from published plasma simulations), then
  relativistic MHD for beaming.

**2026-12-09, efficiency rule, two particle populations, nested fine grid.**
- `diss=2`: radiating particles hold a share f of the pressure (new tracer). Dissipated heat dQ gives them eta dQ
  at age 0; the rest is cold. eta = max(exp(-sigma / sigma_c), 0.5 if the field is within 34 deg of the flow),
  after relativistic-shock plasma simulations (Sironi & Spitkovsky 2009, 2011). The unshocked wind has f = 0.
  CUDA matches torch to 9e-6. 8.9 ms per step at 224^3. 13 variables need 51 KB of shared memory: the march
  kernel switches to dynamic shared memory above 12 variables.
- sigma_c scan on gen-0008 (2-year branch): 0.01-0.03 dims the nebula, 0.3-1 lights the inner torus arc and its
  wisps. Default kept at 0.01 until tuned against the Crab; tests used 0.3.
- `nest.py`: one-way nested grid, 2x finer over [-0.5, 0.5]^3 (about 34 cells per shock radius), sub-cycled, edges
  set from the coarse grid. The renderer uses the fine grid where it exists. A 2-year nested test takes 22 s.
- Result: sharper curls and wisps inside the torus. No ring beads yet (gen-0008 is not Crab-like in view).

**2026-12-09, relativistic MHD (`rel=1`), plan item C, done in about 1 hour instead of the 1-2 week estimate.**
- Same march kernel, compile-time switch REL. Conserved D, S, tau = E - D, B, psi, D s (Del Zanna et al. 2003).
  HLL with the relativistic fast-wave bounds. Primitive recovery: safeguarded Newton in x = W - D, float32,
  bracketed in (0, GAM tau], started from the previous primitives (Mignone & McKinney 2007, paper).
- Robustness (standard in relativistic codes, approximations): Lorentz factor cap GMAX = 15. A failed recovery
  or a capped cell rebuilds u from its primitives. Tracers clamped to their physical ranges.
- Wind: Lorentz factor gamma_w = 5, same momentum flux and sigma as before, cold (p / rho = 1e-3). A warm polar
  wind accelerated itself to Lorentz factor about 10 (measurement), so it had to be cold.
- Tests (`test_rel.py`, all pass): Marti & Mueller problem 1 plateau p 1.448, v 0.714, rho 2.640 vs exact 1.448,
  0.714, 2.639 on all 3 axes. Relativistic Brio-Wu stable. Recovery from a bad guess: pressure error within
  float32 rounding / (p / tau). Newtonian path unchanged (check() and test_fast pass).
- Speed at 224^3 with diss=2: 13.4 ms per step vs 8.8 Newtonian, but a 19% longer time step, so 1.28x per unit
  of simulated time (measurement).
- Branching: `load_state` turns a Newtonian spun.pt into a relativistic state (|v| capped at 0.99). nest.py
  supports rel (interpolates primitives into the shell).
- Known: about 0.3% of cells, very light hot bubble gas, reach the cap (pushed by the heavy nebula's pressure).
  The renderer still clamps beta at 0.9 for the Doppler factor.
- Crab-like history `crab-rel-n224` (generate.py --crab, rel=1, diss=2, sigma_c 0.3): stable to t = 22, 206 s in
  all (114 s solver, 87 s for 240 live frames). Emerged: a tilted inner ring with wisps, a Doppler-brighter arc
  on the approaching side, a turbulent bubbly nebula. Nested zoom (inner_nest_zoom3.png): smooth ring, no beads
  yet (measurement by eye). Bug fixed: run() wrote spun.pt without the rel flag, so a branch converted it twice.

**2026-12-09 night (autonomous), beads: laws, renderer, resolution.**
- Renderer, relativistic emission (paper: Del Zanna et al. 2006 eq. 5): comoving |B'_perp| and the true Doppler
  factor when rel=1. Doppler speed capped at the wind Lorentz factor (faster cells are numerical hot bubbles at
  the solver cap; they showed as white speckle). Fixed per-pixel depth jitter: the line-of-sight samples are 2
  cells apart and thin sheets aliased into wood-grain stripes.
- Nesting is now multi-level (nest.py: a Nest can sit in a Nest; renderer takes a list of levels). quick.py
  `--nest 0.5 0.25 --nest-rinj 0.05` gives 4x finer cells over the shock region, about 55 cells per shock radius.
  Cost: about 55 s per code unit at 224^3 x 3 levels (measurement).
- Bead lab (`beads.py`): runs a nested branch once, renders several cooling strengths, and slices the finest level
  in the equatorial plane (pressure, Lorentz factor, fresh emission, |B|). Statistics: ring contrast (small-scale
  rms / mean of fresh emission around 0.9-1.4 R_ts, smooth m <= 2 modes removed) and bead count (peaks > 1.5 x
  median). `--spin 12` spins up a fresh Crab card with flow overrides under data/hybrid/beadscan/<name>.
- Law fix, strong-jump selection (DISS_PAR[3] = J0, decision + guess): the entropy rule had counted grid-scale
  turbulent mixing as particle acceleration, so the whole nebula was refreshed (median age 251 -> 5 in 0.5 code
  units on a branch) and the ring drowned in fog. Now only dissipation with a large jump per crossing of a 3-cell
  layer, ln J = ln(s / s_a) 3 dx / (|v| dt), counts fully (weight 0 at J0, 1 at J0^2). J0 = 10 in the Crab card.
  Result: a compact bright inner nebula with an inclined inner ellipse around a dark hole (crab-rel-J10).
- Re-acceleration law (plan item B, DISS_PAR[4] = eta_t, guess): a share eta_t of the weak dissipation (the
  turbulent cascade at the grid scale) goes to the radiating particles as fresh energy. Default 0.
- Bead scan (flow, J0 = 10, 1.5-code-unit nested branch; contrast / beads): sigma 0.05: 0.39 / 2; 0.2: 0.49 / 4;
  0.5: 0.34 / 4; 1.0: 0.53 / 4; stripe 0.05: 0.27 / 3; b_lat 0.1: 0.36 / 2 (measurement). By eye, only sigma 1
  changes the picture: the shock stops being round, ripples, and fast knots (Lorentz factor ~6) form just
  downstream on one side. This is the Komissarov-Lyutikov bead mechanism appearing on its own. The Crab card now
  uses sigma 1 (Porth et al. 2014 also need sigma ~1 at the shock).
- Second scan (sigma ~ 1): sigma 2: very turbulent, many fast knots, but almost no fresh emission (the efficiency
  exp(-sigma / sigma_c) with sigma_c 0.3 shuts acceleration off). sigma_c = 1 at sigma = 1 lights a full ring of
  fresh emission just downstream of the shock; the truth image shows an inclined torus and inner ring around a
  dark hole (measurement by eye). Gamma_w 10: contrast 0.83, 7 beads. Re-acceleration share 0.1 adds diffuse
  wisps through the outer nebula, ring unchanged. Crab card: sigma 1, diss_par [1.0, 0.5, 1000, 10, 0.05].
- Law guards: a non-finite s_a in near-empty cells made inf x 0 in the particle law (crash in the renderer);
  guarded, age capped at 1e6. Shock-crossing speed now max(|v|, sound speed) (it was |v| floored at 0.05, which
  amplified entropy noise in slow gas 200x and lit single-cell sparkles). Only pulsar-wind matter (weight s_w)
  joins the radiating population: ejecta electrons stay thermal. CUDA = torch reference (check() 1.6e-6).
- Nested recording: `generate.py --crab NAME --nest 0.5 0.25 --nest-rinj 0.05` runs the spin-up on the coarse
  grid and switches on 2 fine levels for the 10 recorded code units. 747 s per history (634 s solver, 100 s
  frames). Frames see all levels. A nested run also writes hero_zoom.png (4x on the inner nebula).
  crab-s1-nest (sigma 1): bipolar lobes from strong polar outflows (hoop stress), compact knotty inner nebula,
  thin inclined inner ring in the 4x zoom. The ring is still smooth: no beads yet.
- Generator physics=2 (default): relativistic MHD, particle law, sigma log-uniform 0.1-3, gamma_w 4-10, eta_t
  0-0.1, from a second random stream so the world and view of a seed are unchanged. `--physics 1` for the old.
- crab-s1-nest2 (fixed law): compact bright X-ray inner nebula with faint outer lobes (more Crab-like than any
  run so far). hero_zoom.png: inclined ring arc and bright knots just off the pulsar along the axis, where
  Komissarov & Lyutikov 2011 put the Crab's inner knot (Doppler-boosted flow behind the oblique shock). Some
  single-cell sparkle remains on one side.
- Random batch, physics=2 (gen-0009 to gen-0014, gen-gallery-physics2.png): 197-233 s each. Vela-like compact
  nebulae with one-sided jets (gen-0010, gen-0014), twisted tori, bipolar outflows, red thermal ejecta.
- Two-way nesting (nest.py `two_way=True`, `--two-way`): after each parent step the parent cells under a fine
  level (2-cell margin) take the 2x2x2 average of the fine conserved state; relativistic primitives too, as the
  next start guess. Stable on the Crab branch, +17% cost (102 vs 87 s per 1.5 code units). Less sparkle.
- Still open: the shock in the equatorial plane stays round and the ring smooth at sigma <= 1. Candidates for the
  beads: (1) tearing of the equatorial current sheet into plasmoids (testing stripe 0.05 / 0.03 at sigma 1);
  (2) shock variability over longer windows than 1.5 code units; (3) a perturbed wind.
- 2026-12-09 04:14 and 04:20: Windows Update restarted the PC twice (event log, MoUsoCoreWorker and
  TrustedInstaller). Not a crash and not the disk (D: 203 GB free). The two-way Crab run was lost and re-run.
- Current-sheet test (sigma 1, two-way, 2 code units): stripe 0.05 and 0.03 make the equatorial current sheets
  kink into zig-zags, but they do not tear into plasmoids (contrast 0.35 / 0.48). Not the bead mechanism at this
  resolution (measurement by eye).
- Renderer, multi-resolution ray marching (render.emit): one depth pass over the whole box, then one per nested
  level over its own box with the same sample count, so the depth spacing shrinks with the level. Samples are
  weighted by path length and counted only in their own level. Removes the dotted speckle on the ring (the depth
  spacing was 4x the finest cell). Cost: frames 235 s vs about 100 s per history with 2 nested levels.
- crab-s1-tw (sigma 1, two-way 4x nest, new renderer): 891 s. Clean inclined torus with a sharp inner ring and a
  dark central hole, twisted axial outflow filaments, faint outer lobes. Best Crab-like result so far. The ring
  is smooth: beads still open.
- 2026-12-09 speedup (measurement): nested levels now take equal sub-steps, allowing 3% over the CFL number, so
  2 + 4 sub-steps instead of 3 + 5, and the rel shell boundary converts to conserved form once per parent step.
  55 -> 43 s per code unit for [0.5, 0.25]; still finite. A 2-unit bead test is about 100 s.
- Shock watch (beads.py --watch DT): long nested run, a zoomed frame and a Doppler-weighted ring profile every DT,
  then kymograph, contact sheet and GIF. Plain wind, 4 code units: one broad Doppler patch, no moving narrow knots.
- Perturbed wind (windpert.py, beads.py --pert AMP KMAX TCORR; guess): a smooth random pattern of energy flux over
  wind directions that drifts in time, sigma kept. 30%: the torus breaks up (too strong). 10%: torus survives,
  many wisps. 5%: clean torus with several concentric wisps that move out and brief small knots near the ring,
  the closest look to the Crab's moving wisps so far. Ring contrast 0.26 / 0.33 (plain 0.29): still no bead ring.
- 2026-12-09 third nested level (8x): 352^3 cells at half 0.1964 inside the 0.25 level (cells half the size,
  covers 1.31 R_ts). nest.py two-way restriction now takes any centred level with half-size cells
  (was: half the box, same count). beads.py --nest-n sets cells per level. The relativistic kernel needs n % 32.
  First try needed 35.6 GB peak, 24.1 GB steady: over the 24 GB card, Windows spilled to RAM, 14700 s/unit.
- Memory fix (measurement): the wind template Uw was a full-grid array on every solver, used only inside the wind
  sphere. Now a cube of wn^3 cells from cell wo (kernel args wo, wn; source weight < 1e-4 outside). 24.1 -> 20.2 GB
  for the 3-level nest. Tests pass. 3 levels: 285 s per code unit (2-unit test ~10 min) vs 43 s for 2 levels.
- Watch frames still overflowed the card (render scratch on top of 20.2 GB). Second memory fix: the march kernel's
  stage 2 reads the old state only at the cell it writes, so it now updates U in place (no ping-pong buffer).
  3 levels: 16.1 GB solver, 21.2 GB peak with a render; 230 s per code unit. beads.py frees render scratch per frame.
- 8x test (3 levels, 5% wind, 2 units, 485 s): many small bright knots on and just outside the inclined ring
  that come and go within 0.1-0.2 units. Closest to the Crab's beads so far. Ring contrast mean 0.39 (4x: 0.26),
  max 0.98, up to 7 knots. No non-finite values. Open problem: the last frame (t+2.0) has a saturated bright
  blob inside the ring, and the slices show the shock dented, with slow blobs inside the free wind on one side.
  Real (wind-pert driven shock motion) or a fine-level artifact: not settled.
- 8x, 4 units (1092 s, end states saved as lvl<i>-x8L.pt): the t+2.0 blowout is an episode, not a runaway.
  Bright washed-out phases at t+2.1-2.5 and t+3.3-3.9 (ring contrast 1.2-1.6), then the ring comes back. End:
  round shock, clean ring, knots outside it. No non-finite values. Concern (guess): the 4x run with the same wind
  never fogs, so the strong-jump particle law may fire more often when finer turbulence is resolved, i.e. it
  is resolution dependent. Check: share of cells passing the J0 cut per level, 4x vs 8x, from the saved states.
- Resolution test of the particle law (restest.py; measurement): the saved 8x end state branched with and without
  the 8x level for 0.5 units, measured in the shared volume on the 0.25 level. Radiating share of shocked wind:
  0.061 -> 0.077 (8x) vs 0.061 -> 0.072 (4x), within 7%. So the law is close to resolution independent: no fix.
  Fresh emission E differs: 8x holds 1.38e-3 (+-8%), 4x falls 44% to 7.9e-4. Same particle share, so the gap is in
  p |B|^1.6: the 4x grid smears the compressed, high-field structure the 8x level holds. The 8x bright episodes
  come from the resolved flow, not the law. Whether they converge would need 16x (not feasible on 24 GB).
  Memory note: build/load temporaries must be freed (gc + empty_cache) before the 8x level runs, or it spills.
- 2026-12-09 8x is the default: generate.py --crab (DEFAULT_NEST 0.5, 0.25, 0.1964 with 224, 224, 352 cells, wind
  sphere 0.05, two-way, 5% perturbed wind; --coarse-only to switch off) and beads.py. backbone.run takes nest_n, pert.
- Optimisation session (measurements, 3-level 8x step from the saved x8L state):
  * Biggest finding: Windows sysmem fallback. When a build peak passes the 24 GB card, the driver moves arrays to
    system RAM for good, and levels run 10-200x slower without an error (the 14700 s/unit run, slow test runs).
    Build peak 35.6 -> 16.2 GB: MHDFast no longer allocates the 3 face-flux arrays the march kernel never uses
    (7 GB spike); nested setup runs on the wind cube only (identical template, checked); W0 handed over without a
    copy; prim -> cons in 32-plane slabs; checkpoints load from host memory straight into place.
    Suggest to the user: NVIDIA Control Panel, CUDA Sysmem Fallback Policy = Prefer No Sysmem Fallback for python,
    so an overflow fails loudly instead of running slowly.
  * Boundary shell: one precomputed grid_sample per side switch, then one CUDA kernel (nest._shell_set) instead of
    6 lerp + index_put per array. PyTorch GPU time per coarse step 97 -> 29 ms. Results equal to float rounding.
  * Covered parent cells skipped: blocks of a parent that a two-way child overwrites ([q+5, q+h-5)^3, the shell
    needs exact values to q+2) are not computed; they still report their signal speed so the time step is unchanged.
    0.25 level 37% less work; median pressure differences 3e-5 after 8 steps (dt rounding in turbulence).
  * Signal speed read one step late through pinned memory (rel only, speeds <= 1): no measurable gain, kept.
  * Tried, rejected: 2 blocks per SM (128 registers, shared x/y flux buffer): 1.59 vs 1.71 Gcell/s, slower from
    spills. Newton cap below 60: 20% of cells get wrong pressures at cap 12. CFL 0.4 on all levels: blows up in
    0.1 code units.
  * Result: 594 -> 581 ms per coarse step at steady state (kernel bound: the 8x level's 8 sub-steps are 458 ms,
    1.66 Gcell/s at ~63% of memory bandwidth). The real win is runs no longer falling into system RAM.
- Open: in the CFL test at 0.3, the fresh emission E jumped 130x in one 0.1-unit sample while the radiating share
  did not move: probably a few extreme cells (p |B|^1.6). Likely the source of the bright flashes. Check next.
- 2026-12-09 hot-cell spikes (measurement): a per-step hunt over 2 units found 2 kinds of single-cell spikes, both
  at internal boundaries. (1) 8-cell clumps at r 0.06, just outside the 8x wind sphere: p ~2000 (median 0.9),
  rho ~4, p / rho ~500. (2) Cells at the density floor (8.3e-4) at the termination shock, r 0.16, with p up to
  1.6e6 (p / rho ~1e9). Up to 7% of the 8x emission sat in 8 cells.
  Fix: temperature ceiling p <= TMAX rho in the relativistic finish (TMAX = 1000; guess). Chosen from the
  measured p / rho tail of the hot nebula: smooth, 99.99th percentile ~370 at 8x; a ceiling of 30 would have cut
  1.5% of the volume. Fires on ~0.00002% of cell updates. Kernel counters: sim.smax[1] failed inversions
  (~0.013% of 8x cell updates; same as before), sim.smax[2] ceiling hits (float counts, saturate at 2^24).
  Tried and rejected: falling back to the whole previous state on a failed inversion (breaks mass conservation;
  emission tripled in 0.2 units and new hot clumps grew at the 8x box edge). Kept: rel_c2p's own fallback
  (C2P_FB = 0); C2P_FB = 2 (mass-conserving) behaved the same over 0.35 units.
  test_rel runs the c2p test with the ceiling off (it is a nebula choice).
- 8x watch with the fix (2 units, 456 s): the saturated blowout frames are gone, the ring stays visible
  throughout, small bright knots remain around it (ring contrast mean 0.46, beads mean 3.6, max 6).
- 2026-12-09 formation movie (measurement): birth.py films the coarse 224 grid from wind switch-on (t=0), with a
  brightness stretch per frame. 6 units take 38 s. The ring and both jets show by t 0.6, the jets bend and kink by
  t 2.8, and the torus is settled by ~t 4. Caveat: t=0 is an old hot bubble (R_n 0.5) inside ejecta, not a newborn
  pulsar with no nebula. Usage: python pipeline/sim/hybrid/birth.py RUN DT ZOOM TAG [flow k=v ...]
- 2026-12-09 newborn start (measurement): setup() gained p_ej (ejecta pressure / p_n, default 1 = old behaviour).
  birth.py 8 0.2 1 newborn R_n=0.12 p_ej=0.01: a bubble of radius 0.12 in cold ejecta. 8 units take 49 s. The
  nebula inflates from 0.12 to ~0.6 across, lopsided (ejecta gradient and the off-centre pulsar). Polar outflow
  shows by t 1.4, a ring and kinked jets inside by t 5-8. At 224 cells the early torus is only a few cells across,
  so the first ~3 units are blurry. Next: a nested level that follows the growing nebula, or n 352 for births.
- 2026-12-09 3D viewer: viewer/export.py writes 128^3 RG8 volumes per frame (R log X-ray emissivity, G log
  density; one log scale per run), from saved cubes or a live birth run. viewer/index.html is a WebGL2 ray marcher
  (orbit, zoom, play with frame blending, cut-away plane, 4 modes, spin axis). Served by .claude/launch.json
  (pwn-viewer, python http.server on 127.0.0.1:8765). Exported: newborn (41 frames, 165 MB), crab-s1-tw (11).
- 2026-12-09 disk spike (measurement): D: (Crucial BX500 4 TB, SATA QLC, 95% full) sustains ~390 MB/s writes over
  12 GB and 460 MB/s reads. The "10-40 MB/s disk" was the level-6 deflate in write_q on one core (47 MB/s).
  write_q now uses deflate level 1 (same .npz, np.load reads it): 2.9 -> 1.4 s per cube, 48 -> 52 MB. Freeing
  space is not needed for speed.
- 2026-12-09 kernel maths pass (measurement, 8x bench 40 coarse steps from x8L: base 216 s per code unit):
  exact a2 = (GAM p + b2) / (wg + b2); flux() without 1/r and 1/gi2; signal speed only in the last stage; HLL with
  one side's F, U live at a time; c2p with reciprocals once per iteration (5 instead of 8 special-function ops; also
  removes a W^6 product that overflowed float above W ~ 2e6). All tests pass. Result 214-215 s: ~1%. 2 blocks per
  SM (128 registers, aliased 37 KB shared) 218 s. torch ops are ~5% of GPU time; the march kernel ~93%.
  Conclusion: arithmetic is not the limit; what is needs a hardware profiler (Nsight Compute).
  Runs are bit-deterministic for fixed code; any rounding change diverges cell by cell at 8x within ~40 steps
  (chaotic flow), so changes are judged by 1-step and statistical checks (means and percentiles agree to ~0.3%).
- 2026-12-09 Nsight Compute profile of the march kernel (measurement): SM throughput 41-46%, DRAM 62% (~570 GB/s),
  occupancy 16.6% (8 warps/SM), 58% of cycles with no eligible warp. Stalls per issue: wait 0.86, long scoreboard
  0.60, barrier 0.49. ~270 B DRAM traffic per cell-stage (bandwidth floor ~56% of current time). 153 registers,
  104 B local memory. Under ncu (base clocks) 2 blocks/SM (MINB 2, ALIAS 1) is ~9% faster per launch, but in real
  runs both builds give 214-219 s per code unit (noise +-2%).
  Reason: the card runs at its power cap (nvidia-smi: SW Power Cap active, 344 W of 350 W, SM 1710 of 2100 MHz).
  Faster code draws more power and the clock drops. Real levers: energy per cell (fewer DRAM bytes and
  instructions, or fewer cells and steps), or a higher power limit (max 400 W; the user's hardware setting).
- 2026-12-09 math review (external maths agent, handoff/maths-kernel.zip; report MATH_REVIEW.md in Downloads).
  Applied 3 edits: (1) Newton stop order in rel_c2p (C2P_NEW=1): a root was made a bracket end (hi = x) and the
  Newton step xn = x was then rejected as not strictly inside, so cells bisected ~20 more times. (2) Exact short
  derivative dv2/dW = -2 (v2 + SB2/W^3) / (W + B2). (3) rel_smax evaluates the isotropic bound once at
  max |v_i| (monotone in |v_n|, derivation in the report).
  Measured on the x8L state, 4 coarse steps (C2P_STAT=1 counters, smax[4:144]): Newton iterations per cell
  7.19 -> 2.26 at 8x, per-warp maximum 21.45 -> 2.85; failed inversions unchanged (~0.018%). test_rel and
  test_fast pass (c2p error 6.6e-7 -> 4.0e-7). 8x benchmark 216 -> 191-195 s per code unit (~11%).
  Equivalence: after 1 coarse step, old vs new differs exactly as much as old vs old with a 1e-7 nudge to U
  (p99 and p99.9 per field match for all 13 fields): the change is inside the chaos/rounding noise.
  Open from the review: 9-field conserved storage (32 B per cell-stage), projection-aware low-storage Heun
  (18 B), cross-shaped halo (3.25 B), 320^3 finest box (~19% less work, needs shock-envelope check).
- 2026-12-09 packed conserved storage (math review proposal 3, CPACK=1, default for relativistic march runs):
  U and U1 hold NV - 4 = 9 fields (D, S, tau, 4 tracers); B and psi live only in the primitives. In stage 2 the
  march kernel reads time-n B, psi from the old primitive array at the cell it is about to overwrite, and the
  stage's own B, psi from the cell's primitive window. MHDFast.U_full() / set_U_full() give and take all 13
  fields; save_state always writes 13 (checkpoint format unchanged); nest shell kernel takes packed u0/u1.
  Measurement: 2 levels (224^3 + half 0.5, two-way, skip on) from x8L, 5 steps, CPACK 1 vs 0: U (13 fields via
  save_state), coarse and fine W all bit-identical. test_rel and test_fast pass. Peak memory 5.04 -> 4.57 GB on
  that setup (expected saving at 8x: 2.5 GB). 8x speed benchmark pending (another GPU job was using 8 GB).
  8x measurement (40 coarse steps from x8L, same session): CPACK=1 175 s per code unit, peak 14.68 GB;
  CPACK=0 190 s per code unit, peak 17.32 GB. 8x W and coarse W bit-identical after 40 steps. 8% faster, 2.6 GB less.
- 2026-12-09 bubble-edge run "bowwall" (data/hybrid/beadscan/bowwall; measurement): Crab card with R_n 0.9, nebula
  centre at (-0.68, 0, 0) so the dense ejecta wall (chi 100) is 0.22 from the pulsar, spin axis along +x (straight at
  the wall). Coarse spin-up 12 units, then 8x branch 2 units with 5% perturbed wind (412 s). Checkpoints: spun.pt
  (t 12, coarse) and lvl0..3-x8.pt (t 14, all levels; 4.6 GB in all). No non-finite values.
  Result: by t 12 the jet has drilled a narrow tunnel through the wall to the box edge (x = 1), with dense walls
  along it; the counter-jet blows a lobe back into the bubble. No splash or bow shock against the wall at this
  wall density: the jet wins. Ring at 8x: contrast mean 0.35, beads mean 3.0, max 6 (similar to the Crab card).
  wallslice.png: slices through the spin axis at t 12 and 14. beads.watch now writes each frame to
  live-<tag>/frame_###.png and latest.png as it renders, to follow a run live.
- 2026-12-09 wide nesting (wide.py; measurement): top grid wider than the old [-1, 1] box (nest.py takes the top
  half-width from info["half"]). Phases: A = top [-4, 4] + level 2 (long, cheap: 60 units in 235 s), B = add levels
  1 and 0.5 (8 units in 165 s), C = add the 8x levels (2 units in 366 s; peak 22.0 GB with renders: render states in
  bfloat16, 256 px panels, 128 depth samples; float32 states pushed it to 27 GB and into system RAM). Checkpoints
  per phase (<phase>-lvl<i>.pt, coarsest first). Live frames: live/frame_###.png (X-ray at several scales, density
  and new-wind slices through the spin axis). render.emit samples half/bfloat16 states back to float32.
- wall045 (data/hybrid/wide/wall045): wall at 0.45 (twice bowwall's 0.22), bubble R 2 inside a box of half 4.
  The jet first splashes into a mushroom cap (t 10), then pushes a slow finger into the wall (1 unit by t 30, ~2 by
  t 60, head breaking into a plume) while the outflow peels along the wall in curling wings. Further wall: the jet
  still wins, but slowly and with sideways splash, unlike bowwall's clean tunnel. Adding 2x levels at t 60 turns
  the core turbulent within ~2 units (partly a transient while the shock re-forms at the finer wind sphere).
- 2026-12-09 environments so far were scale models: hot light ejecta in pressure balance (sound speed ~0.04 c),
  ~300x lighter than real ejecta for the wind power. snr.py replaces them with a remnant in physical units:
  Chevalier/TM99 core-envelope ejecta (n 9, E 1e51, M 3 Msun), ISM (n 1, 1e4 K, 3 uG), pulsar kick (400 km/s, 27 deg
  from the spin axis), spin-down L0 / (1 + t / tau0)^2 (3e39 erg/s, 700 yr; L = 5e38 at 1000 yr, Crab-like),
  starting PWN at 200 yr from van der Swaluw 2001 (R 0.95 code = 0.58 pc), its electrons old. Pressure unit from
  matching the code wind power (0.305, measured from the template) to L0: 9.2e-8 erg/cm^3; density unit
  1.0e-28 g/cm^3; ISM 2.3e4, ejecta core at 200 yr 4.6e5 code units. Levels: 18.3/128, 9.1/128, 4.6/128, 4/224,
  2/224, 1/224 (wind on the last; 22 pc box), 7.4 s per code unit; 2x and 8x levels added at the end age.
  Thermal colour now from physical kT = mu m_p c^2 p / rho. Spin-down via WindPert.update(t, lum).
- 2026-12-09 physical brightness (render.py, meta["phys"] + meta["units"]; snr.py turns it on): synchrotron from
  Rybicki & Lightman 6.36 (electrons: 50% of 3p in s = 2.2 from gamma 1e6, the Crab break; injected to 1e9),
  cut-off from real synchrotron losses using the tau tracer (1/gamma = 1/1e9 + sigma_T int B^2 dt / (6 pi m c)),
  thermal bremsstrahlung 2.07e-11 n_H^2 T^-1/2 E^-1 exp(-E/kT) with the line mixes on top, Wien factor below
  the tables (no leak from cold gas or cooled electrons). One brightness scale for both: their ratio is physical
  (assumptions listed in render._phys_setup). Old path (tuned k_cool, 5% thermal share) unchanged when off.
  Test on the analytic 200-yr remnant: all thermal (no fresh wind yet), from the swept-up nebula shell (~0.3 keV).
  snr.luminosity(): 0.5-8 keV synchrotron and thermal luminosities for a calibration against the Crab.
- snr.py --resume RUN/TAG --keep K (any prefix of LEVELS + FINE, wind on the last kept level), stats.jsonl per
  frame (PWN radius vs van der Swaluw, forward shock radius, PWN centre offset from the pulsar). zoom.py: fly-in
  movie of one saved state (22 pc -> inner ring). wide._rstate: bfloat16 render states built row by row, the 352
  level pooled 2x (phase C memory).
- 2026-12-09 crab1k (data/hybrid/snr/crab1k; measurement): remnant run 200 -> 1000 yr in 3259 s (8.1 s per code
  unit with frames), then 2x for 10 yr (129 s). Emerged without drawing: a kinked polar jet by 300 yr, a tilted
  torus with an inner hole, Rayleigh-Taylor fingers of ejecta hanging into the nebula from ~500 yr (the Crab's
  filament mechanism), a filamentary nebula ~5 pc across at 1000 yr.
  Checks at 1010 yr: forward shock 4.1 pc vs Truelove & McKee ~4.2 pc (R_ch 4.4 pc, t_ch 1060 yr, n = 9): pass.
  Nebula centre 0.3 pc behind the pulsar, against the kick: expected. Nebula pressure ~1e-9 erg/cm^3 (Crab ~1e-9),
  field median 35-90 uG, 220 uG in the inner 0.6 pc (Crab 100-300 uG). Thermal L_X (continuum, 0.5-8 keV)
  3.7e35 erg/s. Synchrotron L_X from first principles 1.7e35 erg/s = 3e-4 of spin-down (5.0e38): 118x below the
  Crab's ~4%. Causes: radiating share ~3.5% (particle law) and a ~2x weaker field (B^1.6). render.py phys mode
  now carries syn_cal (snr.SYN_CAL = 118, labelled calibration to the Crab). Open: the particle law's share is a
  morphology rule; an absolute electron budget (injection at the shock, L_e = eta L_sd, advected) would remove the
  calibration. The volume-equivalent radius of wind matter > 0.5 (1.3 code) understates the nebula (heavy mixing
  with filaments; the wind-matter map spans ~3.5 code): use a lower threshold or the contact surface instead.
- 2026-12-09 crab4k (data/hybrid/snr/crab4k, from crab1k/A, keep 5 = wind on the 2/224 level, 3.8 s per code unit;
  measurement): 1000 -> 4000 yr in 5694 s. Sequence seen: torus + S-jet (1500 yr), ejecta closing in (2000 yr),
  reverse-shock crush to a compact ball with 2 pc straight jets (2500 yr), jets fade (2750+ yr), relic nebula of
  old pairs stirred into the ejecta, thermal shell 15.6 pc across at 4000 yr (Sedov estimate ~17 pc for n 1: rough).
  Resolution limit (measured at 4000 yr): ambient p 3.0e-9 erg/cm^3 around the pulsar, L 6.7e37 erg/s gives a
  termination shock r_ts = sqrt(L / 4 pi c p) = 0.128 code, smaller than the wind sphere (0.167 code). So after the
  crush the compact ball is the injection sphere itself, not physics. Rule: r_inj must stay < r_ts / 2 through the
  crush, so the crushed era needs keep 7 (r_inj 0.042). Rerun crush7 (from crab1k/A, keep 7, to 3000 yr) running.
  New since: ISM density gradient (--grad-pc, --grad-dir; Blondin et al. 2001 asymmetric crush); stats PWN radius
  threshold 0.1; viewer export "snr RUN/TAG KEEP" (one volume per scale, finest level per voxel; untested).
- 2026-12-09 fastgen.py (bulk pre-training data; measurement, RTX 3090): 30-yr histories, 40 frames, 256 px.
  Old generate.py: 211 s per history (224^3, 240 frames at 512 px, q8 cubes) = 17 per hour.
  fastgen fast tier (128^3, spin-up 64^3, 4 views, 2 workers): 177 simulations / hour = 708 view samples / hour.
  std tier (160^3, spin-up 96^3): 78 / hour = 312 samples. hq (224^3, spin-up 128^3): ~37 / hour (1 worker estimate).
  Gains: coarse spin-up (backbone.run spin_n; 12 code units on 64-128^3 in 2-8 s), 256 px frames (0.12 vs 0.45 s),
  sight-line samples per tier (96 vs 160: 2.5% brightness change, 30% faster), views per simulation (~0.1 s/frame
  each), no per-frame PNGs or cubes, background saving. Workers: +10% only.
  Ruled out (measured): CFL 0.4 and 0.45 blow up in 3 code units; Newton cap 60 -> 6 no speed change; march z-slab
  tz 8/16/32 no gain; batching/parallel runs cannot speed the solver, which fills the GPU at 128^3 already
  (~6e8 cell-steps/s at 128, 160, 224). Nsight Compute: march kernel at 16.7% occupancy (1 block/SM: 150 registers,
  51 KB shared), DRAM 60%, latency-bound. Next kernel lever: cut registers / shared memory to get 2 blocks per SM
  (an earlier 2-block attempt spilled and was slower), or fewer variables per cell.
  Output: ~63 MB per 4-view history compressed (~11 GB per hour at the fast tier). Open: faint vertical stripes in
  the thermal background in some std-tier views (seen in montage; cause not checked).
- 2026-12-09 solver maths round 2 (measured, 224^3, gen-0014 spun state, 11.0 ms/step baseline). All kept as
  switches, defaults unchanged:
  * VL2 integrator (mhd_cuda.INTEG = "vl2"; first-order predictor kernel ORD1, then PLM corrector; march third
    coefficient cL): 10.7 ms/step (-3%), 11x fewer failed inversions, but NOT stable above CFL 0.3 either (0.4 blew
    up), and it changes the particle law's output: total X-ray rate at 30 yr 3-8x lower than RK2 on seeds 1012, 1013
    (the dissipation detector depends on the stage structure). Not a drop-in; would need recalibration.
  * 128-thread march blocks (MARCH_TY = 4): bitwise-identical results, 12.6-13.1 ms/step (slower: halo overhead
    outweighs the occupancy gain). Shared flux buffer / 2 blocks per SM at 256 threads: 11.6 / 12.4 ms (slower).
  * Feature cost: particle law (2 extra variables) +10%; total-pressure reconstruction is off in relativistic mode.
  * Newtonian on the same setup: 9.0 ms/step but 717 vs 372 steps per code unit (signals not capped at c): 6.5 vs
    4.1 s per code unit. The relativistic solver is the cheaper one.
  Conclusion: the march kernel is near its floor for this scheme. Remaining big levers change the scheme (e.g. a
  one-pass MUSCL-Hancock predictor, ~1.3-1.5x guess, multi-hour, needs particle-law recalibration) or the grid.
- 2026-12-10 MUSCL-Hancock integrator (mhd_cuda.INTEG = "mh", fastgen default now). Predictor kernel mh_pred: each
  cell advances half a step with the flux difference of its own MC face states (no Riemann solver), then c2p -> W*
  (falls back to W^n on a bad inversion). Corrector: the march kernel with MH = 1, face states W* +/- slope(W^n)/2,
  one HLL per face, U += dt L. Measured (224^3, gen-0014 spun state): 8.9 vs 11.2 ms/step (1.25x); predictor 2.0 ms
  (memory-bound, 92% DRAM), corrector ~6.9 ms (shared flux buffer on for MH only; W* carried along z in registers).
  Stable at CFL 0.3 (CFL limit unchanged). bfloat16 storage of W* - W^n (MH_BF) gave < 1%: off.
  Accuracy (seed 1013, 30 yr): at 224^3 RK2 and MH agree (total X-ray rate within 0.94-1.19x, same polar column).
  At 160^3 MH stays near that answer (0.89x) while RK2 is 4-7x too bright with a puffed diffuse nebula. So the RK2
  brightness at the cheap tiers was a resolution artefact, and the earlier VL2 "3-8x lower" was VL2 being closer
  to the converged answer, not wrong. RK2 itself moves 1.4-1.8x between CFL 0.29 and 0.3 (chaotic brightness).
  Images: data/hybrid/integ_mh/compare.png, resolution.png.
  fastgen fast tier, 8 seeds, 4 views, 2 workers: 177 vs 141 per hour. Solver time per history -20%; rendering the
  160 frames (19-22 s) is now the larger cost at this tier.
- 2026-12-10 rendering speed (fastgen, measured on seed 3000, fast tier, 4 views):
  * render.HybridSky.emit: the whole-box pass is one fused CUDA kernel (EMIT_SRC; one thread per sky pixel, manual
    trilinear sampling equal to grid_sample, all 16 bands in registers; the state interleaved 12 floats per cell).
    37.5 -> 1.3 ms per view, same output to 2e-7 (synchrotron and thermal, phys on and off). render.FUSED_EMIT =
    False gives the torch path, which nested levels still use.
  * observe.observe_torch: the 56 blur calls per frame batched into 3 grouped convolutions (observe.BATCHED_BLUR):
    18.9 -> 9.7 ms, expected counts bitwise identical.
  * fastgen arrays written with deflate level 1 (render.write_q): 10.9 s -> ~5 s of CPU per history, files 9% bigger.
  * History 17.2 -> 10.7 s (1 worker). Batch: 2 workers 269/h, 3 278-340/h, 4 387/h, 6 366/h (12 seeds): default 4.
  * Found: the same seed and code do not repeat exactly run to run (last-frame rate differs ~30-60%); the flow is
    chaotic and some GPU step is not bitwise deterministic (source not found yet). Dataset seeds reproduce the
    draws, not the exact frames.
- 2026-12-10 repeatability and nesting fixes (measured):
  * MH race: with float32 W*, the predictor wrote into MHDFast.W1 through a reference taken at build time; refresh()
    swaps Wb and W1, so after set_U_full + W() (every spin-up) it wrote into the array it read. Runs did not repeat
    (fastgen last-frame rate 30-60% apart). Fixed (W1 looked up per step). Now: solver and whole fastgen histories
    bit-identical run to run. The 160^3 vs 224^3 accuracy comparison came out the same after the fix.
  * Nested two-way restriction order (nest.Nest.step): coarse-first put a level's interior into its parent before
    the next finer level was restricted into it. Now finest first, after all levels stepped.
  * Skipping covered blocks (MHDFast.skip) is only exact on the top grid: a nested parent takes 2^k sub-steps per
    restriction and its frozen covered cells leaked past the 2-cell margin (7-level Crab: every level differed after
    one top step, skip on vs off). Now top grid only; skip on/off bit-identical on all 7 levels for RK2 and MH.
    Skipping saved < 2% here anyway.
  * MH now runs with skipping (nested runs): 7-level Crab 1310 vs ~1590 ms per top step for RK2 (1.2x).
  * Fused renderer extended to nested levels: 7-level Crab zoom 400-560 ms -> 11-24 ms per render (18-57x).
- 2026-12-10 why the default draw looks cloudy, and a young preset (measured on seed 3000, std, then 4 seeds):
  * No thermal light or calm surroundings alone barely changed it. Shock sigma decides: 0.88 turbulent and wispy,
    0.1 or 0.3 ordered (inclined torus around a compact core). The default physics-2 draw spans sigma 0.1-3 (log),
    so ~80% of runs are in the turbulent range. Stronger cooling (4 vs 0.19) pulls X-rays in towards the shock.
    Pictures: data/hybrid/cloudtest.png, cloudtest2.png, cloudtest3.png, young_preset.png.
  * generate.draw(preset="young") / fastgen --preset young: bubble 5-6.5 shock radii (was 2-3.5), calm
    surroundings, no clouds, thermal share 0-5%, sigma 0.05-0.2, cooling 1.5-4. EXPERIMENTAL: the bubble edge glows
    as bright shells or lobes (cooling 10 and sigma 0.3 did not remove it; cause open: field piling up at the wall
    is a guess), and the std-tier core is blocky (use hq). No clear jets yet in the tested seeds.
- 2026-12-10 mid tier (fastgen --tier mid), autonomous session:
  * fastgen 128^3 top grid + 3 two-way nested levels (half 0.5/0.25/0.125, 128^3 each: 2x/4x/8x), new preset
    "physical" (nebula 10-14 shock radii, generate._physical; the mid tier uses it by default). backbone.run
    nest_settle lets the levels grow their shock before frame 0. Shock radius ~26 cells on the finest level
    (fast tier ~10). Time: 34-36 s per 26-yr history, 1 view, 40 frames (fast tier ~20 s, nested Crab ~2600 s).
  * New scorer simcalib.py: calibrate.py's real-Crab statistics on fastgen truth frames (ideal photon noise,
    pulsar blanked like the piled-up real one). Seed 3000:
        real Crab        wisp 0.100  ps_slope -3.70  hard_sd 0.163  r50/R_ts 2.2  var(0.3-1.5 yr) 0.12
        young std        wisp 2.07   ps_slope -2.87  hard_sd 0.137  r50/R_ts 0.9  var 0.07
        mid (drawn)      wisp 0.105  ps_slope -3.26  hard_sd 0.285  r50/R_ts 3.0  var 0.46
        mid calm s0.1    wisp 0.209  ps_slope -3.57  hard_sd 0.037  r50/R_ts 1.0  var 0.55
        mid calm s1      wisp 0.138  ps_slope -3.10  hard_sd 0.034  r50/R_ts 2.1  var 0.65
    Texture and power spectrum now match the real Crab; size is close. Main gap: year-to-year change 4-5x too
    high (the whole nebula churns). Pictures: data/hybrid/mid_v1.png, mid_v2.png (sigma), mid_v3.png (calm).
  * Why the mid tier flickers 4x too much (seed 3000, year-to-year rms change on 0.15 R_ts blocks, real Crab
    0.08-0.11 at 0.5-5 R_ts; sim 0.46/0.51/0.30 at 0.5-1.5/1.5-3/3-5 R_ts):
      - not a start-up transient (same in both halves; settling 80 R_ts/c instead of 12 changed nothing)
      - shock size steady (+-5%); flow 2-10x faster than Kennel-Coroniti beyond the shock, mostly non-radial
      - column of p B^Gamma s_w D^(Gamma+1) on the finest level changes only 14% per 0.67 yr
      - Doppler off: 0.31; radiating share off: 0.43; both off: 0.27. No spectral cut-off (e_ts 1e5): 0.12/0.12/0.06
      - cut-off scale e_ts/k^2 over 70x, and a lognormal E_cut spread per cell (render.AGE_SPREAD, 0.3/0.6 dex):
        0.42-0.48. So the X-rays trace freshly energised plasma (tau ~ 0) that comes and goes in turbulent streams;
        the cell's single energy-weighted age makes it binary. Open: an advected survival tracer, or calmer flow.
      - sigma 0.01-3 and calm surroundings do not fix it (0.4-0.9). crab_card at mid tier (preset "crab"): 0.6-0.9.
- 2026-12-10 why the Crab has no X-ray jet (saved 9-level crab1k8x, age 1014 yr):
  * The flow makes one: polar outflow ~0.4c, axis pressure 3.6-4.3x the equator's at 1.5-5 R_ts. The emission
    model hides it: particle age tau on the axis 2e3-7e3 vs 0.008-0.04 in the equator (gamma ~1.6e3 vs 5.7e8 in
    physical units), so the axis emits no X-rays. Not the particle law or Doppler (variants: crab_emission_variants.png).
  * Capping the age makes a jet appear to the lower left, where the real Crab's is (crab_age_cap.png).
  * render.REACC (years, physical-unit renders only): in-place re-acceleration ceiling, tau_eff = tau tc/(tau+tc),
    tc = REACC B^2. Jet appears for 0.6-20 yr alike (crab_reacc.png); default 20 yr. Not used in fastgen: with its
    unitless cooling scale it switched cooling off (r50 5.2 R_ts, hardness gradient +0.68).
  * Still off: the torus is less dominant than in the real Crab once the jet and outer nebula light up; a
    counter-jet lobe to the upper right is as bright as the jet (real: much fainter).
- 2026-12-10 moving Crab (snrmovie.py, crab1k8x/C forward 20 yr, 81 frames, REACC 20 yr): 1869 s (93 s per year).
  The jet lights up and wobbles: by +5-15 yr it dominates the image (too bright against the torus), by +20 yr the
  torus is back. Scores: wisp 0.090 (real 0.100), ps_slope -3.31 (-3.70), r50 28.8" (31.2"), var_in/out
  0.41/0.53 (real 0.09/0.11). So the 9-level physical Crab flickers 4-5x too much as well: not a mid-tier issue.
  Output: data/hybrid/realistic/crab1k8x-move (truth_timelapse.mp4, replay_crab-pulsar_v0.mp4; the replay holds
  the last frame after +20 yr).
- 2026-12-10 render.REACC_COOL (fastgen, re-acceleration within N cooling times at B_ref), mid seed 3000:
        N        r50/R_ts  hard_grad  var_in  var_out
        off      2.97      -0.43      0.49    0.30
        10       3.65      -0.45      0.36    0.14
        3        5.19      +0.48      0.10    0.04
        1        5.21      +0.63      0.07    0.04      real Crab: 2.23  -0.21  0.09  0.11
  A trade-off, not a fix: the flicker goes only when old plasma lights up, which makes the nebula too big and
  harder outside. The real Crab is compact, softer outside and steady at once, so its fresh plasma must sit in a
  steadier structure (the torus) than ours. Left off (default 0). Next lever: the flow near the shock.
