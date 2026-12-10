# Physics of the pulsar wind nebula simulator, from first principles to what Chandra sees

This file derives the numbers the simulator uses (`pipeline/sim/sky.py`, `pipeline/sim/observe.py`,
`pipeline/sim/spectra.py`). Each section ends with what Chandra would measure and where the code uses it.
Units: cgs unless stated. 1 pc = 3.086e18 cm. c = 3.0e10 cm/s. 1 light-year = 0.3066 pc.

Reference objects:

| | Edot (erg/s) | distance | 1" is | c on the sky |
|---|---|---|---|---|
| Crab | 4.6e38 | 2.0 kpc | 0.0097 pc | 31.6"/yr |
| Vela | 6.9e36 | 287 pc | 0.0014 pc | 220"/yr |
| B1509-58 | 1.8e37 | 5.2 kpc | 0.025 pc | 12.2"/yr |

Chandra pixels are 0.492". So a feature moving at c crosses 64 Crab pixels or 450 Vela pixels a year.

---

## 1. Where the wind stops: the termination shock

The pulsar wind carries energy Edot outward at nearly c. Its momentum flux at radius r is
Edot / (4 pi r^2 c). It stops where that equals the nebula's pressure P:

    r_TS = sqrt(Edot / (4 pi c P))

Behind the shock, field and particles share the pressure. Equipartition (B^2 / 8 pi = P / 2) gives

    B_eq = sqrt(4 pi P) = sqrt(Edot / (c r_TS^2))

| | r_TS | P (dyn/cm^2) | B_eq | flow time r_TS / v | light crossing r_TS / c |
|---|---|---|---|---|---|
| Crab | 0.15 pc (15.5") | 5.7e-9 | 268 uG | 1.0 yr | 0.49 yr |
| Vela | 0.029 pc (20.8") | 2.3e-9 | 169 uG | 0.21 yr | 0.095 yr |

**Observable.** The inner ring sits at r_TS. Structures there change on the flow time: about a year in the
Crab, about 2.5 months in Vela. Vela changes 5x faster in years but looks 7x bigger, so per pixel per epoch
both show similar motion.

**Code.** `PWN.__init__` computes `B_eq` from the drawn shock radius and Edot. The working field is
`B_neb = B_eq x U(0.25, 0.65)`. Kennel and Coroniti's low-magnetisation flow puts the field below equipartition
near the shock.

## 2. The flow behind the shock decelerates as r^-2

Kennel and Coroniti (1984) treat the shocked wind as steady, spherical and weakly magnetised (sigma << 1).
Particle conservation gives n v r^2 = constant. Pressure stays nearly constant, so n is nearly constant, and

    v(r) = v0 (r_TS / r)^2,   v0 ~ c/3 just behind the shock.

A parcel's position follows from dr/dt = v0 r_TS^2 / r^2:

    r(t)^3 = r_TS^3 + 3 v0 r_TS^2 t

A frozen-in toroidal field obeys r v B = constant. With v ~ r^-2 the field grows as B ~ r until it reaches
equipartition.

**Worked example, Crab** (r_TS = 0.15 pc, v0 = 0.5c):

| time after launch | radius |
|---|---|
| 0.5 yr | 0.20 pc |
| 1 yr | 0.24 pc |
| 2 yr | 0.29 pc |
| 5 yr | 0.38 pc |

**Observable.** Wisps leave the inner ring fast and slow down. A constant-speed wisp model would put them
at the torus (0.4 pc) in under 2 years. The decelerating law takes about 5 years. Because the field grows
outward, emissivity (proportional to B^Gamma at fixed density, section 3) rises along the way. This is why
the torus is brighter than the zone between it and the inner ring.

**Code.** Wisps use `r^3 = R_ts^3 + 3 v0 R_ts^2 t` with fade time set by the travel time to the torus. Each
point's brightness includes `(r / R_ts)^Gamma`, capped at 3^Gamma, against a dissipation fade.
Doppler boosting uses the local fluid speed `beta (R_ts / r)^2`. The ridge (pattern) speed is a separate
draw from the fluid speed, because a bright ridge is where flow is compressed, not a parcel of plasma.

## 3. What synchrotron brightness depends on

For electrons with N(gamma) = K gamma^-p in a field B, the emissivity at frequency nu is

    j_nu ~ K B_perp^((p+1)/2) nu^(-(p-1)/2)

The photon index is Gamma = (p+1)/2. So at any fixed photon energy

    brightness ~ K B^Gamma,   spectral shape set by p alone.

Three consequences that are easy to miss:

1. **Field changes are colourless.** Raising B by 41% doubles the brightness when Gamma = 2, in every band,
   with the same slope. A knot can flare with no colour change and no new particles.
2. **A field reversal is invisible.** Flipping B keeps |B_perp| and the polarisation angle. Magnetic
   reconnection sites can be dark, while the light appears where accelerated particles meet a strong
   field downstream.
3. **Gamma links brightness to field.** A Crab feature (Gamma ~ 2) brightens as B^2. A Vela feature
   (Gamma ~ 1.5) brightens as B^1.5 for the same compression.

**Code.** Jet zones and bead flares change brightness through B and keep their spectrum (sections 5 and 7).

## 4. Synchrotron cooling and the colour of the nebula

An electron radiating photons of energy E in field B has Lorentz factor gamma = sqrt(E / (0.29 x 1.5 hbar
e B / m_e c)) and loses its energy in

    t_syn = 6 pi m_e c / (sigma_T B^2 gamma)  ~  55 yr (B / 100 uG)^(-3/2) (E / 1 keV)^(-1/2)

| B | t_syn at 1 keV | t_syn at 8 keV |
|---|---|---|
| 100 uG | 55 yr | 19 yr |
| 300 uG | 10.6 yr | 3.8 yr |
| 1 mG | 1.7 yr | 0.6 yr |

**Cooling break with radius.** Electrons reach radius r after a flow time t(r) (section 2, plus a slow
outer zone). Those that radiate above

    E_b(r) = (t1 / t(r))^2 keV,   t1 = t_syn at 1 keV,

have already lost their energy. Locally the spectrum is a power law cut off at E_b. The local slope of
E^-Gamma exp(-E / E_b) is Gamma + E / E_b. At the 0.5-8 keV band's log-centre (2 keV):

    Delta Gamma(r) = 2 keV / E_b(r)

**Bright regions are softer.** E_b scales as B^-3 at fixed age while brightness scales as B^Gamma. So in
the cooled zone the brightest patches are also the softest. In the young zone colour does not track
brightness.

**Size against energy.** Setting t(r) = t_syn(E):

- Kennel-Coroniti flow with B ~ r: r^3 ~ r^(-3/2) E^(-1/2), so R ~ E^(-1/9).
- Constant field: R ~ E^(-1/6).
- Diffusion (r^2 ~ D t): R ~ E^(-1/4).

From 1 to 8 keV the nebula shrinks by 21%, 29% or 41%. NuSTAR and Chandra see the Crab shrink with energy,
so this sets which transport law to use.

**Flares are colourless on Chandra's timescales unless B is above ~1 mG.** At 300 uG, cooling in 0.5-8 keV
takes years. A flare that fades in weeks must fade by expansion, a falling field or changing Doppler factor.
All of those keep the spectral slope. Only milligauss knots (the Crab's gamma-ray flare sites) cool fast
enough to redden within a season. This matches the Crab's April 2011 flare: gamma rays rose 30x, Chandra
saw no significant X-ray change.

**Code.** `PWN._flow_time(r)` (Kennel-Coroniti to `r_m`, then `v_floor`) and `PWN._dgam(r, dlnB)`
(Delta Gamma = 2 / E_b, capped at 1.6). Used by the haze voxels (with dlnB from the same turbulence that
sets their brightness), tori and wisps. Vela gets a slower outer flow (`v_floor` 0.005-0.03c) because its
compact nebula sits inside a remnant whose reverse shock has already crushed the old nebula. Its electrons
linger, so they cool.

**Result against real Chandra stacks** (pipeline.sim.calibrate; hard_sd = spread of hardness ratio,
hard_grad = its slope with radius):

| | real Crab | sim Crab before | sim Crab after |
|---|---|---|---|
| hard_sd | 0.163 | 0.06-0.10 | 0.08-0.26 |
| hard_grad | -0.21 | -0.04 to -0.19 | -0.12 to -0.40 |

The old hand-tuned gradient was too weak. The physics gradient brackets the real one with no tuning.

## 5. Compression flares and expansion fades

Squeeze a knot of tangled field and relativistic electrons by volume factor C = V0 / V. Flux freezing gives
B ~ C^(2/3). Adiabatic compression gives gamma ~ C^(1/3) and K ~ C^((p+2)/3). Then

| quantity | scaling | C = 1.2, p = 2.2 |
|---|---|---|
| size | C^(-1/3) | 6% smaller |
| peak surface brightness | C^((2p+2)/3) | +48% |
| total flux | C^(2p/3) | +31% |
| cutoff frequency | B gamma^2 ~ C^(4/3) | +28% |

Expansion runs the same law backwards: flux ~ R^(-2p). With p = 3, doubling a knot's radius cuts its flux
64x. So knots fade fast once they leave the pressure that holds them.

**Observable.** Brighter knots are slightly smaller. Telescope blur (0.5" core) hides most of that. The
colour holds steady unless the cutoff lies inside 0.5-8 keV.

**Code.** Bead flares are compressions: flux factor F from the burst clock, C = F^(3/2p), width x C^(-1/3).

## 6. Light travel time

A parcel launched at time tau at speed beta c, at angle theta to our line of sight, is seen at

    T - tau = (s / beta c)(1 - beta cos theta),   beta_app = beta sin theta / (1 - beta cos theta)

Two knots at 0.7c, 60 degrees from the line of sight on opposite sides, appear to move at 0.93c and 0.45c.

**Jets.** The sprinkler uses `t - s / v_app` with s the projected distance and v_app the apparent speed
above. That already includes the light-travel factor, so it is applied once.

**Rings.** A change in the wind reaches every part of a ring at once in the pulsar's frame. We see the
near edge first. With phi = 0 at the near edge:

    T(phi) - T_near = (R sin zeta / c)(1 - cos phi)

| | R | zeta | near-to-far delay |
|---|---|---|---|
| Vela | 21.25" = 0.030 pc | 63.6 deg | 63 days |
| Crab inner ring | 0.15 pc | 63 deg | 0.87 yr |

A single pulse looks like a bright patch that appears at the near edge, splits into two patches running
round both sides, and rejoins at the far edge. The ring does not move. Independent bead flares do not
follow this cosine ordering, so the timing separates the two.

**Wisps.** The same delay applies. One wisp launched all round at once looks further out, and faster, on
the near side.

**Code.** `PWN._pulse` (coherent pulses, a few per decade, weeks long) is evaluated at `t - (z_near - z)/c`
per ring point. Wisps place each point at `r(age + r z / c)`.

**Engine changes.** When PSR B0540-69's spin-down rate rose 36%, its nebula brightened 32% over years
while the pulsar stayed steady. `PWN._engine` gives 15% of nebulae one such step. The ring answers over 2
light-crossing times and the haze over its flow time.

## 7. Jets: local instabilities, steady total

A jet of radius R_jet and Alfven speed v_A responds locally in t_A = R_jet / v_A. The flow takes
L / v to cross the whole jet. For B1509-58 the flow time is about 80 years at 0.5c, while t_A is
1.3-2 years (Gaensler et al. 2006, DeLaney et al. 2006). So a stretch halfway out can pinch or kink on its
own clock, unconnected to the base.

A pinch raises B by (1 + d). Brightness goes as (1 + d)^Gamma (section 3). The total jet power is set by the
pulsar and stays steady. B1509's jet went from 4 bright clumps (2000) to 2 (2003) with constant flux.

**Code.** Each jet has 2-5 zones. Each has a compression d(t) and a sideways kink, both on 2-8 t_A
clocks, drifting slowly outward. Brightness is redistributed, not added: the profile is renormalised to the
same total. "Confined" archetypes (B1509-like) get 1.6x stronger zones.

## 8. What the telescope adds

**Contamination.** A layer builds up on the ACIS filter and absorbs soft X-rays. Both the Crab and Vela
spectra are steady, so the drift in each band's share of counts measures it. Fitted depth at 0.67 keV:

| year | 2002 | 2006 | 2010.7 | 2014 | 2016.3 | 2022.4 | 2025 |
|---|---|---|---|---|---|---|---|
| tau0 | 0.05 | 0.27 | 0.45 | 0.71 | 1.18 | 2.5 | 2.7 |

By 2025 the 0.5-0.7 keV band keeps about 3% of its launch response. The old model kept 15%. This is
the largest colour change in the real data, bigger than any sky effect. Code: `spectra.soft_gain`.

**Static-sky control.** `python -m pipeline.sim.make --static` freezes the sky and runs the usual
observing setup. Any change between its epochs comes from the telescope. First result: one static Crab
showed 0.155 short-lag variability, 4x the real Crab's total of 0.037. The cause was the schedule changing
instrument, aim and frame time between visits a week apart. Real monitoring campaigns keep one setup.
After fixing that (setup per campaign, roll drifting smoothly), static Crabs show 0.03-0.05. That is the
instrument floor. The remaining sky variability is now 0.06-0.08 total against 0.037 real.

Instrument floor by cause, from single changes to one static Crab sky:

| change | variability |
|---|---|
| new photons only | 0.004-0.04 (alignment residual 0.15 px, bad columns) |
| roll +8 deg | 0.047 |
| aim moved 0.3' | 0.041 |
| ACIS-S to ACIS-I | 0.020 |
| frame time 0.2 to 0.5 s (pile-up) | 0.100 |

## 9. Open questions

- The Crab inner X-ray knot: Rudy et al. (2015) limit F_knot / F_pulsar < 0.0022. The simulator now
  keeps the Crab knot under that limit. Other nebulae keep a minor knot.
- Vela's two arcs: stacked equal rings (Ng & Romani fit) stay the default. The coplanar alternative predicts
  arc separation growing toward the wings: dY(X) = cos zeta [sqrt(R2^2 - X^2) - sqrt(R1^2 - X^2)]. Not yet
  tested against the photons.
- A moving knot and two fixed knots trading brightness give the same centroid. Only a mid-way broadening
  w^2 = sigma^2 + f(1 - f)(x2 - x1)^2 separates them. `pipeline/sim/knot_test.py` renders both.

## 10. Fine texture: turbulence stretches the field into ribbons

The thin, brush-like lines round a nebula's torus are not dust. At 1 keV and above, interstellar dust
barely absorbs or scatters. They are places where the magnetic field is strong.

Flux freezing: in a perfectly conducting plasma, B / rho grows as a fluid element is stretched along B.
Turbulence stretches elements exponentially (at the eddy turnover rate), so the field folds into
ribbons and sheets that are long along B and thin across it. With an ordered field B0 comparable to the
turbulent speed (in Alfven units), eddies are elongated along B0, k_par ~ k_perp^(2/3) L^(-1/3)
(Goldreich and Sridhar 1995). Synchrotron emissivity at fixed photon energy goes as
j ~ K |B_perp|^Gamma (section 3), Gamma ~ 1.5-2, so the ribbons dominate the light.

Model (`pipeline/sim/mhd3d.py`): incompressible MHD in a periodic box, pseudo-spectral, 128^3 on the GPU,
forced at the largest scales. Tests: an Alfven wave oscillates at k B0 to 0.01%, ideal energy is
conserved to 2e-6 over one time unit. Library runs with B0 = 0.5 (curled filaments) and 1.5 (long
streaks along the field).

Mapping onto a nebula (`pipeline/sim/turb.py`): the box's mean-field axis is laid along the azimuth round
the spin axis (the nebular field is toroidal). The box side is L = 0.8-1.5 R2. The box advances in time
at v_t / u_rms * 2 pi / L per year, with v_t = (0.5-1.5) v_floor. Haze brightness is env * |B_perp|^Gamma,
and cooling colour uses the local field: E_b ~ B^-3 (section 4), so bright ribbons are softer once
electrons are old.

**No visible repeats (texture bombing).** The library box is periodic with side L, about 1.2x the
torus size. Read directly, it repeated every L outward and along the axis, which showed as regular
stripes and concentric rings in large haze. Boxes laid round the axis also stretched with radius, which
showed as swirls. Now space (varpi, z) is cut into tiles of side L, and each tile reads the box at its
own random offset. Tile k from the axis has m = round(2 pi (k + 1/2) / 2.5) boxes round it, so eddies
keep the same 2.5x azimuthal stretch at every radius. Four tilings, shifted by half a tile, blend with
weights sin^2 x sin^2. These sum to 1 and vanish on each tiling's own seams. Only the turbulent part is
rescaled, by 1 / sqrt(sum w^2), because independent fields add in variance. The ordered mean field is
the same in every tile. Rescaling it as well put a faint grid back and raised hard_sd from 0.225 to
0.237. With the fix, the real-Crab statistics on seeds 900-903 are wisp 0.147, ps_slope -4.74,
hard_sd 0.220, hard_grad -0.29, r50 19.7" and var 0.065 / 0.112. That matches or slightly beats the
direct read. Cost: 4 lookups per point, so a Crab frame takes 0.50 s instead of 0.30 s on the RTX 3090.
Comparison image: `data/ml/journey/haze-stripes-zoom.png`.

## 11. A jet meeting dense gas

A light jet (density ratio eta = rho_jet / rho_gas << 1) that meets dense gas is not stopped dead.
- At an angle it is deflected along the surface by an oblique shock.
- Head-on it splits and spreads sideways into a cocoon of backflow.
- Its sides are Kelvin-Helmholtz unstable. For a vortex sheet with speed jump dv the growth rate is
  sigma = k dv sqrt(eta) / (1 + eta). The shortest waves grow first and roll up into vortices that mix
  jet and gas.
- A dense clump (density contrast chi) hit by a shock of speed v_s is crushed in
  t_cc = chi^(1/2) r_c / v_s and torn apart in a few t_cc (Klein, McKee and Colella 1994).
- Shocked gas heats to kT = (3/16) mu m_p v_s^2 and emits thermal X-rays. RCW 89 next to PSR B1509-58
  is this case.

Model (`pipeline/sim/hydro2d.py`): 2D Euler equations, MUSCL-Hancock with an HLLC solver, on the GPU.
Passive scalars carry the jet share, a weak in-plane field (flux function A, carried unchanged by each
fluid element) and the cloud share. Test: Sod shock tube, density error 0.15% (L1) at 400 cells.
Limits: Newtonian, not relativistic; 2D slab, not 3D; the field does not push back.

## 12. Field angle, shock flicker and where X-ray electrons start

Three effects from relativistic MHD models (Del Zanna et al. 2006, Camus et al. 2009, Porth et al. 2013,
Olmi et al. 2016). The paper comparison is in `data/ml/journey/PAPERS-pwn-effects.md`.

**Field angle.** Synchrotron emissivity goes as |B' x n'|^Gamma, the comoving field across the line of
sight. For a toroidal field B along the ring tangent t, with radial flow so beta . B = 0:

    |B' x n'|^2 = (B / gamma)^2 (1 - D^2 (t . n)^2),   D = 1 / (gamma (1 - beta . n))

The torus therefore fades at the ends of its long axis, where the field runs along our sight line, and
brightens on its near and far edges. Only the ordered share b_order (0.5-0.9) of the field follows
this. The rest is tangled and looks the same from every side. Applied to tori, beads and wisps. Each
torus keeps its total flux, so the effect moves light around the ring without changing the total.

**Shock flicker.** The termination shock's size wanders by ts_amp = 3-10%. A slow quasi-periodic part
runs on 2-6 light-crossing times, about 1-2 yr for the Crab, with faster noise on 0.3-2 crossing
times. Rings feel it damped as (R_ts / R)^2 and delayed by light travel. Wisps are shed when the shock
moves fast. Birth rate goes as 0.2 + (dX/dt)^2, with the same mean count as before. In Crab seed 0, the
shock moves 1.5x faster than average at wisp births.

**Where X-ray electrons start.** High-sigma shocks barely accelerate particles, so in 75% of nebulae
only the striped wind injects them. That is the zone within +-alpha of the equator, weighted
1 - chi_alpha (Porth et al. 2013 recipe B). Two consequences:
- The polar flow carries fewer X-ray electrons. Knot and jet shares scale by k_pol, from 0.25 at small
  alpha to about 1 at large alpha. The floor of 0.25 stands for striped streamlines that still reach
  the axis and make a faint sprite.
- X-ray wisps appear only once the flow has carried electrons out by about 0.3-0.6 R_ts. This matches
  the missing Crab X-ray wisps within about 6" (Olmi et al. 2016).

**Code.** `PWN._papers_setup`, `_bgeo`, `ts_x`, `_polar_share`. Everything is drawn from its own
generator after all other choices, so earlier choices for every seed are unchanged. The exception is
wisp timing, which is remapped by the flicker.

**Result against the real Crab** (`pipeline.sim.calibrate`). The same 4 seeds (900-903) were built
before and after the change, so the only difference is the code. Values are means over the 4 sets.

| | real Crab | before | after |
|---|---|---|---|
| wisp (texture) | 0.100 | 0.156 | 0.148 |
| ps_slope | -3.70 | -4.89 | -4.71 |
| hard_sd | 0.163 | 0.224 | 0.225 |
| hard_grad | -0.21 | -0.29 | -0.30 |
| r50 (arcsec) | 31.2 | 20.4 | 19.8 |
| var 0.02-0.3 yr | 0.037 | 0.064 | 0.063 |
| var 0.3-1.5 yr | 0.120 | 0.109 | 0.110 |

Texture and power-spectrum slope moved toward the real values. Everything else stayed within the
seed-to-seed spread. The remaining gaps were there before this change:
- The simulated Crab is too compact (r50 is 2/3 of real).
- It is too smooth on small scales.
- Its colour is too patchy.
- It varies 1.7x too much on lags under 0.3 yr.

The sets are in `data/ml/journey/calib-2026-12/`, outside the folder the trainer reads.

## 13. Age: how big and how powerful a nebula is

Generic nebulae now have a history: supernova energy, ejecta mass, gas density, pulsar spin-down and
age (`pipeline/sim/evolve.py`, from Olmi & Bucciantini 2023, eqs 1-3 and 9-12).

- Spin-down: L(t) = L0 (1 + t / tau0)^(-(n+1)/(n-1)), braking index n = 2-3, tau0 = 200-5000 yr.
- Remnant clock: t_ch = Esn^-1/2 Mej^5/6 rho^-1/3. Mej is 3-15 Msun, gas 0.03-2 per cm^3.
- Nebula radius in free expansion follows the Bandiera et al. 2023 fit (eq 10). It goes as t^1.2 early.
- The reverse shock reaches the nebula at t_begrev (eq 11), typically 1-2 t_ch.
- Termination shock: the wind's ram pressure L / (4 pi c r^2) equals the nebula pressure. The thin-shell
  energy equation gives that pressure as 4 pi P R^4 = integral of L R dt. The equatorial radius is
  0.825 of the result, because the wind carries its energy as sin^2 of the angle from the spin axis.

Checks (run `python -m pipeline.sim.evolve`):

| check | value | target |
|---|---|---|
| implosion time, 6 Msun, 1e51 erg, n = 1 | 4520 yr | about 5000 yr (paper) |
| t_ch ratio for twice the ejecta mass | 1.78 | 1.8 (paper) |
| eq 10 over eq 9 at t = 0.05 tau0 | 1.04 | 1 |
| Crab-like radius at 970 yr | 2.1 pc | 1.5-2.5 pc |
| Crab-like R_ts / R_pwn | 0.073 | 0.083 (Porth et al. 2013 estimate) |
| t_begrev / t_ch at L0 tau0 = 1e48 erg | 1.38 | 1-2 (paper) |

**How it is used.** For kind "pwn", torus-jet and confined nebulae draw an age before reverberation.
Their termination shock sets the torus radius, at about 2.6 R_ts as in the Crab, and the jet lengths
follow. Edot is L(age), so the field and cooling (section 4) follow too. Crushed nebulae draw an age
of 1-3 t_begrev, and their size stays drawn as before. No closed form covers that phase. Ages run from
about 130 to 3800 yr (5th-95th percentile). Edot runs from 1e35.9 to 1e38.6 erg/s, median 1e37.5.

**Burn-off dims the haze.** Old electrons do not just redden the haze, they remove its X-ray light.
At radius r the spectrum is cut off above E_b = (t1 / t(r))^2 keV, so the 0.5-8 keV light keeps only
the band integral of E^-G exp(-E / E_b) over that of E^-G. The haze share uses this at 1.5 R2 and the
outer nebula at 3 R2. The floor is 3%, and the shares are renormalised. Across seeds 0-15 the mean
fields run 7-440 uG. Survival is 0.66-1.0 for the haze and 0.03-1.0 for the outer nebula. The young,
strong-field ones (about 200-300 yr old, 300-440 uG) lose their outer nebula. This applies only to the
age-driven nebulae, because the Crab, Vela and B1509 shares were calibrated on real data that already
include it.

**Bow shocks.** The standoff distance is d0 = sqrt(L / (4 pi c rho v^2)). Edot is 1e34.5-1e37 erg/s,
biased high like the bow shocks Chandra detects. Gas is 0.003-1 per cm^3. About a quarter of heads are
under 1.5 px, so Chandra would not resolve them.

**Not changed.** The Crab, Vela and B1509 templates keep their measured values. Their images are
identical before and after. Generic and bow-shock seeds now give different nebulae than before.

## 14. Fluid jets in every nebula

All outer jets can now be 3D fluid sims (`SIM_JET3D`, on by default). Confined nebulae keep their dense-gas
jet. Every other jet runs in free mode. Cost per sky on the RTX 3090 is 10-28 s for both jets.

Four things were needed:
- **Cells no finer than 0.25 px.** Chandra's blur is about 1 px. Finer cells cost up to 10x and showed
  nothing.
- **A sky year is at most half a box crossing.** A nearby jet at 0.5c crosses its box about twice a
  year, which needs about 1e5 steps over 36 years. Above the cap the jet changes more slowly than in
  reality, by up to 5x in tests. `info["slow"]` records the factor.
- **Burn-off along the jet.** The jet tracer s decays as exp(-t / tau), with tau = 0.7-2 box crossings.
  Without it, old jet gas carried back in the cocoon fills the box, and the whole box glows. Confined
  jets keep s.
- **A stiffer jet stands in for the magnetic pinch.** With density ratio 0.7, Mach 2 and a 5 deg nozzle
  swing, the jet flaps and spreads to an rms width of about 20 cells within 1.5 crossings, in a box 48
  cells wide each side. Real jets stay narrow because of hoop stress, which this solver lacks. With
  density ratio 2-10, Mach 4-10 and a swing of at most 3 deg, the rms width is 6-11 cells after 3
  crossings, with jet radius about 5 cells.

**Still missing.** Sim jets are narrow but nearly straight. Drawn jets bend and whip, from the nozzle's
history and the wind of the surrounding nebula. In the sim box the gas around the jet is still, so
nothing bends it. The coarse nebula flow (next step) is meant to supply that crosswind. The jet light
total matches the drawn jets within 2-15% (`data/ml/journey/alljets-zoom.png`).

## 15. A coarse 3D flow of the whole nebula

**Result.** Every nebula with sim jets now runs one coarse 3D hydro sim of the whole nebula,
`pipeline/sim/nebflow.py`. It takes about 3 s per sky on one GPU, using 96^3 cells and about 4000 steps.
Its velocity field carries the haze texture and gives each jet sim a crosswind. Frame render time is
unchanged, at about 0.8 s.

**What is in the box.** The box covers the haze box. One cell is 5-7 sky pixels for a Crab-like sky.
- Nebula gas: density 1, pressure 0.2, so the sound speed is 0.58 c, as for a relativistic gas.
- Ejecta: outside the haze envelope's ellipsoid, density 30-300 times higher at the same pressure. It holds
  the nebula in. The haze centre is often off the pulsar, so the flow is lopsided.
- Wind: inside R_inj of the pulsar, reset every step. It is radial at speed c, with density proportional to
  (sin^2 theta + 0.1) / r^2, so most energy goes out near the equator (Porth et al. 2013). The equatorial
  ram pressure equals the nebula pressure at R_ts.
- Jets: two cylinders along the spin axis, reset every step, at the drawn jet speed. Each carries 3-10% of
  the wind power, at matched pressure.

Code units: speed 1 = c and length 1 = one cell, so one year is px_per_yr(c) / dx code time. The flow
runs in real time, with no slow-down factor.

**Haze carried by the flow.** A reference map xi(x, t) records where the gas now at x was when the map
started. It is advected semi-Lagrangian on the flow grid, and the texture is read at xi instead of x.
Shear stretches a map over time, so it resets every T_r = 6-12 years. Two maps offset by half a period
cross-fade with trapezoid weights that sum to 1. Each map ramps in over its first 1/8 period and out at
1/2-5/8. The two blend in log |B_perp|^2, and only 25% of frames need both read. The emission envelope
stays fixed; only the fine texture moves.

Measured displacement of the haze texture at 2015, over one map age (env > 0.1 of peak):

| sky | median px | 95th pct px | R2 px |
|---|---|---|---|
| crab 0 | 4.4 | 13.3 | 75 |
| vela 0 | 15.5 | 38.9 | 58 |
| pwn 1 | 1.4 | 6.5 | 58 |
| pwn 3 | 11.8 | 25.3 | 17 |

The largest motions are along the jets. Gas pushed out along the axis drags haze lines with it
(`data/ml/journey/nebflow-zoom.png`, Vela row).

**Crosswind for the jet sims.** The flow across each jet's axis, averaged over its outer length, is
recorded per year. In jet-box units a crosswind v_c (units of c) is v_c / beta_j x v_j. The jet box's
ambient gas (tracer s < 1/2) relaxes toward it over a third of a crossing.

**Finding: the crosswind is weak.** It is 1-2% of the jet speed on the Crab test sky, because the
nebula gas round the jets moves at about 0.01 c. Ram pressure that weak bends a jet with radius of
curvature about eta (v_j / v_c)^2 jet radii, far longer than the box. So the sim jets stay nearly
straight. Strong bends like Vela's outer jet most likely come from the magnetic kink instability, which
this hydro solver cannot produce.

**Not included.** Magnetic hoop stress, which collimates the real flow along the axis. Relativistic
effects. The termination shock's own structure, which spans only 1-3 cells here.

**Crab calibration (4 skies, seeds 900-903, against crab-pulsar-20261206-024641).** Means, before (texture
fix, drawn jets) and after (3D jets in every nebula plus the nebula flow):

| metric | real | before | after |
|---|---|---|---|
| wisp | 0.100 | 0.147 | 0.147 |
| ps_slope | -3.70 | -4.74 | -4.75 |
| hard_sd | 0.163 | 0.220 | 0.218 |
| r50 (") | 31.2 | 19.7 | 19.6 |
| hard_grad | -0.21 | -0.29 | -0.28 |
| var 0.02-0.3 yr | 0.037 | 0.065 | 0.065 |
| var 0.3-1.5 yr | 0.120 | 0.112 | 0.112 |

No metric moves by more than 1-3%. The changes are real in the images but too local for these whole-nebula
numbers. The old gaps remain: r50 is 2/3 of real, and short-lag variability is 1.7x real.

## 16. Measuring the torus against the real Crab

**Why.** The whole-nebula metrics (section 12) cannot tell whether the torus stands out. The torus
looked like cloud, so `pipeline/sim/torus_metrics.py` now measures it, the same way on the real stack
and on sims. It averages brightness in deprojected rings, with the jets masked. Geometry: for the real
Crab, Ng & Romani 2004 Table 1 (r = 41.33", zeta = 63.0 deg, psi = 126.3 deg). A free geometry fit
drifted to r = 47" and zeta = 50 deg, so it is not used. Sims are measured at their true geometry.

**Real Crab (57 epochs):** ring against haze at 1.25 R 1.36, inner ring bump 1.24, width 0.29 R,
variation round the ring 0.38 (bright side 3.5x the faint side, one smooth swing), clumpiness after
removing m <= 2 trends 0.047. No dark gap just inside the torus.

**Fixed, each by measurement:**
- Torus size. A cap at 0.25 of the half-field held every Crab at 29". The cap is now 0.4, and the Crab
  takes the measured 41.33" (+-5%, scaled by distance).
- Inner ring share x0.4: bump 1.69 -> 1.27-1.33 (real 1.24).
- No gaps in the Crab torus, which is continuous.

**Not fixed.** Ring against haze 2.45 (real 1.36), variation round the ring 0.81 (0.38), clumpiness
0.29 (0.047), on noiseless 8-epoch renders of seeds 900-903. Tested and ruled out as main causes:
texture contrast on the ring, ring harmonics m >= 3, gaps, ring share (down to 30%), the haze box
margin. Ring flow speed and field order reduce the variation only at values below the published 0.55c.
The sim's ring brightness is one narrow Doppler peak (bright/faint 13x), the real one a broad swing
(3.5x). Likely causes still to test: the haze's radial profile (real haze at 1.5 R is twice ours), and
wisps that are strongly one-sided at the torus radius.

Profile plot: `data/ml/journey/torus-profile-real-vs-sim.png`.

**Field-line haze fitted to the real Crab (SIM_HAZE=lines, still opt-in).** A component breakdown at the
torus radius showed the drawn ring giving 74% of the light, the haze 21%. Fitted against the real profile:
haze share x1.85, beads x0.3, wisps x0.5; newborn loops carry 0.8-1.6x the mean field (was 2-4x) at
8-20 a year (was 20-50). Ruled out: shell size, even seeding, slower cooling (3x made it worse).

On noisy calibration stacks (seeds 900-903), means:

| metric | real | texture haze, before size fix | field-line haze, now |
|---|---|---|---|
| r50 (") | 31.2 | 19.6 | 32.2 |
| wisp | 0.100 | 0.147 | 0.110 |
| ps_slope | -3.70 | -4.75 | -4.41 |
| hard_sd | 0.163 | 0.218 | 0.233 |
| hard_grad | -0.21 | -0.28 | -0.36 |
| var 0.02-0.3 yr | 0.037 | 0.065 | 0.089 |
| var 0.3-1.5 yr | 0.120 | 0.112 | 0.176 |
| torus c_out | 1.36 | 1.97 | 2.04 |
| torus inner | 1.24 | 1.69 | 1.42 |
| torus width | 0.29 | 0.32 | 0.28 |
| torus az_cv | 0.38 | 0.75 | 0.57 |
| torus az_clump | 0.047 | 0.23 | 0.18 |

Better: size, wisps, power-spectrum slope, inner ring, variation round the ring. Worse: hardness spread
and gradient, short- and mid-lag variability. Nearby nebulae (Vela) show individual loops as a tangle of
strands (data/ml/journey/lines-haze-vs-real.png): too few loops for their pixel scale.

## 17. Optimisation run (2026-12-08)

**Result.** One Vela sky (vela 0, field-line haze, RTX 3090) went from 65 s to about 25 s: build 48 -> ~20 s,
25 frames 13 -> 4 s, observation 3 -> 1.5 s. Skies with big jets gained most (Vela 501 build 83 -> ~35 s).
Every change below was timed, and every change that can move the picture was checked against the real
Crab torus profile (section 16, 8 paired seeds 900-907, profile error with its seed-to-seed standard error)
or, for jets, by convergence against the jets' own seed-to-seed spread.

**Same output, faster:**
- Wind and jet reset in the flow touched all 885k cells x 7 variables a step (~150 MB, as much as the solver
  kernel). Now only the ~200 masked cells. Flow step 0.70 -> 0.36 ms.
- Wind stirring and its reset state computed only on the masked cells.
- Kernel z-run length picked per grid: whole waves of blocks (96^3: 48 planes, one wave, 0.34 -> 0.28 ms a
  step). Bit-identical results.
- Solver steps in whole CUDA-graph blocks with no end-of-substep check: the check every 8 steps ran ~4 empty
  (dt = 0) steps a substep, ~20% of solver time (flow and jets).
- Flow loop pipelined: the CPU plans substep i + 1 while the GPU runs substep i, from the measurement taken
  2 substeps back (fixed lag: deterministic). Lines sample the conserved state at their own points (no
  full-grid conversion), and the fastest line speed comes from their own advance.
- Reference maps (texture haze only) skipped when field-line haze is on.
- Gallery rendered frames on the CPU (scipy); now the GPU path, as make.py. 13 -> 4 s for 25 frames.
- Observation: PSF width map and blur-level lookup on the GPU (closed form, levels are log-spaced).
  115 -> 60 ms an epoch; counts identical to within float rounding.
- make.py: epoch files written by a writer thread (~0.1 s an epoch); the next sky builds in a second
  thread while this one's epochs render (graph capture made thread-local so the two can share the GPU).
- Simulated years 1995-2031 -> 1999-2028 (epochs span 1999.6-2026.9). Crab profile unchanged (0.329 vs
  0.346 before).

**Physics changes, each measured:**
- Density floor in the flow solver, rho >= (5/3) p (units of c): sound speed <= c. Near-empty cells had
  reached sound speeds of ~200 c (pwn 3: 14,800 settle steps against Vela's 1,400) and light jet gas 1.2-1.4 c;
  either set every cell's time step. pwn 3 flow 20.5 -> 11 s. Crab profile error 0.352 +- 0.034 vs 0.343 +- 0.036
  without (paired difference 0.009, not significant). The stronger enthalpy floor rho >= 4p was faster still
  but dimmed the nebula's centre: +0.031 +- 0.012 paired, rejected.
- Field lines inside 1.2 R_ts (free wind, ~c, no haze) no longer set the substep; their moves are capped at
  2 cells a substep, so they reach the shock a few substeps late.
- Jet boxes 4.5x longer than wide (was 3x) and at most 256 cells long (was 384). Against two random seeds of
  the same jet (sky images, 1.5 px blur, 2001-2027): per-epoch L1 change 0.16-0.22 (narrow box) and 0.56-0.69
  (both) vs 0.55-0.96 between seeds; stacks 0.06-0.09 and 0.11-0.26 vs 0.28-0.85. Length and peak unchanged,
  width +5-9% (seeds: +8-62%). Vela 501 build 83 -> 24 s.

**Reproducibility fix.** make_sky now seeds torch's global generator from the sky (field-line seeding and
jet wobble drew from it unseeded), and the pipelined loop uses a fixed lag. A sky now rebuilds the same in
any process (difference 3e-8, was 1.5%), so truth_at() matches the saved truth.

**Tried and struck off (measured):**
- Several skies in parallel processes: Windows time-slices one GPU between processes (no MPS); 4 at once
  ran each ~5x slower.
- Batching skies in one solver call: 4 at once 15% faster per sky; one 96^3 grid already fills the GPU.
- Parallel CUDA streams for flow and jets: same limit as batching. Parareal (time-parallel): chaotic flow,
  no spare GPU.
- Leaner kernel (recomputed slopes, half-precision half step: 31.8 KB shared memory, 3 blocks per SM):
  accurate (1e-5) but 5-60% slower. The fused kernel is compute- and shared-memory-bound, not latency-bound.
- Flow grid 72 or 64 instead of 96: Crab profile error +0.036 and +0.04 in two tests.
- Shorter field-line mixing (8-15 years instead of 30-50): outer haze too faint (error 0.30 -> 0.40-0.46).
- Skipping still tiles in the jet boxes: 98-100% of tiles are active (sound waves and cocoon fill the box).

**sky.rate() (frame render).** Measured per section on the Crab: the rings took 170 of 268 ms a frame
(130 000 torus points). The ring points sit at fixed angles, so each harmonic sum sin(m phi + c) is now
two small matrix products on a cached sin/cos basis, and each point's light-delayed shock wander uses
the same identity. Output matches to 1e-8. Crab 251 -> 149 ms a frame, Vela 158 -> 118, B1509 234 -> 157.
What is left is spread over many pieces under 16 ms each (per-point spectra, Canvas grouping); a Canvas
restructure would save ~30 ms a frame, small next to the build.

## 18. Field-line haze: tube width and box faces (2026-12-08)

Measured on noisy calibration sets, seeds 900-903, one build per seed rendered several ways
(`data/ml/journey/calib-2026-12/cal-{blur,edge}*`). Means; SE in brackets.

**Tube width floor, 1 flow cell (measurement).** Lines were drawn ~1.5 px wide while the flow cell is ~5 px,
so strands thinner than anything the flow can set showed as a tangle. Total line length is enough to
fill the nebula (mean tube width 1.1-1.8 px by length/volume), so the strands come from lines bunching,
below the flow's resolution. The line image is now blurred by 1 cell (sigma). Real against 0 / 0.5 / 1 cell:

| metric | real | 0 | 0.5 | 1 |
|---|---|---|---|---|
| Vela wisp | 0.078 | 0.277 (0.058) | 0.255 | 0.238 |
| Vela sharp | 0.002 | 0.037 | 0.027 | 0.021 |
| Vela var 0.02-0.3 yr | 0.118 | 0.249 | 0.228 | 0.212 |
| Crab wisp | 0.100 | 0.109 (0.007) | 0.097 | 0.086 |
| Crab ps_slope | -3.70 | -4.35 | -4.18 | -4.13 |
| Crab var 0.02-0.3 yr | 0.037 | 0.094 | 0.076 | 0.066 |
| Crab var 0.3-1.5 yr | 0.120 | 0.201 | 0.171 | 0.146 |

Every Vela metric and most Crab metrics move toward real with width; Crab texture (wisp) is best at 0.5
and slightly low at 1. Torus metrics do not change. Hook: SIM_LINE_BLUR (cells, default 1).

**Box faces (bug fix).** Line points are clamped to the flow box, whose faces are outflow boundaries. In
Vela (7x closer than the Crab, so the flow crosses the box many times within the 30-50 yr mixing time)
20-50% of the line light sat within 3 cells of a face, drawn as straight bright edges. Light now fades
to zero over the last 2 cells (4 gave the same scores). Crab lines never reach the faces (0%). Vela wisp
0.238 -> 0.221, sharp 0.021 -> 0.018, r50 36.8 -> 35.4". Hook: SIM_LINE_EDGE (cells, default 2).

**Still open: Vela haze too large** (r50 35" against real 21"; the old texture haze gave 21"). The lines
fill the whole flow box: in Vela the box is many flow-crossing times old.

**Haze cooling steepening capped at +1.1 (paper and measurement).** Per component, the excess hardness
spread came from the haze being much softer than the torus (Crab haze index 3.1 light-weighted, half its
light at the +1.6 cap, against torus ~1.9). Mori et al. 2004 measure the Crab's index from ~1.9 at the
torus to ~3.0 at the outer edge: +1.1 at most. Cap 1.6 / 1.1 / 0.6, seeds 900-903:

| metric | real | 1.6 | 1.1 | 0.6 |
|---|---|---|---|---|
| Crab hard_sd | 0.163 | 0.230 (0.006) | 0.179 | 0.111 |
| Crab hard_grad | -0.21 | -0.34 (0.03) | -0.27 | -0.17 |
| Crab mean hardness (no pulsar) | -0.358 | -0.333 (0.05) | -0.238 | -0.105 |
| Vela hard_sd | 0.059 | 0.189 (0.03) | 0.148 | 0.105 |
| Vela hard_grad | -0.105 | -0.23 (0.05) | -0.22 | -0.15 |

Cost: Crab mean hardness goes from 0.5 to 2.2 SE too hard (the SE is large because nH is drawn 0.25-0.45
per seed). Still open: Vela is too hard overall (-0.19 against -0.43) and its spread is 2.5x real.
Hook: SIM_LINE_DGMAX (default 1.1).

**Found, not fixed: the nebula expands ~10x too fast.** Line-light half-radius (3D, from the pulsar) by year:
the Crab grows 0.79 -> 1.01 R2 over 2000-2028, ~1% a year; the real Crab expands ~0.1-0.2% a year
(Nugent 1998). Vela sits at 3.1-4.8 R2 and still grows: its flow crosses R2 in 0.4 yr, so the 45 yr mixing
run is ~100 crossing times, and the bubble blows out into the oversized box (box half-width 242 px for every
sky: 2x R2 for the Crab, 4-5x for Vela). The ejecta are only 30-300x the nebula's density at equal pressure,
so the boundary moves at sqrt(p / rho_ej) ~ 0.03-0.08 c.
Ejecta density x10 (hook SIM_CHI_X) gives the real Crab rate (0.67 -> 0.70 R2, ~0.16% a year; x100 stops it)
but Vela stays at 2.9-3.7 R2 (x100: 1.9-2.8), and the Crab profile fit breaks: error 0.346 (0.025) ->
0.531 (0.055), all 8 paired seeds worse; a larger starting shell (1.8, 2.2 x r_env) recovers only to 0.46.
The haze fit (section 16) leaned on the extra expansion. Fixing it needs a joint refit (shell, haze share,
births) at the right expansion rate, and Vela needs its box and run length set in flow-crossing times.
Default left at x1.

## 19. Expansion rate and haze refit (2026-12-08)

Four changes, made together because each alone made the Crab profile worse. Crab profile error (8 paired
seeds, lineprof): 0.346 (0.025) -> 0.201 (0.025), all 8 seeds better.

1. **Ejecta density x10 (measurement + paper).** The nebula grew ~1% a year (real Crab ~0.1-0.2%, Nugent
   1998). x10 gives ~0.16% a year. Dense gas is slow, so no time-step cost.
2. **Haze dimming capped at e^-3 (was e^-6) (measurement).** At the slower expansion the outer haze was
   2.7x too faint beyond 1.15 torus radii. Caps e^-3 and e^-1.1 fit equally; e^-1.1 stops synchrotron
   burn-off (X-ray nebulae are smaller than radio ones) and made every nebula a bright round ball, so e^-3.
3. **Haze share x5.55 (was x1.85) (measurement).** Scanned 1/3 to 1x of x11.1 on noisy sets against real
   Crab and Vela; half was best on both (mean |log sim/real| over 10 Crab metrics 0.279, over 5 Vela 0.530).
   The real Crab, at the same stretch, is haze-dominated with the torus visible but not dominant.
4. **Mixing run capped at 4 flow crossings of R2 (measurement).** The Crab mixes for 32 yr = 4.2 crossings;
   Vela (flow time 0.4 yr) mixed for ~110 and blew out to the box. Cap 4 and 8 scored the same.
   Vela half-light radius 57" -> 45".
5. **Crushed nebulae held at ejecta pressure x1.5 (paper + measurement).** Vela and the "crushed" archetype
   are past the reverse shock (Blondin et al. 2001), confined by a higher pressure. x1.5: Vela 45" -> 28"
   (real 21"); x2 gave 18" but a flat hardness gradient; x4 sloshed by 50% within years.
6. **Ejecta boundary follows the envelope's ragged edge** instead of a smooth ellipsoid (visual: the
   dense smooth shell made round balls). Profile error 0.252 -> 0.201 with change 2.

Noisy calibration sets, seeds 900-903, before (section 18 state) -> after:

| metric | real Crab | before | after | real Vela | before | after |
|---|---|---|---|---|---|---|
| r50 (") | 31.2 | 31.2 | 38.3 | 21.2 | 42.1 | 30.6 |
| wisp | 0.100 | 0.084 | 0.076 | 0.078 | 0.213 | 0.156 |
| ps_slope | -3.70 | -4.13 | -3.39 | -2.72 | -3.23 | -3.05 |
| hard_sd | 0.163 | 0.179 | 0.121 | 0.059 | 0.148 | 0.110 |
| hard_grad | -0.21 | -0.27 | -0.19 | -0.105 | -0.22 | -0.06 |
| var 0.02-0.3 yr | 0.037 | 0.066 | 0.047 | 0.118 | 0.212 | 0.122 |
| var 0.3-1.5 yr | 0.120 | 0.145 | 0.082 | 0.154 | 0.291 | 0.146 |
| torus c_out | 1.36 | 1.99 | 1.50 | | | |
| torus az_cv | 0.38 | 0.58 | 0.43 | | | |
| torus az_clump | 0.047 | 0.18 | 0.15 | | | |
| inner ring | 1.24 | 1.41 | 1.09 | | | |
| summary mean abs log ratio | | 0.340 | 0.302 | | 0.766 | 0.353 |

**Worse or open.** Crab r50 31" -> 38". In the gallery (data/ml/journey/gallery-05-expansion-refit) the Crab
and two generic nebulae still look like near-round discs with a fairly sharp rim, and Vela's central arcs are
fainter under the haze. The metrics do not measure outline shape or edge sharpness; a metric for those is
the next step before any further haze tuning. Hooks: SIM_CHI_X (10), SIM_LINE_XCAP (3), SIM_HALO_F (5.55),
SIM_TMIX_CROSS (4), SIM_EJ_P (1.5 crushed, 1 else), SIM_LUMPY_SHELL (1).

## 20. Jets: turbulence-driven bending and bow-shock jets (2026-12-08)

User review of gallery-05 flagged three flaws: pwn:3 and b1509:0 outer jets were thin straight rods, and
bowshock:0 was an unreadable bright bar.

**Straight sim jets: cause.** The 3D jet box relaxed its ambient gas to a uniform crosswind every 1/3
crossing, so the jet always ran through still gas. Jets are dense (stand-in for the magnetic pinch the
field-free solver lacks), so nozzle sway alone barely moves them. Measured with jetmorph (centre-line rms
wander / length, 7 free jets on pwn:3, b1509:0, vela:0, vela:1):

| variant                              | wander | along_cv | width px | grow |
|--------------------------------------|--------|----------|----------|------|
| before                               | 0.006  | 0.45     | 2.90     | 1.12 |
| no pre-cleared channel               | 0.006  | 0.45     | 2.95     | 1.11 |
| sway 6 deg, 0.3x period              | 0.009  | 0.49     | 3.62     | 1.16 |
| lighter jet (eta 0.5-2, Mach 3-6)    | 0.006  | 0.47     | 2.49     | 1.25 |
| driven turbulence 0.10 v_j           | 0.016  | 0.59     | 3.75     | 1.78 |
| driven turbulence 0.25 v_j           | 0.019  | 0.84     | 4.18     | 2.15 |
| driven turbulence 0.40 v_j           | 0.021  | 1.05     | 4.66     | 1.84 |
| turbulence 0.25 + eta 2-4 (adopted)  | 0.022  | 0.94     | 4.03     | 2.22 |

**Fix (measurement + paper).** The ambient gas is now relaxed toward the crosswind plus a driven Kolmogorov
velocity field (eddies up to the box width, rms 0.25 v_j, pattern turnover one eddy crossing). The jet itself
is never forced: bends, knots and fraying come from pressure and shear. PWN interiors are turbulent at a
sizeable fraction of the jet speed (Porth et al. 2014, 3D MHD); 0.25 is a scan value picked by eye with the
user. Jet density ratio 2-10 -> 2-4: sideways push scales as 1/eta and the eta ~10 B1509 jet stayed a rod.
Build time unchanged. Free jets only: on confined jets (light, v_j ~5x higher) 0.25 v_j is supersonic and it
shredded the B1509 jet and its RCW 89 splash (rejected by the user).

**Rejected.** Copying the drawn jet's bend (whip, wind push, kinks) onto the sim jet after the run raised
wander to 0.067 but is imposed, not simulated, and made bead chains. Kept behind SIM_SIMJET_BEND=1, off.

**Still missing.** Kink instability needs the field's force on the gas (full MHD). The haze field lines
(fieldlines.py) are passive and cannot do it. Large bends (Vela outer jet) need eddies longer than the box
width; wander 0.02 is still below what Vela shows. Est. MHD cost 2-3x per jet (guess).

**Bow-shock jets (paper + guess).** BowShock had no jets. Spin axis at angle psi to the motion, 60% within
~20 deg (spin-kick alignment: Johnston et al. 2005, Noutsos et al. 2012; split is a guess). The forward jet
runs to 85% of the shell distance, then spreads over the shell's inner face as a cap and slides back as
sheets, wrapping fully for an apex hit and one-sided for a flank hit; the rear jet turns into the tail over
1-3 r0 with growing kink waves (Barkov, Lyutikov & Khangulyan 2019; Olmi & Bucciantini 2019). Cap size,
sheet fade, ripple period and kink sizes are guesses. At typical r0 (2-3 px) the cap is barely resolved.

**Bow-shock clump bug (measurement).** Clump history started in 1940 and the clump norm assumed ~10 clumps
on. A 1 px/yr tail (bowshock:0) held 370 clumps at 28x their share and stopped 77 px out of 251: a bright
bar with a sharp end. Now history spans one tail crossing and the norm uses the expected count: clump light
0.74-1.33x its share on 8 seeds. Bow-shock seeds no longer rebuild as before (RNG draws changed).

Hooks: SIM_JET_TURB (0.25), SIM_JET_ETA (2,4), SIM_JET_MACH (4,10), SIM_JET_CHANNEL (0.95),
SIM_SIMJET_BEND (0). Gallery: data/ml/journey/gallery-06-jets-turb-bowshock.

**Nebula edge in the jet box (measurement; off by default).** User question: do jets turn chaotic where
they leave the haze? In b1509:0 the top jet's hand-off to the sim (66 px) lands on the haze edge (62-64 px)
by coincidence: the hand-off is set from the torus size, and the jet box held no nebula edge. Papers: 3D
MHD jets kink and dissolve within a few termination-shock radii, before the edge (Porth et al. 2013); 2D
jets drill through the shell; a jet that reaches the contact discontinuity can stall and light it
(RCW 89, Del Zanna et al. 2006). Built: nebflow keeps its ejecta tracer at the end of the run
(NebFlow.ej, ejecta_at), and the jet box takes it at the nebula's density contrast (SIM_JET_EDGE=1);
turbulence driving skips ejecta. Result on 8 jets: Vela and Crab jets run along channels the nebula's own
jets drilled and barely change; the b1509:0 free jet stalls at 0.41 of its box with a bright knot and loses
its outer ~60%, and its confined jet starts inside ejecta and vanishes. Real B1509, Vela and Crab jets run
past their X-ray haze edge: the X-ray edge is mostly a cooling edge, and the true ejecta wall lies further
out (radio nebula). Our ejecta shell sits at 1.4x the haze envelope, too close, and the ejecta contrast
(300-3000, x10 for the expansion rate, section 19) is far above what a jet can push. Off until the shell
sits at the radio boundary.

### 20.x Hybrid backbone: the polar jet locks onto the grid (measurement, 2026-12-08)
Tilted the spin axis (backbone `--tilt`). The equatorial outflow follows the tilt. The polar outflow starts on the
spin axis, then within t = 2-4 swings to the nearest grid axis and stays: tilt 35 -> grid z, tilt 60 -> grid x
(128^3). At 192^3 it wanders more but still drifts toward z. Solver bug ruled out: torch and CUDA solvers agree to
1.5e-6 after 200 tilted steps. So the backbone's jet direction and its 1-cell width are grid artifacts of HLL+PLM at
this resolution. Do not score jets from the backbone until the solver is less diffusive (HLLD, higher-order
reconstruction) or the jet is handed to the jet box.
Follow-up (measurement): a rotation-invariant vector limiter has no effect. A smooth wind source does not fix it.
A 6-cell wind sphere delays the locking from t of about 3 to t of about 18 at 128^3. At 192^3 with an 8-cell
sphere, the jet holds the tilted axis to t = 19 with one brief excursion. Main cause: too few cells across the
wind sphere and the polar channel. Details in hybrid/SOLVER_BRIEF.md section 10.
Decision 2026-12-08: backbone defaults are now 192^3, an 8-cell wind sphere, an axis-regular field (B ~ sin theta,
paper: Del Zanna 2004 and Porth 2014 use the same latitude law) and total-pressure reconstruction (a measured
numerics fix). With these, a 35 degree tilted jet holds its axis to t = 21.6. Details in hybrid/SOLVER_BRIEF.md
section 11.
