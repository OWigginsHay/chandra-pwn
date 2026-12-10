# Solver brief: the polar jet in our 3D MHD backbone locks onto the grid axes

For: a maths agent asked to derive or find a better solver for this problem.
From: the D:\Astrophysics pulsar wind nebula (PWN) project. Date: 2026-12-08.

What we want back, in this order:
1. Your diagnosis of the cause. Section 4 lists our hypotheses.
2. A solver or a scheme change that removes the grid locking at about 128^3. Section 6 has the constraints.
3. The full maths, written so we can put it into one CUDA kernel ourselves.
4. A test that proves the fix works. Section 7 has our current test.

We will not use external codes or libraries (no AthenaK, PLUTO, Kokkos and so on). We write everything ourselves.
A new or hybrid method is welcome if you can derive it.

---

## 1. The problem in one paragraph

We simulate a young pulsar wind nebula in 3D ideal MHD on a Cartesian grid. A pulsar at the box centre blows a
wind with a toroidal magnetic field. Hoop stress from that field should collimate a jet along the pulsar's
spin axis. When we tilt the spin axis away from the grid axes, the equatorial outflow and torus follow the tilt.
The jet does not. It starts on the spin axis and then, between t = 2 and t = 4 (about 400 to 1,000 steps), it
swings onto the nearest grid axis and stays there. A 35 degree tilt goes to grid z. A 60 degree tilt goes to grid x.
At 192^3 the jet wanders more but still drifts toward z. Our torch and CUDA solvers agree to 1.5e-6 after 200
tilted steps, so this is not a coding bug. It is the numerical scheme, or the way we drive the wind, or both.

## 2. Evidence

Polar and equatorial outflow by angle in the plane that contains the spin axis (the x-z plane, |y| < 0.04).
Each number is the share (%) of radial outflow (v_r > 0.1, 0.12 < r < 0.7) in a 15 degree bin. The angle runs
from grid +z toward grid +x, folded to 0 to 180 degrees. The first bin is 0-15 and the last is 165-180.

The 35 degree run should peak in bin 30-45 (polar) and bin 120-135 (equator).
The 60 degree run should peak in bin 60-75 (polar) and bin 150-165 (equator).

```
grid 128^3, tilt 0 (spin axis = grid z)
t  0.5   13  1  0  0  3 32 32  3  0  0  1 13
t  2.0   41  1  0  0  0  7  7  0  0  0  1 41
t  8.0   40  1  0  0  0  6  6  0  0  0  1 43      polar flow on z, as expected

grid 128^3, tilt 35
t  0.5    0  6  8  4  0  0  0 14 51 13  0  0
t  1.0    1 19 31 11  0  0  0  4 28  2  0  0      polar flow at 15-45: on the spin axis
t  2.0    4 33 44  2  0  0  0  2 13  0  0  0
t  4.0   54 19  0  0  0  0  0  8  9  0  0  7      swung to grid z
t  8.0   34  2  0  0  0  0  0  6  3  0  2 49      stays on grid z

grid 128^3, tilt 60
t  1.0    0  0  0 27 28  7  0  0  0 20 14  0      polar flow at 45-75: on the spin axis
t  4.0    0  0  0  0  4 54 24  0  0  2 13  0
t  8.0    0  0  0  0  2 18 62  4  0  2  9  0      swung to 75-105: grid x

grid 192^3, tilt 35
t  2.0    7 32 45  0  0  0  0  4  8  0  0  0      on the spin axis
t  4.0    1  2 13 33  9  0  0  0  7  2 15 12
t  6.0   11  8 15  5  0  4  2  0  5  0  0 43      mostly near grid z again
t  8.0   16  5  8 19  3  0  0  6  1  0 13 24
```

In 3D, at the last snapshot (t = 21.9), the radial outflow within 15 degrees of the tilted spin axis is 13%.
Within 15 degrees of grid z it is 15%. An isotropic flow would put 3.4% in each such cone.

Two side effects also look like grid artifacts:
- In the untilted run the jet is about 1 cell wide on the z axis.
- The rendered images show square, 4-fold patterns in the equatorial flow.

## 3. What we run now

### 3.1 Equations

These are Newtonian ideal MHD equations. The factor 4 pi is absorbed, so magnetic pressure is B^2/2. gamma = 4/3.

```
d rho/dt      + div(rho v)                          = 0
d (rho v)/dt  + div(rho v v - B B + p_t I)          = 0,       p_t = p + B^2/2
d E/dt        + div((E + p_t) v - B (v.B))          = 0,       E = p/(gamma-1) + rho v^2/2 + B^2/2
d B/dt        + div(v B - B v) + grad psi           = 0
d psi/dt      + c_h^2 div B                         = -psi/tau          GLM cleaning (Dedner et al. 2002)
d (rho s)/dt  + div(rho s v)                        = S_s               passive tracers
```

The wind speed is 1 in code units, and we treat that speed as c. The model is Newtonian on purpose for this
prototype. The real system is relativistic (Lorentz factor about 10^4 to 10^6 in the wind, sub-relativistic in the
nebula). Porth et al. 2014 used relativistic MHD (RMHD). If you think the Newtonian treatment is part of the cause,
say so.

### 3.2 Discretisation

- Finite volume, cell-centred, unsplit, on a uniform Cartesian grid. The box is [-1, 1]^3 with n^3 cells (n = 128,
  so dx = 1/64).
- Reconstruction is piecewise linear (PLM) on the primitive variables (rho, v, p, B, psi, tracers). The limiter is
  monotonised central (MC):
  `slope = 0.5 (sgn a + sgn b) min(|a+b|/2, 2|a|, 2|b|)`, applied to each variable and each Cartesian component
  separately, one direction at a time.
- At each face, the GLM sub-system for (B_n, psi) is solved exactly (Dedner eq. 42):
  `B_n* = (B_nL + B_nR)/2 - (psi_R - psi_L)/(2 c_h)`, `psi* = (psi_L + psi_R)/2 - c_h (B_nR - B_nL)/2`.
  Both sides then use B_n*.
- The Riemann solver is HLL, with signal speeds `S_L = min(v_nL - c_fL, v_nR - c_fR, 0)` and
  `S_R = max(v_nL + c_fL, v_nR + c_fR, 0)`. The flux is
  `F = (S_R F_L - S_L F_R + S_L S_R (U_R - U_L)) / (S_R - S_L)`. Then F[B_n] = psi* and F[psi] = c_h^2 B_n*.
- c_f is the fast magnetosonic speed:
  `c_f^2 = 0.5 (a^2 + b^2 + sqrt((a^2 + b^2)^2 - 4 a^2 b_n^2))`, where a^2 = gamma p/rho, b^2 = B^2/rho and
  b_n^2 = B_n^2/rho.
- Time stepping is SSP-RK2 (Heun): `U1 = U0 + dt L(U0)`, `U = (U0 + U1 + dt L(U1))/2`. CFL is 0.3.
  dt = 0.3 dx / max(|v_n| + c_f). c_h = max signal speed.
- After each full step, psi is damped by `psi *= exp(-0.8 c_h dt / dx)`.
- Floors: rho >= 1e-4 rho_n and p >= 1e-5 p_n. Faces use the same floors.
- Boundaries are outflow (the ghost cells copy the edge cell). Arithmetic is float32.

### 3.3 Sources and wind driving

All of this happens after each full step.

- Cooling tracer: `rho tau += rho B^2 dt`. This is passive.
- The wind is a hard reset: every cell with r < r_inj = 4 dx (a staircase sphere of 4-cell radius) is overwritten
  with the wind state.
  - Density: rho_w = A (sin^2 theta + b) / r^2, with b = 0.03 and A = p_n R_ts^2 / (1 + b).
  - Velocity: v = r_hat (speed 1).
  - Pressure: p = 1e-3 p_n.
  - Field: B = sqrt(sigma rho_w) tanh(cos theta / 0.15) phi_hat, with sigma = 0.05.
  - theta and phi_hat are measured from the spin axis a. With tilt, phi_hat = (a x r) / |a x r|, so B has all 3
    Cartesian components.
- Initial nebula, r < R_n = 0.5:
  - Pressure p_n = 1 and sound speed 0.4, so rho_n = gamma p_n / 0.4^2.
  - Toroidal field with plasma beta 20 and the same tanh sign flip.
  - Ejecta outside: 100x denser, same pressure, homologous expansion v = 0.005 r / R_n.
- The termination shock settles at about R_ts = 0.15, which is about 10 cells. The polar energy flux is only
  b / (1 + b), about 3% of the equatorial flux. The polar region is therefore a narrow, weak, low-pressure channel.
  It is a few cells wide.

### 3.4 Code

- `pipeline/sim/hybrid/mhd.py`: the torch reference solver. This is the clearest statement of the scheme. The
  method is `MHD.rhs`.
- `pipeline/sim/hybrid/mhd_cuda.py`: the CUDA kernels we actually run. The function `face_flux` reconstructs,
  solves GLM and HLL, and writes one face flux. The function `update` handles RK2 and the sources.
- `pipeline/sim/hybrid/backbone.py`: the setup (`setup`, with `tilt_deg`) and the run loop.

The CUDA face flux, which is the part a new solver replaces:

```c
// q[0..3] = the 4 cells around the face along direction d; NV variables each.
for (v) { WL[v] = q[1][v] + 0.5 mc(q[1][v]-q[0][v], q[2][v]-q[1][v]);
          WR[v] = q[2][v] - 0.5 mc(q[2][v]-q[1][v], q[3][v]-q[2][v]); }
floors on WL, WR (rho, p)
bn = 0.5(WL[Bn]+WR[Bn]) - 0.5(WR[psi]-WL[psi])/ch;   ps = 0.5(WL[psi]+WR[psi]) - 0.5 ch (WR[Bn]-WL[Bn]);
WL[Bn] = WR[Bn] = bn;
sL = min(vnL - cfL, vnR - cfR, 0);   sR = max(vnL + cfL, vnR + cfR, 0);
F  = (sR FL - sL FR + sL sR (UR - UL)) / (sR - sL);
F[Bn] = ps;   F[psi] = ch^2 bn;
```

Speed: 7.5 ms per step at 128^3 on an RTX 3090. That is 2.8e8 cell-steps per second. A full run is about 5,800
steps and takes 46 to 117 s.

## 4. Our hypotheses for the cause, ranked

1. **HLL is very diffusive and the diffusion depends on direction.** HLL keeps only the 2 fast waves. It smears
   contact, Alfven and slow waves with a viscosity of order `S_L S_R / (S_R - S_L) dx`, which is about dx in our
   units because the wind moves at speed 1. The jet is a slow, low-pressure channel a few cells wide, inside a
   fast wind. Its walls are contact and Alfven-type layers. Each face sees only its normal direction, so the
   numerical viscosity is a tensor tied to the grid axes. A shear layer at 35 degrees to the grid is smeared more
   than one along a grid axis. The jet can lower its dissipation by lining up with a grid axis.
2. **Each Cartesian component is limited on its own.** MC limiting of (v_x, v_y, v_z) and (B_x, B_y, B_z) is not
   rotation-invariant. A toroidal field around a tilted axis gets clipped differently than one around a grid axis.
   This can bias the hoop-stress force, which is the thing that collimates the jet.
3. **The wind source is a staircase sphere.** r_inj is only 4 cells, so the voxel shape has 4-fold symmetry. The
   hard reset injects that shape into the flow every step. The polar flux is only 3% of the equatorial flux, so
   small asymmetries in the polar region matter.
4. **divergence-B errors.** We use cell-centred B with GLM cleaning, not constrained transport. The toroidal field
   near the axis has large curvature at the 2 to 5 cell scale. A tilted field puts divergence errors into all 3
   components, and those errors act as a spurious force along B.
5. **Under-resolution in general.** At about 10 cells per termination-shock radius, the polar channel is too
   narrow for any scheme. If this is the real answer, we need to know what resolution is enough, or a way to add
   cells only near the axis.

What would separate them:
- Rerun with r_inj = 8 cells. This tests hypothesis 3.
- Limit in a rotated or characteristic frame. This tests hypothesis 2.
- Swap HLL for HLLD with no other change. This tests hypothesis 1.

## 5. Our current recommendation: HLLD (Miyoshi and Kusano 2005), with GLM

HLLD keeps 5 waves (2 fast, 2 Alfven, 1 contact). It resolves isolated contact and Alfven discontinuities exactly,
and it stays positive in density and pressure under the same conditions as HLL. With PLM and RK2 it is the
standard choice in Athena++, PLUTO and others. Mignone and Tzeferacos (2010) couple it to GLM the same way we
already do. The face uses B_x = B_n* from the GLM sub-system.

Notation: a 1D Riemann problem along x at one face. B_x is constant across the face. Total pressure
p_T = p + B^2/2. Velocity (u, v, w). Field (B_x, B_y, B_z). Energy density e. Subscript a is L or R.

**Outer speeds.** Same as now (Davis estimates with c_f):
```
S_L = min(u_L, u_R) - max(c_fL, c_fR)
S_R = max(u_L, u_R) + max(c_fL, c_fR)
```

**Contact speed and total pressure in the star region:**
```
S_M  = [ (S_R - u_R) rho_R u_R - (S_L - u_L) rho_L u_L - p_TR + p_TL ]
       / [ (S_R - u_R) rho_R - (S_L - u_L) rho_L ]

p_T* = [ (S_R - u_R) rho_R p_TL - (S_L - u_L) rho_L p_TR + rho_L rho_R (S_R - u_R)(S_L - u_L)(u_R - u_L) ]
       / [ (S_R - u_R) rho_R - (S_L - u_L) rho_L ]
```

**Outer star states** U*_a. These sit between S_a and the Alfven wave S*_a. u* = S_M everywhere in the fan.
```
rho*_a = rho_a (S_a - u_a) / (S_a - S_M)
D_a    = rho_a (S_a - u_a)(S_a - S_M) - B_x^2
v*_a   = v_a - B_x B_ya (S_M - u_a) / D_a
w*_a   = w_a - B_x B_za (S_M - u_a) / D_a
B*_ya  = B_ya (rho_a (S_a - u_a)^2 - B_x^2) / D_a
B*_za  = B_za (rho_a (S_a - u_a)^2 - B_x^2) / D_a
e*_a   = [ (S_a - u_a) e_a - p_Ta u_a + p_T* S_M + B_x (v_a.B_a - v*_a.B*_a) ] / (S_a - S_M)
```

Degenerate case: if |D_a| < eps (e.g. 1e-8 times rho_a (S_a - u_a)^2), then set v*_a = v_a, w*_a = w_a,
B*_ya = B_ya and B*_za = B_za. This occurs where B_x^2 is close to rho (S - u)^2.

**Alfven speeds:**
```
S*_L = S_M - |B_x| / sqrt(rho*_L)
S*_R = S_M + |B_x| / sqrt(rho*_R)
```

**Inner states** U**_a. Density and p_T are unchanged across the Alfven waves. Let sL = sqrt(rho*_L),
sR = sqrt(rho*_R) and sg = sign(B_x).
```
v**   = [ sL v*_L + sR v*_R + (B*_yR - B*_yL) sg ] / (sL + sR)
w**   = [ sL w*_L + sR w*_R + (B*_zR - B*_zL) sg ] / (sL + sR)
B**_y = [ sL B*_yR + sR B*_yL + sL sR (v*_R - v*_L) sg ] / (sL + sR)
B**_z = [ sL B*_zR + sR B*_zL + sL sR (w*_R - w*_L) sg ] / (sL + sR)
e**_L = e*_L - sL (v*_L.B*_L - v**.B**) sg
e**_R = e*_R + sR (v*_R.B*_R - v**.B**) sg
```

**Flux selection:**
```
F = F_L                                   if S_L  > 0
  = F_L + S_L (U*_L - U_L)                if S_L  <= 0 <= S*_L
  = F_L + S*_L U**_L - (S*_L - S_L) U*_L - S_L U_L      if S*_L <= 0 <= S_M
  = F_R + S*_R U**_R - (S*_R - S_R) U*_R - S_R U_R      if S_M  <= 0 <= S*_R
  = F_R + S_R (U*_R - U_R)                if S*_R <= 0 <= S_R
  = F_R                                   if S_R  < 0
```

Passive tracers are upwinded with the contact: they take their value from L if S_M > 0 and from R otherwise.
Their mass flux is rho s times the density flux of the selected state. When B_x -> 0 the ** states collapse onto
the * states. That limit is safe in the formulas above if the eps guard is used in D_a.

Expected effect on hypothesis 1: contact and Alfven layers are no longer smeared by the fast speed. Numerical
viscosity on the jet walls drops from about S_f dx to about |u| dx or less.

What HLLD does not fix: the scheme is still dimension-by-dimension, so some grid anisotropy remains. It does not
fix hypotheses 2 to 4.

Cost estimate: about 2 to 3 times the HLL arithmetic per face. Our kernel is memory-bound, so we expect about
1.3 times the step time. That is a guess until we measure it.

## 6. Constraints on any proposal

- Hardware: 1 RTX 3090 (24 GB, about 35 TFLOP/s fp32, about 936 GB/s). float32 is the default. We could use fp64 in
  one small part if it is needed.
- Budget: a 128^3 run to t = 22 should take 3 minutes or less. Today it takes about 1 minute. We iterate on visuals
  every 5 minutes.
- Grid: uniform Cartesian is what we have. Static nested refinement around the centre is possible if you justify
  it. A spherical or cylindrical inner grid matched to a Cartesian outer grid is also possible. But we have no AMR
  machinery, and any coupling must conserve mass, momentum and energy.
- Variables: 9 MHD (rho, rho v, E, B, psi) plus 2 passive tracers.
- The physics must emerge from the flow. We do not want to force the jet onto the spin axis by hand. The jet must
  be free to kink and bend from MHD instabilities, as Porth et al. 2014 find in 3D. It must not bend because of the
  grid.
- In-house only. You may cite papers, but we write all code ourselves.

## 7. Acceptance test

The tilt-invariance test. It runs in about 20 s per case at 128^3.

1. Run the same setup with the spin axis tilted 0, 35 and 60 degrees in the x-z plane, to t = 8.
2. Build the outflow angle histogram from section 2.
3. Pass: for each tilt, the polar outflow peaks within 15 degrees of the spin axis. The share in the spin-axis bins
   should match the untilted run's share in its z bins to within a factor of 1.5.
4. Also report a 3D version: the radial outflow share inside a 15 degree cone around the spin axis, compared with
   the same share around the nearest grid axis.
5. The scheme must still pass our current tests:
   - Sod shock tube plateaus to 1e-3.
   - A circularly polarised Alfven wave keeps at least 0.98 of its amplitude after 1 period at 64 cells per
     wavelength.
   - Agreement between the reference and the fast implementation.

A good scheme would also:
- Shrink the 4-fold square patterns in the equatorial flow, measured by the m = 4 azimuthal Fourier power of
  pressure in the equatorial plane.
- Make the jet width converge between 128^3 and 192^3.

## 8. Ideas we have not tested

These are for you to judge or improve on:

- Multidimensional Riemann solvers. These use corner fluxes, for example Balsara's MuSIC or 2D HLLE/HLLD at cell
  edges. They target hypothesis 1 directly.
- Rotation-invariant limiting:
  - Limit v and B in a local frame aligned with the cell's field direction.
  - Or limit magnitude and direction separately.
  - Or use characteristic limiting.
- Higher-order reconstruction: PPM, WENO-Z or MP5. These need about 3 cells of stencil per side, and more memory
  traffic.
- Constrained transport (face-centred B, edge EMFs) in place of GLM. This targets hypothesis 4. It is a bigger change.
- A smooth wind source in place of the hard reset: a volumetric source of mass, momentum, energy and B with a
  smooth radial profile over several cells. This targets hypothesis 3.
- Spherical polar grid near the pulsar, aligned with the spin axis. The jet then rides a coordinate axis by
  construction. The cost is an axis singularity and a grid coupling, and the jet's freedom to kink must survive.
- A hybrid that splits the flow by Mach number or field strength, with a cheap diffusive solver in the smooth
  supersonic wind and a low-dissipation solver near contacts and the jet. One version: HLLD where a shock or shear
  detector fires, and HLL elsewhere.
- Running every simulation at a random tilt so the grid bias is not systematic. This hides the problem, so it is
  not a fix. But we may need it for ML training data anyway.

## 9. References

- Dedner et al. 2002, J. Comput. Phys. 175, 645: GLM divergence cleaning.
- Miyoshi and Kusano 2005, J. Comput. Phys. 208, 315: HLLD.
- Mignone and Tzeferacos 2010, J. Comput. Phys. 229, 2117: GLM coupled with HLLD.
- Gardiner and Stone 2005 and 2008, J. Comput. Phys.: constrained transport with unsplit Godunov.
- Balsara 2010 and 2012, J. Comput. Phys.: multidimensional HLLE/HLLD Riemann solvers.
- Porth, Komissarov and Keppens 2014, MNRAS 438, 278: 3D RMHD PWN in which the jets kink and dissolve.
- Del Zanna, Amato and Bucciantini 2004, A&A 421, 1063: 2D RMHD PWN, the wind latitude law and the striped zone.

## 10. Diagnostic results, added after the brief was first written

We ran 2 tests: a bigger wind sphere, and a rotation-invariant limiter. Each case uses the section 2 histogram at
128^3 to t = 8. The cone shares use the full 3D runs to t = 22.

**Rotation-invariant limiter (hypothesis 2): no effect.**
- The limiter applies 1 MC-type factor to each whole vector (v and B). The factor is built only from norms and dot
  products, so it is rotation-invariant. Code: `vec_limit` in `mhd_cuda.py`, switched on with `vlim=1`.
- The jet still swings to grid z at a 35 degree tilt and to grid x at 60 degrees, on the same timescale as before.
- Hypothesis 2 is ruled out as the main cause.

**Bigger wind sphere (hypothesis 3): the main trigger, but not the whole story.**

Polar outflow share (%) by angle bin, at t = 8:

| r_inj | tilt 0 | tilt 35 | tilt 60 |
|---|---|---|---|
| 4 cells | on z (83) | swung to z (83) | swung to x (80) |
| 6 cells | on z (76) | on spin axis, bins 15-45 (78) | on spin axis, bins 45-75 (74) |
| 8 cells | no clear jet | weak, spread | weak, spread |

At 8 cells, r_inj = 0.125 is almost at the termination shock (R_ts = 0.15). The shock then has no room to form a
polar channel, so the 8-cell run is not a fair test.

Full run with a 35 degree tilt and r_inj = 6 cells (`data/hybrid/crab-tilt35-rinj6`). The table gives the share of
radial outflow inside a 15 degree cone:

| t | spin-axis cone | grid-z cone |
|---|---|---|
| 13.9 | 0.53 | 0.00 |
| 17.1 | 0.43 | 0.02 |
| 19.0 | 0.35 | 0.05 |
| 20.3 | 0.22 | 0.14 |
| 21.6 | 0.08 | 0.31 |

The drift starts at the jet base (r < 0.35) at about t = 18.

Reading:
- The 4-cell staircase sphere is what pulls the jet onto the grid within about 1,000 steps.
- With a 6-cell sphere, the locking takes about 5,000 steps instead, but it still happens.
- So a slower grid bias remains. Hypotheses 1 (HLL diffusion) and 5 (resolution) are still open, and so is a
  smooth wind source.

The question for you is now narrower: what removes the slow drift that remains? The target is that the jet stays
within 15 degrees of the spin axis to t = 22, unless an MHD instability moves it. Two candidates:
- a smooth, rotation-invariant wind source;
- HLLD.

Please say which you expect to matter more, and why.

### 10.1 Smooth wind source: no fix (measurement)

The hard reset was replaced by a blend toward the wind state: `u += f (U_wind - u)` every step, with
`f = (1 - tanh((r - r_inj) / (w dx))) / 2`. The weight depends only on r, so there is no staircase.
Option `wsm=w` in `MHDFast` and `make_sim`, or `--wsm` on the command line.

| r_inj, edge width | tilt 35 at t = 8 | tilt 60 at t = 8 |
|---|---|---|
| 4 cells, 1 cell | swung to grid z (58 + 11 in the z bins) | swung to grid x (47 in the 90-105 bin) |
| 6 cells, 1.5 cells | no polar jet (the equator takes 51) | no polar jet |

- At 4 cells, a smooth edge does not stop the locking. It delays it by about 1 time unit.
- At 6 cells with a soft edge, the blend reaches out to about 9 cells, close to R_ts. That kills the polar channel,
  as with the 8-cell hard sphere.

Our reading (a guess): the source shape mainly sets how early the jet locks. The persistent bias comes from the
scheme or from resolution: about 10 cells per R_ts, and a polar channel a few cells wide. The useful window for
r_inj is narrow (about 5 to 6 cells at 128^3), because the source must sit well inside R_ts.

### 10.2 Resolution: 192^3 with an 8-cell wind sphere mostly holds (measurement)

Run `data/hybrid/crab-tilt35-n192-rinj8`: tilt 35, hard reset, r_inj = 8 cells (0.083), R_ts about 14 cells.
8,662 steps, 229 s.

| t | spin-axis cone, all r | grid-z cone, all r | spin-axis cone, base r < 0.35 | grid-z cone, base |
|---|---|---|---|---|
| 12.0 | 0.62 | 0.00 | 0.38 | 0.00 |
| 15.2 | 0.57 | 0.02 | 0.26 | 0.03 |
| 18.4 | 0.56 | 0.00 | 0.39 | 0.00 |
| 20.3 | 0.38 | 0.08 | 0.15 | 0.12 |
| 21.0 | 0.26 | 0.15 | 0.13 | 0.14 |
| 21.6 | 0.24 | 0.17 | 0.31 | 0.00 |

- The jet holds the spin axis to t = 19.
- There is one excursion toward grid z at t = 20-21. Then the base swings back onto the spin axis.
- At 128^3 with a 6-cell sphere, the same drift was one-way and permanent.
- The slices show a wavy, beaded jet along the tilted axis. This looks like kink or pinch structure (a guess).

Reading: more cells across both the wind sphere and the termination shock remove most of the locking. A weaker
grid pull may remain, which the t = 20-21 excursion hints at. Whether it is grid pull or a real kink needs either
a second tilt at 192^3 or a less diffusive solver to separate. At 128^3, HLL plus PLM does not have enough cells
across the polar channel.

Updated question: can a better scheme give 192^3-like behaviour at 128^3? A 192^3 run costs about 4 minutes, and
our iteration budget is 5 minutes.

## 11. Decisions after the agent's derivation (2026-12-08)

A/B at 128^3, r_inj 4, to t = 8. Each entry gives spin-cone / grid-cone share and D4. The D4 statistic is about
0 for spin-axisymmetric flow and positive for grid preference.

| tilt | baseline | regular field (breg) | total pressure (ptot) | both |
|---|---|---|---|---|
| 0 | 0.57, D4 -0.03 | 0.63, -0.02 | 0.78, -0.02 | 0.74, -0.02 |
| 35 | 0.00 / 0.42, +0.26 | 0.00 / 0.41, +0.26 | 0.00 / 0.45, +0.26 | 0.00 / 0.43, +0.26 |
| 60 | 0.00 / 0.40, +0.24 | 0.00 / 0.41, +0.25 | 0.00 / 0.41, +0.24 | 0.00 / 0.42, +0.25 |

- At 128^3 nothing unlocks the jet. This agrees with the agent's estimate that the polar shock (about 1.6 cells)
  lies inside the 4-cell reset.
- ptot makes the aligned jet much stronger: 0.57 to 0.78 at t = 8.

At 192^3, r_inj 8, tilt 35, to t = 21.6:

| run | t = 16-17 | t = 21 |
|---|---|---|
| no fixes | D4 up to +0.075 | spin 0.22, grid 0.16, D4 +0.105 |
| breg + ptot | D4 up to +0.086, then recovers | spin 0.53, grid 0.00, D4 -0.015 |

With both fixes the jet holds the tilted axis to the end of the run. It shows one mid-run wobble. Whether that
wobble is a kink or grid pull is open.

Adopted as backbone CLI defaults: --n 192, --r-inj 8, --breg 1, --ptot 1. A run takes about 4 minutes.
Library defaults are unchanged (MHDFast ptot=0, setup breg=0), so the torch/CUDA check still compares like with like.

- **Next:** confirm with tilt 60, tilt 55 and an off-plane spin at 192^3, using D4 and the cone test.
- **Then:** HLLD. The agent found it halves the induction error and does not change the force error.
- **If 4 minutes is too slow:** 3 static nested 48^3 patches on a 128^3 base. The cost is about 1.74x a
  128^3 run, and the polar shock gets about 13 fine cells.
- **Parked:** the 19-point isotropic stencil, the cubed-sphere inner mesh and the exact face-flux reservoir.
- **Dropped:** the vector limiter and the smooth source. Neither helped.

## 12. Speed-up (2026-12-09)

The faces kernel took a runtime direction d. Indexing such as WL[5 + d] then forced its state arrays into local
memory, 176 B per thread. We now compile 3 kernels (faces0, faces1, faces2) with d as a compile-time constant.
The z kernel uses (32, 1, 8) blocks.

Per step at 192^3, faces went from 6.6 + 6.0 + 7.1 ms to 1.6 + 1.6 + 2.0 ms. Update is unchanged at 6.0 ms and
already runs at memory bandwidth. A step now takes 11.0 ms instead of 26.0 ms. A full 192^3 run takes 102 s
instead of 234 s. The torch/CUDA check still passes at 1.8e-6, and the tilt-35 run is identical to 3 decimals.

## 13. HLLD, the fused kernel and resolution (2026-12-09)

**HLLD.** Implemented twice: a textbook Miyoshi-Kusano form in torch (`mhd._hlld`) and the agent's compact form in
CUDA. They agree to 1e-5 after 200 tilted steps. `test_fast.py` passes Sod, the Alfven wave and Brio-Wu along x, y
and z. A stationary magnetised contact stays exactly sharp with HLLD (0 smeared cells) and smears over 10 cells
with HLL.

But in the tilt test HLLD locks the jet to the grid more than HLL does, at every resolution (measurement):

| grid | HLL D4 mean / max | HLLD D4 mean / max | HLL spin-cone mean | HLLD spin-cone mean |
|---|---|---|---|---|
| 192^3 | +0.019 / +0.086 | +0.163 / +0.218 | 0.54 | 0.30 |
| 224^3 | +0.041 / +0.115 | +0.106 / +0.210 | 0.50 | 0.37 |
| 256^3 | +0.031 / +0.112 | +0.099 / +0.163 | 0.39 | 0.43 |

Guess: HLL's leading viscosity is isotropic, as the agent's §3 shows. HLLD removes most of it, which leaves the
direction-split, grid-anisotropic errors in charge of the thin jet. The backbone default is HLL (`--hlld 0`), and
HLLD stays available. Open question for the agent: a low-dissipation solver whose remaining error is isotropic.

**Fused kernel `march`.** One kernel per RK stage. Each block marches a 32 x 8 column along z. The plane with its
halo sits in shared memory, the z stencil in registers, and face fluxes never leave the chip.
- Primitives are rebuilt from the conserved state on load, with the same formulas and floors, so the primitive
  copy never goes to memory.
- Leftover face jobs are spread across 2 warps.
- HLLD's branches end in one scalar flux formula, which removed a register spill.

At 192^3, a step takes 4.3 ms, down from 11.6 (faces + update) and 26 ms at the start of 2026-12-09. Kernel time
equals wall time. The result matches the old path to 8e-6.

**Resolution.** The default is now 224^3 with r_inj = n/24 cells (the same physical radius as 8 cells at 192^3).
Solver time is 69 s, below the 102 s that 192^3 took before the speed-up. 256^3 takes 116 s of solver time.
Snapshot writes now run on a background thread. Writes are 0.5 s each when the disk is idle, but they slowed
sharply in some runs. Something else on the machine competes for the disk (cause not found).
