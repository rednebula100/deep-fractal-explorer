# Deep-zoom architecture and research notes

## The failure in the original renderer

The old shader combined float32 world coordinates with fixed hit and normal epsilons that became smaller than one float ULP near coordinates of magnitude one. Neighboring normal samples then collapsed onto the same representable value. Fixed iteration budgets, a large worst-case ray/orbit loop, and no temporal filtering made the resulting discontinuities look like an untuned television signal.

Version 2 treats accuracy as a screen-space problem:

1. Compute the world-space footprint of one pixel from camera distance, FOV, and internal height.
2. Derive hit and normal tolerances from that footprint, with a precision-tier numeric floor.
3. March conservatively and retain the closest distance candidate.
4. In deep mode, widen the footprint into a small pixel cone so structures far below a pixel do not alternate between hit and miss.
5. Accumulate deterministic low-discrepancy sub-pixel samples only while the view is still.

## Current coordinate representation

JavaScript keeps camera and focus coordinates as binary64. Each component is split into two float32 values:

```text
coordinate = high + low
```

The deep shader implements error-compensated add, subtract, multiply, divide, and square root operations. Power 8 is evaluated through three complex squarings for both angular pairs. This preserves substantially more local coordinate information than one GPU float, but it remains a fixed-precision method.

The UI calls this tier `DF48`: the effective precision is operation- and driver-dependent, so it intentionally avoids promising the full 48 bits for every long orbit.

## Why arbitrary precision cannot run per pixel

WebGL 2 fragment shaders expose float32, not native float64 or BigFloat. Running hundreds-of-digit software arithmetic for every pixel, ray step, and orbit iteration would be far too slow for an interactive 3D renderer. Arbitrary precision therefore belongs in a sparse reference computation, not in every GPU invocation.

## Proposed perturbation tier

The next tier should be implemented as an optional worker/WASM subsystem:

```text
BigFloat worker
  -> reference camera ray / reference Mandelbulb orbit
  -> compressed high-precision orbit buffer
  -> GPU delta-ray and delta-orbit evaluation
  -> glitch metric and validity mask
  -> rebase or request a new reference when invalid
  -> progressive tiles and temporal accumulation
```

Required research and validation work:

1. Derive and numerically verify a Power-8 3D perturbation recurrence, including derivative propagation for the distance estimator.
2. Establish a bound for when neglected higher-order delta terms invalidate an orbit.
3. Implement reference rebasing and multiple references for wide fields of view.
4. Keep camera origin and reference selection in arbitrary precision while rays use local deltas.
5. Add a deterministic CPU oracle and compare random GPU samples across zoom decades.
6. Schedule tiles by visual importance so navigation stays responsive while references are generated.

## Acceptance gates for that tier

- No false hit/miss flicker while the camera is stationary.
- Stable output at 100, 250, and 500 decimal-digit coordinate offsets against a CPU oracle.
- A visible low-resolution preview within 100 ms after input on a mid-range GPU.
- Cancellation of obsolete BigFloat work when the camera moves.
- Automatic fallback to DF48 when a reference is unavailable or invalid.

Until those gates pass, the application should label DF48 honestly and avoid displaying an arbitrary decimal zoom counter.
