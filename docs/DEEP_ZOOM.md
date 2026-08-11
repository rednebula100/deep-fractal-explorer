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

## Perturbation foundation status

The first experimental foundation is now implemented behind the Precision Lab panel:

- Decimal coordinate vectors retain offsets down to at least `1e-500` without passing through binary64.
- A dedicated Web Worker computes Power-8 reference positions and radii at 80–500 decimal digits.
- Forward-mode automatic differentiation evaluates the full `3x3` Jacobian of the Power-8 map at every reference step.
- Orbit positions, radii, and Jacobians return as transferable `Float64Array` buffers, so the browser does not clone large orbit payloads.
- A CPU oracle compares the Jacobian recurrence with a directly evaluated nearby high-precision orbit.
- Singular references on the polar axis are marked instead of silently treated as valid perturbation references.
- Reference positions are split into high/low GPU textures and Jacobians are packed as three row texels per step.
- Below the DF48 trigger, the shader can propagate first-order deltas for Power 8 at distortion 1.0.
- A relative-delta validity gate rejects a reference before the linear approximation diverges and falls back per sample to the DF48 evaluator.
- Deep `Dive ×10` actions automatically replace the reference around the new center; rapid dives cancel superseded Worker jobs.

The linearized delta recurrence for the three-dimensional map `P` is:

```text
Z[n + 1] = P(Z[n]) + C
deltaZ[n + 1] = J_P(Z[n]) * deltaZ[n] + deltaC + O(|deltaZ[n]|^2)
```

Unlike the quadratic 2D Mandelbrot recurrence, the omitted nonlinear term is not currently available as a compact exact formula for the spherical Power-8 Mandelbulb. The GPU path therefore tracks a validity metric and falls back before the quadratic remainder becomes visually significant.

The first GPU prototype now exercises that recurrence, but it is still a `P-DF48` bridge rather than arbitrary-depth rendering: GPU deltas and Jacobians are float-based, the current camera anchor originates from a binary64 surface hit, and automatic rebasing keeps only one local reference. The next gate is an exponent-scaled delta representation plus multi-reference tiles.

## P-XR extended-range milestone

The next gate is now implemented as `P-XR`:

- Camera scale is a normalized hardware mantissa plus a separate base-2 exponent, and remains non-zero beyond `1e-500`.
- Camera anchors remain Decimal strings. A worker brackets the center-ray boundary and selects a slightly interior, non-escaping reference instead of trusting the approximate binary64 hit.
- GPU orbit deltas use the same mantissa/exponent separation. Matrix products and additions align exponents explicitly instead of underflowing to zero.
- Distance-estimator derivatives also carry a separate exponent, and the shader divides distance by camera scale in log space before ray marching in normalized local units.
- Eight Jacobian steps are pre-composed as affine blocks. A conservative prefix-norm bound allows a block only while every omitted delta remains far below the reference radius.
- When a delta becomes large enough to be representable normally, the shader leaves the first-order recurrence and evaluates a nonlinear difference around the reference orbit.
- CPU tests retain and propagate a `1e-500` delta and agree with a 620-digit Decimal matrix oracle to within `2e-15` relative error.

This removes the old coordinate-range wall, but it does not make the renderer mathematically infinite. The renderer rolls back a Dive when boundary locking fails instead of displaying a fake zoom.

## P-XR×5 multi-reference milestone

The single-patch accuracy wall is now replaced by a streamed reference pool:

- The center reference becomes usable immediately. Four corner references are refined sequentially in a second worker, so Decimal work does not block the renderer and superseded zooms cancel stale tile jobs.
- Reference positions, Jacobians, conditioning radii, and affine blocks are packed into independent rows of four GPU textures. A sample selects the closest reference center in normalized local coordinates.
- Tile offsets retain the scale at which their references were built and are reprojected into the current camera scale every frame; wheel zooms also request a new pool after a two-decimal-digit drift.
- The linear validity gate now includes distance to both the origin and the Mandelbulb polar axis, where the spherical power map becomes ill-conditioned. Affine blocks use the minimum conditioning radius across every omitted step.
- A Pauldelbrot-style orbit-collapse test rejects a patch when the perturbed orbit becomes much smaller than its reference orbit.
- Once a perturbation is too large for the linear Jacobian approximation, the shader evaluates the nonlinear difference `F(Z + delta) - F(Z) + deltaC`. It never reconstructs the exact deep coordinate as one float32 value.

## Adaptive feedback and atomic-pan milestone

The fixed corner pool and disabled deep pan have now been replaced:

- Right-drag moves the arbitrary-depth camera immediately in normalized local coordinates. Wheel and Dive scale the local offset inversely, preserving the same absolute Decimal center until a replacement reference is ready.
- Reference builds carry a camera revision. A worker result is committed atomically only if no later pan, zoom, or orbit changed the view; stale work is discarded and rescheduled without jumping the camera.
- A dedicated 9×5 RGBA8 GPU pass records rays for which perturbation, nonlinear continuation, and orbit-quality checks all failed. The strongest and most spatially separated failed samples become the next boundary-reference rays.
- The diagnostic pass runs again after each accepted secondary reference. This directs later work at unresolved glitches instead of spending all four references on fixed corners.
- A failed nearest orbit retries the next two closest references. This turns critical-orbit conditioning from an all-or-nothing visual hole into a selective fallback cost paid only by already-invalid samples.

## P-XR-FR full-range reference milestone

The remaining numeric-range wall inside the reference itself is now removed:

- Every Decimal reference position, radius, and `3x3` Jacobian is encoded as a shared binary exponent plus normalized mantissas before it leaves the worker. The legacy Float64 payload remains only for the shallower compatibility path.
- The decimal-to-binary conversion uses normalized exponentiation by squaring instead of multiplying a large decimal exponent by `log2(10)`. A `1e-500` reference reconstructs at roughly `1e-15` relative error before the final GPU float32 upload.
- Jacobian generation is adaptive: ordinary orbit steps retain the faster float64 automatic-differentiation path, while tiny or near-axis steps use Decimal dual arithmetic and increment a visible full-range-step diagnostic.
- The GPU reads reference positions, radii, conditioning radii, and Jacobians in exponent-separated form. Escape, collapse, conditioning, derivative, and distance-estimator comparisons stay in scaled or log space.
- Nonlinear continuation now evaluates homogeneous Power 8 directly on scaled vectors, so it no longer rejects a sample merely because its reference or delta exponent is below the float32 range.
- Affine BLA blocks remain the fast path, while an extreme-range block falls back to exact per-step scaled recurrence in this milestone.

This milestone removed exponent-range underflow, but its fixed eight-step blocks and 320-step reference cap left the next performance wall.

## P-XR-HBLA hierarchical BLA milestone

The fixed block wall is now replaced by a non-conformal BLA hierarchy:

- Each reference step starts with the affine delta map `delta' = J delta + deltaC`. Adjacent maps merge as `A = A2 A1` and `B = A2 B1 + B2`, producing aligned 2, 4, 8, … step levels with `O(M)` total blocks.
- Matrices are normalized after every CPU multiply and add. Their mantissas and base-2 exponents stay separate, so a hierarchy can include the same extreme-range Jacobians that previously disabled fixed blocks.
- Prefix matrix-norm bounds and the minimum axis-conditioning radius merge with each block. The fragment shader searches from the longest aligned level downward and applies only the first skip whose conservative error budget is valid.
- Distance-estimator recurrence is packed as its own scalar affine transform `d' = a d + b`. A long BLA skip therefore no longer replays every omitted derivative step inside the shader.
- BLA levels occupy separate texture rows. A 512-step reference uses nine levels and exactly the WebGL 2 minimum-guaranteed 2048-texel width, while five references remain separate in the texture height.
- Packed hierarchies are cached by reference object, so adding a feedback-driven secondary reference does not rebuild every previously accepted hierarchy on the main thread.
- The adaptive reference budget now grows to 512 steps. The per-ray perturbation loop remains capped at 192 operations, but a valid hierarchy skip can consume hundreds of reference steps in one operation.

This milestone still used a first-order axis-conditioning gate. Difficult nonlinear regions could therefore fall through to a subtraction of two almost equal spherical-power values.

## P-XR-JET2 Hessian and pole-chart milestone

The first nonlinear remainder and polar-axis walls are now handled explicitly:

- Forward-mode automatic differentiation carries a symmetric `3x3` Hessian for each of the three Power-8 outputs. Ordinary steps compute the tensor on the unit direction and use the map's degree-eight homogeneity to restore the `radius^6` scale; extreme and near-axis steps use the full Decimal second-order dual path.
- The 27 tensor entries share a full-range binary exponent. Symmetry reduces the GPU payload to 18 mantissas in six texture rows per reference step, so a 512-step jet texture is `512x6` (48 KiB) instead of increasing the already max-width HBLA texture.
- The transverse pole radius `sqrt(x^2 + z^2)` has its own mantissa and exponent. It survives even when `x` and `z` are more than 324 decimal orders below the axial component and disappear from the reference's shared vector exponent.
- Each HBLA block now carries a transported curvature envelope. Lookup accepts a skip only when the full affine path remains inside the Cartesian pole chart and the accumulated `1/2 H delta^2` error stays at least ten binary bits below the predicted delta scale.
- A per-step sample first tries the affine Jacobian recurrence. If its second-order remainder is too large, the shader evaluates `J delta + 1/2 H[delta, delta] + deltaC` directly in exponent-separated form. This avoids the unstable `F(Z + delta) - F(Z)` subtraction that produced static-like pixels at deep zoom.
- The quadratic chart is accepted only when an inflated third-order envelope keeps the remaining `O(|delta|^3)` term below the same accuracy budget. Outside that chart the old nonlinear continuation remains as a last resort, and exact-axis references remain invalid so GPU feedback can request a healthier nearby orbit.
- A 160-digit, 512-step non-escaping reference builds 512 valid jets in about 1.1 seconds on the development machine. The same 620-digit orbit remains about 8.3 seconds off-thread; hierarchy and jet packing take about 16 ms.

This is a bounded second-order local model, not unrestricted interval arithmetic. The Hessian and third-order envelopes are deliberately inflated analytic bounds for a half-pole-radius Cartesian chart. Exact polar-axis crossings and a ray that leaves every available chart can still exhaust the 192-operation budget. Higher-order multivariate series remain deferred because coefficient storage grows rapidly and the spherical chart must remain explicit at every order.

## P-XR-ATLAS mid-orbit rebasing milestone

The multiple references now form an orbit atlas instead of acting only as whole-orbit retries:

- The primary worker retains its exact Decimal orbit. Each secondary worker subtracts that orbit from its own before rounding, then returns `R_j - R_0` as normalized vector mantissas plus a shared binary exponent for every step. Reference separations around `1e-120` therefore survive even when both absolute coordinates round to the same binary64 value.
- When a pixel's active delta approaches its pole-chart boundary, enters nonlinear fallback, or satisfies the perturbation glitch pressure test, the shader compares all available charts at the current iteration. The score is `log2(|delta_j|) - log2(poleRadius_j)` with explicit chart and glitch validity gates.
- Switching from orbit `i` to `j` uses `delta_j = delta_i + (R_i - R_0) - (R_j - R_0)`. The actual pixel orbit and distance derivative continue at the same iteration; there is no restart and the new chart may immediately resume HBLA or JET2 evaluation.
- GPU feedback now samples a `13x7` diagnostic grid and requests references only for rays that remain invalid after rebasing. Empty feedback ends atlas construction instead of speculatively building four corner references. Each accepted reference triggers another diagnostic pass, matching the finite-progress strategy used by automatic glitch correction.
- The existing whole-orbit retry remains as a final numerical diversity fallback, but most pole and cancellation pressure can now be resolved inside a single perturbation pass.
- Encoding one 160-digit, 513-vector inter-reference orbit takes about 27 ms on the development machine. Its CPU mantissa/exponent payload is about 14 KiB and its packed GPU row is about 8 KiB, so the atlas metadata is small compared with the Hessian and HBLA textures.

The atlas is intentionally capped at five references and its GPU delta mantissas remain float32. It greatly reduces chart exhaustion but does not make the spherical Power-8 map differentiable on the exact polar axis. A future tier can add a genuinely axis-regular map representation or higher-order local series.

## Research sources

- [Daniel White's original Mandelbulb account and deep-zoom examples](https://www.skytopia.com/project/fractal/mandelbulb.html)
- [Claude Heiland-Allen, perturbation chapter and reference-orbit method](https://mathr.co.uk/mandelbrot/book-draft-2014-03-13-web.pdf)
- [Claude Heiland-Allen, deep zoom rescaling, glitch detection, and series practice](https://www.mathr.co.uk/blog/2021-05-14_deep_zoom_theory_and_practice.html)
- [Claude Heiland-Allen, perturbation overview and reference/delta split](https://mathr.co.uk/web/m-perturbation.html)
- [Claude Heiland-Allen, series approximation and its coefficient-growth limit](https://mathr.co.uk/web/m-series-approximation.html)
- [Fraktaler 3, BLA lookup, singular-value validity, and critical references](https://fraktaler.mathr.co.uk/fraktaler-3-1.2.html)
- [Claude Heiland-Allen, rebasing and non-conformal BLA construction](https://www.mathr.co.uk/web/deep-zoom.html)
- [Parisé, Breton, and Rochon, algebraic foundation and spherical Power maps for the Mandelbulb](https://arxiv.org/abs/2206.06332)
- [CMI Analysis II notes, multivariate Taylor remainder and Hessian](https://www.cmi.ac.in/~pramath/ANA2/Lectures/Lecture16.pdf)
- [Notre Dame curvilinear-coordinate notes, non-uniqueness of spherical coordinates on the axis](https://www3.nd.edu/~powers/ame.60612/notes/notes.pdf)
- [Claude Heiland-Allen, multi-reference perturbation glitch study](https://mathr.co.uk/blog/2014-03-31_perturbation_glitches.html)
- [Kalles Fraktaler manual, automatic glitch correction and reference selection](https://mathr.co.uk/kf/manual.html)
- [Claude Heiland-Allen, rebasing, critical orbits, and multiple references](https://www.mathr.co.uk/blog/2022-02-21_deep_zoom_theory_and_practice_again.html)
- [Distance Estimation for Hybrid Escape Time Fractals](https://mathr.co.uk/tmp/hybrid-de.pdf)
- [GLSL ES specification: `highp` is IEEE-754 single precision](https://registry.khronos.org/OpenGL/specs/es/3.2/GLSL_ES_Specification_3.20.html)
- [decimal.js arbitrary-precision API and independent precision contexts](https://mikemcl.github.io/decimal.js/)
- [Web Worker transferable object semantics](https://developer.mozilla.org/en-US/docs/Web/API/Web_Workers_API/Transferable_objects)
