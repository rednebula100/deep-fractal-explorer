# Deep Fractal Explorer

**Live demo:** https://rednebula100.github.io/deep-fractal-explorer/

A real-time Mandelbulb explorer built for calm, continuous dives instead of noisy demo-scene rendering. Version 2 replaces the original p5.js fragment-shader prototype with a WebGL 2 renderer, progressive temporal accumulation, adaptive interaction quality, and a two-float deep-coordinate path.

## Restored v1 experience

- The original two-color orbit-trap gradient is explicit again; neither color is synthesized from a single "main" color.
- X-Ray is once again a dedicated volumetric integration mode instead of a surface-miss highlight.
- Center Lock is restored, and start/reset/auto-pilot use a centered overview framing.
- High-Res Preview increases internal resolution and accumulation quality while the view is still.
- High-resolution PNG export renders into a separate 1–3x target with 1x1–4x4 temporal AA, up to GPU and memory-safe limits.
- Fine `0.001` Power entry, Space randomize, `S` export, and `X` X-Ray shortcuts are restored.

## What changed in v2

- Stable, screen-space sphere-tracing tolerances instead of fixed microscopic epsilon values.
- Conservative marching and best-candidate recovery for thin fractal folds.
- Four-tap tetrahedral normals whose sample radius follows the visible pixel footprint.
- Halton-jittered progressive accumulation for still frames (1–64 samples).
- Lower resolution, ray-step count, and orbit count only while the camera is moving.
- A fast Power-8 path based on repeated complex squaring instead of trigonometry.
- A high/low two-float (`DF48`) Power-8 path below a camera distance of `2.5e-4`.
- Pixel-cone filtering in deep mode to prevent sub-pixel islands from turning into TV-static edges.
- Focus-aware wheel zoom and a staged `Dive ×10` action that refines the center surface before moving.
- Render-on-demand scheduling: after accumulation finishes, the GPU stops rendering.
- Responsive glass UI, WebGL context-loss handling, screenshots, auto-pilot, and X-Ray mode.

## Precision tiers

| Tier | Trigger | Purpose | Honest limit |
| --- | --- | --- | --- |
| FP32 | Normal navigation | Fast general-power Mandelbulb | World-space float precision |
| DF48 | Power 8, distance `< 2.5e-4` | High/low coordinate arithmetic and stable local rays | Practical deep exploration, not arbitrary precision |
| P-DF48 | Power 8, distortion 1, deep reference available | BigFloat CPU reference plus first-order GPU Jacobian deltas | Experimental float delta path; not yet hundreds of digits |
| P-XR-ATLAS×1…5 | Power 8, boundary-refined deep reference active | Full-range Jacobian/Hessian jets, curvature-gated hierarchical BLA, independent pole charts, mid-orbit reference rebasing, failure-driven references, log-distance marching | 500-digit range and 512-step reference hierarchies are tested; exact-axis crossings can still consume the finite per-ray operation budget |

The P-XR-ATLAS path keeps camera anchors as decimal strings and encodes view scale, reference positions, radii, pole radii, Jacobians, Hessians, deltas, derivatives, BLA transforms, and inter-reference orbit deltas as normalized mantissas plus base-2 exponents. The worker builds an `O(M)` hierarchy of 2, 4, 8, … step affine approximations; each GPU sample selects the longest aligned skip whose propagated Hessian remainder stays below the accuracy budget. When one affine step is not accurate enough, the shader evaluates the local Cartesian jet `J delta + 1/2 H[delta, delta]` without subtracting two nearly equal spherical-power values. When a pole chart or glitch margin collapses, it can switch to a safer reference during the same orbit instead of restarting the whole estimate. GPU feedback adds references only where the atlas still fails. This is a real extended-range renderer, but it is not a proof of unlimited correct geometry. See [the deep-zoom design note](docs/DEEP_ZOOM.md).

## Run locally

Requirements: Node.js 20.19 or newer and a WebGL 2 capable browser.

```bash
npm install
npm run dev
```

Production validation:

```bash
npm run check
```

## Controls

- Left drag: orbit
- Right drag or Shift-drag: pan
- Wheel: focus on the surface under the pointer and zoom
- Dive ×10: refine the center hit point and move one safe decade closer
- Center Lock: keep navigation framed around the complete Mandelbulb
- High-Res Preview: converge a denser, 64-sample still preview
- `S`: render and save a high-resolution PNG
- `X`: toggle volumetric X-Ray
- `Space`: randomize the fractal and its two-color palette
- `R`: reset view
- `H`: hide or show the interface

Power 8 is the optimized and deep-precision path. Other powers remain available in FP32 for exploration.
At P-XR-ATLAS depths, orbit rotation, zoom, and right-drag panning stay available. Panning moves immediately in reference-relative local coordinates; after input settles, a Decimal anchor is computed off-thread and committed only if the view has not moved again.

## Performance model

During motion, adaptive mode renders at 62% of the selected scale, uses one sample, and reduces ray/orbit work. Once input stops, the renderer reallocates at the requested scale and progressively converges. Render targets are capped at 3.6 megapixels to avoid accidental high-DPI stalls.

The stats panel reports the internal render size, submitted frame time, accumulation count, and active precision tier. GPU time varies by driver; the UI value is a smoothed CPU submission measurement, not a hardware timer query.

## Browser support

WebGL 2 and high-precision fragment floats are required. The renderer requests a high-performance GPU and falls back from half-float accumulation to 8-bit accumulation if the color-buffer extension is unavailable.

## License

Apache-2.0. See [LICENSE](LICENSE).
