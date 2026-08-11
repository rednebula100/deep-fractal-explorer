import * as THREE from 'three';
import './styles.css';
import { CameraController } from './engine/CameraController.js';
import { ReferenceOrbitClient } from './precision/ReferenceOrbitClient.js';
import { FractalRenderer } from './renderer/FractalRenderer.js';

const settings = {
  power: 8,
  orbitIterations: 16,
  distortion: 1,
  colorA: '#80ccff',
  colorB: '#ffffff',
  contrast: 0.7,
  lightAngle: 0.8,
  maxSteps: 200,
  idleSamples: 24,
  renderScale: 1,
  exportAA: 2,
  exportScale: 2,
  adaptive: true,
  highQuality: false,
  colorAnimation: false,
  xray: false,
};

const canvas = document.querySelector('#fractal-canvas');
const errorPanel = document.querySelector('#errorPanel');
const errorMessage = document.querySelector('#errorMessage');
let renderer;
let controller;
let referenceClient;
let referenceTileClient;
let latestReference;
let referencePool = [];
let animationFrame = 0;
let lastTimestamp = performance.now();
let colorDrift = false;
let lastStatsUpdate = 0;
let autoPilotButton;
let centerLockButton;
let referenceBuildId = 0;
let referenceTileBuildId = 0;
let lastReferenceDepthDigits = 0;

function showError(error) {
  errorMessage.textContent = error instanceof Error ? error.message : String(error);
  errorPanel.hidden = false;
  console.error(error);
}

function scheduleFrame() {
  if (!animationFrame) animationFrame = requestAnimationFrame(frame);
}

function invalidate(interacting = controller?.interacting ?? false) {
  renderer?.invalidate(interacting || controller?.autoPilot || colorDrift);
  scheduleFrame();
}

function updateStats(stats, timestamp) {
  if (!stats || (timestamp - lastStatsUpdate < 100 && stats.sample < stats.targetSamples)) return;
  lastStatsUpdate = timestamp;
  document.querySelector('#zoomValue').textContent = controller.getZoomLabel();
  document.querySelector('#frameValue').textContent = `${stats.frameMs.toFixed(1)} ms`;
  document.querySelector('#sampleValue').textContent = `${stats.sample} / ${stats.targetSamples}`;
  const precision = (controller.deepZoomActive || controller.distance < 2.5e-4)
    && Math.abs(settings.power - 8) >= 0.0005 ? 'FP32 limit' : stats.precision;
  document.querySelector('#precisionValue').textContent = precision;
  const qualityMode = settings.highQuality ? 'HQ · ' : '';
  document.querySelector('#qualityBadge').textContent = `${stats.width}×${stats.height} · ${qualityMode}${precision}`;
}

function frame(timestamp) {
  animationFrame = 0;
  try {
    const deltaSeconds = Math.min((timestamp - lastTimestamp) / 1000, 0.1);
    lastTimestamp = timestamp;
    const moving = controller.update(deltaSeconds);
    if (moving || colorDrift) renderer.invalidate(true);
    const stats = renderer.render(controller, colorDrift ? timestamp / 1000 : 0);
    updateStats(stats, timestamp);
    if (controller.deepZoomActive && !controller.interacting) {
      const depthDigits = Math.floor(controller.getDepthDigits());
      const referenceButton = document.querySelector('#referenceBtn');
      if (controller.needsDeepReferenceRebase() && !referenceButton.disabled) {
        void buildReference({ automatic: true, rollbackOnFailure: false });
      } else if (Math.abs(depthDigits - lastReferenceDepthDigits) >= 2 && !referenceButton.disabled) {
        void buildReference({ automatic: true });
      }
    }
    if (renderer.hasWork() || controller.autoPilot || colorDrift) scheduleFrame();
  } catch (error) {
    showError(error);
  }
}

function bindRange(id, outputId, key, format, parse = Number) {
  const input = document.querySelector(`#${id}`);
  const output = document.querySelector(`#${outputId}`);
  const apply = (interactive) => {
    settings[key] = parse(input.value);
    output.textContent = format(settings[key]);
    invalidate(interactive);
  };
  input.addEventListener('input', () => apply(true));
  input.addEventListener('change', () => apply(false));
}

function setPressed(button, value) {
  button.setAttribute('aria-pressed', String(value));
}

function syncCameraUi() {
  if (autoPilotButton) setPressed(autoPilotButton, controller.autoPilot);
  if (centerLockButton) setPressed(centerLockButton, controller.centerLocked);
}

async function buildSecondaryReferences({
  buildId,
  precisionDigits,
  referenceIterations,
  depthDigits,
}) {
  const tileBuildId = ++referenceTileBuildId;
  const referenceStatus = document.querySelector('#referenceStatus');
  const localOrigin = controller.getReferenceCenter(precisionDigits);
  const scale = controller.getScaleDecimal(precisionDigits);
  let totalDurationMs = latestReference?.durationMs ?? 0;
  const requestedOffsets = [];

  for (let tileIndex = 0; tileIndex < 4; tileIndex += 1) {
    if (buildId !== referenceBuildId || tileBuildId !== referenceTileBuildId) return;
    let pressure;
    try {
      pressure = renderer.findReferencePressure(controller);
    } catch (error) {
      referenceStatus.dataset.state = 'error';
      referenceStatus.textContent = `GPU feedback paused: ${error instanceof Error ? error.message : String(error)}`;
      return;
    }
    const nextOffset = pressure.offsets.find(([candidateX, candidateY]) => (
      requestedOffsets.every(([previousX, previousY]) => (
        Math.hypot(candidateX - previousX, candidateY - previousY) > 0.18
      ))
    ));
    if (!nextOffset) {
      const fullRangeSteps = referencePool.reduce(
        (sum, orbit) => sum + orbit.fullRangeJacobianSteps,
        0,
      );
      const hierarchyLevels = Math.max(
        ...referencePool.map((orbit) => Math.ceil(Math.log2(Math.max(1, orbit.steps)))),
      );
      referenceStatus.dataset.state = 'success';
      referenceStatus.textContent = `${precisionDigits} digits · ${referencePool.length}/5 atlas charts · stable GPU feedback ${pressure.invalidPixels}/${pressure.sampleCount} · ${hierarchyLevels}-level HBLA/JET2 + orbit rebasing · ${fullRangeSteps} full-range steps · ${totalDurationMs.toFixed(1)} ms total`;
      return;
    }
    const [localX, localY] = nextOffset;
    requestedOffsets.push(nextOffset);
    const center = controller.getReferenceTileSeed(localX, localY, precisionDigits);
    try {
      const reference = await referenceTileClient.compute({
        center,
        localOrigin,
        precisionDigits,
        iterations: referenceIterations,
        includeExact: true,
        includeJacobians: true,
        jacobianPrecision: 'adaptive',
        rebaseOriginOrbit: referencePool[0].exactOrbit,
        refineSurface: {
          direction: controller.getReferenceTileDirection(localX, localY),
          scale,
          iterations: 64,
          refinementBits: depthDigits < 10 ? 18 : 12,
          interiorBias: 0.002,
        },
      });
      if (buildId !== referenceBuildId || tileBuildId !== referenceTileBuildId) return;
      if (!reference.refinement?.bracketed || reference.escaped || reference.singularSteps) continue;
      referencePool.push(reference);
      totalDurationMs += reference.durationMs;
      renderer.setReferenceOrbitSet(referencePool);
      referenceStatus.dataset.state = 'success';
      const fullRangeSteps = referencePool.reduce((sum, orbit) => sum + orbit.fullRangeJacobianSteps, 0);
      const hierarchyLevels = Math.max(
        ...referencePool.map((orbit) => Math.ceil(Math.log2(Math.max(1, orbit.steps)))),
      );
      referenceStatus.textContent = `${precisionDigits} digits · ${referencePool.length}/5 atlas charts · GPU feedback ${pressure.invalidPixels}/${pressure.sampleCount} · ${hierarchyLevels}-level HBLA/JET2 + orbit rebasing · ${referenceIterations} jets each · ${fullRangeSteps} full-range steps · ${totalDurationMs.toFixed(1)} ms total`;
      invalidate(false);
    } catch (error) {
      if (error?.name === 'AbortError') return;
      if (buildId === referenceBuildId && tileBuildId === referenceTileBuildId) {
        referenceStatus.dataset.state = 'success';
        referenceStatus.textContent = `${precisionDigits} digits · ${referencePool.length}/5 references · secondary refinement paused`;
      }
      return;
    }
  }
}

async function buildReference({ automatic = false, rollbackOnFailure = automatic } = {}) {
  const digitsSlider = document.querySelector('#digitsSlider');
  const referenceButton = document.querySelector('#referenceBtn');
  const referenceStatus = document.querySelector('#referenceStatus');
  const diveButton = document.querySelector('#diveBtn');
  if (Math.abs(settings.power - 8) >= 0.0005 || Math.abs(settings.distortion - 1) >= 0.0005) {
    renderer.clearReferenceOrbit();
    if (!automatic) {
      referenceStatus.dataset.state = 'error';
      referenceStatus.textContent = 'Power 8 and distortion 1.0 are required for the GPU reference prototype.';
    }
    return;
  }

  const buildId = ++referenceBuildId;
  referenceTileBuildId += 1;
  referenceTileClient.cancel('A newer reference set is being built.');
  const requestedDigits = Number.parseInt(digitsSlider.value, 10);
  const depthDigits = Math.ceil(controller.getDepthDigits());
  const precisionDigits = Math.min(2000, Math.max(requestedDigits, depthDigits + 80));
  const willUseExtendedRange = controller.deepZoomActive || controller.distance < 2.5e-3;
  const referenceIterations = willUseExtendedRange
    ? Math.min(512, Math.max(64, settings.orbitIterations, 64 + Math.ceil(depthDigits * 1.4)))
    : settings.orbitIterations;
  const referenceCenter = controller.getReferenceCenter(precisionDigits);
  const navigationRevision = controller.getDeepNavigationRevision();
  referenceButton.disabled = true;
  if (automatic) diveButton.disabled = true;
  referenceStatus.dataset.state = 'working';
  referenceStatus.textContent = automatic
    ? `Auto-rebasing ${precisionDigits}-digit GPU reference...`
    : `Computing ${precisionDigits}-digit orbit off the render thread...`;
  try {
    const reference = await referenceClient.compute({
      center: {
        x: referenceCenter.x,
        y: referenceCenter.y,
        z: referenceCenter.z,
      },
      precisionDigits,
      iterations: referenceIterations,
      includeExact: true,
      includeJacobians: true,
      jacobianPrecision: 'adaptive',
      refineSurface: willUseExtendedRange ? {
        direction: controller.getReferenceDirection(),
        scale: controller.getScaleDecimal(precisionDigits),
        iterations: 64,
        refinementBits: depthDigits < 10 ? 20 : 16,
        interiorBias: 0.002,
      } : undefined,
    });
    if (buildId !== referenceBuildId) return;
    if (navigationRevision !== controller.getDeepNavigationRevision()) {
      referenceStatus.dataset.state = 'working';
      referenceStatus.textContent = 'View moved during reference computation; scheduling a fresh anchor.';
      invalidate(false);
      return;
    }
    if (reference.refinement && (!reference.refinement.bracketed || reference.escaped)) {
      if (rollbackOnFailure) controller.rollbackDeepDive();
      else controller.cancelDeepPanRebaseRequest();
      referenceStatus.dataset.state = 'error';
      const failure = reference.refinement.bracketed
        ? 'Boundary reference escaped after interior bias.'
        : 'Boundary lock was lost.';
      referenceStatus.textContent = rollbackOnFailure
        ? `${failure} The last deep step was rolled back.`
        : `${failure} The current view was preserved.`;
      return;
    }
    latestReference = reference;
    reference.localOffset = [0, 0, 0];
    reference.scaleDescriptor = controller.getScaleDescriptor();
    referencePool = [reference];
    const singularNote = reference.singularSteps ? ` · ${reference.singularSteps} singular` : '';
    const fullRangeNote = reference.fullRangeJacobianSteps
      ? ` · ${reference.fullRangeJacobianSteps} full-range steps`
      : '';
    const hierarchyNote = reference.steps > 1
      ? ` · ${Math.ceil(Math.log2(reference.steps))}-level HBLA/JET2/ATLAS`
      : '';
    const refinementNote = reference.refinement
      ? reference.refinement.bracketed
        ? ` · boundary refined (${reference.refinement.arithmetic})`
        : ' · boundary bracket missed'
      : '';
    if (reference.singularSteps) renderer.clearReferenceOrbit();
    else {
      renderer.setReferenceOrbitSet(referencePool);
      if (controller.deepZoomActive || controller.distance < 2.5e-3) {
        controller.activateDeepZoom(reference.center, precisionDigits);
        lastReferenceDepthDigits = Math.floor(controller.getDepthDigits());
      }
    }
    referenceStatus.dataset.state = reference.singularSteps ? 'error' : 'success';
    const gpuState = reference.singularSteps ? 'GPU rejected' : automatic ? 'GPU auto-rebased' : 'GPU reference ready';
    referenceStatus.textContent = `${precisionDigits} digits · 1/5 atlas charts · ${reference.steps} Jacobians · ${gpuState} · ${reference.durationMs.toFixed(1)} ms${hierarchyNote}${fullRangeNote}${singularNote}${refinementNote}`;
    if (!reference.singularSteps && (controller.deepZoomActive || controller.distance < 2.5e-3)) {
      void buildSecondaryReferences({
        buildId,
        precisionDigits,
        referenceIterations,
        depthDigits,
      });
    } else if (reference.singularSteps && !rollbackOnFailure) {
      controller.cancelDeepPanRebaseRequest();
    }
  } catch (error) {
    if (buildId === referenceBuildId && error?.name !== 'AbortError') {
      if (!rollbackOnFailure) controller.cancelDeepPanRebaseRequest();
      referenceStatus.dataset.state = 'error';
      referenceStatus.textContent = error instanceof Error ? error.message : String(error);
    }
  } finally {
    if (buildId === referenceBuildId) {
      referenceButton.disabled = false;
      diveButton.disabled = false;
    }
  }
}

function bindUi() {
  const powerSlider = document.querySelector('#powerSlider');
  const powerNumber = document.querySelector('#powerNumber');
  const applyPower = (value, interactive) => {
    const power = THREE.MathUtils.clamp(Number(value), 2, 16);
    if (!Number.isFinite(power)) return;
    settings.power = power;
    powerSlider.value = power;
    powerNumber.value = power.toFixed(3);
    invalidate(interactive);
  };
  powerSlider.addEventListener('input', () => applyPower(powerSlider.value, true));
  powerSlider.addEventListener('change', () => applyPower(powerSlider.value, false));
  powerNumber.addEventListener('input', () => applyPower(powerNumber.value, true));
  powerNumber.addEventListener('change', () => applyPower(powerNumber.value, false));
  bindRange('detailSlider', 'detailValue', 'orbitIterations', String, (value) => Number.parseInt(value, 10));
  bindRange('distortionSlider', 'distortionValue', 'distortion', (value) => value.toFixed(2));
  bindRange('contrastSlider', 'contrastValue', 'contrast', (value) => value.toFixed(2));
  bindRange('lightSlider', 'lightValue', 'lightAngle', (value) => value.toFixed(2));
  bindRange('stepsSlider', 'stepsValue', 'maxSteps', String, (value) => Number.parseInt(value, 10));
  bindRange('samplesSlider', 'samplesValue', 'idleSamples', String, (value) => Number.parseInt(value, 10));
  bindRange('resolutionSlider', 'resolutionValue', 'renderScale', (value) => `${Math.round(value * 100)}%`, (value) => Number(value) / 100);
  bindRange('aaSlider', 'aaValue', 'exportAA', (value) => `${value}×${value}`, (value) => Number.parseInt(value, 10));
  bindRange('exportScaleSlider', 'exportScaleValue', 'exportScale', (value) => `${value}×`, (value) => Number.parseInt(value, 10));

  const digitsSlider = document.querySelector('#digitsSlider');
  const digitsValue = document.querySelector('#digitsValue');
  digitsSlider.addEventListener('input', () => {
    digitsValue.textContent = digitsSlider.value;
  });

  const referenceButton = document.querySelector('#referenceBtn');
  referenceButton.addEventListener('click', () => buildReference());

  for (const [id, key] of [['colorAPicker', 'colorA'], ['colorBPicker', 'colorB']]) {
    const picker = document.querySelector(`#${id}`);
    picker.addEventListener('input', () => {
      settings[key] = picker.value;
      invalidate(true);
    });
    picker.addEventListener('change', () => invalidate(false));
  }

  const adaptiveToggle = document.querySelector('#adaptiveToggle');
  adaptiveToggle.addEventListener('change', () => {
    settings.adaptive = adaptiveToggle.checked;
    invalidate(false);
  });

  autoPilotButton = document.querySelector('#autoPilotBtn');
  autoPilotButton.addEventListener('click', () => {
    controller.setAutoPilot(!controller.autoPilot);
    invalidate(controller.autoPilot);
  });

  centerLockButton = document.querySelector('#centerLockBtn');
  centerLockButton.addEventListener('click', () => {
    controller.setCenterLocked(!controller.centerLocked);
  });

  const colorAnimationButton = document.querySelector('#colorAnimBtn');
  colorAnimationButton.addEventListener('click', () => {
    colorDrift = !colorDrift;
    settings.colorAnimation = colorDrift;
    setPressed(colorAnimationButton, colorDrift);
    invalidate(colorDrift);
  });

  const xrayButton = document.querySelector('#xrayBtn');
  xrayButton.addEventListener('click', () => {
    settings.xray = !settings.xray;
    setPressed(xrayButton, settings.xray);
    invalidate(false);
  });

  const highQualityButton = document.querySelector('#highQualityBtn');
  highQualityButton.addEventListener('click', () => {
    settings.highQuality = !settings.highQuality;
    setPressed(highQualityButton, settings.highQuality);
    invalidate(false);
  });

  document.querySelector('#resetBtn').addEventListener('click', () => {
    lastReferenceDepthDigits = 0;
    controller.reset();
  });
  document.querySelector('#diveBtn').addEventListener('click', () => {
    if (!controller.dive()) return;
    const depthDigits = Math.floor(controller.getDepthDigits());
    const needsFirstReference = !controller.deepZoomActive && controller.distance < 2.5e-3;
    const needsDeepRebase = controller.deepZoomActive && depthDigits - lastReferenceDepthDigits >= 2;
    if (needsFirstReference || needsDeepRebase) buildReference({ automatic: true });
  });
  document.querySelector('#randomizeBtn').addEventListener('click', () => {
    const powers = [4, 6, 8, 8, 8, 10, 12];
    settings.power = powers[Math.floor(Math.random() * powers.length)];
    settings.distortion = THREE.MathUtils.randFloat(0.82, 1.18);
    settings.lightAngle = Math.random() * Math.PI * 2;
    const hue = Math.random();
    const colorA = new THREE.Color().setHSL(hue, 0.66, 0.58);
    const colorB = new THREE.Color().setHSL((hue + THREE.MathUtils.randFloat(0.14, 0.32)) % 1, 0.48, 0.78);
    settings.colorA = `#${colorA.getHexString()}`;
    settings.colorB = `#${colorB.getHexString()}`;
    document.querySelector('#powerSlider').value = settings.power;
    document.querySelector('#powerNumber').value = settings.power.toFixed(3);
    document.querySelector('#distortionSlider').value = settings.distortion;
    document.querySelector('#distortionValue').textContent = settings.distortion.toFixed(2);
    document.querySelector('#lightSlider').value = settings.lightAngle;
    document.querySelector('#lightValue').textContent = settings.lightAngle.toFixed(2);
    document.querySelector('#colorAPicker').value = settings.colorA;
    document.querySelector('#colorBPicker').value = settings.colorB;
    invalidate(false);
  });

  const screenshotButton = document.querySelector('#screenshotBtn');
  const captureStatus = document.querySelector('#captureStatus');
  screenshotButton.addEventListener('click', async () => {
    screenshotButton.disabled = true;
    captureStatus.dataset.state = 'working';
    captureStatus.textContent = 'Preparing high-resolution render...';
    try {
      const result = await renderer.saveHighResScreenshot(`deep-fractal-${Date.now()}.png`, controller, {
        scale: settings.exportScale,
        aaQuality: settings.exportAA,
        onProgress: ({ completed, total, width, height }) => {
          captureStatus.textContent = `Rendering ${width}×${height} · sample ${completed}/${total}`;
        },
      });
      captureStatus.dataset.state = 'success';
      captureStatus.textContent = `Saved ${result.width}×${result.height} PNG · ${result.samples} samples`;
    } catch (error) {
      captureStatus.dataset.state = 'error';
      captureStatus.textContent = error instanceof Error ? error.message : String(error);
    } finally {
      screenshotButton.disabled = false;
      invalidate(false);
    }
  });

  const controlUi = document.querySelector('#controlUi');
  const toggleUi = () => controlUi.classList.toggle('is-hidden');
  document.querySelector('#toggleUiBtn').addEventListener('click', toggleUi);
  window.addEventListener('keydown', (event) => {
    if (event.target instanceof HTMLInputElement) return;
    if (event.key.toLowerCase() === 'h') toggleUi();
    if (event.key.toLowerCase() === 'r') controller.reset();
    if (event.key.toLowerCase() === 's') screenshotButton.click();
    if (event.key.toLowerCase() === 'x') xrayButton.click();
    if (event.code === 'Space') {
      event.preventDefault();
      document.querySelector('#randomizeBtn').click();
    }
  });
  syncCameraUi();
}

try {
  renderer = new FractalRenderer(canvas, settings);
  controller = new CameraController(canvas, invalidate, () => settings, syncCameraUi);
  referenceClient = new ReferenceOrbitClient();
  referenceTileClient = new ReferenceOrbitClient();
  bindUi();
  window.addEventListener('resize', () => {
    renderer.resize();
    scheduleFrame();
  });
  canvas.addEventListener('webglcontextlost', (event) => {
    event.preventDefault();
    showError(new Error('The graphics context was lost. Reload the page to restore the renderer.'));
  });
  window.addEventListener('beforeunload', () => {
    referenceClient.dispose();
    referenceTileClient.dispose();
    renderer.dispose();
  }, { once: true });
  scheduleFrame();
} catch (error) {
  showError(error);
}
