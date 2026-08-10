import * as THREE from 'three';
import './styles.css';
import { CameraController } from './engine/CameraController.js';
import { ReferenceOrbitClient } from './precision/ReferenceOrbitClient.js';
import { FractalRenderer } from './renderer/FractalRenderer.js';

const settings = {
  power: 8,
  orbitIterations: 16,
  distortion: 1,
  color: '#78c7ff',
  contrast: 0.7,
  lightAngle: 0.8,
  maxSteps: 180,
  idleSamples: 24,
  renderScale: 1,
  adaptive: true,
  xray: false,
};

const canvas = document.querySelector('#fractal-canvas');
const errorPanel = document.querySelector('#errorPanel');
const errorMessage = document.querySelector('#errorMessage');
let renderer;
let controller;
let referenceClient;
let latestReference;
let animationFrame = 0;
let lastTimestamp = performance.now();
let colorDrift = false;
let lastStatsUpdate = 0;
const animatedColor = new THREE.Color(settings.color);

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
  if (!stats || timestamp - lastStatsUpdate < 100) return;
  lastStatsUpdate = timestamp;
  document.querySelector('#zoomValue').textContent = controller.distance.toExponential(2);
  document.querySelector('#frameValue').textContent = `${stats.frameMs.toFixed(1)} ms`;
  document.querySelector('#sampleValue').textContent = `${stats.sample} / ${stats.targetSamples}`;
  const precision = controller.distance < 2.5e-4 && Math.abs(settings.power - 8) >= 0.0005 ? 'FP32 limit' : stats.precision;
  document.querySelector('#precisionValue').textContent = precision;
  document.querySelector('#qualityBadge').textContent = `${stats.width}×${stats.height} · ${precision}`;
}

function frame(timestamp) {
  animationFrame = 0;
  try {
    const deltaSeconds = Math.min((timestamp - lastTimestamp) / 1000, 0.1);
    lastTimestamp = timestamp;
    const moving = controller.update(deltaSeconds);
    if (colorDrift) {
      const hue = (timestamp * 0.000025) % 1;
      animatedColor.setHSL(hue, 0.66, 0.68);
      settings.color = `#${animatedColor.getHexString()}`;
    }
    if (moving || colorDrift) renderer.invalidate(true);
    const stats = renderer.render(controller, colorDrift ? timestamp / 1000 : 0);
    updateStats(stats, timestamp);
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

function bindUi() {
  bindRange('powerSlider', 'powerValue', 'power', (value) => value.toFixed(2));
  bindRange('detailSlider', 'detailValue', 'orbitIterations', String, (value) => Number.parseInt(value, 10));
  bindRange('distortionSlider', 'distortionValue', 'distortion', (value) => value.toFixed(2));
  bindRange('contrastSlider', 'contrastValue', 'contrast', (value) => value.toFixed(2));
  bindRange('lightSlider', 'lightValue', 'lightAngle', (value) => value.toFixed(2));
  bindRange('stepsSlider', 'stepsValue', 'maxSteps', String, (value) => Number.parseInt(value, 10));
  bindRange('samplesSlider', 'samplesValue', 'idleSamples', String, (value) => Number.parseInt(value, 10));
  bindRange('resolutionSlider', 'resolutionValue', 'renderScale', (value) => `${Math.round(value * 100)}%`, (value) => Number(value) / 100);

  const digitsSlider = document.querySelector('#digitsSlider');
  const digitsValue = document.querySelector('#digitsValue');
  digitsSlider.addEventListener('input', () => {
    digitsValue.textContent = digitsSlider.value;
  });

  const referenceButton = document.querySelector('#referenceBtn');
  const referenceStatus = document.querySelector('#referenceStatus');
  referenceButton.addEventListener('click', async () => {
    if (Math.abs(settings.power - 8) >= 0.0005) {
      referenceStatus.dataset.state = 'error';
      referenceStatus.textContent = 'Power 8 is required for the reference prototype.';
      return;
    }
    const precisionDigits = Number.parseInt(digitsSlider.value, 10);
    const referencePoint = controller.getReferencePoint();
    referenceButton.disabled = true;
    referenceStatus.dataset.state = 'working';
    referenceStatus.textContent = `Computing ${precisionDigits}-digit orbit off the render thread...`;
    try {
      latestReference = await referenceClient.compute({
        center: {
          x: referencePoint.x.toPrecision(17),
          y: referencePoint.y.toPrecision(17),
          z: referencePoint.z.toPrecision(17),
        },
        precisionDigits,
        iterations: settings.orbitIterations,
        includeExact: false,
        includeJacobians: true,
      });
      const singularNote = latestReference.singularSteps ? ` · ${latestReference.singularSteps} singular` : '';
      referenceStatus.dataset.state = latestReference.singularSteps ? 'error' : 'success';
      referenceStatus.textContent = `${precisionDigits} digits · ${latestReference.steps} Jacobians · ${latestReference.durationMs.toFixed(1)} ms${singularNote}`;
    } catch (error) {
      if (error?.name !== 'AbortError') {
        referenceStatus.dataset.state = 'error';
        referenceStatus.textContent = error instanceof Error ? error.message : String(error);
      }
    } finally {
      referenceButton.disabled = false;
    }
  });

  document.querySelector('#colorPicker').addEventListener('input', (event) => {
    settings.color = event.target.value;
    invalidate(true);
  });
  document.querySelector('#colorPicker').addEventListener('change', () => invalidate(false));

  const adaptiveToggle = document.querySelector('#adaptiveToggle');
  adaptiveToggle.addEventListener('change', () => {
    settings.adaptive = adaptiveToggle.checked;
    invalidate(false);
  });

  const autoPilotButton = document.querySelector('#autoPilotBtn');
  autoPilotButton.addEventListener('click', () => {
    controller.setAutoPilot(!controller.autoPilot);
    setPressed(autoPilotButton, controller.autoPilot);
    invalidate(controller.autoPilot);
  });

  const colorAnimationButton = document.querySelector('#colorAnimBtn');
  colorAnimationButton.addEventListener('click', () => {
    colorDrift = !colorDrift;
    setPressed(colorAnimationButton, colorDrift);
    if (!colorDrift) settings.color = document.querySelector('#colorPicker').value;
    invalidate(colorDrift);
  });

  const xrayButton = document.querySelector('#xrayBtn');
  xrayButton.addEventListener('click', () => {
    settings.xray = !settings.xray;
    setPressed(xrayButton, settings.xray);
    invalidate(false);
  });

  document.querySelector('#resetBtn').addEventListener('click', () => controller.reset());
  document.querySelector('#diveBtn').addEventListener('click', () => controller.dive());
  document.querySelector('#randomizeBtn').addEventListener('click', () => {
    const powers = [4, 6, 8, 8, 8, 10, 12];
    settings.power = powers[Math.floor(Math.random() * powers.length)];
    settings.distortion = THREE.MathUtils.randFloat(0.82, 1.18);
    settings.lightAngle = Math.random() * Math.PI * 2;
    const color = new THREE.Color().setHSL(Math.random(), 0.62, 0.68);
    settings.color = `#${color.getHexString()}`;
    document.querySelector('#powerSlider').value = settings.power;
    document.querySelector('#powerValue').textContent = settings.power.toFixed(2);
    document.querySelector('#distortionSlider').value = settings.distortion;
    document.querySelector('#distortionValue').textContent = settings.distortion.toFixed(2);
    document.querySelector('#lightSlider').value = settings.lightAngle;
    document.querySelector('#lightValue').textContent = settings.lightAngle.toFixed(2);
    document.querySelector('#colorPicker').value = settings.color;
    invalidate(false);
  });

  document.querySelector('#screenshotBtn').addEventListener('click', () => {
    renderer.saveScreenshot(`deep-fractal-${Date.now()}.png`);
  });

  const controlUi = document.querySelector('#controlUi');
  const toggleUi = () => controlUi.classList.toggle('is-hidden');
  document.querySelector('#toggleUiBtn').addEventListener('click', toggleUi);
  window.addEventListener('keydown', (event) => {
    if (event.key.toLowerCase() === 'h') toggleUi();
    if (event.key.toLowerCase() === 'r') controller.reset();
  });
}

try {
  renderer = new FractalRenderer(canvas, settings);
  controller = new CameraController(canvas, invalidate, () => settings);
  referenceClient = new ReferenceOrbitClient();
  bindUi();
  window.addEventListener('resize', () => {
    renderer.resize();
    scheduleFrame();
  });
  canvas.addEventListener('webglcontextlost', (event) => {
    event.preventDefault();
    showError(new Error('The graphics context was lost. Reload the page to restore the renderer.'));
  });
  window.addEventListener('beforeunload', () => referenceClient.dispose(), { once: true });
  scheduleFrame();
} catch (error) {
  showError(error);
}
