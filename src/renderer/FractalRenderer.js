import * as THREE from 'three';
import { calculateInternalSize, sampleJitter, splitVector3 } from '../engine/precision.js';
import { calculateExportSize, exportSampleCount } from '../engine/quality.js';
import { REFERENCE_DIAGNOSTIC_SIZE, selectReferenceOffsets } from '../precision/referenceFeedback.js';
import { MAX_REFERENCE_ORBITS, packReferenceSet } from '../precision/referenceTexture.js';
import { displayFragmentShader, fractalFragmentShader, fullscreenVertexShader } from './shaders.js';

const fullscreenCamera = new THREE.Camera();

function createFloatDataTexture(data, width, height = 1) {
  const texture = new THREE.DataTexture(data, width, height, THREE.RGBAFormat, THREE.FloatType);
  texture.minFilter = THREE.NearestFilter;
  texture.magFilter = THREE.NearestFilter;
  texture.generateMipmaps = false;
  texture.needsUpdate = true;
  return texture;
}

function nextPaint() {
  return new Promise((resolve) => requestAnimationFrame(resolve));
}

function encodePixelsAsPng(pixels, width, height) {
  const flipped = new Uint8ClampedArray(pixels.length);
  const rowLength = width * 4;
  for (let sourceRow = 0; sourceRow < height; sourceRow += 1) {
    const targetRow = height - sourceRow - 1;
    flipped.set(pixels.subarray(sourceRow * rowLength, (sourceRow + 1) * rowLength), targetRow * rowLength);
  }
  const exportCanvas = document.createElement('canvas');
  exportCanvas.width = width;
  exportCanvas.height = height;
  const context = exportCanvas.getContext('2d', { alpha: false });
  if (!context) throw new Error('The browser could not create an export canvas.');
  context.putImageData(new ImageData(flipped, width, height), 0, 0);
  return new Promise((resolve, reject) => {
    exportCanvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error('The browser could not encode the high-resolution PNG.'));
    }, 'image/png');
  });
}

export class FractalRenderer {
  constructor(canvas, settings) {
    this.canvas = canvas;
    this.settings = settings;
    const context = canvas.getContext('webgl2', {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: false,
    });
    if (!context) throw new Error('WebGL 2 is required. Update your browser or enable hardware acceleration.');

    this.renderer = new THREE.WebGLRenderer({ canvas, context, antialias: false, alpha: false });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setClearColor(0x050611, 1);
    this.renderer.autoClear = true;

    this.sampleIndex = 0;
    this.interacting = false;
    this.targetWidth = 0;
    this.targetHeight = 0;
    this.lastFrameMs = 0;
    this.averageFrameMs = 16;
    this.exporting = false;
    this.deepMode = false;
    this.arbitraryDepth = false;
    this.frameType = this.renderer.extensions.has('EXT_color_buffer_float') ? THREE.HalfFloatType : THREE.UnsignedByteType;
    this.positionHigh = new THREE.Vector3();
    this.positionLow = new THREE.Vector3();
    this.referenceCenterHigh = new THREE.Vector3();
    this.referenceCenterLow = new THREE.Vector3();
    this.jitter = new THREE.Vector2();
    this.referenceSteps = 0;
    this.referenceCount = 0;
    this.referenceScaleDescriptor = { mantissa: 1, exponent2: 0 };
    this.referenceStepsByOrbit = new Int32Array(MAX_REFERENCE_ORBITS);
    this.referenceBlockLevelCounts = new Int32Array(MAX_REFERENCE_ORBITS);
    this.referenceLocalOffsets = Array.from(
      { length: MAX_REFERENCE_ORBITS },
      () => new THREE.Vector3(),
    );
    this.referencePositionHighTexture = createFloatDataTexture(new Float32Array(4), 1);
    this.referencePositionLowTexture = createFloatDataTexture(new Float32Array(4), 1);
    this.referenceScaledPositionTexture = createFloatDataTexture(new Float32Array(4), 1);
    this.referenceRebaseTexture = createFloatDataTexture(new Float32Array(4), 1);
    this.referenceOrbitMetaTexture = createFloatDataTexture(new Float32Array(4), 1);
    this.referenceJacobianTexture = createFloatDataTexture(new Float32Array(4), 1);
    this.referenceScaledJacobianTexture = createFloatDataTexture(new Float32Array(4), 1);
    this.referenceHessianTexture = createFloatDataTexture(new Float32Array(4), 1);
    this.referenceBlockTexture = createFloatDataTexture(new Float32Array(4), 1);

    this.fractalUniforms = {
      uPrevious: { value: null },
      uResolution: { value: new THREE.Vector2(1, 1) },
      uJitter: { value: this.jitter },
      uSampleIndex: { value: 0 },
      uMaxSteps: { value: settings.maxSteps },
      uOrbitIterations: { value: settings.orbitIterations },
      uDeepMode: { value: 0 },
      uXray: { value: 0 },
      uHighQuality: { value: 0 },
      uColorAnimation: { value: 0 },
      uPerturbationEnabled: { value: 0 },
      uArbitraryDepth: { value: 0 },
      uDiagnosticMode: { value: 0 },
      uDeepScaleMantissa: { value: 1 },
      uDeepScaleExponent: { value: 0 },
      uReferenceScaleRatio: { value: 1 },
      uDeepCameraOrigin: { value: new THREE.Vector3(0, 0, 1) },
      uReferenceSteps: { value: 0 },
      uReferenceCount: { value: 0 },
      uReferenceStepsByOrbit: { value: this.referenceStepsByOrbit },
      uReferenceBlockLevelCounts: { value: this.referenceBlockLevelCounts },
      uReferenceLocalOffsets: { value: this.referenceLocalOffsets },
      uReferencePositionsHigh: { value: this.referencePositionHighTexture },
      uReferencePositionsLow: { value: this.referencePositionLowTexture },
      uReferencePositionsScaled: { value: this.referenceScaledPositionTexture },
      uReferenceRebaseDeltas: { value: this.referenceRebaseTexture },
      uReferenceOrbitMeta: { value: this.referenceOrbitMetaTexture },
      uReferenceJacobians: { value: this.referenceJacobianTexture },
      uReferenceJacobiansScaled: { value: this.referenceScaledJacobianTexture },
      uReferenceHessians: { value: this.referenceHessianTexture },
      uReferenceBlocks: { value: this.referenceBlockTexture },
      uReferenceCenterHigh: { value: this.referenceCenterHigh },
      uReferenceCenterLow: { value: this.referenceCenterLow },
      uTime: { value: 0 },
      uPower: { value: settings.power },
      uDistortion: { value: settings.distortion },
      uContrast: { value: settings.contrast },
      uLightAngle: { value: settings.lightAngle },
      uCameraDistance: { value: 3.2 },
      uFovTangent: { value: Math.tan(THREE.MathUtils.degToRad(21)) },
      uAspect: { value: 1 },
      uPixelWorld: { value: 0.001 },
      uCameraPositionHigh: { value: this.positionHigh },
      uCameraPositionLow: { value: this.positionLow },
      uCameraForward: { value: new THREE.Vector3() },
      uCameraRight: { value: new THREE.Vector3() },
      uCameraUp: { value: new THREE.Vector3() },
      uColorA: { value: new THREE.Color(settings.colorA) },
      uColorB: { value: new THREE.Color(settings.colorB) },
    };

    const geometry = new THREE.PlaneGeometry(2, 2);
    this.fractalMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: fullscreenVertexShader,
      fragmentShader: fractalFragmentShader,
      uniforms: this.fractalUniforms,
      depthTest: false,
      depthWrite: false,
    });
    this.displayUniforms = { uTexture: { value: null } };
    this.displayMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: fullscreenVertexShader,
      fragmentShader: displayFragmentShader,
      uniforms: this.displayUniforms,
      depthTest: false,
      depthWrite: false,
    });
    this.fractalScene = new THREE.Scene();
    this.displayScene = new THREE.Scene();
    this.fractalScene.add(new THREE.Mesh(geometry, this.fractalMaterial));
    this.displayScene.add(new THREE.Mesh(geometry, this.displayMaterial));

    this.readTarget = null;
    this.writeTarget = null;
    this.resize();
  }

  resize() {
    const width = Math.max(1, this.canvas.clientWidth || window.innerWidth);
    const height = Math.max(1, this.canvas.clientHeight || window.innerHeight);
    this.renderer.setSize(width, height, false);
    this.#ensureTargets(true);
    this.sampleIndex = 0;
  }

  #desiredScale() {
    let base = this.settings.highQuality && !this.interacting
      ? Math.max(this.settings.renderScale, 1.25)
      : this.settings.renderScale;
    if (this.deepMode) base = Math.min(base, this.settings.highQuality ? 0.85 : 0.68);
    if (this.arbitraryDepth) base = Math.min(base, this.settings.highQuality ? 0.72 : 0.52);
    return this.interacting && this.settings.adaptive ? base * 0.62 : base;
  }

  #ensureTargets(force = false) {
    const width = Math.max(1, this.canvas.clientWidth || window.innerWidth);
    const height = Math.max(1, this.canvas.clientHeight || window.innerHeight);
    const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
    const [targetWidth, targetHeight] = calculateInternalSize(width, height, pixelRatio, this.#desiredScale());
    if (!force && targetWidth === this.targetWidth && targetHeight === this.targetHeight) return false;

    this.readTarget?.dispose();
    this.writeTarget?.dispose();
    const options = {
      type: this.frameType,
      format: THREE.RGBAFormat,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: false,
      stencilBuffer: false,
      colorSpace: THREE.NoColorSpace,
    };
    this.readTarget = new THREE.WebGLRenderTarget(targetWidth, targetHeight, options);
    this.writeTarget = new THREE.WebGLRenderTarget(targetWidth, targetHeight, options);
    this.targetWidth = targetWidth;
    this.targetHeight = targetHeight;
    this.fractalUniforms.uResolution.value.set(targetWidth, targetHeight);
    this.displayUniforms.uTexture.value = this.readTarget.texture;
    this.sampleIndex = 0;
    return true;
  }

  invalidate(interacting = this.interacting) {
    const modeChanged = interacting !== this.interacting;
    this.interacting = interacting;
    if (modeChanged) this.#ensureTargets();
    this.sampleIndex = 0;
  }

  hasWork() {
    if (this.exporting) return false;
    const targetSamples = this.interacting
      ? 1
      : this.deepMode
        ? Math.min(this.settings.highQuality ? 8 : 4, this.settings.idleSamples)
        : this.settings.highQuality ? Math.max(this.settings.idleSamples, 64) : this.settings.idleSamples;
    return this.sampleIndex < targetSamples;
  }

  #canUsePerturbation(deepMode) {
    return deepMode
      && this.referenceCount > 0
      && this.referenceSteps > 0
      && Math.abs(this.settings.power - 8) < 0.0005
      && Math.abs(this.settings.distortion - 1) < 0.0005;
  }

  setReferenceOrbit(reference) {
    this.setReferenceOrbitSet([reference]);
  }

  setReferenceOrbitSet(references) {
    const packed = packReferenceSet(references);
    const scaleDescriptor = references[0]?.scaleDescriptor;
    if (scaleDescriptor
      && Number.isFinite(scaleDescriptor.mantissa)
      && Number.isInteger(scaleDescriptor.exponent2)) {
      this.referenceScaleDescriptor = { ...scaleDescriptor };
    }
    const positionHigh = createFloatDataTexture(packed.positionsHigh, packed.positionWidth, packed.count);
    const positionLow = createFloatDataTexture(packed.positionsLow, packed.positionWidth, packed.count);
    const scaledPositions = createFloatDataTexture(packed.scaledPositions, packed.positionWidth, packed.count);
    const rebaseDeltas = createFloatDataTexture(packed.rebaseDeltas, packed.positionWidth, packed.count);
    const orbitMeta = createFloatDataTexture(packed.orbitMeta, packed.positionWidth, packed.count);
    const jacobians = createFloatDataTexture(packed.jacobianRows, packed.jacobianWidth, packed.count);
    const scaledJacobians = createFloatDataTexture(packed.scaledJacobianRows, packed.jacobianWidth, packed.count);
    const hessians = createFloatDataTexture(packed.hessianData, packed.hessianWidth, packed.hessianHeight);
    const blocks = createFloatDataTexture(packed.blockData, packed.blockWidth, packed.blockHeight);
    this.referencePositionHighTexture.dispose();
    this.referencePositionLowTexture.dispose();
    this.referenceScaledPositionTexture.dispose();
    this.referenceRebaseTexture.dispose();
    this.referenceOrbitMetaTexture.dispose();
    this.referenceJacobianTexture.dispose();
    this.referenceScaledJacobianTexture.dispose();
    this.referenceHessianTexture.dispose();
    this.referenceBlockTexture.dispose();
    this.referencePositionHighTexture = positionHigh;
    this.referencePositionLowTexture = positionLow;
    this.referenceScaledPositionTexture = scaledPositions;
    this.referenceRebaseTexture = rebaseDeltas;
    this.referenceOrbitMetaTexture = orbitMeta;
    this.referenceJacobianTexture = jacobians;
    this.referenceScaledJacobianTexture = scaledJacobians;
    this.referenceHessianTexture = hessians;
    this.referenceBlockTexture = blocks;
    this.referenceCount = packed.count;
    this.referenceSteps = packed.steps[0];
    this.referenceStepsByOrbit.set(packed.steps);
    this.referenceBlockLevelCounts.set(packed.blockLevelCounts);
    for (let index = 0; index < MAX_REFERENCE_ORBITS; index += 1) {
      this.referenceLocalOffsets[index].fromArray(packed.localOffsets, index * 3);
    }
    this.referenceCenterHigh.fromArray(packed.centerHigh);
    this.referenceCenterLow.fromArray(packed.centerLow);
    this.fractalUniforms.uReferencePositionsHigh.value = positionHigh;
    this.fractalUniforms.uReferencePositionsLow.value = positionLow;
    this.fractalUniforms.uReferencePositionsScaled.value = scaledPositions;
    this.fractalUniforms.uReferenceRebaseDeltas.value = rebaseDeltas;
    this.fractalUniforms.uReferenceOrbitMeta.value = orbitMeta;
    this.fractalUniforms.uReferenceJacobians.value = jacobians;
    this.fractalUniforms.uReferenceJacobiansScaled.value = scaledJacobians;
    this.fractalUniforms.uReferenceHessians.value = hessians;
    this.fractalUniforms.uReferenceBlocks.value = blocks;
    this.fractalUniforms.uReferenceCount.value = packed.count;
    this.fractalUniforms.uReferenceSteps.value = packed.steps[0];
    this.invalidate(false);
  }

  clearReferenceOrbit() {
    this.referenceCount = 0;
    this.referenceSteps = 0;
    this.referenceStepsByOrbit.fill(0);
    this.referenceBlockLevelCounts.fill(0);
    this.fractalUniforms.uReferenceCount.value = 0;
    this.fractalUniforms.uReferenceSteps.value = 0;
    this.invalidate(false);
  }

  findReferencePressure(camera) {
    if (!camera.deepZoomActive || this.referenceCount === 0) {
      return { offsets: [], invalidPixels: 0, sampleCount: 0 };
    }

    this.invalidate(false);
    this.render(camera, 0);
    const [width, height] = REFERENCE_DIAGNOSTIC_SIZE;
    const target = new THREE.WebGLRenderTarget(width, height, {
      type: THREE.UnsignedByteType,
      format: THREE.RGBAFormat,
      minFilter: THREE.NearestFilter,
      magFilter: THREE.NearestFilter,
      depthBuffer: false,
      stencilBuffer: false,
      colorSpace: THREE.NoColorSpace,
    });
    const uniforms = this.fractalUniforms;
    const savedResolution = uniforms.uResolution.value.clone();
    const savedJitter = uniforms.uJitter.value.clone();
    const savedPrevious = uniforms.uPrevious.value;
    const savedSampleIndex = uniforms.uSampleIndex.value;
    const savedDiagnosticMode = uniforms.uDiagnosticMode.value;
    const pixels = new Uint8Array(width * height * 4);

    try {
      uniforms.uResolution.value.set(width, height);
      uniforms.uJitter.value.set(0, 0);
      uniforms.uPrevious.value = target.texture;
      uniforms.uSampleIndex.value = 0;
      uniforms.uDiagnosticMode.value = 1;
      this.renderer.setRenderTarget(target);
      this.renderer.setViewport(0, 0, width, height);
      this.renderer.render(this.fractalScene, fullscreenCamera);
      this.renderer.readRenderTargetPixels(target, 0, 0, width, height, pixels);
    } finally {
      uniforms.uResolution.value.copy(savedResolution);
      uniforms.uJitter.value.copy(savedJitter);
      uniforms.uPrevious.value = savedPrevious;
      uniforms.uSampleIndex.value = savedSampleIndex;
      uniforms.uDiagnosticMode.value = savedDiagnosticMode;
      this.renderer.setRenderTarget(null);
      this.renderer.setViewport(0, 0, this.renderer.domElement.width, this.renderer.domElement.height);
      target.dispose();
    }

    return selectReferenceOffsets(pixels, {
      width,
      height,
      aspect: uniforms.uAspect.value,
      fovTangent: uniforms.uFovTangent.value,
      renderDistance: uniforms.uCameraDistance.value,
    });
  }

  render(camera, timeSeconds) {
    const arbitraryDepth = camera.deepZoomActive && Math.abs(this.settings.power - 8) < 0.0005;
    const deepMode = (arbitraryDepth || camera.distance < 2.5e-4) && Math.abs(this.settings.power - 8) < 0.0005;
    this.deepMode = deepMode;
    this.arbitraryDepth = arbitraryDepth;
    this.#ensureTargets();
    if (!this.hasWork()) return null;
    const started = performance.now();
    const uniforms = this.fractalUniforms;
    const perturbationActive = this.#canUsePerturbation(deepMode);
    const scale = camera.getScaleDescriptor();
    const renderDistance = arbitraryDepth ? 3.2 : camera.distance;
    const tangent = Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5));
    splitVector3(camera.position, this.positionHigh, this.positionLow);
    const [jitterX, jitterY] = sampleJitter(this.sampleIndex);
    this.jitter.set(jitterX, jitterY);

    uniforms.uPrevious.value = this.readTarget.texture;
    uniforms.uSampleIndex.value = this.sampleIndex;
    const deepStepBudget = arbitraryDepth
      ? this.settings.highQuality ? 112 : 80
      : this.settings.highQuality ? 176 : 128;
    const baseStepBudget = deepMode ? Math.min(this.settings.maxSteps, deepStepBudget) : this.settings.maxSteps;
    uniforms.uMaxSteps.value = this.interacting && this.settings.adaptive
      ? Math.max(64, Math.round(baseStepBudget * 0.62))
      : baseStepBudget;
    const arbitraryOrbitBudget = arbitraryDepth
      ? Math.min(512, Math.max(64, this.settings.orbitIterations, 64 + Math.ceil(camera.getDepthDigits() * 1.4)))
      : this.settings.orbitIterations;
    uniforms.uOrbitIterations.value = this.interacting && this.settings.adaptive
      ? Math.max(8, arbitraryOrbitBudget - 3)
      : this.settings.highQuality ? Math.max(20, arbitraryOrbitBudget) : arbitraryOrbitBudget;
    uniforms.uDeepMode.value = deepMode ? 1 : 0;
    uniforms.uXray.value = this.settings.xray ? 1 : 0;
    uniforms.uHighQuality.value = this.settings.highQuality ? 1 : 0;
    uniforms.uColorAnimation.value = this.settings.colorAnimation ? 1 : 0;
    uniforms.uPerturbationEnabled.value = perturbationActive ? 1 : 0;
    uniforms.uArbitraryDepth.value = arbitraryDepth ? 1 : 0;
    uniforms.uDeepScaleMantissa.value = scale.mantissa;
    uniforms.uDeepScaleExponent.value = scale.exponent2;
    const referenceExponentDelta = this.referenceScaleDescriptor.exponent2 - scale.exponent2;
    uniforms.uReferenceScaleRatio.value = referenceExponentDelta > 120
      ? 2 ** 120
      : referenceExponentDelta < -120
        ? 0
        : (this.referenceScaleDescriptor.mantissa / scale.mantissa) * (2 ** referenceExponentDelta);
    uniforms.uDeepCameraOrigin.value.copy(camera.deepCameraOrigin)
      .multiplyScalar(renderDistance)
      .add(camera.deepViewOffset);
    uniforms.uTime.value = timeSeconds;
    uniforms.uPower.value = this.settings.power;
    uniforms.uDistortion.value = this.settings.distortion;
    uniforms.uContrast.value = this.settings.contrast;
    uniforms.uLightAngle.value = this.settings.lightAngle;
    uniforms.uCameraDistance.value = renderDistance;
    uniforms.uFovTangent.value = tangent;
    uniforms.uAspect.value = this.targetWidth / this.targetHeight;
    uniforms.uPixelWorld.value = (2 * renderDistance * tangent) / this.targetHeight;
    uniforms.uCameraForward.value.copy(camera.forward);
    uniforms.uCameraRight.value.copy(camera.right);
    uniforms.uCameraUp.value.copy(camera.up);
    uniforms.uColorA.value.set(this.settings.colorA);
    uniforms.uColorB.value.set(this.settings.colorB);

    this.renderer.setRenderTarget(this.writeTarget);
    this.renderer.setViewport(0, 0, this.targetWidth, this.targetHeight);
    this.renderer.render(this.fractalScene, fullscreenCamera);

    const completedTarget = this.writeTarget;
    this.writeTarget = this.readTarget;
    this.readTarget = completedTarget;
    this.displayUniforms.uTexture.value = this.readTarget.texture;

    this.renderer.setRenderTarget(null);
    this.renderer.setViewport(0, 0, this.renderer.domElement.width, this.renderer.domElement.height);
    this.renderer.render(this.displayScene, fullscreenCamera);
    this.sampleIndex += 1;

    this.lastFrameMs = performance.now() - started;
    this.averageFrameMs += (this.lastFrameMs - this.averageFrameMs) * 0.12;
    return {
      frameMs: this.averageFrameMs,
      sample: this.sampleIndex,
      targetSamples: this.interacting
        ? 1
        : deepMode
          ? Math.min(this.settings.highQuality ? 8 : 4, this.settings.idleSamples)
          : this.settings.highQuality ? Math.max(this.settings.idleSamples, 64) : this.settings.idleSamples,
      precision: arbitraryDepth && perturbationActive
        ? `P-XR-ATLAS×${this.referenceCount}`
        : perturbationActive ? 'P-DF48' : deepMode ? 'DF48' : 'FP32',
      width: this.targetWidth,
      height: this.targetHeight,
    };
  }

  async saveHighResScreenshot(filename, camera, { scale = 2, aaQuality = 2, onProgress = () => {} } = {}) {
    if (this.exporting) throw new Error('A high-resolution export is already running.');
    const samples = exportSampleCount(aaQuality);
    const viewportWidth = Math.max(1, this.canvas.clientWidth || window.innerWidth);
    const viewportHeight = Math.max(1, this.canvas.clientHeight || window.innerHeight);
    const arbitraryDepth = camera.deepZoomActive && Math.abs(this.settings.power - 8) < 0.0005;
    const deepMode = (arbitraryDepth || camera.distance < 2.5e-4) && Math.abs(this.settings.power - 8) < 0.0005;
    const [width, height] = calculateExportSize(
      viewportWidth,
      viewportHeight,
      scale,
      this.renderer.capabilities.maxTextureSize,
      deepMode ? 4_000_000 : 16_000_000,
    );
    this.exporting = true;

    const accumulationOptions = {
      type: this.frameType,
      format: THREE.RGBAFormat,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: false,
      stencilBuffer: false,
      colorSpace: THREE.NoColorSpace,
    };
    const exportOptions = {
      type: THREE.UnsignedByteType,
      format: THREE.RGBAFormat,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: false,
      stencilBuffer: false,
      colorSpace: THREE.NoColorSpace,
    };
    let exportRead = new THREE.WebGLRenderTarget(width, height, accumulationOptions);
    let exportWrite = new THREE.WebGLRenderTarget(width, height, accumulationOptions);
    const encodedTarget = new THREE.WebGLRenderTarget(width, height, exportOptions);
    const uniforms = this.fractalUniforms;
    const savedDisplayTexture = this.displayUniforms.uTexture.value;

    try {
      const perturbationActive = this.#canUsePerturbation(deepMode);
      const scaleDescriptor = camera.getScaleDescriptor();
      const renderDistance = arbitraryDepth ? 3.2 : camera.distance;
      const tangent = Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5));
      splitVector3(camera.position, this.positionHigh, this.positionLow);
      uniforms.uResolution.value.set(width, height);
      uniforms.uMaxSteps.value = deepMode
        ? Math.min(arbitraryDepth ? 112 : 176, this.settings.maxSteps)
        : Math.max(320, this.settings.maxSteps);
      const arbitraryOrbitBudget = arbitraryDepth
        ? Math.min(512, Math.max(64, this.settings.orbitIterations, 64 + Math.ceil(camera.getDepthDigits() * 1.4)))
        : this.settings.orbitIterations;
      uniforms.uOrbitIterations.value = Math.max(20, arbitraryOrbitBudget);
      uniforms.uDeepMode.value = deepMode ? 1 : 0;
      uniforms.uXray.value = this.settings.xray ? 1 : 0;
      uniforms.uHighQuality.value = 1;
      uniforms.uColorAnimation.value = this.settings.colorAnimation ? 1 : 0;
      uniforms.uPerturbationEnabled.value = perturbationActive ? 1 : 0;
      uniforms.uArbitraryDepth.value = arbitraryDepth ? 1 : 0;
      uniforms.uDeepScaleMantissa.value = scaleDescriptor.mantissa;
      uniforms.uDeepScaleExponent.value = scaleDescriptor.exponent2;
      const referenceExponentDelta = this.referenceScaleDescriptor.exponent2 - scaleDescriptor.exponent2;
      uniforms.uReferenceScaleRatio.value = referenceExponentDelta > 120
        ? 2 ** 120
        : referenceExponentDelta < -120
          ? 0
          : (this.referenceScaleDescriptor.mantissa / scaleDescriptor.mantissa) * (2 ** referenceExponentDelta);
      uniforms.uDeepCameraOrigin.value.copy(camera.deepCameraOrigin)
        .multiplyScalar(renderDistance)
        .add(camera.deepViewOffset);
      uniforms.uTime.value = performance.now() * 0.001;
      uniforms.uPower.value = this.settings.power;
      uniforms.uDistortion.value = this.settings.distortion;
      uniforms.uContrast.value = this.settings.contrast;
      uniforms.uLightAngle.value = this.settings.lightAngle;
      uniforms.uCameraDistance.value = renderDistance;
      uniforms.uFovTangent.value = tangent;
      uniforms.uAspect.value = width / height;
      uniforms.uPixelWorld.value = (2 * renderDistance * tangent) / height;
      uniforms.uCameraForward.value.copy(camera.forward);
      uniforms.uCameraRight.value.copy(camera.right);
      uniforms.uCameraUp.value.copy(camera.up);
      uniforms.uColorA.value.set(this.settings.colorA);
      uniforms.uColorB.value.set(this.settings.colorB);

      for (let sample = 0; sample < samples; sample += 1) {
        const [jitterX, jitterY] = sampleJitter(sample);
        this.jitter.set(jitterX, jitterY);
        uniforms.uPrevious.value = exportRead.texture;
        uniforms.uSampleIndex.value = sample;
        this.renderer.setRenderTarget(exportWrite);
        this.renderer.setViewport(0, 0, width, height);
        this.renderer.render(this.fractalScene, fullscreenCamera);
        [exportRead, exportWrite] = [exportWrite, exportRead];
        onProgress({ completed: sample + 1, total: samples, width, height });
        await nextPaint();
      }

      this.displayUniforms.uTexture.value = exportRead.texture;
      this.renderer.setRenderTarget(encodedTarget);
      this.renderer.setViewport(0, 0, width, height);
      this.renderer.render(this.displayScene, fullscreenCamera);
      const pixels = new Uint8Array(width * height * 4);
      this.renderer.readRenderTargetPixels(encodedTarget, 0, 0, width, height, pixels);
      const blob = await encodePixelsAsPng(pixels, width, height);
      const link = document.createElement('a');
      link.download = filename;
      link.href = URL.createObjectURL(blob);
      link.click();
      window.setTimeout(() => URL.revokeObjectURL(link.href), 1000);
      return { width, height, samples };
    } finally {
      exportRead.dispose();
      exportWrite.dispose();
      encodedTarget.dispose();
      this.displayUniforms.uTexture.value = savedDisplayTexture;
      uniforms.uResolution.value.set(this.targetWidth, this.targetHeight);
      this.renderer.setRenderTarget(null);
      this.renderer.setViewport(0, 0, this.renderer.domElement.width, this.renderer.domElement.height);
      this.exporting = false;
      this.invalidate(false);
    }
  }

  dispose() {
    this.readTarget?.dispose();
    this.writeTarget?.dispose();
    this.referencePositionHighTexture.dispose();
    this.referencePositionLowTexture.dispose();
    this.referenceScaledPositionTexture.dispose();
    this.referenceRebaseTexture.dispose();
    this.referenceOrbitMetaTexture.dispose();
    this.referenceJacobianTexture.dispose();
    this.referenceScaledJacobianTexture.dispose();
    this.referenceHessianTexture.dispose();
    this.referenceBlockTexture.dispose();
    this.fractalMaterial.dispose();
    this.displayMaterial.dispose();
    this.fractalScene.children[0]?.geometry.dispose();
    this.renderer.dispose();
  }
}
