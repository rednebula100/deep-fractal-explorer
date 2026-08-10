import * as THREE from 'three';
import { calculateInternalSize, sampleJitter, splitVector3 } from '../engine/precision.js';
import { displayFragmentShader, fractalFragmentShader, fullscreenVertexShader } from './shaders.js';

const fullscreenCamera = new THREE.Camera();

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
    this.frameType = this.renderer.extensions.has('EXT_color_buffer_float') ? THREE.HalfFloatType : THREE.UnsignedByteType;
    this.positionHigh = new THREE.Vector3();
    this.positionLow = new THREE.Vector3();
    this.jitter = new THREE.Vector2();

    this.fractalUniforms = {
      uPrevious: { value: null },
      uResolution: { value: new THREE.Vector2(1, 1) },
      uJitter: { value: this.jitter },
      uSampleIndex: { value: 0 },
      uMaxSteps: { value: settings.maxSteps },
      uOrbitIterations: { value: settings.orbitIterations },
      uDeepMode: { value: 0 },
      uXray: { value: 0 },
      uTime: { value: 0 },
      uPower: { value: settings.power },
      uDistortion: { value: settings.distortion },
      uContrast: { value: settings.contrast },
      uLightAngle: { value: settings.lightAngle },
      uCameraDistance: { value: 3.2 },
      uFovTangent: { value: Math.tan(THREE.MathUtils.degToRad(21)) },
      uPixelWorld: { value: 0.001 },
      uCameraPositionHigh: { value: this.positionHigh },
      uCameraPositionLow: { value: this.positionLow },
      uCameraForward: { value: new THREE.Vector3() },
      uCameraRight: { value: new THREE.Vector3() },
      uCameraUp: { value: new THREE.Vector3() },
      uBaseColor: { value: new THREE.Color(settings.color) },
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
    const base = this.settings.renderScale;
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
    const targetSamples = this.interacting ? 1 : this.settings.idleSamples;
    return this.sampleIndex < targetSamples;
  }

  render(camera, timeSeconds) {
    this.#ensureTargets();
    if (!this.hasWork()) return null;
    const started = performance.now();
    const uniforms = this.fractalUniforms;
    const deepMode = camera.distance < 2.5e-4 && Math.abs(this.settings.power - 8) < 0.0005;
    const tangent = Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5));
    splitVector3(camera.position, this.positionHigh, this.positionLow);
    const [jitterX, jitterY] = sampleJitter(this.sampleIndex);
    this.jitter.set(jitterX, jitterY);

    uniforms.uPrevious.value = this.readTarget.texture;
    uniforms.uSampleIndex.value = this.sampleIndex;
    uniforms.uMaxSteps.value = this.interacting && this.settings.adaptive
      ? Math.max(64, Math.round(this.settings.maxSteps * 0.62))
      : this.settings.maxSteps;
    uniforms.uOrbitIterations.value = this.interacting && this.settings.adaptive
      ? Math.max(8, this.settings.orbitIterations - 3)
      : this.settings.orbitIterations;
    uniforms.uDeepMode.value = deepMode ? 1 : 0;
    uniforms.uXray.value = this.settings.xray ? 1 : 0;
    uniforms.uTime.value = timeSeconds;
    uniforms.uPower.value = this.settings.power;
    uniforms.uDistortion.value = this.settings.distortion;
    uniforms.uContrast.value = this.settings.contrast;
    uniforms.uLightAngle.value = this.settings.lightAngle;
    uniforms.uCameraDistance.value = camera.distance;
    uniforms.uFovTangent.value = tangent;
    uniforms.uPixelWorld.value = (2 * camera.distance * tangent) / this.targetHeight;
    uniforms.uCameraForward.value.copy(camera.forward);
    uniforms.uCameraRight.value.copy(camera.right);
    uniforms.uCameraUp.value.copy(camera.up);
    uniforms.uBaseColor.value.set(this.settings.color);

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
      targetSamples: this.interacting ? 1 : this.settings.idleSamples,
      precision: deepMode ? 'DF48' : 'FP32',
      width: this.targetWidth,
      height: this.targetHeight,
    };
  }

  saveScreenshot(filename = 'deep-fractal.png') {
    this.renderer.setRenderTarget(null);
    this.renderer.setViewport(0, 0, this.renderer.domElement.width, this.renderer.domElement.height);
    this.renderer.render(this.displayScene, fullscreenCamera);
    this.canvas.toBlob((blob) => {
      if (!blob) return;
      const link = document.createElement('a');
      link.download = filename;
      link.href = URL.createObjectURL(blob);
      link.click();
      window.setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    }, 'image/png');
  }

  dispose() {
    this.readTarget?.dispose();
    this.writeTarget?.dispose();
    this.fractalMaterial.dispose();
    this.displayMaterial.dispose();
    this.fractalScene.children[0]?.geometry.dispose();
    this.renderer.dispose();
  }
}
