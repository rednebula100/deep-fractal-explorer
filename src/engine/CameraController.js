import * as THREE from 'three';
import { BinaryScale } from '../precision/BinaryScale.js';
import { DecimalVector3 } from '../precision/DecimalVector3.js';
import { DEEP_RENDER_DISTANCE, deepPanDelta, rescaleDeepViewOffset } from './deepNavigation.js';

const WORLD_UP = new THREE.Vector3(0, 1, 0);
const DEFAULT_VIEW = Object.freeze({
  theta: 0.5,
  phi: Math.PI * 0.5 - 0.2,
  distance: 3.4,
  fov: THREE.MathUtils.radToDeg(2 * Math.atan(1 / 1.5)),
  framingOffsetX: 0.23,
});

function mandelbulbDistance(point, power, iterations, distortion) {
  const c = new THREE.Vector3(point.x * distortion, point.y, point.z / distortion);
  const z = c.clone();
  let derivative = 1;
  let radius = 0;

  for (let index = 0; index < iterations; index += 1) {
    radius = z.length();
    if (radius > 4) break;
    if (radius < 1e-15) radius = 1e-15;

    const theta = Math.acos(THREE.MathUtils.clamp(z.y / radius, -1, 1));
    const phi = Math.atan2(z.x, z.z);
    const radiusPowerMinusOne = radius ** (power - 1);
    derivative = radiusPowerMinusOne * power * derivative + 1;
    const radiusPower = radiusPowerMinusOne * radius;
    const poweredTheta = theta * power;
    const poweredPhi = phi * power;
    const sinTheta = Math.sin(poweredTheta);

    z.set(
      radiusPower * sinTheta * Math.sin(poweredPhi),
      radiusPower * Math.cos(poweredTheta),
      radiusPower * sinTheta * Math.cos(poweredPhi),
    ).add(c);
  }

  if (!Number.isFinite(radius) || !Number.isFinite(derivative)) return 1;
  return 0.5 * Math.log(Math.max(radius, 1e-15)) * radius / Math.max(derivative, 1e-15);
}

function raySphere(origin, direction, radius = 1.65) {
  const projection = origin.dot(direction);
  const discriminant = projection * projection - origin.lengthSq() + radius * radius;
  if (discriminant < 0) return null;
  const root = Math.sqrt(discriminant);
  const near = -projection - root;
  const far = -projection + root;
  if (far < 0) return null;
  return [Math.max(near, 0), far];
}

export class CameraController {
  constructor(canvas, onChange, getFractalSettings, onStateChange = () => {}) {
    this.canvas = canvas;
    this.onChange = onChange;
    this.getFractalSettings = getFractalSettings;
    this.onStateChange = onStateChange;
    this.target = new THREE.Vector3();
    this.position = new THREE.Vector3();
    this.forward = new THREE.Vector3();
    this.right = new THREE.Vector3();
    this.up = new THREE.Vector3();
    this.theta = DEFAULT_VIEW.theta;
    this.phi = DEFAULT_VIEW.phi;
    this.distance = DEFAULT_VIEW.distance;
    this.fov = DEFAULT_VIEW.fov;
    this.framingOffsetX = DEFAULT_VIEW.framingOffsetX;
    this.pointer = new THREE.Vector2();
    this.drag = null;
    this.interacting = false;
    this.autoPilot = false;
    this.centerLocked = false;
    this.interactionTimer = 0;
    this.minimumDistance = 5e-11;
    this.deepZoomActive = false;
    this.deepScale = null;
    this.deepAnchor = null;
    this.deepCameraOrigin = new THREE.Vector3();
    this.deepViewOffset = new THREE.Vector3();
    this.deepPanNeedsRebase = false;
    this.deepNavigationRevision = 0;
    this.#bindEvents();
    this.updateBasis();
  }

  #bindEvents() {
    this.canvas.addEventListener('contextmenu', (event) => event.preventDefault());
    this.canvas.addEventListener('pointerdown', (event) => {
      if (this.autoPilot) this.setAutoPilot(false);
      this.canvas.setPointerCapture(event.pointerId);
      this.drag = { id: event.pointerId, x: event.clientX, y: event.clientY, pan: event.button === 2 || event.shiftKey };
      this.#markInteraction();
    });
    this.canvas.addEventListener('pointermove', (event) => {
      this.#updatePointer(event);
      if (!this.drag || this.drag.id !== event.pointerId) return;
      const deltaX = event.clientX - this.drag.x;
      const deltaY = event.clientY - this.drag.y;
      this.drag.x = event.clientX;
      this.drag.y = event.clientY;

      if (this.drag.pan && this.deepZoomActive) {
        const localDelta = deepPanDelta(
          deltaX,
          deltaY,
          this.fov,
          this.canvas.clientHeight,
        );
        this.deepViewOffset.addScaledVector(this.right, localDelta.x);
        this.deepViewOffset.addScaledVector(this.up, localDelta.y);
        this.deepPanNeedsRebase = true;
        this.deepNavigationRevision += 1;
        this.updateBasis();
        this.#markInteraction();
        this.onChange(true);
        return;
      }
      if (this.drag.pan && !this.centerLocked) {
        const worldPerPixel = 2 * this.distance * Math.tan(THREE.MathUtils.degToRad(this.fov * 0.5)) / Math.max(1, this.canvas.clientHeight);
        this.target.addScaledVector(this.right, -deltaX * worldPerPixel);
        this.target.addScaledVector(this.up, deltaY * worldPerPixel);
      } else {
        this.theta -= deltaX * 0.005;
        this.phi = THREE.MathUtils.clamp(this.phi - deltaY * 0.005, 0.04, Math.PI - 0.04);
        if (this.deepZoomActive) this.deepNavigationRevision += 1;
      }
      this.updateBasis();
      this.#markInteraction();
      this.onChange(true);
    });
    const endDrag = (event) => {
      if (this.drag?.id === event.pointerId) this.drag = null;
      this.#markInteraction();
    };
    this.canvas.addEventListener('pointerup', endDrag);
    this.canvas.addEventListener('pointercancel', endDrag);
    this.canvas.addEventListener('wheel', (event) => {
      event.preventDefault();
      if (this.autoPilot) this.setAutoPilot(false);
      this.#updatePointer(event);
      const factor = Math.exp(THREE.MathUtils.clamp(event.deltaY, -180, 180) * 0.0016);
      if (this.deepZoomActive) {
        this.deepScale.multiply(factor);
        rescaleDeepViewOffset(this.deepViewOffset, factor);
        this.deepNavigationRevision += 1;
        this.updateBasis();
        this.#markInteraction();
        this.onChange(true);
        return;
      }
      if (factor < 1 && !this.centerLocked) {
        const hit = this.#findFocusPoint(this.pointer.x, this.pointer.y);
        if (hit) {
          const focusStrength = THREE.MathUtils.clamp((1 - factor) * 2.8, 0.08, 0.42);
          this.target.lerp(hit, focusStrength);
        }
      }
      this.distance = THREE.MathUtils.clamp(this.distance * factor, this.minimumDistance, 12);
      this.updateBasis();
      this.#markInteraction();
      this.onChange(true);
    }, { passive: false });
  }

  #updatePointer(event) {
    const bounds = this.canvas.getBoundingClientRect();
    this.pointer.set(
      ((event.clientX - bounds.left) / Math.max(1, bounds.width)) * 2 - 1,
      1 - ((event.clientY - bounds.top) / Math.max(1, bounds.height)) * 2,
    );
  }

  #markInteraction() {
    this.interacting = true;
    window.clearTimeout(this.interactionTimer);
    this.interactionTimer = window.setTimeout(() => {
      this.interacting = false;
      this.onChange(false);
    }, 150);
  }

  #findFocusPoint(ndcX, ndcY) {
    const aspect = this.canvas.clientWidth / Math.max(1, this.canvas.clientHeight);
    const tangent = Math.tan(THREE.MathUtils.degToRad(this.fov * 0.5));
    const ray = this.forward.clone()
      .addScaledVector(this.right, ndcX * aspect * tangent)
      .addScaledVector(this.up, ndcY * tangent)
      .normalize();
    const bounds = raySphere(this.position, ray);
    if (!bounds) return null;

    const settings = this.getFractalSettings();
    const point = new THREE.Vector3();
    let travel = bounds[0];
    const epsilon = Math.max(this.distance * 1e-5, 5e-14);
    for (let step = 0; step < 180 && travel <= bounds[1]; step += 1) {
      point.copy(ray).multiplyScalar(travel).add(this.position);
      const distance = Math.abs(mandelbulbDistance(point, settings.power, Math.min(settings.orbitIterations, 20), settings.distortion));
      if (distance < epsilon) {
        return point.clone();
      }
      travel += Math.max(distance * 0.65, epsilon * 0.35);
    }
    return null;
  }

  updateBasis() {
    const sinPhi = Math.sin(this.phi);
    const orbitDirection = this.deepCameraOrigin.set(
      Math.sin(this.theta) * sinPhi,
      Math.cos(this.phi),
      Math.cos(this.theta) * sinPhi,
    ).normalize();
    if (this.deepZoomActive) {
      const representableDistance = this.deepScale.toNumber();
      this.distance = representableDistance;
      this.position.copy(this.target);
      if (representableDistance > 0) this.position.addScaledVector(orbitDirection, representableDistance);
      this.forward.copy(orbitDirection).negate();
      this.right.crossVectors(this.forward, WORLD_UP).normalize();
      this.up.crossVectors(this.right, this.forward).normalize();
      return;
    }
    this.position.copy(orbitDirection).multiplyScalar(this.distance).add(this.target);
    this.forward.copy(this.target).sub(this.position).normalize();
    this.right.crossVectors(this.forward, WORLD_UP).normalize();
    const horizontalFraming = this.distance
      * Math.tan(THREE.MathUtils.degToRad(this.fov * 0.5))
      * this.framingOffsetX;
    this.forward.copy(this.target)
      .addScaledVector(this.right, horizontalFraming)
      .sub(this.position)
      .normalize();
    this.right.crossVectors(this.forward, WORLD_UP).normalize();
    this.up.crossVectors(this.right, this.forward).normalize();
  }

  update(deltaSeconds) {
    if (!this.autoPilot || this.interacting) return false;
    this.target.set(0, 0, 0);
    this.theta += deltaSeconds * 0.085;
    const elapsed = performance.now() * 0.001;
    this.phi = DEFAULT_VIEW.phi - Math.sin(elapsed * 0.5) * 0.2;
    this.distance = DEFAULT_VIEW.distance + Math.cos(elapsed * 0.3) * 0.45;
    this.updateBasis();
    return true;
  }

  reset() {
    this.autoPilot = false;
    this.target.set(0, 0, 0);
    this.theta = DEFAULT_VIEW.theta;
    this.phi = DEFAULT_VIEW.phi;
    this.distance = DEFAULT_VIEW.distance;
    this.deepZoomActive = false;
    this.deepScale = null;
    this.deepAnchor = null;
    this.deepViewOffset.set(0, 0, 0);
    this.deepPanNeedsRebase = false;
    this.deepNavigationRevision += 1;
    this.fov = DEFAULT_VIEW.fov;
    this.updateBasis();
    this.onStateChange();
    this.onChange(true);
  }

  setAutoPilot(enabled) {
    this.autoPilot = enabled;
    if (enabled) {
      this.deepZoomActive = false;
      this.deepScale = null;
      this.deepAnchor = null;
      this.deepViewOffset.set(0, 0, 0);
      this.deepPanNeedsRebase = false;
      this.deepNavigationRevision += 1;
      this.target.set(0, 0, 0);
      this.distance = DEFAULT_VIEW.distance;
      this.updateBasis();
    }
    this.onStateChange();
    this.onChange(false);
  }

  setCenterLocked(enabled) {
    this.centerLocked = enabled;
    if (enabled && !this.deepZoomActive) {
      this.target.set(0, 0, 0);
      this.updateBasis();
    }
    this.onStateChange();
    this.onChange(false);
  }

  getReferencePoint() {
    return this.#findFocusPoint(0, 0) ?? this.target.clone();
  }

  getReferenceCenter(precisionDigits = 160) {
    if (this.deepAnchor) {
      const scale = this.getScaleDecimal(precisionDigits);
      return this.deepAnchor
        .addScaled(this.deepViewOffset, scale)
        .toStrings();
    }
    const point = this.getReferencePoint();
    return DecimalVector3.fromNumbers(point.x, point.y, point.z, precisionDigits).toStrings();
  }

  getReferenceDirection() {
    return {
      x: this.forward.x.toPrecision(17),
      y: this.forward.y.toPrecision(17),
      z: this.forward.z.toPrecision(17),
    };
  }

  getReferenceTileDirection(localX, localY) {
    if (!Number.isFinite(localX) || !Number.isFinite(localY)) {
      throw new TypeError('Reference tile offsets must be finite.');
    }
    const direction = this.forward.clone()
      .addScaledVector(this.right, localX / DEEP_RENDER_DISTANCE)
      .addScaledVector(this.up, localY / DEEP_RENDER_DISTANCE)
      .normalize();
    return {
      x: direction.x.toPrecision(17),
      y: direction.y.toPrecision(17),
      z: direction.z.toPrecision(17),
    };
  }

  getReferenceTileSeed(localX, localY, precisionDigits = 160) {
    if (!Number.isFinite(localX) || !Number.isFinite(localY)) {
      throw new TypeError('Reference tile offsets must be finite.');
    }
    const center = this.getReferenceCenter(precisionDigits);
    const anchor = new DecimalVector3(center.x, center.y, center.z, precisionDigits);
    const scale = this.getScaleDecimal(precisionDigits);
    return anchor
      .addScaled(this.right, new anchor.Decimal(scale).times(localX).toString())
      .addScaled(this.up, new anchor.Decimal(scale).times(localY).toString())
      .toStrings();
  }

  activateDeepZoom(center, precisionDigits = 160) {
    if (!this.deepScale) this.deepScale = BinaryScale.fromNumber(Math.max(this.distance, Number.MIN_VALUE));
    if (!this.deepZoomActive) {
      const orbitDirection = this.forward.clone().negate().normalize();
      this.phi = Math.acos(THREE.MathUtils.clamp(orbitDirection.y, -1, 1));
      this.theta = Math.atan2(orbitDirection.x, orbitDirection.z);
    }
    this.deepAnchor = new DecimalVector3(center.x, center.y, center.z, precisionDigits);
    this.deepViewOffset.set(0, 0, 0);
    this.deepPanNeedsRebase = false;
    this.deepNavigationRevision += 1;
    const numericCenter = this.deepAnchor.toNumbers();
    this.target.set(numericCenter.x, numericCenter.y, numericCenter.z);
    this.deepZoomActive = true;
    this.updateBasis();
    this.onStateChange();
    this.onChange(false);
  }

  getScaleDescriptor() {
    const scale = this.deepZoomActive
      ? this.deepScale
      : BinaryScale.fromNumber(Math.max(this.distance, Number.MIN_VALUE));
    return scale.toJSON();
  }

  getScaleDecimal(precisionDigits = 160) {
    const scale = this.deepZoomActive
      ? this.deepScale
      : BinaryScale.fromNumber(Math.max(this.distance, Number.MIN_VALUE));
    return scale.toDecimalString(precisionDigits);
  }

  getZoomLabel() {
    return this.deepZoomActive ? this.deepScale.format() : this.distance.toExponential(2);
  }

  getDepthDigits() {
    return this.deepZoomActive ? this.deepScale.decimalDigitsBelowOne() : Math.max(0, -Math.log10(this.distance));
  }

  needsDeepReferenceRebase() {
    return this.deepZoomActive && this.deepPanNeedsRebase;
  }

  cancelDeepPanRebaseRequest() {
    this.deepPanNeedsRebase = false;
  }

  getDeepNavigationRevision() {
    return this.deepNavigationRevision;
  }

  rollbackDeepDive(factor = 10) {
    if (!this.deepZoomActive) return false;
    this.deepScale.multiply(factor);
    rescaleDeepViewOffset(this.deepViewOffset, factor);
    this.deepNavigationRevision += 1;
    this.updateBasis();
    this.onChange(false);
    return true;
  }

  dive(factor = 0.1) {
    if (this.deepZoomActive) {
      this.deepScale.multiply(factor);
      rescaleDeepViewOffset(this.deepViewOffset, factor);
      this.deepNavigationRevision += 1;
      this.updateBasis();
      this.#markInteraction();
      this.onChange(true);
      return true;
    }
    const hit = this.#findFocusPoint(0, 0);
    if (!hit) return false;
    if (!this.centerLocked) this.target.copy(hit);
    this.distance = Math.max(this.distance * factor, this.minimumDistance);
    this.updateBasis();
    this.#markInteraction();
    this.onChange(true);
    return true;
  }
}
