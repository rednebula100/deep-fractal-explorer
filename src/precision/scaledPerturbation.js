import Decimal from 'decimal.js';
import { BinaryScale } from './BinaryScale.js';
import { powerEightNumber } from './mandelbulbReference.js';

const LOG2_ZERO = Number.NEGATIVE_INFINITY;

function maxAbs3(vector) {
  return Math.max(Math.abs(vector[0]), Math.abs(vector[1]), Math.abs(vector[2]));
}

export function normalizeScaledVector(mantissa, exponent2 = 0) {
  const maximum = maxAbs3(mantissa);
  if (maximum === 0) return { mantissa: [0, 0, 0], exponent2: 0 };
  if (!Number.isFinite(maximum) || !Number.isInteger(exponent2)) {
    throw new RangeError('Scaled vector components and exponent must be finite.');
  }
  const shift = Math.floor(Math.log2(maximum));
  const factor = 2 ** -shift;
  return {
    mantissa: mantissa.map((component) => component * factor),
    exponent2: exponent2 + shift,
  };
}

export function scaledVectorFromLocal(localVector, scale) {
  if (!(scale instanceof BinaryScale)) throw new TypeError('Scale must be a BinaryScale.');
  return normalizeScaledVector(
    localVector.map((component) => component * scale.mantissa),
    scale.exponent2,
  );
}

export function addScaledVectors(a, b) {
  if (maxAbs3(a.mantissa) === 0) return { mantissa: [...b.mantissa], exponent2: b.exponent2 };
  if (maxAbs3(b.mantissa) === 0) return { mantissa: [...a.mantissa], exponent2: a.exponent2 };
  const exponent2 = Math.max(a.exponent2, b.exponent2);
  const scaleA = a.exponent2 - exponent2 < -1074 ? 0 : 2 ** (a.exponent2 - exponent2);
  const scaleB = b.exponent2 - exponent2 < -1074 ? 0 : 2 ** (b.exponent2 - exponent2);
  return normalizeScaledVector([
    a.mantissa[0] * scaleA + b.mantissa[0] * scaleB,
    a.mantissa[1] * scaleA + b.mantissa[1] * scaleB,
    a.mantissa[2] * scaleA + b.mantissa[2] * scaleB,
  ], exponent2);
}

export function applyMatrixToScaledVector(matrix, vector) {
  if (matrix.length !== 9) throw new RangeError('Matrix must contain nine row-major components.');
  const source = vector.mantissa;
  return normalizeScaledVector([
    matrix[0] * source[0] + matrix[1] * source[1] + matrix[2] * source[2],
    matrix[3] * source[0] + matrix[4] * source[1] + matrix[5] * source[2],
    matrix[6] * source[0] + matrix[7] * source[1] + matrix[8] * source[2],
  ], vector.exponent2);
}

export function scaledVectorLog2Length(vector) {
  const length = Math.hypot(...vector.mantissa);
  return length === 0 ? LOG2_ZERO : Math.log2(length) + vector.exponent2;
}

export function scaledVectorToDecimalStrings(vector, precisionDigits = 160) {
  const DecimalType = Decimal.clone({ precision: precisionDigits, rounding: Decimal.ROUND_HALF_EVEN });
  const scale = new DecimalType(2).pow(vector.exponent2);
  return vector.mantissa.map((component) => (
    new DecimalType(component.toPrecision(17)).times(scale).toString()
  ));
}

export function computeScaledLinearPerturbation(reference, localDelta, scale) {
  if (reference.jacobians.length !== reference.steps * 9) {
    throw new Error('Reference orbit does not contain one 3x3 Jacobian per step.');
  }
  const deltaCenter = scaledVectorFromLocal(localDelta, scale);
  const deltas = [{ mantissa: [...deltaCenter.mantissa], exponent2: deltaCenter.exponent2 }];
  let delta = deltas[0];
  let maximumLog2 = scaledVectorLog2Length(delta);

  for (let step = 0; step < reference.steps; step += 1) {
    const matrix = reference.jacobians.subarray(step * 9, step * 9 + 9);
    delta = addScaledVectors(applyMatrixToScaledVector(matrix, delta), deltaCenter);
    deltas.push(delta);
    maximumLog2 = Math.max(maximumLog2, scaledVectorLog2Length(delta));
  }

  return { deltaCenter, deltas, maximumLog2 };
}

export function computeNonlinearPerturbation(reference, deltaCenter, maximumSteps = reference.steps) {
  if (!Array.isArray(deltaCenter) || deltaCenter.length !== 3 || !deltaCenter.every(Number.isFinite)) {
    throw new TypeError('Delta center must contain three finite components.');
  }
  const steps = Math.min(reference.steps, maximumSteps);
  const deltas = [[...deltaCenter]];
  let delta = deltas[0];
  for (let step = 0; step < steps; step += 1) {
    const offset = step * 3;
    const referencePosition = Array.from(reference.positions.subarray(offset, offset + 3));
    const perturbedPosition = referencePosition.map((component, axis) => component + delta[axis]);
    const referencePowered = powerEightNumber(referencePosition);
    const perturbedPowered = powerEightNumber(perturbedPosition);
    delta = perturbedPowered.map((component, axis) => (
      component - referencePowered[axis] + deltaCenter[axis]
    ));
    deltas.push(delta);
  }
  return { deltaCenter: [...deltaCenter], deltas };
}
