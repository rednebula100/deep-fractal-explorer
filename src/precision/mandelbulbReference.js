import Decimal from 'decimal.js';
import { validatePrecisionDigits } from './DecimalVector3.js';

const DEFAULT_GUARD_DIGITS = 24;

function dualConstant(DecimalType, value) {
  const zero = new DecimalType(0);
  return { value: new DecimalType(value), gradient: [zero, zero, zero] };
}

function dualVariable(DecimalType, value, axis) {
  const gradient = [new DecimalType(0), new DecimalType(0), new DecimalType(0)];
  gradient[axis] = new DecimalType(1);
  return { value: new DecimalType(value), gradient };
}

function dualAdd(a, b) {
  return {
    value: a.value.plus(b.value),
    gradient: a.gradient.map((component, index) => component.plus(b.gradient[index])),
  };
}

function dualSubtract(a, b) {
  return {
    value: a.value.minus(b.value),
    gradient: a.gradient.map((component, index) => component.minus(b.gradient[index])),
  };
}

function dualMultiply(a, b) {
  return {
    value: a.value.times(b.value),
    gradient: a.gradient.map((component, index) => (
      component.times(b.value).plus(a.value.times(b.gradient[index]))
    )),
  };
}

function dualScale(DecimalType, value, scale) {
  return dualMultiply(value, dualConstant(DecimalType, scale));
}

function dualDivide(a, b) {
  const denominator = b.value.times(b.value);
  return {
    value: a.value.dividedBy(b.value),
    gradient: a.gradient.map((component, index) => (
      component.times(b.value).minus(a.value.times(b.gradient[index])).dividedBy(denominator)
    )),
  };
}

function dualSquareRoot(value) {
  const root = value.value.sqrt();
  const denominator = root.times(2);
  return {
    value: root,
    gradient: value.gradient.map((component) => component.dividedBy(denominator)),
  };
}

function dualSquare(value) {
  return dualMultiply(value, value);
}

function dualComplexSquare(DecimalType, pair) {
  return [
    dualSubtract(dualSquare(pair[0]), dualSquare(pair[1])),
    dualScale(DecimalType, dualMultiply(pair[0], pair[1]), 2),
  ];
}

function numberDualVariable(value, axis) {
  const gradient = [0, 0, 0];
  gradient[axis] = 1;
  return { value, gradient };
}

function numberDualAdd(a, b) {
  return { value: a.value + b.value, gradient: a.gradient.map((component, index) => component + b.gradient[index]) };
}

function numberDualSubtract(a, b) {
  return { value: a.value - b.value, gradient: a.gradient.map((component, index) => component - b.gradient[index]) };
}

function numberDualMultiply(a, b) {
  return {
    value: a.value * b.value,
    gradient: a.gradient.map((component, index) => component * b.value + a.value * b.gradient[index]),
  };
}

function numberDualDivide(a, b) {
  const denominator = b.value * b.value;
  return {
    value: a.value / b.value,
    gradient: a.gradient.map((component, index) => (
      (component * b.value - a.value * b.gradient[index]) / denominator
    )),
  };
}

function numberDualSquareRoot(value) {
  const root = Math.sqrt(value.value);
  return { value: root, gradient: value.gradient.map((component) => component / (2 * root)) };
}

function numberDualSquare(value) {
  return numberDualMultiply(value, value);
}

function numberDualComplexSquare(pair) {
  return [
    numberDualSubtract(numberDualSquare(pair[0]), numberDualSquare(pair[1])),
    {
      value: 2 * pair[0].value * pair[1].value,
      gradient: pair[0].gradient.map((component, index) => (
        2 * (component * pair[1].value + pair[0].value * pair[1].gradient[index])
      )),
    },
  ];
}

function decimalComplexSquare(pair) {
  return [
    pair[0].times(pair[0]).minus(pair[1].times(pair[1])),
    pair[0].times(pair[1]).times(2),
  ];
}

export function createDecimalType(precisionDigits, guardDigits = DEFAULT_GUARD_DIGITS) {
  validatePrecisionDigits(precisionDigits);
  if (!Number.isInteger(guardDigits) || guardDigits < 8 || guardDigits > 128) {
    throw new RangeError('Guard digits must be an integer between 8 and 128.');
  }
  return Decimal.clone({
    precision: precisionDigits + guardDigits,
    rounding: Decimal.ROUND_HALF_EVEN,
    toExpNeg: -20,
    toExpPos: 20,
  });
}

export function powerEightDecimal(vector, DecimalType) {
  const [x, y, z] = vector;
  const radius = x.times(x).plus(y.times(y)).plus(z.times(z)).sqrt();
  if (radius.isZero()) {
    const zero = new DecimalType(0);
    return [zero, zero, zero];
  }

  const radial = x.times(x).plus(z.times(z)).sqrt();
  let theta = [y.dividedBy(radius), radial.dividedBy(radius)];
  let phi = radial.isZero()
    ? [new DecimalType(1), new DecimalType(0)]
    : [z.dividedBy(radial), x.dividedBy(radial)];
  for (let index = 0; index < 3; index += 1) {
    theta = decimalComplexSquare(theta);
    phi = decimalComplexSquare(phi);
  }

  const radius2 = radius.times(radius);
  const radius4 = radius2.times(radius2);
  const radius8 = radius4.times(radius4);
  return [
    radius8.times(theta[1]).times(phi[1]),
    radius8.times(theta[0]),
    radius8.times(theta[1]).times(phi[0]),
  ];
}

export function powerEightWithJacobian(vector, DecimalType) {
  const radiusSquared = vector[0].times(vector[0])
    .plus(vector[1].times(vector[1]))
    .plus(vector[2].times(vector[2]));
  const radialSquared = vector[0].times(vector[0]).plus(vector[2].times(vector[2]));
  if (radiusSquared.isZero() || radialSquared.isZero()) {
    return {
      value: powerEightDecimal(vector, DecimalType),
      jacobian: Array.from({ length: 9 }, () => new DecimalType(0)),
      singular: true,
    };
  }

  const x = dualVariable(DecimalType, vector[0], 0);
  const y = dualVariable(DecimalType, vector[1], 1);
  const z = dualVariable(DecimalType, vector[2], 2);
  const radius = dualSquareRoot(dualAdd(dualAdd(dualSquare(x), dualSquare(y)), dualSquare(z)));
  const radial = dualSquareRoot(dualAdd(dualSquare(x), dualSquare(z)));
  let theta = [dualDivide(y, radius), dualDivide(radial, radius)];
  let phi = [dualDivide(z, radial), dualDivide(x, radial)];
  for (let index = 0; index < 3; index += 1) {
    theta = dualComplexSquare(DecimalType, theta);
    phi = dualComplexSquare(DecimalType, phi);
  }

  const radius2 = dualSquare(radius);
  const radius4 = dualSquare(radius2);
  const radius8 = dualSquare(radius4);
  const output = [
    dualMultiply(radius8, dualMultiply(theta[1], phi[1])),
    dualMultiply(radius8, theta[0]),
    dualMultiply(radius8, dualMultiply(theta[1], phi[0])),
  ];
  return {
    value: output.map((component) => component.value),
    jacobian: output.flatMap((component) => component.gradient),
    singular: false,
  };
}

export function powerEightNumber(vector) {
  const [x, y, z] = vector;
  const radius = Math.hypot(x, y, z);
  if (radius === 0) return [0, 0, 0];
  const radial = Math.hypot(x, z);
  let theta = [y / radius, radial / radius];
  let phi = radial === 0 ? [1, 0] : [z / radial, x / radial];
  for (let index = 0; index < 3; index += 1) {
    theta = [theta[0] ** 2 - theta[1] ** 2, 2 * theta[0] * theta[1]];
    phi = [phi[0] ** 2 - phi[1] ** 2, 2 * phi[0] * phi[1]];
  }
  const radius8 = radius ** 8;
  return [
    radius8 * theta[1] * phi[1],
    radius8 * theta[0],
    radius8 * theta[1] * phi[0],
  ];
}

export function powerEightWithJacobianNumber(vector) {
  const numeric = vector.map(Number);
  const radiusSquared = numeric[0] ** 2 + numeric[1] ** 2 + numeric[2] ** 2;
  const radialSquared = numeric[0] ** 2 + numeric[2] ** 2;
  if (radiusSquared === 0 || radialSquared === 0) {
    return { jacobian: Array(9).fill(0), singular: true };
  }

  const x = numberDualVariable(numeric[0], 0);
  const y = numberDualVariable(numeric[1], 1);
  const z = numberDualVariable(numeric[2], 2);
  const radius = numberDualSquareRoot(numberDualAdd(numberDualAdd(numberDualSquare(x), numberDualSquare(y)), numberDualSquare(z)));
  const radial = numberDualSquareRoot(numberDualAdd(numberDualSquare(x), numberDualSquare(z)));
  let theta = [numberDualDivide(y, radius), numberDualDivide(radial, radius)];
  let phi = [numberDualDivide(z, radial), numberDualDivide(x, radial)];
  for (let index = 0; index < 3; index += 1) {
    theta = numberDualComplexSquare(theta);
    phi = numberDualComplexSquare(phi);
  }

  const radius2 = numberDualSquare(radius);
  const radius4 = numberDualSquare(radius2);
  const radius8 = numberDualSquare(radius4);
  const output = [
    numberDualMultiply(radius8, numberDualMultiply(theta[1], phi[1])),
    numberDualMultiply(radius8, theta[0]),
    numberDualMultiply(radius8, numberDualMultiply(theta[1], phi[0])),
  ];
  return { jacobian: output.flatMap((component) => component.gradient), singular: false };
}

function vectorRadius(vector) {
  return vector[0].times(vector[0]).plus(vector[1].times(vector[1])).plus(vector[2].times(vector[2])).sqrt();
}

function appendVector(target, vector) {
  target.push(vector[0].toNumber(), vector[1].toNumber(), vector[2].toNumber());
}

function appendExactVector(target, vector) {
  target.push(vector[0].toString(), vector[1].toString(), vector[2].toString());
}

export function computeReferenceOrbit({
  center,
  precisionDigits = 160,
  iterations = 24,
  bailout = 4,
  includeExact = false,
  includeJacobians = true,
  jacobianPrecision = 'decimal',
}) {
  validatePrecisionDigits(precisionDigits);
  if (!Number.isInteger(iterations) || iterations < 1 || iterations > 512) {
    throw new RangeError('Iterations must be an integer between 1 and 512.');
  }
  if (!['decimal', 'float64'].includes(jacobianPrecision)) {
    throw new RangeError('Jacobian precision must be decimal or float64.');
  }
  if (!Number.isFinite(bailout) || bailout <= 1) throw new RangeError('Bailout must be greater than one.');

  const DecimalType = createDecimalType(precisionDigits);
  const c = [new DecimalType(center.x), new DecimalType(center.y), new DecimalType(center.z)];
  if (!c.every((component) => component.isFinite())) throw new TypeError('Reference center must be finite.');

  let z = c.map((component) => new DecimalType(component));
  const positions = [];
  const radii = [];
  const jacobians = [];
  const exactOrbit = [];
  let singularSteps = 0;
  let escaped = false;

  appendVector(positions, z);
  if (includeExact) appendExactVector(exactOrbit, z);
  radii.push(vectorRadius(z).toNumber());

  for (let step = 0; step < iterations; step += 1) {
    if (radii[radii.length - 1] > bailout) {
      escaped = true;
      break;
    }

    let powered;
    if (includeJacobians) {
      const evaluation = jacobianPrecision === 'float64'
        ? powerEightWithJacobianNumber(z)
        : powerEightWithJacobian(z, DecimalType);
      powered = jacobianPrecision === 'float64' ? powerEightDecimal(z, DecimalType) : evaluation.value;
      if (evaluation.singular) singularSteps += 1;
      jacobians.push(...evaluation.jacobian.map((component) => (
        typeof component === 'number' ? component : component.toNumber()
      )));
    } else {
      powered = powerEightDecimal(z, DecimalType);
    }
    z = powered.map((component, axis) => component.plus(c[axis]));
    appendVector(positions, z);
    if (includeExact) appendExactVector(exactOrbit, z);
    radii.push(vectorRadius(z).toNumber());
  }

  return {
    schemaVersion: 1,
    formula: 'mandelbulb-power-8-spherical',
    positionLayout: 'xyz',
    jacobianLayout: 'row-major-3x3',
    jacobianPrecision,
    precisionDigits,
    guardDigits: DEFAULT_GUARD_DIGITS,
    center: { x: c[0].toString(), y: c[1].toString(), z: c[2].toString() },
    steps: radii.length - 1,
    escaped: escaped || radii[radii.length - 1] > bailout,
    singularSteps,
    positions: new Float64Array(positions),
    radii: new Float64Array(radii),
    jacobians: new Float64Array(jacobians),
    exactOrbit: includeExact ? exactOrbit : undefined,
  };
}

function decimalVectorAtOffset(center, direction, distance, DecimalType) {
  return center.map((component, axis) => component.plus(distance.times(direction[axis])));
}

function escapesWithin(vector, constant, DecimalType, iterations, bailout) {
  let z = vector.map((component) => new DecimalType(component));
  const bailoutDecimal = new DecimalType(bailout);
  for (let step = 0; step < iterations; step += 1) {
    if (vectorRadius(z).greaterThan(bailoutDecimal)) return true;
    const powered = powerEightDecimal(z, DecimalType);
    z = powered.map((component, axis) => component.plus(constant[axis]));
  }
  return vectorRadius(z).greaterThan(bailoutDecimal);
}

/**
 * Refines a finite-precision surface hit into an arbitrary-precision point just
 * inside the same view-ray boundary. Keeping the reference on the non-escaping
 * side gives perturbations a long orbit instead of truncating at the first
 * approximate hit's early escape.
 */
export function refineReferenceCenter({
  center,
  direction,
  scale,
  precisionDigits = 160,
  iterations = 48,
  bailout = 4,
  refinementBits = 36,
}) {
  validatePrecisionDigits(precisionDigits);
  if (!Number.isInteger(iterations) || iterations < 4 || iterations > 512) {
    throw new RangeError('Refinement iterations must be an integer between 4 and 512.');
  }
  if (!Number.isInteger(refinementBits) || refinementBits < 12 || refinementBits > 80) {
    throw new RangeError('Refinement bits must be an integer between 12 and 80.');
  }
  const DecimalType = createDecimalType(precisionDigits);
  const seed = [new DecimalType(center.x), new DecimalType(center.y), new DecimalType(center.z)];
  const ray = [new DecimalType(direction.x), new DecimalType(direction.y), new DecimalType(direction.z)];
  const rayLength = vectorRadius(ray);
  if (rayLength.isZero()) throw new RangeError('Refinement direction must be non-zero.');
  const normalizedRay = ray.map((component) => component.dividedBy(rayLength));
  const viewScale = new DecimalType(scale);
  if (!viewScale.isFinite() || !viewScale.isPositive()) throw new RangeError('Refinement scale must be positive.');

  let span = viewScale.times(2);
  let outside;
  let inside;
  let bracketed = false;
  let expansions = 0;
  for (; expansions < 8; expansions += 1) {
    outside = decimalVectorAtOffset(seed, normalizedRay, span.negated(), DecimalType);
    inside = decimalVectorAtOffset(seed, normalizedRay, span, DecimalType);
    const outsideEscapes = escapesWithin(outside, outside, DecimalType, iterations, bailout);
    const insideEscapes = escapesWithin(inside, inside, DecimalType, iterations, bailout);
    if (outsideEscapes !== insideEscapes) {
      if (!outsideEscapes) [outside, inside] = [inside, outside];
      bracketed = true;
      break;
    }
    span = span.times(4);
  }

  if (!bracketed) {
    return {
      center: { x: seed[0].toString(), y: seed[1].toString(), z: seed[2].toString() },
      bracketed: false,
      refinementBits: 0,
      expansions,
      arithmetic: 'decimal',
    };
  }

  for (let bit = 0; bit < refinementBits; bit += 1) {
    const midpoint = outside.map((component, axis) => component.plus(inside[axis]).times(0.5));
    if (escapesWithin(midpoint, midpoint, DecimalType, iterations, bailout)) outside = midpoint;
    else inside = midpoint;
  }

  return {
    center: { x: inside[0].toString(), y: inside[1].toString(), z: inside[2].toString() },
    bracketed: true,
    refinementBits,
    expansions,
    arithmetic: 'decimal',
  };
}

function numberEscapesWithin(point, iterations, bailout) {
  let z = [...point];
  for (let step = 0; step < iterations; step += 1) {
    if (Math.hypot(...z) > bailout) return true;
    const powered = powerEightNumber(z);
    z = powered.map((component, axis) => component + point[axis]);
  }
  return Math.hypot(...z) > bailout;
}

export function refineReferenceCenterNumber({
  center,
  direction,
  scale,
  iterations = 48,
  bailout = 4,
  refinementBits = 20,
}) {
  const seed = [Number(center.x), Number(center.y), Number(center.z)];
  const rayLength = Math.hypot(Number(direction.x), Number(direction.y), Number(direction.z));
  if (!seed.every(Number.isFinite) || !Number.isFinite(rayLength) || rayLength === 0) {
    throw new RangeError('Float64 refinement inputs must be finite.');
  }
  const ray = [Number(direction.x) / rayLength, Number(direction.y) / rayLength, Number(direction.z) / rayLength];
  let span = Number(scale) * 2;
  let outside;
  let inside;
  let bracketed = false;
  let expansions = 0;
  for (; expansions < 8; expansions += 1) {
    outside = seed.map((component, axis) => component - ray[axis] * span);
    inside = seed.map((component, axis) => component + ray[axis] * span);
    const outsideEscapes = numberEscapesWithin(outside, iterations, bailout);
    const insideEscapes = numberEscapesWithin(inside, iterations, bailout);
    if (outsideEscapes !== insideEscapes) {
      if (!outsideEscapes) [outside, inside] = [inside, outside];
      bracketed = true;
      break;
    }
    span *= 4;
  }
  if (!bracketed) {
    return {
      center: { x: seed[0].toPrecision(17), y: seed[1].toPrecision(17), z: seed[2].toPrecision(17) },
      bracketed: false,
      refinementBits: 0,
      expansions,
      arithmetic: 'float64',
    };
  }
  for (let bit = 0; bit < refinementBits; bit += 1) {
    const midpoint = outside.map((component, axis) => (component + inside[axis]) * 0.5);
    if (numberEscapesWithin(midpoint, iterations, bailout)) outside = midpoint;
    else inside = midpoint;
  }
  return {
    center: { x: inside[0].toPrecision(17), y: inside[1].toPrecision(17), z: inside[2].toPrecision(17) },
    bracketed: true,
    refinementBits,
    expansions,
    arithmetic: 'float64',
  };
}

export function computeLinearPerturbation(reference, deltaCenter, { relativeDeltaThreshold = 1e-3 } = {}) {
  if (reference.jacobians.length !== reference.steps * 9) {
    throw new Error('Reference orbit does not contain one 3x3 Jacobian per step.');
  }
  if (!Number.isFinite(relativeDeltaThreshold) || relativeDeltaThreshold <= 0) {
    throw new RangeError('Relative delta threshold must be a positive finite number.');
  }
  const deltaC = new Float64Array([deltaCenter.x, deltaCenter.y, deltaCenter.z]);
  const deltas = new Float64Array((reference.steps + 1) * 3);
  const relativeDeltas = new Float64Array(reference.steps + 1);
  deltas.set(deltaC, 0);
  relativeDeltas[0] = Math.hypot(...deltaC) / Math.max(reference.radii[0], Number.MIN_VALUE);
  let maxRelativeDelta = relativeDeltas[0];
  let validThroughStep = relativeDeltas[0] <= relativeDeltaThreshold ? 0 : -1;

  for (let step = 0; step < reference.steps; step += 1) {
    const sourceOffset = step * 3;
    const matrixOffset = step * 9;
    const targetOffset = (step + 1) * 3;
    for (let row = 0; row < 3; row += 1) {
      deltas[targetOffset + row] = deltaC[row]
        + reference.jacobians[matrixOffset + row * 3] * deltas[sourceOffset]
        + reference.jacobians[matrixOffset + row * 3 + 1] * deltas[sourceOffset + 1]
        + reference.jacobians[matrixOffset + row * 3 + 2] * deltas[sourceOffset + 2];
    }
    const deltaNorm = Math.hypot(deltas[targetOffset], deltas[targetOffset + 1], deltas[targetOffset + 2]);
    const referenceRadius = Math.max(reference.radii[step + 1], Number.MIN_VALUE);
    relativeDeltas[step + 1] = deltaNorm / referenceRadius;
    maxRelativeDelta = Math.max(maxRelativeDelta, relativeDeltas[step + 1]);
    if (validThroughStep === step && relativeDeltas[step + 1] <= relativeDeltaThreshold) {
      validThroughStep = step + 1;
    }
  }

  return { deltas, relativeDeltas, maxRelativeDelta, validThroughStep, relativeDeltaThreshold };
}
