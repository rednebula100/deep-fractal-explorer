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
}) {
  validatePrecisionDigits(precisionDigits);
  if (!Number.isInteger(iterations) || iterations < 1 || iterations > 256) {
    throw new RangeError('Iterations must be an integer between 1 and 256.');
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
      const evaluation = powerEightWithJacobian(z, DecimalType);
      powered = evaluation.value;
      if (evaluation.singular) singularSteps += 1;
      jacobians.push(...evaluation.jacobian.map((component) => component.toNumber()));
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
