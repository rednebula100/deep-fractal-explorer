import { describe, expect, it } from 'vitest';
import Decimal from 'decimal.js';
import { DecimalVector3 } from './DecimalVector3.js';
import {
  computeLinearPerturbation,
  computeQuadraticPerturbation,
  computeReferenceOrbit,
  createDecimalType,
  encodeReferenceOrbitDelta,
  powerEightDecimal,
  powerEightJetEnvelopeLog2,
  powerEightNumber,
  powerEightWithJacobian,
  powerEightWithJacobianNumber,
  refineReferenceCenter,
  refineReferenceCenterNumber,
} from './mandelbulbReference.js';

describe('arbitrary-precision Mandelbulb foundation', () => {
  it('keeps offsets that binary64 cannot represent', () => {
    const anchor = new DecimalVector3('1', '0', '0', 260);
    const moved = anchor.addOffset({ x: '1e-200', y: '-2e-210', z: '3e-220' });
    expect(moved.subtract(anchor)).toEqual({ x: '1e-200', y: '-2e-210', z: '3e-220' });
    expect(moved.toNumbers().x).toBe(1);
  });

  it('encodes inter-reference orbit deltas below binary64 resolution', () => {
    const precisionDigits = 180;
    const nearbyX = `0.1${'0'.repeat(118)}1`;
    const origin = computeReferenceOrbit({
      center: { x: '0.1', y: '0.2', z: '-0.15' },
      precisionDigits,
      iterations: 4,
      includeExact: true,
    });
    const nearby = computeReferenceOrbit({
      center: { x: nearbyX, y: '0.2', z: '-0.15' },
      precisionDigits,
      iterations: 4,
      includeExact: true,
    });
    const encoded = encodeReferenceOrbitDelta(
      nearby.exactOrbit,
      origin.exactOrbit,
      precisionDigits,
    );
    const DecimalType = Decimal.clone({ precision: precisionDigits });
    const reconstructed = new DecimalType(encoded.mantissas[0].toPrecision(17))
      .times(new DecimalType(2).pow(encoded.exponents[0]));

    expect(nearby.positions[0]).toBe(origin.positions[0]);
    expect(encoded.mantissas[0]).not.toBe(0);
    expect(encoded.exponents[0]).toBeLessThan(-390);
    expect(reconstructed.minus('1e-120').abs().dividedBy('1e-120').lessThan('2e-14')).toBe(true);
  });

  it('computes a deterministic high-precision reference orbit payload', () => {
    const reference = computeReferenceOrbit({
      center: { x: '-0.2', y: '0.35', z: '0.1' },
      precisionDigits: 120,
      iterations: 12,
      includeExact: true,
    });
    expect(reference.positions).toBeInstanceOf(Float64Array);
    expect(reference.schemaVersion).toBe(2);
    expect(reference.rangeEncoding).toBe('shared-binary-exponent');
    expect(reference.jacobianLayout).toBe('row-major-3x3');
    expect(reference.jacobians.length).toBe(reference.steps * 9);
    expect(reference.positions.length).toBe((reference.steps + 1) * 3);
    expect(reference.positionMantissas.length).toBe(reference.positions.length);
    expect(reference.positionExponents.length).toBe(reference.steps + 1);
    expect(reference.poleRadiusMantissas.length).toBe(reference.steps + 1);
    expect(reference.poleRadiusExponents.length).toBe(reference.steps + 1);
    expect(reference.jacobianMantissas.length).toBe(reference.jacobians.length);
    expect(reference.jacobianExponents.length).toBe(reference.steps);
    expect(reference.hessians.length).toBe(reference.steps * 27);
    expect(reference.hessianMantissas.length).toBe(reference.hessians.length);
    expect(reference.hessianExponents.length).toBe(reference.steps);
    expect(reference.hessianValid.every((value) => value === 1)).toBe(true);
    expect(reference.exactOrbit.length).toBe(reference.positions.length);
    expect(reference.singularSteps).toBe(0);
  });

  it('matches the analytic Jacobian against high-precision finite differences', () => {
    const DecimalType = createDecimalType(140);
    const point = ['0.23', '-0.31', '0.17'].map((value) => new DecimalType(value));
    const evaluation = powerEightWithJacobian(point, DecimalType);
    const step = new DecimalType('1e-50');

    for (let axis = 0; axis < 3; axis += 1) {
      const shifted = point.map((value) => new DecimalType(value));
      shifted[axis] = shifted[axis].plus(step);
      const shiftedValue = powerEightDecimal(shifted, DecimalType);
      for (let row = 0; row < 3; row += 1) {
        const finiteDifference = shiftedValue[row].minus(evaluation.value[row]).dividedBy(step);
        const analytic = evaluation.jacobian[row * 3 + axis];
        const relativeError = finiteDifference.minus(analytic).abs().dividedBy(analytic.abs().plus('1e-120'));
        expect(relativeError.lessThan('1e-40')).toBe(true);
      }
    }
  });

  it('propagates a first-order 3D perturbation through reference Jacobians', () => {
    const reference = computeReferenceOrbit({
      center: { x: '-0.18', y: '0.42', z: '0.11' },
      precisionDigits: 100,
      iterations: 8,
    });
    const perturbation = computeLinearPerturbation(reference, { x: 1e-30, y: -2e-30, z: 0.5e-30 });
    expect(perturbation.deltas.length).toBe((reference.steps + 1) * 3);
    expect(perturbation.relativeDeltas.length).toBe(reference.steps + 1);
    expect(Number.isFinite(perturbation.maxRelativeDelta)).toBe(true);
    expect(perturbation.maxRelativeDelta).toBeGreaterThan(0);
    expect(perturbation.validThroughStep).toBeGreaterThanOrEqual(0);
  });

  it('agrees with a direct high-precision nearby orbit to first order', () => {
    const DecimalType = createDecimalType(120);
    const center = { x: '-0.18', y: '0.42', z: '0.11' };
    const delta = { x: '1e-24', y: '-2e-24', z: '5e-25' };
    const nearbyCenter = {
      x: new DecimalType(center.x).plus(delta.x).toString(),
      y: new DecimalType(center.y).plus(delta.y).toString(),
      z: new DecimalType(center.z).plus(delta.z).toString(),
    };
    const reference = computeReferenceOrbit({
      center,
      precisionDigits: 120,
      iterations: 4,
      includeExact: true,
    });
    const direct = computeReferenceOrbit({
      center: nearbyCenter,
      precisionDigits: 120,
      iterations: 4,
      includeExact: true,
      includeJacobians: false,
    });
    const linear = computeLinearPerturbation(reference, {
      x: Number(delta.x),
      y: Number(delta.y),
      z: Number(delta.z),
    });

    let maximumRelativeError = new DecimalType(0);
    for (let index = 0; index < direct.exactOrbit.length; index += 1) {
      const actualDelta = new DecimalType(direct.exactOrbit[index]).minus(reference.exactOrbit[index]);
      const predictedDelta = new DecimalType(linear.deltas[index].toExponential(17));
      const relativeError = actualDelta.minus(predictedDelta).abs()
        .dividedBy(actualDelta.abs().plus('1e-100'));
      maximumRelativeError = DecimalType.max(maximumRelativeError, relativeError);
    }
    expect(maximumRelativeError.lessThan('2e-14')).toBe(true);
  });

  it('builds the GPU Jacobian in float64 without repeating Decimal dual arithmetic', () => {
    const DecimalType = createDecimalType(120);
    const point = ['0.23', '-0.31', '0.17'].map((value) => new DecimalType(value));
    const decimalEvaluation = powerEightWithJacobian(point, DecimalType);
    const numericEvaluation = powerEightWithJacobianNumber(point);
    for (let index = 0; index < 9; index += 1) {
      const expected = decimalEvaluation.jacobian[index].toNumber();
      expect(numericEvaluation.jacobian[index]).toBeCloseTo(expected, 12);
    }
    for (let index = 0; index < 27; index += 1) {
      const expected = decimalEvaluation.hessian[index].toNumber();
      expect(numericEvaluation.hessian[index]).toBeCloseTo(expected, 10);
    }
    const reference = computeReferenceOrbit({
      center: { x: '0.23', y: '-0.31', z: '0.17' },
      precisionDigits: 120,
      iterations: 1,
      jacobianPrecision: 'float64',
    });
    expect(reference.jacobianPrecision).toBe('float64');
    for (let index = 0; index < 27; index += 1) {
      expect(reference.hessians[index]).toBeCloseTo(decimalEvaluation.hessian[index].toNumber(), 10);
    }
  });

  it('matches the second-order jet against central differences of the Jacobian', () => {
    const point = [0.23, -0.31, 0.17];
    const evaluation = powerEightWithJacobianNumber(point);
    const differenceStep = 1e-5;
    for (let derivativeAxis = 0; derivativeAxis < 3; derivativeAxis += 1) {
      const plus = [...point];
      const minus = [...point];
      plus[derivativeAxis] += differenceStep;
      minus[derivativeAxis] -= differenceStep;
      const plusJacobian = powerEightWithJacobianNumber(plus).jacobian;
      const minusJacobian = powerEightWithJacobianNumber(minus).jacobian;
      for (let output = 0; output < 3; output += 1) {
        for (let gradientAxis = 0; gradientAxis < 3; gradientAxis += 1) {
          const finiteDifference = (
            plusJacobian[output * 3 + gradientAxis]
            - minusJacobian[output * 3 + gradientAxis]
          ) / (2 * differenceStep);
          const analytic = evaluation.hessian[
            output * 9 + gradientAxis * 3 + derivativeAxis
          ];
          expect(analytic).toBeCloseTo(finiteDifference, 6);
        }
      }
    }
  });

  it('uses the Cartesian Hessian jet to reduce nearby-orbit error', () => {
    const center = { x: '-0.18', y: '0.42', z: '0.11' };
    const delta = { x: 7e-4, y: -4e-4, z: 2e-4 };
    const reference = computeReferenceOrbit({
      center,
      precisionDigits: 120,
      iterations: 2,
    });
    const direct = computeReferenceOrbit({
      center: {
        x: String(Number(center.x) + delta.x),
        y: String(Number(center.y) + delta.y),
        z: String(Number(center.z) + delta.z),
      },
      precisionDigits: 120,
      iterations: 2,
      includeJacobians: false,
    });
    const linear = computeLinearPerturbation(reference, delta).deltas;
    const quadratic = computeQuadraticPerturbation(reference, delta).deltas;
    const actual = [0, 1, 2].map((axis) => direct.positions[3 + axis] - reference.positions[3 + axis]);
    const linearError = Math.hypot(...actual.map((component, axis) => component - linear[3 + axis]));
    const quadraticError = Math.hypot(...actual.map((component, axis) => component - quadratic[3 + axis]));

    expect(quadraticError).toBeLessThan(linearError * 0.01);
  });

  it('marks the exact polar axis as singular but keeps a nearby Cartesian jet finite', () => {
    const DecimalType = createDecimalType(120);
    const axis = powerEightWithJacobianNumber([0, 0.7, 0]);
    const nearAxis = powerEightWithJacobianNumber([1e-8, 0.7, -2e-8]);
    expect(axis.singular).toBe(true);
    expect(nearAxis.singular).toBe(false);
    expect(nearAxis.hessian.every(Number.isFinite)).toBe(true);

    const reference = computeReferenceOrbit({
      center: { x: '1e-8', y: '0.7', z: '-2e-8' },
      precisionDigits: DecimalType.precision - 24,
      iterations: 1,
    });
    expect(reference.hessianValid[0]).toBe(1);
  });

  it('preserves a pole chart radius beyond the component range of a shared exponent', () => {
    const reference = computeReferenceOrbit({
      center: { x: '1e-400', y: '0.7', z: '-2e-400' },
      precisionDigits: 500,
      iterations: 1,
      jacobianPrecision: 'adaptive',
    });
    expect(reference.positionMantissas[0]).toBe(0);
    expect(reference.poleRadiusMantissas[0]).not.toBe(0);
    expect(reference.poleRadiusExponents[0]).toBeLessThan(-1300);
    expect(reference.hessianValid[0]).toBe(1);
    expect(reference.hessianMantissas.some((component) => component !== 0)).toBe(true);
  });

  it('keeps sampled Hessians and quadratic remainders inside the pole-aware envelopes', () => {
    const points = [
      [0.23, -0.31, 0.17],
      [0.015, 0.7, -0.02],
      [1e-4, -0.8, -2e-4],
    ];
    const direction = [0.36, -0.48, 0.8];
    for (const point of points) {
      const radius = Math.hypot(...point);
      const poleRadius = Math.hypot(point[0], point[2]);
      const envelope = powerEightJetEnvelopeLog2(Math.log2(radius), Math.log2(poleRadius));
      const evaluation = powerEightWithJacobianNumber(point);
      expect(Math.log2(Math.hypot(...evaluation.hessian))).toBeLessThan(envelope.hessian);

      const deltaMagnitude = poleRadius / 8;
      const delta = direction.map((component) => component * deltaMagnitude);
      const shifted = point.map((component, axis) => component + delta[axis]);
      const actual = powerEightNumber(shifted).map((component, output) => (
        component - powerEightNumber(point)[output]
      ));
      const approximation = [0, 1, 2].map((output) => {
        let value = 0;
        for (let row = 0; row < 3; row += 1) {
          value += evaluation.jacobian[output * 3 + row] * delta[row];
          for (let column = 0; column < 3; column += 1) {
            value += 0.5 * delta[row]
              * evaluation.hessian[output * 9 + row * 3 + column]
              * delta[column];
          }
        }
        return value;
      });
      const remainder = Math.hypot(...actual.map((component, axis) => component - approximation[axis]));
      const remainderBound = (2 ** envelope.thirdOrder) * (deltaMagnitude ** 3) / 6;
      expect(remainder).toBeLessThan(remainderBound);
    }
  });

  it('retains a reference orbit and Jacobian far below binary64 range', () => {
    const precisionDigits = 620;
    const reference = computeReferenceOrbit({
      center: { x: '1e-500', y: '-2e-500', z: '3e-500' },
      precisionDigits,
      iterations: 2,
      jacobianPrecision: 'adaptive',
    });
    const DecimalType = Decimal.clone({ precision: precisionDigits });
    const reconstructedX = new DecimalType(reference.positionMantissas[0].toPrecision(17))
      .times(new DecimalType(2).pow(reference.positionExponents[0]));
    const relativeError = reconstructedX.minus('1e-500').abs().dividedBy('1e-500');

    expect(reference.positions[0]).toBe(0);
    expect(reference.positionMantissas[0]).not.toBe(0);
    expect(reference.positionExponents[0]).toBeLessThan(-1600);
    expect(reference.jacobianMantissas.some((component) => component !== 0)).toBe(true);
    expect(reference.jacobianExponents[0]).toBeLessThan(-10000);
    expect(reference.hessianMantissas.some((component) => component !== 0)).toBe(true);
    expect(reference.hessianExponents[0]).toBeLessThan(-9000);
    expect(reference.hessianValid[0]).toBe(1);
    expect(reference.fullRangeJacobianSteps).toBe(2);
    expect(relativeError.lessThan('2e-14')).toBe(true);
  });

  it('refines a view-ray bracket onto the non-escaping side of the boundary', () => {
    const refinement = refineReferenceCenter({
      center: { x: '1', y: '0.1', z: '0.05' },
      direction: { x: '-1', y: '0', z: '0' },
      scale: '0.2',
      precisionDigits: 100,
      iterations: 24,
      refinementBits: 28,
    });
    expect(refinement.bracketed).toBe(true);
    const reference = computeReferenceOrbit({
      center: refinement.center,
      precisionDigits: 100,
      iterations: 24,
      includeJacobians: false,
    });
    expect(reference.escaped).toBe(false);
    expect(reference.steps).toBe(24);
  });

  it('uses a fast float64 boundary pass while the view scale is still representable', () => {
    const refinement = refineReferenceCenterNumber({
      center: { x: '1', y: '0.1', z: '0.05' },
      direction: { x: '-1', y: '0', z: '0' },
      scale: '0.2',
      iterations: 24,
      refinementBits: 20,
    });
    expect(refinement.bracketed).toBe(true);
    expect(refinement.arithmetic).toBe('float64');
  });
});
