import Decimal from 'decimal.js';
import { describe, expect, it } from 'vitest';
import { BinaryScale } from './BinaryScale.js';
import { computeReferenceOrbit } from './mandelbulbReference.js';
import {
  computeScaledLinearPerturbation,
  scaledVectorLog2Length,
  scaledVectorToDecimalStrings,
} from './scaledPerturbation.js';

describe('exponent-separated Mandelbulb perturbations', () => {
  it('keeps a 500-decimal-place delta alive through the Jacobian recurrence', () => {
    const reference = computeReferenceOrbit({
      center: { x: '-0.18', y: '0.42', z: '0.11' },
      precisionDigits: 620,
      iterations: 8,
    });
    const scale = BinaryScale.fromDecimal('1e-500', 620);
    const result = computeScaledLinearPerturbation(reference, [1, -0.5, 0.25], scale);

    expect(Number('1e-500')).toBe(0);
    expect(result.deltaCenter.mantissa.some((component) => component !== 0)).toBe(true);
    expect(result.deltaCenter.exponent2).toBeLessThan(-1600);
    expect(result.deltas).toHaveLength(reference.steps + 1);
    expect(Number.isFinite(result.maximumLog2)).toBe(true);
  });

  it('matches a high-precision Decimal matrix recurrence without exponent loss', () => {
    const precisionDigits = 620;
    const DecimalType = Decimal.clone({ precision: precisionDigits, rounding: Decimal.ROUND_HALF_EVEN });
    const reference = computeReferenceOrbit({
      center: { x: '-0.18', y: '0.42', z: '0.11' },
      precisionDigits,
      iterations: 5,
    });
    const scale = BinaryScale.fromDecimal('3.5e-500', precisionDigits);
    const local = [0.75, -0.25, 0.5];
    const result = computeScaledLinearPerturbation(reference, local, scale);
    const scaleDecimal = new DecimalType(scale.toDecimalString(precisionDigits));
    const deltaCenter = local.map((component) => scaleDecimal.times(component));
    let expected = deltaCenter.map((component) => new DecimalType(component));

    for (let step = 0; step < reference.steps; step += 1) {
      const next = [];
      for (let row = 0; row < 3; row += 1) {
        let component = new DecimalType(deltaCenter[row]);
        for (let column = 0; column < 3; column += 1) {
          component = component.plus(
            new DecimalType(reference.jacobians[step * 9 + row * 3 + column].toPrecision(17))
              .times(expected[column]),
          );
        }
        next.push(component);
      }
      expected = next;
    }

    const actual = scaledVectorToDecimalStrings(result.deltas.at(-1), precisionDigits)
      .map((component) => new DecimalType(component));
    for (let axis = 0; axis < 3; axis += 1) {
      const relativeError = actual[axis].minus(expected[axis]).abs()
        .dividedBy(expected[axis].abs().plus('1e-1000'));
      expect(relativeError.lessThan('2e-15')).toBe(true);
    }
    expect(scaledVectorLog2Length(result.deltas.at(-1))).toBeLessThan(-1600);
  });
});
