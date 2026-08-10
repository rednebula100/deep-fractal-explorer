import { describe, expect, it } from 'vitest';
import Decimal from 'decimal.js';
import { BinaryScale } from './BinaryScale.js';

describe('BinaryScale', () => {
  it('normalizes ordinary camera distances', () => {
    const scale = BinaryScale.fromNumber(3.4e-7);
    expect(scale.mantissa).toBeGreaterThanOrEqual(1);
    expect(scale.mantissa).toBeLessThan(2);
    expect(scale.toNumber()).toBeCloseTo(3.4e-7, 20);
  });

  it('continues zooming after JavaScript numbers underflow', () => {
    const scale = BinaryScale.fromNumber(1e-3);
    for (let index = 0; index < 500; index += 1) scale.multiply(0.1);
    expect(scale.exponent2).toBeLessThan(-1600);
    expect(scale.toNumber()).toBe(0);
    expect(scale.decimalDigitsBelowOne()).toBeGreaterThanOrEqual(502);
    expect(scale.toDecimalString(560)).toMatch(/e-50[23]/);
  });

  it('round-trips an exponent-separated decimal scale', () => {
    const scale = BinaryScale.fromDecimal('7.25e-420', 480);
    expect(scale.mantissa).toBeGreaterThanOrEqual(1);
    expect(scale.mantissa).toBeLessThan(2);
    expect(scale.format()).toBe('7.25e-420');
    const relativeError = new Decimal(scale.toDecimalString(480)).minus('7.25e-420').abs().dividedBy('7.25e-420');
    expect(relativeError.lessThan('1e-15')).toBe(true);
  });
});
