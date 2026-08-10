import Decimal from 'decimal.js';

const LOG2_10 = Math.log2(10);

function assertFinitePositive(value, name) {
  if (!Number.isFinite(value) || value <= 0) {
    throw new RangeError(`${name} must be a positive finite number.`);
  }
}

function normalize(mantissa, exponent2) {
  assertFinitePositive(mantissa, 'Mantissa');
  if (!Number.isInteger(exponent2)) throw new RangeError('Base-2 exponent must be an integer.');
  const shift = Math.floor(Math.log2(mantissa));
  return { mantissa: mantissa / (2 ** shift), exponent2: exponent2 + shift };
}

/**
 * Positive scale with a hardware-float mantissa and an effectively unbounded
 * base-2 exponent. The mantissa always stays in [1, 2), so zooming never
 * underflows merely because the view scale is below Number.MIN_VALUE.
 */
export class BinaryScale {
  constructor(mantissa = 1, exponent2 = 0) {
    const normalized = normalize(mantissa, exponent2);
    this.mantissa = normalized.mantissa;
    this.exponent2 = normalized.exponent2;
  }

  static fromNumber(value) {
    assertFinitePositive(value, 'Scale');
    const exponent2 = Math.floor(Math.log2(value));
    return new BinaryScale(value / (2 ** exponent2), exponent2);
  }

  static fromDecimal(value, precisionDigits = 80) {
    const DecimalType = Decimal.clone({ precision: precisionDigits, rounding: Decimal.ROUND_HALF_EVEN });
    const decimal = new DecimalType(value);
    if (!decimal.isFinite() || !decimal.isPositive()) {
      throw new RangeError('Scale must be a positive finite decimal value.');
    }

    const decimalExponent = decimal.e;
    const coarseExponent2 = Math.floor(decimalExponent * LOG2_10);
    const coarsePower = new DecimalType(2).pow(coarseExponent2);
    const coarseMantissa = decimal.dividedBy(coarsePower).toNumber();
    return new BinaryScale(coarseMantissa, coarseExponent2);
  }

  clone() {
    return new BinaryScale(this.mantissa, this.exponent2);
  }

  multiply(factor) {
    assertFinitePositive(factor, 'Scale factor');
    const normalized = normalize(this.mantissa * factor, this.exponent2);
    this.mantissa = normalized.mantissa;
    this.exponent2 = normalized.exponent2;
    return this;
  }

  log2() {
    return Math.log2(this.mantissa) + this.exponent2;
  }

  decimalExponent() {
    return Math.floor(this.log2() / LOG2_10);
  }

  decimalDigitsBelowOne() {
    return Math.max(0, Math.floor(-this.log2() / LOG2_10));
  }

  toNumber() {
    return this.mantissa * (2 ** this.exponent2);
  }

  toDecimalString(precisionDigits = 80) {
    if (!Number.isInteger(precisionDigits) || precisionDigits < 16 || precisionDigits > 4000) {
      throw new RangeError('Precision must be an integer between 16 and 4000 digits.');
    }
    const DecimalType = Decimal.clone({
      precision: precisionDigits,
      rounding: Decimal.ROUND_HALF_EVEN,
      toExpNeg: -20,
      toExpPos: 20,
    });
    return new DecimalType(this.mantissa.toPrecision(17))
      .times(new DecimalType(2).pow(this.exponent2))
      .toString();
  }

  format() {
    const exponent10 = this.decimalExponent();
    const log10Mantissa = this.log2() / LOG2_10 - exponent10;
    const mantissa10 = 10 ** log10Mantissa;
    return `${mantissa10.toFixed(2)}e${exponent10 >= 0 ? '+' : ''}${exponent10}`;
  }

  toJSON() {
    return { mantissa: this.mantissa, exponent2: this.exponent2 };
  }
}
