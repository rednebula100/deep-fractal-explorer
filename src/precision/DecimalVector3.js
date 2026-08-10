import Decimal from 'decimal.js';

function assertPrecision(precisionDigits) {
  if (!Number.isInteger(precisionDigits) || precisionDigits < 32 || precisionDigits > 2000) {
    throw new RangeError('Precision must be an integer between 32 and 2000 digits.');
  }
}

function numberToExactInput(value) {
  if (!Number.isFinite(value)) throw new TypeError('Coordinate components must be finite.');
  return value.toPrecision(17);
}

export class DecimalVector3 {
  constructor(x, y, z, precisionDigits = 160) {
    assertPrecision(precisionDigits);
    this.precisionDigits = precisionDigits;
    this.Decimal = Decimal.clone({
      precision: precisionDigits,
      rounding: Decimal.ROUND_HALF_EVEN,
      toExpNeg: -20,
      toExpPos: 20,
    });
    this.x = new this.Decimal(x);
    this.y = new this.Decimal(y);
    this.z = new this.Decimal(z);
    if (![this.x, this.y, this.z].every((component) => component.isFinite())) {
      throw new TypeError('Coordinate components must be finite decimal values.');
    }
  }

  static fromNumbers(x, y, z, precisionDigits = 160) {
    return new DecimalVector3(
      numberToExactInput(x),
      numberToExactInput(y),
      numberToExactInput(z),
      precisionDigits,
    );
  }

  addOffset(offset) {
    return new DecimalVector3(
      this.x.plus(offset.x),
      this.y.plus(offset.y),
      this.z.plus(offset.z),
      this.precisionDigits,
    );
  }

  addScaled(direction, distance) {
    const scale = new this.Decimal(distance);
    return new DecimalVector3(
      this.x.plus(scale.times(numberToExactInput(direction.x))),
      this.y.plus(scale.times(numberToExactInput(direction.y))),
      this.z.plus(scale.times(numberToExactInput(direction.z))),
      this.precisionDigits,
    );
  }

  subtract(other) {
    return {
      x: this.x.minus(other.x).toString(),
      y: this.y.minus(other.y).toString(),
      z: this.z.minus(other.z).toString(),
    };
  }

  toStrings() {
    return { x: this.x.toString(), y: this.y.toString(), z: this.z.toString() };
  }

  toNumbers() {
    return { x: this.x.toNumber(), y: this.y.toNumber(), z: this.z.toNumber() };
  }
}

export function validatePrecisionDigits(value) {
  assertPrecision(value);
  return value;
}
