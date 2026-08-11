export const fullscreenVertexShader = /* glsl */ `
  precision highp float;
  out vec2 vUv;

  void main() {
    vUv = position.xy * 0.5 + 0.5;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

export const displayFragmentShader = /* glsl */ `
  precision highp float;
  uniform sampler2D uTexture;
  in vec2 vUv;
  out vec4 outColor;

  vec3 aces(vec3 color) {
    color = max(color, 0.0);
    return clamp((color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14), 0.0, 1.0);
  }

  void main() {
    vec3 linearColor = texture(uTexture, vUv).rgb;
    vec3 displayColor = pow(aces(linearColor), vec3(1.0 / 2.2));
    outColor = vec4(displayColor, 1.0);
  }
`;

export const fractalFragmentShader = /* glsl */ `
  precision highp float;
  precision highp int;

  uniform sampler2D uPrevious;
  uniform sampler2D uReferencePositionsHigh;
  uniform sampler2D uReferencePositionsLow;
  uniform sampler2D uReferencePositionsScaled;
  uniform sampler2D uReferenceRebaseDeltas;
  uniform sampler2D uReferenceOrbitMeta;
  uniform sampler2D uReferenceJacobians;
  uniform sampler2D uReferenceJacobiansScaled;
  uniform sampler2D uReferenceHessians;
  uniform sampler2D uReferenceBlocks;
  uniform vec2 uResolution;
  uniform vec2 uJitter;
  uniform int uSampleIndex;
  uniform int uMaxSteps;
  uniform int uOrbitIterations;
  uniform int uDeepMode;
  uniform int uXray;
  uniform int uHighQuality;
  uniform int uColorAnimation;
  uniform int uPerturbationEnabled;
  uniform int uArbitraryDepth;
  uniform int uDiagnosticMode;
  uniform int uReferenceSteps;
  uniform int uReferenceCount;
  uniform int uReferenceStepsByOrbit[5];
  uniform int uReferenceBlockLevelCounts[5];
  uniform float uTime;
  uniform float uPower;
  uniform float uDistortion;
  uniform float uContrast;
  uniform float uLightAngle;
  uniform float uCameraDistance;
  uniform float uFovTangent;
  uniform float uAspect;
  uniform float uPixelWorld;
  uniform float uDeepScaleMantissa;
  uniform float uDeepScaleExponent;
  uniform float uReferenceScaleRatio;
  uniform vec3 uCameraPositionHigh;
  uniform vec3 uCameraPositionLow;
  uniform vec3 uCameraForward;
  uniform vec3 uCameraRight;
  uniform vec3 uCameraUp;
  uniform vec3 uDeepCameraOrigin;
  uniform vec3 uReferenceCenterHigh;
  uniform vec3 uReferenceCenterLow;
  uniform vec3 uReferenceLocalOffsets[5];
  uniform vec3 uColorA;
  uniform vec3 uColorB;

  out vec4 outColor;

  const int MAX_RAY_STEPS = 512;
  const int MAX_ORBIT_STEPS = 384;
  const int MAX_PERTURB_OPERATIONS = 192;
  const int MAX_BLA_LEVELS = 9;
  const int REFERENCE_BLOCK_TEXELS = 8;
  const int REFERENCE_HESSIAN_ROWS = 6;
  const int MAX_REFERENCE_ORBITS = 5;
  const int MAX_XRAY_STEPS = 160;
  const float BAILOUT = 4.0;

  vec2 complexSquare(vec2 value) {
    return vec2(value.x * value.x - value.y * value.y, 2.0 * value.x * value.y);
  }

  vec3 powerEight(vec3 value, float radius) {
    float safeRadius = max(radius, 1e-18);
    float radial = max(length(value.xz), 1e-18);
    vec2 theta = vec2(value.y / safeRadius, radial / safeRadius);
    vec2 phi = vec2(value.z / radial, value.x / radial);
    theta = complexSquare(complexSquare(complexSquare(theta)));
    phi = complexSquare(complexSquare(complexSquare(phi)));
    float radius2 = radius * radius;
    float radius4 = radius2 * radius2;
    float radius8 = radius4 * radius4;
    return radius8 * vec3(theta.y * phi.y, theta.x, theta.y * phi.x);
  }

  float mapFloat(vec3 point, out float orbitTrap) {
    vec3 c = vec3(point.x * uDistortion, point.y, point.z / uDistortion);
    vec3 z = c;
    float derivative = 1.0;
    float radius = 0.0;
    orbitTrap = 10.0;

    for (int index = 0; index < MAX_ORBIT_STEPS; index++) {
      if (index >= uOrbitIterations) break;
      radius = length(z);
      orbitTrap = min(orbitTrap, abs(length(z.xy) - 0.55) + 0.18 * abs(z.z));
      if (radius > BAILOUT) break;
      radius = max(radius, 1e-18);
      float radiusPowerMinusOne = pow(radius, uPower - 1.0);
      derivative = radiusPowerMinusOne * uPower * derivative + 1.0;

      if (abs(uPower - 8.0) < 0.0005) {
        z = powerEight(z, radius) + c;
      } else {
        float theta = acos(clamp(z.y / radius, -1.0, 1.0)) * uPower;
        float phi = atan(z.x, z.z) * uPower;
        float radiusPower = radiusPowerMinusOne * radius;
        float sineTheta = sin(theta);
        z = radiusPower * vec3(sineTheta * sin(phi), cos(theta), sineTheta * cos(phi)) + c;
      }
    }

    return 0.5 * log(max(radius, 1e-18)) * radius / max(derivative, 1e-18) / max(uDistortion, 1.0 / uDistortion);
  }

  struct DoubleFloat { float high; float low; };
  struct DoubleVector3 { DoubleFloat x; DoubleFloat y; DoubleFloat z; };

  DoubleFloat df(float value) { return DoubleFloat(value, 0.0); }

  DoubleFloat dfNormalize(float high, float low) {
    float sum = high + low;
    return DoubleFloat(sum, low - (sum - high));
  }

  DoubleFloat dfAdd(DoubleFloat a, DoubleFloat b) {
    float sum = a.high + b.high;
    float virtualB = sum - a.high;
    float error = (a.high - (sum - virtualB)) + (b.high - virtualB) + a.low + b.low;
    return dfNormalize(sum, error);
  }

  DoubleFloat dfNegate(DoubleFloat value) { return DoubleFloat(-value.high, -value.low); }
  DoubleFloat dfSubtract(DoubleFloat a, DoubleFloat b) { return dfAdd(a, dfNegate(b)); }

  vec2 splitProductPart(float value) {
    float scaled = value * 4097.0;
    float high = scaled - (scaled - value);
    return vec2(high, value - high);
  }

  DoubleFloat dfMultiply(DoubleFloat a, DoubleFloat b) {
    float product = a.high * b.high;
    vec2 splitA = splitProductPart(a.high);
    vec2 splitB = splitProductPart(b.high);
    float error = ((splitA.x * splitB.x - product) + splitA.x * splitB.y + splitA.y * splitB.x)
      + splitA.y * splitB.y + a.high * b.low + a.low * b.high + a.low * b.low;
    return dfNormalize(product, error);
  }

  DoubleFloat dfScale(DoubleFloat value, float scale) { return dfMultiply(value, df(scale)); }

  DoubleFloat dfDivide(DoubleFloat numerator, DoubleFloat denominator) {
    float first = numerator.high / denominator.high;
    DoubleFloat remainder = dfSubtract(numerator, dfMultiply(denominator, df(first)));
    float second = (remainder.high + remainder.low) / denominator.high;
    return dfAdd(df(first), df(second));
  }

  DoubleFloat dfSqrt(DoubleFloat value) {
    float first = sqrt(max(value.high + value.low, 1e-30));
    DoubleFloat estimate = df(first);
    DoubleFloat error = dfSubtract(value, dfMultiply(estimate, estimate));
    return dfAdd(estimate, dfDivide(error, dfScale(estimate, 2.0)));
  }

  float dfValue(DoubleFloat value) { return value.high + value.low; }
  DoubleFloat dfSquare(DoubleFloat value) { return dfMultiply(value, value); }

  DoubleFloat dfDot(DoubleVector3 value) {
    return dfAdd(dfAdd(dfSquare(value.x), dfSquare(value.y)), dfSquare(value.z));
  }

  DoubleVector3 dfAddVector(DoubleVector3 a, DoubleVector3 b) {
    return DoubleVector3(dfAdd(a.x, b.x), dfAdd(a.y, b.y), dfAdd(a.z, b.z));
  }

  DoubleVector3 dfScaleVector(DoubleVector3 value, DoubleFloat scale) {
    return DoubleVector3(dfMultiply(value.x, scale), dfMultiply(value.y, scale), dfMultiply(value.z, scale));
  }

  DoubleVector3 dfRayPoint(DoubleVector3 origin, vec3 direction, float travel) {
    return DoubleVector3(
      dfAdd(origin.x, df(direction.x * travel)),
      dfAdd(origin.y, df(direction.y * travel)),
      dfAdd(origin.z, df(direction.z * travel))
    );
  }

  DoubleVector3 dfOffset(DoubleVector3 point, vec3 offset) {
    return DoubleVector3(dfAdd(point.x, df(offset.x)), dfAdd(point.y, df(offset.y)), dfAdd(point.z, df(offset.z)));
  }

  DoubleVector3 dfPowerEight(DoubleVector3 value, DoubleFloat radius) {
    DoubleFloat radial = dfSqrt(dfAdd(dfSquare(value.x), dfSquare(value.z)));
    DoubleFloat cosineTheta = dfDivide(value.y, radius);
    DoubleFloat sineTheta = dfDivide(radial, radius);
    DoubleFloat cosinePhi = dfDivide(value.z, radial);
    DoubleFloat sinePhi = dfDivide(value.x, radial);

    for (int squareIndex = 0; squareIndex < 3; squareIndex++) {
      DoubleFloat nextCosineTheta = dfSubtract(dfSquare(cosineTheta), dfSquare(sineTheta));
      sineTheta = dfScale(dfMultiply(cosineTheta, sineTheta), 2.0);
      cosineTheta = nextCosineTheta;
      DoubleFloat nextCosinePhi = dfSubtract(dfSquare(cosinePhi), dfSquare(sinePhi));
      sinePhi = dfScale(dfMultiply(cosinePhi, sinePhi), 2.0);
      cosinePhi = nextCosinePhi;
    }

    DoubleFloat radius2 = dfSquare(radius);
    DoubleFloat radius4 = dfSquare(radius2);
    DoubleFloat radius8 = dfSquare(radius4);
    return DoubleVector3(
      dfMultiply(radius8, dfMultiply(sineTheta, sinePhi)),
      dfMultiply(radius8, cosineTheta),
      dfMultiply(radius8, dfMultiply(sineTheta, cosinePhi))
    );
  }

  float mapDeep(DoubleVector3 point, out float orbitTrap) {
    DoubleVector3 c = DoubleVector3(
      dfScale(point.x, uDistortion),
      point.y,
      dfScale(point.z, 1.0 / uDistortion)
    );
    DoubleVector3 z = c;
    float derivative = 1.0;
    float radiusFloat = 0.0;
    orbitTrap = 10.0;

    for (int index = 0; index < MAX_ORBIT_STEPS; index++) {
      if (index >= uOrbitIterations) break;
      DoubleFloat radius = dfSqrt(dfDot(z));
      radiusFloat = max(dfValue(radius), 1e-18);
      float orbitRadius = length(vec2(dfValue(z.x), dfValue(z.y)));
      orbitTrap = min(orbitTrap, abs(orbitRadius - 0.55) + 0.18 * abs(dfValue(z.z)));
      if (radiusFloat > BAILOUT) break;
      float radius7 = pow(radiusFloat, 7.0);
      derivative = radius7 * 8.0 * derivative + 1.0;
      z = dfAddVector(dfPowerEight(z, radius), c);
    }

    return 0.5 * log(max(radiusFloat, 1e-18)) * radiusFloat / max(derivative, 1e-18) / max(uDistortion, 1.0 / uDistortion);
  }

  DoubleVector3 referencePosition(int referenceIndex, int step) {
    vec3 high = texelFetch(uReferencePositionsHigh, ivec2(step, referenceIndex), 0).xyz;
    vec3 low = texelFetch(uReferencePositionsLow, ivec2(step, referenceIndex), 0).xyz;
    return DoubleVector3(
      DoubleFloat(high.x, low.x),
      DoubleFloat(high.y, low.y),
      DoubleFloat(high.z, low.z)
    );
  }

  vec3 applyReferenceJacobian(int referenceIndex, int step, vec3 delta) {
    int rowOffset = step * 3;
    vec3 row0 = texelFetch(uReferenceJacobians, ivec2(rowOffset, referenceIndex), 0).xyz;
    vec3 row1 = texelFetch(uReferenceJacobians, ivec2(rowOffset + 1, referenceIndex), 0).xyz;
    vec3 row2 = texelFetch(uReferenceJacobians, ivec2(rowOffset + 2, referenceIndex), 0).xyz;
    return vec3(dot(row0, delta), dot(row1, delta), dot(row2, delta));
  }

  vec3 referenceDelta(DoubleVector3 point) {
    DoubleVector3 referenceCenter = DoubleVector3(
      DoubleFloat(uReferenceCenterHigh.x, uReferenceCenterLow.x),
      DoubleFloat(uReferenceCenterHigh.y, uReferenceCenterLow.y),
      DoubleFloat(uReferenceCenterHigh.z, uReferenceCenterLow.z)
    );
    return vec3(
      dfValue(dfSubtract(point.x, referenceCenter.x)),
      dfValue(dfSubtract(point.y, referenceCenter.y)),
      dfValue(dfSubtract(point.z, referenceCenter.z))
    );
  }

  struct ScaledVector3 { vec3 mantissa; float exponent; };
  struct ScaledScalar { float mantissa; float exponent; };

  ScaledVector3 normalizeScaledVector(vec3 mantissa, float exponent) {
    float maximum = max(max(abs(mantissa.x), abs(mantissa.y)), abs(mantissa.z));
    if (maximum == 0.0) return ScaledVector3(vec3(0.0), 0.0);
    float shift = floor(log2(maximum));
    return ScaledVector3(mantissa * exp2(-shift), exponent + shift);
  }

  ScaledVector3 scaledVectorFromLocal(vec3 localPoint) {
    return normalizeScaledVector(localPoint * uDeepScaleMantissa, uDeepScaleExponent);
  }

  ScaledVector3 referencePositionScaled(int referenceIndex, int step) {
    vec4 packed = texelFetch(uReferencePositionsScaled, ivec2(step, referenceIndex), 0);
    return ScaledVector3(packed.xyz, packed.w);
  }

  ScaledVector3 referenceRebaseDelta(int referenceIndex, int step) {
    vec4 packed = texelFetch(uReferenceRebaseDeltas, ivec2(step, referenceIndex), 0);
    return ScaledVector3(packed.xyz, packed.w);
  }

  ScaledVector3 addScaledVectors(ScaledVector3 a, ScaledVector3 b) {
    if (all(equal(a.mantissa, vec3(0.0)))) return b;
    if (all(equal(b.mantissa, vec3(0.0)))) return a;
    float exponent = max(a.exponent, b.exponent);
    float differenceA = a.exponent - exponent;
    float differenceB = b.exponent - exponent;
    float scaleA = differenceA < -120.0 ? 0.0 : exp2(differenceA);
    float scaleB = differenceB < -120.0 ? 0.0 : exp2(differenceB);
    return normalizeScaledVector(a.mantissa * scaleA + b.mantissa * scaleB, exponent);
  }

  ScaledVector3 subtractScaledVectors(ScaledVector3 a, ScaledVector3 b) {
    return addScaledVectors(a, ScaledVector3(-b.mantissa, b.exponent));
  }

  ScaledVector3 applyScaledReferenceJacobian(int referenceIndex, int step, ScaledVector3 delta) {
    int rowOffset = step * 3;
    vec4 row0 = texelFetch(uReferenceJacobiansScaled, ivec2(rowOffset, referenceIndex), 0);
    vec3 row1 = texelFetch(uReferenceJacobiansScaled, ivec2(rowOffset + 1, referenceIndex), 0).xyz;
    vec3 row2 = texelFetch(uReferenceJacobiansScaled, ivec2(rowOffset + 2, referenceIndex), 0).xyz;
    return normalizeScaledVector(vec3(
      dot(row0.xyz, delta.mantissa),
      dot(row1, delta.mantissa),
      dot(row2, delta.mantissa)
    ), delta.exponent + row0.a);
  }

  float applySymmetricQuadratic(vec3 delta, vec4 diagonal, vec4 mixed) {
    return diagonal.x * delta.x * delta.x
      + diagonal.y * delta.y * delta.y
      + diagonal.z * delta.z * delta.z
      + 2.0 * (
        diagonal.w * delta.x * delta.y
        + mixed.x * delta.x * delta.z
        + mixed.y * delta.y * delta.z
      );
  }

  ScaledVector3 applyScaledReferenceQuadratic(
    int referenceIndex,
    int step,
    ScaledVector3 delta,
    out bool jetValid
  ) {
    int rowOffset = referenceIndex * REFERENCE_HESSIAN_ROWS;
    vec4 diagonal0 = texelFetch(uReferenceHessians, ivec2(step, rowOffset), 0);
    vec4 mixed0 = texelFetch(uReferenceHessians, ivec2(step, rowOffset + 1), 0);
    vec4 diagonal1 = texelFetch(uReferenceHessians, ivec2(step, rowOffset + 2), 0);
    vec4 mixed1 = texelFetch(uReferenceHessians, ivec2(step, rowOffset + 3), 0);
    vec4 diagonal2 = texelFetch(uReferenceHessians, ivec2(step, rowOffset + 4), 0);
    vec4 mixed2 = texelFetch(uReferenceHessians, ivec2(step, rowOffset + 5), 0);
    jetValid = mixed0.w > 0.5 && mixed1.w > 0.5 && mixed2.w > 0.5;
    return normalizeScaledVector(vec3(
      applySymmetricQuadratic(delta.mantissa, diagonal0, mixed0),
      applySymmetricQuadratic(delta.mantissa, diagonal1, mixed1),
      applySymmetricQuadratic(delta.mantissa, diagonal2, mixed2)
    ), delta.exponent * 2.0 + mixed0.z - 1.0);
  }

  float scaledVectorLog2Length(ScaledVector3 value) {
    float magnitude = length(value.mantissa);
    return magnitude == 0.0 ? -1e30 : log2(magnitude) + value.exponent;
  }

  vec3 scaledVectorToFloat(ScaledVector3 value) {
    if (value.exponent < -120.0) return vec3(0.0);
    return value.mantissa * exp2(min(value.exponent, 120.0));
  }

  ScaledVector3 powerEightScaled(ScaledVector3 value) {
    float radiusMantissa = length(value.mantissa);
    if (radiusMantissa == 0.0) return ScaledVector3(vec3(0.0), 0.0);
    return normalizeScaledVector(
      powerEight(value.mantissa, radiusMantissa),
      value.exponent * 8.0
    );
  }

  ScaledScalar referenceRadiusScaled(int referenceIndex, int step) {
    vec2 packed = texelFetch(uReferenceOrbitMeta, ivec2(step, referenceIndex), 0).xy;
    return ScaledScalar(packed.x, packed.y);
  }

  float referenceRadiusLog2(int referenceIndex, int step) {
    ScaledScalar radius = referenceRadiusScaled(referenceIndex, step);
    return radius.mantissa == 0.0 ? -1e30 : log2(abs(radius.mantissa)) + radius.exponent;
  }

  float referencePoleRadiusLog2(int referenceIndex, int step) {
    vec2 packed = texelFetch(uReferenceOrbitMeta, ivec2(step, referenceIndex), 0).zw;
    return packed.x == 0.0 ? -1e30 : log2(abs(packed.x)) + packed.y;
  }

  float referenceHessianEnvelopeLog2(int referenceIndex, int step) {
    float radiusLog2 = referenceRadiusLog2(referenceIndex, step);
    float poleRadiusLog2 = referencePoleRadiusLog2(referenceIndex, step);
    return 17.0 + 8.0 * radiusLog2 - 2.0 * poleRadiusLog2;
  }

  float referenceThirdOrderEnvelopeLog2(int referenceIndex, int step) {
    float radiusLog2 = referenceRadiusLog2(referenceIndex, step);
    float poleRadiusLog2 = referencePoleRadiusLog2(referenceIndex, step);
    return 28.0 + 8.0 * radiusLog2 - 3.0 * poleRadiusLog2;
  }

  ScaledVector3 applyScaledMatrixRows(
    int referenceIndex,
    int level,
    int rowOffset,
    ScaledVector3 value
  ) {
    int textureRow = referenceIndex * MAX_BLA_LEVELS + level;
    vec4 packedRow0 = texelFetch(uReferenceBlocks, ivec2(rowOffset, textureRow), 0);
    vec3 row1 = texelFetch(uReferenceBlocks, ivec2(rowOffset + 1, textureRow), 0).xyz;
    vec3 row2 = texelFetch(uReferenceBlocks, ivec2(rowOffset + 2, textureRow), 0).xyz;
    return normalizeScaledVector(vec3(
      dot(packedRow0.xyz, value.mantissa),
      dot(row1, value.mantissa),
      dot(row2, value.mantissa)
    ), value.exponent + packedRow0.a);
  }

  ScaledVector3 applyReferenceBlock(
    int referenceIndex,
    int level,
    int block,
    ScaledVector3 delta,
    ScaledVector3 deltaCenter
  ) {
    int textureOffset = block * REFERENCE_BLOCK_TEXELS;
    ScaledVector3 transformedDelta = applyScaledMatrixRows(
      referenceIndex,
      level,
      textureOffset,
      delta
    );
    ScaledVector3 transformedCenter = applyScaledMatrixRows(
      referenceIndex,
      level,
      textureOffset + 3,
      deltaCenter
    );
    return addScaledVectors(transformedDelta, transformedCenter);
  }

  ScaledScalar normalizeScaledScalar(float mantissa, float exponent) {
    if (mantissa == 0.0) return ScaledScalar(0.0, 0.0);
    float shift = floor(log2(abs(mantissa)));
    return ScaledScalar(mantissa * exp2(-shift), exponent + shift);
  }

  ScaledScalar addScaledScalars(ScaledScalar a, ScaledScalar b) {
    if (a.mantissa == 0.0) return b;
    if (b.mantissa == 0.0) return a;
    float exponent = max(a.exponent, b.exponent);
    float differenceA = a.exponent - exponent;
    float differenceB = b.exponent - exponent;
    float scaleA = differenceA < -120.0 ? 0.0 : exp2(differenceA);
    float scaleB = differenceB < -120.0 ? 0.0 : exp2(differenceB);
    return normalizeScaledScalar(a.mantissa * scaleA + b.mantissa * scaleB, exponent);
  }

  ScaledScalar multiplyScaledScalars(ScaledScalar a, ScaledScalar b) {
    return normalizeScaledScalar(a.mantissa * b.mantissa, a.exponent + b.exponent);
  }

  ScaledScalar applyReferenceDerivativeBlock(
    int referenceIndex,
    int level,
    int block,
    ScaledScalar derivative
  ) {
    int textureOffset = block * REFERENCE_BLOCK_TEXELS;
    int textureRow = referenceIndex * MAX_BLA_LEVELS + level;
    vec4 packed = texelFetch(
      uReferenceBlocks,
      ivec2(textureOffset + 7, textureRow),
      0
    );
    ScaledScalar transform = ScaledScalar(packed.x, packed.y);
    ScaledScalar center = ScaledScalar(packed.z, packed.w);
    return addScaledScalars(multiplyScaledScalars(transform, derivative), center);
  }

  ScaledScalar scaledDerivativeStepFromRadius(ScaledScalar derivative, ScaledScalar radius) {
    if (radius.mantissa == 0.0) return ScaledScalar(1.0, 0.0);
    ScaledScalar multiplier = normalizeScaledScalar(
      8.0 * pow(abs(radius.mantissa), 7.0),
      radius.exponent * 7.0
    );
    return addScaledScalars(
      multiplyScaledScalars(derivative, multiplier),
      ScaledScalar(1.0, 0.0)
    );
  }

  float scaledScalarLog2(ScaledScalar value) {
    return log2(max(abs(value.mantissa), 1e-30)) + value.exponent;
  }

  bool tryReferenceRebase(
    int step,
    vec3 localPoint,
    float actualRadiusLog2,
    bool forced,
    inout int activeReference,
    inout ScaledVector3 delta,
    inout ScaledVector3 deltaCenter
  ) {
    if (uReferenceCount < 2) return false;
    ScaledVector3 activeOrbitDelta = referenceRebaseDelta(activeReference, step);
    float activeDeltaLog2 = scaledVectorLog2Length(delta);
    float activePoleLog2 = referencePoleRadiusLog2(activeReference, step);
    float bestScore = activeDeltaLog2 - activePoleLog2;
    bool activeChartSafe = activeDeltaLog2 < activePoleLog2 - 2.0;
    bool activeGlitchSafe = step == 0
      || actualRadiusLog2 >= referenceRadiusLog2(activeReference, step) - 9.965784;
    if (!activeChartSafe || !activeGlitchSafe) bestScore = 1e30;
    int bestReference = activeReference;
    ScaledVector3 bestDelta = delta;

    for (int index = 0; index < MAX_REFERENCE_ORBITS; index++) {
      if (index >= uReferenceCount) break;
      if (index == activeReference || step > uReferenceStepsByOrbit[index]) continue;
      ScaledVector3 candidateDelta = addScaledVectors(
        delta,
        subtractScaledVectors(activeOrbitDelta, referenceRebaseDelta(index, step))
      );
      float candidateDeltaLog2 = scaledVectorLog2Length(candidateDelta);
      float candidatePoleLog2 = referencePoleRadiusLog2(index, step);
      float candidateRadiusLog2 = referenceRadiusLog2(index, step);
      float candidateActualRadiusLog2 = scaledVectorLog2Length(addScaledVectors(
        referencePositionScaled(index, step),
        candidateDelta
      ));
      bool chartSafe = candidateDeltaLog2 < candidatePoleLog2 - 2.0;
      bool glitchSafe = step == 0
        || candidateActualRadiusLog2 >= candidateRadiusLog2 - 9.965784;
      float score = candidateDeltaLog2 - candidatePoleLog2;
      float requiredGain = forced ? 0.25 : 1.0;
      if (chartSafe && glitchSafe && score < bestScore - requiredGain) {
        bestScore = score;
        bestReference = index;
        bestDelta = candidateDelta;
      }
    }

    if (bestReference == activeReference) return false;
    activeReference = bestReference;
    delta = bestDelta;
    deltaCenter = scaledVectorFromLocal(
      localPoint - uReferenceLocalOffsets[activeReference] * uReferenceScaleRatio
    );
    return true;
  }

  int selectReferenceOrbit(vec3 localPoint, int excludedReferenceA, int excludedReferenceB) {
    int selected = 0;
    float bestDistance = 1e30;
    for (int index = 0; index < MAX_REFERENCE_ORBITS; index++) {
      if (index >= uReferenceCount) break;
      if (index == excludedReferenceA || index == excludedReferenceB) continue;
      vec3 offset = localPoint - uReferenceLocalOffsets[index] * uReferenceScaleRatio;
      float distanceSquared = dot(offset, offset);
      if (distanceSquared < bestDistance) {
        bestDistance = distanceSquared;
        selected = index;
      }
    }
    return selected;
  }

  float mapScaledPerturbedReference(
    vec3 localPoint,
    int referenceIndex,
    out float orbitTrap,
    out bool valid
  ) {
    int activeReference = referenceIndex;
    ScaledVector3 deltaC = scaledVectorFromLocal(
      localPoint - uReferenceLocalOffsets[activeReference] * uReferenceScaleRatio
    );
    ScaledVector3 delta = deltaC;
    ScaledScalar derivative = ScaledScalar(1.0, 0.0);
    float radiusLog2 = -1e30;
    orbitTrap = 10.0;
    int referenceSteps = uReferenceStepsByOrbit[activeReference];
    int referenceBlockLevelCount = uReferenceBlockLevelCounts[activeReference];
    valid = referenceSteps > 0;
    bool nonlinear = false;

    int step = 0;
    for (int operation = 0; operation < MAX_PERTURB_OPERATIONS; operation++) {
      if (step > referenceSteps || step >= uOrbitIterations) break;
      bool skipped = false;
      if (!nonlinear) {
        for (int level = MAX_BLA_LEVELS - 1; level >= 0; level--) {
          if (level >= referenceBlockLevelCount) continue;
          int nominalLength = 1 << (level + 1);
          if (step % nominalLength != 0) continue;
          int block = step / nominalLength;
          int blockCount = (referenceSteps + nominalLength - 1) / nominalLength;
          if (block >= blockCount) continue;
          int textureRow = activeReference * MAX_BLA_LEVELS + level;
          vec4 blockMeta = texelFetch(
            uReferenceBlocks,
            ivec2(block * REFERENCE_BLOCK_TEXELS + 6, textureRow),
            0
          );
          int blockLength = int(blockMeta.x + 0.5);
          float inputBound = scaledVectorLog2Length(delta) + blockMeta.y;
          float centerBound = scaledVectorLog2Length(deltaC) + blockMeta.z;
          float combinedBound = max(inputBound, centerBound) + 1.0;
          bool withinBudget = step + blockLength <= referenceSteps
            && step + blockLength <= uOrbitIterations;
          bool withinCartesianChart = combinedBound < blockMeta.w - 1.0;
          if (!withinBudget || !withinCartesianChart) continue;
          float curvatureTransportLog2 = texelFetch(
            uReferenceBlocks,
            ivec2(block * REFERENCE_BLOCK_TEXELS + 1, textureRow),
            0
          ).w;
          float curvatureErrorLog2 = curvatureTransportLog2
            + log2(max(float(blockLength), 1.0))
            - 1.0
            + 2.0 * combinedBound;
          if (curvatureErrorLog2 < combinedBound - 10.0) {
            delta = applyReferenceBlock(activeReference, level, block, delta, deltaC);
            derivative = applyReferenceDerivativeBlock(
              activeReference,
              level,
              block,
              derivative
            );
            step += blockLength;
            radiusLog2 = scaledVectorLog2Length(addScaledVectors(
              referencePositionScaled(activeReference, step),
              delta
            ));
            skipped = true;
            break;
          }
        }
      }
      if (skipped) continue;
      ScaledVector3 reference = referencePositionScaled(activeReference, step);
      ScaledVector3 z = addScaledVectors(reference, delta);
      vec3 zFloat = scaledVectorToFloat(z);
      radiusLog2 = scaledVectorLog2Length(z);
      orbitTrap = min(orbitTrap, abs(length(zFloat.xy) - 0.55) + 0.18 * abs(zFloat.z));
      float referenceLog2 = scaledVectorLog2Length(reference);
      float deltaLog2 = scaledVectorLog2Length(delta);
      float poleRadiusLog2 = referencePoleRadiusLog2(activeReference, step);
      bool rebasePressure = nonlinear
        || radiusLog2 < referenceLog2 - 8.0
        || deltaLog2 >= poleRadiusLog2 - 3.0;
      if (rebasePressure && tryReferenceRebase(
        step,
        localPoint,
        radiusLog2,
        nonlinear || radiusLog2 < referenceLog2 - 9.965784,
        activeReference,
        delta,
        deltaC
      )) {
        nonlinear = false;
        referenceSteps = uReferenceStepsByOrbit[activeReference];
        referenceBlockLevelCount = uReferenceBlockLevelCounts[activeReference];
        reference = referencePositionScaled(activeReference, step);
        z = addScaledVectors(reference, delta);
        zFloat = scaledVectorToFloat(z);
        radiusLog2 = scaledVectorLog2Length(z);
        referenceLog2 = scaledVectorLog2Length(reference);
        deltaLog2 = scaledVectorLog2Length(delta);
        poleRadiusLog2 = referencePoleRadiusLog2(activeReference, step);
      }
      if (step > 0 && radiusLog2 < referenceLog2 - 9.965784) {
        valid = false;
        break;
      }
      if (radiusLog2 > 2.0 || step >= referenceSteps) break;
      ScaledScalar radius = normalizeScaledScalar(length(z.mantissa), z.exponent);
      derivative = scaledDerivativeStepFromRadius(derivative, radius);

      bool withinCartesianChart = deltaLog2 < poleRadiusLog2 - 1.0;
      ScaledVector3 linearizedDelta = addScaledVectors(
        applyScaledReferenceJacobian(activeReference, step, delta),
        deltaC
      );
      float linearScaleLog2 = scaledVectorLog2Length(linearizedDelta);
      float firstOrderErrorLog2 = referenceHessianEnvelopeLog2(activeReference, step)
        - 1.0
        + 2.0 * deltaLog2;
      bool firstOrderSafe = !nonlinear
        && withinCartesianChart
        && firstOrderErrorLog2 < linearScaleLog2 - 10.0;
      if (firstOrderSafe) {
        delta = linearizedDelta;
      } else if (!nonlinear && deltaLog2 < poleRadiusLog2 - 2.0) {
        bool jetValid;
        ScaledVector3 quadraticDelta = applyScaledReferenceQuadratic(
          activeReference,
          step,
          delta,
          jetValid
        );
        ScaledVector3 secondOrderDelta = addScaledVectors(linearizedDelta, quadraticDelta);
        float thirdOrderErrorLog2 = referenceThirdOrderEnvelopeLog2(activeReference, step)
          - 2.5849625
          + 3.0 * deltaLog2;
        bool secondOrderSafe = !nonlinear
          && jetValid
          && thirdOrderErrorLog2 < scaledVectorLog2Length(secondOrderDelta) - 10.0;
        if (secondOrderSafe) {
          delta = secondOrderDelta;
        } else {
          nonlinear = true;
          ScaledVector3 nonlinearDifference = subtractScaledVectors(
            powerEightScaled(z),
            powerEightScaled(reference)
          );
          delta = addScaledVectors(nonlinearDifference, deltaC);
        }
      } else {
        nonlinear = true;
        ScaledVector3 nonlinearDifference = subtractScaledVectors(
          powerEightScaled(z),
          powerEightScaled(reference)
        );
        delta = addScaledVectors(nonlinearDifference, deltaC);
      }
      step += 1;
    }

    if (step < min(referenceSteps, uOrbitIterations) && radiusLog2 <= 2.0) {
      valid = false;
    }

    float logRadiusNatural = radiusLog2 * 0.6931471805599453;
    if (logRadiusNatural == 0.0) return 0.0;
    float numeratorLog2 = log2(abs(0.5 * logRadiusNatural)) + radiusLog2;
    float worldDistanceLog2 = numeratorLog2 - scaledScalarLog2(derivative);
    float cameraScaleLog2 = log2(uDeepScaleMantissa) + uDeepScaleExponent;
    float localDistanceLog2 = worldDistanceLog2 - cameraScaleLog2;
    if (isnan(localDistanceLog2) || isinf(localDistanceLog2)) {
      valid = false;
      return 1e10;
    }
    if (localDistanceLog2 > 60.0) return 1e18;
    if (localDistanceLog2 < -100.0) return 0.0;
    return exp2(localDistanceLog2) / max(uDistortion, 1.0 / uDistortion);
  }

  float mapScaledPerturbed(vec3 localPoint, out float orbitTrap, out bool valid) {
    int selectedReference = selectReferenceOrbit(localPoint, -1, -1);
    float estimate = mapScaledPerturbedReference(
      localPoint,
      selectedReference,
      orbitTrap,
      valid
    );
    if (!valid && uReferenceCount > 1) {
      int secondReference = selectReferenceOrbit(localPoint, selectedReference, -1);
      float secondTrap;
      bool secondValid;
      float secondEstimate = mapScaledPerturbedReference(
        localPoint,
        secondReference,
        secondTrap,
        secondValid
      );
      if (secondValid) {
        orbitTrap = secondTrap;
        valid = true;
        return secondEstimate;
      }
      if (uReferenceCount > 2) {
        int thirdReference = selectReferenceOrbit(localPoint, selectedReference, secondReference);
        float thirdTrap;
        bool thirdValid;
        float thirdEstimate = mapScaledPerturbedReference(
          localPoint,
          thirdReference,
          thirdTrap,
          thirdValid
        );
        if (thirdValid) {
          orbitTrap = thirdTrap;
          valid = true;
          return thirdEstimate;
        }
      }
    }
    return estimate;
  }

  float mapPerturbed(vec3 deltaC, out float orbitTrap, out bool valid) {
    vec3 delta = deltaC;
    float derivative = 1.0;
    float radius = 1e-18;
    orbitTrap = 10.0;
    valid = true;

    for (int step = 0; step < MAX_ORBIT_STEPS; step++) {
      if (step > uReferenceSteps || step >= uOrbitIterations) break;
      DoubleVector3 reference = referencePosition(0, step);
      DoubleVector3 z = dfAddVector(reference, DoubleVector3(df(delta.x), df(delta.y), df(delta.z)));
      radius = max(dfValue(dfSqrt(dfDot(z))), 1e-18);
      vec3 zFloat = vec3(dfValue(z.x), dfValue(z.y), dfValue(z.z));
      vec3 referenceFloat = vec3(dfValue(reference.x), dfValue(reference.y), dfValue(reference.z));
      orbitTrap = min(orbitTrap, abs(length(zFloat.xy) - 0.55) + 0.18 * abs(zFloat.z));
      float relativeDelta = length(delta) / max(length(referenceFloat), 1e-12);
      if (relativeDelta > 0.0015 || isnan(relativeDelta) || isinf(relativeDelta)) {
        valid = false;
        break;
      }
      if (radius > BAILOUT || step >= uReferenceSteps) break;
      derivative = pow(radius, 7.0) * 8.0 * derivative + 1.0;
      delta = applyReferenceJacobian(0, step, delta) + deltaC;
    }

    float estimate = 0.5 * log(max(radius, 1e-18)) * radius / max(derivative, 1e-18);
    if (isnan(estimate) || isinf(estimate)) valid = false;
    return estimate;
  }

  float mapDeepStable(DoubleVector3 point, out float orbitTrap) {
    if (uPerturbationEnabled == 1 && uReferenceSteps > 0) {
      vec3 deltaC = referenceDelta(point);
      float patchRadius = min(0.001, max(uCameraDistance * 1.25, uPixelWorld * 48.0));
      if (length(deltaC) <= patchRadius) {
        bool valid;
        float estimate = mapPerturbed(deltaC, orbitTrap, valid);
        if (valid) return estimate;
      }
    }
    return mapDeep(point, orbitTrap);
  }

  vec2 sphereBounds(vec3 origin, vec3 direction, float radius) {
    float projection = dot(origin, direction);
    float discriminant = projection * projection - dot(origin, origin) + radius * radius;
    if (discriminant < 0.0) return vec2(-1.0);
    float root = sqrt(discriminant);
    return vec2(max(-projection - root, 0.0), -projection + root);
  }

  vec3 normalFloat(vec3 point, float epsilon) {
    const vec3 k1 = vec3(1.0, -1.0, -1.0);
    const vec3 k2 = vec3(-1.0, -1.0, 1.0);
    const vec3 k3 = vec3(-1.0, 1.0, -1.0);
    const vec3 k4 = vec3(1.0, 1.0, 1.0);
    float trap;
    return normalize(
      k1 * mapFloat(point + k1 * epsilon, trap) +
      k2 * mapFloat(point + k2 * epsilon, trap) +
      k3 * mapFloat(point + k3 * epsilon, trap) +
      k4 * mapFloat(point + k4 * epsilon, trap)
    );
  }

  vec3 normalDeep(DoubleVector3 point, float epsilon) {
    const vec3 k1 = vec3(1.0, -1.0, -1.0);
    const vec3 k2 = vec3(-1.0, -1.0, 1.0);
    const vec3 k3 = vec3(-1.0, 1.0, -1.0);
    const vec3 k4 = vec3(1.0, 1.0, 1.0);
    float trap;
    return normalize(
      k1 * mapDeep(dfOffset(point, k1 * epsilon), trap) +
      k2 * mapDeep(dfOffset(point, k2 * epsilon), trap) +
      k3 * mapDeep(dfOffset(point, k3 * epsilon), trap) +
      k4 * mapDeep(dfOffset(point, k4 * epsilon), trap)
    );
  }

  vec3 normalScaled(vec3 localPoint, float epsilon) {
    const vec3 k1 = vec3(1.0, -1.0, -1.0);
    const vec3 k2 = vec3(-1.0, -1.0, 1.0);
    const vec3 k3 = vec3(-1.0, 1.0, -1.0);
    const vec3 k4 = vec3(1.0, 1.0, 1.0);
    float trap;
    bool valid;
    return normalize(
      k1 * mapScaledPerturbed(localPoint + k1 * epsilon, trap, valid) +
      k2 * mapScaledPerturbed(localPoint + k2 * epsilon, trap, valid) +
      k3 * mapScaledPerturbed(localPoint + k3 * epsilon, trap, valid) +
      k4 * mapScaledPerturbed(localPoint + k4 * epsilon, trap, valid)
    );
  }

  vec3 background(vec3 direction) {
    float horizon = pow(max(0.0, 1.0 - abs(direction.y)), 4.0);
    float glow = pow(max(0.0, dot(direction, normalize(vec3(-0.25, 0.32, -1.0)))), 18.0);
    vec3 base = mix(vec3(0.003, 0.005, 0.014), vec3(0.022, 0.032, 0.075), horizon);
    return base + glow * vec3(0.08, 0.12, 0.2);
  }

  vec3 palette(float orbitTrap) {
    float gradientPosition = smoothstep(0.04, 0.78, orbitTrap * max(uContrast, 0.05));
    vec3 gradient = mix(uColorA, uColorB, gradientPosition);
    if (uColorAnimation == 1) {
      float phase = uTime * 0.1 + orbitTrap * 0.5;
      vec3 rainbow = 0.5 + 0.5 * cos(6.2831853 * (vec3(0.0, 0.33, 0.67) + phase));
      gradient = mix(gradient, rainbow, 0.7);
    }
    return gradient;
  }

  vec3 surfaceColor(vec3 normal, vec3 rayDirection, float orbitTrap, float travel) {
    vec3 lightDirection = normalize(vec3(cos(uLightAngle), 0.55, sin(uLightAngle)));
    float diffuse = max(dot(normal, lightDirection), 0.0);
    float halfLambert = dot(normal, lightDirection) * 0.5 + 0.5;
    float rim = pow(1.0 - max(dot(normal, -rayDirection), 0.0), 3.0);
    vec3 halfDirection = normalize(lightDirection - rayDirection);
    float specular = pow(max(dot(normal, halfDirection), 0.0), 52.0);
    vec3 gradient = palette(orbitTrap);
    vec3 albedo = mix(gradient * 0.34, gradient, halfLambert);
    float distanceFog = 1.0 - exp(-travel * 0.065);
    vec3 lit = albedo * (0.16 + 0.92 * diffuse) + rim * gradient * 0.42 + specular * vec3(1.2);
    return mix(lit, background(rayDirection), distanceFog * 0.24);
  }

  vec3 xrayVolume(vec3 cameraFloat, vec3 rayDirection) {
    float startTravel = 0.0;
    vec2 bounds = sphereBounds(cameraFloat, rayDirection, 1.65);
    if (bounds.x < 0.0) return background(rayDirection) * 0.12;
    startTravel = bounds.x;
    float endTravel = bounds.y;

    int volumeSteps = min(uMaxSteps, MAX_XRAY_STEPS);
    float stepLength = max((endTravel - startTravel) / float(max(volumeSteps, 1)), uPixelWorld * 1.5);
    float travel = startTravel;
    float opacity = 0.0;
    vec3 glow = vec3(0.0);
    for (int step = 0; step < MAX_XRAY_STEPS; step++) {
      if (step >= volumeSteps || travel > endTravel || opacity > 0.985) break;
      float orbitTrap;
      float distanceEstimate = mapFloat(cameraFloat + rayDirection * travel, orbitTrap);
      if (!isnan(distanceEstimate) && !isinf(distanceEstimate)) {
        float densityRadius = max(stepLength * 2.8, uPixelWorld * 3.0);
        float normalizedDistance = abs(distanceEstimate) / densityRadius;
        float surfaceDensity = exp(-normalizedDistance * normalizedDistance * 2.5);
        float coreGlow = exp(-orbitTrap * (4.0 + uContrast * 3.0));
        float absorption = clamp(surfaceDensity * (0.004 + coreGlow * 0.04), 0.0, 0.06);
        vec3 sampleColor = palette(orbitTrap);
        glow += (1.0 - opacity) * sampleColor * absorption * (0.7 + coreGlow * 2.0);
        opacity += (1.0 - opacity) * absorption;
      }
      travel += stepLength;
    }
    return background(rayDirection) * (0.08 + 0.12 * (1.0 - opacity)) + glow;
  }

  void main() {
    vec2 screen = ((gl_FragCoord.xy + uJitter) / uResolution) * 2.0 - 1.0;
    screen.x *= uAspect;
    vec3 rayDirection = normalize(
      uCameraForward + screen.x * uFovTangent * uCameraRight + screen.y * uFovTangent * uCameraUp
    );
    vec3 cameraFloat = uCameraPositionHigh + uCameraPositionLow;
    DoubleVector3 cameraDeep = DoubleVector3(
      DoubleFloat(uCameraPositionHigh.x, uCameraPositionLow.x),
      DoubleFloat(uCameraPositionHigh.y, uCameraPositionLow.y),
      DoubleFloat(uCameraPositionHigh.z, uCameraPositionLow.z)
    );
    vec3 cameraScaled = uDeepCameraOrigin;

    if (uXray == 1 && uArbitraryDepth == 0) {
      vec3 color = xrayVolume(cameraFloat, rayDirection);
      if (uSampleIndex > 0) {
        vec3 previous = texelFetch(uPrevious, ivec2(gl_FragCoord.xy), 0).rgb;
        color = mix(previous, color, 1.0 / float(uSampleIndex + 1));
      }
      outColor = vec4(color, 1.0);
      return;
    }

    float travel = 0.0;
    float travelLimit = max(5.0, uCameraDistance * 5.0);
    if (uDeepMode == 0) {
      vec2 bounds = sphereBounds(cameraFloat, rayDirection, 1.65);
      if (bounds.x >= 0.0) {
        travel = bounds.x;
        travelLimit = bounds.y;
      } else {
        travelLimit = -1.0;
      }
    } else {
      travelLimit = max(uCameraDistance * 14.0, uPixelWorld * 20.0);
    }

    bool hit = false;
    float hitConfidence = 0.0;
    int invalidEvaluations = 0;
    float orbitTrap = 10.0;
    float bestDistance = 1e20;
    float bestTravel = travel;
    float qualityScale = uHighQuality == 1 ? 0.52 : 1.0;
    float hitEpsilon = max(
      uPixelWorld * (uDeepMode == 1 ? 2.2 : 0.38) * qualityScale,
      uDeepMode == 1 ? 1.5e-13 : 8e-8
    );

    for (int step = 0; step < MAX_RAY_STEPS; step++) {
      if (step >= uMaxSteps || travel > travelLimit) break;
      float currentTrap;
      float distanceEstimate;
      if (uDeepMode == 1) {
        if (uArbitraryDepth == 1) {
          bool scaledValid;
          distanceEstimate = mapScaledPerturbed(cameraScaled + rayDirection * travel, currentTrap, scaledValid);
          if (!scaledValid) {
            invalidEvaluations += 1;
            distanceEstimate = 1e10;
          }
        } else {
          distanceEstimate = mapDeepStable(dfRayPoint(cameraDeep, rayDirection, travel), currentTrap);
        }
      } else {
        distanceEstimate = mapFloat(cameraFloat + rayDirection * travel, currentTrap);
      }
      float absoluteDistance = abs(distanceEstimate);
      if (absoluteDistance < bestDistance) {
        bestDistance = absoluteDistance;
        bestTravel = travel;
        orbitTrap = currentTrap;
      }
      if (absoluteDistance < hitEpsilon) {
        hit = true;
        hitConfidence = 1.0;
        break;
      }
      float marchSafety = uDeepMode == 1 ? 0.52 : 0.72;
      travel += max(absoluteDistance * marchSafety, hitEpsilon * 0.38);
    }

    if (!hit && bestDistance < hitEpsilon * 5.0) {
      hit = true;
      travel = bestTravel;
      hitConfidence = 1.0 - smoothstep(hitEpsilon, hitEpsilon * 5.0, bestDistance);
    }

    if (uDiagnosticMode == 1) {
      outColor = vec4(
        invalidEvaluations > 0 ? 1.0 : 0.0,
        hit ? 1.0 : 0.0,
        clamp(float(invalidEvaluations) / 8.0, 0.0, 1.0),
        1.0
      );
      return;
    }

    vec3 color = background(rayDirection);
    if (hit) {
      float normalEpsilon = max(hitEpsilon * 1.8, uPixelWorld * 0.72);
      vec3 normal;
      if (uDeepMode == 1) {
        if (uArbitraryDepth == 1) {
          normal = normalScaled(cameraScaled + rayDirection * travel, normalEpsilon);
        } else {
          DoubleVector3 hitPoint = dfRayPoint(cameraDeep, rayDirection, travel);
          normal = normalDeep(hitPoint, normalEpsilon);
        }
      } else {
        vec3 hitPoint = cameraFloat + rayDirection * travel;
        normal = normalFloat(hitPoint, normalEpsilon);
      }
      vec3 shaded = surfaceColor(normal, rayDirection, orbitTrap, travel);
      color = mix(color, shaded, max(hitConfidence, 0.22));
    } else if (uDeepMode == 1 && bestDistance < uPixelWorld * 12.0) {
      float nearSurface = exp(-bestDistance / max(uPixelWorld * 5.0, 1e-14));
      color += nearSurface * mix(uColorA, uColorB, 0.5) * 0.18;
    }

    if (uSampleIndex > 0) {
      vec3 previous = texelFetch(uPrevious, ivec2(gl_FragCoord.xy), 0).rgb;
      color = mix(previous, color, 1.0 / float(uSampleIndex + 1));
    }
    outColor = vec4(color, 1.0);
  }
`;
