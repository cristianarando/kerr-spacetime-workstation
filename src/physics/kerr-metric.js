/**
 * Exact Kerr Spacetime Metric, Critical Radii, Bardeen Shadow,
 * Page-Thorne (1974) Thin-Disk Flux, and Isometric Equatorial Embedding Solver.
 *
 * Conventions:
 *   Geometrized units G = c = M = 1, metric signature (-, +, +, +).
 *   Spin axis is +z in right-handed Cartesian Kerr-Schild coordinates (x, y, z)
 *   and +Y in Three.js world coordinates (X, Y, Z).
 */

const G_NEWTON_SOLAR_KM = 1.476625038; // G*M_sun / c^2 in km
const HAWKING_SCHW_SOLAR_K = 6.1683e-8; // hbar*c^3 / (8*pi*G*M_sun*k_B) in K

/**
 * Clamp helper safe for Node.js and browser without Three.js dependency.
 */
export function clamp(val, min, max) {
  return Math.min(max, Math.max(min, val));
}

/**
 * Convert Three.js coordinates (X, Y, Z) -> Right-handed Kerr-Schild (x, y, z)
 * where black hole spin axis is +z_KS (+Y_Three).
 */
export function ksFromThree(X, Y, Z) {
  return [X, -Z, Y];
}

/**
 * Convert Kerr-Schild coordinates (x, y, z) -> Three.js (X, Y, Z).
 */
export function threeFromKS(x, y, z) {
  return [x, z, -y];
}

/**
 * Exact circular equatorial orbit specific energy E and azimuthal angular momentum Lz
 * in Kerr spacetime (Bardeen, Press, Teukolsky 1972).
 *
 * @param {number} r - Boyer-Lindquist radius in M
 * @param {number} a - Dimensionless spin a* in [0, 0.998]
 * @param {number} sgn - +1 for prograde, -1 for retrograde
 */
export function circularOrbitConstants(r, a, sgn = 1) {
  const sqrtR = Math.sqrt(Math.max(1e-8, r));
  const r32 = r * sqrtR;
  const radicand = r32 - 3.0 * sqrtR + 2.0 * sgn * a;
  const valid = radicand > 1e-8;
  const denom = Math.pow(Math.max(1e-8, r), 0.75) * Math.sqrt(Math.max(1e-8, radicand));

  const E = (r32 - 2.0 * sqrtR + sgn * a) / denom;
  const L = (sgn * (r * r - 2.0 * sgn * a * sqrtR + a * a)) / denom;
  const omega = sgn / (r32 + sgn * a);

  return { E, L, omega, valid };
}

/**
 * Exact marginally bound circular equatorial orbit radius r_mb (E = 1)
 * and photon circular orbit radius r_ph.
 */
export function computePhotonAndBoundRadii(a) {
  const clampedA = clamp(a, 0.0, 0.9999);
  const rPhPro = 2.0 * (1.0 + Math.cos((2.0 / 3.0) * Math.acos(-clampedA)));
  const rPhRetro = 2.0 * (1.0 + Math.cos((2.0 / 3.0) * Math.acos(clampedA)));
  const rMbPro = 2.0 - clampedA + 2.0 * Math.sqrt(Math.max(0.0, 1.0 - clampedA));
  const rMbRetro = 2.0 + clampedA + 2.0 * Math.sqrt(Math.max(0.0, 1.0 + clampedA));
  return { rPhPro, rPhRetro, rMbPro, rMbRetro };
}

/**
 * Exact Bardeen-Press-Teukolsky (1972) ISCO radius.
 */
export function computeISCO(a, sgn = 1) {
  const clampedA = clamp(a, 0.0, 0.9999);
  const oneMinusA2Cbrt = Math.cbrt(Math.max(0.0, 1.0 - clampedA * clampedA));
  const z1 = 1.0 + oneMinusA2Cbrt * (Math.cbrt(1.0 + clampedA) + Math.cbrt(1.0 - clampedA));
  const z2 = Math.sqrt(3.0 * clampedA * clampedA + z1 * z1);
  return 3.0 + z2 - sgn * Math.sqrt(Math.max(0.0, (3.0 - z1) * (3.0 + z1 + 2.0 * z2)));
}

/**
 * Exact Page & Thorne (1974) relativistic thin accretion disk flux coefficients.
 * Evaluates normalized f(r) / F_peak for r >= r_ISCO.
 *
 * Ref: Page & Thorne (1974), ApJ 191, 499, Eq. (15n).
 */
export function computePageThorneCoeffs(a, sgn = 1, rISCO = null) {
  const rIscoVal = rISCO ?? computeISCO(a, sgn);
  const aEff = sgn * clamp(a, 0.0, 0.998);
  const x0 = Math.sqrt(rIscoVal);

  // Solve x^3 - 3x + 2*aEff = 0 via Vieta trigonometric method
  const psi = Math.acos(clamp(aEff, -1.0, 1.0)) / 3.0;
  const x1 = 2.0 * Math.cos(psi - Math.PI / 3.0);
  const x2 = 2.0 * Math.cos(psi + Math.PI / 3.0);
  const x3 = -2.0 * Math.cos(psi);

  const c1 = (3.0 * (x1 - aEff) * (x1 - aEff)) / (x1 * (x1 - x2) * (x1 - x3));
  const c2 = Math.abs(x2) < 1e-6
    ? 0.0
    : (3.0 * (x2 - aEff) * (x2 - aEff)) / (x2 * (x2 - x1) * (x2 - x3));
  const c3 = (3.0 * (x3 - aEff) * (x3 - aEff)) / (x3 * (x3 - x1) * (x3 - x2));

  const coeffs = {
    aEff,
    rISCO: rIscoVal,
    x0,
    x1,
    x2,
    x3,
    c1,
    c2,
    c3,
    fPeak: 1.0,
    rPeak: rIscoVal * 1.5
  };

  // Sample to determine exact peak flux and peak radius for clean normalization
  let maxFlux = 0.0;
  let peakR = rIscoVal * 1.5;
  const steps = 400;
  const rEnd = rIscoVal * 6.0;
  for (let i = 1; i <= steps; i++) {
    const t = i / steps;
    const rSample = rIscoVal + t * t * (rEnd - rIscoVal);
    const val = evalPageThorneFluxRaw(rSample, coeffs);
    if (val > maxFlux) {
      maxFlux = val;
      peakR = rSample;
    }
  }

  coeffs.fPeak = Math.max(1e-12, maxFlux);
  coeffs.rPeak = peakR;
  return coeffs;
}

/**
 * Evaluates raw Page & Thorne (1974) flux factor F(r) ~ (1/r) * f(r) in geometric units.
 */
export function evalPageThorneFluxRaw(r, coeffs) {
  if (r <= coeffs.rISCO) return 0.0;
  const x = Math.sqrt(r);
  const { aEff, x0, x1, x2, x3, c1, c2, c3 } = coeffs;

  const poly = x * x * x - 3.0 * x + 2.0 * aEff;
  const prefactor = 1.5 / (x * x * x * x * Math.max(1e-9, poly));

  const term0 = x - x0 - 1.5 * aEff * Math.log(x / x0);
  const term1 = c1 * Math.log(Math.max(1e-9, (x - x1) / (x0 - x1)));
  const term2 = Math.abs(c2) > 0.0 ? c2 * Math.log(Math.max(1e-9, (x - x2) / (x0 - x2))) : 0.0;
  const term3 = c3 * Math.log(Math.max(1e-9, (x - x3) / (x0 - x3)));

  return Math.max(0.0, prefactor * (term0 - term1 - term2 - term3));
}

/**
 * Exact Bardeen (1973) analytical black hole shadow critical curve
 * on the celestial impact plane (alpha, beta) for an asymptotic observer at inclination theta0.
 */
export function computeBardeenShadow(a, inclinationRad, sgn = 1) {
  const clampedA = clamp(a, 0.0, 0.999);
  const sinInc = Math.max(0.02, Math.abs(Math.sin(inclinationRad)));
  const cosInc = Math.cos(inclinationRad);
  const cotInc = cosInc / sinInc;

  if (clampedA < 1e-4) {
    const rCrit = 3.0 * Math.sqrt(3.0);
    return {
      alphaMin: -rCrit,
      alphaMax: rCrit,
      betaMax: rCrit,
      width: 2.0 * rCrit,
      height: 2.0 * rCrit,
      meanRadius: rCrit,
      centroidShift: 0.0,
      asymmetryD: 0.0
    };
  }

  const { rPhPro, rPhRetro } = computePhotonAndBoundRadii(clampedA);
  const a2 = clampedA * clampedA;

  const evalShadowPoint = (rp) => {
    const denom = clampedA * (rp - 1.0);
    if (Math.abs(denom) < 1e-12) return null;
    const rp2 = rp * rp;
    const xi = -(rp2 * (rp - 3.0) + a2 * (rp + 1.0)) / denom;
    const eta = (rp2 * rp * (4.0 * a2 - rp * (rp - 3.0) * (rp - 3.0))) / (denom * denom);
    const beta2 = eta + a2 * cosInc * cosInc - xi * xi * cotInc * cotInc;
    return { rp, xi, beta2 };
  };

  const samples = 256;
  let alphaMin = Infinity;
  let alphaMax = -Infinity;
  let betaMax = 0.0;

  const recordPoint = (pt) => {
    if (!pt || pt.beta2 < -1e-9) return;
    const alpha = -sgn * (pt.xi / sinInc);
    const beta = Math.sqrt(Math.max(0.0, pt.beta2));
    if (alpha < alphaMin) alphaMin = alpha;
    if (alpha > alphaMax) alphaMax = alpha;
    if (beta > betaMax) betaMax = beta;
  };

  const bisectZero = (rpIn, rpOut) => {
    let lo = rpIn;
    let hi = rpOut;
    for (let k = 0; k < 24; k++) {
      const mid = 0.5 * (lo + hi);
      const pMid = evalShadowPoint(mid);
      if (pMid && pMid.beta2 >= 0.0) lo = mid;
      else hi = mid;
    }
    const pEdge = evalShadowPoint(lo);
    if (pEdge) {
      pEdge.beta2 = Math.max(0.0, pEdge.beta2);
      recordPoint(pEdge);
    }
  };

  let prevPt = null;
  for (let i = 0; i <= samples; i++) {
    const rp = rPhPro + (i / samples) * (rPhRetro - rPhPro);
    const pt = evalShadowPoint(rp);
    if (!pt) continue;

    if (pt.beta2 >= -1e-9) {
      if (prevPt && prevPt.beta2 < -1e-9) bisectZero(rp, prevPt.rp);
      recordPoint(pt);
    } else if (prevPt && prevPt.beta2 >= -1e-9) {
      bisectZero(prevPt.rp, rp);
    }
    prevPt = pt;
  }

  if (!Number.isFinite(alphaMin) || !Number.isFinite(alphaMax)) {
    const rCrit = 3.0 * Math.sqrt(3.0);
    return {
      alphaMin: -rCrit,
      alphaMax: rCrit,
      betaMax: rCrit,
      width: 2.0 * rCrit,
      height: 2.0 * rCrit,
      meanRadius: rCrit,
      centroidShift: 0.0,
      asymmetryD: 0.0
    };
  }

  const width = alphaMax - alphaMin;
  const height = 2.0 * betaMax;
  const meanRadius = 0.25 * (width + height);
  const centroidShift = 0.5 * (alphaMin + alphaMax);
  const asymmetryD = Math.abs(centroidShift) / Math.max(1e-6, meanRadius);

  return {
    alphaMin,
    alphaMax,
    betaMax,
    width,
    height,
    meanRadius,
    centroidShift,
    asymmetryD
  };
}

/**
 * Evaluates exact covariant Boyer-Lindquist metric tensor g_uv(r, theta)
 * in geometrized units G = c = M = 1, signature (-, +, +, +).
 */
export function evaluateCovariantMetricTensor(r, theta, a) {
  const cosTh = Math.cos(theta);
  const sinTh = Math.sin(theta);
  const sin2Th = sinTh * sinTh;
  const r2 = r * r;
  const a2 = a * a;

  const Sigma = r2 + a2 * cosTh * cosTh;
  const rawDelta = r2 - 2.0 * r + a2;
  const Delta = Math.abs(rawDelta) < 1e-6 ? (rawDelta >= 0 ? 1e-6 : -1e-6) : rawDelta;

  const g_tt = -(1.0 - (2.0 * r) / Sigma);
  const g_tphi = -(2.0 * a * r * sin2Th) / Sigma;
  const g_rr = Sigma / Delta;
  const g_thth = Sigma;
  const g_phiphi = (r2 + a2 + (2.0 * a2 * r * sin2Th) / Sigma) * sin2Th;

  return { g_tt, g_tphi, g_rr, g_thth, g_phiphi, Sigma, Delta: rawDelta };
}

/**
 * Evaluates exact Kretschmann curvature scalar K = R_{abcd} R^{abcd} in units of M^-4.
 */
export function evaluateKretschmannScalar(r, theta, a) {
  const c = a * Math.cos(theta);
  const r2 = r * r;
  const c2 = c * c;
  const Sigma = r2 + c2;
  const poly = r2 * r2 * r2 - 15.0 * r2 * r2 * c2 + 15.0 * r2 * c2 * c2 - c2 * c2 * c2;
  return (48.0 * poly) / Math.pow(Math.max(1e-8, Sigma), 6);
}

/**
 * Computes exact Kerr equatorial isometric Flamm embedding profile (Rc(r), z(r))
 * by integrating (dz/dr)^2 = g_rr(r, pi/2) - (dRc/dr)^2 from r_+ + eps outward.
 */
export function computeFlammEmbeddingProfile(a, rPlus, rMax = 20.0, radialSteps = 96) {
  const clampedA = clamp(a, 0.0, 0.998);
  const a2 = clampedA * clampedA;
  const rStart = rPlus + 0.004;

  const evalRcAndSlope = (r) => {
    const rc = Math.sqrt(r * r + a2 + (2.0 * a2) / r);
    const dRcDr = (r - a2 / (r * r)) / rc;
    const gRR = (r * r) / Math.max(1e-6, r * r - 2.0 * r + a2);
    const dzdrSq = Math.max(0.0, gRR - dRcDr * dRcDr);
    return { rc, dzdr: Math.sqrt(dzdrSq) };
  };

  const radii = [];
  const rcArr = [];
  const zArr = [];

  // Cluster samples tightly near the horizon throat r_+ using quadratic spacing
  let zAccum = 0.0;
  for (let i = 0; i <= radialSteps; i++) {
    const u = i / radialSteps;
    const rCurr = rStart + (rMax - rStart) * (u * u);
    const { rc } = evalRcAndSlope(rCurr);
    radii.push(rCurr);
    rcArr.push(rc);

    if (i === 0) {
      zArr.push(0.0);
    } else {
      const rPrev = radii[i - 1];
      const dr = rCurr - rPrev;
      const rMid = 0.5 * (rPrev + rCurr);
      const { dzdr } = evalRcAndSlope(rMid);
      zAccum += dzdr * dr;
      zArr.push(zAccum);
    }
  }

  // Shift so outer sheet asymptotes near z = 0 and horizon throat plunges downward
  const zOuter = zArr[zArr.length - 1];
  const points = [];
  for (let i = 0; i <= radialSteps; i++) {
    points.push({
      r: radii[i],
      rc: rcArr[i],
      z: zArr[i] - zOuter
    });
  }
  return points;
}

/**
 * Computes full analytical Kerr metric invariants and thermodynamic diagnostics.
 */
export function computeKerrInvariants(state) {
  const a = clamp(state.spin, 0.0, 0.998);
  const sgn = state.prograde >= 0 ? 1 : -1;
  const incDeg = clamp(state.inclinationDeg ?? 78.0, 1.0, 89.5);
  const incRad = (incDeg * Math.PI) / 180.0;
  const mdot = clamp(state.mdot ?? 0.18, 0.005, 2.0);
  const mSolar = Math.pow(10, state.logMassSolar ?? 9.813);

  const rootTerm = Math.sqrt(Math.max(0.0, 1.0 - a * a));
  const rPlus = 1.0 + rootTerm;
  const rMinus = 1.0 - rootTerm;
  const rErgoEq = 2.0;

  const { rPhPro, rPhRetro, rMbPro, rMbRetro } = computePhotonAndBoundRadii(a);
  const rISCO = computeISCO(a, sgn);
  const iscoConst = circularOrbitConstants(rISCO, a, sgn);
  const etaEff = Math.max(0.03, 1.0 - iscoConst.E);

  const omegaH = a / (2.0 * rPlus);
  const kappa = (rPlus - rMinus) / (4.0 * rPlus);
  const horizonArea = 8.0 * Math.PI * rPlus;

  // Corrected Hawking Temperature: kappa_Schw = 0.25 => 4 * kappa = 1.0 for Schwarzschild
  const hawkingTempK = (HAWKING_SCHW_SOLAR_K / mSolar) * (4.0 * kappa);
  const rgKm = mSolar * G_NEWTON_SOLAR_KM;

  // Blandford-Znajek power scaling P_BZ ~ (M/10^9) * mdot * (2 * r_+ * Omega_H)^2
  const spinFactorBZ = 4.0 * rPlus * rPlus * omegaH * omegaH;
  const pBZErgS = 1.25e45 * (mSolar / 1e9) * mdot * spinFactorBZ;

  const shadow = computeBardeenShadow(a, incRad, sgn);
  const pageThorne = computePageThorneCoeffs(a, sgn, rISCO);
  const kretschmannHorizon = evaluateKretschmannScalar(rPlus, Math.PI / 2.0, a);

  return {
    a,
    sgn,
    mSolar,
    rgKm,
    rPlus,
    rMinus,
    rErgoEq,
    rPhPro,
    rPhRetro,
    rMbPro,
    rMbRetro,
    rISCO,
    eISCO: iscoConst.E,
    lISCO: iscoConst.L,
    etaEff,
    omegaH,
    kappa,
    horizonArea,
    hawkingTempK,
    pBZErgS,
    shadow,
    bCrit: shadow.meanRadius,
    pageThorne,
    kretschmannHorizon
  };
}
