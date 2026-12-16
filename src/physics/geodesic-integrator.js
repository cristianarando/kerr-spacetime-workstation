/**
 * Exact 3D Kerr Boyer-Lindquist Hamiltonian Geodesic Integrator (Timelike, g_uv u^u u^v = -1).
 *
 * State vector: y = [r, theta, phi, t, p_r, p_theta]
 * Conserved constants along geodesic: E = -p_t, L = p_phi, Carter Q, and H = -1/2.
 */

import {
  clamp,
  circularOrbitConstants,
  computePhotonAndBoundRadii,
  computeISCO,
  threeFromKS
} from './kerr-metric.js';

/**
 * Exact equatorial Kerr effective potential V_eff(r; a, E, L) including the
 * spin-energy coupling term -a^2(E^2 - 1)/(2r^2).
 */
export function kerrEffectivePotential(r, a, E, Lz, prograde = 1) {
  const sgn = prograde >= 0 ? 1 : -1;
  const L = sgn * Lz;
  const dL = L - a * E;
  const r2 = r * r;
  const r3 = r2 * r;
  return -1.0 / r + (L * L - a * a * (E * E - 1.0)) / (2.0 * r2) - (dL * dL) / r3;
}

/**
 * Solves the exact timelike mass-shell constraint H(r0, theta0, p_r0, p_theta0; E, L) = -1/2
 * for future-directed specific energy E > 0 and returns { E, pr0, ptheta0, carterQ, hamiltonianErr }.
 */
export function solveInitialEnergy({ r0, theta0, L, vr0, vtheta0, a }) {
  const sinTh = Math.max(1e-4, Math.sin(theta0));
  const cosTh = Math.cos(theta0);
  const sin2Th = sinTh * sinTh;
  const cos2Th = cosTh * cosTh;

  const Sigma = r0 * r0 + a * a * cos2Th;
  const Delta = Math.max(1e-4, r0 * r0 - 2.0 * r0 + a * a);

  const pr0 = (Sigma / Delta) * vr0;
  const ptheta0 = Sigma * vtheta0;

  const K = Sigma + Delta * pr0 * pr0 + ptheta0 * ptheta0;
  const r2pA2 = r0 * r0 + a * a;

  const A = r2pA2 * r2pA2 - a * a * Delta * sin2Th;
  const B = -4.0 * a * r0 * L;
  const C = a * a * L * L - (Delta * L * L) / sin2Th - Delta * K;

  const disc = Math.max(0.0, B * B - 4.0 * A * C);
  const E = (-B + Math.sqrt(disc)) / (2.0 * A);

  const carterQ = ptheta0 * ptheta0 + cos2Th * (a * a * (1.0 - E * E) + (L * L) / sin2Th);
  const H = evalHamiltonian(r0, theta0, pr0, ptheta0, a, E, L);

  return {
    E,
    pr0,
    ptheta0,
    carterQ,
    hamiltonianErr: Math.abs(H + 0.5)
  };
}

/**
 * Evaluates Hamiltonian H = (1 / 2*Sigma) * (Delta*p_r^2 + p_theta^2 - P^2/Delta + S^2).
 */
export function evalHamiltonian(r, theta, pr, ptheta, a, E, L) {
  const s = Math.max(1e-5, Math.abs(Math.sin(theta)));
  const c = Math.cos(theta);
  const Sigma = r * r + a * a * c * c;
  const Delta = r * r - 2.0 * r + a * a;
  if (Delta <= 1e-6) return -0.5;

  const P = (r * r + a * a) * E - a * L;
  const S = L / s - a * E * s;
  const F = Delta * pr * pr + ptheta * ptheta - (P * P) / Delta + S * S;
  return F / (2.0 * Sigma);
}

/**
 * Evaluates Carter Constant Q = p_theta^2 + cos^2(theta) * (a^2*(1 - E^2) + L^2/sin^2(theta)).
 */
export function evalCarterConstant(theta, ptheta, a, E, L) {
  const s = Math.max(1e-5, Math.sin(theta));
  const c = Math.cos(theta);
  return ptheta * ptheta + c * c * (a * a * (1.0 - E * E) + (L * L) / (s * s));
}

/**
 * Exact 3D Boyer-Lindquist Hamiltonian equations of motion for state [r, theta, phi, t, pr, ptheta].
 */
export function geodesicRHS(y, a, E, L) {
  const [r, theta, , , pr, ptheta] = y;
  const s = Math.sin(theta);
  const sSafe = Math.abs(s) < 1e-5 ? (s >= 0 ? 1e-5 : -1e-5) : s;
  const c = Math.cos(theta);
  const r2 = r * r;
  const a2 = a * a;

  const Sigma = r2 + a2 * c * c;
  const Delta = Math.max(1e-6, r2 - 2.0 * r + a2);

  const P = (r2 + a2) * E - a * L;
  const S = L / sSafe - a * E * sSafe;

  const F = Delta * pr * pr + ptheta * ptheta - (P * P) / Delta + S * S;
  const H = F / (2.0 * Sigma);

  const dr = (Delta * pr) / Sigma;
  const dtheta = ptheta / Sigma;

  const dFdr =
    2.0 * (r - 1.0) * pr * pr -
    (4.0 * r * E * P * Delta - 2.0 * (r - 1.0) * P * P) / (Delta * Delta);
  const dpr = -dFdr / (2.0 * Sigma) + (2.0 * r * H) / Sigma;

  const dFdtheta = -2.0 * S * c * (L / (sSafe * sSafe) + a * E);
  const dptheta = -dFdtheta / (2.0 * Sigma) - (2.0 * a2 * c * sSafe * H) / Sigma;

  const dphi = (1.0 / Sigma) * ((a * P) / Delta + S / sSafe);
  const dt = (1.0 / Sigma) * (((r2 + a2) * P) / Delta + a * sSafe * S);

  return [dr, dtheta, dphi, dt, dpr, dptheta];
}

/**
 * Converts Boyer-Lindquist (r, theta, phi) to Three.js world coordinates (scaled by visualScale),
 * matching the Kerr-Schild Cartesian mapping x + i*y = sqrt(r^2 + a^2) sin(theta) e^{i*phi}, z = r cos(theta).
 */
export function boyerLindquistToThree(r, theta, phi, a, visualScale = 1.0) {
  const sinTh = Math.sin(theta);
  const cosTh = Math.cos(theta);
  const rHoriz = Math.sqrt(r * r + a * a);
  const xKS = rHoriz * sinTh * Math.cos(phi);
  const yKS = rHoriz * sinTh * Math.sin(phi);
  const zKS = r * cosTh;
  const [X, Y, Z] = threeFromKS(xKS, yKS, zKS);
  return [X * visualScale, Y * visualScale, Z * visualScale];
}

/**
 * Creates a mutable geodesic simulation state and helpers.
 */
export function createGeodesicState() {
  return {
    preset: 'precessed',
    r0: 8.5,
    Lz: 3.65,
    ecc: 0.24,
    inclinationOrbDeg: 0.0,
    vrSign: 1,
    vrScale: 0.28,
    r: 8.5,
    theta: Math.PI / 2,
    phi: 0.0,
    tCoord: 0.0,
    pr: 0.0,
    ptheta: 0.0,
    vr: 0.0,
    vtheta: 0.0,
    E: 0.96,
    L: 3.65,
    carterQ: 0.0,
    hamiltonianErr: 0.0,
    trailPoints: [],
    phaseHistory: [],
    maxTrailLength: 520,
    maxPhaseHistory: 240,
    status: 'BOUND PRECESSED'
  };
}

/**
 * Computes exact initial conditions for canonical relativistic orbital presets.
 */
export function computePresetInitialConditions(presetKey, a, prograde = 1) {
  const sgn = prograde >= 0 ? 1 : -1;
  const rISCO = computeISCO(a, sgn);
  const iscoConst = circularOrbitConstants(rISCO, a, sgn);
  const { rMbPro, rMbRetro } = computePhotonAndBoundRadii(a);

  if (presetKey === 'isco_pro') {
    const rI = computeISCO(a, 1);
    const c = circularOrbitConstants(rI, a, 1);
    return {
      preset: presetKey,
      prograde: 1,
      r0: rI,
      Lz: Math.abs(c.L),
      ecc: 0.0,
      inclinationOrbDeg: 0.0,
      vrSign: 1,
      vrScale: 0.28,
      status: 'PROGRADE ISCO'
    };
  }

  if (presetKey === 'isco_retro') {
    const rI = computeISCO(a, -1);
    const c = circularOrbitConstants(rI, a, -1);
    return {
      preset: presetKey,
      prograde: -1,
      r0: rI,
      Lz: Math.abs(c.L),
      ecc: 0.0,
      inclinationOrbDeg: 0.0,
      vrSign: 1,
      vrScale: 0.28,
      status: 'RETROGRADE ISCO'
    };
  }

  if (presetKey === 'zoom_whirl') {
    // Unstable circular orbit r_ub in (r_mb, r_ISCO) whose homoclinic apoapsis sits near targetApo
    const rMb = sgn > 0 ? rMbPro : rMbRetro;
    const targetApo = clamp(rISCO * 4.5, 10.5, 15.0);
    let lo = rMb + 1e-4 * (rISCO - rMb);
    let hi = rISCO - 0.05 * (rISCO - rMb);
    let rUb = 0.5 * (lo + hi);

    for (let it = 0; it < 32; it++) {
      const mid = 0.5 * (lo + hi);
      const c = circularOrbitConstants(mid, a, sgn);
      const s = solveInitialEnergy({ r0: targetApo, theta0: Math.PI / 2.0, L: c.L, vr0: 0.0, vtheta0: 0.0, a });
      if (s.E < Math.min(0.9995, c.E)) lo = mid;
      else hi = mid;
      rUb = mid;
    }

    const ubConst = circularOrbitConstants(rUb, a, sgn);
    const eTarget = Math.min(0.9995, ubConst.E - 0.00025);
    let rLo = rISCO;
    let rHi = 30.0;
    for (let it = 0; it < 36; it++) {
      const rM = 0.5 * (rLo + rHi);
      const s = solveInitialEnergy({ r0: rM, theta0: Math.PI / 2.0, L: ubConst.L, vr0: 0.0, vtheta0: 0.0, a });
      if (s.E < eTarget) rLo = rM;
      else rHi = rM;
    }
    const rApo = 0.5 * (rLo + rHi);

    return {
      preset: presetKey,
      prograde: sgn,
      r0: rApo,
      Lz: Math.abs(ubConst.L),
      ecc: 0.0,
      inclinationOrbDeg: 0.0,
      vrSign: -1,
      vrScale: 0.28,
      status: 'ZOOM-WHIRL SEPARATRIX'
    };
  }

  if (presetKey === 'lense_thirring') {
    const r0 = Math.max(6.8, rISCO * 2.4);
    const c = circularOrbitConstants(r0, a, sgn);
    const incDeg = 28.0;
    const incRad = (incDeg * Math.PI) / 180.0;
    // Total angular momentum split between L_z = L_tot * cos(inc) and p_theta = L_tot * sin(inc)
    const Lz = Math.abs(c.L) * Math.cos(incRad);
    return {
      preset: presetKey,
      prograde: sgn,
      r0,
      Lz,
      ecc: 0.14,
      inclinationOrbDeg: incDeg,
      vrSign: 1,
      vrScale: 0.22,
      status: '3D LENSE-THIRRING'
    };
  }

  if (presetKey === 'hyperbolic') {
    return {
      preset: presetKey,
      prograde: sgn,
      r0: 17.5,
      Lz: Math.max(2.6, Math.abs(iscoConst.L) * 1.35),
      ecc: 0.78,
      inclinationOrbDeg: 0.0,
      vrSign: -1,
      vrScale: 0.38,
      status: 'UNBOUND HYPERBOLIC'
    };
  }

  if (presetKey === 'plunge') {
    return {
      preset: presetKey,
      prograde: sgn,
      r0: Math.max(5.5, rISCO * 1.8),
      Lz: Math.max(1.25, Math.abs(iscoConst.L) * 0.72),
      ecc: 0.22,
      inclinationOrbDeg: 0.0,
      vrSign: -1,
      vrScale: 0.28,
      status: 'PLUNGE GEODESIC'
    };
  }

  // Default: relativistic apsidal precession (bound eccentric)
  const r0 = Math.max(8.2, rISCO * 2.6);
  const Lz = Math.max(2.8, Math.abs(iscoConst.L) * 1.14 + 0.42);
  return {
    preset: 'precessed',
    prograde: sgn,
    r0,
    Lz,
    ecc: 0.24,
    inclinationOrbDeg: 0.0,
    vrSign: 1,
    vrScale: 0.26,
    status: 'BOUND PRECESSED'
  };
}

/**
 * Resets geodesicState to initial conditions and solves exact mass-shell constraints.
 */
export function resetGeodesicState(geo, spin, prograde = 1) {
  const sgn = prograde >= 0 ? 1 : -1;
  const a = clamp(spin, 0.0, 0.998);
  const rPlus = 1.0 + Math.sqrt(Math.max(0.0, 1.0 - a * a));
  const r0 = Math.max(rPlus * 1.12, geo.r0);

  const theta0 = Math.PI / 2.0;
  const L = sgn * geo.Lz;
  const vr0 = geo.vrSign * geo.ecc * (geo.vrScale ?? 0.28);

  // Convert orbital inclination at equatorial crossing into polar velocity v_theta0 = (Lz * tan(inc)) / r0^2
  const incRad = ((geo.inclinationOrbDeg ?? 0.0) * Math.PI) / 180.0;
  const pthetaTarget = Math.abs(L) * Math.tan(incRad);
  const vtheta0 = pthetaTarget / (r0 * r0);

  const solved = solveInitialEnergy({ r0, theta0, L, vr0, vtheta0, a });

  geo.r = r0;
  geo.theta = theta0;
  geo.phi = 0.0;
  geo.tCoord = 0.0;
  geo.pr = solved.pr0;
  geo.ptheta = solved.ptheta0;
  geo.vr = vr0;
  geo.vtheta = vtheta0;
  geo.E = solved.E;
  geo.L = L;
  geo.carterQ = solved.carterQ;
  geo.hamiltonianErr = solved.hamiltonianErr;
  geo.trailPoints = [];
  geo.phaseHistory = [{ r: r0, vr: vr0 }];

  // Update dynamic status label if unbound vs plunge vs bound
  if (geo.preset === 'custom') {
    geo.status = solved.E >= 1.0 ? 'UNBOUND HYPERBOLIC' : 'BOUND GEODESIC';
  }
}

/**
 * Advances geodesicState by proper time dtau using 4th-order Runge-Kutta (RK4)
 * on the exact 3D Boyer-Lindquist Kerr Hamiltonian.
 * Returns { captured, escaped, dCoordT }.
 */
export function stepGeodesicRK4(geo, dtau, spin, visualScale = 1.0) {
  const a = clamp(spin, 0.0, 0.998);
  const rPlus = 1.0 + Math.sqrt(Math.max(0.0, 1.0 - a * a));

  if (geo.r <= rPlus * 1.035) {
    return { captured: true, escaped: false, dCoordT: 0.0 };
  }

  if (geo.r > 28.0 && geo.vr > 0.0) {
    return { captured: false, escaped: true, dCoordT: 0.0 };
  }

  const y0 = [geo.r, geo.theta, geo.phi, geo.tCoord, geo.pr, geo.ptheta];
  const E = geo.E;
  const L = geo.L;

  const k1 = geodesicRHS(y0, a, E, L);

  const y1 = [
    Math.max(rPlus * 1.005, y0[0] + 0.5 * dtau * k1[0]),
    clamp(y0[1] + 0.5 * dtau * k1[1], 0.05, Math.PI - 0.05),
    y0[2] + 0.5 * dtau * k1[2],
    y0[3] + 0.5 * dtau * k1[3],
    y0[4] + 0.5 * dtau * k1[4],
    y0[5] + 0.5 * dtau * k1[5]
  ];
  const k2 = geodesicRHS(y1, a, E, L);

  const y2 = [
    Math.max(rPlus * 1.005, y0[0] + 0.5 * dtau * k2[0]),
    clamp(y0[1] + 0.5 * dtau * k2[1], 0.05, Math.PI - 0.05),
    y0[2] + 0.5 * dtau * k2[2],
    y0[3] + 0.5 * dtau * k2[3],
    y0[4] + 0.5 * dtau * k2[4],
    y0[5] + 0.5 * dtau * k2[5]
  ];
  const k3 = geodesicRHS(y2, a, E, L);

  const y3 = [
    Math.max(rPlus * 1.005, y0[0] + dtau * k3[0]),
    clamp(y0[1] + dtau * k3[1], 0.05, Math.PI - 0.05),
    y0[2] + dtau * k3[2],
    y0[3] + dtau * k3[3],
    y0[4] + dtau * k3[4],
    y0[5] + dtau * k3[5]
  ];
  const k4 = geodesicRHS(y3, a, E, L);

  const inv6 = dtau / 6.0;
  const rNext = y0[0] + inv6 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]);
  const thNext = clamp(y0[1] + inv6 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]), 0.05, Math.PI - 0.05);
  const phiNext = y0[2] + inv6 * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]);
  const tNext = y0[3] + inv6 * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3]);
  const prNext = y0[4] + inv6 * (k1[4] + 2.0 * k2[4] + 2.0 * k3[4] + k4[4]);
  const pthNext = y0[5] + inv6 * (k1[5] + 2.0 * k2[5] + 2.0 * k3[5] + k4[5]);

  const dCoordT = tNext - geo.tCoord;

  geo.r = rNext;
  geo.theta = thNext;
  geo.phi = phiNext;
  geo.tCoord = tNext;
  geo.pr = prNext;
  geo.ptheta = pthNext;

  const Sigma = rNext * rNext + a * a * Math.cos(thNext) * Math.cos(thNext);
  const Delta = Math.max(1e-6, rNext * rNext - 2.0 * rNext + a * a);
  geo.vr = (Delta * prNext) / Sigma;
  geo.vtheta = pthNext / Sigma;

  const H = evalHamiltonian(rNext, thNext, prNext, pthNext, a, E, L);
  geo.hamiltonianErr = Math.abs(H + 0.5);
  geo.carterQ = evalCarterConstant(thNext, pthNext, a, E, L);

  if (visualScale > 0) {
    const [wx, wy, wz] = boyerLindquistToThree(rNext, thNext, phiNext, a, visualScale);
    geo.trailPoints.push([wx, wy, wz]);
    if (geo.trailPoints.length > geo.maxTrailLength) {
      geo.trailPoints.shift();
    }
  }

  return {
    captured: rNext <= rPlus * 1.035,
    escaped: rNext > 28.0 && geo.vr > 0.0,
    dCoordT
  };
}
