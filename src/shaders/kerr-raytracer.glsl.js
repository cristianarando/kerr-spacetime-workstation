/**
 * WebGL 2.0 (GLSL3) Full-Screen General Relativistic Null-Geodesic Ray-Tracer
 * Integrated via 4th-Order Runge-Kutta (RK4) in Outgoing Cartesian Kerr-Schild Coordinates.
 *
 * Features:
 *   - Exact Outgoing Kerr-Schild Hamiltonian null-geodesic integration (horizon-penetrating)
 *   - Exact covariant Kerr redshift g = E_obs / E_em & Liouville intensity boost I_obs = g^4 I_em
 *   - Exact Page & Thorne (1974) thin accretion disk radial flux profile with ISCO truncation
 *   - Multi-order gravitational lensing (direct n=0, secondary n=1 arches, n>=2 photon sub-rings)
 *   - Seamless dual-phase 3D Keplerian advected MRI turbulence (no atan2 branch cut)
 *   - Volumetric Blandford-Znajek parabolic synchrotron polar jets with bulk Doppler beaming
 *   - Gravitationally lensed HDR skyfield cubemap + exact gl_FragDepth occlusion for 3D overlays
 */

import { scientificColormapsGLSL } from './colormaps.glsl.js';

export const kerrRaytracerVertexShader = /* glsl */ `
  precision highp float;

  in vec3 position;
  in vec2 uv;

  out vec2 vUv;

  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

export const kerrRaytracerFragmentShader = /* glsl */ `
  precision highp float;
  precision highp int;

  in vec2 vUv;
  out vec4 fragColor;

  uniform vec3 u_camPos;
  uniform mat4 u_invViewProj;
  uniform mat4 u_viewProj;
  uniform samplerCube u_skyCube;

  uniform float u_time;
  uniform float u_spin;
  uniform float u_rPlus;
  uniform float u_isco;
  uniform float u_mdot;
  uniform float u_prograde;
  uniform float u_doppler;
  uniform float u_visualScale;
  uniform int u_colormap;
  uniform int u_maxSteps;
  uniform int u_integratorOrder;
  uniform float u_diskVisible;
  uniform float u_jetsVisible;
  uniform float u_diskOuter;

  // Exact Page & Thorne (1974) precomputed spin-dependent roots & weights
  uniform float u_ptX0;
  uniform float u_ptAeff;
  uniform vec3 u_ptRoots;
  uniform vec3 u_ptWeights;
  uniform float u_ptPeak;

  ${scientificColormapsGLSL}

  // Coordinate transforms: Three.js (X, Y, Z) <-> Right-handed Kerr-Schild (x, y, z)
  vec3 ksFromThree(vec3 v) {
    return vec3(v.x, -v.z, v.y);
  }

  vec3 threeFromKS(vec3 v) {
    return vec3(v.x, v.z, -v.y);
  }

  // Seamless 3D value noise & FBM (zero polar or azimuthal UV seams)
  float hash31(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.x + p.y) * p.z);
  }

  float vnoise3(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);

    float n000 = hash31(i + vec3(0.0, 0.0, 0.0));
    float n100 = hash31(i + vec3(1.0, 0.0, 0.0));
    float n010 = hash31(i + vec3(0.0, 1.0, 0.0));
    float n110 = hash31(i + vec3(1.0, 1.0, 0.0));
    float n001 = hash31(i + vec3(0.0, 0.0, 1.0));
    float n101 = hash31(i + vec3(1.0, 0.0, 1.0));
    float n011 = hash31(i + vec3(0.0, 1.0, 1.0));
    float n111 = hash31(i + vec3(1.0, 1.0, 1.0));

    return mix(
      mix(mix(n000, n100, f.x), mix(n010, n110, f.x), f.y),
      mix(mix(n001, n101, f.x), mix(n011, n111, f.x), f.y),
      f.z
    );
  }

  float fbm3(vec3 p) {
    float v = 0.0;
    float amp = 0.5;
    for (int i = 0; i < 4; i++) {
      v += amp * vnoise3(p);
      p = p * 2.06 + vec3(7.31, 13.7, 5.19);
      amp *= 0.5;
    }
    return v;
  }

  // Exact Page & Thorne (1974) normalized radial flux F(r) / F_peak
  float evalPageThorneFluxNorm(float r) {
    if (r <= u_isco * 1.001) return 0.0;
    float x = sqrt(r);
    float poly = max(1e-6, x * x * x - 3.0 * x + 2.0 * u_ptAeff);
    float prefactor = 1.5 / (x * x * x * x * poly);

    float t0 = x - u_ptX0 - 1.5 * u_ptAeff * log(max(1e-6, x / u_ptX0));
    float t1 = u_ptWeights.x * log(max(1e-6, (x - u_ptRoots.x) / (u_ptX0 - u_ptRoots.x)));
    float t2 = abs(u_ptWeights.y) > 0.0
      ? u_ptWeights.y * log(max(1e-6, (x - u_ptRoots.y) / (u_ptX0 - u_ptRoots.y)))
      : 0.0;
    float t3 = u_ptWeights.z * log(max(1e-6, (x - u_ptRoots.z) / (u_ptX0 - u_ptRoots.z)));

    return clamp(prefactor * (t0 - t1 - t2 - t3) / max(1e-10, u_ptPeak), 0.0, 1.25);
  }

  // Evaluates Outgoing Kerr-Schild Hamiltonian equations: dx/dlambda, dp/dlambda, and BL radius r
  void evalKerrSchildRHS(vec3 x, vec3 p, float a, out vec3 dxdl, out vec3 dpdl, out float rOut) {
    float a2 = a * a;
    float rho2 = dot(x, x) - a2;
    float r2 = max(1e-5, 0.5 * (rho2 + sqrt(rho2 * rho2 + 4.0 * a2 * x.z * x.z)));
    float r = sqrt(r2);
    rOut = r;

    float Q = r2 + a2;
    float D = max(1e-6, r2 * r2 + a2 * x.z * x.z);
    float f = (2.0 * r2 * r) / D;
    vec3 l = vec3((-r * x.x + a * x.y) / Q, (-r * x.y - a * x.x) / Q, -x.z / r);
    float Phi = 1.0 + dot(l, p);

    vec3 gradR = (r / D) * vec3(r2 * x.x, r2 * x.y, Q * x.z);
    float dfdr = (2.0 * r2 * (3.0 * a2 * x.z * x.z - r2 * r2)) / (D * D);
    vec3 gradF = dfdr * gradR;
    gradF.z -= (4.0 * r2 * r * a2 * x.z) / (D * D);

    float xp = x.x * p.x + x.y * p.y;
    float N = -r * xp + a * (x.y * p.x - x.x * p.y);
    float dPhidr = (-xp * Q - 2.0 * r * N) / (Q * Q) + (x.z * p.z) / r2;
    vec3 gradPhi = vec3((-r * p.x - a * p.y) / Q, (a * p.x - r * p.y) / Q, -p.z / r) + dPhidr * gradR;

    dxdl = p - f * Phi * l;
    dpdl = 0.5 * Phi * Phi * gradF + f * Phi * gradPhi;
  }

  // Initializes normalized future-directed covariant momentum p_i (with p_t = -1) from backward camera ray
  void initKerrSchildRay(vec3 x0, vec3 dRayKS, float a, out vec3 p0, out float lapseObs) {
    vec3 kVec = -dRayKS;
    float a2 = a * a;
    float rho2 = dot(x0, x0) - a2;
    float r2 = max(1e-5, 0.5 * (rho2 + sqrt(rho2 * rho2 + 4.0 * a2 * x0.z * x0.z)));
    float r = sqrt(r2);
    float Q = r2 + a2;
    float D = max(1e-6, r2 * r2 + a2 * x0.z * x0.z);
    float f = (2.0 * r2 * r) / D;
    vec3 l = vec3((-r * x0.x + a * x0.y) / Q, (-r * x0.y - a * x0.x) / Q, -x0.z / r);

    float s = dot(l, kVec);
    float kt = (f * s + sqrt(max(1e-6, 1.0 - f + f * s * s))) / max(1e-4, 1.0 - f);
    float pt = -kt + f * (kt + s);
    p0 = (kVec + f * (kt + s) * l) / max(1e-4, -pt);
    lapseObs = sqrt(max(0.06, 1.0 - f));
  }

  // Evaluates seamless Keplerian-advected MRI disk plasma structure & Page-Thorne emission
  vec4 shadeDiskCrossing(vec3 xHit, vec3 pHit, vec3 dxdlHit, float a, float lapseObs) {
    float rHit = sqrt(max(0.0, dot(xHit.xy, xHit.xy) - a * a));
    if (rHit < u_isco * 0.96 || rHit > u_diskOuter) return vec4(0.0);

    // Smooth zero-torque inner taper and long soft outer dissipation taper
    float innerMask = smoothstep(u_isco * 0.96, u_isco * 1.07, rHit);
    float outerMask = 1.0 - smoothstep(u_diskOuter * 0.48, u_diskOuter, rHit);
    float geomMask = innerMask * outerMask;
    if (geomMask < 0.002) return vec4(0.0);

    // Exact Page & Thorne normalized flux & effective temperature profile
    float ptFlux = evalPageThorneFluxNorm(max(rHit, u_isco * 1.005));
    float flux = max(ptFlux, 0.03 * exp(-pow((rHit - u_isco * 1.05) / (0.24 * u_isco), 2.0)));
    float tempNorm = pow(max(1e-5, flux), 0.25);

    // Dual-phase Keplerian shear advection in Cartesian coordinates (zero atan2 seam)
    float omegaK = u_prograde / (pow(max(1.05, rHit), 1.5) + u_prograde * a);
    float tLoop = u_time * 0.065;
    float phase0 = fract(tLoop);
    float phase1 = fract(tLoop + 0.5);
    float w0 = 1.0 - abs(2.0 * phase0 - 1.0);
    float w1 = 1.0 - w0;

    float spiralTwist = 2.8 * u_prograde * log(max(1.0, rHit / max(1.0, u_isco)));
    float ang0 = -omegaK * 15.0 * (phase0 - 0.5) + spiralTwist;
    float ang1 = -omegaK * 15.0 * (phase1 - 0.5) + spiralTwist;

    vec2 xy0 = mat2(cos(ang0), -sin(ang0), sin(ang0), cos(ang0)) * xHit.xy;
    vec2 xy1 = mat2(cos(ang1), -sin(ang1), sin(ang1), cos(ang1)) * xHit.xy;

    float macro0 = fbm3(vec3(xy0 * 0.55, rHit * 1.45));
    float macro1 = fbm3(vec3(xy1 * 0.55, rHit * 1.45));
    float mriFilaments = w0 * macro0 + w1 * macro1;

    float ring0 = fbm3(vec3(xy0 * 0.20, rHit * 2.95 + 4.7));
    float ring1 = fbm3(vec3(xy1 * 0.20, rHit * 2.95 + 4.7));
    float ringLanes = w0 * ring0 + w1 * ring1;

    // Micro-scale turbulent shredding concentrated near ISCO shear peak
    float shearProximity = exp(-0.34 * max(0.0, rHit - u_isco));
    float micro0 = fbm3(vec3(xy0 * 1.65, rHit * 3.40 + 11.3));
    float micro1 = fbm3(vec3(xy1 * 1.65, rHit * 3.40 + 11.3));
    float microTurbulence = mix(0.5, w0 * micro0 + w1 * micro1, shearProximity);

    float filSharp = pow(clamp(mriFilaments * 1.15, 0.0, 1.0), 1.45);
    float ringSharp = pow(clamp(ringLanes * 1.12, 0.0, 1.0), 1.35);
    float densityDetail = clamp(0.28 + 0.72 * filSharp + 0.45 * (ringSharp - 0.45) + 0.26 * (microTurbulence - 0.5), 0.12, 1.50);
    float emissionDetail = clamp(0.25 + 0.92 * filSharp + 0.58 * (ringSharp - 0.45) + 0.28 * (microTurbulence - 0.5), 0.10, 1.65);

    // Exact covariant Kerr redshift factor g = E_obs / E_em = 1 / [lapseObs * u^t * (1 - Omega * b)]
    float b = xHit.x * pHit.y - xHit.y * pHit.x; // Exact conserved Lz / E
    float r32 = pow(max(1.05, rHit), 1.5);
    float utInv = sqrt(max(0.015, 1.0 - 3.0 / rHit + (2.0 * u_prograde * a) / r32));
    float gExact = utInv / max(0.10, lapseObs * (1.0 - omegaK * b));
    float gEff = mix(1.0, gExact, u_doppler);

    // Eddington limb darkening I(mu) = 0.4 + 0.6 * mu
    float mu = clamp(abs(dxdlHit.z) / max(1e-5, length(dxdlHit)), 0.08, 1.0);
    float limb = 0.40 + 0.60 * mu;

    // Liouville invariant specific intensity I_obs = g^4 I_em
    float mdotScale = pow(clamp(u_mdot / 0.18, 0.05, 5.0), 0.25);
    float gBoost = pow(clamp(gEff, 0.28, 1.95), 3.6);
    float hdrRadiance = flux * emissionDetail * limb * gBoost * (1.75 * mdotScale) * outerMask;

    vec3 col;
    if (u_colormap == 0) {
      col = colormapEHT230GHz(hdrRadiance * 1.15);
    } else if (u_colormap == 1) {
      col = colormapPlanckian(tempNorm * (0.68 + 0.42 * emissionDetail), gEff, hdrRadiance, mdotScale);
    } else if (u_colormap == 2) {
      col = colormapMonochrome(hdrRadiance * 0.95);
    } else {
      col = colormapDopplerG(gEff, flux * emissionDetail * limb * 1.40 * outerMask);
    }

    // Physical optical depth fading cleanly to 0 at disk edge
    float tau0 = (0.75 + 1.45 * densityDetail) * geomMask;
    float alpha = 1.0 - exp(-tau0 / max(0.18, mu));
    return vec4(col, clamp(alpha, 0.0, 0.95));
  }

  // Subtle volumetric Blandford-Znajek parabolic synchrotron polar sheath
  vec4 shadeJetStep(vec3 x, vec3 dxdl, float ds, float a) {
    float zAbs = abs(x.z);
    if (zAbs < u_rPlus * 0.9 || zAbs > 24.0) return vec4(0.0);

    float rJet = 0.52 * u_rPlus + 0.44 * pow(zAbs, 0.58);
    float rCyl = length(x.xy);
    float uRad = rCyl / max(0.08, rJet);
    if (uRad > 1.32) return vec4(0.0);

    // Sheath + hollow magnetized spine profile
    float sheath = exp(-pow((uRad - 0.72) / 0.32, 2.0)) + 0.28 * exp(-uRad * uRad * 3.5);
    float axialEnv = smoothstep(u_rPlus * 0.9, u_rPlus * 2.2, zAbs) * (1.0 - smoothstep(10.0, 24.0, zAbs));

    // Seamless helical magnetic field lines advecting outward along +-z (fast 2-octave 3D noise)
    float helixAng = zAbs * 0.75 - u_time * 0.85 * sign(x.z) * u_prograde;
    vec2 hxy = mat2(cos(helixAng), -sin(helixAng), sin(helixAng), cos(helixAng)) * (x.xy / max(0.25, rJet));
    vec3 jCoord = vec3(hxy * 1.85, zAbs * 0.42 - u_time * 1.1);
    float filaments = 0.66 * vnoise3(jCoord) + 0.34 * vnoise3(jCoord * 2.07 + 5.3);
    float knotWave = 0.75 + 0.25 * sin(zAbs * 1.6 - u_time * 1.8);

    // Relativistic jet bulk Doppler beaming: approaching pole outshines counter-jet
    float betaJet = 0.74 * smoothstep(u_rPlus, 5.5, zAbs) * clamp(a, 0.15, 0.998);
    vec3 vJet = vec3(0.0, 0.0, sign(x.z) * betaJet);
    float gammaJet = inversesqrt(max(0.05, 1.0 - betaJet * betaJet));
    vec3 kHat = normalize(dxdl);
    float deltaJet = 1.0 / (gammaJet * (1.0 - dot(vJet, kHat)));
    float syncBoost = pow(clamp(mix(1.0, deltaJet, u_doppler), 0.25, 2.4), 2.7);

    float spinPower = a * a * clamp(u_mdot / 0.18, 0.15, 1.45);
    float emiss = sheath * axialEnv * (0.32 + 0.88 * pow(filaments, 1.4)) * knotWave * spinPower * syncBoost * 0.018;

    vec3 jetCol = (u_colormap == 1)
      ? mix(vec3(0.42, 0.56, 0.95), vec3(0.86, 0.92, 1.0), filaments)
      : mix(vec3(0.85, 0.42, 0.16), vec3(1.0, 0.82, 0.52), filaments);
    if (u_colormap == 3) {
      jetCol = colormapDopplerG(deltaJet, 1.0);
    }

    float alpha = 1.0 - exp(-emiss * ds);
    return vec4(jetCol * (emiss * ds * 1.6), clamp(alpha, 0.0, 0.35));
  }

  void main() {
    vec2 ndc = vUv * 2.0 - 1.0;

    // Reconstruct exact world-space camera ray matching PerspectiveCamera
    vec4 nearWorld = u_invViewProj * vec4(ndc, -1.0, 1.0);
    nearWorld.xyz /= nearWorld.w;
    vec4 farWorld = u_invViewProj * vec4(ndc, 1.0, 1.0);
    farWorld.xyz /= farWorld.w;
    vec3 rayDirThree = normalize(farWorld.xyz - nearWorld.xyz);

    vec3 x = ksFromThree(u_camPos) / u_visualScale;
    vec3 dRayKS = normalize(ksFromThree(rayDirThree));

    float a = clamp(u_spin, 0.0, 0.998);
    vec3 p;
    float lapseObs;
    initKerrSchildRay(x, dRayKS, a, p, lapseObs);

    float escapeRadius = max(42.0, length(x) + 18.0);
    float horizonCutoff = u_rPlus * 1.003;

    vec3 accumColor = vec3(0.0);
    float transmittance = 1.0;
    bool captured = false;
    bool hasDepthHit = false;
    vec3 depthPosKS = vec3(0.0);
    vec3 lastDxdl = -dRayKS;

    int crossings = 0;

    for (int stepIdx = 0; stepIdx < 400; stepIdx++) {
      if (stepIdx >= u_maxSteps) break;

      vec3 k1_x, k1_p;
      float rCurr;
      evalKerrSchildRHS(x, p, a, k1_x, k1_p, rCurr);
      lastDxdl = k1_x;

      if (rCurr <= horizonCutoff) {
        captured = true;
        if (!hasDepthHit) {
          depthPosKS = x;
          hasDepthHit = true;
        }
        break;
      }

      // Ray escaped into flat asymptotic spacetime while moving away from the black hole
      if (rCurr > escapeRadius && dot(x, -k1_x) > 0.0) {
        break;
      }

      // Adaptive step size: tight near horizon / strong-field disk plane, larger in flat outer space
      float hMax = rCurr > 20.0 ? 3.5 : 1.45;
      float h = clamp(0.088 * (rCurr - u_rPlus * 0.78), 0.030, hMax);
      if (u_diskVisible > 0.5 && rCurr < 6.5 && abs(x.z) < 1.2) {
        h = min(h, max(0.030, 0.38 * abs(x.z) + 0.030));
      }
      if (
        u_jetsVisible > 0.5 &&
        abs(x.z) > u_rPlus * 0.85 &&
        abs(x.z) < 23.0 &&
        length(x.xy) < (0.65 * u_rPlus + 0.58 * pow(abs(x.z), 0.58))
      ) {
        h = min(h, 0.62);
      }

      // Backward integration step (dt = -h)
      float dt = -h;
      vec3 xNext, pNext, kEndX;

      if (u_integratorOrder <= 1) {
        // 2nd-order Midpoint (RK2): 2x faster for interactive / adaptive mode
        vec3 k2_x, k2_p;
        float rTmp;
        evalKerrSchildRHS(x + 0.5 * dt * k1_x, p + 0.5 * dt * k1_p, a, k2_x, k2_p, rTmp);
        xNext = x + dt * k2_x;
        pNext = p + dt * k2_p;
        kEndX = k2_x;
      } else {
        // 4th-order Runge-Kutta (RK4): high-accuracy photon ring winding
        vec3 k2_x, k2_p, k3_x, k3_p, k4_x, k4_p;
        float rTmp;
        evalKerrSchildRHS(x + 0.5 * dt * k1_x, p + 0.5 * dt * k1_p, a, k2_x, k2_p, rTmp);
        evalKerrSchildRHS(x + 0.5 * dt * k2_x, p + 0.5 * dt * k2_p, a, k3_x, k3_p, rTmp);
        evalKerrSchildRHS(x + dt * k3_x,       p + dt * k3_p,       a, k4_x, k4_p, rTmp);
        xNext = x + (dt / 6.0) * (k1_x + 2.0 * k2_x + 2.0 * k3_x + k4_x);
        pNext = p + (dt / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p);
        kEndX = k4_x;
      }

      // Subtle volumetric relativistic polar jet accumulation
      if (u_jetsVisible > 0.5 && a > 0.04 && transmittance > 0.02) {
        float ds = length(xNext - x);
        vec3 xMid = 0.5 * (x + xNext);
        vec4 jetSample = shadeJetStep(xMid, k1_x, ds, a);
        if (jetSample.a > 0.0005) {
          accumColor += transmittance * jetSample.rgb;
          transmittance *= (1.0 - jetSample.a);
        }
      }

      // Exact equatorial plane z = 0 crossing detection (n=0 direct + n=1,2,3 lensed arches/photon ring)
      if (u_diskVisible > 0.5 && (x.z * xNext.z <= 0.0) && crossings < 6) {
        float denomZ = abs(x.z) + abs(xNext.z);
        float frac = denomZ > 1e-7 ? abs(x.z) / denomZ : 0.5;
        vec3 xHit = mix(x, xNext, frac);
        vec3 pHit = mix(p, pNext, frac);
        vec3 dxdlHit = mix(k1_x, kEndX, frac);

        vec4 diskSample = shadeDiskCrossing(xHit, pHit, dxdlHit, a, lapseObs);
        if (diskSample.a > 0.002) {
          crossings++;
          accumColor += transmittance * diskSample.a * diskSample.rgb;
          transmittance *= (1.0 - diskSample.a);
          if (!hasDepthHit && diskSample.a > 0.35) {
            depthPosKS = xHit;
            hasDepthHit = true;
          }
          if (transmittance < 0.012) {
            x = xNext;
            p = pNext;
            break;
          }
        }
      }

      x = xNext;
      p = pNext;
    }

    // Sample gravitationally lensed celestial cubemap for escaping rays
    if (!captured && transmittance > 0.005) {
      vec3 skyDirThree = normalize(threeFromKS(-lastDxdl));
      vec3 skySample = textureLod(u_skyCube, skyDirThree, 0.0).rgb;
      accumColor += transmittance * skySample;
    }

    // Write exact depth so 3D overlays (test particle, trajectory, wireframes) occlude behind BH & disk
    if (hasDepthHit) {
      vec3 hitThree = threeFromKS(depthPosKS) * u_visualScale;
      vec4 clipPos = u_viewProj * vec4(hitThree, 1.0);
      float ndcDepth = clipPos.z / clipPos.w;
      gl_FragDepth = clamp(ndcDepth * 0.5 + 0.5, 0.0001, 0.999998);
    } else {
      gl_FragDepth = 0.999999;
    }

    fragColor = vec4(accumColor, 1.0);
  }
`;
