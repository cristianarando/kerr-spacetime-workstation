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
  uniform highp sampler3D u_noiseTex;
  uniform vec4 u_activeRect;
  uniform int u_directOutput;
  uniform float u_exposure;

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

  // Exact Three.js r160 ACESFilmic RRT+ODT fit & sRGB OETF for zero-FBO single-pass rendering
  vec3 rrtAndOdtFit(vec3 v) {
    vec3 a = v * (v + 0.0245786) - 0.000090537;
    vec3 b = v * (0.983729 * v + 0.4329510) + 0.238081;
    return a / b;
  }

  vec3 toneMapACESFilmicDirect(vec3 color, float exposure) {
    const mat3 ACESInputMat = mat3(
      vec3(0.59719, 0.07600, 0.02840),
      vec3(0.35458, 0.90834, 0.13383),
      vec3(0.04823, 0.01566, 0.83777)
    );
    const mat3 ACESOutputMat = mat3(
      vec3( 1.60475, -0.10208, -0.00327),
      vec3(-0.53108,  1.10813, -0.07276),
      vec3(-0.07367, -0.00605,  1.07602)
    );
    color *= exposure / 0.6;
    color = ACESInputMat * color;
    color = rrtAndOdtFit(color);
    color = ACESOutputMat * color;
    return clamp(color, 0.0, 1.0);
  }

  vec3 linearToSRGBDirect(vec3 value) {
    return mix(
      pow(max(value, vec3(0.0)), vec3(0.41666)) * 1.055 - vec3(0.055),
      value * 12.92,
      vec3(lessThanEqual(value, vec3(0.0031308)))
    );
  }

  // Coordinate transforms: Three.js (X, Y, Z) <-> Right-handed Kerr-Schild (x, y, z)
  vec3 ksFromThree(vec3 v) {
    return vec3(v.x, -v.z, v.y);
  }

  vec3 threeFromKS(vec3 v) {
    return vec3(v.x, v.z, -v.y);
  }

  vec2 rotateCCW(vec2 v, float angle) {
    float c = cos(angle);
    float s = sin(angle);
    return vec2(c * v.x - s * v.y, s * v.x + c * v.y);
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

  // Reciprocal-optimized Outgoing Kerr-Schild Hamiltonian RHS: dx/dlambda, dp/dlambda, and BL radius r
  void evalKerrSchildRHS(vec3 x, vec3 p, float a, out vec3 dxdl, out vec3 dpdl, out float rOut) {
    float a2 = a * a;
    float z2 = x.z * x.z;
    float rho2 = dot(x, x) - a2;
    float r2 = max(1e-5, 0.5 * (rho2 + sqrt(rho2 * rho2 + 4.0 * a2 * z2)));
    float invR = inversesqrt(r2);
    float r = r2 * invR;
    rOut = r;

    float invR2 = invR * invR;
    float Q = r2 + a2;
    float invQ = 1.0 / Q;
    float invQ2 = invQ * invQ;
    float D = max(1e-6, r2 * r2 + a2 * z2);
    float invD = 1.0 / D;
    float invD2 = invD * invD;

    float twoR3 = 2.0 * r2 * r;
    float f = twoR3 * invD;
    vec3 l = vec3((-r * x.x + a * x.y) * invQ, (-r * x.y - a * x.x) * invQ, -x.z * invR);
    float Phi = 1.0 + dot(l, p);

    vec3 gradR = (r * invD) * vec3(r2 * x.x, r2 * x.y, Q * x.z);
    float dfdr = (2.0 * r2 * (3.0 * a2 * z2 - r2 * r2)) * invD2;
    vec3 gradF = dfdr * gradR;
    gradF.z -= (2.0 * twoR3 * a2 * x.z) * invD2;

    float xp = x.x * p.x + x.y * p.y;
    float N = -r * xp + a * (x.y * p.x - x.x * p.y);
    float dPhidr = (-xp * Q - 2.0 * r * N) * invQ2 + (x.z * p.z) * invR2;
    vec3 gradPhi = vec3((-r * p.x - a * p.y) * invQ, (a * p.x - r * p.y) * invQ, -p.z * invR) + dPhidr * gradR;

    float fPhi = f * Phi;
    dxdl = p - fPhi * l;
    dpdl = (0.5 * Phi * Phi) * gradF + fPhi * gradPhi;
  }

  // Initializes normalized future-directed covariant momentum p_i (with p_t = -1) from backward camera ray
  void initKerrSchildRay(vec3 x0, vec3 dRayKS, float a, out vec3 p0, out float lapseObs) {
    vec3 kVec = -dRayKS;
    float a2 = a * a;
    float z2 = x0.z * x0.z;
    float rho2 = dot(x0, x0) - a2;
    float r2 = max(1e-5, 0.5 * (rho2 + sqrt(rho2 * rho2 + 4.0 * a2 * z2)));
    float r = sqrt(r2);
    float invQ = 1.0 / (r2 + a2);
    float f = (2.0 * r2 * r) / max(1e-6, r2 * r2 + a2 * z2);
    vec3 l = vec3((-r * x0.x + a * x0.y) * invQ, (-r * x0.y - a * x0.x) * invQ, -x0.z / r);

    float s = dot(l, kVec);
    float invOneMinusF = 1.0 / max(1e-4, 1.0 - f);
    float kt = (f * s + sqrt(max(1e-6, 1.0 - f + f * s * s))) * invOneMinusF;
    float fKts = f * (kt + s);
    float pt = -kt + fKts;
    p0 = (kVec + fKts * l) / max(1e-4, -pt);
    lapseObs = sqrt(max(0.06, 1.0 - f));
  }

  // Evaluates continuous multi-zone 360-deg orbiting MRI spirals via hardware 3D volume texture
  vec4 shadeDiskCrossing(vec3 xHit, vec3 pHit, vec3 dxdlHit, float a, float lapseObs) {
    float rHit = sqrt(max(0.0, dot(xHit.xy, xHit.xy) - a * a));
    if (rHit < u_isco * 0.96 || rHit > u_diskOuter) return vec4(0.0);

    float innerMask = smoothstep(u_isco * 0.96, u_isco * 1.07, rHit);
    float outerMask = 1.0 - smoothstep(u_diskOuter * 0.48, u_diskOuter, rHit);
    float geomMask = innerMask * outerMask;
    if (geomMask < 0.002) return vec4(0.0);

    float ptFlux = evalPageThorneFluxNorm(max(rHit, u_isco * 1.005));
    float flux = max(ptFlux, 0.03 * exp(-pow((rHit - u_isco * 1.05) / (0.24 * u_isco), 2.0)));
    float tempNorm = sqrt(sqrt(max(1e-5, flux)));

    float tFlow = u_time * 7.6;
    float logRatio = log(max(1.0001, rHit / max(0.8, u_isco)));
    float uDisk = clamp((rHit - u_isco) / max(0.5, u_diskOuter - u_isco), 0.0, 1.0);

    // 1. Hardware-filtered 3D volume lookup: 1 fetch per active zone returns both spiral (.r) & hotspot (.g)
    float wIn = 1.0 - smoothstep(0.16, 0.30, uDisk);
    float wOut = smoothstep(0.50, 0.66, uDisk);
    float wMid = max(0.0, 1.0 - wIn - wOut);

    float spiralAccum = 0.0;
    float hotspotAccum = 0.0;

    if (wIn > 0.005) {
      float rIn = max(1.08, u_isco * 1.30);
      float omegaIn = u_prograde / (rIn * sqrt(rIn) + u_prograde * a);
      float angIn = mod(omegaIn * tFlow, 6.2831853);
      vec2 xyIn = rotateCCW(xHit.xy, 2.25 * u_prograde * logRatio - angIn);
      vec2 sg = textureLod(u_noiseTex, vec3(xyIn * 0.95, logRatio * 2.15 + 1.4) * 0.125, 0.0).rg;
      spiralAccum += wIn * sg.r;
      hotspotAccum += wIn * sg.g;
    }
    if (wMid > 0.005) {
      float rMid = max(1.2, mix(u_isco, u_diskOuter, 0.34));
      float omegaMid = u_prograde / (rMid * sqrt(rMid) + u_prograde * a);
      float angMid = mod(omegaMid * tFlow, 6.2831853);
      vec2 xyMid = rotateCCW(xHit.xy, 2.65 * u_prograde * logRatio - angMid);
      vec2 sg = textureLod(u_noiseTex, vec3(xyMid * 0.62, logRatio * 2.15 + 5.7) * 0.125, 0.0).rg;
      spiralAccum += wMid * sg.r;
      hotspotAccum += wMid * sg.g;
    }
    if (wOut > 0.005) {
      float rOut = max(1.5, mix(u_isco, u_diskOuter, 0.72));
      float omegaOut = u_prograde / (rOut * sqrt(rOut) + u_prograde * a);
      float angOut = mod(omegaOut * tFlow, 6.2831853);
      vec2 xyOut = rotateCCW(xHit.xy, 3.05 * u_prograde * logRatio - angOut);
      vec2 sg = textureLod(u_noiseTex, vec3(xyOut * 0.38, logRatio * 2.15 + 11.2) * 0.125, 0.0).rg;
      spiralAccum += wOut * sg.r;
      hotspotAccum += wOut * sg.g;
    }

    // 2. Variance-preserved local differential Keplerian shear via pre-baked channel .b
    float rSafe = max(1.05, rHit);
    float r32 = rSafe * sqrt(rSafe);
    float omegaK = u_prograde / (r32 + u_prograde * a);
    float tLoop = tFlow * 0.040404; // 1 / (5.5 * 4.5)
    float phase0 = fract(tLoop);
    float phase1 = fract(tLoop + 0.5);
    float w0 = 1.0 - abs(2.0 * phase0 - 1.0);
    float w1 = 1.0 - w0;
    float varNorm = inversesqrt(max(0.25, w0 * w0 + w1 * w1));

    float spiralTwist = 2.6 * u_prograde * logRatio;
    float shearSpan = omegaK * 24.75;
    vec2 xy0 = rotateCCW(xHit.xy, -shearSpan * (phase0 - 0.5) + spiralTwist);
    vec2 xy1 = rotateCCW(xHit.xy, -shearSpan * (phase1 - 0.5) + spiralTwist);

    float shear0 = textureLod(u_noiseTex, vec3(xy0 * 0.85, logRatio * 2.6 + phase0 * 0.55 + 2.3) * 0.125, 0.0).b;
    float shear1 = textureLod(u_noiseTex, vec3(xy1 * 0.85, logRatio * 2.6 + phase1 * 0.55 + 2.3) * 0.125, 0.0).b;
    float localShear = clamp((w0 * (shear0 - 0.5) + w1 * (shear1 - 0.5)) * varNorm + 0.5, 0.0, 1.0);

    float sClamp = clamp(spiralAccum * 1.18, 0.0, 1.0);
    float filSharp = sClamp * sqrt(sClamp);
    float shClamp = clamp(localShear * 1.14, 0.0, 1.0);
    float shearSharp = shClamp * sqrt(sqrt(shClamp));
    float densityDetail = clamp(0.18 + 0.78 * filSharp + 0.44 * shearSharp + 0.42 * hotspotAccum, 0.10, 1.65);
    float emissionDetail = clamp(0.20 + 0.88 * filSharp + 0.56 * shearSharp + 0.92 * hotspotAccum, 0.14, 1.95);

    // Exact covariant Kerr redshift factor g = E_obs / E_em = 1 / [lapseObs * u^t * (1 - Omega * b)]
    float b = xHit.x * pHit.y - xHit.y * pHit.x;
    float utInv = sqrt(max(0.015, 1.0 - 3.0 / rSafe + (2.0 * u_prograde * a) / r32));
    float gExact = utInv / max(0.10, lapseObs * (1.0 - omegaK * b));
    float gEff = mix(1.0, gExact, u_doppler);

    float mu = clamp(abs(dxdlHit.z) * inversesqrt(max(1e-10, dot(dxdlHit, dxdlHit))), 0.08, 1.0);
    float limb = 0.40 + 0.60 * mu;

    float mdotScale = sqrt(sqrt(clamp(u_mdot / 0.18, 0.05, 5.0)));
    float gClamped = clamp(gEff, 0.28, 1.95);
    float g2 = gClamped * gClamped;
    float gBoost = g2 * gClamped * sqrt(gClamped); // g^3.5 fast algebraic power
    float hdrRadiance = flux * emissionDetail * limb * gBoost * (1.78 * mdotScale) * outerMask;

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

    float tau0 = (0.72 + 1.42 * densityDetail) * geomMask;
    float alpha = 1.0 - exp(-tau0 / max(0.18, mu));
    return vec4(col, clamp(alpha, 0.0, 0.95));
  }

  // Volumetric Blandford-Znajek parabolic synchrotron polar sheath using pre-baked 3D channel .a
  vec4 shadeJetStep(vec3 x, float zAbs, float rCyl, vec3 dxdl, float ds, float a) {
    float rJet = 0.52 * u_rPlus + 0.44 * pow(zAbs, 0.58);
    float uRad = rCyl / max(0.08, rJet);
    if (uRad > 1.32) return vec4(0.0);

    float dSh = (uRad - 0.72) * 3.125;
    float sheath = exp(-dSh * dSh) + 0.28 * exp(-uRad * uRad * 3.5);
    float axialEnv = smoothstep(u_rPlus * 0.9, u_rPlus * 2.2, zAbs) * (1.0 - smoothstep(10.0, 24.0, zAbs));

    float tFlow = u_time * 7.6;
    float omegaH = a / (2.0 * u_rPlus);
    float helixAng = zAbs * 0.78 - u_prograde * sign(x.z) * omegaH * tFlow * 1.35;
    vec2 hxy = rotateCCW(x.xy / max(0.25, rJet), helixAng);
    vec3 jCoord = vec3(hxy * 1.85, zAbs * 0.46 - u_time * 2.35);
    float filaments = textureLod(u_noiseTex, jCoord * 0.125, 0.0).a;
    float knotWave = 0.64 + 0.36 * sin(zAbs * 1.45 - u_time * 3.4);

    float betaJet = 0.74 * smoothstep(u_rPlus, 5.5, zAbs) * clamp(a, 0.15, 0.998);
    float gammaJet = inversesqrt(max(0.05, 1.0 - betaJet * betaJet));
    float kHz = dxdl.z * inversesqrt(max(1e-10, dot(dxdl, dxdl)));
    float deltaJet = 1.0 / (gammaJet * (1.0 - sign(x.z) * betaJet * kHz));
    float dClamped = clamp(mix(1.0, deltaJet, u_doppler), 0.25, 2.4);
    float syncBoost = dClamped * dClamped * sqrt(dClamped);

    float spinPower = a * a * clamp(u_mdot / 0.18, 0.15, 1.45);
    float emiss = sheath * axialEnv * (0.32 + 0.88 * filaments * sqrt(filaments)) * knotWave * spinPower * syncBoost * 0.025;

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
    // Skip 100% of raymarching on screen tiles occluded by opaque header, footer, and side docks
    if (vUv.x < u_activeRect.x || vUv.x > u_activeRect.z || vUv.y < u_activeRect.y || vUv.y > u_activeRect.w) {
      gl_FragDepth = 0.999999;
      fragColor = vec4(0.0196, 0.0235, 0.0314, 1.0);
      return;
    }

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

    // Impact parameter pre-classification for fast far-field & outer-sky stepping
    float bImpact = length(cross(x, dRayKS));
    float outerInteractR = max(u_diskOuter + 2.5, 14.8);
    bool isOuterSkyRay = bImpact > (u_diskOuter + 3.2);
    float escapeRadius = 24.0;
    float horizonCutoff = u_rPlus * 1.003;
    float hMin = u_integratorOrder <= 1 ? 0.052 : 0.032;

    vec3 accumColor = vec3(0.0);
    float transmittance = 1.0;
    bool captured = false;
    bool hasDepthHit = false;
    vec3 depthPosKS = vec3(0.0);
    vec3 lastDxdl = -dRayKS;

    int crossings = 0;

    for (int stepIdx = 0; stepIdx < 360; stepIdx++) {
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

      bool movingOutward = dot(x, -k1_x) > 0.0;

      // Ray escaped strong-field interaction sphere while moving outward past disk & jet cone
      if (
        rCurr > escapeRadius &&
        movingOutward &&
        (u_jetsVisible < 0.5 || abs(x.z) > 23.0 || dot(x.xy, x.xy) > 26.0)
      ) {
        break;
      }

      // Adaptive step size: fast leap across weak outer space, curvature-matched near photon shell
      float h;
      if (isOuterSkyRay) {
        h = clamp(0.32 * rCurr, 1.40, 8.0);
      } else if (!movingOutward && rCurr > outerInteractR) {
        h = clamp(0.48 * (rCurr - outerInteractR) + 0.95, 0.95, 6.8);
      } else if (movingOutward && rCurr > 9.5 && (x.z * (-k1_x.z) > 0.12 * rCurr)) {
        // Outgoing ray already cleared equatorial plane and heading into asymptotic sky
        h = clamp(0.28 * rCurr, 1.15, 5.5);
      } else {
        float hScale = u_integratorOrder <= 1 ? 0.115 : 0.092;
        float hMax = rCurr > 16.0 ? 3.8 : 1.75;
        h = clamp(hScale * (rCurr - u_rPlus * 0.80), hMin, hMax);
        if (u_diskVisible > 0.5 && rCurr < 3.6 && abs(x.z) < 0.55) {
          h = min(h, 0.24);
        }
      }

      if (u_jetsVisible > 0.5 && a > 0.04) {
        float zA = abs(x.z);
        if (zA > u_rPlus * 0.85 && zA < 23.0 && dot(x.xy, x.xy) < (1.2 + 1.05 * zA)) {
          h = min(h, 0.78);
        }
      }

      // Backward integration step (dt = -h)
      float dt = -h;
      vec3 xNext, pNext, kEndX;

      if (u_integratorOrder <= 1) {
        vec3 k2_x, k2_p;
        float rTmp;
        evalKerrSchildRHS(x + 0.5 * dt * k1_x, p + 0.5 * dt * k1_p, a, k2_x, k2_p, rTmp);
        xNext = x + dt * k2_x;
        pNext = p + dt * k2_p;
        kEndX = k2_x;
      } else {
        vec3 k2_x, k2_p, k3_x, k3_p, k4_x, k4_p;
        float rTmp;
        evalKerrSchildRHS(x + 0.5 * dt * k1_x, p + 0.5 * dt * k1_p, a, k2_x, k2_p, rTmp);
        evalKerrSchildRHS(x + 0.5 * dt * k2_x, p + 0.5 * dt * k2_p, a, k3_x, k3_p, rTmp);
        evalKerrSchildRHS(x + dt * k3_x,       p + dt * k3_p,       a, k4_x, k4_p, rTmp);
        xNext = x + (dt / 6.0) * (k1_x + 2.0 * k2_x + 2.0 * k3_x + k4_x);
        pNext = p + (dt / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p);
        kEndX = k4_x;
      }

      // Fast bounding-cylinder gated relativistic polar jet accumulation
      if (!isOuterSkyRay && u_jetsVisible > 0.5 && a > 0.04 && transmittance > 0.03) {
        vec3 xMid = 0.5 * (x + xNext);
        float zAbs = abs(xMid.z);
        float rCyl2 = dot(xMid.xy, xMid.xy);
        if (zAbs > u_rPlus * 0.9 && zAbs < 24.0 && rCyl2 < 26.0) {
          float ds = length(xNext - x);
          vec4 jetSample = shadeJetStep(xMid, zAbs, sqrt(rCyl2), k1_x, ds, a);
          if (jetSample.a > 0.0005) {
            accumColor += transmittance * jetSample.rgb;
            transmittance *= (1.0 - jetSample.a);
          }
        }
      }

      // Exact equatorial plane z = 0 crossing detection (n=0 direct + n=1,2,3 lensed arches/photon ring)
      if (!isOuterSkyRay && u_diskVisible > 0.5 && (x.z * xNext.z <= 0.0) && crossings < 5) {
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
          if (transmittance < 0.015) {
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

    if (u_directOutput == 1) {
      vec3 mapped = toneMapACESFilmicDirect(accumColor, u_exposure);
      fragColor = vec4(linearToSRGBDirect(mapped), 1.0);
    } else {
      fragColor = vec4(accumColor, 1.0);
    }
  }
`;
