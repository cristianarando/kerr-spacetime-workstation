/**
 * Physically calibrated GLSL3 radiative transfer colormaps:
 *   0: EHT 230 GHz Synchrotron (VLBI Hot-Iron / Afmhot)
 *   1: Planckian Relativistic Blackbody Locus (Default Photorealistic)
 *   2: Bolometric Specific Intensity I_nu (Monochrome)
 *   3: Relativistic Doppler/Redshift g-Factor (Diverging)
 */

export const scientificColormapsGLSL = /* glsl */ `
  // Approximate CIE/Planckian blackbody chromaticity converted to linear RGB
  vec3 blackbodyLinear(float tempK) {
    float T = clamp(tempK, 850.0, 30000.0) / 100.0;
    float r, g, b;

    if (T <= 66.0) {
      r = 1.0;
      g = clamp((99.4708025861 * log(max(1.0, T)) - 161.1195681661) / 255.0, 0.0, 1.0);
    } else {
      r = clamp((329.698727446 * pow(T - 60.0, -0.1332047592)) / 255.0, 0.0, 1.0);
      g = clamp((288.1221695283 * pow(T - 60.0, -0.0755148492)) / 255.0, 0.0, 1.0);
    }

    if (T >= 66.0) {
      b = 1.0;
    } else if (T <= 19.0) {
      b = 0.0;
    } else {
      b = clamp((138.5177312231 * log(max(1.0, T - 10.0)) - 305.0447927307) / 255.0, 0.0, 1.0);
    }

    // Smooth infrared ember transition below 1900K so redshifted limbs retain rich crimson glow
    float lowMask = smoothstep(8.5, 19.0, T);
    vec3 srgb = mix(vec3(0.75, 0.08, 0.01), vec3(r, g, b), lowMask);
    // Convert perceptual sRGB chromaticity to linear light space for ACESFilmic pipeline
    return pow(max(srgb, vec3(0.0)), vec3(2.2));
  }

  // Mode 0: EHT 230 GHz VLBI Hot-Iron / Afmhot Colormap (Linear HDR)
  vec3 colormapEHT230GHz(float hdrIntensity) {
    float x = max(0.0, hdrIntensity);
    float t = clamp(x * 0.72, 0.0, 1.2);
    vec3 c0 = vec3(0.004, 0.001, 0.001);
    vec3 c1 = vec3(0.18,  0.012, 0.004);
    vec3 c2 = vec3(0.88,  0.22,  0.018);
    vec3 c3 = vec3(1.15,  0.66,  0.11);
    vec3 c4 = vec3(1.45,  1.35,  1.08);
    vec3 col = mix(c0, c1, smoothstep(0.00, 0.22, t));
    col = mix(col, c2, smoothstep(0.22, 0.52, t));
    col = mix(col, c3, smoothstep(0.52, 0.86, t));
    col = mix(col, c4, smoothstep(0.86, 1.18, t));
    // Preserve HDR excess for specular bloom on the Doppler-boosted photon ring
    float hdrScale = max(1.0, x * 0.85);
    return col * hdrScale;
  }

  // Mode 1: Photorealistic Relativistic Planckian Blackbody
  vec3 colormapPlanckian(float tempNorm, float gEff, float hdrFlux, float mdotScale) {
    float intrinsicK = mix(1150.0, 7400.0 * mdotScale, clamp(pow(max(0.0, tempNorm), 0.75), 0.0, 1.35));
    float observedK = intrinsicK * clamp(gEff, 0.32, 2.25);
    vec3 chroma = blackbodyLinear(observedK);
    // Warm-core chromaticity normalization + HDR radiance
    float luminance = max(0.0, hdrFlux);
    return chroma * luminance;
  }

  // Mode 2: Bolometric Monochrome Specific Intensity I_nu
  vec3 colormapMonochrome(float hdrIntensity) {
    float v = max(0.0, hdrIntensity);
    return vec3(0.95, 0.97, 1.00) * v;
  }

  // Mode 3: Diverging Relativistic Redshift/Blueshift g-Factor Map (g = nu_obs / nu_em)
  vec3 colormapDopplerG(float gFactor, float fluxMask) {
    vec3 redShiftCol  = vec3(0.95, 0.14, 0.10);
    vec3 neutralCol   = vec3(0.85, 0.88, 0.94);
    vec3 blueShiftCol = vec3(0.14, 0.52, 1.00);
    float deltaG = clamp((gFactor - 1.0) * 2.1, -1.0, 1.0);
    vec3 base = deltaG < 0.0
      ? mix(neutralCol, redShiftCol, -deltaG)
      : mix(neutralCol, blueShiftCol, deltaG);
    return base * clamp(fluxMask * 1.45, 0.04, 2.4);
  }
`;
