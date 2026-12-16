/**
 * Seamless 3D Procedural Deep-Space Skyfield & Milky Way Galactic Band
 * Rendered once to a 1024x1024 HalfFloat HDR CubeMap for real-time gravitational lensing.
 */

export const skyfieldVertexShader = /* glsl */ `
  varying vec3 vWorldDir;
  void main() {
    vWorldDir = position;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

export const skyfieldFragmentShader = /* glsl */ `
  varying vec3 vWorldDir;

  float hash31(vec3 p) {
    p = fract(p * vec3(443.8975, 397.2973, 491.1871));
    p += dot(p, p.yxz + 19.19);
    return fract((p.x + p.y) * p.z);
  }

  vec3 hash33(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.xxy + p.yxx) * p.zyx);
  }

  float noise3(vec3 p) {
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
    for (int i = 0; i < 5; i++) {
      v += amp * noise3(p);
      p = p * 2.03 + vec3(11.3, 7.1, 17.9);
      amp *= 0.5;
    }
    return v;
  }

  vec3 starBlackbody(float tempRand) {
    vec3 coolRed  = vec3(1.00, 0.56, 0.30);
    vec3 solar    = vec3(1.00, 0.94, 0.84);
    vec3 hotBlue  = vec3(0.66, 0.82, 1.00);
    return tempRand < 0.55
      ? mix(coolRed, solar, tempRand / 0.55)
      : mix(solar, hotBlue, (tempRand - 0.55) / 0.45);
  }

  vec3 starLayer(vec3 dir, float scale, float density, float sharpness, float intensityScale) {
    vec3 p = dir * scale;
    vec3 id = floor(p);
    vec3 f = fract(p);

    vec3 accum = vec3(0.0);
    // Check 3x3x3 neighbor cells to eliminate cube-cell boundary clipping
    for (int z = -1; z <= 1; z++) {
      for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
          vec3 nb = vec3(float(x), float(y), float(z));
          vec3 cell = id + nb;
          vec3 rnd = hash33(cell);
          if (rnd.x > density) continue;

          vec3 starPos = nb + 0.18 + 0.64 * rnd;
          float d = length(f - starPos);
          float core = exp(-d * d * sharpness);
          float mag = pow(hash31(cell + 7.31), 7.5);
          vec3 col = starBlackbody(rnd.y);
          accum += col * core * mag * intensityScale;
        }
      }
    }
    return accum;
  }

  void main() {
    vec3 dir = normalize(vWorldDir);

    // Subtle galactic plane tilted across the sky for realistic lensing arcs
    vec3 galNormal = normalize(vec3(0.24, 0.84, 0.48));
    float b = dot(dir, galNormal);
    float band = exp(-b * b * 28.0);
    float wideBand = exp(-b * b * 7.5);

    float cloudLarge = fbm3(dir * 3.4 + vec3(2.1, -1.7, 0.9));
    float cloudFine  = fbm3(dir * 9.5 + vec3(-4.2, 3.3, 1.8));
    float dustRift   = smoothstep(0.42, 0.68, cloudFine) * exp(-b * b * 120.0);

    vec3 deepSpace = vec3(0.0022, 0.0028, 0.0052);
    vec3 milkyWarm = vec3(0.036, 0.028, 0.025) * band * (0.45 + 0.95 * cloudLarge);
    vec3 milkyCool = vec3(0.011, 0.017, 0.030) * wideBand * (0.35 + 0.8 * cloudFine);
    vec3 skyColor  = deepSpace + (milkyWarm + milkyCool) * (1.0 - 0.72 * dustRift);

    // Galactic core subtle concentration
    vec3 coreDir = normalize(vec3(-0.62, 0.36, -0.69));
    float coreGlow = pow(max(0.0, dot(dir, coreDir)), 12.0);
    skyColor += vec3(0.032, 0.022, 0.016) * coreGlow * (1.0 - 0.6 * dustRift);

    // Multi-tier pinpoint blackbody starfield
    float bandDensityBoost = 1.0 + 1.4 * band;
    skyColor += starLayer(dir, 52.0,  0.14 * bandDensityBoost, 170.0, 4.2);
    skyColor += starLayer(dir, 105.0, 0.22 * bandDensityBoost, 240.0, 1.6);
    skyColor += starLayer(dir, 195.0, 0.28 * bandDensityBoost, 310.0, 0.55);

    gl_FragColor = vec4(skyColor, 1.0);
  }
`;
