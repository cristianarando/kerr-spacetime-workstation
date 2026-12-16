/**
 * Analytical 3D Spacetime Manifold Overlay Shaders:
 *   - Exact Kerr Static Limit / Ergosphere wireframe surface r_ergo(theta) = M(1 + sqrt(1 - a*^2 cos^2 theta))
 */

export const ergosphereVertexShader = /* glsl */ `
  uniform float u_spin;
  uniform float u_scale;
  varying vec3 vNormal;
  varying vec2 vUv;
  varying float vTheta;

  void main() {
    vUv = uv;
    vec3 dir = normalize(position);
    float cosTheta = dir.y;
    vTheta = acos(clamp(cosTheta, -1.0, 1.0));

    // Exact Kerr Static Limit: r_ergo(theta) = M * (1 + sqrt(1 - a*^2 cos^2(theta)))
    float rErgo = 1.0 + sqrt(max(0.0001, 1.0 - u_spin * u_spin * cosTheta * cosTheta));
    vec3 displaced = dir * (rErgo * u_scale);
    vNormal = normalize(normalMatrix * dir);

    gl_Position = projectionMatrix * modelViewMatrix * vec4(displaced, 1.0);
  }
`;

export const ergosphereFragmentShader = /* glsl */ `
  uniform float u_spin;
  varying vec3 vNormal;
  varying vec2 vUv;
  varying float vTheta;

  void main() {
    float meridian = smoothstep(0.955, 0.995, cos(vUv.x * 6.2831853 * 24.0));
    float parallel = smoothstep(0.955, 0.995, cos(vTheta * 20.0));
    float wire = max(meridian, parallel);

    vec3 wireColor = vec3(0.76, 0.80, 0.88);
    float rim = pow(1.0 - abs(dot(vNormal, vec3(0.0, 0.0, 1.0))), 2.5) * 0.14;
    float alpha = clamp(wire * 0.28 + rim, 0.0, 0.40);

    if (alpha < 0.015) discard;
    gl_FragColor = vec4(wireColor, alpha);
  }
`;
