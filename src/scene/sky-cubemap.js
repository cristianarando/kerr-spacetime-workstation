/**
 * Bakes the seamless 3D deep-space skyfield into a HalfFloat HDR CubeMap
 * using a Three.js CubeCamera so the Kerr geodesic ray-tracer can sample
 * crisp gravitationally lensed stars and galactic background at O(1) per escaped ray.
 */

import * as THREE from 'three';
import { skyfieldVertexShader, skyfieldFragmentShader } from '../shaders/skyfield.glsl.js';

export function bakeSkyCubemap(renderer, size = 1024) {
  const cubeRenderTarget = new THREE.WebGLCubeRenderTarget(size, {
    type: THREE.HalfFloatType,
    format: THREE.RGBAFormat,
    generateMipmaps: true,
    minFilter: THREE.LinearMipmapLinearFilter,
    magFilter: THREE.LinearFilter
  });

  const skyScene = new THREE.Scene();
  const skyGeo = new THREE.SphereGeometry(50.0, 48, 32);
  const skyMat = new THREE.ShaderMaterial({
    vertexShader: skyfieldVertexShader,
    fragmentShader: skyfieldFragmentShader,
    side: THREE.BackSide,
    depthWrite: false
  });
  const skyMesh = new THREE.Mesh(skyGeo, skyMat);
  skyScene.add(skyMesh);

  const cubeCamera = new THREE.CubeCamera(0.1, 100.0, cubeRenderTarget);
  const prevTarget = renderer.getRenderTarget();
  const prevToneMapping = renderer.toneMapping;

  // Bake in linear HDR space before ACESFilmic post-processing
  renderer.toneMapping = THREE.NoToneMapping;
  cubeCamera.update(renderer, skyScene);
  renderer.toneMapping = prevToneMapping;
  renderer.setRenderTarget(prevTarget);

  skyGeo.dispose();
  skyMat.dispose();

  return cubeRenderTarget;
}
