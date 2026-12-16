/**
 * KERR-GRRMHD // Main WebGL 2.0 Outgoing Kerr-Schild GPU Ray-Tracing & Geodesic Engine.
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { CSS2DRenderer } from 'three/addons/renderers/CSS2DRenderer.js';

import { computeKerrInvariants } from './physics/kerr-metric.js';
import {
  boyerLindquistToThree,
  createGeodesicState,
  resetGeodesicState,
  stepGeodesicRK4
} from './physics/geodesic-integrator.js';
import {
  kerrRaytracerVertexShader,
  kerrRaytracerFragmentShader
} from './shaders/kerr-raytracer.glsl.js';
import { bakeSkyCubemap } from './scene/sky-cubemap.js';
import { createManifoldOverlays } from './scene/manifold-layers.js';
import { createOscilloscope } from './ui/oscilloscope.js';
import { initTelemetryAndControls } from './ui/telemetry-controls.js';

const VISUAL_SCALE = 1.6; // 1 GM/c^2 geometric unit = 1.6 world units

const physicsState = {
  spin: 0.900,
  logMassSolar: 9.813,
  inclinationDeg: 78.0,
  mdot: 0.18,
  prograde: 1,
  dopplerEnabled: 1.0,
  colormapMode: 1, // 1: Photorealistic Planckian Blackbody by default
  renderQuality: 'adaptive',
  diskVisible: true,
  jetsVisible: true,
  timeScale: 1.0,
  isPaused: false,
  properTimeTau: 0.0,
  coordTimeM: 0.0,
  isDecomposed: false
};

let invariants = computeKerrInvariants(physicsState);
const geodesicState = createGeodesicState();
resetGeodesicState(geodesicState, physicsState.spin, physicsState.prograde);

// ============================================================================
// 1. WEBGL 2.0 SCENE, CAMERA & HDR POST-PROCESSING PIPELINE
// ============================================================================
const container = document.getElementById('canvas-container');
const css2dContainer = document.getElementById('css2d-layer');

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x050608);

const camera = new THREE.PerspectiveCamera(
  40,
  window.innerWidth / window.innerHeight,
  0.1,
  600
);
const initPolarRad = THREE.MathUtils.degToRad(physicsState.inclinationDeg);
const initDist = 34.0;
camera.position.set(
  0.0,
  initDist * Math.cos(initPolarRad),
  initDist * Math.sin(initPolarRad)
);

const renderer = new THREE.WebGLRenderer({
  antialias: true,
  powerPreference: 'high-performance'
});
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.setSize(window.innerWidth, window.innerHeight);
container.appendChild(renderer.domElement);

const labelRenderer = new CSS2DRenderer();
labelRenderer.setSize(window.innerWidth, window.innerHeight);
css2dContainer.appendChild(labelRenderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.055;
controls.target.set(0, 0, 0);
controls.minDistance = 5.0;
controls.maxDistance = 140.0;

// Half-float HDR render target prevents intensity clamping > 1.0 before bloom & ACES Filmic
const hdrRenderTarget = new THREE.WebGLRenderTarget(
  window.innerWidth,
  window.innerHeight,
  {
    type: THREE.HalfFloatType,
    format: THREE.RGBAFormat,
    depthBuffer: true
  }
);

const composer = new EffectComposer(renderer, hdrRenderTarget);
composer.addPass(new RenderPass(scene, camera));

const bloomPass = new UnrealBloomPass(
  new THREE.Vector2(window.innerWidth, window.innerHeight),
  0.22,
  0.38,
  0.85
);
composer.addPass(bloomPass);
composer.addPass(new OutputPass());

// ============================================================================
// 2. HDR SKYFIELD CUBEMAP & OUTGOING KERR-SCHILD RAY-TRACER FULLSCREEN QUAD
// ============================================================================
const skyCubeTarget = bakeSkyCubemap(renderer, 1024);

const invViewProjMatrix = new THREE.Matrix4();
const viewProjMatrix = new THREE.Matrix4();

const raytracerMat = new THREE.RawShaderMaterial({
  glslVersion: THREE.GLSL3,
  vertexShader: kerrRaytracerVertexShader,
  fragmentShader: kerrRaytracerFragmentShader,
  depthTest: true,
  depthWrite: true,
  uniforms: {
    u_camPos: { value: camera.position.clone() },
    u_invViewProj: { value: invViewProjMatrix },
    u_viewProj: { value: viewProjMatrix },
    u_skyCube: { value: skyCubeTarget.texture },
    u_time: { value: 0.0 },
    u_spin: { value: invariants.a },
    u_rPlus: { value: invariants.rPlus },
    u_isco: { value: invariants.rISCO },
    u_mdot: { value: physicsState.mdot },
    u_prograde: { value: physicsState.prograde },
    u_doppler: { value: physicsState.dopplerEnabled },
    u_visualScale: { value: VISUAL_SCALE },
    u_colormap: { value: physicsState.colormapMode },
    u_maxSteps: { value: 280 },
    u_diskVisible: { value: 1.0 },
    u_jetsVisible: { value: 1.0 },
    u_diskOuter: { value: 16.5 },
    u_ptX0: { value: invariants.pageThorne.x0 },
    u_ptAeff: { value: invariants.pageThorne.aEff },
    u_ptRoots: { value: new THREE.Vector3(invariants.pageThorne.x1, invariants.pageThorne.x2, invariants.pageThorne.x3) },
    u_ptWeights: { value: new THREE.Vector3(invariants.pageThorne.c1, invariants.pageThorne.c2, invariants.pageThorne.c3) },
    u_ptPeak: { value: invariants.pageThorne.fPeak }
  }
});

const raytracerQuad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), raytracerMat);
raytracerQuad.frustumCulled = false;
raytracerQuad.renderOrder = -100;
scene.add(raytracerQuad);

// ============================================================================
// 3. OPTIONAL 3D ANALYTICAL OVERLAYS, OSCILLOSCOPE & TELEMETRY
// ============================================================================
const overlays = createManifoldOverlays({
  scene,
  labelRenderer,
  visualScale: VISUAL_SCALE,
  initialState: physicsState
});

const oscilloscope = createOscilloscope(document.getElementById('potential-canvas'));

let uiController = null;

function syncAllWithPhysics() {
  invariants = computeKerrInvariants(physicsState);

  const u = raytracerMat.uniforms;
  u.u_spin.value = invariants.a;
  u.u_rPlus.value = invariants.rPlus;
  u.u_isco.value = invariants.rISCO;
  u.u_mdot.value = physicsState.mdot;
  u.u_prograde.value = physicsState.prograde;
  u.u_doppler.value = physicsState.dopplerEnabled;
  u.u_colormap.value = physicsState.colormapMode;
  u.u_diskVisible.value = physicsState.diskVisible ? 1.0 : 0.0;
  u.u_jetsVisible.value = physicsState.jetsVisible ? 1.0 : 0.0;

  const pt = invariants.pageThorne;
  u.u_ptX0.value = pt.x0;
  u.u_ptAeff.value = pt.aEff;
  u.u_ptRoots.value.set(pt.x1, pt.x2, pt.x3);
  u.u_ptWeights.value.set(pt.c1, pt.c2, pt.c3);
  u.u_ptPeak.value = pt.fPeak;

  overlays.syncWithPhysics(invariants);
  if (uiController) uiController.updateStaticTelemetryDOM(invariants);
}

// Adaptive Resolution & Raymarch Budget Controller
let isUserOrbiting = false;
let settleTimeout = null;

function applyRenderQuality() {
  const nativeDpr = window.devicePixelRatio || 1;
  let targetDpr = Math.min(nativeDpr, 1.75);
  let maxSteps = 280;

  if (physicsState.renderQuality === 'adaptive') {
    if (isUserOrbiting) {
      targetDpr = Math.min(nativeDpr, 1.0);
      maxSteps = 180;
    } else {
      targetDpr = Math.min(nativeDpr, 1.75);
      maxSteps = 280;
    }
  } else if (physicsState.renderQuality === 'high') {
    targetDpr = Math.min(nativeDpr, 1.75);
    maxSteps = 280;
  } else if (physicsState.renderQuality === 'ultra') {
    targetDpr = Math.min(nativeDpr, 2.0);
    maxSteps = 360;
  }

  renderer.setPixelRatio(targetDpr);
  composer.setPixelRatio(targetDpr);
  raytracerMat.uniforms.u_maxSteps.value = maxSteps;
}

controls.addEventListener('start', () => {
  isUserOrbiting = true;
  if (settleTimeout) clearTimeout(settleTimeout);
  applyRenderQuality();
});

controls.addEventListener('end', () => {
  if (settleTimeout) clearTimeout(settleTimeout);
  settleTimeout = setTimeout(() => {
    isUserOrbiting = false;
    applyRenderQuality();
  }, 140);
});

uiController = initTelemetryAndControls({
  physicsState,
  geodesicState,
  getInvariants: () => invariants,
  syncAllWithPhysics,
  overlays,
  camera,
  controls,
  onQualityChange: () => applyRenderQuality()
});

syncAllWithPhysics();
uiController.syncGeodesicSlidersToDOM();
applyRenderQuality();

// ============================================================================
// 4. MAIN SIMULATION & GPU RAY-TRACING LOOP
// ============================================================================
const clock = new THREE.Clock();
let phaseSampleCounter = 0;

function animate() {
  requestAnimationFrame(animate);

  const delta = Math.min(clock.getDelta(), 0.05);
  const activeScale = physicsState.isPaused ? 0.0 : physicsState.timeScale;
  const simDelta = delta * activeScale;
  const subSteps = 6;
  const totalDtau = simDelta * 2.8;
  const dtau = totalDtau / subSteps;

  if (totalDtau > 0) {
    physicsState.properTimeTau += totalDtau;
    for (let s = 0; s < subSteps; s++) {
      const stepRes = stepGeodesicRK4(geodesicState, dtau, invariants.a, VISUAL_SCALE);
      physicsState.coordTimeM += stepRes.dCoordT;
      if (stepRes.captured || stepRes.escaped) {
        resetGeodesicState(geodesicState, invariants.a, physicsState.prograde);
        break;
      }
    }

    phaseSampleCounter++;
    if (phaseSampleCounter % 2 === 0) {
      geodesicState.phaseHistory.push({ r: geodesicState.r, vr: geodesicState.vr });
      if (geodesicState.phaseHistory.length > geodesicState.maxPhaseHistory) {
        geodesicState.phaseHistory.shift();
      }
    }
  }

  // Update 3D test particle position even when paused/initial
  const posThree = boyerLindquistToThree(
    geodesicState.r,
    geodesicState.theta,
    geodesicState.phi,
    invariants.a,
    VISUAL_SCALE
  );
  overlays.updateGeodesicVisuals(posThree, geodesicState.trailPoints);

  controls.update();
  camera.updateMatrixWorld();

  // Keep camera matrices & inclination strictly synchronized with GPU ray-tracer
  viewProjMatrix.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
  invViewProjMatrix.multiplyMatrices(camera.matrixWorld, camera.projectionMatrixInverse);
  raytracerMat.uniforms.u_camPos.value.copy(camera.position);
  raytracerMat.uniforms.u_time.value += delta * Math.max(0.25, activeScale);

  uiController.syncInclinationFromCamera(invariants);
  uiController.updateLiveFrameDOM(invariants, dtau);
  oscilloscope.render(physicsState, invariants, geodesicState);

  composer.render();
  labelRenderer.render(scene, camera);
}

window.addEventListener('resize', () => {
  const w = window.innerWidth;
  const h = window.innerHeight;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
  composer.setSize(w, h);
  labelRenderer.setSize(w, h);
  applyRenderQuality();
});

animate();
