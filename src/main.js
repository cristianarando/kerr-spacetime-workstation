/**
 * KERR-GRRMHD // Main WebGL 2.0 Outgoing Kerr-Schild GPU Ray-Tracing & Geodesic Engine.
 */

import * as THREE from 'three';
import gsap from 'gsap';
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
const initDist = 48.0;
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
controls.dampingFactor = 0.14;
controls.target.set(0, 0, 0);
controls.minDistance = 5.0;
controls.maxDistance = 180.0;

function flushControlsMomentum() {
  controls.saveState();
  controls.reset();
}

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
const glCtx = renderer.getContext();
const debugInfo = glCtx.getExtension('WEBGL_debug_renderer_info');
const unmaskedRenderer = debugInfo ? String(glCtx.getParameter(debugInfo.UNMASKED_RENDERER_WEBGL) || '') : '';
const baseRenderer = String(glCtx.getParameter(glCtx.RENDERER) || '');
const gpuRendererName = `${unmaskedRenderer} ${baseRenderer}`;
const isSoftwareGPU = /swiftshader|llvmpipe|softpipe|d3d10warp|microsoft basic render/i.test(gpuRendererName);
if (isSoftwareGPU) {
  document.documentElement.classList.add('software-gpu');
}

const skyCubeTarget = bakeSkyCubemap(renderer, isSoftwareGPU ? 256 : 512);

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
    u_maxSteps: { value: isSoftwareGPU ? 92 : 220 },
    u_integratorOrder: { value: isSoftwareGPU ? 1 : 2 },
    u_diskVisible: { value: 1.0 },
    u_jetsVisible: { value: 1.0 },
    u_diskOuter: { value: 12.5 },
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
let dirtyFramesLeft = 90;

function markSceneDirty(frames = 90) {
  dirtyFramesLeft = Math.max(dirtyFramesLeft, frames);
}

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
  markSceneDirty(12);
}

gsap.ticker.lagSmoothing(0);

// Adaptive Resolution & Raymarch Budget Controller (steady FBO during camera drag/scroll)
let isUserOrbiting = false;
let settleTimeout = null;
let currentDpr = -1;
let renderedFrameCount = 0;
let rollingFrameMs = isSoftwareGPU ? 65.0 : 16.7;
let prevRenderedTimestamp = performance.now();
let prevLoopRendered = false;
let adaptiveTier = isSoftwareGPU ? 2 : 0;

function computeNextAdaptiveTier() {
  if (isSoftwareGPU) return 2;
  if (renderedFrameCount <= 15) return adaptiveTier;
  if (adaptiveTier === 0) {
    if (rollingFrameMs > 44.0) return 2;
    if (rollingFrameMs > 25.5) return 1;
    return 0;
  }
  if (adaptiveTier === 1) {
    if (rollingFrameMs < 21.5) return 0;
    if (rollingFrameMs > 44.0) return 2;
    return 1;
  }
  if (rollingFrameMs < 21.5) return 0;
  if (rollingFrameMs < 38.0) return 1;
  return 2;
}

function applyRenderQuality() {
  const nativeDpr = window.devicePixelRatio || 1;
  let targetDpr = Math.min(nativeDpr, 1.5);
  let maxSteps = 220;
  let integratorOrder = 2;
  let bloomEnabled = true;

  if (physicsState.renderQuality === 'adaptive') {
    if (isSoftwareGPU) {
      targetDpr = 0.36;
      maxSteps = isUserOrbiting ? 76 : 92;
      integratorOrder = 1;
      bloomEnabled = false;
    } else {
      adaptiveTier = computeNextAdaptiveTier();
      if (adaptiveTier === 0) {
        targetDpr = Math.min(nativeDpr, 1.5);
        maxSteps = isUserOrbiting && rollingFrameMs > 24.0 ? 180 : 220;
        integratorOrder = 2;
        bloomEnabled = true;
      } else if (adaptiveTier === 1) {
        targetDpr = Math.min(nativeDpr, 1.0);
        maxSteps = isUserOrbiting ? 140 : 165;
        integratorOrder = 1;
        bloomEnabled = true;
      } else {
        targetDpr = Math.min(nativeDpr, 0.75);
        maxSteps = isUserOrbiting ? 112 : 128;
        integratorOrder = 1;
        bloomEnabled = false;
      }
    }
  } else if (physicsState.renderQuality === 'high') {
    targetDpr = Math.min(nativeDpr, 1.75);
    maxSteps = 280;
    integratorOrder = 2;
    bloomEnabled = true;
  } else if (physicsState.renderQuality === 'ultra') {
    targetDpr = Math.min(nativeDpr, 2.0);
    maxSteps = 360;
    integratorOrder = 2;
    bloomEnabled = true;
  }

  bloomPass.enabled = bloomEnabled;
  if (Math.abs(targetDpr - currentDpr) > 0.01) {
    currentDpr = targetDpr;
    const w = window.innerWidth;
    const h = window.innerHeight;
    renderer.setPixelRatio(targetDpr);
    renderer.setSize(w, h);
    composer.setPixelRatio(targetDpr);
    composer.setSize(w, h);
  }
  raytracerMat.uniforms.u_maxSteps.value = maxSteps;
  raytracerMat.uniforms.u_integratorOrder.value = integratorOrder;
  markSceneDirty(4);
}

controls.addEventListener('start', () => {
  isUserOrbiting = true;
  if (settleTimeout) clearTimeout(settleTimeout);
  applyRenderQuality();
  markSceneDirty(20);
});

controls.addEventListener('change', () => {
  markSceneDirty(10);
});

controls.addEventListener('end', () => {
  if (settleTimeout) clearTimeout(settleTimeout);
  settleTimeout = setTimeout(() => {
    isUserOrbiting = false;
    applyRenderQuality();
  }, 140);
});

// Mark dirty on any interactive UI click/input/change (covers GSAP animations while paused)
document.addEventListener('click', () => markSceneDirty(90), true);
document.addEventListener('input', () => markSceneDirty(20), true);
document.addEventListener('change', () => markSceneDirty(90), true);

function exportViewportPNG(filename = 'kerr-black-hole.png') {
  const w = window.innerWidth;
  const h = window.innerHeight;
  const prevSteps = raytracerMat.uniforms.u_maxSteps.value;
  const prevOrder = raytracerMat.uniforms.u_integratorOrder.value;
  const prevBloom = bloomPass.enabled;

  // Render crisp full-pipeline ACESFilmic frame synchronously (fast on software GPU, full RK4+Bloom on hardware GPU)
  const exportDpr = isSoftwareGPU ? 0.50 : 1.0;
  bloomPass.enabled = !isSoftwareGPU;
  renderer.setPixelRatio(exportDpr);
  renderer.setSize(w, h);
  composer.setPixelRatio(exportDpr);
  composer.setSize(w, h);
  raytracerMat.uniforms.u_maxSteps.value = isSoftwareGPU ? 105 : 220;
  raytracerMat.uniforms.u_integratorOrder.value = isSoftwareGPU ? 1 : 2;

  camera.updateMatrixWorld();
  viewProjMatrix.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
  invViewProjMatrix.multiplyMatrices(camera.matrixWorld, camera.projectionMatrixInverse);
  raytracerMat.uniforms.u_camPos.value.copy(camera.position);

  composer.render();
  const dataUrl = renderer.domElement.toDataURL('image/png');

  // Restore adaptive quality cleanly
  bloomPass.enabled = prevBloom;
  raytracerMat.uniforms.u_maxSteps.value = prevSteps;
  raytracerMat.uniforms.u_integratorOrder.value = prevOrder;
  currentDpr = -1;
  applyRenderQuality();
  composer.render();

  const triggerDownload = (href, revokeAfter = false) => {
    const link = document.createElement('a');
    link.href = href;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    if (revokeAfter) {
      setTimeout(() => URL.revokeObjectURL(href), 2000);
    }
  };

  try {
    const byteString = atob(dataUrl.split(',')[1]);
    const bytes = new Uint8Array(byteString.length);
    for (let i = 0; i < byteString.length; i++) {
      bytes[i] = byteString.charCodeAt(i);
    }
    const blob = new Blob([bytes], { type: 'image/png' });
    triggerDownload(URL.createObjectURL(blob), true);
  } catch {
    triggerDownload(dataUrl, false);
  }
}

uiController = initTelemetryAndControls({
  physicsState,
  geodesicState,
  getInvariants: () => invariants,
  syncAllWithPhysics,
  overlays,
  camera,
  controls,
  flushControlsMomentum,
  onQualityChange: () => applyRenderQuality(),
  onExportPNG: exportViewportPNG
});

syncAllWithPhysics();
uiController.syncGeodesicSlidersToDOM();
applyRenderQuality();

if (new URLSearchParams(window.location.search).has('debug')) {
  window.__kerrDebug = { camera, controls, raytracerMat, physicsState, isSoftwareGPU };
}

// ============================================================================
// 4. MAIN SIMULATION & GPU RAY-TRACING LOOP
// ============================================================================
const clock = new THREE.Clock();
let phaseSampleCounter = 0;
const lastCamPos = new THREE.Vector3(Infinity, Infinity, Infinity);
const lastCamQuat = new THREE.Quaternion();

function animate() {
  const rawNow = performance.now();
  const delta = Math.min(clock.getDelta(), 0.10);
  const activeScale = physicsState.isPaused ? 0.0 : physicsState.timeScale;
  const simDelta = delta * activeScale;
  const totalDtau = simDelta * 11.5;
  const subSteps = Math.max(6, Math.ceil(totalDtau / 0.015));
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

  const camMoved =
    lastCamPos.distanceToSquared(camera.position) > 1e-7 ||
    1.0 - Math.abs(lastCamQuat.dot(camera.quaternion)) > 1e-7;
  if (camMoved) {
    lastCamPos.copy(camera.position);
    lastCamQuat.copy(camera.quaternion);
    markSceneDirty(4);
  }

  const isAdvancing = !physicsState.isPaused && activeScale > 0.0;
  const shouldRenderFrame = isAdvancing || camMoved || dirtyFramesLeft > 0;
  if (dirtyFramesLeft > 0) dirtyFramesLeft--;

  if (shouldRenderFrame) {
    renderedFrameCount++;

    // Keep camera matrices, inclination, and relativistic flow time strictly synchronized with GPU ray-tracer
    viewProjMatrix.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    invViewProjMatrix.multiplyMatrices(camera.matrixWorld, camera.projectionMatrixInverse);
    raytracerMat.uniforms.u_camPos.value.copy(camera.position);
    if (isAdvancing) {
      raytracerMat.uniforms.u_time.value += simDelta;
    }

    uiController.syncInclinationFromCamera(invariants);
    uiController.updateLiveFrameDOM(invariants, dtau);
    oscilloscope.render(physicsState, invariants, geodesicState);

    composer.render();
    labelRenderer.render(scene, camera);

    if (isSoftwareGPU) {
      glCtx.flush();
    }

    const rawIntervalMs = rawNow - prevRenderedTimestamp;
    prevRenderedTimestamp = rawNow;
    if (prevLoopRendered && !isSoftwareGPU && renderedFrameCount > 15 && rawIntervalMs > 1.0 && rawIntervalMs < 250.0) {
      rollingFrameMs = rollingFrameMs * 0.88 + rawIntervalMs * 0.12;
    }
    if (physicsState.renderQuality === 'adaptive' && renderedFrameCount > 15 && renderedFrameCount % 30 === 0) {
      applyRenderQuality();
    }
    prevLoopRendered = true;
  } else {
    prevLoopRendered = false;
  }

  if (!isAdvancing && dirtyFramesLeft <= 0 && !camMoved) {
    setTimeout(() => requestAnimationFrame(animate), 120);
  } else if (isSoftwareGPU) {
    setTimeout(() => requestAnimationFrame(animate), 35);
  } else {
    requestAnimationFrame(animate);
  }
}

window.addEventListener('resize', () => {
  const w = window.innerWidth;
  const h = window.innerHeight;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
  composer.setSize(w, h);
  labelRenderer.setSize(w, h);
  currentDpr = -1;
  applyRenderQuality();
});

animate();
