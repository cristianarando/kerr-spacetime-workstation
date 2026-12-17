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
import { createTurbulenceVolumeTexture } from './scene/noise-volume.js';
import { createManifoldOverlays } from './scene/manifold-layers.js';
import { createOscilloscope } from './ui/oscilloscope.js';
import { initTelemetryAndControls } from './ui/telemetry-controls.js';

const VISUAL_SCALE = 1.6; // 1 GM/c^2 geometric unit = 1.6 world units
const TONE_EXPOSURE = 1.05;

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
// 1. WEBGL 2.0 SCENE, CAMERA & ZERO-OVERHEAD / LAZY HDR BLOOM PIPELINE
// ============================================================================
const container = document.getElementById('canvas-container');
const css2dContainer = document.getElementById('css2d-layer');
const domStatusPipeline = document.getElementById('status-pipeline');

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

// Disable hardware MSAA & stencil on the ray-traced backbuffer to eliminate wasted fill-rate
const renderer = new THREE.WebGLRenderer({
  antialias: false,
  stencil: false,
  powerPreference: 'high-performance'
});
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = TONE_EXPOSURE;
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

// Lazily allocate HalfFloat EffectComposer + Half-Res UnrealBloomPass only when Bloom tier is active
let composer = null;
let bloomPass = null;
let useBloomPipeline = false;

function ensureBloomComposer(w, h, dpr) {
  if (!composer) {
    const hdrRenderTarget = new THREE.WebGLRenderTarget(
      Math.max(1, Math.floor(w * dpr)),
      Math.max(1, Math.floor(h * dpr)),
      {
        type: THREE.HalfFloatType,
        format: THREE.RGBAFormat,
        depthBuffer: true,
        stencilBuffer: false
      }
    );
    composer = new EffectComposer(renderer, hdrRenderTarget);
    composer.addPass(new RenderPass(scene, camera));
    bloomPass = new UnrealBloomPass(
      new THREE.Vector2(
        Math.max(1, Math.floor(w * dpr * 0.5)),
        Math.max(1, Math.floor(h * dpr * 0.5))
      ),
      0.20,
      0.36,
      0.86
    );
    composer.addPass(bloomPass);
    composer.addPass(new OutputPass());
  }
  composer.setPixelRatio(dpr);
  composer.setSize(w, h);
  bloomPass.resolution.set(
    Math.max(1, Math.floor(w * dpr * 0.5)),
    Math.max(1, Math.floor(h * dpr * 0.5))
  );
}

// ============================================================================
// 2. HDR SKYFIELD CUBEMAP, 3D TURBULENCE VOLUME & RAY-TRACER QUAD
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
const noiseVolumeTex = createTurbulenceVolumeTexture(64);

const invViewProjMatrix = new THREE.Matrix4();
const viewProjMatrix = new THREE.Matrix4();
const activeViewportRect = new THREE.Vector4(0.0, 0.0, 1.0, 1.0);

let areDocksOccluding = true;
let dockOcclusionTimer = null;

function updateActiveViewportRect() {
  const w = Math.max(1, window.innerWidth);
  const h = Math.max(1, window.innerHeight);

  if (!areDocksOccluding || w <= 768) {
    activeViewportRect.set(0.0, 0.0, 1.0, 1.0);
    return 1.0;
  }

  const leftW = w <= 1024 ? 276 : 308;
  const rightW = w <= 1024 ? 300 : 342;
  const headerH = 40;
  const footerH = 28;

  // 2px bleed underneath opaque borders guarantees zero visible seam
  const uMin = Math.max(0.0, (leftW - 2) / w);
  const uMax = Math.min(1.0, 1.0 - (rightW - 2) / w);
  const vMin = Math.max(0.0, (footerH - 2) / h);
  const vMax = Math.min(1.0, 1.0 - (headerH - 2) / h);

  if (uMax - uMin < 0.15 || vMax - vMin < 0.15) {
    activeViewportRect.set(0.0, 0.0, 1.0, 1.0);
    return 1.0;
  }

  activeViewportRect.set(uMin, vMin, uMax, vMax);
  return Math.max(0.20, (uMax - uMin) * (vMax - vMin));
}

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
    u_noiseTex: { value: noiseVolumeTex },
    u_activeRect: { value: activeViewportRect },
    u_directOutput: { value: 1 },
    u_exposure: { value: TONE_EXPOSURE },
    u_time: { value: 0.0 },
    u_spin: { value: invariants.a },
    u_rPlus: { value: invariants.rPlus },
    u_isco: { value: invariants.rISCO },
    u_mdot: { value: physicsState.mdot },
    u_prograde: { value: physicsState.prograde },
    u_doppler: { value: physicsState.dopplerEnabled },
    u_visualScale: { value: VISUAL_SCALE },
    u_colormap: { value: physicsState.colormapMode },
    u_maxSteps: { value: isSoftwareGPU ? 76 : 104 },
    u_integratorOrder: { value: 1 },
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
let dirtyFramesLeft = 60;
let oscilloscopeDirty = true;

function markSceneDirty(frames = 45) {
  dirtyFramesLeft = Math.max(dirtyFramesLeft, frames);
  oscilloscopeDirty = true;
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
  if (uiController) {
    uiController.updateStaticTelemetryDOM(invariants);
    uiController.updateLiveFrameDOM(invariants, 0.0, true);
  }
  markSceneDirty(12);
}

gsap.ticker.lagSmoothing(0);

// ============================================================================
// 4. MEGAPIXEL-AWARE 60-FPS ADAPTIVE RESOLUTION & RAYMARCH GOVERNOR
// ============================================================================
let isUserOrbiting = false;
let settleTimeout = null;
let currentDpr = -1;
let renderedFrameCount = 0;
let rollingFrameMs = isSoftwareGPU ? 55.0 : 16.0;
let prevRenderedTimestamp = performance.now();
let prevLoopRendered = false;
let adaptiveTier = isSoftwareGPU ? 3 : 1; // Start at snappy Balanced 60-FPS tier

document.addEventListener('visibilitychange', () => {
  prevLoopRendered = false;
  prevRenderedTimestamp = performance.now();
});

function computeNextAdaptiveTier() {
  if (isSoftwareGPU) return 4;
  if (renderedFrameCount <= 3) return adaptiveTier;

  if (adaptiveTier === 0) {
    if (rollingFrameMs > 30.0) return 2;
    if (rollingFrameMs > 19.2) return 1;
    return 0;
  }
  if (adaptiveTier === 1) {
    if (rollingFrameMs < 11.2 && renderedFrameCount > 36) return 0;
    if (rollingFrameMs > 42.0) return 3;
    if (rollingFrameMs > 19.5) return 2;
    return 1;
  }
  if (adaptiveTier === 2) {
    if (rollingFrameMs < 13.0) return 1;
    if (rollingFrameMs > 46.0) return 4;
    if (rollingFrameMs > 23.0) return 3;
    return 2;
  }
  if (adaptiveTier === 3) {
    if (rollingFrameMs < 14.0) return 2;
    if (rollingFrameMs > 36.0) return 4;
    return 3;
  }
  if (rollingFrameMs < 16.0) return 3;
  return 4;
}

function computeDprForPixelBudget(activeRayBudget, minDpr, maxDpr, activeFrac) {
  const w = Math.max(1, window.innerWidth);
  const h = Math.max(1, window.innerHeight);
  const effectiveCssArea = Math.max(1, w * h * activeFrac);
  const rawScale = Math.sqrt(activeRayBudget / effectiveCssArea);
  const cappedMax = Math.min(window.devicePixelRatio || 1, maxDpr);
  return Math.max(minDpr, Math.min(cappedMax, rawScale));
}

function applyRenderQuality(allowResize = true) {
  const activeFrac = updateActiveViewportRect();

  let activeRayBudget = 450000;
  let minDpr = 0.45;
  let maxDpr = 1.0;
  let maxSteps = 84;
  let integratorOrder = 1;
  let bloomEnabled = false;

  if (physicsState.renderQuality === 'adaptive') {
    if (isSoftwareGPU) {
      activeRayBudget = 110000;
      minDpr = 0.26;
      maxDpr = 0.40;
      maxSteps = isUserOrbiting ? 56 : 66;
      integratorOrder = 1;
      bloomEnabled = false;
    } else {
      adaptiveTier = computeNextAdaptiveTier();
      if (adaptiveTier === 0) {
        activeRayBudget = 880000;
        minDpr = 0.65;
        maxDpr = 1.25;
        maxSteps = isUserOrbiting ? 96 : 115;
        integratorOrder = 1;
        bloomEnabled = true;
      } else if (adaptiveTier === 1) {
        activeRayBudget = 450000;
        minDpr = 0.50;
        maxDpr = 1.00;
        maxSteps = isUserOrbiting ? 74 : 86;
        integratorOrder = 1;
        bloomEnabled = false;
      } else if (adaptiveTier === 2) {
        activeRayBudget = 280000;
        minDpr = 0.40;
        maxDpr = 0.82;
        maxSteps = isUserOrbiting ? 66 : 76;
        integratorOrder = 1;
        bloomEnabled = false;
      } else if (adaptiveTier === 3) {
        activeRayBudget = 175000;
        minDpr = 0.32;
        maxDpr = 0.65;
        maxSteps = isUserOrbiting ? 58 : 68;
        integratorOrder = 1;
        bloomEnabled = false;
      } else {
        activeRayBudget = 100000;
        minDpr = 0.25;
        maxDpr = 0.50;
        maxSteps = isUserOrbiting ? 54 : 62;
        integratorOrder = 1;
        bloomEnabled = false;
      }
    }
  } else if (physicsState.renderQuality === 'performance') {
    activeRayBudget = isSoftwareGPU ? 95000 : 200000;
    minDpr = 0.30;
    maxDpr = 0.68;
    maxSteps = isUserOrbiting ? 60 : 70;
    integratorOrder = 1;
    bloomEnabled = false;
  } else if (physicsState.renderQuality === 'high') {
    activeRayBudget = 920000;
    minDpr = 0.70;
    maxDpr = 1.25;
    maxSteps = isUserOrbiting ? 112 : 132;
    integratorOrder = 1;
    bloomEnabled = !isSoftwareGPU;
  } else if (physicsState.renderQuality === 'ultra') {
    activeRayBudget = 1600000;
    minDpr = 0.85;
    maxDpr = 1.50;
    maxSteps = isUserOrbiting ? 160 : 220;
    integratorOrder = 2;
    bloomEnabled = !isSoftwareGPU;
  }

  const targetDpr = computeDprForPixelBudget(activeRayBudget, minDpr, maxDpr, activeFrac);
  const w = window.innerWidth;
  const h = window.innerHeight;

  useBloomPipeline = bloomEnabled;
  raytracerMat.uniforms.u_directOutput.value = bloomEnabled ? 0 : 1;
  raytracerMat.uniforms.u_maxSteps.value = maxSteps;
  raytracerMat.uniforms.u_integratorOrder.value = integratorOrder;

  if (allowResize && (Math.abs(targetDpr - currentDpr) > 0.02 || (bloomEnabled && !composer))) {
    currentDpr = targetDpr;
    renderer.setPixelRatio(targetDpr);
    renderer.setSize(w, h, false);
    if (bloomEnabled) {
      ensureBloomComposer(w, h, targetDpr);
    }
  } else if (bloomEnabled && composer && allowResize) {
    ensureBloomComposer(w, h, currentDpr > 0 ? currentDpr : targetDpr);
  }

  markSceneDirty(4);
}

function handleDocksVisibilityChange(docksOpen) {
  if (dockOcclusionTimer) {
    clearTimeout(dockOcclusionTimer);
    dockOcclusionTimer = null;
  }
  if (!docksOpen) {
    // Expand active ray-tracing viewport immediately before panels slide open
    areDocksOccluding = false;
    applyRenderQuality(true);
  } else {
    // Wait for 280ms CSS slide-in transition before culling hidden side tiles
    dockOcclusionTimer = setTimeout(() => {
      areDocksOccluding = true;
      applyRenderQuality(true);
    }, 300);
  }
}

controls.addEventListener('start', () => {
  isUserOrbiting = true;
  if (settleTimeout) clearTimeout(settleTimeout);
  applyRenderQuality(false); // Adjust step budget only; zero FBO resize hitching on drag/wheel
  markSceneDirty(20);
});

controls.addEventListener('change', () => {
  markSceneDirty(10);
});

controls.addEventListener('end', () => {
  if (settleTimeout) clearTimeout(settleTimeout);
  settleTimeout = setTimeout(() => {
    isUserOrbiting = false;
    applyRenderQuality(false);
  }, 140);
});

document.addEventListener('click', () => markSceneDirty(60), true);
document.addEventListener('input', () => markSceneDirty(20), true);
document.addEventListener('change', () => markSceneDirty(60), true);

function exportViewportPNG(filename = 'kerr-black-hole.png') {
  const w = window.innerWidth;
  const h = window.innerHeight;
  const prevSteps = raytracerMat.uniforms.u_maxSteps.value;
  const prevOrder = raytracerMat.uniforms.u_integratorOrder.value;
  const prevDirect = raytracerMat.uniforms.u_directOutput.value;
  const prevOccluding = areDocksOccluding;

  // Render full edge-to-edge unoccluded frame for PNG export
  areDocksOccluding = false;
  updateActiveViewportRect();

  const exportDpr = isSoftwareGPU ? 0.50 : 1.0;
  renderer.setPixelRatio(exportDpr);
  renderer.setSize(w, h, false);
  raytracerMat.uniforms.u_maxSteps.value = isSoftwareGPU ? 105 : 220;
  raytracerMat.uniforms.u_integratorOrder.value = isSoftwareGPU ? 1 : 2;

  camera.updateMatrixWorld();
  viewProjMatrix.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
  invViewProjMatrix.multiplyMatrices(camera.matrixWorld, camera.projectionMatrixInverse);
  raytracerMat.uniforms.u_camPos.value.copy(camera.position);

  if (!isSoftwareGPU) {
    ensureBloomComposer(w, h, exportDpr);
    raytracerMat.uniforms.u_directOutput.value = 0;
    composer.render();
  } else {
    raytracerMat.uniforms.u_directOutput.value = 1;
    renderer.render(scene, camera);
  }

  const dataUrl = renderer.domElement.toDataURL('image/png');

  // Restore interactive adaptive quality cleanly
  areDocksOccluding = prevOccluding;
  raytracerMat.uniforms.u_maxSteps.value = prevSteps;
  raytracerMat.uniforms.u_integratorOrder.value = prevOrder;
  raytracerMat.uniforms.u_directOutput.value = prevDirect;
  currentDpr = -1;
  applyRenderQuality(true);
  if (useBloomPipeline && composer) composer.render();
  else renderer.render(scene, camera);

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
  onQualityChange: () => {
    currentDpr = -1;
    applyRenderQuality(true);
  },
  onDocksVisibilityChange: handleDocksVisibilityChange,
  onExportPNG: exportViewportPNG
});

syncAllWithPhysics();
uiController.syncGeodesicSlidersToDOM();
applyRenderQuality(true);

if (new URLSearchParams(window.location.search).has('debug')) {
  window.__kerrDebug = {
    camera,
    controls,
    raytracerMat,
    physicsState,
    isSoftwareGPU,
    getPerf: () => ({
      rollingFrameMs,
      adaptiveTier,
      currentDpr,
      useBloomPipeline,
      maxSteps: raytracerMat.uniforms.u_maxSteps.value,
      activeRect: activeViewportRect.toArray()
    })
  };
}

// ============================================================================
// 5. MAIN SIMULATION & GPU RAY-TRACING LOOP
// ============================================================================
const clock = new THREE.Clock();
let phaseSampleCounter = 0;
let lastPipelineStatusTime = 0;
let cachedPipelineText = '';
const lastCamPos = new THREE.Vector3(Infinity, Infinity, Infinity);
const lastCamQuat = new THREE.Quaternion();

function animate() {
  const rawNow = performance.now();
  const delta = Math.min(clock.getDelta(), 0.10);
  const activeScale = physicsState.isPaused ? 0.0 : physicsState.timeScale;
  const simDelta = delta * activeScale;
  const totalDtau = simDelta * 11.5;
  const subSteps = Math.max(4, Math.ceil(totalDtau / 0.018));
  const dtau = totalDtau > 0 ? totalDtau / subSteps : 0.0;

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

  // Only update 3D test-particle BufferGeometry when its overlay layer is actually visible
  if (overlays.geodesicGroup.visible) {
    const posThree = boyerLindquistToThree(
      geodesicState.r,
      geodesicState.theta,
      geodesicState.phi,
      invariants.a,
      VISUAL_SCALE
    );
    overlays.updateGeodesicVisuals(posThree, geodesicState.trailPoints);
  }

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

    viewProjMatrix.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    invViewProjMatrix.multiplyMatrices(camera.matrixWorld, camera.projectionMatrixInverse);
    raytracerMat.uniforms.u_camPos.value.copy(camera.position);
    if (isAdvancing) {
      raytracerMat.uniforms.u_time.value += simDelta;
    }

    if (camMoved) {
      uiController.syncInclinationFromCamera(invariants);
    }
    uiController.updateLiveFrameDOM(invariants, dtau, false);

    if (oscilloscopeDirty || renderedFrameCount % 2 === 0) {
      oscilloscope.render(physicsState, invariants, geodesicState);
      oscilloscopeDirty = false;
    }

    if (useBloomPipeline && composer) {
      composer.render();
    } else {
      renderer.render(scene, camera);
    }

    // Skip CSS2DRenderer DOM traversal completely unless 3D figure labels are toggled ON
    if (overlays.getAnnotationsVisible()) {
      labelRenderer.render(scene, camera);
    }

    if (isSoftwareGPU) {
      glCtx.flush();
    }

    const rawIntervalMs = rawNow - prevRenderedTimestamp;
    prevRenderedTimestamp = rawNow;

    if (prevLoopRendered && !document.hidden && renderedFrameCount > 3 && rawIntervalMs > 1.0) {
      const sampleMs = Math.min(rawIntervalMs, 1500.0);
      const alpha = sampleMs > rollingFrameMs ? 0.35 : 0.12;
      rollingFrameMs = rollingFrameMs * (1.0 - alpha) + sampleMs * alpha;

      // Immediate emergency step-down on lag spikes without waiting 30 frames
      if (
        !isSoftwareGPU &&
        physicsState.renderQuality === 'adaptive' &&
        sampleMs > 42.0 &&
        adaptiveTier < 4 &&
        !isUserOrbiting
      ) {
        applyRenderQuality(true);
      }
    }

    if (
      physicsState.renderQuality === 'adaptive' &&
      !isSoftwareGPU &&
      !isUserOrbiting &&
      renderedFrameCount > 4 &&
      renderedFrameCount % 12 === 0
    ) {
      applyRenderQuality(true);
    }

    if (domStatusPipeline && rawNow - lastPipelineStatusTime > 500) {
      lastPipelineStatusTime = rawNow;
      const estFps = Math.min(144, Math.max(1, Math.round(1000 / Math.max(6.9, rollingFrameMs))));
      const nextPipelineText = `GRRT: KERR-SCHILD · ${estFps} FPS`;
      if (nextPipelineText !== cachedPipelineText) {
        cachedPipelineText = nextPipelineText;
        domStatusPipeline.textContent = nextPipelineText;
      }
    }

    prevLoopRendered = true;
  } else {
    prevLoopRendered = false;
  }

  if (!isAdvancing && dirtyFramesLeft <= 0 && !camMoved) {
    setTimeout(() => requestAnimationFrame(animate), 120);
  } else if (isSoftwareGPU) {
    setTimeout(() => requestAnimationFrame(animate), 24);
  } else {
    requestAnimationFrame(animate);
  }
}

window.addEventListener('resize', () => {
  const w = window.innerWidth;
  const h = window.innerHeight;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  labelRenderer.setSize(w, h);
  oscilloscope.invalidateSize();
  currentDpr = -1;
  applyRenderQuality(true);
});

animate();
