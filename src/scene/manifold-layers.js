/**
 * Optional Analytical 3D Spacetime Manifold Overlays & CSS2D Annotations:
 *   - Test particle geodesic sphere & faded orbital trajectory line
 *   - Kerr static limit / ergosphere wireframe surface r_ergo(theta)
 *   - Exact critical circular orbit reference rings (r_ISCO, r_ph+, r_ph-)
 *   - Exact equatorial isometric Flamm embedding surface (from numerical quadrature)
 *   - Decomposable topological horizon inspection meshes (r_+, r_-, ring singularity)
 *
 * All wireframe / educational overlays default to OFF for a pure photorealistic initial view.
 */

import * as THREE from 'three';
import { CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { ergosphereVertexShader, ergosphereFragmentShader } from '../shaders/manifold-overlays.glsl.js';
import { computeFlammEmbeddingProfile } from '../physics/kerr-metric.js';

function createCircleRing(segments = 192, color = 0x60a5fa, opacity = 0.85) {
  const pts = [];
  for (let i = 0; i < segments; i++) {
    const theta = (i / segments) * Math.PI * 2.0;
    pts.push(new THREE.Vector3(Math.cos(theta), 0.0, Math.sin(theta)));
  }
  const geo = new THREE.BufferGeometry().setFromPoints(pts);
  const mat = new THREE.LineBasicMaterial({ color, transparent: true, opacity });
  return new THREE.LineLoop(geo, mat);
}

export function createManifoldOverlays({ scene, labelRenderer, visualScale, initialState }) {
  const blackHoleSystem = new THREE.Group();
  scene.add(blackHoleSystem);

  const decomposableLayers = [];
  function registerLayer(group, unifiedPos, decomposedPos) {
    group.userData.unifiedPos = unifiedPos.clone();
    group.userData.decomposedPos = decomposedPos.clone();
    group.position.copy(unifiedPos);
    decomposableLayers.push(group);
  }

  // 1. Decomposed Horizon Inspection Layer (hidden during normal GRRT view, shown on Decompose)
  const decomposedHorizonLayer = new THREE.Group();
  decomposedHorizonLayer.visible = false;
  blackHoleSystem.add(decomposedHorizonLayer);
  registerLayer(decomposedHorizonLayer, new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, 8.2, 0));

  const outerHorizonMesh = new THREE.Mesh(
    new THREE.SphereGeometry(1.0, 48, 48),
    new THREE.MeshBasicMaterial({ color: 0x050608 })
  );
  decomposedHorizonLayer.add(outerHorizonMesh);

  const outerHorizonWire = new THREE.Mesh(
    new THREE.SphereGeometry(1.004, 24, 18),
    new THREE.MeshBasicMaterial({ color: 0x94a3b8, wireframe: true, transparent: true, opacity: 0.28 })
  );
  decomposedHorizonLayer.add(outerHorizonWire);

  const cauchyHorizonMesh = new THREE.Mesh(
    new THREE.SphereGeometry(1.0, 24, 24),
    new THREE.MeshBasicMaterial({ color: 0xf87171, wireframe: true, transparent: true, opacity: 0.36 })
  );
  decomposedHorizonLayer.add(cauchyHorizonMesh);

  const ringSingularityMesh = new THREE.Mesh(
    new THREE.TorusGeometry(1.0, 0.03, 12, 64),
    new THREE.MeshBasicMaterial({ color: 0xf8fafc })
  );
  ringSingularityMesh.rotation.x = Math.PI / 2;
  decomposedHorizonLayer.add(ringSingularityMesh);

  // 2. Ergosphere Static Limit Surface r_ergo(theta) — OFF by default
  const ergosphereLayer = new THREE.Group();
  ergosphereLayer.visible = false;
  blackHoleSystem.add(ergosphereLayer);
  registerLayer(ergosphereLayer, new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, 4.2, 0));

  const ergosphereMat = new THREE.ShaderMaterial({
    vertexShader: ergosphereVertexShader,
    fragmentShader: ergosphereFragmentShader,
    uniforms: {
      u_spin: { value: initialState.spin },
      u_scale: { value: visualScale }
    },
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide
  });
  const ergosphereMesh = new THREE.Mesh(new THREE.SphereGeometry(1.0, 64, 48), ergosphereMat);
  ergosphereLayer.add(ergosphereMesh);

  // 3. Critical Circular Reference Rings (ISCO, r_ph+, r_ph-) — OFF by default
  const criticalOrbitsLayer = new THREE.Group();
  criticalOrbitsLayer.visible = false;
  blackHoleSystem.add(criticalOrbitsLayer);
  registerLayer(criticalOrbitsLayer, new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, -3.5, 0));

  const iscoRingMesh = createCircleRing(192, 0x60a5fa, 0.85);
  criticalOrbitsLayer.add(iscoRingMesh);

  const photonProRingMesh = createCircleRing(192, 0xf59e0b, 0.82);
  criticalOrbitsLayer.add(photonProRingMesh);

  const photonRetroRingMesh = createCircleRing(192, 0x94a3b8, 0.42);
  criticalOrbitsLayer.add(photonRetroRingMesh);

  // 4. Test Particle Geodesic & Faded Orbital Trail — OFF by default
  const geodesicGroup = new THREE.Group();
  geodesicGroup.visible = false;
  blackHoleSystem.add(geodesicGroup);

  const testParticleMesh = new THREE.Mesh(
    new THREE.SphereGeometry(0.16, 20, 20),
    new THREE.MeshBasicMaterial({ color: 0xf8fafc })
  );
  geodesicGroup.add(testParticleMesh);

  const maxTrailLength = 520;
  const trailPositions = new Float32Array(maxTrailLength * 3);
  const trailColors = new Float32Array(maxTrailLength * 3);
  const trailGeo = new THREE.BufferGeometry();
  trailGeo.setAttribute('position', new THREE.BufferAttribute(trailPositions, 3));
  trailGeo.setAttribute('color', new THREE.BufferAttribute(trailColors, 3));
  trailGeo.setDrawRange(0, 0);

  const trailLine = new THREE.Line(
    trailGeo,
    new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.92
    })
  );
  trailLine.frustumCulled = false;
  geodesicGroup.add(trailLine);

  // 5. Isometric Kerr Equatorial Flamm Embedding Paraboloid — OFF by default
  const flammLayer = new THREE.Group();
  flammLayer.visible = false;
  scene.add(flammLayer);
  registerLayer(flammLayer, new THREE.Vector3(0, -6.4, 0), new THREE.Vector3(0, -11.2, 0));

  const polarGrid = new THREE.PolarGridHelper(28, 12, 8, 64, 0x2e3545, 0x171b24);
  polarGrid.position.y = 0.0;
  flammLayer.add(polarGrid);

  const radialSteps = 64;
  const angularSteps = 64;
  const flammVertexCount = (radialSteps + 1) * (angularSteps + 1);
  const flammPositions = new Float32Array(flammVertexCount * 3);
  const flammIndices = [];

  for (let ir = 0; ir < radialSteps; ir++) {
    for (let ip = 0; ip < angularSteps; ip++) {
      const aIdx = ir * (angularSteps + 1) + ip;
      const bIdx = (ir + 1) * (angularSteps + 1) + ip;
      const cIdx = (ir + 1) * (angularSteps + 1) + (ip + 1);
      const dIdx = ir * (angularSteps + 1) + (ip + 1);
      flammIndices.push(aIdx, bIdx, dIdx);
      flammIndices.push(bIdx, cIdx, dIdx);
    }
  }

  const flammGeo = new THREE.BufferGeometry();
  flammGeo.setAttribute('position', new THREE.BufferAttribute(flammPositions, 3));
  flammGeo.setIndex(flammIndices);

  const flammMesh = new THREE.Mesh(
    flammGeo,
    new THREE.MeshBasicMaterial({
      color: 0x64748b,
      wireframe: true,
      transparent: true,
      opacity: 0.28
    })
  );
  flammLayer.add(flammMesh);

  function updateFlammGeometry(a, rPlus) {
    const profile = computeFlammEmbeddingProfile(a, rPlus, 18.0, radialSteps);
    const posAttr = flammGeo.attributes.position;
    let ptr = 0;
    for (let ir = 0; ir <= radialSteps; ir++) {
      const { rc, z } = profile[ir];
      const rVis = rc * visualScale;
      // Scale embedding depth smoothly for comfortable viewport framing while preserving true throat slope
      const yVis = Math.max(-16.0, z * 0.42 * visualScale);
      for (let ip = 0; ip <= angularSteps; ip++) {
        const phi = (ip / angularSteps) * Math.PI * 2.0;
        posAttr.setXYZ(ptr++, rVis * Math.cos(phi), yVis, rVis * Math.sin(phi));
      }
    }
    posAttr.needsUpdate = true;
    flammGeo.computeBoundingSphere();
  }

  // 6. CSS2D LaTeX Figure Annotations — OFF by default
  const annotationEntries = [];
  let annotationsVisible = false;

  function createFigureAnnotation({ parent, offset, leftSide, htmlContent, requireGeodesic = false }) {
    const root = document.createElement('div');
    root.className = 'latex-annotation';
    root.style.opacity = '0';

    const anchor = document.createElement('div');
    anchor.className = 'latex-anchor';

    const leader = document.createElement('div');
    leader.className = `latex-leader ${leftSide ? 'left-side' : ''}`;

    const tag = document.createElement('div');
    tag.className = `latex-tag ${leftSide ? 'left-side' : ''}`;
    tag.innerHTML = htmlContent;

    root.appendChild(anchor);
    root.appendChild(leader);
    root.appendChild(tag);

    labelRenderer.domElement.appendChild(root);

    const obj = new CSS2DObject(root);
    obj.position.copy(offset);
    parent.add(obj);
    annotationEntries.push({ root, obj, requireGeodesic });
    return obj;
  }

  const labelHorizon = createFigureAnnotation({
    parent: decomposedHorizonLayer,
    offset: new THREE.Vector3(0, 2.5, 0),
    leftSide: true,
    htmlContent: `<span class="math-serif italic">r</span><sub>+</sub> = <span id="lbl-rplus" class="mono-num">1.44M</span>`
  });

  const labelErgo = createFigureAnnotation({
    parent: ergosphereLayer,
    offset: new THREE.Vector3(-3.2, 0.2, 0),
    leftSide: true,
    htmlContent: `<span class="math-serif italic">r</span><sub>ergo</sub>(π/2) = <span class="mono-num">2.00M</span>`
  });

  const labelISCO = createFigureAnnotation({
    parent: criticalOrbitsLayer,
    offset: new THREE.Vector3(3.8, 0.3, 0),
    leftSide: false,
    htmlContent: `<span class="math-serif italic">r</span><sub>ISCO</sub> = <span id="lbl-risco" class="mono-num text-blue">2.32M</span>`
  });

  createFigureAnnotation({
    parent: testParticleMesh,
    offset: new THREE.Vector3(0, 0.45, 0),
    leftSide: false,
    requireGeodesic: true,
    htmlContent: `<span class="math-serif italic">x</span><sup>μ</sup>(τ): <span id="lbl-part-r" class="mono-num">8.50M</span>`
  });

  function refreshAnnotationVisibility() {
    annotationEntries.forEach(({ root, requireGeodesic }) => {
      const show = annotationsVisible && (!requireGeodesic || geodesicGroup.visible);
      root.style.opacity = show ? '1' : '0';
    });
  }

  function setAnnotationsVisible(visible) {
    annotationsVisible = Boolean(visible);
    refreshAnnotationVisibility();
  }

  function syncWithPhysics(invariants) {
    const rPlusVis = invariants.rPlus * visualScale;
    const rMinusVis = Math.max(0.08, invariants.rMinus * visualScale);
    const rSingVis = Math.max(0.04, invariants.a * visualScale);

    outerHorizonMesh.scale.setScalar(rPlusVis);
    outerHorizonWire.scale.setScalar(rPlusVis);
    cauchyHorizonMesh.scale.setScalar(rMinusVis);
    ringSingularityMesh.scale.setScalar(rSingVis);

    iscoRingMesh.scale.setScalar(invariants.rISCO * visualScale);
    const rPhActive = invariants.sgn > 0 ? invariants.rPhPro : invariants.rPhRetro;
    const rPhOpp = invariants.sgn > 0 ? invariants.rPhRetro : invariants.rPhPro;
    photonProRingMesh.scale.setScalar(rPhActive * visualScale);
    photonRetroRingMesh.scale.setScalar(rPhOpp * visualScale);

    ergosphereMat.uniforms.u_spin.value = invariants.a;
    updateFlammGeometry(invariants.a, invariants.rPlus);

    const lblRplus = document.getElementById('lbl-rplus');
    if (lblRplus) lblRplus.textContent = `${invariants.rPlus.toFixed(2)}M`;
    const lblRisco = document.getElementById('lbl-risco');
    if (lblRisco) lblRisco.textContent = `${invariants.rISCO.toFixed(2)}M`;

    labelHorizon.position.set(0, rPlusVis + 0.55, 0);
    labelErgo.position.set(-2.0 * visualScale, 0.25, 0);
    labelISCO.position.set(invariants.rISCO * visualScale, 0.35, 0);
  }

  function updateGeodesicVisuals(posThree, trailPoints) {
    testParticleMesh.position.set(posThree[0], posThree[1], posThree[2]);

    const count = Math.min(trailPoints.length, maxTrailLength);
    if (count < 2) {
      trailGeo.setDrawRange(0, 0);
      return;
    }

    for (let i = 0; i < count; i++) {
      const pt = trailPoints[i];
      trailPositions[i * 3] = pt[0];
      trailPositions[i * 3 + 1] = pt[1];
      trailPositions[i * 3 + 2] = pt[2];

      // Smooth fade from subtle steel slate at tail to crisp bright cyan-white at particle head
      const t = i / (count - 1);
      const fade = 0.14 + 0.86 * t * t;
      trailColors[i * 3] = fade * 0.52 + t * 0.45;
      trailColors[i * 3 + 1] = fade * 0.72 + t * 0.25;
      trailColors[i * 3 + 2] = fade * 1.00;
    }

    trailGeo.attributes.position.needsUpdate = true;
    trailGeo.attributes.color.needsUpdate = true;
    trailGeo.setDrawRange(0, count);
  }

  return {
    blackHoleSystem,
    decomposables: decomposableLayers,
    decomposedHorizonLayer,
    ergosphereLayer,
    criticalOrbitsLayer,
    geodesicGroup,
    flammLayer,
    syncWithPhysics,
    updateGeodesicVisuals,
    setAnnotationsVisible,
    refreshAnnotationVisibility,
    getAnnotationsVisible: () => annotationsVisible
  };
}
