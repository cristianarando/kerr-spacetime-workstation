/**
 * Workstation DOM Telemetry Readouts, Bidirectional Camera/Inclination Sync,
 * Preset Bindings, Manifold Decomposition Controller, and JSON State Exporter.
 */

import * as THREE from 'three';
import gsap from 'gsap';
import {
  clamp,
  computeBardeenShadow,
  evaluateCovariantMetricTensor,
  evaluateKretschmannScalar
} from '../physics/kerr-metric.js';
import {
  computePresetInitialConditions,
  resetGeodesicState
} from '../physics/geodesic-integrator.js';

const SUPERSCRIPTS = {
  '-': '⁻',
  '0': '⁰',
  '1': '¹',
  '2': '²',
  '3': '³',
  '4': '⁴',
  '5': '⁵',
  '6': '⁶',
  '7': '⁷',
  '8': '⁸',
  '9': '⁹'
};

export function formatSci(val, digits = 2) {
  if (!Number.isFinite(val) || val === 0) return '0.00';
  const exp = Math.floor(Math.log10(Math.abs(val)));
  if (exp >= -2 && exp <= 3) return val.toFixed(digits);
  const mant = (val / Math.pow(10, exp)).toFixed(digits);
  const expStr = String(exp)
    .split('')
    .map((ch) => SUPERSCRIPTS[ch] || ch)
    .join('');
  return `${mant}×10${expStr}`;
}

export const EMPIRICAL_CATALOG = {
  m87: { spin: 0.900, logMass: 9.813, inc: 78.0, mdot: 0.18 },
  sgra: { spin: 0.500, logMass: 6.618, inc: 68.0, mdot: 0.08 },
  cygx1: { spin: 0.998, logMass: 1.326, inc: 62.5, mdot: 0.65 },
  gw150914: { spin: 0.680, logMass: 1.792, inc: 75.0, mdot: 0.12 },
  schwarzschild: { spin: 0.000, logMass: 8.000, inc: 80.0, mdot: 0.20 }
};

export function initTelemetryAndControls({
  physicsState,
  geodesicState,
  getInvariants,
  syncAllWithPhysics,
  overlays,
  camera,
  controls,
  flushControlsMomentum,
  onQualityChange,
  onDocksVisibilityChange,
  onExportPNG
}) {
  const el = (id) => document.getElementById(id);

  // Cache hot-path DOM elements
  const domProperTime = el('status-proper-time');
  const domCoordTime = el('status-coord-time');
  const domDtau = el('status-dtau');
  const domHamErr = el('status-ham-err');
  const domPartR = el('readout-particle-r');
  const domLblPartR = el('lbl-part-r');
  const domTensorCoords = el('tensor-eval-coords');
  const domGtt = el('g-tt');
  const domGtphi = el('g-tphi');
  const domGphit = el('g-phit');
  const domGrr = el('g-rr');
  const domGthth = el('g-thth');
  const domGphiphi = el('g-phiphi');
  const domIncSlider = el('slider-inc');
  const domIncVal = el('val-inc');
  const domShadowReadout = el('readout-shadow');

  let preDecomposeState = null;
  let docksVisible = true;
  let lastLiveDomMs = -1000;
  const domTextCache = Object.create(null);
  const scratchOffset = new THREE.Vector3();

  function setTextIfChanged(key, node, nextVal) {
    if (node && domTextCache[key] !== nextVal) {
      domTextCache[key] = nextVal;
      node.textContent = nextVal;
    }
  }

  function updateStaticTelemetryDOM(invariants) {
    el('val-spin').textContent = invariants.a.toFixed(3);
    el('val-mass').textContent = `${formatSci(invariants.mSolar, 2)} M☉`;
    domIncVal.textContent = `${physicsState.inclinationDeg.toFixed(1)}°`;
    el('val-mdot').textContent = physicsState.mdot.toFixed(3);

    el('readout-rplus').textContent =
      `${invariants.rPlus.toFixed(4)} M (${formatSci(invariants.rPlus * invariants.rgKm, 2)} km)`;
    el('readout-rminus').textContent =
      `${invariants.rMinus.toFixed(4)} M (${formatSci(invariants.rMinus * invariants.rgKm, 2)} km)`;
    el('readout-rergo').textContent =
      `2.0000 M (${formatSci(2.0 * invariants.rgKm, 2)} km)`;
    el('readout-rph').textContent =
      `${invariants.rPhPro.toFixed(4)} M / ${invariants.rPhRetro.toFixed(4)} M`;
    el('readout-risco').textContent =
      `${invariants.rISCO.toFixed(4)} M (${formatSci(invariants.rISCO * invariants.rgKm, 2)} km)`;

    const sh = invariants.shadow;
    const shapeDesc = sh.asymmetryD > 0.04 ? `D-shift +${sh.centroidShift.toFixed(2)}M` : 'Symmetric';
    domShadowReadout.textContent = `${sh.meanRadius.toFixed(3)} M (${shapeDesc})`;

    el('readout-eta').textContent =
      `${(invariants.etaEff * 100).toFixed(2)}% (${invariants.etaEff.toFixed(4)} c²)`;
    el('readout-omegah').textContent = `${invariants.omegaH.toFixed(4)} c/M`;
    el('readout-kappa').textContent = `${invariants.kappa.toFixed(4)} c²/M`;
    el('readout-th').textContent = `${formatSci(invariants.hawkingTempK, 2)} K`;
    el('readout-pbz').textContent = `${formatSci(invariants.pBZErgS, 2)} erg/s`;
    el('readout-kretschmann').textContent = `${invariants.kretschmannHorizon.toFixed(3)} M⁻⁴`;
  }

  function updateLiveFrameDOM(invariants, effectiveDtau, force = false) {
    const now = performance.now();
    if (!force && now - lastLiveDomMs < 66.0) return;
    lastLiveDomMs = now;

    setTextIfChanged('tau', domProperTime, `${physicsState.properTimeTau.toFixed(2)} M`);
    setTextIfChanged('tCoord', domCoordTime, `${physicsState.coordTimeM.toFixed(2)} M`);
    if (effectiveDtau > 0 || force) {
      setTextIfChanged('dtau', domDtau, `${effectiveDtau.toFixed(4)} M`);
    }
    setTextIfChanged('hamErr', domHamErr, formatSci(geodesicState.hamiltonianErr, 2));

    if (docksVisible) {
      const r = Math.max(invariants.rPlus * 1.01, geodesicState.r);
      const th = geodesicState.theta;
      const g = evaluateCovariantMetricTensor(r, th, invariants.a);
      const fmt = (v) => (v >= 0 ? `+${v.toFixed(3)}` : v.toFixed(3));
      const gtphiStr = fmt(g.g_tphi);

      setTextIfChanged(
        'tCoords',
        domTensorCoords,
        `r = ${r.toFixed(2)}M, θ = ${((th * 180) / Math.PI).toFixed(0)}°`
      );
      setTextIfChanged('gtt', domGtt, fmt(g.g_tt));
      setTextIfChanged('gtphi', domGtphi, gtphiStr);
      setTextIfChanged('gphit', domGphit, gtphiStr);
      setTextIfChanged('grr', domGrr, fmt(g.g_rr));
      setTextIfChanged('gthth', domGthth, `+${g.g_thth.toFixed(2)}`);
      setTextIfChanged('gphiphi', domGphiphi, `+${g.g_phiphi.toFixed(2)}`);
      setTextIfChanged('partR', domPartR, `r = ${geodesicState.r.toFixed(2)} M`);
    }

    if (overlays.getAnnotationsVisible()) {
      setTextIfChanged('lblPartR', domLblPartR, `${geodesicState.r.toFixed(2)}M`);
    }
  }

  function syncInclinationFromCamera(invariants) {
    scratchOffset.copy(camera.position).sub(controls.target);
    const dist = scratchOffset.length();
    if (dist < 1e-4) return;
    const liveIncDeg = clamp(
      (Math.acos(clamp(Math.abs(scratchOffset.y) / dist, 0.0, 1.0)) * 180.0) / Math.PI,
      1.0,
      89.5
    );
    if (Math.abs(liveIncDeg - physicsState.inclinationDeg) > 0.15) {
      physicsState.inclinationDeg = liveIncDeg;
      if (domIncSlider) domIncSlider.value = liveIncDeg.toFixed(1);
      if (domIncVal) domIncVal.textContent = `${liveIncDeg.toFixed(1)}°`;
      if (invariants) {
        invariants.shadow = computeBardeenShadow(
          invariants.a,
          (liveIncDeg * Math.PI) / 180.0,
          invariants.sgn
        );
        invariants.bCrit = invariants.shadow.meanRadius;
        if (domShadowReadout) {
          const sh = invariants.shadow;
          const shapeDesc = sh.asymmetryD > 0.04 ? `D-shift +${sh.centroidShift.toFixed(2)}M` : 'Symmetric';
          domShadowReadout.textContent = `${sh.meanRadius.toFixed(3)} M (${shapeDesc})`;
        }
      }
    }
  }

  function setCameraInclinationPreservingAzimuth(deg, targetDist = null, animate = false) {
    physicsState.inclinationDeg = clamp(deg, 1.0, 89.5);
    if (domIncSlider) domIncSlider.value = physicsState.inclinationDeg.toFixed(1);

    const offset = camera.position.clone().sub(controls.target);
    const dist = targetDist ?? Math.max(6.0, offset.length());
    const azimuth = Math.atan2(offset.x, offset.z);
    const polarRad = THREE.MathUtils.degToRad(physicsState.inclinationDeg);
    const horiz = dist * Math.sin(polarRad);
    const nextPos = new THREE.Vector3(
      horiz * Math.sin(azimuth),
      dist * Math.cos(polarRad),
      horiz * Math.cos(azimuth)
    );

    if (animate) {
      gsap.killTweensOf(camera.position);
      gsap.killTweensOf(controls.target);
      controls.enableDamping = false;
      gsap.to(controls.target, { x: 0, y: 0, z: 0, duration: 1.05, ease: 'power3.inOut' });
      gsap.to(camera.position, {
        x: nextPos.x,
        y: nextPos.y,
        z: nextPos.z,
        duration: 1.05,
        ease: 'power3.inOut',
        onComplete: () => {
          controls.enableDamping = true;
          if (flushControlsMomentum) flushControlsMomentum();
        }
      });
    } else {
      gsap.killTweensOf(camera.position);
      gsap.killTweensOf(controls.target);
      controls.enableDamping = true;
      camera.position.copy(controls.target).add(nextPos);
      camera.lookAt(controls.target);
      if (flushControlsMomentum) flushControlsMomentum();
    }
    syncAllWithPhysics();
  }

  function syncGeodesicSlidersToDOM() {
    el('slider-r0').value = geodesicState.r0.toFixed(2);
    el('slider-lz').value = geodesicState.Lz.toFixed(2);
    el('slider-ecc').value = geodesicState.ecc.toFixed(2);
    el('val-r0').textContent = `${geodesicState.r0.toFixed(2)} M`;
    el('val-lz').textContent = `${geodesicState.Lz.toFixed(2)} M`;
    el('val-ecc').textContent = geodesicState.ecc.toFixed(2);
    el('orbit-regime-badge').textContent = geodesicState.status;
  }

  function enableGeodesicOverlayIfHidden() {
    if (!overlays.geodesicGroup.visible) {
      overlays.geodesicGroup.visible = true;
      el('toggle-geodesic').classList.add('active');
      overlays.refreshAnnotationVisibility();
    }
  }

  function applyOrbitPreset(presetKey, autoShowOrbit = true) {
    const preset = computePresetInitialConditions(presetKey, physicsState.spin, physicsState.prograde);
    physicsState.prograde = preset.prograde;
    el('btn-prograde').classList.toggle('active', physicsState.prograde > 0);
    el('btn-retrograde').classList.toggle('active', physicsState.prograde < 0);

    Object.assign(geodesicState, preset);
    resetGeodesicState(geodesicState, physicsState.spin, physicsState.prograde);
    syncGeodesicSlidersToDOM();
    syncAllWithPhysics();
    if (autoShowOrbit) enableGeodesicOverlayIfHidden();
  }

  // --- Wire Event Listeners ---

  // Target Catalog Selector
  el('select-target').addEventListener('change', (e) => {
    const p = EMPIRICAL_CATALOG[e.target.value];
    if (!p) return;
    physicsState.spin = p.spin;
    physicsState.logMassSolar = p.logMass;
    physicsState.mdot = p.mdot;

    el('slider-spin').value = p.spin;
    el('slider-mass').value = p.logMass;
    el('slider-mdot').value = p.mdot;

    setCameraInclinationPreservingAzimuth(p.inc, null, true);
    applyOrbitPreset(el('select-orbit-preset').value, false);
  });

  // Colormap Selector
  el('select-colormap').addEventListener('change', (e) => {
    physicsState.colormapMode = parseInt(e.target.value, 10);
    syncAllWithPhysics();
  });

  // Render Quality Selector
  el('select-quality').addEventListener('change', (e) => {
    physicsState.renderQuality = e.target.value;
    if (onQualityChange) onQualityChange(physicsState.renderQuality);
  });

  // Left Dock Metric Sliders
  el('slider-spin').addEventListener('input', (e) => {
    physicsState.spin = parseFloat(e.target.value);
    syncAllWithPhysics();
  });
  el('slider-mass').addEventListener('input', (e) => {
    physicsState.logMassSolar = parseFloat(e.target.value);
    syncAllWithPhysics();
  });
  el('slider-inc').addEventListener('input', (e) => {
    setCameraInclinationPreservingAzimuth(parseFloat(e.target.value), null, false);
  });
  el('slider-mdot').addEventListener('input', (e) => {
    physicsState.mdot = parseFloat(e.target.value);
    syncAllWithPhysics();
  });

  // Prograde / Retrograde Orientation
  el('btn-prograde').addEventListener('click', () => {
    physicsState.prograde = 1;
    el('btn-prograde').classList.add('active');
    el('btn-retrograde').classList.remove('active');
    syncAllWithPhysics();
  });
  el('btn-retrograde').addEventListener('click', () => {
    physicsState.prograde = -1;
    el('btn-retrograde').classList.add('active');
    el('btn-prograde').classList.remove('active');
    syncAllWithPhysics();
  });

  // Doppler Beaming Toggle
  const btnDoppler = el('btn-doppler');
  btnDoppler.addEventListener('click', () => {
    physicsState.dopplerEnabled = physicsState.dopplerEnabled > 0.5 ? 0.0 : 1.0;
    const on = physicsState.dopplerEnabled > 0.5;
    btnDoppler.classList.toggle('active', on);
    btnDoppler.textContent = on ? 'Enabled (g⁴)' : 'Intrinsic (g=1)';
    syncAllWithPhysics();
  });

  // Geodesic Controls
  el('select-orbit-preset').addEventListener('change', (e) => {
    applyOrbitPreset(e.target.value, true);
  });
  el('slider-r0').addEventListener('input', (e) => {
    geodesicState.preset = 'custom';
    geodesicState.r0 = parseFloat(e.target.value);
    el('val-r0').textContent = `${geodesicState.r0.toFixed(2)} M`;
  });
  el('slider-lz').addEventListener('input', (e) => {
    geodesicState.preset = 'custom';
    geodesicState.Lz = parseFloat(e.target.value);
    el('val-lz').textContent = `${geodesicState.Lz.toFixed(2)} M`;
  });
  el('slider-ecc').addEventListener('input', (e) => {
    geodesicState.preset = 'custom';
    geodesicState.ecc = parseFloat(e.target.value);
    el('val-ecc').textContent = geodesicState.ecc.toFixed(2);
  });
  el('slider-timescale').addEventListener('input', (e) => {
    physicsState.timeScale = parseFloat(e.target.value);
    el('val-timescale').textContent = `${physicsState.timeScale.toFixed(2)}×`;
  });

  el('btn-integrate-reset').addEventListener('click', () => {
    resetGeodesicState(geodesicState, physicsState.spin, physicsState.prograde);
    syncGeodesicSlidersToDOM();
    enableGeodesicOverlayIfHidden();
  });

  const btnPauseSim = el('btn-pause-sim');
  const togglePause = () => {
    physicsState.isPaused = !physicsState.isPaused;
    btnPauseSim.classList.toggle('active', physicsState.isPaused);
    btnPauseSim.textContent = physicsState.isPaused ? 'Resume τ,t' : 'Pause τ,t';
  };
  btnPauseSim.addEventListener('click', togglePause);

  // Manifold & Raytracing Layer Toggles
  const bindOverlayToggle = (btnId, obj3d) => {
    const btn = el(btnId);
    btn.addEventListener('click', () => {
      obj3d.visible = !obj3d.visible;
      btn.classList.toggle('active', obj3d.visible);
      overlays.refreshAnnotationVisibility();
    });
  };
  bindOverlayToggle('toggle-geodesic', overlays.geodesicGroup);
  bindOverlayToggle('toggle-ergosphere', overlays.ergosphereLayer);
  bindOverlayToggle('toggle-photon-sphere', overlays.criticalOrbitsLayer);
  bindOverlayToggle('toggle-flamm', overlays.flammLayer);

  el('toggle-disk').addEventListener('click', () => {
    physicsState.diskVisible = !physicsState.diskVisible;
    el('toggle-disk').classList.toggle('active', physicsState.diskVisible);
    syncAllWithPhysics();
  });

  el('toggle-jets').addEventListener('click', () => {
    physicsState.jetsVisible = !physicsState.jetsVisible;
    el('toggle-jets').classList.toggle('active', physicsState.jetsVisible);
    syncAllWithPhysics();
  });

  // Camera Presets
  document.querySelectorAll('.cam-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.cam-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      const mode = btn.dataset.cam;
      if (mode === 'default') setCameraInclinationPreservingAzimuth(78.0, 48.0, true);
      else if (mode === 'edge') setCameraInclinationPreservingAzimuth(87.0, 44.0, true);
      else if (mode === 'polar') setCameraInclinationPreservingAzimuth(6.0, 50.0, true);
      else if (mode === 'flamm') {
        if (!overlays.flammLayer.visible) {
          overlays.flammLayer.visible = true;
          el('toggle-flamm').classList.add('active');
        }
        gsap.killTweensOf(camera.position);
        gsap.killTweensOf(controls.target);
        controls.enableDamping = false;
        gsap.to(controls.target, { x: 0, y: -6.4, z: 0, duration: 1.15, ease: 'power3.inOut' });
        gsap.to(camera.position, {
          x: 24,
          y: -1.5,
          z: 28,
          duration: 1.15,
          ease: 'power3.inOut',
          onComplete: () => {
            controls.enableDamping = true;
            if (flushControlsMomentum) flushControlsMomentum();
          }
        });
      }
    });
  });

  // Annotations & Panels Toggles
  const btnAnnotations = el('btn-toggle-annotations');
  btnAnnotations.addEventListener('click', () => {
    const next = !overlays.getAnnotationsVisible();
    overlays.setAnnotationsVisible(next);
    btnAnnotations.classList.toggle('active', next);
    if (next) updateLiveFrameDOM(getInvariants(), 0.0, true);
  });

  const btnDocks = el('btn-toggle-docks');
  const leftDock = el('dock-left');
  const rightDock = el('dock-right');
  const toggleDocks = () => {
    docksVisible = !docksVisible;
    leftDock.classList.toggle('collapsed', !docksVisible);
    rightDock.classList.toggle('collapsed', !docksVisible);
    btnDocks.classList.toggle('active', docksVisible);
    if (docksVisible) updateLiveFrameDOM(getInvariants(), 0.0, true);
    if (onDocksVisibilityChange) onDocksVisibilityChange(docksVisible);
  };
  btnDocks.addEventListener('click', toggleDocks);

  // Decompose Manifold GSAP Inspector
  const btnDecompose = el('btn-decompose');
  const btnDecomposeLabel = el('btn-decompose-label');
  btnDecompose.addEventListener('click', () => {
    physicsState.isDecomposed = !physicsState.isDecomposed;
    btnDecompose.classList.toggle('active', physicsState.isDecomposed);
    btnDecomposeLabel.textContent = physicsState.isDecomposed ? 'Unify Manifold' : 'Decompose Manifold';

    if (physicsState.isDecomposed) {
      preDecomposeState = {
        ergo: overlays.ergosphereLayer.visible,
        rings: overlays.criticalOrbitsLayer.visible,
        flamm: overlays.flammLayer.visible,
        labels: overlays.getAnnotationsVisible()
      };
      overlays.decomposedHorizonLayer.visible = true;
      overlays.ergosphereLayer.visible = true;
      overlays.criticalOrbitsLayer.visible = true;
      overlays.flammLayer.visible = true;
      overlays.setAnnotationsVisible(true);
      el('toggle-ergosphere').classList.add('active');
      el('toggle-photon-sphere').classList.add('active');
      el('toggle-flamm').classList.add('active');
      btnAnnotations.classList.add('active');
    } else if (preDecomposeState) {
      overlays.setAnnotationsVisible(preDecomposeState.labels);
      btnAnnotations.classList.toggle('active', preDecomposeState.labels);
    }

    overlays.decomposables.forEach((layer, idx) => {
      const target = physicsState.isDecomposed ? layer.userData.decomposedPos : layer.userData.unifiedPos;
      gsap.killTweensOf(layer.position);
      gsap.to(layer.position, {
        x: target.x,
        y: target.y,
        z: target.z,
        duration: 1.15,
        delay: idx * 0.04,
        ease: 'power3.inOut',
        onComplete: () => {
          if (!physicsState.isDecomposed && idx === overlays.decomposables.length - 1 && preDecomposeState) {
            overlays.decomposedHorizonLayer.visible = false;
            overlays.ergosphereLayer.visible = preDecomposeState.ergo;
            overlays.criticalOrbitsLayer.visible = preDecomposeState.rings;
            overlays.flammLayer.visible = preDecomposeState.flamm;
            el('toggle-ergosphere').classList.toggle('active', preDecomposeState.ergo);
            el('toggle-photon-sphere').classList.toggle('active', preDecomposeState.rings);
            el('toggle-flamm').classList.toggle('active', preDecomposeState.flamm);
            overlays.refreshAnnotationVisibility();
          }
        }
      });
    });
  });

  // Export High-Resolution PNG Render
  const btnExportPng = el('btn-export-png');
  if (btnExportPng && onExportPNG) {
    btnExportPng.addEventListener('click', () => {
      const targetName = el('select-target')?.value || 'kerr';
      const cmap = el('select-colormap')?.value || '1';
      onExportPNG(`kerr-${targetName}-map${cmap}.png`);
    });
  }

  // Export Exact State & Metric Tensor JSON
  el('btn-export-json').addEventListener('click', async () => {
    const invariants = getInvariants();
    const g = evaluateCovariantMetricTensor(geodesicState.r, geodesicState.theta, invariants.a);
    const payload = {
      metric: 'Kerr (Outgoing Kerr-Schild / Boyer-Lindquist)',
      signature: '(-,+,+,+)',
      units: 'G = c = 1',
      parameters: {
        spin_a_star: invariants.a,
        mass_solar: invariants.mSolar,
        inclination_deg: physicsState.inclinationDeg,
        accretion_rate_eddington: physicsState.mdot,
        disk_orientation: physicsState.prograde > 0 ? 'prograde' : 'retrograde'
      },
      horizons_and_invariants: {
        r_plus_M: invariants.rPlus,
        r_minus_M: invariants.rMinus,
        r_ISCO_M: invariants.rISCO,
        r_photon_prograde_M: invariants.rPhPro,
        r_photon_retrograde_M: invariants.rPhRetro,
        bardeen_shadow: invariants.shadow,
        radiative_efficiency_eta: invariants.etaEff,
        horizon_angular_velocity_omegaH: invariants.omegaH,
        surface_gravity_kappa: invariants.kappa,
        hawking_temperature_K: invariants.hawkingTempK,
        kretschmann_horizon_M_minus_4: invariants.kretschmannHorizon,
        blandford_znajek_erg_s: invariants.pBZErgS
      },
      instantaneous_metric_tensor_covariant: g,
      geodesic_particle_state: {
        proper_time_tau_M: physicsState.properTimeTau,
        coord_time_t_M: physicsState.coordTimeM,
        r_M: geodesicState.r,
        theta_rad: geodesicState.theta,
        phi_rad: geodesicState.phi,
        pr: geodesicState.pr,
        ptheta: geodesicState.ptheta,
        Lz_M: geodesicState.L,
        E_specific: geodesicState.E,
        carter_Q: geodesicState.carterQ,
        hamiltonian_violation: geodesicState.hamiltonianErr
      }
    };

    const jsonText = JSON.stringify(payload, null, 2);
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(jsonText);
      } else {
        throw new Error('Clipboard API unavailable');
      }
    } catch {
      const ta = document.createElement('textarea');
      ta.value = jsonText;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      document.body.removeChild(ta);
    }

    const toast = el('sci-toast');
    toast.style.opacity = '1';
    setTimeout(() => {
      toast.style.opacity = '0';
    }, 2200);
  });

  // Keyboard shortcuts: H hides/shows side panels, Space pauses proper time
  window.addEventListener('keydown', (e) => {
    const tag = (e.target && e.target.tagName) || '';
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
    if (e.key === 'h' || e.key === 'H') {
      toggleDocks();
    } else if (e.code === 'Space') {
      e.preventDefault();
      togglePause();
    }
  });

  return {
    updateStaticTelemetryDOM,
    updateLiveFrameDOM,
    syncInclinationFromCamera,
    syncGeodesicSlidersToDOM
  };
}
