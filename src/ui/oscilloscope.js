/**
 * HiDPI 2D Effective Potential V_eff(r/M) & Symplectic Phase-Space Oscilloscope.
 */

import { clamp } from '../physics/kerr-metric.js';
import { kerrEffectivePotential } from '../physics/geodesic-integrator.js';

export function createOscilloscope(canvas) {
  const ctx = canvas.getContext('2d');
  let cssWidth = 310;
  let cssHeight = 156;
  let sizeDirty = true;

  function resize() {
    sizeDirty = false;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    if (rect.width > 10 && rect.height > 10) {
      cssWidth = rect.width;
      cssHeight = rect.height;
    }
    const targetW = Math.round(cssWidth * dpr);
    const targetH = Math.round(cssHeight * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function invalidateSize() {
    sizeDirty = true;
  }

  if (typeof ResizeObserver !== 'undefined') {
    const ro = new ResizeObserver(() => {
      sizeDirty = true;
    });
    ro.observe(canvas);
  }

  function render(physicsState, invariants, geodesicState) {
    if (sizeDirty) resize();

    const w = cssWidth;
    const h = cssHeight;
    ctx.clearRect(0, 0, w, h);

    const padL = 36;
    const padR = 10;
    const padT = 10;
    const padB = 22;
    const plotW = Math.max(40, w - padL - padR);
    const plotH = Math.max(40, h - padT - padB);
    const splitY = padT + plotH * 0.56;

    // Gridlines
    ctx.strokeStyle = '#151923';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 5; i++) {
      const x = padL + (i / 5) * plotW;
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, h - padB);
      ctx.stroke();
    }

    const rMin = 1.0;
    const rMax = 20.0;
    const mapX = (r) => padL + ((r - rMin) / (rMax - rMin)) * plotW;

    // --- TOP SUBPLOT: Exact Kerr V_eff(r/M) & Specific Energy Level ---
    const energyLevel = 0.5 * (geodesicState.E * geodesicState.E - 1.0);
    const vMin = -0.16;
    const vMax = Math.max(0.06, energyLevel + 0.025);
    const mapYv = (v) => padT + (1.0 - (v - vMin) / (vMax - vMin)) * (splitY - padT - 6);

    // Zero reference line
    const yZero = mapYv(0.0);
    ctx.strokeStyle = '#252b38';
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(padL, yZero);
    ctx.lineTo(w - padR, yZero);
    ctx.stroke();

    // Dashed amber horizontal line for specific energy level E_eff = (E^2 - 1) / 2
    const yEnergy = clamp(mapYv(energyLevel), padT + 2, splitY - 6);
    ctx.strokeStyle = 'rgba(245, 158, 11, 0.85)';
    ctx.lineWidth = 1.1;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(padL, yEnergy);
    ctx.lineTo(w - padR, yEnergy);
    ctx.stroke();
    ctx.setLineDash([]);

    // V_eff(r) curve
    ctx.strokeStyle = '#e2e8f0';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    let started = false;
    for (let px = 0; px <= plotW; px += 1.5) {
      const r = rMin + (px / plotW) * (rMax - rMin);
      if (r <= invariants.rPlus * 1.02) continue;
      const v = kerrEffectivePotential(r, invariants.a, geodesicState.E, geodesicState.Lz, physicsState.prograde);
      const py = mapYv(v);
      if (py < padT - 12 || py > splitY + 8) {
        started = false;
        continue;
      }
      const pyClamped = clamp(py, padT + 1, splitY - 5);
      if (!started) {
        ctx.moveTo(padL + px, pyClamped);
        started = true;
      } else {
        ctx.lineTo(padL + px, pyClamped);
      }
    }
    ctx.stroke();

    // --- BOTTOM SUBPLOT: Radial Phase Portrait (r/M, dr/dtau) ---
    const topBot = splitY + 6;
    const botBot = h - padB;
    let vrScale = 0.28;
    for (let i = 0; i < geodesicState.phaseHistory.length; i++) {
      vrScale = Math.max(vrScale, Math.abs(geodesicState.phaseHistory[i].vr) * 1.25);
    }
    const mapYvr = (vr) => topBot + (0.5 - vr / (2.0 * vrScale)) * (botBot - topBot);

    const yVrZero = mapYvr(0.0);
    ctx.strokeStyle = '#252b38';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, yVrZero);
    ctx.lineTo(w - padR, yVrZero);
    ctx.stroke();

    // Accumulated phase portrait trajectory
    const hist = geodesicState.phaseHistory;
    if (hist.length > 1) {
      ctx.strokeStyle = 'rgba(96, 165, 250, 0.72)';
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      for (let i = 0; i < hist.length; i++) {
        const hx = clamp(mapX(hist[i].r), padL, w - padR);
        const hy = clamp(mapYvr(hist[i].vr), topBot + 2, botBot - 2);
        if (i === 0) ctx.moveTo(hx, hy);
        else ctx.lineTo(hx, hy);
      }
      ctx.stroke();
    }

    // Horizon r_+ and r_ISCO vertical markers across both subplots
    const xH = clamp(mapX(invariants.rPlus), padL, w - padR);
    ctx.strokeStyle = '#f87171';
    ctx.lineWidth = 1.15;
    ctx.beginPath();
    ctx.moveTo(xH, padT);
    ctx.lineTo(xH, h - padB);
    ctx.stroke();

    const xI = clamp(mapX(invariants.rISCO), padL, w - padR);
    ctx.strokeStyle = '#60a5fa';
    ctx.lineWidth = 1.05;
    ctx.beginPath();
    ctx.moveTo(xI, padT);
    ctx.lineTo(xI, h - padB);
    ctx.stroke();

    // Live particle markers on V_eff, Energy line, and Phase Portrait
    const partX = clamp(mapX(geodesicState.r), padL, w - padR);
    const partV = kerrEffectivePotential(
      Math.max(invariants.rPlus * 1.02, geodesicState.r),
      invariants.a,
      geodesicState.E,
      geodesicState.Lz,
      physicsState.prograde
    );
    const partYv = clamp(mapYv(partV), padT + 2, splitY - 6);
    const partYvr = clamp(mapYvr(geodesicState.vr), topBot + 3, botBot - 3);

    // Subtle vertical kinetic-gap connector between V_eff and Energy level
    ctx.strokeStyle = 'rgba(245, 158, 11, 0.45)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(partX, partYv);
    ctx.lineTo(partX, yEnergy);
    ctx.stroke();

    ctx.fillStyle = '#f59e0b';
    ctx.beginPath();
    ctx.arc(partX, yEnergy, 2.5, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = '#f8fafc';
    ctx.beginPath();
    ctx.arc(partX, partYv, 3.2, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = '#60a5fa';
    ctx.beginPath();
    ctx.arc(partX, partYvr, 3.2, 0, Math.PI * 2);
    ctx.fill();

    // Subplot frames & crisp labels
    ctx.strokeStyle = '#252b38';
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, padT, plotW, splitY - padT - 4);
    ctx.strokeRect(padL, splitY + 4, plotW, h - padB - splitY - 4);

    ctx.fillStyle = '#94a3b8';
    ctx.font = '9.5px "JetBrains Mono", monospace';
    ctx.fillText('V_eff', 3, padT + 12);
    ctx.fillText('dr/dτ', 3, splitY + 18);

    for (let rTick = 2; rTick <= 20; rTick += 4) {
      const tx = mapX(rTick);
      ctx.fillText(`${rTick}M`, tx - 8, h - 6);
    }
  }

  return { resize, invalidateSize, render };
}
