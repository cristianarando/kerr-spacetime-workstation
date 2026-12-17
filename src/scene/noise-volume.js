/**
 * Pre-baked Seamless 64x64x64 3D Turbulence Volume Texture (RGBA8, Hardware Trilinear + Repeat).
 *
 * Eliminates hundreds of per-pixel procedural 3D lattice hash/FBM evaluations in GLSL ALU
 * by packing four tileable multi-octave 3D noise channels into a 1 MB WebGL2 Data3DTexture:
 *   - R: 3-octave seamless MRI spiral filament FBM (periods 8, 16, 32)
 *   - G: Pre-shaped localized magnetic flux-eruption hotspot field (cubed contrast)
 *   - B: 2-octave differential Keplerian shear FBM (periods 8, 16)
 *   - A: 2-octave helical polar jet synchrotron filament FBM (periods 8, 16)
 */

import * as THREE from 'three';

function createMulberry32(seed) {
  let a = seed >>> 0;
  return function nextRand() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function buildPeriodicLattice(period, rand) {
  const len = period * period * period;
  const grid = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    grid[i] = rand();
  }
  return grid;
}

/**
 * Evaluates a periodic 3D value-noise lattice of size `period^3` across an `N^3` volume
 * using separable outer-loop Z/Y interpolation for < 3 ms startup generation.
 */
function accumulateOctave(outBuf, size, period, weight, rand) {
  const grid = buildPeriodicLattice(period, rand);
  const mask = period - 1;
  const p2 = period * period;

  const idx0 = new Int32Array(size);
  const idx1 = new Int32Array(size);
  const frac = new Float32Array(size);

  for (let i = 0; i < size; i++) {
    const coord = (i * period) / size;
    const c0 = Math.floor(coord) & mask;
    const f = coord - Math.floor(coord);
    idx0[i] = c0;
    idx1[i] = (c0 + 1) & mask;
    frac[i] = f * f * (3.0 - 2.0 * f);
  }

  const rowY0 = new Float32Array(period);
  const rowY1 = new Float32Array(period);
  const rowX = new Float32Array(period);

  let ptr = 0;
  for (let z = 0; z < size; z++) {
    const z0 = idx0[z] * p2;
    const z1 = idx1[z] * p2;
    const wz = frac[z];

    for (let y = 0; y < size; y++) {
      const y0 = idx0[y] * period;
      const y1 = idx1[y] * period;
      const wy = frac[y];

      for (let gx = 0; gx < period; gx++) {
        const v00 = grid[z0 + y0 + gx];
        const v10 = grid[z1 + y0 + gx];
        const v01 = grid[z0 + y1 + gx];
        const v11 = grid[z1 + y1 + gx];
        rowY0[gx] = v00 + (v10 - v00) * wz;
        rowY1[gx] = v01 + (v11 - v01) * wz;
        rowX[gx] = rowY0[gx] + (rowY1[gx] - rowY0[gx]) * wy;
      }

      for (let x = 0; x < size; x++) {
        const vx0 = rowX[idx0[x]];
        const vx1 = rowX[idx1[x]];
        outBuf[ptr++] += weight * (vx0 + (vx1 - vx0) * frac[x]);
      }
    }
  }
}

export function createTurbulenceVolumeTexture(size = 64) {
  const voxelCount = size * size * size;
  const rand = createMulberry32(0x5f3759df);

  const chSpiral = new Float32Array(voxelCount);
  accumulateOctave(chSpiral, size, 8, 0.54, rand);
  accumulateOctave(chSpiral, size, 16, 0.29, rand);
  accumulateOctave(chSpiral, size, 32, 0.17, rand);

  const chHotspotRaw = new Float32Array(voxelCount);
  accumulateOctave(chHotspotRaw, size, 8, 0.35, rand);
  accumulateOctave(chHotspotRaw, size, 16, 0.42, rand);
  accumulateOctave(chHotspotRaw, size, 32, 0.23, rand);

  const chShear = new Float32Array(voxelCount);
  accumulateOctave(chShear, size, 8, 0.60, rand);
  accumulateOctave(chShear, size, 16, 0.40, rand);

  const chJet = new Float32Array(voxelCount);
  accumulateOctave(chJet, size, 8, 0.64, rand);
  accumulateOctave(chJet, size, 16, 0.36, rand);

  const data = new Uint8Array(voxelCount * 4);
  for (let i = 0; i < voxelCount; i++) {
    const base = i * 4;
    const s = Math.min(1.0, Math.max(0.0, chSpiral[i]));
    const hNorm = Math.min(1.0, Math.max(0.0, (chHotspotRaw[i] - 0.37) * 2.35));
    const hCubed = hNorm * hNorm * hNorm;
    const sh = Math.min(1.0, Math.max(0.0, chShear[i]));
    const jt = Math.min(1.0, Math.max(0.0, chJet[i]));

    data[base] = (s * 255.0 + 0.5) | 0;
    data[base + 1] = (hCubed * 255.0 + 0.5) | 0;
    data[base + 2] = (sh * 255.0 + 0.5) | 0;
    data[base + 3] = (jt * 255.0 + 0.5) | 0;
  }

  const tex3D = new THREE.Data3DTexture(data, size, size, size);
  tex3D.format = THREE.RGBAFormat;
  tex3D.type = THREE.UnsignedByteType;
  tex3D.minFilter = THREE.LinearFilter;
  tex3D.magFilter = THREE.LinearFilter;
  tex3D.wrapS = THREE.RepeatWrapping;
  tex3D.wrapT = THREE.RepeatWrapping;
  tex3D.wrapR = THREE.RepeatWrapping;
  tex3D.generateMipmaps = false;
  tex3D.unpackAlignment = 1;
  tex3D.needsUpdate = true;

  return tex3D;
}
