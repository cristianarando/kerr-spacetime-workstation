# Kerr Spacetime Workstation — General Relativistic Ray-Tracing & Geodesic Workbench

Interactive WebGL 2.0 (`GLSL3`) **General Relativistic Ray-Tracing (GRRT)** and **3D Hamiltonian Geodesic Workstation** for rotating Kerr black holes, built with Three.js, modular native ES6 JavaScript, and zero-dependency Vanilla CSS (no bundler required).

---

## Key Capabilities & Physics Engine

### 1. GPU Outgoing Kerr-Schild Null-Geodesic Ray-Tracer (WebGL 2.0 `GLSL3`)
- **Per-Pixel Null Geodesics**: Integrates backward null geodesics in **Outgoing Kerr-Schild** coordinates directly on the GPU, avoiding the Boyer-Lindquist coordinate singularity at the event horizon (`r_+`) while capturing asymmetric **Bardeen (1973)** shadow deformation, prograde/retrograde photon rings, primary and secondary lensed Einstein arches, and azimuthally seamless dual-phase MRI turbulence.
- **Page & Thorne (1974) Accretion Disk & Covariant Beaming**: Evaluates the exact relativistic thin-disk radiative flux profile (`F(r)` vanishing cleanly at `r_ISCO`), full covariant redshift factor `g`, and Liouville intensity scaling `I_obs = g^4 I_em` (Doppler blueshift on the approaching side, gravitational redshift on the receding side), alongside optional Blandford-Znajek (`P_BZ`) polar jet filaments.
- **HDR Post-Processing & Depth Sync**: Renders into a `HalfFloatType` `EffectComposer` with subtle `UnrealBloomPass` and `ACESFilmicToneMapping` (`OutputPass`), baking a `512`px HalfFloat starfield cubemap (`bakeSkyCubemap`) for `O(1)` gravitationally lensed deep-space backgrounds and writing `gl_FragDepth` so optional 3D analytical overlays occlude accurately against the event horizon and curved ray-traced disk.
- **Adaptive Hardware/Software Scaling**: Automatically benchmarks initial GPU frame execution and adapts ray-step budgets (`RK4` / `RK2`), pixel ratio, and bloom passes for smooth interaction across dedicated GPUs and software WebGL contexts.

### 2. Exact 3D Boyer-Lindquist Hamiltonian Integrator (`RK4`)
- **Timelike 6-DOF Solver**: Evolves test-particle trajectories on state `[r, theta, phi, t, p_r, p_theta]` in geometrized units (`G = c = M = 1`, signature `(-, +, +, +)`), solving the exact quadratic mass-shell energy constraint `H = -1/2` via [`solveInitialEnergy`](src/physics/geodesic-integrator.js) and monitoring live Hamiltonian conservation `|H + 1/2|` alongside Carter constant `Q` telemetry.
- **Exact Equatorial Effective Potential**: Computes `V_eff(r)` including the full spin-energy coupling `-a^2 (E^2 - 1) / (2 r^2)` term and visualizes trajectories in a HiDPI 2D `V_eff(r)` & `(r, dr/dtau)` phase-space oscilloscope with the exact `(E^2 - 1)/2` energy level.
- **Canonical Geodesic Regimes**:
  - **Relativistic Apsidal Precession (Bound)**
  - **Prograde / Retrograde ISCO Circular Orbits** (exact Bardeen-Press-Teukolsky constants)
  - **Zoom-Whirl Homoclinic Separatrix** (bisected near the unstable circular barrier)
  - **3D Lense-Thirring Nodal Precession** (inclined non-equatorial frame dragging conserving `Q > 0`)
  - **Unbound Hyperbolic Scattering & Horizon Plunge**

### 3. Analytical Kerr Invariants & Optional 3D Manifold Overlays
- **Analytical Telemetry**: Computes outer/inner horizons (`r_+`, `r_-`), equatorial static limit (`r_ergo`), photon radii (`r_ph+`, `r_ph-`), ISCO (`r_ISCO`), exact analytical **Bardeen shadow** mean radius and D-shift centroid offset, Page-Thorne radiative efficiency (`eta`), horizon angular velocity (`Omega_H`), surface gravity (`kappa`), corrected **Hawking temperature** `T_H = (6.1683e-8 K / M_sun) * (4 * kappa)`, Blandford-Znajek power (`P_BZ`), Kretschmann curvature scalar (`K`), and live covariant metric tensor `g_uv(r, theta)`.
- **Clean Startup + Toggleable Overlays**: Opens on a clean photorealistic view with all educational 3D meshes (`Test Particle Orbit`, `Ergosphere r_ergo(theta)`, `ISCO & r_ph Rings`, isometric numerical-quadrature `Flamm Embedding`, and `Labels`) off by default and toggleable on demand—plus vertical **Manifold Decomposition** (`y = +8.2, +4.2, -3.5, -11.2`).

---

## Modular Architecture

```text
kerr-spacetime-workstation/
├── index.html                           # ES6 import-map shell & observatory DOM layout
├── styles/
│   └── workstation.css                  # Pure Vanilla CSS scientific dark theme & software-GPU rules
├── src/
│   ├── main.js                          # WebGL2 renderer, HDR EffectComposer, animation & adaptive loop
│   ├── physics/
│   │   ├── kerr-metric.js               # Kerr invariants, Bardeen shadow, Page-Thorne flux, Flamm quadrature
│   │   └── geodesic-integrator.js       # 3D Hamiltonian RK4 solver, mass-shell energy, Carter Q, presets
│   ├── scene/
│   │   ├── sky-cubemap.js               # HalfFloat HDR deep-space cubemap baker
│   │   ├── noise-volume.js              # Pre-baked 64^3 RGBA8 seamless 3D turbulence volume texture
│   │   └── manifold-layers.js           # Toggleable 3D analytical overlays & CSS2D probes
│   ├── shaders/
│   │   ├── colormaps.glsl.js            # Planckian blackbody, EHT 230 GHz synchrotron, & diagnostic maps
│   │   ├── skyfield.glsl.js             # Procedural deep-space galactic band & star PSF shader
│   │   ├── kerr-raytracer.glsl.js       # GLSL3 Outgoing Kerr-Schild GRRT integrator & disk emission
│   │   └── manifold-overlays.glsl.js    # Ergosphere wireframe shader
│   └── ui/
│       ├── oscilloscope.js              # HiDPI 2D V_eff(r) & phase portrait renderer
│       └── telemetry-controls.js        # Parameter bindings, camera presets, PNG & JSON exporters
├── LICENSE
└── README.md
```

---

## Running Locally

Because the application uses native ES6 module imports (`importmap` + `./src/...`), serve the directory over a local HTTP server rather than opening `index.html` directly via `file://`:

```bash
git clone https://github.com/cristianarando/kerr-spacetime-workstation.git
cd kerr-spacetime-workstation

# Option 1: Python 3
python3 -m http.server 8080

# Option 2: Node.js
npx serve . -l 8080
```

Then open `http://localhost:8080` in any WebGL 2.0-capable browser.

---

## Controls & Shortcuts

| Control / Key | Action |
| :--- | :--- |
| **Mouse Drag / Scroll** | Orbit `OrbitControls` around the singularity / zoom radial distance |
| **`H` / `Panels`** | Toggle HUD docks for an unobstructed fullscreen view |
| **`Space`** | Pause / resume proper-time (`tau`) geodesic integration |
| **`Export PNG`** | Render and download a clean high-resolution viewport snapshot |
| **`Export JSON`** | Download live metric parameters, `g_uv`, analytical invariants, and particle state |
| **`Decompose Manifold`** | Vertically separate horizon layers, ergosphere, critical rings, and Flamm embedding |

---

## License

MIT — see [`LICENSE`](LICENSE).
