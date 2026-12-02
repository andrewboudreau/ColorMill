# ColorMill

A **two-roll mill simulator** in the browser. A bank of clear silicone putty
sits on two counter-rotating rolls, is dragged through the nip, sheets onto
the front roll, and is cut off, rolled into a log and fed back in end-first.
Drop pigment on the bank and watch it streak, fold and disperse through the
batch, mixed the way real pigments mix: blue and yellow make green, not grey.

![Red, blue and yellow pigment chunks set down on the bank of clear putty two seconds ago have been drawn through the nip and come round the front roll as three bands in the sheet](docs/screenshots/hero.png)

Everything runs on the GPU through **WebGPU compute**: the putty is tens to
hundreds of thousands of material points (MLS-MPM), the pigment lives in
Mixbox latent space, and the picture is a ray-marched glossy surface. A v1
CPU proof of concept (C / raylib / Emscripten) is kept as a legacy build for
browsers without WebGPU.

**Live:** <https://andrewboudreau.github.io/ColorMill/> ·
**How it works:** <https://andrewboudreau.github.io/ColorMill/overview.html> ·
**Colour mixer:** <https://andrewboudreau.github.io/ColorMill/mixer.html> ·
**Project notes:** <https://andrewboudreau.github.io/ColorMill/project.html> ·
**Design spec:** [`docs/design-v2.md`](docs/design-v2.md) ·
**Research log:** [`docs/research.md`](docs/research.md)

## What you see

- **The bank.** Putty resting in the valley between the rolls, slumping toward
  the gap under gravity and the pull of the roll surfaces.
- **The nip.** The rolls squeeze the putty through a narrow gap. The back roll
  turns faster than the front (the *friction ratio*), so the gap is a shear
  zone, and it is the only place colours really mix.
- **The sheet.** The front roll is tackier, so the putty leaves the nip stuck
  to it as a thin sheet and comes back over the top to rejoin the bank.
- **Cut & fold, cut & roll.** A mill has no sideways transport of its own;
  the operator supplies it. Cut & fold cuts the sheet across at the crown,
  lifts the cut edge and flops it back onto the front roll for the rolls
  to pull the fold in, one to three passes a press; the
  sheet itself is the solver's, peeling, sagging and folding on its own.
  Cut & roll
  takes
  everything off, rolls it
  into a log and feeds it back in end-first. ColorMill scripts both moves; a
  few rounds turn stripes into a blend.
- **Pigment.** The base is clear silicone. A tap sets a chunk of concentrated
  masterbatch down on the bank at one of six drop spots along the roll, in one
  of three sizes, and chunks stack if you tap the same spot again. By default
  a chunk is let go whole and the rolls take it in as one lump. With the
  **Chunk feed** slider above 0 it is held on the bank instead and feeds in
  from the bottom over that many seconds, so its colour is laid around the
  whole roll. Or stamp
  a picture on the bank before milling: an image file, or a line of text
  from the link (`?stamp=Hello&ink=naphtholRed`), pressed onto the putty's
  surface for the rolls to pull in and streak.
  **Colour streaks**: each pigment particle is drawn as a line lying in its
  pigment's laminae, across the roll axis, and the line is as long as the
  flow has thinned those laminae (up to the slider's cap). Particles carry
  unequal ink, so colour smears into threads around the roll instead of
  speckle.

<table>
  <tr>
    <td><img src="docs/screenshots/cut-and-roll.png" alt="Cut & roll in progress: everything that was on the mill has been wound into a roll, folded in half and stood on the nip for the rolls to pull in; blue from the middle of the batch is at the fold, red and yellow at the two ends"></td>
    <td><img src="docs/screenshots/after-one-fold.png" alt="After one cut & roll pass the three colours have been folded across the width of the mill: a yellow band edged with green beside red streaked with blue on the front roll"></td>
    <td><img src="docs/screenshots/after-two-folds.png" alt="After two passes the colours have crossed again: red and blue streaked into violet on one side, yellow turning green and flecked with red on the other, still well short of a uniform blend"></td>
  </tr>
  <tr>
    <td align="center"><sub>Cut &amp; roll: the doubled roll stands on the nip</sub></td>
    <td align="center"><sub>After one pass</sub></td>
    <td align="center"><sub>After two passes</sub></td>
  </tr>
</table>

## How it works

The material is simulated with the **Material Point Method** (MLS-MPM, Hu et
al. 2018) with quadratic B-spline transfers and APIC affine velocities.
Particles carry position, velocity, an affine velocity matrix, an elastic
deformation gradient, a 7-float Mixbox pigment latent, a pigment load, and
how thin that pigment's laminae are and how much of it is still in
agglomerates. A
background grid (49×73×65 to 109×163×145 nodes, depending on the preset,
taller than it is wide to leave room for the log and deeper than the mill to
leave room in front for the operator's hands) is scratch space rebuilt every
substep:
particles scatter mass and momentum to grid nodes with fixed-point atomics,
the grid integrates gravity and applies the boundaries, and the particles
gather the new velocities back and advect. A fixed number of substeps runs
per rendered frame, so a run is deterministic whatever the frame rate.

The material model is an **elasto-viscoplastic putty**: Hencky (logarithmic
strain) elasticity with a deviatoric-only von Mises return. Each step the shape
part of the strain is brought back toward the yield surface while the volume
part is kept, so the pressure keeps resisting compression; beyond yield the
stress follows a Herschel-Bulkley law, so yielded material flows as a
shear-thinning fluid under sustained shear instead of locking into a shear
band. The volume the pressure is computed from is tied to the density the grid
measures, which keeps the nip from passing much more than the gap holds. The
bank slumps into a rolling bank, yields and flows under the nip's
shear, and does not spring back. The **Putty stiffness** slider multiplies
the yield stress and the flow law's consistency (0.5× to 2×, default 1.25×)
and leaves the elastic moduli alone.

The mill itself is a set of grid boundary conditions. The **front roll** is
sticky within a thin band of its surface, so the sheet is carried around with
it. The **back roll** is a separating Coulomb-friction contact that turns
faster by the friction ratio (1.0–1.6), so the nip shears as well as squeezes.
Two side guides confine the bank along the roll: by default they stand at
the roll ends, where they are the domain's end walls, and the **Side guides**
slider slides them together. The floor is the tray.

Pigment is a **Mixbox latent** per particle (four Kubelka–Munk pigment
weights and an RGB residual), so transport and blending are plain weighted
averages and blue and yellow fold into green. Mixing follows the deformation,
not a diffusion rate. Each particle carries the direction and thickness of
its pigment's laminae, and the flow thins them. Once they are thinner than
the particle spacing, neighbouring particles exchange pigment, once per
frame and without changing the total, by a share set by how far the laminae
have thinned (the **Dispersion** slider is the exponent of that rule; 0
turns the exchange off). So colours stay crisp in the resting bank and blend
where the material is sheared. The pigment of a fresh chunk is also in
agglomerates: it tints at about an eighth of its strength and shows as
specks until shear stress above the agglomerates' cohesive strength has
eroded them. That stress comes from the putty's flow law, so the friction
ratio's shear in the nip and a stiffer putty both raise it.
The clear base carries no pigment at all; a chunk's load spreads out as it
is milled and the colour gets deeper where the load is higher.

**Cut & fold** cuts the sheet across at the crown of the front roll and
takes the cut edge in hand: a band of sheet three cells deep, the full
width, and nothing else. Lift, pull, drop: the hand lifts it off the
crown, pulls it back over the top of the mill at the roll's own speed and
drops it just past the crown, so the flap flops back onto the front roll
folded over itself. The sheet does the rest in the solver: it peels off
the crown behind the hand (the roll carries the sheet past the cut away,
so the cut opens), hangs from the hand, falls, and the roll carries the
fold into the nip. One press makes one
to three such passes (the "Cut & fold passes" slider), a fresh cut each
time. The hand is the only scripted thing; it is heavy on the grid so the
sheet follows it instead of tearing off it. Ends alternate between
presses as an operator's hands do. **Cut & roll** takes
everything on the mill and winds it off the roll into a volume-preserving log
(bank kneaded into the core, sheet wrapped around it): a full-width coil on
the crown of the front roll that the sheet rides up into at the roll's own
speed, spinning and growing as it winds; the roll is then folded in half,
swung up to stand over the nip and set down on the nip for the rolls to pull
in (the **Log feed** slider lowers it in end-first instead, released only
onto the pile the rolls are eating). Material from every position along the roll ends up in the log's
cross-section and is spread back across the width as the nip flattens it.
Nothing is lost or invented.

The rendering is a single fullscreen ray-march through 3D textures of density
and pigment: it finds the putty's surface, shades it as glossy silicone with
a colour that deepens with pigment load, and composites the brushed-metal
rolls and the tray analytically so they stay crisp at any grid resolution.

Full detail, including every constant and the alternatives that were tried
and rejected, is in [`docs/design-v2.md`](docs/design-v2.md) and
[`docs/research.md`](docs/research.md).

## Colour mixer

`mixer.html` is a standalone page for trying pigment recipes before dropping
them on the bank: pick pigments in parts and see the Mixbox result, a blend
ladder and some starter recipes. It uses the same pigment latents and the
same mass-weighted latent mixing as the simulation, so its swatch is the
colour the mill will converge to once the bank is homogeneous; the naive RGB
average is shown beside it for contrast. A recipe can be shared and restored
with a link such as `?mix=cadmiumYellow:3,cobaltBlue:1`. **Open in the mill**
hands the recipe to the simulator as a `?drops=` link (one medium chunk per
part, halves as small chunks, spread along the roll). The page doubles as a
launch page for the mill: **Mill settings** under the button holds the same
sliders as the simulator's drawer plus the quality preset and batch size, and
only settings that differ from the defaults are written into the links, so
`mixer.html?mix=…&gap=0.06` and the mill link it produces both stay short.

The palette leads with the pigments silicone colour houses actually use
(iron oxides, titanium dioxide, carbon black, phthalocyanines, ultramarine,
azo and quinacridone organics, plus a turquoise and a flesh paste), then,
after a divider, the rest of the Mixbox oil-paint set (cadmiums, cobalts,
the mixed greens) for range; see design §5 for what each colour is and
where its value came from. Old names such as `cobaltTeal` and `ivoryBlack`
still resolve, so existing links keep working.

The mixing rule was checked against footage of a real mill: red, yellow and
teal bands of equal width milled to `#a4634b`, and Mixbox mixes the three
sampled band colours in equal parts to `#a27242` (the plain RGB average is an
olive). The **Terracotta** starter is the nearest palette recipe, and
`index.html?drops=naphtholRed@1.l,naphtholRed@2.l,hansaYellow@3.l,hansaYellow@4.l,cobaltTeal@5.l,cobaltTeal@6.l`
lays the same three bands on the bank.

## Controls

| Input | Action |
| --- | --- |
| Drop-slot strip (bottom bar) | Pick which of the 6 spots along the roll the next tap lands on (also `[` / `]`, or `?slot=3`) |
| Chunk-size dots (bottom bar) | Small, medium or large chunk for the next tap (also `-` / `=`, or `?chunk=s`, `m`, `l`) |
| Tap a swatch (bottom bar) | Set a chunk of that pigment down on the bank at the chosen spot (chunks stack). It is let go whole unless **Chunk feed** is on |
| **Chunk feed** slider | Off by default (0): a chunk is dropped whole. Above 0 (up to 15) it is held and fed in from the bottom, over that many seconds for a medium chunk (bigger chunks take longer in proportion), e.g. `?chunkFeed=6`. Cut & fold and cut & roll let go of every held chunk |
| Colour picker swatch | Inject a custom colour (converted to a Mixbox latent at runtime) |
| **Stamp picture** | Press an image file onto the bank's surface (or drop an image on the mill); `?stamp=Hello&ink=red` stamps a line of text at the start |
| **Cut & fold** / `C` | Cut the sheet across at the crown, lift the cut edge and flop it back onto the front roll; the sheet follows and the rolls pull the fold in. One to three passes a press ("Cut & fold passes" in the drawer; ends alternate) |
| **Side guides** slider | How wide a strip of the rolls the putty may occupy: two clear plates, symmetric about the middle, slide together (`?guideWidth=0.6`; 0.4 to 1, default 1, the plates at the roll ends). Narrowed on a running mill the plates plough the bank inward; a new batch (Reset) is seeded between them |
| **Putty stiffness** slider | How strong the putty is in flow: a multiplier on its yield stress and flow-law consistency, not on its elastic moduli (`?stiffness=1.5`; 0.5× to 2×, default 1.25×). A stiffer putty also loads pigment agglomerates harder, so they disperse sooner |
| **Cut & roll** / `F` | Cut everything off, roll it into a log, fold the roll in half and drop it back on the nip (or lower it in: **Log feed** slider). **Long roll** (drawer checkbox, `?roll=long`) skips the fold and stands the full-length roll up as one, leaning further to fit |
| **Colour streaks** slider | Longest line a pigment particle is drawn as, in particle spacings (`?streak=0` turns it off; 0 to 12, default 12). A picture setting only: the physics is unchanged |
| **Clear pigment** | Reset every particle to clear silicone |
| **Reset** / `R` | Re-seed the bank |
| **Pause** / `Space` | Pause / resume |
| `1`–`8` | Inject palette pigments 1–8 (the silicone pastes: naphthol red, hansa yellow, phthalo blue, phthalo green, phthalo turquoise, iron oxide red, carbon black, titanium white) |
| `↑` / `↓`, `←` / `→` | Roller speed, nip gap |
| `[` / `]` | Move the pigment drop slot left / right |
| `-` / `=` | Smaller / larger pigment chunks |
| Drag / wheel / pinch | Orbit / zoom the camera; double-tap resets to the front view |
| Right drawer (`P`) | Sliders: roller speed (rpm), friction ratio, nip gap, side guides, putty stiffness, dispersion, gravity, back-roll friction, log feed, cut & fold passes, colour streaks, chunk feed. Checkboxes: **Experimental: lift the slider caps**, **Long roll**, auto-orbit, **Surface colour**. Also the quality preset, **Render resolution**, batch size, live stats and **Copy start link** |

### URL parameters

Every setting can be given in the link, so a whole setup restarts from one
URL. They are read once, when the page loads. The drawer's **Copy start link**
writes the session's drops, the stamped text, the long roll, experimental
mode, every slider that differs from its default, and the preset, batch, nip
gap and render resolution when they were chosen on purpose. The mixer page
reads the slider names, `preset`, `batch` and `experimental` as well, and its
**Open in the mill** link passes the sliders, preset and batch on.

| Parameter | Effect |
| --- | --- |
| `?drops=hansaYellow@3.m,phthaloBlue@5.l` | Start with those pigment chunks already dropped (pigment@slot.size; slot 1 to 6; size s, m or l; a custom colour as six hex digits; at most 24 chunks) |
| `?gap=0.06&omega=2` | Start with mill settings changed: any drawer slider by its name (`omega`, `frictionRatio`, `gap`, `guideWidth`, `stiffness`, `dispersion`, `gravity`, `backFriction`, `logFeed`, `foldPasses`, `streak`, `chunkFeed`). Values are snapped to the slider's step and capped at its range |
| `?preset=high` | Quality preset: `low`, `medium`, `high` or `ultra`. A preset chosen this way is not lowered automatically |
| `?batch=1.5` | Batch size, 0.25 to 4 (default: the preset's own) |
| `?slot=3` | The drop spot the next tap lands on, 1 to 6 (default 3) |
| `?chunk=s` | Chunk size for the next tap: `s`, `m` or `l` (default `m`) |
| `?stamp=Hello&ink=red` | Stamp a line of text (up to 40 characters) on the bank at the start. `ink` is a pigment name or six hex digits; black without it |
| `?roll=long` | Cut & roll keeps the roll long: no fold in half, the full-length roll stands up as one at a steeper lean and goes in end-first (the drawer's **Long roll** checkbox; the start link carries it) |
| `?scale=0.75` | Render at 75% resolution in each dimension (0.5 to 1). The drawer's **Render resolution** slider adjusts this from 50% to 100% without rebuilding the bank; the start link preserves it |
| `?render=surface` | Colour mode: `depth` (default) blends a few cells into the material by mean pigment load, which gives the soft tie-dye look; `surface` draws the top-most material only, so a pigment skin reads as pigment and clear over buried pigment reads as clear, and draws pigment by coverage (how much of a fine cell's mass is pigment-carrying), so a thin lamina keeps a sharp edge instead of tinting its whole cell. The drawer's **Surface colour** toggle switches it live |
| `?paused=1` | Start paused |
| `?orbit=1` | Start with the camera's auto-orbit on |
| `?experimental=1&omega=50` | Experimental mode (`?x=1` is the same): the caps come off. URL values are accepted as written (floored at each slider's minimum), the sliders stretch to 4× their normal top, and the drawer / mixer toggle **Experimental: lift the slider caps** does the same. The side guides stay capped at 1, the length of the rolls. The solver is not guaranteed stable up there |
| `?colour=48` | Experiment: the colour raster's finest resolution in cells per unit (16 to 160; `?colour=32` at low is the solver grid, the look before the colour raster) |

Developer and diagnostic parameters. These exist for tests, measurements and
debugging the renderer, not for ordinary use. They are not written into start
links and nothing checks that the solver stays stable with them.

| Parameter | Effect |
| --- | --- |
| `?offscreen=1` | Draw into an offscreen target instead of presenting to the canvas. Automated browsers get this without asking; the tests read the picture back through the debug API |
| `?tack=2.5` | Thickness of the front roll's sticky band in cells (default: the nip gap plus one cell) |
| `?E=30`, `?nu=`, `?yieldStress=`, `?consistency=`, `?flowIndex=`, `?densityTolerance=`, `?volumeMin=`, `?volumeMax=` | Override a material constant (defaults 22, 0.47, 0.58, 0.45, 0.35, 0.1, 0.7 and 1.4: `DEFAULT_MATERIAL` in [`src/config/mill.ts`](src/config/mill.ts)) |
| `?cohesiveStress=`, `?erosionRate=`, `?ruptureStress=`, `?ruptureRate=` | Override the pigment agglomerate kinetics (defaults 2.19, 1, 0 and 0: `DEFAULT_AGGLOMERATE`). `cohesiveStress=0` switches them off, and so does `erosionRate=0` while `ruptureStress` is 0 |
| `?iso=0.3` | Density threshold the putty's surface is drawn at, between 0.05 and 1 (default 0.26) |
| `?debug=normal`, `?debug=firm` | Draw the putty's surface normal, or how firm that normal is, as a colour |
| `?reach=1.5` | Reach of the surface normal's filter in texels, 0 to 3 |

## Quality presets

The **colour raster** is a second, finer grid the renderer reads pigment
from (design §3.5): the sheet the nip makes is one or two solver cells thick,
so a streak inside it was averaged into its cell before it was drawn. The
solver grid still carries the mechanics and the surface; pigment colour and
load are rastered again onto the finer grid each frame and sampled from there.
That grid is a box laid over the material each frame, not the whole domain
(design §3.6), so its cell can be the particle spacing itself, half a solver
cell on every preset (3 mm at low, 1.6 mm at high): the detail limit for
colour is the particles. The box has a fixed node budget; when the material
outgrows it (a log standing over the nip at the finer presets) the cell
grows by eighths until it fits, and shrinks back after. The colour raster also
counts each cell's **coverage**, the share of its mass carried by particles
that hold pigment (load above 0.3, so an evenly milled batch counts as fully
covered). In surface mode (opt-in) a cell under about 20% coverage draws clear and one
over about 50% draws at the pigment's full strength, with a little per-cell
dither between, so a chunk sheared into laminae thinner than a cell reads as
marbling with sharp edges rather than a tinted wash.


| Preset | Cells / unit | Grid (nodes) | Nip gap | Colour raster | Particles at 1× batch | Substep `dt` | Substeps / frame | Target |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| low | 32 | 49 × 73 × 65 | 0.04 | 64 / unit, box 97 × 145 × 129 (the whole domain) | 39k | 1.6e-3 | 8 | integrated / mobile GPU |
| medium | 48 | 73 × 109 × 97 | 0.028 | 96 / unit, box 145 × 165 × 147 | 133k | 1.1e-3 | 12 | laptop GPU |
| high (default) | 64 | 97 × 145 × 129 | 0.02 | 128 / unit, box 193 × 165 × 147 | 315k | 8e-4 | 16 | desktop GPU |
| ultra | 72 | 109 × 163 × 145 | 0.02 | 144 / unit, box 217 × 155 × 138 | 448k | 7.1e-4 | 18 | discrete GPU |

The **nip gap** starts at about 1.3 cells of the preset's grid (1.4 at
ultra, which keeps high's 0.02), the thinnest
sheet the grid carries, so a finer preset has a narrower nip: a thinner sheet
that forms sooner and spreads a chunk's pigment over more of the roll. It
follows the preset until you set it (slider, `←` / `→`, or `?gap=`).

A 1× batch is about 1.2 L of putty. Each preset starts with its own batch (1×
at low, 0.65× at medium, 0.5× at high and ultra: about 39k, 86k, 157k and
224k particles) until you choose one: the
batch-size control (0.5×–3×, or `?batch=1.5`, accepted from 0.25 to 4) rebuilds
the bank with more or less material and scales the particle count with it. A
start link carries the batch only when it was chosen. The HUD reports the material on the mill in litres and
kg, so conservation is visible. The particle counts here and in the drawer's
menus are the batch volume divided by a particle's; the seeded bank holds up
to a tenth fewer, because no particle is placed inside a roll or in the nip's
throat, and half as many again are held in reserve for pigment chunks.

The app picks `low` on software adapters and mobile user agents, `medium` on
adapters that look integrated, and `high` otherwise; override with the
quality select or `?preset=low` in the
URL. When frames stay above 45 ms for three seconds and no preset was chosen
explicitly, it
first lowers render resolution toward 50%, then steps the simulation preset
down if necessary. A manually chosen render resolution is preserved. Paused
views redraw only when the material, camera, lighting, size or display settings
change. Simulated time per rendered frame is
`dt × substeps` (about 13 ms), so at 60 fps the mill runs at about 0.8× real
time; the HUD shows the ratio.

## Run, test, build

```bash
npm install
npm run dev          # Vite dev server at http://localhost:5173/ColorMill/
npm test             # vitest unit tests (pure TypeScript: config, geometry, colour)
npm run build        # tsc --noEmit && vite build -> dist/
npm run preview      # serve dist/
npm run test:e2e     # Playwright e2e in headless Chromium + SwiftShader WebGPU
```

The end-to-end tests (`tests/e2e/*.spec.mjs`; `npm run test:e2e` is
`node --experimental-strip-types tests/e2e/run.mjs`) run in headless Chromium.
The `app`, `performance` and `pigment` specs drive the real app through the
debug hooks it exposes on `window.__colormill` (`DebugApi` in
[`src/sim/types.ts`](src/sim/types.ts)); the `solver` and `render` specs use
the dev pages under `harness/`, which run the solver or the renderer alone;
`mixer` tests the mixer page and `webgpu` checks that the browser has a
device. The app spec runs the `low` preset for a few
dozen frames, reads the particle state back and checks for NaNs, escapes from
the domain and particles inside the rollers, taps two pigments, and saves a
screenshot to `tests/e2e/out/app.png`. The specs need a Chromium — run
`npx playwright install --with-deps chromium` once, or point
`COLORMILL_CHROMIUM` at one. `E2E_MODE=preview npm run test:e2e` tests the
production bundle instead of the dev server (this is what CI does).
`npm run test:e2e app` runs only the specs whose file name contains `app`
(several names run any of them: `npm run test:e2e render mixer`),
and `E2E_SOLVER_FOLD=1` makes the solver spec exercise cut & roll too.

The screenshots in this README were rendered the same way, headless through
the debug API at the `low` preset: large chunks of naphthol red, cobalt blue
and Hansa yellow at drop spots 1, 3 and 5, then two cut & roll passes.

Native C:

```bash
make ref             # v2 CPU reference solver (src/sim/millref.c) -> build/millref
make native          # v1 raylib desktop app (needs libraylib)
make web             # v1 Emscripten build -> dist/ (needs emsdk + raylib built for web)
```

### Build layout

`npm run build` writes the Vite app to `dist/` and copies the static docs
pages from `web/` next to it, so the nav links keep working from the site
root:

```
dist/
  index.html, assets/        the v2 WebGPU app
  mixer.html                 the colour mixer (second Vite entry; src/mixer/)
  overview.html              how it works (the short, high-level page)
  project.html               project notes (the guided tour)
  resources.html             references and vocabulary
  pigment.html               Mixbox WebGL demo
  vendor/mixbox/             mixbox.js + mixbox.glsl (see license below)
  legacy/                    (Pages only) the v1 C/raylib/wasm build
  preview/cut/               (Pages only) a build of the preview/cut branch
```

`web/` is the source of truth for the docs pages (`web/shell.html` is the
Emscripten shell for the legacy build and is not copied). The Vite dev server
serves the same files, so `/ColorMill/overview.html` works under `npm run dev`
too.

## Deployment and CI

- **CI** (`.github/workflows/ci.yml`, PRs and pushes to `main`): a `web` job
  (type-check, unit tests, build), three `e2e` shards side by side (`app`,
  `solver`, and `quick`: `render` + `mixer` + `webgpu` + `performance` +
  `pigment`; the two slow specs no longer
  queue behind each other, and the app spec draws only the last of the
  frames it steps, since the software ray march was most of its time), a
  `native` job (the v1 CPU
  solver still compiles; `make ref` builds the reference solver) and a
  `legacy-web` job (the Emscripten build).
- **Pages** (`.github/workflows/pages.yml`, pushes to `main` or
  `preview/cut`, or run by hand): builds the v2 app from `main` into `dist/`,
  the `preview/cut` branch into `dist/preview/cut/`, then the legacy v1 app
  into `dist/legacy/`, and deploys `dist/` to GitHub Pages.

## Browser support

ColorMill v2 needs **WebGPU** with compute shaders: Chrome / Edge 113+,
Safari 26+ (macOS, iOS), Firefox 141+ (Windows; other platforms behind
`dom.webgpu.enabled`). Hardware acceleration must be on. Everything is
`f32`; no optional features are required (timestamp queries are used for the
GPU-time readout when available).

Without WebGPU the app shows a message and a link to the **legacy CPU build**
at [`legacy/index.html`](https://andrewboudreau.github.io/ColorMill/legacy/index.html):
the v1 40³-grid MLS-MPM solver in C compiled to WebAssembly, drawn as voxels
with raylib. It runs anywhere with WebGL 2 but at a fraction of the
resolution.

## Layout

```
index.html, src/main.ts        v2 app entry: wires the solver and the renderer into src/app.ts
src/app.ts                     UI glue, URL parameters, frame loop, the window.__colormill debug API
mixer.html, src/mixer/         the colour mixer page (pure mixing logic in mixer.ts, tested)
src/config/mill.ts             geometry, presets, material constants (pure, tested)
src/config/link.ts             start links: the settings a URL carries (pure, tested)
src/drops.ts, src/stamp.ts     ?drops= lists and stamped pictures (pure, tested)
src/gpu/                       WebGPU adapter and device set-up
src/sim/                       GpuMpmSim (mpm.ts) + WGSL compute shaders; types.ts is the shared
                               contract; pure TypeScript helpers and mirrors of the models (tested)
src/render/                    ray-march renderer, camera, mixbox.wgsl
src/color/                     pigment palette latents, latentToRgb
src/ui/, src/styles.css        panel, HUD, palette, keyboard, loading / error overlay
harness/                       dev pages that run the solver or the renderer alone (e2e uses them)
src/sim/millref.*, tools/millref_main.c
                               C reference of the v2 physics (make ref)
src/main.c, src/sim/mpm3d_sim.*, src/sim/mixbox.*
                               v1 CPU app (legacy build)
scripts/gen-pigments.mjs       regenerates the palette latents (npm run gen:pigments)
tools/                         screenshot scripts; tools/perf/ measurement scripts
tests/*.test.ts                vitest
tests/e2e/                     Playwright specs (lib.mjs, run.mjs, *.spec.mjs)
web/                           docs pages + Emscripten shell + vendored Mixbox
docs/                          design-v2.md, research.md, millref-notes.md, screenshots/
```

## License notes

The simulator code is the project's own. Pigment mixing uses **Mixbox**
(Sochorová & Jamriška, *Practical Pigment Mixing*, SIGGRAPH Asia 2021),
vendored under `web/vendor/mixbox/` and ported to WGSL/TypeScript for the
renderer. Mixbox is licensed **CC BY-NC 4.0 — non-commercial use only, with
attribution**. ColorMill is a research/education project and complies with
those terms; a commercial use would need a license from the Mixbox authors
(<https://github.com/scrtwpns/mixbox>). raylib (legacy build) is zlib
licensed.
