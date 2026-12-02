/**
 * GPU solver verification (design §11 items 1–3) at preset `low`, in headless
 * Chromium + SwiftShader, through the dev harness harness/solver.html.
 *
 * SwiftShader needs ~1.1-1.4 s per frame at `low` (60k particles, 8 substeps),
 * so the default run is shortened to 1.0 s of sim for the sheet check and
 * 1.3 s for the mixing check (§11 says 3 s / 6 s); the sheet criterion is met
 * from ~0.8 s and green appears from ~1 s after injection. Override with:
 *
 *   E2E_SOLVER_FRAMES=<n>      frames for the stability/sheet run (234 = 3 s)
 *   E2E_SOLVER_MIX_FRAMES=<n>  frames after injecting pigment (469 = 6 s)
 *   E2E_SOLVER_FOLD=1          also exercise cutAndFold() both ways (adds ~4 s of sim; cutAndFlop() always runs): the
 *                              dropped log (default) is let go whole and settles, then the lowered-in log: the
 *                              folded sheet must land as a slab (max node density
 *                              <= 6, >= 20 distinct z cells) and be released cleanly
 */
import { assert, withBrowser } from './lib.mjs';
import { DEFAULT_PARAMS, GEOMETRY, GUIDE_SPEED, QUALITY_PRESETS, gridDims, guideSpan, rollerPoses } from '../../src/config/mill.ts';

// Mixbox endpoint latents (src/sim/mixbox.c)
const BLUE = [0.86413725, 0.00441961, 0.02987264, 0.10157050, -0.05379499, -0.01226009, 0.00350272];
const YELLOW = [0.00392157, 0.85950980, 0.00000000, 0.13656863, 0.03300247, 0.10249173, -0.08066935];
const RED = [0.00000000, 0.33960806, 0.65860828, 0.00178365, 0.08873356, -0.01747544, -0.06755477];

/** Mixbox latent -> rgb (port of EvalPolynomial + residual). */
export function latentToRgb(z) {
  const [c0, c1, c2, c3] = z;
  const c00 = c0 * c0, c11 = c1 * c1, c22 = c2 * c2, c33 = c3 * c3, c01 = c0 * c1, c02 = c0 * c2, c12 = c1 * c2;
  let R = 0, G = 0, B = 0, w;
  w = c0 * c00; R += 0.07717053 * w; G += 0.02826978 * w; B += 0.24832992 * w;
  w = c1 * c11; R += 0.95912302 * w; G += 0.80256528 * w; B += 0.03561839 * w;
  w = c2 * c22; R += 0.74683774 * w; G += 0.04868586 * w; B += 0.0 * w;
  w = c3 * c33; R += 0.99518138 * w; G += 0.99978149 * w; B += 0.99704802 * w;
  w = c00 * c1; R += 0.04819146 * w; G += 0.83363781 * w; B += 0.32515377 * w;
  w = c01 * c1; R += -0.68146950 * w; G += 1.46107803 * w; B += 1.06980936 * w;
  w = c00 * c2; R += 0.27058419 * w; G += -0.15324870 * w; B += 1.98735057 * w;
  w = c02 * c2; R += 0.80478189 * w; G += 0.67093710 * w; B += 0.18424500 * w;
  w = c00 * c3; R += -0.35031003 * w; G += 1.37855826 * w; B += 3.68865000 * w;
  w = c0 * c33; R += 1.05128046 * w; G += 1.97815239 * w; B += 2.82989073 * w;
  w = c11 * c2; R += 3.21607125 * w; G += 0.81270228 * w; B += 1.03384539 * w;
  w = c1 * c22; R += 2.78893374 * w; G += 0.41565549 * w; B += -0.04487295 * w;
  w = c11 * c3; R += 3.02162577 * w; G += 2.55374103 * w; B += 0.32766114 * w;
  w = c1 * c33; R += 2.95124691 * w; G += 2.81201112 * w; B += 1.17578442 * w;
  w = c22 * c3; R += 2.82677043 * w; G += 0.79933038 * w; B += 1.81715262 * w;
  w = c2 * c33; R += 2.99691099 * w; G += 1.22593053 * w; B += 1.80653661 * w;
  w = c01 * c2; R += 1.87394106 * w; G += 2.05027182 * w; B += -0.29835996 * w;
  w = c01 * c3; R += 2.56609566 * w; G += 7.03428198 * w; B += 0.62575374 * w;
  w = c02 * c3; R += 4.08329484 * w; G += -1.40408358 * w; B += 2.14995522 * w;
  w = c12 * c3; R += 6.00078678 * w; G += 2.55552042 * w; B += 1.90739502 * w;
  const cl = (v) => Math.min(1, Math.max(0, v));
  return [cl(R + z[4]), cl(G + z[5]), cl(B + z[6])];
}

const isGreen = ([r, g, b]) => g > 0.35 && g > r + 0.08 && g > b + 0.08;

function analyse(snap, dims) {
  const { back, front } = rollerPoses(DEFAULT_PARAMS);
  const R = GEOMETRY.radius;
  const h = dims.h;
  const dom = GEOMETRY.domain;
  const n = snap.count;
  let bad = 0, outside = 0, inRoller = 0, sheetFront = 0, sheetBack = 0, minDf = Infinity, minDb = Infinity;
  let kinematic = 0;
  for (let p = 0; p < n; p++) {
    const x = snap.positions[3 * p], y = snap.positions[3 * p + 1], z = snap.positions[3 * p + 2];
    for (let c = 0; c < 3; c++) {
      if (!Number.isFinite(snap.positions[3 * p + c]) || !Number.isFinite(snap.velocities[3 * p + c])) bad++;
    }
    for (let c = 0; c < 9; c++) if (!Number.isFinite(snap.deformation[9 * p + c])) bad++;
    for (let c = 0; c < 7; c++) if (!Number.isFinite(snap.latents[7 * p + c])) bad++;
    if (x < 0 || y < 0 || z < 0 || x > dom[0] || y > dom[1] || z > dom[2]) outside++;
    const df = Math.hypot(y - front.axisY, z - front.axisZ);
    const db = Math.hypot(y - back.axisY, z - back.axisZ);
    minDf = Math.min(minDf, df); minDb = Math.min(minDb, db);
    if (df < R - 1e-3 || db < R - 1e-3) inRoller++;
    if (y < GEOMETRY.axisY && df < R + 4 * h) sheetFront++;
    if (y < GEOMETRY.axisY && db < R + 4 * h) sheetBack++;
    if (snap.flags[p] & 1) kinematic++;
  }
  return { n, bad, outside, inRoller, sheetFront, sheetBack, minDf, minDb, kinematic };
}

export default async function run() {
  const q = QUALITY_PRESETS.low;
  const dims = gridDims(q);
  const secPerFrame = q.dt * q.substepsPerFrame;
  const framesFor = (sec) => Math.ceil(sec / secPerFrame);
  const stabilityFrames = Number(process.env.E2E_SOLVER_FRAMES || framesFor(1.0));
  const mixFrames = Number(process.env.E2E_SOLVER_MIX_FRAMES || framesFor(1.3));
  const doFold = !!process.env.E2E_SOLVER_FOLD;

  await withBrowser(async ({ page, baseUrl }) => {
    page.setDefaultTimeout(600000);
    await page.goto(baseUrl + 'harness/solver.html?preset=low');
    await page.waitForFunction(() => window.__solver && (window.__solver.ready || window.__solver.error), null, { timeout: 120000 });
    const init = await page.evaluate(() => ({ ready: window.__solver.ready, error: window.__solver.error, count: window.__solver.sim.stats.particleCount }));
    assert(init.ready && !init.error, 'solver initialised without errors: ' + init.error);
    console.log(`  particles: ${init.count}, grid ${dims.nx}x${dims.ny}x${dims.nz}, ${secPerFrame * 1000} ms sim per frame`);

    const snap0 = await page.evaluate(async () => {
      const s = await window.__solver.snapshot();
      return { count: s.count, positions: Array.from(s.positions), velocities: Array.from(s.velocities), latents: Array.from(s.latents), deformation: Array.from(s.deformation), flags: Array.from(s.flags) };
    });
    const a0 = analyse(snap0, dims);
    assert(a0.bad === 0 && a0.outside === 0 && a0.inRoller === 0, `initial state sane (${JSON.stringify(a0)})`);

    // --- 0. stamp: a two-pixel picture (blue | red) pressed onto the flat seeded bank ---------
    // every particle under the footprint within STAMP_DEPTH_CELLS of the top of its solver column takes
    // its pixel's latent; nothing outside the footprint or deeper down changes
    // the picture fitted inside the bank's footprint and the depth it reaches (mirrors src/stamp.ts fitStamp and
    // stampDepth, which Node cannot import here)
    const stampDepth = Math.max(0.06, 1.5 * dims.h);
    const foot = { x0: GEOMETRY.bankEndMargin, x1: GEOMETRY.length - GEOMETRY.bankEndMargin, z0: GEOMETRY.nipZ - GEOMETRY.bankHalfDepth, z1: GEOMETRY.nipZ + GEOMETRY.bankHalfDepth };
    let stampW = foot.x1 - foot.x0, stampD = stampW / 2;
    if (stampD > foot.z1 - foot.z0) { stampD = foot.z1 - foot.z0; stampW = 2 * stampD; }
    const place = { x0: GEOMETRY.length / 2 - stampW / 2, x1: GEOMETRY.length / 2 + stampW / 2, z0: GEOMETRY.nipZ - stampD / 2, z1: GEOMETRY.nipZ + stampD / 2 };
    const stamped = await page.evaluate(async ([blue, red, place]) => {
      const data = new Float32Array(16);
      data.set(blue, 0); data[7] = 1;
      data.set(red, 8); data[15] = 1;
      window.__solver.sim.stampImage({ width: 2, height: 1, data }, place);
      const s = await window.__solver.snapshot();
      return { count: s.count, positions: Array.from(s.positions), latents: Array.from(s.latents), error: window.__solver.error };
    }, [BLUE, RED, place]);
    assert(!stamped.error && stamped.count === snap0.count, 'stamp ran without WebGPU errors: ' + stamped.error);
    const colOf = (x, z) => Math.floor(z / dims.h) * dims.nx + Math.floor(x / dims.h);
    const underStamp = (x, z) => x >= place.x0 && x < place.x1 && z >= place.z0 && z < place.z1;
    const colTop = new Map();
    for (let p = 0; p < snap0.count; p++) {
      const x = snap0.positions[3 * p], y = snap0.positions[3 * p + 1], z = snap0.positions[3 * p + 2];
      if (!underStamp(x, z)) continue;
      const c = colOf(x, z);
      colTop.set(c, Math.max(colTop.get(c) ?? 0, y));
    }
    const isBlue = ([r, g, b]) => b > g + 0.1 && b > r + 0.1;
    const isRed = ([r, g, b]) => r > g + 0.1 && r > b + 0.1;
    let expected = 0, hit = 0, stray = 0, deep = 0, wrongColour = 0, changedAll = 0;
    for (let p = 0; p < snap0.count; p++) {
      let d = 0;
      for (let c = 0; c < 7; c++) d += Math.abs(stamped.latents[7 * p + c] - snap0.latents[7 * p + c]);
      const changed = d > 1e-3;
      if (changed) changedAll++;
      const x = snap0.positions[3 * p], y = snap0.positions[3 * p + 1], z = snap0.positions[3 * p + 2];
      if (!underStamp(x, z)) { if (changed) stray++; continue; }
      const top = colTop.get(colOf(x, z));
      if (y > top - stampDepth + 1e-4) { expected++; if (changed) hit++; }
      else if (changed && y < top - stampDepth - 1e-4) deep++;
      if (changed) {
        const rgb = latentToRgb(stamped.latents.slice(7 * p, 7 * p + 7));
        const left = x < 0.5 * (place.x0 + place.x1);
        if (left ? !isBlue(rgb) : !isRed(rgb)) wrongColour++;
      }
    }
    console.log(`  stamp ${JSON.stringify(place)}: ${changedAll} particles took the picture (${hit} of the ${expected} expected in the top ${stampDepth.toFixed(3)}; ${stray} outside the footprint, ${deep} too deep, ${wrongColour} the wrong colour)`);
    assert(expected > 0.02 * snap0.count && expected < 0.3 * snap0.count, `the surface band under the stamp is a few percent of the batch (${expected} of ${snap0.count})`);
    assert(hit >= 0.95 * expected, `the stamp reached the surface band (${hit} of ${expected})`);
    assert(stray === 0 && deep === 0, `nothing outside the footprint (${stray}) or below the band (${deep}) changed`);
    assert(wrongColour < 0.01 * changedAll + 1, `left half blue, right half red (${wrongColour} wrong)`);

    // --- 1. stability run ------------------------------------------------
    const warm = await page.evaluate(async () => { await window.__solver.stepFrames(5); return window.__solver.msPerFrame; });
    console.log(`  per-frame wall time (5 warm-up frames): ${warm.toFixed(0)} ms`);
    const t0 = Date.now();
    const st = await page.evaluate(async (n) => { await window.__solver.stepFrames(n); return { ms: window.__solver.msPerFrame, error: window.__solver.error, stats: window.__solver.stats() }; }, stabilityFrames - 5);
    console.log(`  ${stabilityFrames} frames (${(stabilityFrames * secPerFrame).toFixed(2)} s sim) in ${((Date.now() - t0) / 1000).toFixed(1)} s wall: ${st.ms.toFixed(0)} ms/frame, gpu ${st.stats.lastStepGpuMs.toFixed(2)} ms`);
    assert(!st.error, 'no WebGPU errors during stepping: ' + st.error);

    const snap1 = await page.evaluate(async () => {
      const s = await window.__solver.snapshot();
      return { count: s.count, positions: Array.from(s.positions), velocities: Array.from(s.velocities), latents: Array.from(s.latents), deformation: Array.from(s.deformation), flags: Array.from(s.flags), laminae: Array.from(s.laminae) };
    });
    const a1 = analyse(snap1, dims);
    console.log(`  after run: ${JSON.stringify({ ...a1, minDf: +a1.minDf.toFixed(4), minDb: +a1.minDb.toFixed(4) })}`);
    assert(a1.n === init.count, `particle count unchanged (${a1.n} vs ${init.count})`);
    assert(a1.bad === 0, `no NaN/Inf in particle state (${a1.bad} bad values)`);
    assert(a1.outside === 0, `all particles inside the domain (${a1.outside} outside)`);
    assert(a1.inRoller === 0, `no particle inside a roller (${a1.inRoller}; min d_front ${a1.minDf}, min d_back ${a1.minDb})`);
    let maxV = 0;
    for (const v of snap1.velocities) maxV = Math.max(maxV, Math.abs(v));
    console.log(`  max |v| component: ${maxV.toFixed(3)}`);
    // an unstable run is NaN-free (the yield clamp bounds the stress) but shows up as
    // speeds far above the roller surface speed and material thrown onto the tray
    const surfaceSpeed = Math.abs(DEFAULT_PARAMS.omega) * DEFAULT_PARAMS.frictionRatio * GEOMETRY.radius;
    assert(maxV < 2.5 * surfaceSpeed, `max |v| ${maxV.toFixed(3)} stays below 2.5x the roller surface speed (${surfaceSpeed.toFixed(3)})`);
    let onTray = 0;
    for (let i = 0; i < snap1.count; i++) if (snap1.positions[3 * i + 1] < 3 * dims.h) onTray++;
    assert(onTray === 0, `no material fell onto the tray (${onTray} particles below 3h)`);

    // --- the colour raster's box (design §3.6): laid over the material at particle resolution -------
    const cbox = await page.evaluate(async () => {
      const b = await window.__solver.sim.readColourBox();
      const f = window.__solver.sim.volumes.fineDims;
      return { ...b, dims: [f.nx, f.ny, f.nz] };
    });
    const lo1 = [Infinity, Infinity, Infinity], hi1 = [-Infinity, -Infinity, -Infinity];
    for (let p = 0; p < snap1.count; p++) for (let c = 0; c < 3; c++) {
      lo1[c] = Math.min(lo1[c], snap1.positions[3 * p + c]);
      hi1[c] = Math.max(hi1[c], snap1.positions[3 * p + c]);
    }
    console.log(`  colour box: texel 0 at ${cbox.origin.map((v) => v.toFixed(3))}, cell 1/${(1 / cbox.cell).toFixed(1)} (${cbox.eighths}/8 of the finest), ${cbox.dims.join('x')} texels; material ${lo1.map((v) => v.toFixed(2))} .. ${hi1.map((v) => v.toFixed(2))}`);
    assert(cbox.eighths === 8 && Math.abs(cbox.cell - 1 / q.colourCellsPerUnit) < 1e-6, `while milling the colour raster is at its finest cell, the particle spacing (cell ${cbox.cell}, ${cbox.eighths}/8)`);
    for (let c = 0; c < 3; c++) {
      const first = cbox.origin[c], last = cbox.origin[c] + (cbox.dims[c] - 1) * cbox.cell;
      assert(first >= -1e-6 && first <= lo1[c] && last >= hi1[c], `the colour box holds the material along axis ${c} (${first.toFixed(3)} .. ${last.toFixed(3)} vs ${lo1[c].toFixed(3)} .. ${hi1[c].toFixed(3)})`);
      // on a world-anchored lattice: texel 0 sits on a multiple of the cell
      const k = cbox.origin[c] / cbox.cell;
      assert(Math.abs(k - Math.round(k)) < 1e-3, `texel 0 is on the world lattice along axis ${c} (${k})`);
    }

    // --- 2. sheet on the front roller -------------------------------------
    const sheetFrac = a1.sheetFront / a1.n;
    const backFrac = a1.sheetBack / a1.n;
    console.log(`  sheet fraction (front, d < R + 4h, y < yc): ${(sheetFrac * 100).toFixed(1)}%  back: ${(backFrac * 100).toFixed(1)}%`);
    assert(sheetFrac >= 0.15, `>= 15% of particles in the front sheet (${(sheetFrac * 100).toFixed(1)}%)`);
    assert(backFrac < sheetFrac / 3, `back roller carries < 1/3 of the sheet (${(backFrac * 100).toFixed(1)}% vs ${(sheetFrac * 100).toFixed(1)}%)`);

    // --- 3. mixing: blue + yellow -> green in the sheet --------------------
    const L = GEOMETRY.length;
    const bankTop = GEOMETRY.axisY + GEOMETRY.radius + 0.06;
    await page.evaluate(([blue, yellow, L, top, nipZ]) => {
      const sim = window.__solver.sim;
      sim.addPigment([0.35 * L, top, nipZ], 0.16, blue, 1);
      sim.addPigment([0.65 * L, top, nipZ], 0.16, yellow, 1);
      sim.addPigment([0.5 * L, top, nipZ - 0.12], 0.14, blue, 1);
      sim.addPigment([0.5 * L, top, nipZ + 0.12], 0.14, yellow, 1);
    }, [BLUE, YELLOW, L, bankTop, GEOMETRY.nipZ]);
    const t1 = Date.now();
    const mx = await page.evaluate(async (n) => { await window.__solver.stepFrames(n); return { ms: window.__solver.msPerFrame, error: window.__solver.error }; }, mixFrames);
    console.log(`  ${mixFrames} mixing frames (${(mixFrames * secPerFrame).toFixed(2)} s sim) in ${((Date.now() - t1) / 1000).toFixed(1)} s wall: ${mx.ms.toFixed(0)} ms/frame`);
    assert(!mx.error, 'no WebGPU errors during mixing: ' + mx.error);

    const snap2 = await page.evaluate(async () => {
      const s = await window.__solver.snapshot();
      return { count: s.count, positions: Array.from(s.positions), velocities: Array.from(s.velocities), latents: Array.from(s.latents), deformation: Array.from(s.deformation), flags: Array.from(s.flags) };
    });
    const a2 = analyse(snap2, dims);
    assert(a2.bad === 0 && a2.outside === 0 && a2.inRoller === 0 && a2.n === init.count, `state still sane after mixing (${JSON.stringify(a2)})`);
    const { front } = rollerPoses(DEFAULT_PARAMS);
    let greenSheet = 0, greenAll = 0, blueish = 0, yellowish = 0;
    for (let p = 0; p < a2.n; p++) {
      const z = snap2.latents.slice(7 * p, 7 * p + 7);
      const rgb = latentToRgb(z);
      const y = snap2.positions[3 * p + 1], zz = snap2.positions[3 * p + 2];
      const df = Math.hypot(y - front.axisY, zz - front.axisZ);
      if (isGreen(rgb)) { greenAll++; if (df < GEOMETRY.radius + 4 * dims.h) greenSheet++; }
      if (rgb[2] > rgb[1] + 0.1 && rgb[2] > rgb[0] + 0.1) blueish++;
      if (rgb[0] > 0.6 && rgb[1] > 0.6 && rgb[2] < 0.4) yellowish++;
    }
    console.log(`  green particles: ${greenAll} (in the front sheet: ${greenSheet}); blue-ish ${blueish}, yellow-ish ${yellowish}`);
    assert(greenSheet > 0, `some particles in the sheet decode to green (${greenSheet})`);

    // --- laminae: in the sheet on the front roller they are thinned, and lie in the sheet (their normal through it) ---
    {
      const thin = [];
      let sumAxial = 0, sumRadial = 0;
      for (let p = 0; p < snap1.count; p++) {
        const y = snap1.positions[3 * p + 1], zz = snap1.positions[3 * p + 2];
        const dy = y - front.axisY, dz = zz - front.axisZ;
        const df = Math.hypot(dy, dz);
        if (!(y < GEOMETRY.axisY && df < GEOMETRY.radius + 4 * dims.h)) continue;
        const nx = snap1.laminae[4 * p], ny = snap1.laminae[4 * p + 1], nz = snap1.laminae[4 * p + 2];
        const dn = Math.hypot(nx, ny, nz);
        const q = snap1.laminae[4 * p + 3];
        assert(Number.isFinite(q) && Math.abs(dn - 1) < 1e-3, `lamina state of particle ${p} is a unit normal and a finite q (${dn}, ${q})`);
        thin.push(Math.exp(-q));
        sumAxial += Math.abs(nx);
        sumRadial += df > 1e-9 ? Math.abs((ny * dy + nz * dz) / df) : 0;
      }
      thin.sort((u, v) => u - v);
      const all = [];
      for (let p = 0; p < snap1.count; p++) all.push(Math.exp(-snap1.laminae[4 * p + 3]));
      all.sort((u, v) => u - v);
      const pct = (q) => all[Math.min(all.length - 1, Math.floor(q * all.length))].toFixed(2);
      console.log(`  lamina thinning s0 / s over all particles: p10 ${pct(0.1)}, p50 ${pct(0.5)}, p90 ${pct(0.9)}`);
      const medianThin = thin.length ? thin[thin.length >> 1] : 0;
      const meanAxial = thin.length ? sumAxial / thin.length : 1;
      const meanRadial = thin.length ? sumRadial / thin.length : 0;
      console.log(`  laminae in the front sheet (${thin.length} particles): median s0 / s ${medianThin.toFixed(2)}, mean |n axial| ${meanAxial.toFixed(3)}, mean |n radial| ${meanRadial.toFixed(3)}`);
      assert(medianThin > 2, `laminae in the front sheet are thinned (median s0 / s ${medianThin.toFixed(2)})`);
      assert(meanAxial < 0.5, `laminae in the sheet are not stacked along the roll axis (mean |n x| ${meanAxial.toFixed(3)})`);
      assert(meanRadial > 0.5, `laminae lie in the sheet, their normal through it (mean |n radial| ${meanRadial.toFixed(3)})`);
    }

    // --- packed render volume: density integrates to the particle mass -----
    const dens = await page.evaluate(async () => {
      const d = await window.__solver.density();
      let sum = 0, max = 0, bad = 0;
      for (const v of d) { if (!Number.isFinite(v)) bad++; else { sum += v; max = Math.max(max, v); } }
      // where the volume puts the material, read as the renderer and the grid kernel read it
      // (texel i at world i * h), against where the particles are
      const g = window.__solver.sim.dims, s = await window.__solver.snapshot();
      const off = [0, 0, 0];
      for (let k = 0; k < g.nz; k++) for (let j = 0; j < g.ny; j++) for (let i = 0; i < g.nx; i++) {
        const v = d[(k * g.ny + j) * g.nx + i];
        if (!(v > 0)) continue;
        off[0] -= v * i / sum; off[1] -= v * j / sum; off[2] -= v * k / sum;
      }
      for (let p = 0; p < s.count; p++) for (let c = 0; c < 3; c++) off[c] += s.positions[3 * p + c] / (g.h * s.count);
      return { sum, max, bad, len: d.length, off };
    });
    console.log(`  density volume: ${dens.len} voxels, sum*8 = ${(dens.sum * 8).toFixed(0)} (particles ${init.count}), max ${dens.max.toFixed(2)}`);
    assert(dens.bad === 0, 'density volume has no NaN/Inf');
    assert(Math.abs(dens.sum * 8 - init.count) < 0.02 * init.count, 'density volume integrates to the particle count');
    assert(dens.max > 0.5, 'packed cells reach density ~1');
    assert(dens.off.every((v) => Math.abs(v) < 0.05), `the density volume is where the particles are (centroids ${dens.off.map((v) => v.toFixed(3)).join(', ')} cells apart)`);

    // --- late surface injection: after the bank has slumped/drained, a tap over the
    // nip must still land on material (the GPU probes the column for the surface) ---
    const late = await page.evaluate(async (red) => {
      const before = await window.__solver.snapshot();
      window.__solver.sim.addPigmentOnSurface(0.75, 0.75, 0.1, red);
      await window.__solver.stepFrames(1);
      const after = await window.__solver.snapshot();
      let changed = 0, top = 0;
      for (let p = 0; p < after.count; p++) {
        let d = 0;
        for (let c = 0; c < 7; c++) d += Math.abs(after.latents[7 * p + c] - before.latents[7 * p + c]);
        if (d > 1e-3) { changed++; top = Math.max(top, after.positions[3 * p + 1]); }
      }
      return { changed, top, error: window.__solver.error };
    }, RED);
    console.log(`  late surface tap at x=0.75: ${late.changed} particles pigmented (highest y ${late.top.toFixed(3)})`);
    assert(!late.error && late.changed > 200, `a tap after ${((stabilityFrames + mixFrames) * secPerFrame).toFixed(1)} s of milling still pigments material (${late.changed} changed)`);

    // --- pigment chunk: new coloured material from the reserved pool -------------
    const chunk = await page.evaluate(async (red) => {
      const n0 = window.__solver.stats().particleCount;
      window.__solver.sim.params.chunkFeed = 6; // off by default: turn the held feed on for the checks below
      const added = await window.__solver.sim.addPigmentChunk(0.4, 0.75, 0.12, red);
      await window.__solver.stepFrames(3);
      const s = await window.__solver.snapshot();
      let bad = 0;
      for (let p = n0; p < s.count; p++) for (let c = 0; c < 3; c++) if (!Number.isFinite(s.positions[3 * p + c])) bad++;
      return { n0, added, count: s.count, statCount: window.__solver.stats().particleCount, capacity: window.__solver.stats().particleCapacity, bad, error: window.__solver.error };
    }, RED);
    console.log(`  pigment chunk: +${chunk.added} particles (${chunk.n0} -> ${chunk.count}, capacity ${chunk.capacity})`);
    assert(!chunk.error && chunk.bad === 0, 'chunk particles are finite: ' + chunk.error);
    assert(chunk.added > 500 && chunk.count === chunk.n0 + chunk.added && chunk.statCount === chunk.count, `chunk added particles consistently (${JSON.stringify(chunk)})`);
    // the chunk is held and feeds in from the bottom (design §5): a few frames on nearly all of it is still
    // held, half a second later some more has been let go, and most of it is still to come
    const feed = await page.evaluate(async (n0) => {
      const held = (s) => { let n = 0; for (let p = n0; p < s.count; p++) if ((s.flags[p] & 5) === 5) n++; return n; };
      const h0 = held(await window.__solver.snapshot());
      await window.__solver.stepFrames(40);
      const s1 = await window.__solver.snapshot();
      let bad = 0;
      for (let p = n0; p < s1.count; p++) for (let c = 0; c < 3; c++) if (!Number.isFinite(s1.positions[3 * p + c]) || !Number.isFinite(s1.velocities[3 * p + c])) bad++;
      return { h0, h1: held(s1), bad, error: window.__solver.error };
    }, chunk.n0);
    console.log(`  chunk feed: ${feed.h0} of ${chunk.added} held after 3 frames, ${feed.h1} after 43`);
    assert(!feed.error && feed.bad === 0, 'the feeding chunk stays finite: ' + feed.error);
    assert(feed.h0 > 0.8 * chunk.added, `a fresh chunk is held, not dropped whole (${feed.h0} of ${chunk.added})`);
    assert(feed.h1 < feed.h0 && feed.h1 > 0.5 * chunk.added, `the chunk feeds in gradually (${feed.h0} -> ${feed.h1} held of ${chunk.added})`);

    // --- cut & fold: the hand takes the band of sheet at the cut, lifts it off the crown, pulls it just past the
    // crown and drops it, foldPasses times; the rest of the sheet follows in the solver and flops back onto the roll ---
    const handT = await page.evaluate(() => { window.__solver.sim.cutAndFlop('left'); return window.__solver.sim.operatorHandTimes; });
    const flop = await page.evaluate(async ([nStart, nLift, nMid, nBack, nEnd, nMax]) => {
      const crownY = 0.55 + 0.32, frontZ = 0.75 + 0.32 + 0.02, backZ = 0.75 - 0.32 - 0.02, faceZ = frontZ + 0.32;
      const overTop = (s) => {
        // free (not held) material lifted off the mill top between the crowns: what the hand has dragged off the roll
        let n = 0;
        for (let p = 0; p < s.count; p++) if (!(s.flags[p] & 1)) {
          const y = s.positions[3 * p + 1], z = s.positions[3 * p + 2];
          if (y > crownY + 0.08 && z > backZ && z < frontZ) n++;
        }
        return n;
      };
      await window.__solver.stepFrames(4);
      const s = await window.__solver.snapshot();
      const idx = [];
      let sumX0 = 0, hand0 = 0;
      for (let p = 0; p < s.count; p++) if (s.flags[p] & 1) { idx.push(p); sumX0 += s.positions[3 * p]; if (s.flags[p] & 2) hand0++; }
      const over0 = overTop(s);
      // an operator move lets every held chunk go (chunk.wgsl drop_)
      let chunkHeld = 0;
      for (let p = 0; p < s.count; p++) if (s.flags[p] & 4) chunkHeld++;
      // the lift is over: the band is up off the crown
      await window.__solver.stepFrames(nLift - 4);
      const m = await window.__solver.snapshot();
      let kinM = 0, up = 0, inFront = 0;
      for (let p = 0; p < m.count; p++) if (m.flags[p] & 1) {
        kinM++;
        const y = m.positions[3 * p + 1], z = m.positions[3 * p + 2];
        if (y > crownY + 0.15) up++;
        if (z > faceZ) inFront++;
      }
      // half-way back: the sheet the hand dragged off the roll hangs over the top of the mill
      await window.__solver.stepFrames(nMid - nLift);
      const overB = overTop(await window.__solver.snapshot());
      // the end of the first pass: the edge is just past the crown, about to be dropped
      await window.__solver.stepFrames(nBack - nMid);
      const b = await window.__solver.snapshot();
      let sumZb = 0, kinB = 0;
      for (let p = 0; p < b.count; p++) if (b.flags[p] & 1) { kinB++; sumZb += b.positions[3 * p + 2]; }
      // the rest of the move: wait until the operator is done
      let steps = 0;
      while (window.__solver.sim.operatorBusy && steps < nMax) { await window.__solver.stepFrames(10); steps += 10; }
      const e = await window.__solver.snapshot();
      let kin = 0, sumX1 = 0, sumY1 = 0, sumZ1 = 0;
      for (let p = 0; p < e.count; p++) if (e.flags[p] & 1) kin++;
      for (const p of idx) { sumX1 += e.positions[3 * p]; sumY1 += e.positions[3 * p + 1]; sumZ1 += e.positions[3 * p + 2]; }
      return { chunkHeld, lifted: idx.length, hand0, count: s.count, meanX0: sumX0 / idx.length, over0, kinM, up, inFront, kinB, meanZb: sumZb / Math.max(kinB, 1), overB, steps, busy: window.__solver.sim.operatorBusy, kin, meanX1: sumX1 / idx.length, meanY1: sumY1 / idx.length, meanZ1: sumZ1 / idx.length,
        positions: Array.from(e.positions), velocities: Array.from(e.velocities), latents: Array.from(e.latents), deformation: Array.from(e.deformation), flags: Array.from(e.flags), error: window.__solver.error };
    }, [4, framesFor(handT.lift + 0.05), framesFor(0.5 * (handT.lift + handT.pass)), framesFor(handT.pass - 0.02), framesFor(handT.end), framesFor(handT.end + 2)]);
    const aFlop = analyse(flop, dims);
    console.log(`  cut & fold (lift ${handT.lift.toFixed(2)} s, ${handT.passes} passes of ${handT.pass.toFixed(2)} s, drops at ${handT.drops.map((x) => x.toFixed(2)).join(' / ')} s): the hand took ${flop.lifted} of ${flop.count} (${flop.hand0} hand, mean x ${flop.meanX0.toFixed(3)}); after the lift ${flop.kinM} held, ${flop.up} up, ${flop.inFront} in front of the face; free material over the top of the mill ${flop.over0} -> ${flop.overB} half-way back; at the drop ${flop.kinB} held at mean z ${flop.meanZb.toFixed(3)}; done after ${flop.steps} more frames: mean x ${flop.meanX1.toFixed(3)}, y ${flop.meanY1.toFixed(3)}, z ${flop.meanZ1.toFixed(3)}; ${flop.kin} still held; ${JSON.stringify({ bad: aFlop.bad, outside: aFlop.outside, inRoller: aFlop.inRoller })}`);
    assert(!flop.error, 'no WebGPU errors during cut & fold: ' + flop.error);
    assert(flop.chunkHeld === 0, `the operator's move let the feeding chunk go (${flop.chunkHeld} particles still held)`);
    assert(flop.lifted > 0.01 * flop.count && flop.lifted < 0.15 * flop.count, `the hand takes a band of sheet at the cut, not the sheet (${flop.lifted} of ${flop.count})`);
    assert(flop.hand0 === flop.lifted, `everything held is in the hand (${flop.hand0} of ${flop.lifted})`);
    assert(flop.kinM === flop.lifted, `the band is still held after the lift (${flop.kinM} of ${flop.lifted})`);
    assert(flop.up > 0.9 * flop.lifted, `the band is lifted off the crown (${flop.up} of ${flop.lifted} up)`);
    assert(flop.inFront < 0.02 * flop.lifted, `nothing stands out in front of the face (${flop.inFront} of ${flop.lifted} past it)`);
    assert(flop.meanZb < 1.09 - 0.12 && flop.meanZb > 0.75, `the hand pulls the edge just past the crown, short of the nip (mean z ${flop.meanZb.toFixed(3)} at the end of the pass; crown 1.09, nip 0.75)`);
    assert(flop.overB > flop.over0 + flop.lifted, `the sheet follows the hand off the roll over the top of the mill (free material up there ${flop.over0} -> ${flop.overB} half-way back, hand ${flop.lifted})`);
    assert(!flop.busy && flop.kin === 0, `everything is released once the move is over (${flop.kin} still held, busy ${flop.busy})`);
    assert(flop.meanX1 > 0.3 && flop.meanX1 < 1.2, `the first edge stays on the roll (mean x ${flop.meanX0.toFixed(3)} -> ${flop.meanX1.toFixed(3)})`);
    assert(flop.meanZ1 > 0.1 && flop.meanZ1 < 1.6 && flop.meanY1 > 0.2 && flop.meanY1 < 1.6, `the first edge, dropped, is somewhere on the mill (mean y ${flop.meanY1.toFixed(3)}, z ${flop.meanZ1.toFixed(3)})`);
    assert(aFlop.bad === 0 && aFlop.outside === 0 && aFlop.inRoller === 0 && aFlop.n === chunk.count, 'state sane after cut & fold');

    // --- side guides: slid in on the running mill, the plates plough the bank inward ----------
    // everything above ran with the plates at the ends of the rolls (the default), where they are the domain's
    // own walls; here they come in to GUIDE_WIDTH and the bank between the rolls must end up between them
    {
      const GUIDE_WIDTH = 0.86;
      const [gx0, gx1] = guideSpan(GUIDE_WIDTH);
      const travel = gx0 / GUIDE_SPEED;
      const guideFrames = framesFor(travel + 0.25);
      const g = await page.evaluate(async ([width, n, x0, x1, ay, zB, zF]) => {
        const sim = window.__solver.sim;
        // the bank: the wedge between the rolls over the channel, clear of the sheet coming over the front roll's crown
        const bank = (s) => {
          let n = 0, out = 0, lo = Infinity, hi = -Infinity;
          for (let p = 0; p < s.count; p++) {
            const x = s.positions[3 * p], y = s.positions[3 * p + 1], z = s.positions[3 * p + 2];
            if (!(y > ay + 0.06 && z > zB && z < zF)) continue;
            n++;
            if (x < x0 || x > x1) out++;
            lo = Math.min(lo, x);
            hi = Math.max(hi, x);
          }
          return { n, out, lo, hi };
        };
        const open0 = sim.stats.guideOpen;
        const before = bank(await window.__solver.snapshot());
        sim.params.guideWidth = width;
        await window.__solver.stepFrames(n);
        const s = await window.__solver.snapshot();
        const after = bank(s);
        const open1 = sim.stats.guideOpen;
        return { open0, open1, before, after, count: s.count, positions: Array.from(s.positions), velocities: Array.from(s.velocities), latents: Array.from(s.latents), deformation: Array.from(s.deformation), flags: Array.from(s.flags), error: window.__solver.error };
      }, [GUIDE_WIDTH, guideFrames, gx0, gx1, GEOMETRY.axisY, GEOMETRY.nipZ - 0.2, GEOMETRY.nipZ + 0.1]);
      const aG = analyse(g, dims);
      console.log(`  side guides ${g.open0} -> ${g.open1.toFixed(3)} in ${guideFrames} frames (plates at x = ${gx0.toFixed(3)} and ${gx1.toFixed(3)}): bank x ${g.before.lo.toFixed(3)} .. ${g.before.hi.toFixed(3)} (${g.before.out} of ${g.before.n} outside) -> ${g.after.lo.toFixed(3)} .. ${g.after.hi.toFixed(3)} (${g.after.out} of ${g.after.n} outside)`);
      assert(!g.error, 'no WebGPU errors while the side guides slide: ' + g.error);
      assert(g.open0 === 1, `the side guides start at the ends of the rolls (${g.open0})`);
      assert(Math.abs(g.open1 - GUIDE_WIDTH) < 1e-6, `the side guides have reached their setting (${g.open1})`);
      assert(g.before.out > 100, `the bank reached past where the plates now stand (${g.before.out} particles)`);
      // (a few particles' allowance: the roll brings the sheet's edge round from outside the plates for a turn or two)
      assert(g.after.out <= 0.002 * g.after.n, `the plates ploughed the bank in between them (${g.after.out} of ${g.after.n} particles outside)`);
      assert(aG.bad === 0 && aG.outside === 0 && aG.inRoller === 0 && aG.n === chunk.count, `state sane after the side guides slid in (${JSON.stringify({ bad: aG.bad, outside: aG.outside, inRoller: aG.inRoller })})`);
      // back to the ends for the moves below
      await page.evaluate(() => { window.__solver.sim.params.guideWidth = 1; });
    }

    // --- optional: cut & roll ---------------------------------------------
    if (doFold) {
      // 1. the default: the log is dropped whole right after the roll (peel and wind, then
      // lift: operatorRollSeconds at this roll speed). A substep after that nothing is held,
      // everything stays inside the domain and outside the rolls, and the log has not
      // exploded (max |v| bounded, material still spans many y cells while it stands)
      const rollSec = await page.evaluate(() => {
        window.__solver.sim.params.logFeed = 0;
        window.__solver.sim.cutAndFold();
        return window.__solver.sim.operatorRollSeconds;
      });
      // mid-wind: everything is held and inside the domain (the sheet rides the roll, the
      // coil grows on the crown), and nothing has been let go early
      const wind = await page.evaluate(async (n) => {
        await window.__solver.stepFrames(n);
        const s = await window.__solver.snapshot();
        let kin = 0, bad = 0, maxV = 0;
        for (let p = 0; p < s.count; p++) {
          if (s.flags[p] & 1) kin++;
          for (let c = 0; c < 3; c++) if (!Number.isFinite(s.positions[3 * p + c])) bad++;
          maxV = Math.max(maxV, Math.hypot(s.velocities[3 * p], s.velocities[3 * p + 1], s.velocities[3 * p + 2]));
        }
        return { kin, bad, maxV, count: s.count, positions: Array.from(s.positions), velocities: Array.from(s.velocities), latents: Array.from(s.latents), deformation: Array.from(s.deformation), flags: Array.from(s.flags), error: window.__solver.error };
      }, framesFor(0.5 * rollSec));
      const aWind = analyse(wind, dims);
      console.log(`  cut & roll (mid-wind, ${(0.5 * rollSec).toFixed(2)} s of ${rollSec.toFixed(2)}): ${wind.kin} held of ${wind.count}, max |v| ${wind.maxV.toFixed(2)}; ${JSON.stringify({ bad: aWind.bad, outside: aWind.outside, inRoller: aWind.inRoller })}`);
      assert(!wind.error && wind.bad === 0, 'no WebGPU errors mid-wind: ' + wind.error);
      assert(wind.kin === wind.count, `everything is still held mid-wind (${wind.kin} of ${wind.count})`);
      assert(aWind.outside === 0 && aWind.inRoller === 0, 'nothing leaves the domain or enters a roll while it winds');
      const drop = await page.evaluate(async ([n, h]) => {
        await window.__solver.stepFrames(n);
        const s = await window.__solver.snapshot();
        let kin = 0, maxV = 0;
        const yCells = new Set();
        for (let p = 0; p < s.count; p++) {
          if (s.flags[p] & 1) kin++;
          maxV = Math.max(maxV, Math.hypot(s.velocities[3 * p], s.velocities[3 * p + 1], s.velocities[3 * p + 2]));
          yCells.add(Math.floor(s.positions[3 * p + 1] / h));
        }
        return { kin, maxV, yCells: yCells.size, count: s.count, positions: Array.from(s.positions), velocities: Array.from(s.velocities), latents: Array.from(s.latents), deformation: Array.from(s.deformation), flags: Array.from(s.flags), busy: window.__solver.sim.operatorBusy, error: window.__solver.error };
      }, [framesFor(0.5 * rollSec + 0.4), dims.h]);
      const aDrop = analyse(drop, dims);
      console.log(`  cut & roll (drop): ${drop.kin} held of ${drop.count} 0.4 s after the roll, max |v| ${drop.maxV.toFixed(2)}, ${drop.yCells} y cells; ${JSON.stringify({ bad: aDrop.bad, outside: aDrop.outside, inRoller: aDrop.inRoller, busy: drop.busy })}`);
      assert(!drop.error, 'no WebGPU errors during the dropped cut & roll: ' + drop.error);
      assert(drop.kin === 0 && !drop.busy, `the dropped log is let go whole right after the roll (${drop.kin} still held)`);
      assert(drop.maxV < 6, `the dropped log does not explode (max |v| ${drop.maxV.toFixed(2)})`);
      assert(aDrop.bad === 0 && aDrop.outside === 0 && aDrop.inRoller === 0 && aDrop.n === chunk.count, 'state sane after the dropped log');
      // let it settle and get pulled in before the second move
      await page.evaluate(async (n) => { await window.__solver.stepFrames(n); }, framesFor(1.0));

      // 1b. the long roll (rollStyle 'long'): no fold in half, the full-length roll stands up as one at
      // the steeper tilt and is dropped; a shorter roll phase, everything let go, nothing outside or in a roll
      const longSec = await page.evaluate(() => {
        window.__solver.sim.rollStyle = 'long';
        window.__solver.sim.cutAndFold();
        return window.__solver.sim.operatorRollSeconds;
      });
      const long = await page.evaluate(async ([n]) => {
        await window.__solver.stepFrames(n);
        const s = await window.__solver.snapshot();
        let kin = 0, maxV = 0, ymax = -1;
        for (let p = 0; p < s.count; p++) {
          if (s.flags[p] & 1) kin++;
          maxV = Math.max(maxV, Math.hypot(s.velocities[3 * p], s.velocities[3 * p + 1], s.velocities[3 * p + 2]));
          ymax = Math.max(ymax, s.positions[3 * p + 1]);
        }
        window.__solver.sim.rollStyle = 'double';
        return { kin, maxV, ymax, count: s.count, positions: Array.from(s.positions), velocities: Array.from(s.velocities), latents: Array.from(s.latents), deformation: Array.from(s.deformation), flags: Array.from(s.flags), busy: window.__solver.sim.operatorBusy, error: window.__solver.error };
      }, [framesFor(longSec + 0.4)]);
      const aLong = analyse(long, dims);
      console.log(`  cut & roll (long, drop; roll ${longSec.toFixed(2)} s vs ${rollSec.toFixed(2)} doubled): ${long.kin} held of ${long.count} 0.4 s after the roll, max |v| ${long.maxV.toFixed(2)}, highest y ${long.ymax.toFixed(2)}; ${JSON.stringify({ bad: aLong.bad, outside: aLong.outside, inRoller: aLong.inRoller, busy: long.busy })}`);
      assert(!long.error, 'no WebGPU errors during the long cut & roll: ' + long.error);
      assert(longSec < rollSec, `the long roll skips the doubling (${longSec.toFixed(2)} s < ${rollSec.toFixed(2)} s)`);
      assert(long.kin === 0 && !long.busy, `the long roll is let go whole right after the roll (${long.kin} still held)`);
      assert(long.maxV < 6, `the long roll does not explode (max |v| ${long.maxV.toFixed(2)})`);
      assert(aLong.bad === 0 && aLong.outside === 0 && aLong.inRoller === 0 && aLong.n === chunk.count, 'state sane after the long roll');
      await page.evaluate(async (n) => { await window.__solver.stepFrames(n); }, framesFor(1.0));

      // 2. lowered in: released a slice at a time onto the live pile. Fed at 0.4 units/s
      // (the slider's upper range) so that a second of feeding after the roll has let
      // some of the log go past the tilted end face and the pile the drop left behind,
      // but not all of it
      const mid = await page.evaluate(async () => {
        window.__solver.sim.params.logFeed = 0.4;
        window.__solver.sim.cutAndFold();
        await window.__solver.stepFrames(10);
        const s = await window.__solver.snapshot();
        let kin = 0, bad = 0;
        const kinIdx = [];
        for (let p = 0; p < s.count; p++) { if (s.flags[p] & 1) { kin++; kinIdx.push(p); } for (let c = 0; c < 3; c++) if (!Number.isFinite(s.positions[3 * p + c])) bad++; }
        return { kin, bad, kinIdx, count: s.count, error: window.__solver.error };
      });
      console.log(`  cut & fold: ${mid.kin} of ${mid.count} particles kinematic mid-move`);
      // the operator takes everything off the mill: sheet, bank and all
      assert(!mid.error && mid.bad === 0 && mid.kin === mid.count, `fold selected every particle and moves them (${JSON.stringify({ kin: mid.kin, count: mid.count, bad: mid.bad, error: mid.error })})`);

      // after the roll phase plus part of the feed: the log stands over the nip as an
      // area-preserving spiral (no node carries more than ~48 particles' mass), it
      // spans many y cells, and material is being released progressively (fewer
      // kinematic particles than mid-move, but not yet zero)
      const foldFrames = framesFor(rollSec + 1.0); // the roll phase + 1 s of feeding (0.4 units of the 0.75 log plus its end face)
      const rel = await page.evaluate(async ([n, idx, h]) => {
        await window.__solver.stepFrames(n);
        const s = await window.__solver.snapshot();
        const d = await window.__solver.density();
        let kin = 0, maxDens = 0;
        for (let p = 0; p < s.count; p++) if (s.flags[p] & 1) kin++;
        for (const v of d) if (Number.isFinite(v)) maxDens = Math.max(maxDens, v);
        const zCells = new Set(), yCells = new Set();
        let ymin = Infinity, ymax = -Infinity, zmin = Infinity, zmax = -Infinity;
        for (const p of idx) {
          const y = s.positions[3 * p + 1], z = s.positions[3 * p + 2];
          zCells.add(Math.floor(z / h)); yCells.add(Math.floor(y / h));
          ymin = Math.min(ymin, y); ymax = Math.max(ymax, y); zmin = Math.min(zmin, z); zmax = Math.max(zmax, z);
        }
        return { kin, maxDens, zCells: zCells.size, yCells: yCells.size, ymin, ymax, zmin, zmax, error: window.__solver.error };
      }, [foldFrames - 10, mid.kinIdx, dims.h]);
      console.log(`  feeding: max density ${rel.maxDens.toFixed(2)}, log spans ${rel.yCells} y cells (y ${rel.ymin.toFixed(3)}..${rel.ymax.toFixed(3)}), ${rel.zCells} z cells; ${rel.kin} still held of ${mid.kin}`);
      assert(!rel.error, 'no WebGPU errors during the operator move: ' + rel.error);
      assert(rel.maxDens <= 8, `max density during the feed <= 8 (${rel.maxDens.toFixed(2)})`);
      assert(rel.yCells >= 15, `the standing log spans >= 15 y cells (${rel.yCells})`);
      assert(rel.kin > 0 && rel.kin < mid.kin, `the log is being fed progressively (${rel.kin} held, was ${mid.kin})`);

      const end = await page.evaluate(async (n) => {
        await window.__solver.stepFrames(n);
        const s = await window.__solver.snapshot();
        return { count: s.count, positions: Array.from(s.positions), velocities: Array.from(s.velocities), latents: Array.from(s.latents), deformation: Array.from(s.deformation), flags: Array.from(s.flags), error: window.__solver.error };
      }, 10);
      const a3 = analyse(end, dims);
      console.log(`  during the feed: ${JSON.stringify({ ...a3, minDf: +a3.minDf.toFixed(4), minDb: +a3.minDb.toFixed(4) })}`);
      // the full feed takes ~5 s of sim time (too slow for SwiftShader CI); the state must
      // stay sane while it runs and the particle count must include the pigment chunk
      assert(!end.error && a3.bad === 0 && a3.outside === 0 && a3.inRoller === 0 && a3.n === chunk.count, 'state sane during the operator move (count includes the pigment chunk)');
    }

    // --- the chunk table: a chunk that is all in gives its slot to the next (the table holds 32, and a
    // session drops far more than that). Fed fast: a chunk 0.24 across sinks at 0.4 units / s ---------------
    const slots = await page.evaluate(async (red) => {
      const sim = window.__solver.sim;
      if (sim.operatorBusy) return { skipped: true };
      const held = async (from) => { const s = await window.__solver.snapshot(); let n = 0; for (let p = from; p < s.count; p++) if ((s.flags[p] & 5) === 5) n++; return n; };
      sim.params.chunkFeed = 0.5;
      const n1 = window.__solver.stats().particleCount;
      const added1 = await sim.addPigmentChunk(1.1, 0.75, 0.12, red);
      await window.__solver.stepFrames(2);
      const h1 = await held(n1), used1 = sim.chunkSlots.count;
      await window.__solver.stepFrames(70);
      const h2 = await held(n1), any2 = sim.chunkSlots.any;
      const n2 = window.__solver.stats().particleCount;
      const added2 = await sim.addPigmentChunk(1.1, 0.75, 0.12, red);
      await window.__solver.stepFrames(2);
      const h3 = await held(n2), used3 = sim.chunkSlots.count;
      sim.params.chunkFeed = 0;
      await window.__solver.stepFrames(1);
      return { added1, h1, used1, h2, any2, added2, h3, used3, h4: await held(0), any4: sim.chunkSlots.any, error: window.__solver.error };
    }, RED);
    if (slots.skipped) console.log('  chunk table: skipped (an operator move is under way)');
    else {
      console.log(`  chunk table: ${slots.h1} of ${slots.added1} held, ${slots.h2} after 72 frames; the next chunk: ${slots.h3} of ${slots.added2} held in slot ${slots.used3 - 1}`);
      assert(!slots.error, 'no WebGPU errors while chunks feed in: ' + slots.error);
      assert(slots.h1 > 0.8 * slots.added1 && slots.used1 === 1, `a chunk is held in the first slot (${slots.h1} of ${slots.added1}, ${slots.used1} slot(s) in use)`);
      assert(slots.h2 === 0 && !slots.any2, `once it is all in nothing is held and its slot is free (${slots.h2} held, in use ${slots.any2})`);
      assert(slots.h3 > 0.8 * slots.added2 && slots.used3 === 1, `the next chunk is held in the same slot (${slots.h3} of ${slots.added2}, ${slots.used3} slot(s) in use)`);
      assert(slots.h4 === 0 && !slots.any4, `switching the feed off lets every chunk go and frees the table (${slots.h4} held, in use ${slots.any4})`);
    }
  }, { mode: 'dev' }); // harness pages are dev-only, not part of the production build
}
