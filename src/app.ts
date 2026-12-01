/**
 * ColorMill v2 — app glue: canvas + UI, WebGPU init, preset auto-select,
 * the frame loop (one command encoder per frame: sim.step then
 * renderer.render, then queue.submit), stats, and the window.__colormill
 * debug API used by the e2e tests.
 *
 * The solver and the renderer are injected as factories so this module
 * compiles against the contracts in src/sim/types.ts and src/render/types.ts
 * only. See src/main.ts for the wiring.
 *
 * Query parameters: ?preset=low|medium|high|ultra overrides the auto-select,
 * ?paused=1 starts paused (deterministic driving via __colormill.stepFrames),
 * ?orbit=1 starts with auto-orbit on, ?drops=pigment@slot.size,... starts with
 * those pigment chunks already set down (src/drops.ts; "Copy start link" in
 * the drawer produces such a link from the session's drop log).
 */
import './styles.css';
import { BASE_LATENT, PIGMENTS, findPigment, loadMixbox, rgbToLatentAsync } from './color/pigments';
import { parseDrops, type Drop } from './drops';
import { nipDiagnostics } from './sim/diagnostics';
import { clampParam, formatMillQuery, isDefaultParam, parseBatch, parseExperimental, parseInk, parseMillParams, parseRollStyle } from './config/link';
import { fitStamp, parseStampText, rgbaToStamp, stampDims } from './stamp';
import {
  DEFAULT_AGGLOMERATE, DEFAULT_CHUNK_SIZE, DEFAULT_MATERIAL, DEFAULT_PARAMS, DROP_SLOTS, GEOMETRY, PARAM_LIMITS, PIGMENT_CHUNK_SIZES, QUALITY_PRESETS, SILICONE_KG_PER_LITRE, dropSlotX, guideOpen, estimateParticleCount, gridDims, materialLitres, soundSpeed,
  type AgglomerateConstants, type MaterialConstants, type MillConfig, type MillParams, type QualityPreset
} from './config/mill';
import { WebGpuUnavailableError, createGpuContext, type GpuCapabilities, type GpuContext } from './gpu/device';
import type { CameraState, Renderer } from './render/types';
import type { DebugApi, GpuMpmSim, Latent, ParticleSnapshot, SimStats, StampImage } from './sim/types';
import { mixingMetrics, pigmentInventory, type MixingMetrics, type PigmentInventory } from './sim/metrics';
import { Hud } from './ui/hud';
import { installKeyboard } from './ui/keys';
import { installOrbitControls, type OrbitControls } from './ui/orbit';
import { Overlay } from './ui/overlay';
import { Palette } from './ui/palette';
import { Panel } from './ui/panel';

export interface BootOptions {
  /** element the app renders into (emptied first) */
  root: HTMLElement;
  makeSim: (device: GPUDevice, config: MillConfig) => GpuMpmSim;
  makeRenderer: (ctx: GpuContext, canvas: HTMLCanvasElement) => Renderer;
  /**
   * Optional pointer-controls factory (e.g. `attachCameraControls` from
   * src/render/camera.ts). Must return a detach function. Defaults to the
   * built-in src/ui/orbit.ts controls.
   */
  attachCameraControls?: (canvas: HTMLCanvasElement, camera: CameraState, onChange: () => void) => () => void;
}

export interface AppHandle {
  /** the current solver (replaced when the quality preset changes) */
  readonly sim: GpuMpmSim;
  readonly renderer: Renderer;
  readonly ctx: GpuContext;
  readonly preset: QualityPreset;
  destroy(): void;
}

declare global {
  interface Window {
    __colormill?: DebugApi;
  }
}

const PRESETS: readonly QualityPreset[] = ['low', 'medium', 'high', 'ultra'];

const AUTO_ORBIT_RATE = 0.12; // rad/s
const STATS_WINDOW = 60;
/** Adaptive quality: step the preset down when frames average above this for a sustained period. */
const ADAPT_SLOW_MS = 45;
const ADAPT_SETTLE_SECONDS = 3;
const PRESET_ORDER: readonly QualityPreset[] = ['low', 'medium', 'high', 'ultra'];
const MAX_REPORTED_GPU_ERRORS = 5;

function isPreset(s: string | null): s is QualityPreset {
  return s !== null && (PRESETS as readonly string[]).includes(s);
}

function isMobileUserAgent(): boolean {
  const ua = navigator.userAgent || '';
  if (/Android|iPhone|iPad|iPod|Mobile|Silk|Windows Phone/i.test(ua)) return true;
  // iPadOS reports itself as a Mac but has touch
  return /Macintosh/.test(ua) && navigator.maxTouchPoints > 1;
}

/**
 * Quality auto-select (design §7): software adapters and mobile devices get
 * `low`; adapters whose vendor/architecture look integrated get `medium`;
 * everything else `high`. `?preset=` overrides.
 */
export function choosePreset(caps: GpuCapabilities, search = location.search): { preset: QualityPreset; reason: string } {
  const q = new URLSearchParams(search).get('preset');
  if (isPreset(q)) return { preset: q, reason: 'query parameter' };
  if (caps.isSoftware) return { preset: 'low', reason: 'software adapter' };
  if (isMobileUserAgent()) return { preset: 'low', reason: 'mobile device' };
  const id = `${caps.vendor} ${caps.architecture} ${caps.adapterDescription}`.toLowerCase();
  // discrete-class hints win over vendor names (e.g. "amd rdna-3" is discrete, "intel gen-12lp" is not)
  const discrete = /rdna|gcn|vega|navi|turing|ampere|ada|blackwell|pascal|volta|hopper|maxwell|kepler|geforce|radeon rx|quadro|arc-a|arc a\d/i;
  const integrated = /intel|gen-\d|xe-lp|xe-hpg|iris|uhd|adreno|mali|powervr|qualcomm|arm|apple|metal|imagination|mediatek|samsung|vivante/i;
  if (discrete.test(id)) return { preset: 'high', reason: `discrete GPU (${caps.architecture || caps.vendor})` };
  if (integrated.test(id)) return { preset: 'medium', reason: `integrated GPU (${caps.architecture || caps.vendor})` };
  return { preset: 'high', reason: 'default' };
}

function errorMessage(e: unknown): string {
  if (e instanceof Error) return e.message || e.name;
  return String(e);
}

/** Let the browser paint (the overlay progress text) before heavy work. */
function nextPaint(): Promise<void> {
  return new Promise((resolve) => requestAnimationFrame(() => setTimeout(resolve, 0)));
}

export async function bootApp(opts: BootOptions): Promise<AppHandle> {
  const root = opts.root;
  root.innerHTML = '';
  root.classList.add('cm-app');

  const canvas = document.createElement('canvas');
  canvas.className = 'cm-canvas';
  canvas.tabIndex = 0;
  canvas.setAttribute('aria-label', 'Two-roll mill viewport');
  root.appendChild(canvas);

  const hud = new Hud(root);
  const overlay = new Overlay(root);
  overlay.showLoading('Requesting a WebGPU device…');
  hud.setText('starting…');

  // --- GPU --------------------------------------------------------------------
  let ctx: GpuContext;
  try {
    ctx = await createGpuContext();
  } catch (e) {
    const msg = errorMessage(e);
    overlay.showUnavailable(msg);
    hud.setText('WebGPU unavailable');
    throw e instanceof WebGpuUnavailableError ? e : new WebGpuUnavailableError(msg);
  }
  const { device } = ctx;
  const search = location.search;
  const query = new URLSearchParams(search);
  const chosen = choosePreset(ctx.caps, search);
  let preset: QualityPreset = chosen.preset;
  // batch size multiplier (?batch=1.5); scales the seeded bank
  const batchQuery = parseBatch(query.get('batch'));
  let batchPinned = batchQuery !== undefined;
  let batch = batchQuery ?? QUALITY_PRESETS[preset].batch;
  /** the batch a preset is rebuilt with: the operator's own if they chose one, else the preset's */
  const batchFor = (p: QualityPreset): number => batchPinned ? batch : QUALITY_PRESETS[p].batch;
  let autoOrbit = query.get('orbit') === '1';
  const startPaused = query.get('paused') === '1';
  // Unless the preset was pinned by the user or the URL, drop a level when the
  // GPU cannot keep up (frame time sustained above ADAPT_SLOW_MS).
  let adaptive = chosen.reason !== 'query parameter' && !navigator.webdriver;
  let slowSince = 0;
  const scaleQuery = Number.parseFloat(query.get('scale') ?? '');
  let renderScale = Number.isFinite(scaleQuery) ? Math.min(1, Math.max(0.5, scaleQuery)) : 1;
  /** the render scale was chosen (URL or drawer); left alone it follows the frame rate */
  let scalePinned = Number.isFinite(scaleQuery);
  let adaptiveResolution = !scalePinned;
  // Automated browsers (Playwright) on software WebGPU cannot present to the
  // canvas; render offscreen there and let the debug API read pixels back.
  const offscreen = navigator.webdriver || query.get('offscreen') === '1';
  // pigment chunks to set down once the first frame is up (?drops=)
  const initialDrops = parseDrops(query.get('drops'));
  // experimental mode (?experimental=1): slider caps lifted, URL values accepted as written
  let experimental = parseExperimental(query);
  // cut & roll: the roll folded in half before feeding (default) or kept long (?roll=long)
  let longRoll = parseRollStyle(query) === 'long';
  // a line of text stamped on the bank once it is up (?stamp=Hello&ink=naphtholRed); the last stamp goes in the start link
  let stampedText = parseStampText(query.get('stamp'));
  let stampedInk = parseInk(query.get('ink'));
  // mill parameters from the URL (?gap=0.06&omega=2 …; src/config/link.ts), the rest default
  // The nip gap starts at the preset's (about 1.3 cells of its grid) and follows the preset when that changes,
  // until the gap is set on purpose: by the URL (even to the value that is the default elsewhere) or the slider.
  const gapQuery = parseFloat(query.get('gap') ?? '');
  let gapPinned = Number.isFinite(gapQuery);
  const initialParams: MillParams = {
    ...DEFAULT_PARAMS, gap: QUALITY_PRESETS[preset].gap, ...parseMillParams(query, experimental),
    ...(gapPinned ? { gap: clampParam('gap', gapQuery, experimental) } : {})
  };
  // the preset goes into the start link when it was chosen on purpose (URL or panel), not auto-selected
  let presetPinned = chosen.reason === 'query parameter';

  // --- state ------------------------------------------------------------------
  /** every pigment chunk set down this session (taps, ?drops=, the debug API), for the start link */
  const dropLog: Drop[] = [];
  let sim: GpuMpmSim | undefined;
  let renderer: Renderer | undefined;
  let orbit: OrbitControls | undefined;
  let detachControls: (() => void) | undefined;
  let destroyed = false;
  let ready = false;
  let stepping = false; // __colormill.stepFrames is driving frames
  let rebuilding = false;
  let rafId = 0;
  let lastFrameTime = 0;
  let startTime = performance.now();
  let reportedGpuErrors = 0;
  const frameTimes: number[] = [];
  let frameTimeSum = 0;
  let lastStatsPaint = 0;

  const reportError = (what: string, e: unknown): void => {
    const msg = `${what}: ${errorMessage(e)}`;
    console.error(msg, e);
    hud.setError(msg);
  };

  device.addEventListener('uncapturederror', (ev: GPUUncapturedErrorEvent) => {
    if (reportedGpuErrors++ < MAX_REPORTED_GPU_ERRORS) reportError('WebGPU error', ev.error.message);
  });
  device.lost.then((info) => {
    if (destroyed) return;
    reportError('GPU device lost', `${info.reason}: ${info.message}`);
    if (rafId) cancelAnimationFrame(rafId);
    rafId = 0;
  });

  // --- UI ---------------------------------------------------------------------
  const wideScreen = window.matchMedia('(min-width: 900px)').matches;
  const panel = new Panel(root, {
    onParam: (key, value) => {
      if (key === 'gap') gapPinned = true;
      if (sim) sim.params[key] = value;
    },
    onQuality: (p) => { adaptive = false; presetPinned = true; void rebuildSim(p, batchFor(p)); },
    onRenderScale: (scale) => {
      adaptiveResolution = false;
      scalePinned = true;
      renderScale = scale;
      if (renderer) renderer.renderScale = scale;
    },
    onBatch: (b) => { batchPinned = true; void rebuildSim(preset, b); },
    onAutoOrbit: (on) => { autoOrbit = on; },
    onSurfaceColour: (on) => { if (renderer) renderer.mode = on ? 'surface' : 'depth'; },
    onExperimental: (on) => {
      experimental = on;
      // back under the caps: pull every slider value into range
      if (!on && sim) {
        for (const key of Object.keys(PARAM_LIMITS) as (keyof MillParams)[]) sim.params[key] = clampParam(key, sim.params[key]);
        panel.setParams(sim.params);
      }
    },
    onLongRoll: (on) => { longRoll = on; if (sim) sim.rollStyle = on ? 'long' : 'double'; },
    onCopyStartLink: () => copyStartLink()
  }, { params: { ...initialParams }, preset, batch, renderScale, autoOrbit, experimental, longRoll, open: wideScreen });

  // where along the roll a tap lands: one of DROP_SLOTS fixed positions, the
  // operator picks which (strip in the palette, [ and ], ?slot=)
  const clampSlot = (slot: number, fallback: number): number =>
    Number.isFinite(slot) ? Math.min(DROP_SLOTS - 1, Math.max(0, Math.round(slot))) : fallback;
  let dropSlot = clampSlot(parseInt(query.get('slot') ?? '', 10) - 1, Math.floor((DROP_SLOTS - 1) / 2));
  const setDropSlot = (slot: number): void => {
    dropSlot = clampSlot(slot, dropSlot);
    palette.setSlot(dropSlot);
  };
  // how big a chunk a tap drops: small / medium / large (buttons in the palette, - and =, ?chunk=s|m|l)
  const clampSize = (size: number, fallback: number): number =>
    Number.isFinite(size) ? Math.min(PIGMENT_CHUNK_SIZES.length - 1, Math.max(0, Math.round(size))) : fallback;
  const chunkQuery = query.get('chunk') ?? '';
  const chunkByKey = PIGMENT_CHUNK_SIZES.findIndex((s) => s.key === chunkQuery);
  let chunkSize = chunkByKey >= 0 ? chunkByKey : clampSize(parseInt(chunkQuery, 10) - 1, DEFAULT_CHUNK_SIZE);
  const chunkHint = (): void => hud.showHint(`${PIGMENT_CHUNK_SIZES[chunkSize].label} pigment chunks`, 2000);
  const setChunkSize = (size: number): void => {
    chunkSize = clampSize(size, chunkSize);
    palette.setChunkSize(chunkSize);
  };

  /**
   * Set a chunk of pigmented putty down at a drop slot (0-based; default the
   * operator's current one) at a chunk size (index into PIGMENT_CHUNK_SIZES;
   * default the current one). `pigment` names it in the drop log: a PIGMENTS
   * key, or '#rrggbb' for a custom colour. Resolves with the number of
   * particles added once the chunk is in the sim (so a caller can await it
   * before the next chunk and have them stack); errors are reported in the
   * HUD and the promise resolves with 0.
   */
  const injectLatent = (latent: Latent, slot = dropSlot, size = chunkSize, pigment = 'titaniumWhite'): Promise<number> => {
    if (!sim) return Promise.resolve(0);
    const slotIndex = clampSlot(slot, dropSlot);
    const sizeIndex = clampSize(size, chunkSize);
    const x = dropSlotX(slotIndex, DROP_SLOTS, sim.params.guideWidth);
    const radius = PIGMENT_CHUNK_SIZES[sizeIndex].radius;
    // a dollop on top of whatever material is over the nip at this x (the GPU
    // finds the surface, so chunks stack on each other and it works after the
    // bank has slumped or drained)
    const z = GEOMETRY.nipZ;
    palette.flashSlot();
    dropLog.push({ pigment, slot: slotIndex + 1, size: PIGMENT_CHUNK_SIZES[sizeIndex].key });
    // a chunk of coloured putty set down on the bank; when the reserved pool is
    // used up, tint the material at the surface instead
    const s = sim;
    return s.addPigmentChunk(x, z, radius, latent).then((added) => {
      if (added === 0 && sim === s) {
        s.addPigmentOnSurface(x, z, radius, latent);
        hud.showHint('Pigment pool used up: tinting the bank instead (Reset to refill)', 4000);
      }
      return added;
    }).catch((e) => { reportError('addPigment failed', e); return 0; });
  };

  const tapPigment = (name: string, slot?: number, size?: number): void => {
    const p = findPigment(name);
    if (!p) throw new Error(`unknown pigment "${name}"`);
    palette.flashPigment(p.key);
    void injectLatent(p.latent, slot, size, p.key);
  };

  /** A drop's latent: a palette pigment, or a custom '#rrggbb' through mixbox.js. */
  const dropLatent = async (pigment: string): Promise<{ latent: Latent; key: string }> => {
    const p = findPigment(pigment);
    if (p) return { latent: p.latent, key: p.key };
    return { latent: await rgbToLatentAsync(pigment), key: pigment.toLowerCase() };
  };

  /**
   * Set the drops down one after another (each awaited so the next stacks on
   * it), leaving the operator's slot/size selection alone. Used for ?drops= at
   * boot and exposed on the debug API. Stops at the first failure.
   */
  const applyDrops = async (drops: readonly Drop[]): Promise<void> => {
    for (const d of drops) {
      if (destroyed || !sim) return;
      const { latent, key } = await dropLatent(d.pigment);
      const size = PIGMENT_CHUNK_SIZES.findIndex((s) => s.key === d.size);
      await injectLatent(latent, d.slot - 1, size < 0 ? DEFAULT_CHUNK_SIZE : size, key);
    }
  };

  /** index.html URL that reproduces this session's start: the drop log, plus batch/preset when set. */
  const startLink = (): string => {
    // drops, the batch, preset and render scale (each when pinned), the stamped text and every mill parameter
    // that differs from its default.
    // The batch, the gap and the render scale are written only when they were set on purpose: left alone
    // they are the preset's (or follow the frame rate), which the link's reader gets for its own preset. A gap pinned to the value formatMillQuery takes for the default is passed
    // beside the parameters so it is not dropped.
    const live = sim ? sim.params : initialParams;
    const pinnedDefault = gapPinned && isDefaultParam('gap', live.gap);
    const settings = formatMillQuery({ experimental, drops: dropLog, batch: batchPinned ? batch : undefined, preset: presetPinned ? preset : undefined,
      params: gapPinned ? live : { ...live, gap: DEFAULT_PARAMS.gap }, roll: longRoll ? 'long' : 'double',
      stamp: stampedText, ink: stampedInk }, pinnedDefault ? [['gap', String(live.gap)]] : []);
    const q = settings + (scalePinned ? `${settings ? '&' : ''}scale=${renderScale}` : '');
    return `${location.origin}${location.pathname}${q ? `?${q}` : ''}`;
  };

  const copyStartLink = (): void => {
    const link = startLink();
    const n = dropLog.length;
    const what = n ? `starts with ${n} pigment chunk${n === 1 ? '' : 's'}` : 'no pigments dropped yet';
    const fallback = (): void => hud.showHint(`Start link (${what}): ${link}`, 12000);
    const write = navigator.clipboard?.writeText(link);
    if (write) write.then(() => hud.showHint(`Link copied: ${what}`, 4000)).catch(fallback);
    else fallback();
  };
  // --- stamping a picture on the bank ----------------------------------------------
  /** Stamp a raster of latents on the bank (fitted to its footprint unless `place` says where). */
  const stampImage = (image: StampImage, place = fitStamp(image.width, image.height, 1, sim?.params.guideWidth)): void => {
    if (!sim) return;
    sim.stampImage(image, place);
  };
  /** Draw `source` at stamp resolution, convert the pixels to latents with mixbox.js and stamp them on the bank. */
  const stampPixels = async (source: CanvasImageSource, width: number, height: number, what: string): Promise<void> => {
    const dims = stampDims(width, height);
    const cv = document.createElement('canvas');
    cv.width = dims.width;
    cv.height = dims.height;
    const g = cv.getContext('2d', { willReadFrequently: true });
    if (!g) throw new Error('no 2D canvas to rasterise the picture');
    g.drawImage(source, 0, 0, dims.width, dims.height);
    const px = g.getImageData(0, 0, dims.width, dims.height).data;
    const mb = await loadMixbox();
    const image = rgbaToStamp(px, dims.width, dims.height, (r, gg, b) => mb.floatRgbToLatent(r, gg, b) ?? BASE_LATENT);
    if (!sim) return;
    stampImage(image);
    hud.showHint(`Stamped ${what} on the bank (${dims.width}×${dims.height})${sim.paused ? ': press Play to mill it' : ''}`, 4000);
  };
  /** Stamp an image file the operator picked or dropped on the mill. */
  const stampFile = (file: File): void => {
    if (!file.type.startsWith('image/')) { hud.showHint(`${file.name || 'That file'} is not an image`, 3000); return; }
    hud.setError(null);
    createImageBitmap(file)
      .then((bmp) => stampPixels(bmp, bmp.width, bmp.height, file.name || 'the picture').finally(() => bmp.close()))
      .catch((e) => reportError('Stamp failed', e));
  };
  /** Stamp a line of text (bold, one colour) across the bank: a pigment name or '#rrggbb' as the ink, black by default. */
  const stampText = (text: string, ink?: string): void => {
    const line = parseStampText(text);
    if (!line || !sim) return;
    const cv = document.createElement('canvas');
    const g = cv.getContext('2d', { willReadFrequently: true });
    if (!g) throw new Error('no 2D canvas to draw the text');
    const font = 'bold 96px system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif';
    g.font = font;
    const m = g.measureText(line);
    const pad = 12;
    const w = Math.ceil(m.width) + 2 * pad;
    const h = Math.ceil((m.actualBoundingBoxAscent || 72) + (m.actualBoundingBoxDescent || 24)) + 2 * pad;
    cv.width = w;
    cv.height = h;
    g.font = font;
    g.textBaseline = 'alphabetic';
    g.fillStyle = '#000';
    g.fillText(line, pad, pad + (m.actualBoundingBoxAscent || 72));
    const key = parseInk(ink);
    const pigment = key ? findPigment(key) : undefined;
    const latent = pigment?.latent ?? PIGMENTS.ivoryBlack.latent;
    const done = (): void => {
      stampedText = line;
      stampedInk = key;
      hud.showHint(`Stamped "${line}" on the bank${sim?.paused ? ': press Play to mill it' : ''}`, 4000);
    };
    if (pigment || !key) {
      // one colour: no need for mixbox, the pixels' alpha carries the lettering
      const dims = stampDims(w, h);
      const small = document.createElement('canvas');
      small.width = dims.width;
      small.height = dims.height;
      const sg = small.getContext('2d', { willReadFrequently: true });
      if (!sg) throw new Error('no 2D canvas to rasterise the text');
      sg.drawImage(cv, 0, 0, dims.width, dims.height);
      const px = sg.getImageData(0, 0, dims.width, dims.height).data;
      stampImage(rgbaToStamp(px, dims.width, dims.height, () => latent));
      done();
      return;
    }
    // a custom hex colour: draw in it and let mixbox convert
    g.fillStyle = key;
    g.fillText(line, pad, pad + (m.actualBoundingBoxAscent || 72));
    stampPixels(cv, w, h, `"${line}"`).then(done).catch((e) => reportError('Stamp failed', e));
  };
  // an image file dragged onto the mill is stamped on the bank
  canvas.addEventListener('dragover', (ev) => {
    if (ev.dataTransfer?.types.includes('Files')) { ev.preventDefault(); ev.dataTransfer.dropEffect = 'copy'; }
  });
  canvas.addEventListener('drop', (ev) => {
    const f = ev.dataTransfer?.files?.[0];
    if (!f) return;
    ev.preventDefault();
    stampFile(f);
  });

  const withSim = (what: string, fn: (s: GpuMpmSim) => void): void => {
    if (!sim) return;
    try { fn(sim); } catch (e) { reportError(what, e); }
  };
  const togglePause = (): void => {
    if (!sim) return;
    sim.paused = !sim.paused;
    palette.setPaused(sim.paused);
    paintStats(true);
  };

  // cut & fold alternates ends, as an operator does: cut from the left, then from the right
  let flopSide: 'left' | 'right' = 'left';
  const cutFlop = (): void => withSim('cutAndFlop failed', (s) => {
    if (s.operatorBusy) return;
    s.cutAndFlop(flopSide);
    const passes = s.operatorHandTimes.passes;
    hud.showHint(`Cut & fold: the sheet is cut across at the crown, its edge lifted and flopped back onto the front roll for the rolls to pull in, ${passes} ${passes === 1 ? 'pass' : 'passes'} (${flopSide} hand)`, 3500);
    flopSide = flopSide === 'left' ? 'right' : 'left';
  });

  const palette = new Palette(root, {
    onPigment: (key) => {
      const p = findPigment(key);
      void injectLatent(p?.latent ?? BASE_LATENT, undefined, undefined, p?.key);
    },
    onCutFlop: cutFlop,
    onStampFile: stampFile,
    onSlot: (i) => {
      dropSlot = i;
      hud.showHint(`Pigment drops at slot ${i + 1} of ${DROP_SLOTS} (left to right along the roll)`, 2500);
    },
    onChunkSize: (i) => { chunkSize = i; chunkHint(); },
    onCustom: (hex) => {
      hud.setError(null);
      rgbToLatentAsync(hex).then((latent) => injectLatent(latent, undefined, undefined, hex.toLowerCase())).catch((e) => reportError('Custom colour failed', e));
    },
    onCutFold: () => withSim('cutAndFold failed', (s) => s.cutAndFold()),
    onClear: () => withSim('clearPigment failed', (s) => s.clearPigment()),
    onReset: () => { resetBatch(); hud.setError(null); },
    onTogglePause: togglePause
  }, undefined, dropSlot, chunkSize);

  /** Reset: a fresh batch. It is seeded between the side guides, so when they have been moved since this
      simulator was built the simulator is rebuilt (the particle buffers are sized by the seeded batch). */
  function resetBatch(): void {
    if (sim && guideOpen(sim.params.guideWidth) !== sim.stats.guideSeeded) {
      stampedText = '';
      stampedInk = undefined;
      void rebuildSim(preset, batch, true);
      return;
    }
    withSim('reset failed', (s) => { s.reset(); dropLog.length = 0; stampedText = ''; stampedInk = undefined; });
  }

  const nudge = (key: 'omega' | 'gap', dir: 1 | -1): void => {
    if (!sim) return;
    const notch = key === 'omega' ? 0.25 : 0.005;
    if (key === 'gap') gapPinned = true;
    sim.params[key] = clampParam(key, sim.params[key] + dir * notch, experimental);
    panel.setParams(sim.params);
  };
  const removeKeys = installKeyboard(window, {
    togglePause,
    reset: () => resetBatch(),
    cutFold: () => withSim('cutAndFold failed', (s) => s.cutAndFold()),
    cutFlop,
    pigment: (i) => { const key = palette.order[i]; if (key) tapPigment(key); },
    speed: (d) => nudge('omega', d),
    gap: (d) => nudge('gap', d),
    slot: (d) => {
      setDropSlot(dropSlot + d);
      hud.showHint(`Pigment drops at slot ${dropSlot + 1} of ${DROP_SLOTS} (left to right along the roll)`, 2500);
    },
    chunkSize: (d) => { setChunkSize(chunkSize + d); chunkHint(); },
    togglePanel: () => panel.toggle()
  });

  // --- stats --------------------------------------------------------------------
  const gridText = (s: GpuMpmSim): string => {
    const f = s.volumes.fineDims;
    const fine = f.nx !== s.dims.nx ? ` · colour ${f.nx}×${f.ny}×${f.nz}` : '';
    return `${s.dims.nx}×${s.dims.ny}×${s.dims.nz}${fine}`;
  };
  const fpsNow = (): number => (frameTimes.length ? frameTimes.length / frameTimeSum : 0);
  const paintStats = (force = false): void => {
    if (!sim) return;
    const now = performance.now();
    if (!force && now - lastStatsPaint < 250) return;
    lastStatsPaint = now;
    const fps = fpsNow();
    const msFrame = frameTimes.length ? (frameTimeSum / frameTimes.length) * 1000 : 0;
    const st = sim.stats;
    const simSpeed = sim.paused ? 0 : st.simSecondsPerFrame * fps;
    const litres = materialLitres(st.particleCount, sim.dims.h);
    hud.setStatus({ preset, particles: st.particleCount, grid: gridText(sim), fps, msFrame, simSpeed, paused: sim.paused, litres, kg: litres * SILICONE_KG_PER_LITRE });
    panel.setStats({
      particles: st.particleCount, grid: gridText(sim), fps, msFrame, simSpeed,
      gpuMs: st.lastStepGpuMs, simTime: st.simTime, adapter: ctx.caps.adapterDescription
    });
  };
  const recordFrameTime = (dt: number): void => {
    frameTimes.push(dt);
    frameTimeSum += dt;
    if (frameTimes.length > STATS_WINDOW) frameTimeSum -= frameTimes.shift() ?? 0;
  };

  // --- frame ----------------------------------------------------------------------
  /**
   * One frame: resize, (optionally) step the sim, render, submit. A throwing
   * sim.step is reported in the HUD, pauses the sim and the frame is still
   * rendered on a fresh encoder; a throwing render is reported and skipped.
   * `render = false` steps without drawing (stepFrames() draws only its last
   * frame: the ray march is the bulk of a frame on a software GPU).
   */
  const runFrame = (frameDt: number, forceStep = false, render = true): void => {
    if (destroyed || !sim || !renderer) return;
    if (render) { try { renderer.resize(); } catch (e) { reportError('resize failed', e); } }
    if (autoOrbit && !(orbit?.active ?? false)) renderer.camera.yaw += frameDt * AUTO_ORBIT_RATE;

    let encoder = device.createCommandEncoder({ label: 'colormill frame' });
    const wasPaused = sim.paused;
    let stepped = false;
    if (forceStep) sim.paused = false;
    if (!sim.paused) {
      try {
        sim.step(encoder, frameDt);
        stepped = true;
      } catch (e) {
        reportError('Simulation step failed', e);
        sim.paused = true;
        palette.setPaused(true);
        encoder = device.createCommandEncoder({ label: 'colormill frame (render only)' });
      }
    }
    if (forceStep && !sim.paused) sim.paused = wasPaused;
    if (!render) {
      device.queue.submit([encoder.finish()]);
      return;
    }

    const st = sim.stats;
    try {
      const drew = renderer.render(encoder, {
        params: sim.params,
        rollerAngleFront: st.rollerAngleFront,
        rollerAngleBack: st.rollerAngleBack,
        guideOpen: st.guideOpen,
        timeSeconds: (performance.now() - startTime) / 1000
      });
      if (drew === false && !stepped) return;
    } catch (e) {
      reportError('Render failed', e);
      return;
    }
    device.queue.submit([encoder.finish()]);
  };

  const frame = (now: number): void => {
    if (destroyed) return;
    rafId = requestAnimationFrame(frame);
    if (document.hidden || stepping || rebuilding) { lastFrameTime = now; return; }
    const dt = lastFrameTime ? Math.min(0.1, Math.max(0.001, (now - lastFrameTime) / 1000)) : 1 / 60;
    lastFrameTime = now;
    runFrame(dt);
    recordFrameTime(dt);
    paintStats();
    adaptQuality(now);
  };

  const adaptQuality = (now: number): void => {
    if (!adaptive || !sim || rebuilding || sim.paused || frameTimes.length < STATS_WINDOW) return;
    const msFrame = (frameTimeSum / frameTimes.length) * 1000;
    if (msFrame < ADAPT_SLOW_MS) { slowSince = 0; return; }
    if (!slowSince) { slowSince = now; return; }
    if (now - slowSince < ADAPT_SETTLE_SECONDS * 1000) return;
    // Reduce pixel work before sacrificing material detail and rebuilding the bank.
    if (adaptiveResolution && renderer?.renderScale !== undefined && renderScale > 0.5) {
      renderScale = Math.max(0.5, Math.round((renderScale - 0.15) * 100) / 100);
      renderer.renderScale = renderScale;
      panel.setRenderScale(renderScale);
      frameTimes.length = 0;
      frameTimeSum = 0;
      slowSince = 0;
      hud.showHint(`Lowering render resolution to ${Math.round(renderScale * 100)}% to improve frame rate`, 6000);
      return;
    }
    const idx = PRESET_ORDER.indexOf(preset);
    if (idx <= 0) { adaptive = false; return; }
    const next = PRESET_ORDER[idx - 1];
    slowSince = 0;
    hud.showHint(`Frame time ${msFrame.toFixed(0)} ms: lowering quality to ${next} (choose a preset in the panel to pin it)`, 9000);
    void setQuality(next);
  };

  const onVisibility = (): void => {
    if (document.hidden) {
      lastFrameTime = 0;
    } else {
      // drop the stats window so the pause does not show as a huge frame
      frameTimes.length = 0;
      frameTimeSum = 0;
    }
  };
  document.addEventListener('visibilitychange', onVisibility);

  // --- build / rebuild --------------------------------------------------------------
  // material constants can be overridden from the URL for experiments (?E=30&flowIndex=0.4)
  const materialOverride: { -readonly [K in keyof MaterialConstants]: number } = { ...DEFAULT_MATERIAL };
  for (const k of ['E', 'nu', 'yieldStress', 'consistency', 'flowIndex', 'densityTolerance', 'volumeMin', 'volumeMax'] as const) {
    const v = parseFloat(query.get(k) ?? '');
    if (Number.isFinite(v) && v >= 0 && (v > 0 || k === 'densityTolerance')) materialOverride[k] = v;
  }
  const material: MaterialConstants = materialOverride;
  // ... and the agglomerate kinetics (?cohesiveStress=1.4&erosionRate=0.2; erosionRate=0 turns them off)
  const agglomerateOverride: { -readonly [K in keyof AgglomerateConstants]: number } = { ...DEFAULT_AGGLOMERATE };
  for (const k of ['cohesiveStress', 'erosionRate', 'ruptureStress', 'ruptureRate'] as const) {
    const v = parseFloat(query.get(k) ?? '');
    if (Number.isFinite(v) && v >= 0) agglomerateOverride[k] = v;
  }
  const agglomerate: AgglomerateConstants = agglomerateOverride;
  const tackQuery = parseFloat(query.get('tack') ?? '');
  const tackCells = Number.isFinite(tackQuery) && tackQuery > 0 ? tackQuery : undefined;
  // experiment: the colour raster's resolution in cells per unit (?colour=32 puts it on the
  // solver grid, the look before the colour raster existed; the preset's value otherwise)
  const colourQuery = parseFloat(query.get('colour') ?? '');
  const colourCells = Number.isFinite(colourQuery) && colourQuery >= 16 && colourQuery <= 160 ? colourQuery : undefined;
  const buildConfig = (p: QualityPreset, params: MillParams, b: number = batch): MillConfig => ({
    quality: colourCells !== undefined ? { ...QUALITY_PRESETS[p], colourCellsPerUnit: colourCells } : QUALITY_PRESETS[p],
    material,
    agglomerate,
    params: { ...params, ...(tackCells !== undefined ? { tackCells } : {}) },
    batch: b
  });

  /** Rebuild the sim at a preset and batch size (both re-seed the bank); `force` rebuilds at the same ones
      (a reset after the side guides were moved). */
  async function rebuildSim(p: QualityPreset, b: number, force = false): Promise<void> {
    if (!sim || !renderer || rebuilding || (p === preset && b === batch && !force)) { panel.setQuality(preset); panel.setBatch(batch); return; }
    rebuilding = true;
    panel.setQualityEnabled(false);
    const old = sim;
    hud.setText(`rebuilding at ${p}, batch ${b}× (~${estimateParticleCount(QUALITY_PRESETS[p], b).toLocaleString()} particles)…`);
    await nextPaint();
    try {
      // an unpinned gap follows the preset's grid
      const params = gapPinned || p === preset ? old.params : { ...old.params, gap: QUALITY_PRESETS[p].gap };
      const next = opts.makeSim(device, buildConfig(p, params, b));
      next.rollStyle = longRoll ? 'long' : 'double';
      try {
        await next.ready;
      } catch (e) {
        next.destroy();
        throw e;
      }
      next.paused = old.paused;
      renderer.setVolumes(next.volumes);
      renderer.reflections = p !== 'low';
      sim = next;
      preset = p;
      batch = b;
      old.destroy();
      dropLog.length = 0; // the new bank starts clean
      frameTimes.length = 0;
      frameTimeSum = 0;
      hud.setError(null);
      runFrame(1 / 60);
      await device.queue.onSubmittedWorkDone();
    } catch (e) {
      reportError(`Could not switch to ${p} / batch ${b}×`, e);
      if (sim === old) { try { renderer.setVolumes(old.volumes); } catch { /* keep going */ } }
    } finally {
      rebuilding = false;
      panel.setQualityEnabled(true);
      panel.setQuality(preset);
      panel.setBatch(batch);
      panel.setParams(sim.params);
      paintStats(true);
    }
  }
  const setQuality = (p: QualityPreset): Promise<void> => rebuildSim(p, batchFor(p));

  // --- construct sim + renderer -------------------------------------------------------
  overlay.setProgress(`Building the ${preset} simulation (${chosen.reason}, ~${estimateParticleCount(QUALITY_PRESETS[preset]).toLocaleString()} particles)…`);
  hud.setText(`${preset} · ${gridDims(QUALITY_PRESETS[preset]).nx}³-ish grid · building…`);
  await nextPaint();
  try {
    sim = opts.makeSim(device, buildConfig(preset, initialParams));
    await sim.ready;
    sim.paused = startPaused;
    sim.rollStyle = longRoll ? 'long' : 'double';
  } catch (e) {
    reportError('Could not build the simulation', e);
    overlay.showError('Could not start the simulation', errorMessage(e));
    throw e;
  }
  overlay.setProgress('Compiling the renderer…');
  await nextPaint();
  try {
    renderer = opts.makeRenderer(ctx, canvas);
    renderer.renderScale = renderScale;
    renderer.reflections = preset !== 'low';   // the roll mirror's march is not worth its samples on the low preset's GPUs
    if (offscreen) renderer.setPresentation?.(false);
    const isoQuery = parseFloat(query.get('iso') ?? '');
    if (Number.isFinite(isoQuery) && isoQuery > 0.05 && isoQuery < 1) renderer.iso = isoQuery;   // debug: iso-surface threshold
    const debugQuery = query.get('debug');   // debug: the putty's normal, or how firm it is, as a colour
    if (debugQuery === 'normal' || debugQuery === 'firm') renderer.debugView = debugQuery === 'normal' ? 1 : 2;
    const reachQuery = parseFloat(query.get('reach') ?? '');   // debug: reach of the normal's filter, texels
    if (Number.isFinite(reachQuery) && reachQuery >= 0 && reachQuery <= 3) renderer.normalReachOverride = reachQuery;
    // colour mode (?render=depth|surface; the drawer's toggle changes it live)
    const renderQuery = query.get('render');
    if (renderQuery === 'depth' || renderQuery === 'surface') renderer.mode = renderQuery;
    panel.setSurfaceColour(renderer.mode !== 'depth');
    renderer.setVolumes(sim.volumes);
  } catch (e) {
    reportError('Could not build the renderer', e);
    overlay.showError('Could not start the renderer', errorMessage(e));
    throw e;
  }
  const stopAutoOrbit = (): void => {
    if (autoOrbit) { autoOrbit = false; panel.setAutoOrbit(false); }
  };
  if (opts.attachCameraControls) {
    detachControls = opts.attachCameraControls(canvas, renderer.camera, stopAutoOrbit);
  } else {
    orbit = installOrbitControls(canvas, renderer.camera, () => renderer?.resetCamera(), { onInteract: stopAutoOrbit });
  }
  panel.setParams(sim.params);
  palette.setPaused(sim.paused);

  // --- debug api ------------------------------------------------------------------------
  const api: DebugApi = {
    get renderer() { return renderer as Renderer; },
    get sim(): GpuMpmSim { return sim as GpuMpmSim; },
    async stepFrames(n: number): Promise<void> {
      stepping = true;
      try {
        for (let i = 0; i < n; i++) runFrame(1 / 60, true, i === n - 1);
        await device.queue.onSubmittedWorkDone();
        paintStats(true);
      } finally {
        stepping = false;
      }
    },
    snapshot(): Promise<ParticleSnapshot> { return (sim as GpuMpmSim).readParticles(); },
    stats(): SimStats { return (sim as GpuMpmSim).stats; },
    async inventory(): Promise<PigmentInventory> { return pigmentInventory(await (sim as GpuMpmSim).readParticles()); },
    async mixing(): Promise<MixingMetrics> {
      return mixingMetrics(await (sim as GpuMpmSim).readParticles());
    },
    async nipDiagnostics(frames: number) {
      const s = sim as GpuMpmSim;
      const a = await s.readParticles();
      const ca = await s.readCounters();
      const t0 = s.stats.simTime;
      await api.stepFrames(frames);
      const b = await s.readParticles();
      const cb = await s.readCounters();
      return nipDiagnostics(a, b, {
        dims: s.stats.grid, params: s.params, dt: s.quality.dt, seconds: s.stats.simTime - t0,
        soundSpeed: soundSpeed(s.config.material),
        resets: (cb.resets - ca.resets) >>> 0, pushOuts: (cb.pushOuts - ca.pushOuts) >>> 0
      });
    },
    tapPigment,
    setDropSlot,
    get dropSlot(): number { return dropSlot; },
    setChunkSize,
    get chunkSize(): number { return chunkSize; },
    get dropLog(): readonly Drop[] { return dropLog; },
    startLink,
    applyDrops,
    stampText,
    stampImage,
    setQuality,
    async screenshot() {
      const r = renderer as Renderer;
      if (!r.renderToPixels) throw new Error('renderer has no offscreen readback');
      const st = (sim as GpuMpmSim).stats;
      return r.renderToPixels({
        params: (sim as GpuMpmSim).params,
        rollerAngleFront: st.rollerAngleFront,
        rollerAngleBack: st.rollerAngleBack,
        guideOpen: st.guideOpen,
        timeSeconds: (performance.now() - startTime) / 1000
      });
    },
    get ready(): boolean { return ready; }
  };
  window.__colormill = api;

  // --- first frame, then go -----------------------------------------------------------
  overlay.setProgress('First frame…');
  startTime = performance.now();
  try {
    runFrame(1 / 60);
    await device.queue.onSubmittedWorkDone();
  } catch (e) {
    reportError('First frame failed', e);
  }
  overlay.hide();
  ready = true;
  paintStats(true);
  hud.showHint('Tap a colour to drop pigmented putty on the bank (the strip picks where along the roll) · Cut & fold / Cut & roll mix across the width · drag to orbit');
  canvas.focus({ preventScroll: true });
  rafId = requestAnimationFrame(frame);

  // ?stamp=: the linked text on the bank now that it is up
  if (stampedText) {
    try { stampText(stampedText, stampedInk); } catch (e) { reportError('Could not stamp the linked text', e); }
  }
  // ?drops=: set the linked chunks down now that the bank is up (each awaited so they stack)
  if (initialDrops.length) {
    const n = initialDrops.length;
    applyDrops(initialDrops)
      .then(() => hud.showHint(`Started with ${n} pigment chunk${n === 1 ? '' : 's'} from the link`, 5000))
      .catch((e) => reportError('Could not apply the linked pigment drops', e));
  }

  const handle: AppHandle = {
    get sim() { return sim as GpuMpmSim; },
    get renderer() { return renderer as Renderer; },
    ctx,
    get preset() { return preset; },
    destroy() {
      if (destroyed) return;
      destroyed = true;
      ready = false;
      if (rafId) cancelAnimationFrame(rafId);
      rafId = 0;
      document.removeEventListener('visibilitychange', onVisibility);
      removeKeys();
      orbit?.destroy();
      detachControls?.();
      if (window.__colormill === api) delete window.__colormill;
      try { renderer?.destroy(); } catch (e) { console.error(e); }
      try { sim?.destroy(); } catch (e) { console.error(e); }
      palette.destroy();
      panel.destroy();
      hud.destroy();
      overlay.destroy();
      canvas.remove();
      root.classList.remove('cm-app');
    }
  };
  return handle;
}
