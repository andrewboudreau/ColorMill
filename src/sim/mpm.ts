/**
 * ColorMill v2 — WebGPU compute MLS-MPM solver for the two-roll mill.
 * Implements GpuMpmSim (src/sim/types.ts) per docs/design-v2.md §1–§7.
 *
 * Storage is structure-of-arrays: positions and velocities as vec4 (xyz + pad,
 * one 16-byte load each); one matrix buffer of MAT_FLOATS (28) floats a particle,
 * read and written as 7 vec4: the premultiplied P2G affine matrix
 * −dt·pVol·(4/h²)·stressScale·τ + pMass·C (produced by g2p so p2g reads one matrix
 * and repeats no SVD), F and C, each 9 floats row-major, and a spare; latent (7),
 * flags (u32) and the cut-and-fold start pose (vec4: p0 + arc). Grid
 * accumulators are i32 fixed point (mass 2^20, momentum 2^16, latent·mass 2^18)
 * plus a vec4 f32 velocity grid. The render volume is four rgba16float 3D
 * storage textures. readParticles() converts the vec4 arrays back to the
 * xyz-interleaved ParticleSnapshot layout.
 */
import {
  DEFAULT_AGGLOMERATE, DEFAULT_PARAMS, agglomerateRateScale, PIGMENT_POOL_FRACTION,
  GEOMETRY, GUIDE_SPEED, bankTopY, bulkModulus, colourGridDims, gridDims, guideOpen, guideSpan, guideTopY, lameParameters, rollerPoses, seedBankPositions,
  type GridDims, type MillConfig, type MillParams, type QualitySettings, type RollStyle
} from '../config/mill';
import type {
  GpuMpmSim, GpuMpmSimOptions, Latent, ParticleSnapshot, RenderVolumes, SimStats, StampImage, StampPlacement
} from './types';
import { STAMP_FLOATS_PER_PIXEL, STAMP_MAX_PIXELS, stampDepth } from '../stamp';
import { STORAGE_BUFFERS_NEEDED } from '../gpu/device';
import { CHUNK_HEADER, CHUNK_MAX, CHUNK_WORDS, ChunkSlots, chunkFeedSpeed } from './chunks';
import commonSrc from './shaders/common.wgsl?raw';
import clearSrc from './shaders/clear.wgsl?raw';
import p2gSrc from './shaders/p2g.wgsl?raw';
import gridSrc from './shaders/grid.wgsl?raw';
import g2pSrc from './shaders/g2p.wgsl?raw';
import rasterSrc from './shaders/raster.wgsl?raw';
import disperseSrc from './shaders/disperse.wgsl?raw';
import laminaSrc from './shaders/lamina.wgsl?raw';
import laminaCommonSrc from './shaders/lamina_common.wgsl?raw';
import packSrc from './shaders/pack.wgsl?raw';
import injectSrc from './shaders/inject.wgsl?raw';
import resetSrc from './shaders/reset.wgsl?raw';
import foldSrc from './shaders/fold.wgsl?raw';
import stampSrc from './shaders/stamp.wgsl?raw';
import boxSrc from './shaders/box.wgsl?raw';
import chunkSrc from './shaders/chunk.wgsl?raw';

/** Titanium White base latent (src/sim/mixbox.c MB_WHITE). */
export const WHITE_LATENT: Latent = [0, 0, 0, 1, 0.00481862, 0.00021851, 0.00295198];

/**
 * Lamina kinematics (lamina.wgsl) once a substep, from that substep's C, or once a frame from the
 * last substep's C over the whole frame. Per substep is the integral the model means; per frame costs
 * one dispatch instead of 8 to 16 and measured the same (mean ln(s0 / s) of the pigment after 20 s of
 * milling: 1.88 against 1.88 at low, 3.22 against 3.25 at high; a bank at rest does not thin either way).
 */
export const LAMINA_PER_SUBSTEP = false;

/**
 * How far past the roll surfaces the nip's velocity profile is carried on into the rolls' nodes, in gaps
 * (grid.wgsl, design §3.3). 0 holds the nodes inside a roll at that roll's surface speed and the particles'
 * C then reads 0.6 to 0.67 of the nominal shear rate; 0.6 covers the stencil of a particle in the middle of
 * a 1.3 cell gap and reads 0.9 to 0.95. 1.2 and more measure the same in steady milling, and at `high` the
 * fastest particle of a cut & fold went from 0.96 to 1.22 of twice the roll speed.
 */
export const NIP_PROFILE_REACH = 0.6;

/** The matrix buffer (common.wgsl: MAT_STRIDE vec4 = 28 floats a particle): where the P2G affine matrix, F and C start, 9 floats each. */
export const MAT_FLOATS = 28;
export const MAT_AFFINE = 0;
export const MAT_F = 9;
export const MAT_C = 18;

/** Workgroup sizes shared with the shaders (particleIndex() assumes 128). */
export const PARTICLE_WG = 128;
export const GRID_WG = 4;
/** The material's box buffer (box.wgsl; the word offsets mirror common.wgsl). */
/** flags of a held chunk particle: kinematic (bit 0) and a chunk's (bit 2) */
const CHUNK_HELD = 5;
const BOX_WORDS = 48;
const BOX_FINE = 32;
const BOX_FINE_RANGE = 36;
const BOX_FINE_PREV = 40;
/** The colour raster's cell is FINE_K / 8 finest cells; 8 is the finest (common.wgsl). */
const FINE_K_MIN = 8;
const BOX_ACC = 0;
const BOX_GRID = 6;
const BOX_LAST = 12;
const BOX_FRAME = 18;
const BOX_PREV = 24;
/** G2P's diagnostic counters (common.wgsl BOX_DIAG): F resets, roller push-outs. */
const BOX_DIAG = 44;
/** Indirect dispatch arguments box.wgsl writes: the grid update's at word 0, the raster clear and pack's at word 4,
 *  the colour raster's at word 8. */
const BOX_ARG_WORDS = 12;
const BOX_ARG_FINE = 8;
const BOX_ARG_GRID = 0;
const BOX_ARG_FRAME = 4;
/** Uniform ring stride (>= minUniformBufferOffsetAlignment). */
const UNIFORM_STRIDE = 512;
/** Operator move (design §6): roll the material off the mill into a log (peel and wind,
 * then lift: rollSeconds(omega)), then put it back: dropped whole onto the nip
 * (params.logFeed = 0) or lowered in end-first at params.logFeed units/s. */
/** Pigment load of a masterbatch chunk (mirrors PIGMENT_LOAD in common.wgsl). The clear base
 * carries load 0: pigment is an opaque colourant in a transparent medium, so a node's colour
 * is the Mixbox mix of the pigments present and its load per unit mass sets the opacity. */
export const PIGMENT_LOAD = 12.0;
/** Peel and wind (mirrors WIND_* in fold.wgsl): the coil winds on the crown of the front roll
 * (WIND_CONTACT, the angle around the front axis from the nip in the direction of rotation), so
 * the sheet from the nip exit round to the crown, 1.5 pi R of arc, is wound in; the bank beyond the
 * crown is the core and gathers at once. The wind runs at the roll's own surface speed, or faster
 * so it takes at most WIND_MAX_SECONDS; a hop from the roll onto the coil takes WIND_HOP_SECONDS;
 * the finished coil then swings up to the standing pose in LIFT_SECONDS. */
export const WIND_CONTACT = 1.5 * Math.PI;
export const WIND_MAX_SECONDS = 2.5;
export const WIND_HOP_SECONDS = 0.3;
/** The full-width roll is then folded in half (the x >= L/2 half over onto the other) ... */
export const DOUBLE_SECONDS = 0.5;
/** ... and the doubled roll swings up to the standing pose. */
export const LIFT_SECONDS = 0.6;
/** Arc of sheet the wind takes in: from the nip exit round to the crown. */
export function windArc(): number {
  return WIND_CONTACT * GEOMETRY.radius;
}
/** Wind speed along the arc for a roll speed omega (rad/s): the roll's surface speed, floored so the wind never takes longer than WIND_MAX_SECONDS. */
export function windSpeed(omega: number): number {
  return Math.max(Math.abs(omega) * GEOMETRY.radius, windArc() / WIND_MAX_SECONDS);
}
/** Length of the wind phase at roll speed omega: the last arc reaches the crown, then its hop. */
export function windSeconds(omega: number): number {
  return windArc() / windSpeed(omega) + WIND_HOP_SECONDS;
}
/** Length of the whole roll phase (wind, double unless the roll is kept long, lift) at roll speed omega;
 * the log stands over the nip after it. */
export function rollSeconds(omega: number, long = false): number {
  return windSeconds(omega) + (long ? 0 : DOUBLE_SECONDS) + LIFT_SECONDS;
}
/** The roll phase at the default roll speed (≈ 2.5 s). */
export const FOLD_ROLL_SECONDS = rollSeconds(DEFAULT_PARAMS.omega);
export const FOLD_TILT = 0.42;                // log axis tilt from vertical toward the viewer (rad)
/** The long single roll (rollStyle 'long') leans further so its full length clears the ceiling: 0.85 rad
 * puts the top of a 1.5 roll at about 2.1 and its far end 1.9 toward the viewer. */
export const FOLD_TILT_LONG = 0.85;
/** Arc bins and depth slices of the fold's thickness histogram, and floats per bin in its tables (mirror NB / NS / TS in fold.wgsl). */
export const FOLD_BINS = 128;
export const FOLD_SLICES = 32;
export const FOLD_TABLE_STRIDE = 16;
/** Total script length for a given feed: roll, then either let the whole log go (a
 * substep later) or lower it (the material folded in half: L/2 long, plus the
 * tilted end face of a log up to ~0.7 units across) through the nip. */
export function foldDuration(logFeed: number, omega: number = DEFAULT_PARAMS.omega, long = false): number {
  const roll = rollSeconds(omega, long);
  if (!(logFeed > 0)) return roll + 0.02;
  return roll + ((long ? 1 : 0.5) * GEOMETRY.length + 0.6) / logFeed + 0.3;
}
/** Cut & fold (fold.wgsl, design §6b): the sheet is cut across at the crown and the operator's hand takes
 * the cut edge (a band HAND_CELLS deep along the arc, the full width); only that band is scripted. One
 * pass is lift, pull, drop: the band is lifted off the crown over HAND_LIFT_SECONDS while its speed back
 * over the mill ramps up to the roll's own (windSpeed; the roll carries the sheet past the cut away,
 * opening the cut), pulled back over the top of the roll at that speed to just past the crown (handPull:
 * HAND_PULL of the way from the front crown to the back one, short of the nip), and let go there with
 * the hand's velocity, so the cut flap flops back onto the front roll and the bank, folded over itself,
 * for the roll to carry into the nip. The rest of the sheet follows the hand through the grid (P2G
 * scatters a hand particle's mass and momentum), peels off the crown, hangs from the hand, and falls.
 * The operator makes params.foldPasses such passes in a row, HAND_GAP_SECONDS apart, each a fresh cut
 * at the crown. (Hauling the edge to the back roll pulled too hard: a sheet's length stretched across
 * the mill instead of a flap flopped over.) */
export const HAND_LIFT_SECONDS = 0.3;
/** How far back the hand pulls the edge, as a fraction of the way from the front crown to the back one:
 * just past the crown, short of the nip (which is half way). */
export const HAND_PULL = 0.35;
/** Between passes: the dropped fold lands and the roll brings fresh sheet up to the crown. */
export const HAND_GAP_SECONDS = 0.4;
/** From the front roll's crown to the back roll's. */
export function handBack(gap: number): number {
  return 2 * GEOMETRY.radius + gap;
}
/** How far back the hand pulls the edge before dropping it. */
export function handPull(gap: number): number {
  return HAND_PULL * handBack(gap);
}
/** The cut & fold's timeline at roll speed omega (sim seconds from the start of the move). */
export interface HandTimes {
  /** the hand's pulling speed over the mill: the roll's own surface speed (floored) */
  readonly speed: number;
  /** how long the lift takes (the speed ramps up over it) */
  readonly lift: number;
  /** one pass, lift to drop */
  readonly pass: number;
  /** the gap between passes */
  readonly gap: number;
  /** how many passes */
  readonly passes: number;
  /** when each pass drops its edge */
  readonly drops: readonly number[];
  /** when the last edge is dropped: the end of the move */
  readonly end: number;
}
/** Mirrors handOffset() in fold.wgsl: the lift's speed ramp is a smoothstep, so the lift covers half a lift's
 * worth of pulling, and the pull then takes the rest of the way (handPull) at the roll's speed. */
export function handTimes(omega: number, gap: number = DEFAULT_PARAMS.gap, passes: number = DEFAULT_PARAMS.foldPasses): HandTimes {
  const v = windSpeed(omega);
  const lift = HAND_LIFT_SECONDS;
  const pass = lift + Math.max((handPull(gap) - 0.5 * v * lift) / v, 0);
  const n = Math.max(1, Math.round(passes));
  const drops: number[] = [];
  for (let k = 0; k < n; k++) drops.push(k * (pass + HAND_GAP_SECONDS) + pass);
  return { speed: v, lift, pass, gap: HAND_GAP_SECONDS, passes: n, drops, end: drops[n - 1] };
}
/** Operator-move modes carried in P.fold.x: 1 = cut & roll (log); 2 / 3 = cut & fold (the hand
 * takes the cut edge), the UI alternating between them as an operator alternates ends. */
export type FoldMode = 0 | 1 | 2 | 3;
/** Arc length along the front roll -> z on the bank (the unrolled sheet is compressed by this factor). */
/**
 * Reference material density. The stress force in P2G is scaled by
 * pMass / (pVol * MATERIAL_DENSITY) so that the elastic constants of §4 act
 * on a material of unit density (c = sqrt(E/rho), the CFL note of §4), while
 * pMass = 1 / pVol = h^3/8 stay as in §2 for the grid mass and the volume.
 */
export const MATERIAL_DENSITY = 1;

/** Split a 1D workgroup count into a (x, y) dispatch that respects the per-dimension limit. */
export function dispatchSize(groups: number, maxPerDim: number): [number, number] {
  if (groups <= 0) return [1, 1];
  if (groups <= maxPerDim) return [groups, 1];
  const y = Math.ceil(groups / maxPerDim);
  return [Math.ceil(groups / y), y];
}

/** IEEE half -> float (for reading the rgba16float volume back). */
export function halfToFloat(h: number): number {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const f = h & 0x3ff;
  if (e === 0) return s * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * Math.pow(2, e - 15) * (1 + f / 1024);
}

type Resource =
  | { kind: 'storage'; buffer: GPUBuffer; readOnly?: boolean }
  | { kind: 'uniform'; buffer: GPUBuffer }
  | { kind: 'storageTexture'; view: GPUTextureView; format?: GPUTextureFormat };

interface Kernel {
  readonly name: string;
  readonly pipeline: GPUComputePipeline;
  readonly bindGroup: GPUBindGroup;
}

interface MutableStats {
  particleCount: number;
  particleCapacity: number;
  materialVolume: number;
  grid: GridDims;
  simTime: number;
  simSecondsPerFrame: number;
  lastStepGpuMs: number;
  rollerAngleFront: number;
  rollerAngleBack: number;
  guideOpen: number;
  guideSeeded: number;
}

export class GpuMpm implements GpuMpmSim {
  readonly config: MillConfig;
  readonly quality: QualitySettings;
  readonly dims: GridDims;
  readonly volumes: RenderVolumes;
  readonly params: MillParams;
  paused = false;

  /** Resolves once every shader compiled and the pipelines validated; rejects with the messages otherwise. */
  readonly ready: Promise<void>;

  private readonly device: GPUDevice;
  private count: number;
  private readonly batch: number;
  private readonly seedCount: number;
  private readonly capacity: number;
  private readonly seeds: Float32Array;
  /** side guides: the open width the bank was seeded at, where the plates stand now (both fractions of the roll
   *  length; the plates slide toward params.guideWidth at GUIDE_SPEED), and the speed they are closing at */
  private readonly guideSeeded: number;
  private guide: number;
  private guideClosing = 0;
  private readonly statsData: MutableStats;

  // particle SoA
  private readonly bufPos: GPUBuffer;
  private readonly bufVel: GPUBuffer;
  /** the P2G affine matrix, F and C (MAT_FLOATS a particle) */
  private readonly bufMat: GPUBuffer;
  private readonly bufLat: GPUBuffer;
  private readonly bufFlags: GPUBuffer;
  /** lamina state per particle (lamina.wgsl): the laminae's unit normal xyz, w = q = ln(s / s0) */
  private readonly bufLamina: GPUBuffer;
  /** ... and ln s0 (world units), then ln of the thickness the pigment is already blended down to (disperse.wgsl) */
  private readonly bufMix: GPUBuffer;
  private readonly bufFold: GPUBuffer;
  /** cut & fold reductions (live pile top, x range, count, per-bin histogram); zeroed on the CPU before each selection */
  private readonly bufFoldInfo: GPUBuffer;
  /** cut & fold spiral tables (per arc bin) + header, built on the GPU from the histogram */
  private readonly bufFoldTables: GPUBuffer;
  // grid
  private readonly bufGMass: GPUBuffer;
  private readonly bufGMom: GPUBuffer;
  private readonly bufGVel: GPUBuffer;
  private readonly bufPMass: GPUBuffer;
  private readonly bufPLat: GPUBuffer;
  private readonly bufPLoad: GPUBuffer;
  // uniforms
  private readonly bufParams: GPUBuffer;
  private readonly paramsData: Float32Array;
  private readonly paramsU32: Uint32Array;
  private readonly bufInject: GPUBuffer;
  private readonly bufInjectAll: GPUBuffer;
  private readonly bufProbe: GPUBuffer;
  /** the material's box (box.wgsl): the particles' cell range and the node ranges the grid passes cover */
  private readonly bufBox: GPUBuffer;
  /** indirect dispatch arguments written by box.wgsl: [0..2] the grid update, [4..6] the raster's clear and pack */
  private readonly bufBoxArgs: GPUBuffer;
  /** the bounds G2P tests particles against (box.wgsl boxLast): min cell xyz, max cell xyz, a plain copy outside the atomic box buffer */
  private readonly bufBoxLast: GPUBuffer;
  /** held pigment chunks (chunk.wgsl): which particles each chunk is, the level it feeds in at and its footprint */
  private readonly bufChunks: GPUBuffer;
  /** which of the table's slots hold a chunk that is still feeding in (the chunk kernels run each frame while any does) */
  private readonly chunkSlots = new ChunkSlots();
  /** where the colour raster's box is this frame (box.wgsl fineOut): written by the solver as storage, read by the renderer as a uniform */
  private readonly bufFineBox: GPUBuffer;
  // stamp (stamp.wgsl): the picture's latents, the per-column surface, its uniform
  private readonly bufStamp: GPUBuffer;
  private readonly bufStampTop: GPUBuffer;
  private readonly bufStampInfo: GPUBuffer;
  private readonly uniformSlots: number;
  private readonly volA: GPUTexture;
  private volumeVersion = 0;
  private densityVersion = 0;
  /** colour raster (design §3.5): accumulators and textures on the finer grid fineDims */
  readonly fineDims: GridDims;
  private readonly bufFMass: GPUBuffer;
  private readonly bufFLat: GPUBuffer;
  private readonly bufFLoad: GPUBuffer;
  /** pigment coverage on the fine grid (the mass of particles that carry pigment) */
  private readonly bufFCov: GPUBuffer;
  /** stands in for coverage in the solver-grid raster, which shares the bindings but never writes it */
  private readonly bufPCov: GPUBuffer;
  /** dispersion exchange (disperse.wgsl): each node's capacity; its pools are bufPLoad and bufPLat */
  private readonly bufXCap: GPUBuffer;
  /** ... the lamina state that travels with the pigment (2 per node) and the mark of where laminae are thinning */
  private readonly bufXQ: GPUBuffer;
  private readonly bufXBeta: GPUBuffer;
  private readonly finA: GPUTexture;
  private readonly finB: GPUTexture;
  private readonly finC: GPUTexture;
  private readonly fineDispatch: [number, number, number];

  private readonly kernels: Record<string, Kernel>;
  private readonly modules: GPUShaderModule[] = [];
  private particleDispatch: [number, number];
  private readonly gridDispatch: [number, number, number];

  // timestamps
  private readonly querySet: GPUQuerySet | null = null;
  private readonly queryResolve: GPUBuffer | null = null;
  private readonly queryStaging: { buffer: GPUBuffer; state: 'free' | 'copied' | 'mapping' }[] = [];

  // cut & fold script state
  private foldPending = false;
  private foldActive = false;
  private foldTime = 0;
  /** feed of the running / pending cut & roll (captured when the move starts, so a
   *  slider change mid-move cannot change its length under it) */
  private foldFeed = 0;
  private foldMode: FoldMode = 0;
  /** cut & fold: the hand's timeline, captured when the move starts; passes still to make after the current one; the gap left before the next */
  private hand: HandTimes = handTimes(DEFAULT_PARAMS.omega);
  private foldPassesLeft = 0;
  private foldRest = 0;
  /** how cut & roll puts the roll back; read when the move starts */
  rollStyle: RollStyle = 'double';
  private foldLong = false;
  /** cut & roll timing, captured when the move starts (the roll speed may change during it) */
  private foldWindSpeed = windSpeed(DEFAULT_PARAMS.omega);
  private foldWindSeconds = windSeconds(DEFAULT_PARAMS.omega);
  private foldRollSeconds = FOLD_ROLL_SECONDS;
  private foldTotalSeconds = foldDuration(0);

  private readbackStaging: GPUBuffer | null = null;
  private destroyed = false;

  constructor(opts: GpuMpmSimOptions) {
    const { device, config } = opts;
    this.device = device;
    this.config = config;
    this.quality = config.quality;
    this.params = config.params;
    this.dims = gridDims(config.quality);
    const d = this.dims;
    // the colour raster's grid: finer than the solver's unless its accumulators would not fit
    // the device's storage-binding limit (then it is the solver grid, and the picture is as before)
    let fd = colourGridDims(config.quality);
    const fineBytes = 7 * 4 * fd.nodeCount;
    if (fineBytes > device.limits.maxStorageBufferBindingSize || fineBytes > device.limits.maxBufferSize) {
      console.warn(`colour raster ${fd.nx}x${fd.ny}x${fd.nz} needs ${(fineBytes / 1e6).toFixed(0)} MB per buffer, over the device limit; using the solver grid`);
      fd = d;
    }
    this.fineDims = fd;

    this.batch = config.batch ?? 1;
    this.guideSeeded = guideOpen(config.params.guideWidth);
    this.guide = this.guideSeeded;
    this.seeds = seedBankPositions(config.quality, config.params, 1234, this.batch);
    this.clampSeeds();
    this.seedCount = this.seeds.length / 3;
    this.count = this.seedCount;
    // reserve room for pigment chunks (new coloured material added by the user)
    this.capacity = Math.max(1, Math.ceil(this.seedCount * (1 + PIGMENT_POOL_FRACTION)));
    const n = this.capacity;

    const mk = (floats: number, extra = 0): GPUBuffer =>
      device.createBuffer({ size: floats * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC | extra });
    this.bufPos = mk(4 * n);
    this.bufVel = mk(4 * n);
    this.bufMat = mk(MAT_FLOATS * n);
    this.bufLat = mk(7 * n);
    this.bufFlags = mk(n);
    this.bufLamina = mk(4 * n);
    this.bufMix = mk(4 * n);
    this.bufFold = mk(4 * n);
    this.bufFoldInfo = mk(8 + 2 * FOLD_BINS + 2 * FOLD_BINS * FOLD_SLICES);
    this.bufFoldTables = mk(FOLD_TABLE_STRIDE * FOLD_BINS + 8 + 2 * FOLD_BINS * (FOLD_SLICES + 1));
    this.bufGMass = mk(d.nodeCount);
    this.bufGMom = mk(3 * d.nodeCount);
    this.bufGVel = mk(4 * d.nodeCount);
    this.bufPMass = mk(d.nodeCount);
    this.bufPLat = mk(7 * d.nodeCount);
    this.bufPLoad = mk(d.nodeCount);
    this.bufFMass = mk(fd.nodeCount);
    this.bufFLat = mk(7 * fd.nodeCount);
    this.bufFLoad = mk(fd.nodeCount);
    this.bufFCov = mk(3 * fd.nodeCount);
    this.bufPCov = mk(4);
    this.bufXCap = mk(d.nodeCount);
    this.bufXQ = mk(3 * d.nodeCount);
    this.bufXBeta = mk(d.nodeCount);

    this.uniformSlots = config.quality.substepsPerFrame + 1;
    this.bufParams = device.createBuffer({ size: UNIFORM_STRIDE * this.uniformSlots, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.paramsData = new Float32Array((UNIFORM_STRIDE / 4) * this.uniformSlots);
    this.paramsU32 = new Uint32Array(this.paramsData.buffer);
    this.bufInject = device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.bufInjectAll = device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.bufProbe = device.createBuffer({ label: 'GpuMpm-probe', size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.bufBox = device.createBuffer({ label: 'GpuMpm-box', size: 4 * BOX_WORDS, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.bufBoxLast = device.createBuffer({ label: 'GpuMpm-box-last', size: 4 * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.bufFineBox = device.createBuffer({ label: 'GpuMpm-fine-box', size: 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.bufChunks = device.createBuffer({ label: 'GpuMpm-chunks', size: 4 * (CHUNK_HEADER + CHUNK_WORDS * CHUNK_MAX), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.bufBoxArgs = device.createBuffer({ label: 'GpuMpm-box-args', size: 4 * BOX_ARG_WORDS, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST });
    this.bufStamp = device.createBuffer({ label: 'GpuMpm-stamp', size: 4 * STAMP_FLOATS_PER_PIXEL * STAMP_MAX_PIXELS, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.bufStampTop = device.createBuffer({ label: 'GpuMpm-stamp-top', size: 4 * this.dims.nx * this.dims.nz, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.bufStampInfo = device.createBuffer({ label: 'GpuMpm-stamp-info', size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

    const texUsage = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC;
    this.volA = device.createTexture({ size: [d.nx, d.ny, d.nz], dimension: '3d', format: 'rgba16float', usage: texUsage, label: 'volA' });
    this.finA = device.createTexture({ size: [fd.nx, fd.ny, fd.nz], dimension: '3d', format: 'rgba16float', usage: texUsage, label: 'finA' });
    this.finB = device.createTexture({ size: [fd.nx, fd.ny, fd.nz], dimension: '3d', format: 'rgba16float', usage: texUsage, label: 'finB' });
    this.finC = device.createTexture({ size: [fd.nx, fd.ny, fd.nz], dimension: '3d', format: 'rgba16float', usage: texUsage, label: 'finC' });
    const sim = this;
    this.volumes = {
      volA: this.volA, dims: d, finA: this.finA, finB: this.finB, finC: this.finC, fineDims: fd, fineBox: this.bufFineBox,
      get version() { return sim.volumeVersion; },
      get densityVersion() { return sim.densityVersion; }
    };

    const maxDim = device.limits.maxComputeWorkgroupsPerDimension;
    this.particleDispatch = dispatchSize(Math.ceil(Math.max(this.count, 1) / PARTICLE_WG), maxDim);
    this.gridDispatch = [Math.ceil(d.nx / GRID_WG), Math.ceil(d.ny / GRID_WG), Math.ceil(d.nz / GRID_WG)];
    this.fineDispatch = [Math.ceil(fd.nx / GRID_WG), Math.ceil(fd.ny / GRID_WG), Math.ceil(fd.nz / GRID_WG)];

    this.statsData = {
      particleCount: this.count,
      particleCapacity: this.capacity,
      materialVolume: (this.count * d.h * d.h * d.h) / 8,
      grid: d,
      simTime: 0,
      simSecondsPerFrame: config.quality.dt * config.quality.substepsPerFrame,
      lastStepGpuMs: NaN,
      rollerAngleFront: 0,
      rollerAngleBack: 0,
      guideOpen: this.guide,
      guideSeeded: this.guideSeeded
    };

    if (device.features.has('timestamp-query')) {
      this.querySet = device.createQuerySet({ type: 'timestamp', count: 2 });
      this.queryResolve = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
      for (let i = 0; i < 3; i++) {
        this.queryStaging.push({ buffer: device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), state: 'free' });
      }
    }

    device.pushErrorScope('validation');
    this.kernels = this.buildKernels();
    const scope = device.popErrorScope();
    this.ready = this.checkCompilation(scope);

    this.uploadInitialState();
  }

  get stats(): SimStats {
    return this.statsData;
  }

  // ---------------------------------------------------------------------------
  // construction helpers
  // ---------------------------------------------------------------------------

  private clampSeeds(): void {
    const h = this.dims.h;
    const dom = GEOMETRY.domain;
    for (let i = 0; i < this.seeds.length; i += 3) {
      for (let a = 0; a < 3; a++) {
        const v = this.seeds[i + a];
        this.seeds[i + a] = Math.min(Math.max(v, 1.5 * h), dom[a] - 1.5 * h);
      }
    }
  }

  private makeKernel(name: string, module: GPUShaderModule, entryPoint: string, resources: Resource[]): Kernel {
    const device = this.device;
    const entries: GPUBindGroupLayoutEntry[] = [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true } }
    ];
    const bindings: GPUBindGroupEntry[] = [
      { binding: 0, resource: { buffer: this.bufParams, offset: 0, size: UNIFORM_STRIDE } }
    ];
    resources.forEach((r, i) => {
      const binding = i + 1;
      if (r.kind === 'storage') {
        entries.push({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: r.readOnly ? 'read-only-storage' : 'storage' } });
        bindings.push({ binding, resource: { buffer: r.buffer } });
      } else if (r.kind === 'uniform') {
        entries.push({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } });
        bindings.push({ binding, resource: { buffer: r.buffer } });
      } else {
        entries.push({ binding, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: r.format ?? 'rgba16float', viewDimension: '3d' } });
        bindings.push({ binding, resource: r.view });
      }
    });
    // more than the device was checked for (src/gpu/device.ts) would fail on some adapters only, and
    // without a word to the user: fail here, on every adapter, instead
    const storageBuffers = resources.filter((r) => r.kind === 'storage').length;
    if (storageBuffers > STORAGE_BUFFERS_NEEDED) {
      throw new Error(`kernel ${name} binds ${storageBuffers} storage buffers; STORAGE_BUFFERS_NEEDED (src/gpu/device.ts) is ${STORAGE_BUFFERS_NEEDED}`);
    }
    const bgl = device.createBindGroupLayout({ label: `${name}-bgl`, entries });
    const pipeline = device.createComputePipeline({
      label: name,
      layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
      compute: { module, entryPoint }
    });
    const bindGroup = device.createBindGroup({ label: `${name}-bg`, layout: bgl, entries: bindings });
    return { name, pipeline, bindGroup };
  }

  private buildKernels(): Record<string, Kernel> {
    const device = this.device;
    const mod = (name: string, src: string, lamina = false): GPUShaderModule => {
      const m = device.createShaderModule({ label: name, code: commonSrc + '\n' + (lamina ? laminaCommonSrc + '\n' : '') + src });
      this.modules.push(m);
      return m;
    };
    const rw = (buffer: GPUBuffer): Resource => ({ kind: 'storage', buffer });
    const ro = (buffer: GPUBuffer): Resource => ({ kind: 'storage', buffer, readOnly: true });

    const clearMod = mod('clear', clearSrc);
    const foldMod = mod('fold', foldSrc);
    const injectMod = mod('inject', injectSrc, true);
    const stampMod = mod('stamp', stampSrc, true);
    const stampRes: Resource[] = [{ kind: 'uniform', buffer: this.bufStampInfo }, rw(this.bufPos), rw(this.bufLat), rw(this.bufStampTop), ro(this.bufStamp), rw(this.bufLamina), rw(this.bufMix)];
    const clearRes = [ro(this.bufBox), rw(this.bufPMass), rw(this.bufPLat), rw(this.bufPLoad), rw(this.bufXCap), rw(this.bufXQ), rw(this.bufXBeta)];
    // dispersion: a conservative exchange through the solver grid's nodes, scatter then gather (disperse.wgsl)
    const disperseMod = mod('disperse', disperseSrc, true);
    const disperseRes = [rw(this.bufPos), rw(this.bufLat), ro(this.bufFlags), rw(this.bufLamina), rw(this.bufMix), rw(this.bufXCap), rw(this.bufPLoad), rw(this.bufPLat),
      rw(this.bufXQ), rw(this.bufXBeta)];
    const chunkMod = mod('chunk', chunkSrc);
    const chunkRes = [rw(this.bufPos), rw(this.bufVel), rw(this.bufFlags), rw(this.bufChunks), ro(this.bufGVel)];
    const boxMod = mod('box', boxSrc);
    const boxRes = [rw(this.bufBox), rw(this.bufBoxArgs), rw(this.bufFineBox), rw(this.bufBoxLast)];
    const foldRes = [rw(this.bufPos), rw(this.bufVel), rw(this.bufMat), rw(this.bufFlags), rw(this.bufFold),
      rw(this.bufFoldInfo), rw(this.bufLamina), rw(this.bufFoldTables)];
    const volAView = this.volA.createView({ dimension: '3d' });
    const finAView = this.finA.createView({ dimension: '3d' });
    const finBView = this.finB.createView({ dimension: '3d' });
    const finCView = this.finC.createView({ dimension: '3d' });
    const rasterMod = mod('raster', rasterSrc, true);
    const laminaMod = mod('lamina', laminaSrc, true);
    const laminaRes = [ro(this.bufMat), ro(this.bufFlags), rw(this.bufLamina), rw(this.bufMix)];
    const injectRes = (uniform: GPUBuffer): Resource[] => [{ kind: 'uniform', buffer: uniform }, rw(this.bufPos), rw(this.bufLat), rw(this.bufProbe), rw(this.bufLamina), rw(this.bufMix)];
    const packMod = mod('pack', packSrc);

    return {
      clearRaster: this.makeKernel('clearRaster', clearMod, 'clearRaster', clearRes),
      clearFine: this.makeKernel('clearFine', clearMod, 'clearFine',
        [ro(this.bufBox), rw(this.bufFMass), rw(this.bufFLat), rw(this.bufFLoad), rw(this.bufFCov)]),
      chunkStep: this.makeKernel('chunkStep', chunkMod, 'step_', chunkRes),
      chunkSettle: this.makeKernel('chunkSettle', chunkMod, 'settle_', chunkRes),
      chunkDrop: this.makeKernel('chunkDrop', chunkMod, 'drop_', chunkRes),
      boxStep: this.makeKernel('boxStep', boxMod, 'step_', boxRes),
      boxFrame: this.makeKernel('boxFrame', boxMod, 'frame_', boxRes),
      p2g: this.makeKernel('p2g', mod('p2g', p2gSrc), 'main',
        [ro(this.bufPos), ro(this.bufVel), ro(this.bufMat), ro(this.bufFlags), rw(this.bufGMass), rw(this.bufGMom)]),
      grid: this.makeKernel('grid', mod('grid', gridSrc), 'main', [rw(this.bufGMass), rw(this.bufGMom), rw(this.bufGVel), ro(this.bufPMass), ro(this.bufBox)]),
      g2p: this.makeKernel('g2p', mod('g2p', g2pSrc), 'main',
        [rw(this.bufPos), rw(this.bufVel), rw(this.bufMat), ro(this.bufFlags), ro(this.bufGVel),
          rw(this.bufFoldInfo), ro(this.bufFold), rw(this.bufBox), ro(this.bufBoxLast)]),
      raster: this.makeKernel('raster', rasterMod, 'main',
        [ro(this.bufPos), ro(this.bufLat), rw(this.bufPMass), rw(this.bufPLat), rw(this.bufPLoad), rw(this.bufPCov), ro(this.bufBox), ro(this.bufLamina), ro(this.bufMix)]),
      disperseMark: this.makeKernel('disperseMark', disperseMod, 'mark_', disperseRes),
      disperseGive: this.makeKernel('disperseGive', disperseMod, 'give_', disperseRes),
      disperse: this.makeKernel('disperse', disperseMod, 'take_', disperseRes),
      lamina: this.makeKernel('lamina', laminaMod, 'main', laminaRes),
      laminaFrame: this.makeKernel('laminaFrame', laminaMod, 'frame_', laminaRes),
      pack: this.makeKernel('pack', packMod, 'main',
        [ro(this.bufBox), ro(this.bufPMass), ro(this.bufPLat), { kind: 'storageTexture', view: volAView }]),
      // the colour raster: the same scatter and pack onto the finer grid, its accumulators bound
      // where the solver grid's are
      rasterFine: this.makeKernel('rasterFine', rasterMod, 'mainFine',
        [ro(this.bufPos), ro(this.bufLat), rw(this.bufFMass), rw(this.bufFLat), rw(this.bufFLoad), rw(this.bufFCov), ro(this.bufBox), ro(this.bufLamina), ro(this.bufMix)]),
      packFine: this.makeKernel('packFine', packMod, 'mainFine',
        [ro(this.bufBox), ro(this.bufFMass), ro(this.bufFLat), { kind: 'storageTexture', view: finAView }, { kind: 'storageTexture', view: finBView }, ro(this.bufFLoad),
          { kind: 'storageTexture', view: finCView }, ro(this.bufFCov)]),
      inject: this.makeKernel('inject', injectMod, 'main', injectRes(this.bufInject)),
      probe: this.makeKernel('probe', injectMod, 'probeColumn', injectRes(this.bufInject)),
      injectAll: this.makeKernel('injectAll', injectMod, 'main', injectRes(this.bufInjectAll)),
      stampProbe: this.makeKernel('stampProbe', stampMod, 'probeTop', stampRes),
      stamp: this.makeKernel('stamp', stampMod, 'main', stampRes),
      reset: this.makeKernel('reset', mod('reset', resetSrc), 'main',
        [rw(this.bufVel), rw(this.bufMat), rw(this.bufFlags)]),
      foldSelect: this.makeKernel('foldSelect', foldMod, 'select_', foldRes),
      foldTables: this.makeKernel('foldTables', foldMod, 'tables_', foldRes),
      foldMove: this.makeKernel('foldMove', foldMod, 'move_', foldRes),
      foldFinish: this.makeKernel('foldFinish', foldMod, 'finish_', foldRes)
    };
  }

  private async checkCompilation(scope: Promise<GPUError | null>): Promise<void> {
    const problems: string[] = [];
    for (const m of this.modules) {
      const info = await m.getCompilationInfo();
      for (const msg of info.messages) {
        const line = `[${m.label}] ${msg.type} at ${msg.lineNum}:${msg.linePos}: ${msg.message}`;
        if (msg.type === 'error') problems.push(line);
        else console.warn('wgsl', line);
      }
    }
    const err = await scope;
    if (err) problems.push(`validation: ${err.message}`);
    if (problems.length) {
      for (const p of problems) console.error('GpuMpm:', p);
      throw new Error('GpuMpm shader/pipeline errors:\n' + problems.join('\n'));
    }
  }

  /**
   * Make every box the whole grid (box.wgsl): called whenever particles are placed from the CPU
   * (seeding, reset, a pigment chunk), where no G2P has reduced their bounds. The next substep's G2P
   * finds the real bounds; the frame after next the raster's box has shrunk to them too. G2P only
   * reports particles on or beyond a face of the last bounds, so those are written inverted here
   * (min at the top cell, max at 0): every particle then reports, once.
   */
  private resetBox(): void {
    const d = this.dims;
    const box = new Uint32Array(BOX_WORDS);
    box.set([0xffffffff, 0xffffffff, 0xffffffff, 0, 0, 0], BOX_ACC);
    for (const at of [BOX_GRID, BOX_FRAME, BOX_PREV]) box.set([0, 0, 0, d.nx, d.ny, d.nz], at);
    box.set([0, 0, 0, d.nx - 1, d.ny - 1, d.nz - 1], BOX_LAST);
    // the colour raster: every texel in range once (the next frame_ lays its box over the whole domain)
    const fd = this.fineDims;
    box.set([0, 0, 0, FINE_K_MIN], BOX_FINE);
    box.set([fd.nx, fd.ny, fd.nz], BOX_FINE_RANGE);
    box.set([fd.nx, fd.ny, fd.nz], BOX_FINE_PREV);
    const args = new Uint32Array(BOX_ARG_WORDS);
    args.set(this.gridDispatch, 0);
    args.set(this.gridDispatch, 4);
    args.set(this.fineDispatch, BOX_ARG_FINE);
    // not the diagnostic counters past BOX_DIAG: they run on
    this.device.queue.writeBuffer(this.bufBox, 0, box, 0, BOX_DIAG);
    this.device.queue.writeBuffer(this.bufBoxLast, 0, new Uint32Array([d.nx - 1, d.ny - 1, d.nz - 1, 0, 0, 0, 0, 0]));
    this.device.queue.writeBuffer(this.bufBoxArgs, 0, args);
  }

  private uploadInitialState(): void {
    const q = this.device.queue;
    this.resetBox();
    const pos4 = new Float32Array(4 * Math.max(this.count, 1));
    for (let i = 0; i < this.count; i++) {
      pos4[4 * i] = this.seeds[3 * i];
      pos4[4 * i + 1] = this.seeds[3 * i + 1];
      pos4[4 * i + 2] = this.seeds[3 * i + 2];
      pos4[4 * i + 3] = 0; // clear base: no pigment load (colour comes only from masterbatch)
    }
    q.writeBuffer(this.bufPos, 0, pos4);
    // "set all" inject uniform: white base (and, in the kernel, the lamina state of clear material)
    const inj = new Float32Array(20);
    inj.set([0, 0, 0, 1e9], 0);
    inj.set(WHITE_LATENT.slice(0, 4), 4);
    inj.set([WHITE_LATENT[4], WHITE_LATENT[5], WHITE_LATENT[6], 1], 8);
    new Uint32Array(inj.buffer)[12] = 1;
    q.writeBuffer(this.bufInjectAll, 0, inj);
    this.writeParams(0, 0);
    q.writeBuffer(this.bufParams, 0, this.paramsData, 0, (UNIFORM_STRIDE / 4) * this.uniformSlots);

    const enc = this.device.createCommandEncoder({ label: 'GpuMpm-init' });
    const pass = enc.beginComputePass();
    this.dispatchParticles(pass, this.kernels.reset, 0);
    this.dispatchParticles(pass, this.kernels.injectAll, 0);
    this.encodeFrameKernels(pass, 0, false);
    pass.end();
    q.submit([enc.finish()]);
  }

  // ---------------------------------------------------------------------------
  // uniforms
  // ---------------------------------------------------------------------------

  /**
   * Fill uniform slot `slot` (fold state: s and ds/dt for that substep). All
   * time-dependent physics uses the fixed substep dt; the per-frame kernels
   * (dispersion) use dt * substepsPerFrame, never the wall-clock frame time.
   */
  private writeParams(slot: number, foldT: number, foldActive = false): void {
    const d = this.dims;
    const q = this.quality;
    const p = this.params;
    const { back, front } = rollerPoses(p);
    const mat = this.config.material;
    const { mu } = lameParameters(mat);
    const h = d.h;
    const pVol = (h * h * h) / 8;
    const pMass = 1;
    const o = (UNIFORM_STRIDE / 4) * slot;
    const f = this.paramsData;
    const u = this.paramsU32;
    u[o + 0] = d.nx; u[o + 1] = d.ny; u[o + 2] = d.nz; u[o + 3] = this.count;
    f.set([h, 1 / h, q.dt, p.gravity], o + 4);
    f.set([GEOMETRY.domain[0], GEOMETRY.domain[1], GEOMETRY.domain[2], q.dt * q.substepsPerFrame], o + 8);
    f.set([back.axisY, back.axisZ, back.omegaX, p.backFriction], o + 12);
    f.set([front.axisY, front.axisZ, front.omegaX, GEOMETRY.radius], o + 16);
    const stiff = Math.max(p.stiffness, 0);   // the putty's strength in flow (MillParams.stiffness)
    f.set([mu, bulkModulus(mat), mat.yieldStress * stiff, mat.consistency * stiff], o + 20);
    f.set([pVol, pMass, pMass / (pVol * MATERIAL_DENSITY), p.dispersion], o + 24);
    if (this.foldMode === 1) f.set([foldActive ? 1 : 0, foldT, this.foldRollSeconds, this.foldFeed], o + 28);
    else f.set([foldActive ? this.foldMode : 0, foldT, this.hand.lift, 0], o + 28);
    // fold: the roll length, the gap as the rolls stand and the nip's z (the pile top the log is stood on
    // is reduced on the GPU, g2p.wgsl; fold2.x is unused)
    const yMax = GEOMETRY.domain[1] - 3 * h;
    const gap = front.axisZ - back.axisZ - 2 * GEOMETRY.radius;
    f.set([0, GEOMETRY.length, gap, GEOMETRY.nipZ], o + 32);
    // front-roll tack band: the adhesion layer is as thick as the sheet the nip
    // produces (the gap) plus one cell of stencil slack, so the whole sheet
    // rides the roll instead of only its innermost layer (design §3.3).
    const tackBand = p.tackCells > 0 ? p.tackCells * h : p.gap + 1.0 * h;
    f.set([tackBand, 0.5 * h, 2 * h, 0.6], o + 36);
    f.set([GEOMETRY.bankHalfDepth, 0.5 * h, this.foldMode === 1 && this.foldLong ? FOLD_TILT_LONG : FOLD_TILT, yMax], o + 40);
    // colour raster grid (design §3.5)
    const fd = this.fineDims;
    const ratio = h / fd.h;
    u[o + 44] = fd.nx; u[o + 45] = fd.ny; u[o + 46] = fd.nz;
    // G2P stores C on the frame's last substep only, unless the lamina kernel reads it every substep (g2p.wgsl)
    u[o + 47] = LAMINA_PER_SUBSTEP || slot === q.substepsPerFrame - 1 ? 1 : 0;
    f.set([fd.h, 1 / fd.h, (ratio * ratio * ratio) / 8, p.streak], o + 48);
    // cut & roll: peel and wind, double, lift (a negative double time keeps the roll long: no fold in half);
    // cut & fold: the hand's pulling speed and how far back it pulls (fold.wgsl)
    if (this.foldMode === 1) f.set([this.foldWindSpeed, this.foldWindSeconds, this.foldLong ? -1 : DOUBLE_SECONDS, LIFT_SECONDS], o + 52);
    else f.set([this.hand.speed, handPull(gap), 0, 0], o + 52);
    // held pigment chunks (chunk.wgsl): a medium chunk sinks its own height in chunkFeed seconds
    // carrying two particles' mass is the bank
    // (two particles' mass at a node is the bank under it)
    // the nip's shear (grid.wgsl): the friction ratio less one, and the reach of the profile past the roll surfaces
    f.set([chunkFeedSpeed(p.chunkFeed), 2 * pMass, p.frictionRatio - 1, NIP_PROFILE_REACH], o + 56);
    // the putty's flow law (common.wgsl hbShear): 1 / n; the density tie and the volume bounds (g2p.wgsl)
    f.set([1 / Math.min(Math.max(mat.flowIndex, 0.05), 1), mat.densityTolerance, Math.log(mat.volumeMin) / 3, Math.log(mat.volumeMax) / 3], o + 60);
    // pigment agglomerates (lamina.wgsl): cohesive stress, erosion rate, rupture stress, rupture rate
    const ag = this.config.agglomerate ?? DEFAULT_AGGLOMERATE;
    f.set([ag.cohesiveStress, ag.erosionRate, ag.ruptureStress, ag.ruptureRate], o + 64);
    // ... its rate scale; the side guides (grid.wgsl): half the open width, the plates' closing speed, their top
    f.set([agglomerateRateScale(q), 0.5 * this.guide * GEOMETRY.length, this.guideClosing, guideTopY(this.guide)], o + 68);
  }

  /** Slide the side guides toward the operator's setting for one substep (each plate at GUIDE_SPEED). */
  private advanceGuide(dt: number): void {
    const step = ((2 * GUIDE_SPEED) / GEOMETRY.length) * dt;
    const next = this.guide + Math.min(Math.max(guideOpen(this.params.guideWidth) - this.guide, -step), step);
    this.guideClosing = next < this.guide ? GUIDE_SPEED : 0;
    this.guide = next;
  }

  // ---------------------------------------------------------------------------
  // dispatch helpers
  // ---------------------------------------------------------------------------

  /** Change the live particle count (chunks added / reset) and the dispatch that covers it. */
  private setCount(n: number): void {
    this.count = n;
    this.statsData.particleCount = n;
    const h = this.dims.h;
    this.statsData.materialVolume = (n * h * h * h) / 8;
    const maxDim = this.device.limits.maxComputeWorkgroupsPerDimension;
    this.particleDispatch = dispatchSize(Math.ceil(Math.max(n, 1) / PARTICLE_WG), maxDim);
  }

  private dispatchParticles(pass: GPUComputePassEncoder, k: Kernel, slot: number): void {
    pass.setPipeline(k.pipeline);
    pass.setBindGroup(0, k.bindGroup, [slot * UNIFORM_STRIDE]);
    pass.dispatchWorkgroups(this.particleDispatch[0], this.particleDispatch[1], 1);
  }

  /** Dispatch a grid kernel over one of the material's boxes: the workgroup counts box.wgsl wrote at `argWord`. */
  private dispatchBox(pass: GPUComputePassEncoder, k: Kernel, slot: number, argWord: number): void {
    pass.setPipeline(k.pipeline);
    pass.setBindGroup(0, k.bindGroup, [slot * UNIFORM_STRIDE]);
    pass.dispatchWorkgroupsIndirect(this.bufBoxArgs, 4 * argWord);
  }

  private dispatchOne(pass: GPUComputePassEncoder, k: Kernel, slot: number): void {
    pass.setPipeline(k.pipeline);
    pass.setBindGroup(0, k.bindGroup, [slot * UNIFORM_STRIDE]);
    pass.dispatchWorkgroups(1, 1, 1);
  }

  /** raster (+ disperse) + pack, then the colour raster, using uniform slot `slot`. */
  private encodeFrameKernels(pass: GPUComputePassEncoder, slot: number, disperse: boolean, densityChanged = true): void {
    this.volumeVersion++;
    if (densityChanged) this.densityVersion++;
    const k = this.kernels;
    this.dispatchOne(pass, k.boxFrame, slot);
    this.dispatchBox(pass, k.clearRaster, slot, BOX_ARG_FRAME);
    this.dispatchParticles(pass, k.raster, slot);
    if (disperse) {
      this.dispatchParticles(pass, k.disperseMark, slot);
      this.dispatchParticles(pass, k.disperseGive, slot);
      this.dispatchParticles(pass, k.disperse, slot);
    }
    this.dispatchBox(pass, k.pack, slot, BOX_ARG_FRAME);
    // the colour raster after disperse, so the picture carries this frame's mixing
    this.dispatchBox(pass, k.clearFine, slot, BOX_ARG_FINE);
    this.dispatchParticles(pass, k.rasterFine, slot);
    this.dispatchBox(pass, k.packFine, slot, BOX_ARG_FINE);
  }

  // ---------------------------------------------------------------------------
  // GpuMpmSim
  // ---------------------------------------------------------------------------

  step(encoder: GPUCommandEncoder, frameDtSeconds: number): void {
    // frameDtSeconds is part of the interface (the app's wall-clock frame time)
    // but the physics is fixed-step: nothing below depends on it.
    void frameDtSeconds;
    if (this.destroyed) return;
    this.pollTimestamps();
    // paused: no uniform write, no substeps, no raster/disperse/pack, no timestamps
    // (addPigment / clearPigment / reset re-raster themselves).
    if (this.paused) return;
    const q = this.quality;
    const k = this.kernels;
    const substeps = q.substepsPerFrame;
    const frameSlot = q.substepsPerFrame;
    const { back, front } = rollerPoses(this.params);

    // cut & fold: between passes the hand is empty; the next cut comes after the gap
    if (this.foldRest > 0) {
      this.foldRest -= q.dt * substeps;
      if (this.foldRest <= 0) { this.foldRest = 0; this.foldPending = true; }
    }
    // uniform ring: one slot per substep (fold script state differs per substep)
    let foldActive = this.foldActive || this.foldPending;
    let foldT = this.foldPending ? 0 : this.foldTime;
    const duration = this.foldMode === 1 ? this.foldTotalSeconds : this.hand.pass;
    const finishAt: number[] = [];
    for (let s = 0; s < substeps; s++) {
      this.advanceGuide(q.dt);
      this.writeParams(s, foldT, foldActive);
      if (foldActive) {
        foldT += q.dt;
        if (foldT >= duration) { finishAt.push(s); foldActive = false; }
      }
    }
    this.writeParams(frameSlot, foldT, foldActive);
    this.device.queue.writeBuffer(this.bufParams, 0, this.paramsData, 0, (UNIFORM_STRIDE / 4) * this.uniformSlots);
    if (this.foldPending) {
      // reductions: [0] live pile top y bits, [1] max x bits, [2] min x bits (atomicMin, init +inf),
      // [3] count, then the per-(half, bin) particle counts and dr sums
      const init = new Uint32Array(8 + 2 * FOLD_BINS + 2 * FOLD_BINS * FOLD_SLICES);
      init[2] = 0x7f800000;
      this.device.queue.writeBuffer(this.bufFoldInfo, 0, init);
    } else if (this.foldActive) {
      // the pile top under the log is reduced afresh every frame (g2p, every substep)
      this.device.queue.writeBuffer(this.bufFoldInfo, 0, new Uint32Array([0]));
    }

    // held chunks that had sunk their whole height by the end of the last frame are all in: their slots are
    // free for the next chunks (an entry with no particles matches none, chunk.wgsl)
    const finished = this.chunkSlots.reap();
    for (const slot of finished) {
      this.device.queue.writeBuffer(this.bufChunks, 4 * (CHUNK_HEADER + CHUNK_WORDS * slot), new Uint32Array(2));
    }
    if (finished.length) this.device.queue.writeBuffer(this.bufChunks, 0, new Uint32Array([this.chunkSlots.count]));

    const timestampWrites: GPUComputePassTimestampWrites | undefined = this.querySet
      ? { querySet: this.querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 }
      : undefined;
    const pass = encoder.beginComputePass({ label: 'GpuMpm-step', timestampWrites });
    if (this.chunkSlots.any) {
      if (this.foldPending || this.params.chunkFeed <= 0) {
        // an operator move takes everything on the mill, and with the feed off there is nothing to wait for:
        // every held chunk is let go where it is
        this.dispatchParticles(pass, k.chunkDrop, frameSlot);
        this.chunkSlots.clear();
      } else {
        this.dispatchOne(pass, k.chunkSettle, frameSlot);
        this.dispatchParticles(pass, k.chunkStep, frameSlot);
        // what chunk.wgsl step_ moves every held particle by this frame
        this.chunkSlots.advance(chunkFeedSpeed(this.params.chunkFeed) * q.dt * substeps);
      }
    }
    if (this.foldPending) {
      this.dispatchParticles(pass, k.foldSelect, 0);
      pass.setPipeline(k.foldTables.pipeline);
      pass.setBindGroup(0, k.foldTables.bindGroup, [0]);
      pass.dispatchWorkgroups(1, 1, 1);
      this.foldPending = false;
      this.foldActive = true;
      this.foldTime = 0;
    }
    for (let s = 0; s < substeps; s++) {
      if (this.foldActive) this.dispatchParticles(pass, k.foldMove, s);
      this.dispatchParticles(pass, k.p2g, s);
      this.dispatchBox(pass, k.grid, s, BOX_ARG_GRID);
      this.dispatchParticles(pass, k.g2p, s);
      if (LAMINA_PER_SUBSTEP) this.dispatchParticles(pass, k.lamina, s);
      this.dispatchOne(pass, k.boxStep, s);
      if (this.foldActive) {
        this.foldTime += q.dt;
        if (finishAt.includes(s)) {
          this.dispatchParticles(pass, k.foldFinish, s);
          this.foldActive = false;
          // cut & fold: the next pass after the gap
          if (this.foldMode !== 1 && this.foldPassesLeft > 1) { this.foldPassesLeft--; this.foldRest = this.hand.gap; }
          else this.foldPassesLeft = 0;
        }
      }
    }
    if (!LAMINA_PER_SUBSTEP) this.dispatchParticles(pass, k.laminaFrame, frameSlot);
    this.encodeFrameKernels(pass, frameSlot, true);
    pass.end();

    if (this.querySet && this.queryResolve) {
      const slot = this.queryStaging.find((s) => s.state === 'free');
      if (slot) {
        encoder.resolveQuerySet(this.querySet, 0, 2, this.queryResolve, 0);
        encoder.copyBufferToBuffer(this.queryResolve, 0, slot.buffer, 0, 16);
        slot.state = 'copied';
      }
    }

    const st = this.statsData;
    st.simTime += q.dt * substeps;
    st.rollerAngleFront += front.omegaX * q.dt * substeps;
    st.rollerAngleBack += back.omegaX * q.dt * substeps;
    st.guideOpen = this.guide;
    st.simSecondsPerFrame = q.dt * q.substepsPerFrame;
  }

  /** Map any staging buffer whose copy has been submitted (called at the start of the next step). */
  private pollTimestamps(): void {
    for (const slot of this.queryStaging) {
      if (slot.state !== 'copied') continue;
      slot.state = 'mapping';
      slot.buffer.mapAsync(GPUMapMode.READ).then(() => {
        if (this.destroyed) return;
        const ts = new BigUint64Array(slot.buffer.getMappedRange());
        // an end stamp below the start stamp (timer reset / unordered stamps) is not a sample
        const valid = ts[1] >= ts[0];
        const ns = valid ? Number(ts[1] - ts[0]) : NaN;
        slot.buffer.unmap();
        slot.state = 'free';
        if (valid && Number.isFinite(ns)) this.statsData.lastStepGpuMs = ns / 1e6;
      }).catch(() => { slot.state = 'free'; });
    }
  }

  reset(): void {
    if (this.destroyed) return;
    this.foldPending = false;
    this.foldActive = false;
    this.foldTime = 0;
    this.foldPassesLeft = 0;
    this.foldRest = 0;
    this.statsData.simTime = 0;
    this.statsData.rollerAngleFront = 0;
    this.statsData.rollerAngleBack = 0;
    // the batch goes back as it was seeded, the plates with it; they slide to the setting from there
    // (the app rebuilds the simulator instead when the setting has changed, so the new batch fits it)
    this.guide = this.guideSeeded;
    this.guideClosing = 0;
    this.statsData.guideOpen = this.guide;
    this.setCount(this.seedCount);
    this.chunkSlots.clear();
    this.uploadInitialState();
  }

  addPigment(center: readonly [number, number, number], radius: number, latent: Latent, strength = 1, striation = 0): void {
    if (this.destroyed) return;
    this.device.queue.writeBuffer(this.bufInject, 0, this.injectData(center, radius, latent, strength, 0, striation));
    this.runParticleKernel(this.kernels.inject);
  }

  /** Highest material in the column |x - cx| < r, |z - cz| < r (GPU probe, one small readback); 0 if the column is empty. */
  private async probeColumnTop(x: number, z: number, radius: number): Promise<number> {
    const q = this.device.queue;
    q.writeBuffer(this.bufInject, 0, this.injectData([x, 0, z], radius, WHITE_LATENT, 0, 2));
    q.writeBuffer(this.bufProbe, 0, new Uint32Array([0, 0, 0, 0]));
    const staging = this.device.createBuffer({ label: 'GpuMpm-probe-read', size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.device.createCommandEncoder({ label: 'GpuMpm-probe' });
    const pass = enc.beginComputePass();
    this.dispatchParticles(pass, this.kernels.probe, 0);
    pass.end();
    enc.copyBufferToBuffer(this.bufProbe, 0, staging, 0, 16);
    q.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const top = new Float32Array(staging.getMappedRange())[0];
    staging.unmap();
    staging.destroy();
    return top;
  }

  async addPigmentChunk(x: number, z: number, radius: number, latent: Latent): Promise<number> {
    if (this.destroyed) return 0;
    const h = this.dims.h;
    const per = GEOMETRY.seedPerAxis;
    const dom = GEOMETRY.domain;
    const r = Math.max(radius, 2 * h);
    // between the side guides, where they stand now
    const [gx0, gx1] = guideSpan(this.guide);
    const cx = Math.min(Math.max(x, gx0 + 1.5 * h + r), Math.max(gx1 - 1.5 * h - r, gx0 + 1.5 * h + r));
    const cz = Math.min(Math.max(z, 1.5 * h + r), dom[2] - 1.5 * h - r);
    // set the chunk down touching whatever is in that column (the bank, the nip
    // floor, an earlier chunk), as an operator does, instead of dropping it from
    // the seeded bank height: falling into the empty V cost ~0.6 s before the
    // rolls could even start on it
    const top = await this.probeColumnTop(cx, cz, r);
    if (this.destroyed) return 0;
    const rest = top > 0 ? top + r + 0.5 * h : bankTopY(this.batch, this.config.params) + r + 0.02;
    const cy = Math.min(Math.max(rest, GEOMETRY.axisY + r), dom[1] - 1.5 * h - r);
    const room = this.capacity - this.count;
    if (room <= 0) return 0;
    // new particles outside the reduced bounds: back to the whole grid until G2P has seen them
    this.resetBox();
    const pts: number[] = [];
    const c0 = Math.floor((cx - r) / h), c1 = Math.ceil((cx + r) / h);
    const d0 = Math.floor((cy - r) / h), d1 = Math.ceil((cy + r) / h);
    const e0 = Math.floor((cz - r) / h), e1 = Math.ceil((cz + r) / h);
    let seed = (Math.random() * 0xffffffff) >>> 0;
    const rnd = (): number => { seed ^= seed << 13; seed >>>= 0; seed ^= seed >>> 17; seed ^= seed << 5; seed >>>= 0; return seed / 4294967296; };
    outer: for (let k = e0; k < e1; k++) for (let j = d0; j < d1; j++) for (let i = c0; i < c1; i++) {
      for (let sz = 0; sz < per; sz++) for (let sy = 0; sy < per; sy++) for (let sx = 0; sx < per; sx++) {
        const px = (i + (sx + 0.5 + (rnd() - 0.5) * 0.35) / per) * h;
        const py = (j + (sy + 0.5 + (rnd() - 0.5) * 0.35) / per) * h;
        const pz = (k + (sz + 0.5 + (rnd() - 0.5) * 0.35) / per) * h;
        const dx = px - cx, dy = py - cy, dz = pz - cz;
        if (dx * dx + dy * dy + dz * dz > r * r) continue;
        pts.push(px, py, pz);
        if (pts.length / 3 >= room) break outer;
      }
    }
    const m = pts.length / 3;
    if (m === 0) return 0;
    const base = this.count;
    const q = this.device.queue;
    const pos4 = new Float32Array(4 * m);
    const lat = new Float32Array(7 * m);
    // affine = 0, F = I, C = 0
    const mat = new Float32Array(MAT_FLOATS * m);
    // one blob: laminae as thick as the chunk is across, their normal along its radius, nothing thinned or blended
    const lam = new Float32Array(4 * m);
    // ... and all of its pigment in agglomerates (mixs.z, the undispersed load)
    const mix = new Float32Array(4 * m);
    const lnBlob = Math.log(2 * r);
    for (let i = 0; i < m; i++) mix.set([lnBlob, lnBlob, PIGMENT_LOAD, 0], 4 * i);
    for (let i = 0; i < m; i++) {
      const rx = pts[3 * i] - cx, ry = pts[3 * i + 1] - cy, rz = pts[3 * i + 2] - cz;
      const rl = Math.hypot(rx, ry, rz);
      if (rl > 1e-6) lam.set([rx / rl, ry / rl, rz / rl, 0], 4 * i);
      else lam.set([0, 1, 0, 0], 4 * i);
      pos4[4 * i] = pts[3 * i]; pos4[4 * i + 1] = pts[3 * i + 1]; pos4[4 * i + 2] = pts[3 * i + 2];
      pos4[4 * i + 3] = PIGMENT_LOAD; // masterbatch: concentrated pigment
      for (let c = 0; c < 7; c++) lat[7 * i + c] = latent[c];
      const f = MAT_FLOATS * i + MAT_F;
      mat[f] = 1; mat[f + 4] = 1; mat[f + 8] = 1;
    }
    q.writeBuffer(this.bufPos, 16 * base, pos4);
    q.writeBuffer(this.bufVel, 16 * base, new Float32Array(4 * m));
    q.writeBuffer(this.bufMat, 4 * MAT_FLOATS * base, mat);
    q.writeBuffer(this.bufLat, 28 * base, lat);
    // held, to feed in from the bottom (chunk.wgsl), unless the feed is off, an operator move is under way
    // or every slot of the chunk table holds a chunk still feeding in: then it is let go whole. It is all
    // in once it has sunk its own height through its level (and a cell more, for the particles' jitter).
    const slot = this.params.chunkFeed > 0 && !this.operatorBusy ? this.chunkSlots.take(2 * r + h) : -1;
    const held = slot >= 0;
    q.writeBuffer(this.bufFlags, 4 * base, new Uint32Array(m).fill(held ? CHUNK_HELD : 0));
    if (held) {
      // its entry: first particle, count, the level it feeds in at (where its bottom was set down), how far
      // that was lowered this frame, and its footprint
      const entry = new Uint32Array(CHUNK_WORDS);
      entry.set([base, m]);
      new Float32Array(entry.buffer).set([cy - r, 0, cx, cz, r], 2);
      q.writeBuffer(this.bufChunks, 4 * (CHUNK_HEADER + CHUNK_WORDS * slot), entry);
      q.writeBuffer(this.bufChunks, 0, new Uint32Array([this.chunkSlots.count]));
    }
    q.writeBuffer(this.bufFold, 16 * base, new Float32Array(4 * m));
    q.writeBuffer(this.bufLamina, 16 * base, lam);
    q.writeBuffer(this.bufMix, 16 * base, mix);
    this.setCount(base + m);
    // refresh the uniform's particle count and the render volume right away
    this.writeParams(0, 0);
    q.writeBuffer(this.bufParams, 0, this.paramsData, 0, UNIFORM_STRIDE / 4);
    const enc = this.device.createCommandEncoder({ label: 'GpuMpm-chunk' });
    const pass = enc.beginComputePass();
    this.encodeFrameKernels(pass, 0, false);
    pass.end();
    q.submit([enc.finish()]);
    return m;
  }

  addPigmentOnSurface(x: number, z: number, radius: number, latent: Latent, strength = 1): void {
    if (this.destroyed) return;
    // fallback centre (used when the column is empty): the seeded bank top
    const yTop = bankTopY(this.batch, this.config.params) - 0.5 * radius;
    this.device.queue.writeBuffer(this.bufInject, 0, this.injectData([x, yTop, z], radius, latent, strength, 2));
    this.device.queue.writeBuffer(this.bufProbe, 0, new Uint32Array([0, 0, 0, 0]));
    const enc = this.device.createCommandEncoder({ label: 'GpuMpm-inject-surface' });
    const pass = enc.beginComputePass();
    this.dispatchParticles(pass, this.kernels.probe, 0);
    this.dispatchParticles(pass, this.kernels.inject, 0);
    this.encodeFrameKernels(pass, 0, false, false);
    pass.end();
    this.device.queue.submit([enc.finish()]);
  }

  private injectData(center: readonly [number, number, number], radius: number, latent: Latent, strength: number, mode: number, striation = 0): Float32Array {
    const inj = new Float32Array(20);
    inj[19] = Math.max(striation, 0);
    inj.set([center[0], center[1], center[2], Math.max(radius, 1e-6)], 0);
    inj.set(latent.slice(0, 4), 4);
    inj.set([latent[4], latent[5], latent[6], strength], 8);
    new Uint32Array(inj.buffer)[12] = mode;
    return inj;
  }

  clearPigment(): void {
    if (this.destroyed) return;
    this.runParticleKernel(this.kernels.injectAll);
  }

  stampImage(image: StampImage, place: StampPlacement, options: { depth?: number; strength?: number } = {}): void {
    if (this.destroyed) return;
    const { width, height, data } = image;
    const n = width * height;
    if (!(width >= 1 && height >= 1) || n > STAMP_MAX_PIXELS) throw new Error(`stampImage: ${width}×${height} pixels, at most ${STAMP_MAX_PIXELS}`);
    if (data.length < STAMP_FLOATS_PER_PIXEL * n) throw new Error(`stampImage: ${data.length} floats for ${n} pixels`);
    const w = place.x1 - place.x0, d = place.z1 - place.z0;
    if (!(w > 0 && d > 0)) throw new Error('stampImage: the placement needs x0 < x1 and z0 < z1');
    const depth = options.depth ?? stampDepth(this.dims.h);
    const info = new Float32Array(12);
    info.set([place.x0, place.z0, 1 / w, 1 / d], 0);
    new Uint32Array(info.buffer).set([width, height, 0, 0], 4);
    info.set([Math.max(depth, 0), options.strength ?? 1, 0, 0], 8);
    const q = this.device.queue;
    q.writeBuffer(this.bufStampInfo, 0, info);
    q.writeBuffer(this.bufStamp, 0, data, 0, STAMP_FLOATS_PER_PIXEL * n);
    q.writeBuffer(this.bufStampTop, 0, new Uint32Array(this.dims.nx * this.dims.nz));
    const enc = this.device.createCommandEncoder({ label: 'GpuMpm-stamp' });
    const pass = enc.beginComputePass();
    this.dispatchParticles(pass, this.kernels.stampProbe, 0);
    this.dispatchParticles(pass, this.kernels.stamp, 0);
    this.encodeFrameKernels(pass, 0, false);
    pass.end();
    q.submit([enc.finish()]);
  }

  /** Submit a standalone particle kernel followed by a raster+pack so the volume reflects it. */
  private runParticleKernel(k: Kernel): void {
    const enc = this.device.createCommandEncoder({ label: `GpuMpm-${k.name}` });
    const pass = enc.beginComputePass();
    this.dispatchParticles(pass, k, 0);
    this.encodeFrameKernels(pass, 0, false, false);
    pass.end();
    this.device.queue.submit([enc.finish()]);
  }

  cutAndFold(): void {
    if (this.destroyed || this.operatorBusy) return;
    this.foldMode = 1;
    this.foldFeed = Math.max(this.params.logFeed, 0);
    const omega = this.params.omega;
    this.foldLong = this.rollStyle === 'long';
    this.foldWindSpeed = windSpeed(omega);
    this.foldWindSeconds = windSeconds(omega);
    this.foldRollSeconds = rollSeconds(omega, this.foldLong);
    this.foldTotalSeconds = foldDuration(this.foldFeed, omega, this.foldLong);
    this.foldPending = true;
  }

  get operatorRollSeconds(): number {
    return this.foldRollSeconds;
  }

  cutAndFlop(side: 'left' | 'right'): void {
    if (this.destroyed || this.operatorBusy) return;
    this.foldMode = side === 'left' ? 2 : 3;
    this.hand = handTimes(this.params.omega, this.params.gap, this.params.foldPasses);
    this.foldPassesLeft = this.hand.passes;
    this.foldRest = 0;
    this.foldPending = true;
  }

  get operatorHandTimes(): HandTimes {
    return this.hand;
  }

  get operatorBusy(): boolean {
    return this.foldActive || this.foldPending || this.foldRest > 0;
  }

  async readParticles(): Promise<ParticleSnapshot> {
    const n = this.count;
    // positions / velocities are vec4 on the GPU; the snapshot is xyz-interleaved
    const sizes = [4 * n, 4 * n, 7 * n, MAT_FLOATS * n, n, 4 * n, 4 * n].map((f) => f * 4);
    const total = sizes.reduce((a, b) => a + b, 0);
    if (!this.readbackStaging || this.readbackStaging.size < total) {
      this.readbackStaging?.destroy();
      this.readbackStaging = this.device.createBuffer({ size: Math.max(total, 16), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, label: 'GpuMpm-readback' });
    }
    const staging = this.readbackStaging;
    const enc = this.device.createCommandEncoder();
    let off = 0;
    for (const [buf, size] of [[this.bufPos, sizes[0]], [this.bufVel, sizes[1]], [this.bufLat, sizes[2]], [this.bufMat, sizes[3]], [this.bufFlags, sizes[4]], [this.bufLamina, sizes[5]], [this.bufMix, sizes[6]]] as [GPUBuffer, number][]) {
      if (size > 0) enc.copyBufferToBuffer(buf, 0, staging, off, size);
      off += size;
    }
    this.device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ, 0, Math.max(total, 16));
    const bytes = staging.getMappedRange(0, Math.max(total, 16));
    off = 0;
    const take = (size: number): ArrayBuffer => { const s = bytes.slice(off, off + size); off += size; return s; };
    const strip = (buf: ArrayBuffer): Float32Array => {
      const v4 = new Float32Array(buf);
      const v3 = new Float32Array(3 * n);
      for (let i = 0; i < n; i++) { v3[3 * i] = v4[4 * i]; v3[3 * i + 1] = v4[4 * i + 1]; v3[3 * i + 2] = v4[4 * i + 2]; }
      return v3;
    };
    const posRaw = new Float32Array(take(sizes[0]));
    const loads = new Float32Array(n);
    for (let i = 0; i < n; i++) loads[i] = posRaw[4 * i + 3];
    const velocities = strip(take(sizes[1]));
    const latents = new Float32Array(take(sizes[2]));
    // F out of the matrix buffer
    const mat = new Float32Array(take(sizes[3]));
    const deformation = new Float32Array(9 * n);
    const velocityGradient = new Float32Array(9 * n);
    for (let i = 0; i < n; i++) {
      const f = MAT_FLOATS * i + MAT_F;
      for (let c = 0; c < 9; c++) deformation[9 * i + c] = mat[f + c];
      const g = MAT_FLOATS * i + MAT_C;
      for (let c = 0; c < 9; c++) velocityGradient[9 * i + c] = mat[g + c];
    }
    // the lamina kernels' vec4 per particle: (ln s0, mixed) and the undispersed load
    const flagsRaw = new Uint32Array(take(sizes[4]));
    const laminae = new Float32Array(take(sizes[5]));
    const mixRaw = new Float32Array(take(sizes[6]));
    const mixState = new Float32Array(2 * n);
    const undispersed = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      mixState[2 * i] = mixRaw[4 * i]; mixState[2 * i + 1] = mixRaw[4 * i + 1];
      undispersed[i] = mixRaw[4 * i + 2];
    }
    const snap: ParticleSnapshot = {
      count: n,
      positions: strip(posRaw.buffer),
      velocities,
      loads,
      latents,
      deformation,
      velocityGradient,
      flags: flagsRaw,
      laminae,
      mixState,
      undispersed
    };
    staging.unmap();
    return snap;
  }

  async readCounters(): Promise<{ resets: number; pushOuts: number }> {
    const staging = this.device.createBuffer({ label: 'GpuMpm-counters-read', size: 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.device.createCommandEncoder({ label: 'GpuMpm-counters-read' });
    enc.copyBufferToBuffer(this.bufBox, 4 * BOX_DIAG, staging, 0, 8);
    this.device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const u = new Uint32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    staging.destroy();
    return { resets: u[0], pushOuts: u[1] };
  }

  async readColourBox(): Promise<{ origin: [number, number, number]; cell: number; eighths: number }> {
    const staging = this.device.createBuffer({ label: 'GpuMpm-fine-box-read', size: 32, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.device.createCommandEncoder({ label: 'GpuMpm-fine-box-read' });
    enc.copyBufferToBuffer(this.bufFineBox, 0, staging, 0, 32);
    this.device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const f = new Float32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    staging.destroy();
    return { origin: [f[0], f[1], f[2]], cell: f[3], eighths: Math.round(f[5]) };
  }

  async readDensity(): Promise<Float32Array> {
    const d = this.dims;
    const bytesPerRow = Math.ceil((d.nx * 8) / 256) * 256;
    const size = bytesPerRow * d.ny * d.nz;
    const staging = this.device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, label: 'GpuMpm-density' });
    const enc = this.device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: this.volA }, { buffer: staging, bytesPerRow, rowsPerImage: d.ny }, [d.nx, d.ny, d.nz]);
    this.device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const u16 = new Uint16Array(staging.getMappedRange());
    const out = new Float32Array(d.nodeCount);
    const rowU16 = bytesPerRow / 2;
    for (let k = 0; k < d.nz; k++) {
      for (let j = 0; j < d.ny; j++) {
        const row = (k * d.ny + j) * rowU16;
        const dst = (k * d.ny + j) * d.nx;
        for (let i = 0; i < d.nx; i++) out[dst + i] = halfToFloat(u16[row + i * 4]);
      }
    }
    staging.unmap();
    staging.destroy();
    return out;
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    for (const b of [this.bufPos, this.bufVel, this.bufMat, this.bufLat, this.bufFlags, this.bufLamina, this.bufMix, this.bufFold, this.bufFoldInfo, this.bufFoldTables,
      this.bufGMass, this.bufGMom, this.bufGVel, this.bufPMass, this.bufPLat, this.bufParams, this.bufInject, this.bufInjectAll, this.bufProbe, this.bufPLoad,
      this.bufStamp, this.bufStampTop, this.bufStampInfo, this.bufBox, this.bufBoxArgs, this.bufBoxLast, this.bufFineBox, this.bufChunks]) {
      b.destroy();
    }
    this.readbackStaging?.destroy();
    this.queryResolve?.destroy();
    for (const s of this.queryStaging) s.buffer.destroy();
    this.querySet?.destroy();
    this.volA.destroy();
    this.finA.destroy();
    this.finB.destroy();
    this.finC.destroy();
    for (const b of [this.bufFMass, this.bufFLat, this.bufFLoad, this.bufFCov, this.bufPCov, this.bufXCap, this.bufXQ, this.bufXBeta]) b.destroy();
  }
}
