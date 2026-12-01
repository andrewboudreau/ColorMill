/**
 * ColorMill v2 — deep links (pure TS, tested).
 *
 * A mill start is everything needed to restart a simulation from a URL:
 * the pigment chunks to set down (`?drops=`, src/drops.ts), the batch size
 * and quality preset when they were chosen on purpose, and any mill parameter
 * that differs from its default.
 * The same query keys work on the simulator (`index.html?…`) and on the
 * colour mixer (`mixer.html?mix=…&…`, which forwards them to the mill), and
 * only values that differ from the defaults are written, so most links stay
 * short: `index.html?drops=naphtholRed@2.m&gap=0.06&preset=high`.
 *
 * Experimental mode (`?experimental=1`): the upper caps come off. A URL value
 * is then accepted as written (snapped to the step, floored at the slider's
 * minimum, never capped), and the sliders stretch to EXPERIMENTAL_SCALE times
 * their normal top. Lower bounds stay: a negative gap or a friction ratio
 * below 1 breaks the physics rather than stressing it. The solver is not
 * guaranteed stable up there (a fixed substep against a much faster roll),
 * which is the point of the mode.
 */
import { findPigment } from '../color/pigments';
import { formatDrops, parseDrops, type Drop } from '../drops';
import { parseStampText } from '../stamp';
import {
  BATCH_LIMITS, DEFAULT_PARAMS, PARAM_LIMITS, QUALITY_PRESETS, omegaToRpm, type MillParams, type QualityPreset, type RollStyle } from './mill';

/** Mill parameters that a link may carry, in the order they are written (and shown in the drawer). */
export const LINK_PARAM_KEYS: readonly (keyof MillParams)[] = [
  'omega', 'frictionRatio', 'gap', 'guideWidth', 'stiffness', 'dispersion', 'gravity', 'backFriction', 'logFeed', 'foldPasses', 'streak', 'chunkFeed'
];

/** Label and readout for each linkable parameter (the drawer and the mixer's mill settings share these). */
export const PARAM_LABELS: Readonly<Record<keyof MillParams, { label: string; format: (v: number) => string }>> = {
  omega: { label: 'Roller speed', format: (v) => `${omegaToRpm(v).toFixed(1)} rpm` },
  frictionRatio: { label: 'Friction ratio', format: (v) => `${v.toFixed(2)}×` },
  gap: { label: 'Nip gap', format: (v) => v.toFixed(3) },
  dispersion: { label: 'Dispersion', format: (v) => v.toFixed(2) },
  gravity: { label: 'Gravity', format: (v) => v.toFixed(1) },
  stiffness: { label: 'Putty stiffness', format: (v) => `${v.toFixed(2)}×` },
  backFriction: { label: 'Back-roll friction', format: (v) => v.toFixed(2) },
  logFeed: { label: 'Log feed', format: (v) => (v > 0 ? `lower in ${v.toFixed(2)}/s` : 'drop') },
  foldPasses: { label: 'Cut & fold passes', format: (v) => `${Math.round(v)} × lift, pull, drop` },
  streak: { label: 'Colour streaks', format: (v) => (v > 0 ? `${Math.round(v)} spacings` : 'off') },
  chunkFeed: { label: 'Chunk feed', format: (v) => (v > 0 ? `over ${v.toFixed(1)} s` : 'dropped whole') },
  guideWidth: { label: 'Side guides', format: (v) => (v < 1 ? `${Math.round(v * 100)}% of the roll` : 'at the roll ends') },
  tackCells: { label: 'Tack band', format: (v) => (v > 0 ? `${v.toFixed(1)} cells` : 'auto') }
};

/** How far past their normal top the sliders reach in experimental mode. */
export const EXPERIMENTAL_SCALE = 4;

export interface MillStart {
  /** caps lifted (?experimental=1) */
  experimental: boolean;
  drops: Drop[];
  /** bank volume multiplier, only when chosen on purpose (the preset's own batch otherwise) */
  batch?: number;
  /** only when pinned on purpose (auto-select otherwise) */
  preset?: QualityPreset;
  /** only the parameters that differ from DEFAULT_PARAMS */
  params: Partial<MillParams>;
  /** cut & roll puts the roll back doubled (default) or as one long roll (?roll=long) */
  roll?: RollStyle;
  /** a line of text stamped on the bank at the start (?stamp=), '' or absent for none */
  stamp?: string;
  /** the stamp's colour (?ink=): a pigment name or '#rrggbb'; absent for black */
  ink?: string;
}

/** `?roll=long` for the long single roll; anything else is the doubled roll. */
export function parseRollStyle(query: URLSearchParams): RollStyle {
  return query.get('roll') === 'long' ? 'long' : 'double';
}

export function isPreset(v: unknown): v is QualityPreset {
  return typeof v === 'string' && v in QUALITY_PRESETS;
}

/** Parameters whose top is geometry, not caution: experimental mode does not lift it (the side guides cannot
    stand wider apart than the rolls are long). */
const HARD_CAPPED: ReadonlySet<keyof MillParams> = new Set<keyof MillParams>(['guideWidth']);

/** The slider's top: the normal cap, or EXPERIMENTAL_SCALE times it with the caps lifted. */
export function paramMax(key: keyof MillParams, experimental = false): number {
  const l = PARAM_LIMITS[key];
  return experimental && !HARD_CAPPED.has(key) ? parseFloat((l.max * EXPERIMENTAL_SCALE).toFixed(6)) : l.max;
}

/**
 * Snap to the parameter's step and clamp to its range. With `experimental`
 * the value is floored at the minimum but never capped (a link may say 50).
 */
export function clampParam(key: keyof MillParams, v: number, experimental = false): number {
  const l = PARAM_LIMITS[key];
  const snapped = Math.round(v / l.step) * l.step;
  const floored = Math.max(l.min, parseFloat(snapped.toFixed(6)));
  return experimental && !HARD_CAPPED.has(key) ? floored : Math.min(l.max, floored);
}

/** `?experimental=1` (or `x=1`). */
export function parseExperimental(query: URLSearchParams): boolean {
  const v = query.get('experimental') ?? query.get('x');
  return v === '1' || v === 'true';
}

/** True when the value is the default to within half a step. */
export function isDefaultParam(key: keyof MillParams, v: number): boolean {
  return Math.abs(v - DEFAULT_PARAMS[key]) < 0.5 * PARAM_LIMITS[key].step;
}

/** Clamp a batch multiplier to the accepted range; anything unusable is 1. */
export function clampBatch(v: number): number {
  if (!Number.isFinite(v) || v <= 0) return 1;
  return Math.min(Math.max(v, BATCH_LIMITS.min), BATCH_LIMITS.max);
}

/** `?batch=`: the multiplier, clamped; undefined when absent or unusable (the preset's own batch then). */
export function parseBatch(raw: string | null | undefined): number | undefined {
  const v = parseFloat(raw ?? '');
  return Number.isFinite(v) && v > 0 ? clampBatch(v) : undefined;
}

/**
 * The mill parameters a query carries that differ from the defaults (finite,
 * snapped, clamped; uncapped when `experimental`, which defaults to the
 * query's own ?experimental= flag).
 */
export function parseMillParams(query: URLSearchParams, experimental = parseExperimental(query)): Partial<MillParams> {
  const out: Partial<MillParams> = {};
  for (const key of LINK_PARAM_KEYS) {
    const raw = query.get(key);
    if (raw === null) continue;
    const v = parseFloat(raw);
    if (!Number.isFinite(v)) continue;
    const c = clampParam(key, v, experimental);
    if (!isDefaultParam(key, c)) out[key] = c;
  }
  return out;
}

/** Everything a URL says about how to start the mill. */
export function parseMillStart(search: string | URLSearchParams): MillStart {
  const q = typeof search === 'string' ? new URLSearchParams(search) : search;
  const preset = q.get('preset');
  const experimental = parseExperimental(q);
  return {
    experimental,
    drops: parseDrops(q.get('drops')),
    batch: parseBatch(q.get('batch')),
    preset: isPreset(preset) ? preset : undefined,
    params: parseMillParams(q, experimental),
    roll: parseRollStyle(q),
    stamp: parseStampText(q.get('stamp')) || undefined,
    ink: parseInk(q.get('ink'))
  };
}

/** `?ink=`: a pigment name / alias or a hex colour, normalised ('#rrggbb' lowercase); undefined when unusable. */
export function parseInk(raw: string | null | undefined): string | undefined {
  const t = (raw ?? '').trim();
  if (!t) return undefined;
  const p = findPigment(t);
  if (p) return p.key;
  const m = /^#?([0-9a-f]{6})$/i.exec(t);
  return m ? `#${m[1].toLowerCase()}` : undefined;
}

function fmtNum(v: number): string {
  return parseFloat(v.toFixed(4)).toString();
}

/**
 * The query string (no '?') for a start: the experimental flag, drops, then
 * batch, preset and the non-default parameters, each only when it says
 * something. A batch is written whenever the start has one, 1 included: the
 * page's own default is its preset's batch, not 1. Built by hand: ',', '@', ':' and '.' are legal in a query and
 * read better than escapes. Parameters are capped unless the start is
 * experimental, so a link never carries a value the page it opens would
 * refuse.
 */
export function formatMillQuery(start: Partial<MillStart>, extra: readonly (readonly [string, string])[] = []): string {
  const parts: string[] = [];
  for (const [k, v] of extra) if (v) parts.push(`${k}=${v}`);
  const experimental = !!start.experimental;
  if (experimental) parts.push('experimental=1');
  const drops = start.drops && start.drops.length ? formatDrops(start.drops) : '';
  if (drops) parts.push(`drops=${drops}`);
  if (start.batch !== undefined) parts.push(`batch=${fmtNum(clampBatch(start.batch))}`);
  if (start.preset) parts.push(`preset=${start.preset}`);
  if (start.roll === 'long') parts.push('roll=long');
  const stamp = parseStampText(start.stamp);
  if (stamp) {
    parts.push(`stamp=${encodeURIComponent(stamp)}`);
    const ink = parseInk(start.ink);
    if (ink) parts.push(`ink=${ink.replace('#', '')}`);
  }
  const p = start.params ?? {};
  for (const key of LINK_PARAM_KEYS) {
    const v = p[key];
    if (v === undefined || !Number.isFinite(v)) continue;
    const c = clampParam(key, v, experimental);
    if (!isDefaultParam(key, c)) parts.push(`${key}=${fmtNum(c)}`);
  }
  return parts.join('&');
}

/** `base?query`, or just `base` when the start is all defaults. */
export function millLink(start: Partial<MillStart>, base = 'index.html'): string {
  const q = formatMillQuery(start);
  return q ? `${base}?${q}` : base;
}
