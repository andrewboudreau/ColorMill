/**
 * Held pigment chunks: the host's side of the chunk table (chunk.wgsl).
 *
 * The table has room for CHUNK_MAX chunks. A chunk is finished when its last particle has crossed the
 * level it feeds in at, which the kernels do not report; but every particle of a chunk sinks by the
 * same distance each frame the kernels run, so the host can follow that distance and know. A finished
 * chunk's slot is handed to the next chunk, and with no slot in use the kernels need not run.
 */

import { PIGMENT_CHUNK_RADIUS } from '../config/mill';

/** How fast a held chunk sinks through its level (sim units / s): a medium chunk sinks its own height in
    `chunkFeed` seconds (MillParams.chunkFeed; 0 = the feed is off). */
export function chunkFeedSpeed(chunkFeed: number): number {
  return chunkFeed > 0 ? (2 * PIGMENT_CHUNK_RADIUS) / chunkFeed : 0;
}

/** The table's header words, the words a chunk takes, and how many chunks it holds (mirrored in chunk.wgsl). */
export const CHUNK_HEADER = 4;
export const CHUNK_WORDS = 8;
export const CHUNK_MAX = 32;

export class ChunkSlots {
  /** per slot: how far its chunk has still to sink before all of it has been let go; 0 = the slot is free */
  private readonly left = new Float64Array(CHUNK_MAX);

  /** Take a free slot for a chunk that has `height` to sink (> 0); -1 when the table is full. */
  take(height: number): number {
    if (!(height > 0)) return -1;
    const slot = this.left.indexOf(0);
    if (slot >= 0) this.left[slot] = height;
    return slot;
  }

  /** The kernels ran a frame: every held chunk sank `distance`. */
  advance(distance: number): void {
    // a chunk that has sunk its whole height stays in its slot (as a negative remainder) until reap()
    // (never exactly 0, which would read as a free slot that reap() had not seen)
    for (let i = 0; i < CHUNK_MAX; i++) if (this.left[i] !== 0) this.left[i] = this.left[i] - distance || -Number.MIN_VALUE;
  }

  /** Free the slots whose chunks have sunk their whole height; returns them. */
  reap(): number[] {
    const done: number[] = [];
    for (let i = 0; i < CHUNK_MAX; i++) if (this.left[i] < 0) { this.left[i] = 0; done.push(i); }
    return done;
  }

  /** Free every slot (the chunks were let go at once, or the mill was reset). */
  clear(): void {
    this.left.fill(0);
  }

  /** True while any chunk is held. */
  get any(): boolean {
    return this.left.some((v) => v !== 0);
  }

  /** How many slots the kernels must look through: one past the last in use. */
  get count(): number {
    for (let i = CHUNK_MAX - 1; i >= 0; i--) if (this.left[i] !== 0) return i + 1;
    return 0;
  }
}
