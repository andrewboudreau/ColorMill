import { describe, expect, it } from 'vitest';
import { CHUNK_MAX, ChunkSlots } from '../src/sim/chunks';

describe('ChunkSlots', () => {
  it('hands out slots in order and reports how many the kernels must scan', () => {
    const s = new ChunkSlots();
    expect(s.any).toBe(false);
    expect(s.count).toBe(0);
    expect(s.take(0.2)).toBe(0);
    expect(s.take(0.3)).toBe(1);
    expect(s.any).toBe(true);
    expect(s.count).toBe(2);
  });

  it('refuses a chunk when the table is full, and one with nothing to sink', () => {
    const s = new ChunkSlots();
    expect(s.take(0)).toBe(-1);
    expect(s.take(NaN)).toBe(-1);
    for (let i = 0; i < CHUNK_MAX; i++) expect(s.take(0.2)).toBe(i);
    expect(s.take(0.2)).toBe(-1);
  });

  it('frees a slot once its chunk has sunk its whole height, and reuses it', () => {
    const s = new ChunkSlots();
    s.take(0.2);
    s.take(0.4);
    s.advance(0.15);
    expect(s.reap()).toEqual([]);
    s.advance(0.15);                    // the first has sunk 0.3 of its 0.2
    expect(s.reap()).toEqual([0]);
    expect(s.reap()).toEqual([]);
    expect(s.count).toBe(2);            // slot 1 is still in use
    expect(s.take(0.2)).toBe(0);        // the freed slot goes to the next chunk
    s.advance(1);
    expect(s.reap()).toEqual([0, 1]);
    expect(s.any).toBe(false);
    expect(s.count).toBe(0);
  });

  it('never fills up over a long session: far more than CHUNK_MAX chunks, one after another', () => {
    const s = new ChunkSlots();
    for (let n = 0; n < 10 * CHUNK_MAX; n++) {
      s.reap();
      expect(s.take(0.2)).toBeGreaterThanOrEqual(0);
      for (let f = 0; f < 5; f++) s.advance(0.05);
    }
    expect(s.count).toBeLessThanOrEqual(2);
  });

  it('clear frees everything', () => {
    const s = new ChunkSlots();
    for (let i = 0; i < 5; i++) s.take(0.2);
    s.clear();
    expect(s.any).toBe(false);
    expect(s.take(0.2)).toBe(0);
  });
});
