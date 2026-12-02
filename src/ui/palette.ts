/**
 * Bottom bar: the drop-slot strip (where along the roll the next tap lands),
 * large round pigment swatches (tap = inject), a custom colour swatch backed
 * by <input type="color">, and the action buttons (Cut & roll, Cut & fold,
 * Stamp picture, Clear pigment, Reset, Pause/Play).
 */
import { PALETTE_ORDER, PIGMENTS } from '../color/pigments';
import { DROP_SLOTS, PIGMENT_CHUNK_SIZES } from '../config/mill';

export interface PaletteCallbacks {
  onPigment(key: string): void;
  /** the operator picked a drop slot (0-based, left to right along the roll) */
  onSlot(slot: number): void;
  /** the operator picked a chunk size (index into PIGMENT_CHUNK_SIZES) */
  onChunkSize(size: number): void;
  /** the picker closed on a new colour ('#rrggbb') */
  onCustom(hex: string): void;
  onCutFold(): void;
  /** cut the sheet at the middle and flop one half over onto the other (sides alternate) */
  onCutFlop(): void;
  /** the operator picked a picture to stamp on the bank */
  onStampFile(file: File): void;
  onClear(): void;
  onReset(): void;
  onTogglePause(): void;
}

/** How long the press animation shows (styles.css cm-pop runs 0.28 s). */
const FLASH_MS = 300;

export class Palette {
  readonly el: HTMLElement;
  readonly customInput: HTMLInputElement;
  private readonly pauseButton: HTMLButtonElement;
  private readonly stampInput: HTMLInputElement;
  private readonly swatches = new Map<string, HTMLButtonElement>();
  private readonly flashTimers = new WeakMap<HTMLElement, ReturnType<typeof setTimeout>>();
  private readonly slotButtons: HTMLButtonElement[] = [];
  private readonly sizeButtons: HTMLButtonElement[] = [];
  private slot = 0;
  private size = 1;

  constructor(parent: HTMLElement, private readonly cb: PaletteCallbacks, customHex = '#ff8a00', slot = 0, size = 1) {
    this.el = document.createElement('div');
    this.el.className = 'cm-palette';
    this.el.setAttribute('role', 'toolbar');
    this.el.setAttribute('aria-label', 'Pigments and actions');

    // drop slots: a strip of positions along the roll, left to right as seen
    // from the front; the chosen one is where the next tap sets its chunk down
    const slots = document.createElement('div');
    slots.className = 'cm-slots';
    slots.setAttribute('role', 'radiogroup');
    slots.setAttribute('aria-label', 'Pigment drop position along the roll');
    slots.title = 'Where the next pigment lands, left to right along the roll ([ and ])';
    for (let i = 0; i < DROP_SLOTS; i++) {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'cm-slot';
      b.dataset.slot = String(i);
      b.setAttribute('role', 'radio');
      b.setAttribute('aria-label', `Drop slot ${i + 1} of ${DROP_SLOTS}`);
      b.addEventListener('click', () => { this.setSlot(i); this.cb.onSlot(i); b.blur(); });
      slots.appendChild(b);
      this.slotButtons.push(b);
    }
    this.setSlot(slot);

    // chunk sizes: small, medium, large dollops
    const sizes = document.createElement('div');
    sizes.className = 'cm-sizes';
    sizes.setAttribute('role', 'radiogroup');
    sizes.setAttribute('aria-label', 'Pigment chunk size');
    sizes.title = 'How big a chunk the next tap drops (- and =)';
    PIGMENT_CHUNK_SIZES.forEach((sz, i) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = `cm-size cm-size-${sz.key}`;
      b.dataset.size = String(i);
      b.setAttribute('role', 'radio');
      b.setAttribute('aria-label', `${sz.label} chunk`);
      b.addEventListener('click', () => { this.setChunkSize(i); this.cb.onChunkSize(i); b.blur(); });
      sizes.appendChild(b);
      this.sizeButtons.push(b);
    });
    this.setChunkSize(size);

    const swatches = document.createElement('div');
    swatches.className = 'cm-swatches';
    let lastFamily: string | undefined;
    PALETTE_ORDER.forEach((key, i) => {
      const p = PIGMENTS[key];
      if (!p) return;
      if (lastFamily && p.family !== lastFamily) {
        // silicone pastes first, then the artist pigments kept for range
        const gap = document.createElement('span');
        gap.className = 'cm-swatch-divider';
        gap.title = 'Artist pigments (not used in silicone)';
        swatches.appendChild(gap);
      }
      lastFamily = p.family;
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'cm-swatch';
      b.style.setProperty('--c', p.hex);
      b.dataset.pigment = key;
      b.dataset.family = p.family;
      const kind = p.family === 'silicone' ? 'silicone paste' : 'artist pigment';
      b.title = `${p.name}${i < 8 ? ` (${i + 1})` : ''} · ${kind}`;
      b.setAttribute('aria-label', `Add ${p.name}`);
      if (i < 8) {
        const k = document.createElement('span');
        k.className = 'cm-swatch-key';
        k.textContent = String(i + 1);
        b.appendChild(k);
      }
      b.addEventListener('click', () => {
        this.flash(b);
        this.cb.onPigment(key);
        b.blur(); // keep Space/Enter for the viewport shortcuts, not a re-click
      });
      swatches.appendChild(b);
      this.swatches.set(key, b);
    });

    // custom colour: the native picker sits invisibly over a round swatch
    const custom = document.createElement('label');
    custom.className = 'cm-swatch cm-swatch-custom';
    custom.title = 'Custom colour';
    custom.style.setProperty('--c', customHex);
    this.customInput = document.createElement('input');
    this.customInput.type = 'color';
    this.customInput.value = customHex;
    this.customInput.setAttribute('aria-label', 'Custom pigment colour');
    this.customInput.addEventListener('input', () => custom.style.setProperty('--c', this.customInput.value));
    this.customInput.addEventListener('change', () => {
      custom.style.setProperty('--c', this.customInput.value);
      this.flash(custom);
      this.cb.onCustom(this.customInput.value);
    });
    const plus = document.createElement('span');
    plus.className = 'cm-swatch-plus';
    plus.setAttribute('aria-hidden', 'true');
    plus.textContent = '+';
    custom.append(this.customInput, plus);
    swatches.appendChild(custom);

    const actions = document.createElement('div');
    actions.className = 'cm-actions';
    this.button(actions, 'Cut & roll', 'F', () => this.cb.onCutFold());
    this.button(actions, 'Cut & fold', 'C', () => this.cb.onCutFlop());
    // stamp a picture: the file picker sits behind a plain button
    this.stampInput = document.createElement('input');
    this.stampInput.type = 'file';
    this.stampInput.accept = 'image/*';
    this.stampInput.hidden = true;
    this.stampInput.setAttribute('aria-label', 'Picture to stamp on the bank');
    this.stampInput.addEventListener('change', () => {
      const f = this.stampInput.files?.[0];
      if (f) this.cb.onStampFile(f);
      this.stampInput.value = '';
    });
    const stamp = this.button(actions, 'Stamp picture', undefined, () => this.stampInput.click());
    stamp.title = 'Stamp a picture onto the bank before milling (or drop an image file on the mill)';
    stamp.appendChild(this.stampInput);
    this.button(actions, 'Clear pigment', undefined, () => this.cb.onClear());
    this.button(actions, 'Reset', 'R', () => this.cb.onReset());
    this.pauseButton = this.button(actions, 'Pause', 'Space', () => this.cb.onTogglePause());
    this.pauseButton.classList.add('cm-btn-primary');
    this.pauseButton.setAttribute('aria-pressed', 'false');

    this.el.append(slots, sizes, swatches, actions);
    parent.appendChild(this.el);
  }

  /** Highlight `slot` as the one taps land on (does not fire the callback). */
  setSlot(slot: number): void {
    this.slot = Math.min(DROP_SLOTS - 1, Math.max(0, Math.round(slot)));
    this.slotButtons.forEach((b, i) => {
      const on = i === this.slot;
      b.classList.toggle('is-on', on);
      b.setAttribute('aria-checked', String(on));
    });
  }

  /** the drop slot taps currently land on (0-based) */
  get dropSlot(): number {
    return this.slot;
  }

  /** Highlight chunk size `size` (index into PIGMENT_CHUNK_SIZES) without firing the callback. */
  setChunkSize(size: number): void {
    this.size = Math.min(PIGMENT_CHUNK_SIZES.length - 1, Math.max(0, Math.round(size)));
    this.sizeButtons.forEach((b, i) => {
      const on = i === this.size;
      b.classList.toggle('is-on', on);
      b.setAttribute('aria-checked', String(on));
    });
  }

  get chunkSize(): number {
    return this.size;
  }

  /** Press animation on the active slot (a pigment just landed there). */
  flashSlot(): void {
    const b = this.slotButtons[this.slot];
    if (b) this.flash(b);
  }

  private button(parent: HTMLElement, label: string, key: string | undefined, onClick: () => void): HTMLButtonElement {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'cm-btn';
    b.textContent = label;
    if (key) b.title = `${label} (${key})`;
    b.addEventListener('click', () => { onClick(); b.blur(); });
    parent.appendChild(b);
    return b;
  }

  /** Short press animation, also used when a keyboard shortcut fires. The class comes off again when the
      animation is over (on a timer: with reduced motion there is no animation to end), so the element
      does not stay pressed. */
  flash(el: HTMLElement): void {
    el.classList.remove('is-flash');
    // restart the animation
    void el.offsetWidth;
    el.classList.add('is-flash');
    clearTimeout(this.flashTimers.get(el));
    this.flashTimers.set(el, setTimeout(() => el.classList.remove('is-flash'), FLASH_MS));
  }

  flashPigment(key: string): void {
    const b = this.swatches.get(key);
    if (b) this.flash(b);
  }

  setPaused(paused: boolean): void {
    this.pauseButton.textContent = paused ? 'Play' : 'Pause';
    this.pauseButton.setAttribute('aria-pressed', String(paused));
    this.pauseButton.title = `${paused ? 'Play' : 'Pause'} (Space)`;
  }

  /** Pigment keys in on-screen order (for the 1–8 shortcuts). */
  get order(): readonly string[] {
    return PALETTE_ORDER;
  }

  destroy(): void {
    this.el.remove();
  }
}
