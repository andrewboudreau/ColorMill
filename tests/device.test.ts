import { afterEach, describe, expect, it, vi } from 'vitest';
import { STORAGE_BUFFERS_NEEDED, WebGpuUnavailableError, createGpuContext } from '../src/gpu/device';

/** A navigator whose adapter reports the given storage-buffer limit; requestDevice must not be reached when it is too low. */
function stubAdapter(maxStorageBuffersPerShaderStage: number, requestDevice: () => Promise<unknown>): void {
  const adapter = {
    features: new Set<string>(),
    limits: { maxStorageBuffersPerShaderStage, maxStorageBufferBindingSize: 1 << 27, maxBufferSize: 1 << 28, maxComputeWorkgroupsPerDimension: 65535 },
    info: { vendor: 'test', architecture: '', description: 'test adapter' },
    requestDevice
  };
  vi.stubGlobal('navigator', { gpu: { requestAdapter: async () => adapter, getPreferredCanvasFormat: () => 'bgra8unorm' } });
}

describe('createGpuContext', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('says so when the browser has no WebGPU', async () => {
    vi.stubGlobal('navigator', {});
    await expect(createGpuContext()).rejects.toBeInstanceOf(WebGpuUnavailableError);
  });

  it('refuses an adapter with too few storage buffers a stage, before asking for a device', async () => {
    const requestDevice = vi.fn(async () => { throw new Error('not reached'); });
    stubAdapter(STORAGE_BUFFERS_NEEDED - 2, requestDevice);
    const err = await createGpuContext().catch((e: unknown) => e);
    expect(err).toBeInstanceOf(WebGpuUnavailableError);
    expect((err as Error).message).toContain(`allows ${STORAGE_BUFFERS_NEEDED - 2} storage buffers`);
    expect((err as Error).message).toContain(`needs ${STORAGE_BUFFERS_NEEDED}`);
    expect(requestDevice).not.toHaveBeenCalled();
  });

  it('asks for a device when the adapter has enough', async () => {
    const limits = { maxStorageBuffersPerShaderStage: STORAGE_BUFFERS_NEEDED, maxStorageBufferBindingSize: 1 << 27, maxBufferSize: 1 << 28, maxComputeInvocationsPerWorkgroup: 256, maxComputeWorkgroupsPerDimension: 65535 };
    const requestDevice = vi.fn(async () => ({ features: new Set<string>(), limits, lost: new Promise(() => {}) }));
    stubAdapter(STORAGE_BUFFERS_NEEDED, requestDevice);
    const ctx = await createGpuContext();
    expect(requestDevice).toHaveBeenCalledOnce();
    expect(ctx.caps.adapterDescription).toBe('test adapter');
  });
});
