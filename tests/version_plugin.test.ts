import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { build, createLogger, type Rollup } from 'vite';
// @ts-expect-error a plain .mjs, like the other Node-side scripts: no type declarations
import { versionPlugin } from '../scripts/version-plugin.mjs';

const git = vi.hoisted(() => vi.fn());
vi.mock('node:child_process', async (original) => ({ ...(await original<object>()), execFileSync: git }));

const COMMIT = '0123456789abcdef0123456789abcdef01234567';

/** a one-module `vite build` with the plugin, kept in memory: version.json's text, and the warnings printed */
async function buildVersion(): Promise<{ version: string | undefined; warnings: string[] }> {
  const warnings: string[] = [];
  const customLogger = createLogger('silent');
  customLogger.warn = (msg) => void warnings.push(msg);
  const entry = { name: 'entry', resolveId: (id: string) => (id === 'entry' ? id : null), load: (id: string) => (id === 'entry' ? 'console.log(1)' : null) };
  const out = (await build({
    root: 'tests', configFile: false, customLogger, plugins: [entry, versionPlugin()],
    build: { write: false, rollupOptions: { input: 'entry' } }
  })) as Rollup.RollupOutput;
  const file = out.output.find((f) => f.fileName === 'version.json');
  return { version: file?.type === 'asset' ? String(file.source) : undefined, warnings };
}

describe('version.json', () => {
  // the plugin stands aside under vitest, so a test that wants a real build takes the flag away
  beforeEach(() => void vi.stubEnv('VITEST', undefined));
  afterEach(() => {
    vi.unstubAllEnvs();
    git.mockReset();
  });

  it('holds the commit git names in the project root, and nothing else', async () => {
    vi.stubEnv('GITHUB_SHA', 'f'.repeat(40));
    git.mockReturnValue(`${COMMIT}\n`);
    expect(await buildVersion()).toEqual({ version: `{"commit":"${COMMIT}"}`, warnings: [] });
    expect(git).toHaveBeenCalledExactlyOnceWith('git', ['rev-parse', 'HEAD'], expect.objectContaining({ cwd: expect.stringMatching(/[\\/]tests$/) }));
  });

  it('says "unknown" and warns, without failing the build, when git cannot tell', async () => {
    git.mockImplementation(() => { throw new Error('fatal: not a git repository'); });
    const { version, warnings } = await buildVersion();
    expect(version).toBe('{"commit":"unknown"}');
    expect(warnings).toHaveLength(1);
    expect(warnings[0]).toContain('not a git repository');
  });

  it('is not made when vitest loads the config', async () => {
    vi.stubEnv('VITEST', 'true');
    expect((await buildVersion()).version).toBeUndefined();
    expect(git).not.toHaveBeenCalled();
  });
});
