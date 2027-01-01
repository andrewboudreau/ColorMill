import { execFileSync } from 'node:child_process';

/**
 * Writes version.json, {"commit":"<full hash>"}, beside the built pages, so a
 * deploy check can tell that a new version is really live.
 *
 * The commit is asked of git and not read from GITHUB_SHA: the Pages workflow
 * always builds main, whichever branch started the run. Where git cannot tell
 * (a source archive, say) the commit is "unknown" and the build warns.
 *
 * @returns {import('vite').Plugin}
 */
export function versionPlugin() {
  let root = '';
  let isBuild = false;
  return {
    name: 'colormill-version',
    configResolved(config) {
      root = config.root;
      // vitest also loads the config; only a real `vite build` gets the file
      isBuild = config.command === 'build' && !process.env.VITEST;
    },
    generateBundle() {
      if (!isBuild) return;
      let commit = 'unknown';
      try {
        commit = execFileSync('git', ['rev-parse', 'HEAD'], { cwd: root, encoding: 'utf8', stdio: 'pipe' }).trim();
      } catch (e) {
        this.warn(`version.json says "unknown", git gave no commit: ${e.message.trim()}`);
      }
      this.emitFile({ type: 'asset', fileName: 'version.json', source: JSON.stringify({ commit }) });
    }
  };
}
