import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { build } from 'esbuild';

await build({
  entryPoints: ['src/index.mjs'],
  outfile: 'dist/index.js',
  bundle: true,
  platform: 'node',
  format: 'esm',
  target: 'node24',
  packages: 'external',
});

const buildArgs = process.env.OPENCLAW_PROFILE
  ? ['--profile', process.env.OPENCLAW_PROFILE, 'plugins', 'build', '--root', process.cwd()]
  : ['plugins', 'build', '--root', process.cwd()];

execFileSync('openclaw', buildArgs, {
  stdio: 'inherit',
});

// Prune stale hashed control-ui bundles so only the current manifest hash remains.
const manifest = JSON.parse(fs.readFileSync('openclaw.plugin.json', 'utf8'));
const currentHash = manifest?.controlUi?.entry?.match(/^dist\/control-ui\/([^/]+)\//)?.[1];
const controlUiDir = path.join('dist', 'control-ui');
if (currentHash && fs.existsSync(controlUiDir)) {
  for (const entry of fs.readdirSync(controlUiDir)) {
    if (entry !== currentHash) {
      fs.rmSync(path.join(controlUiDir, entry), { recursive: true, force: true });
    }
  }
}
