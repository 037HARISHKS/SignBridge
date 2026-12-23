// Copies runtime WASM files out of node_modules and downloads the MediaPipe
// landmark models, so the app works offline and never needs a CDN at runtime.
//
//   node scripts/fetch-assets.mjs              copy wasm + download models
//   node scripts/fetch-assets.mjs --copy-only  copy wasm only (runs on npm install)
import { copyFileSync, createWriteStream, existsSync, mkdirSync, readdirSync, renameSync, statSync, unlinkSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const pub = join(root, 'public');
const copyOnly = process.argv.includes('--copy-only');

function copyDir(src, dest, filter = () => true) {
  if (!existsSync(src)) {
    console.warn(`[assets] skip: ${src} not found (run npm install)`);
    return 0;
  }
  mkdirSync(dest, { recursive: true });
  let n = 0;
  for (const f of readdirSync(src)) {
    if (!filter(f)) continue;
    copyFileSync(join(src, f), join(dest, f));
    n++;
  }
  return n;
}

const mp = copyDir(join(root, 'node_modules/@mediapipe/tasks-vision/wasm'), join(pub, 'vendor/mediapipe/wasm'),
  (f) => f.startsWith('vision_wasm_internal'));
const ort = copyDir(join(root, 'node_modules/onnxruntime-web/dist'), join(pub, 'vendor/ort'),
  (f) => /^ort-wasm-simd-threaded\.(wasm|mjs)$/.test(f));
console.log(`[assets] copied ${mp} MediaPipe and ${ort} ONNX Runtime wasm files into public/vendor`);

const MODELS = [
  ['hand_landmarker.task', 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'],
  ['pose_landmarker_lite.task', 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task'],
];

if (!copyOnly) {
  const dir = join(pub, 'models/mediapipe');
  mkdirSync(dir, { recursive: true });
  for (const [name, url] of MODELS) {
    const dest = join(dir, name);
    if (existsSync(dest) && statSync(dest).size > 100_000) {
      console.log(`[assets] ${name} already present`);
      continue;
    }
    process.stdout.write(`[assets] downloading ${name} ... `);
    const res = await fetch(url);
    if (!res.ok || !res.body) throw new Error(`download failed: ${res.status} ${url}`);
    const tmp = `${dest}.part`;
    try {
      await pipeline(Readable.fromWeb(res.body), createWriteStream(tmp));
      renameSync(tmp, dest);
    } catch (err) {
      if (existsSync(tmp)) unlinkSync(tmp);
      throw err;
    }
    console.log(`${(statSync(dest).size / 1e6).toFixed(1)} MB`);
  }
}
