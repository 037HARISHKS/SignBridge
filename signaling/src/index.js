// Entry point: loads the repository .env (shared JWT_SECRET with the backend) and starts the server.
import { existsSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createSignalingServer } from './server.js';

const here = dirname(fileURLToPath(import.meta.url));
for (const file of [resolve(here, '../../.env'), resolve(here, '../.env')]) {
  if (existsSync(file) && typeof process.loadEnvFile === 'function') {
    try {
      process.loadEnvFile(file);
    } catch (err) {
      console.warn(`[signal] could not load ${file}: ${err.message}`);
    }
  }
}

const port = Number(process.env.SIGNALING_PORT || 4000);
const host = process.env.SIGNALING_HOST || '127.0.0.1';
const corsOrigins = (process.env.CORS_ORIGINS || 'http://localhost:5173,http://127.0.0.1:5173')
  .split(',')
  .map((s) => s.trim())
  .filter(Boolean);

if (!process.env.JWT_SECRET) {
  console.error('[signal] JWT_SECRET is not set. Run scripts/setup.sh (scripts\\setup.cmd on Windows) to create .env (shared with the backend).');
  process.exit(1);
}

const { httpServer, io } = createSignalingServer({
  jwtSecret: process.env.JWT_SECRET,
  corsOrigins,
  maxParticipants: Number(process.env.MAX_ROOM_PARTICIPANTS || 2),
});

httpServer.listen(port, host, () => {
  console.info(`[signal] listening on http://${host}:${port} (CORS: ${corsOrigins.join(', ')})`);
});

function shutdown() {
  io.close();
  httpServer.close(() => process.exit(0));
  setTimeout(() => process.exit(0), 2000).unref();
}
process.on('SIGINT', shutdown);
process.on('SIGTERM', shutdown);
