import fs from 'fs';
import path from 'path';
import crypto from 'crypto';
import http from 'http';
import { spawn } from 'child_process';

const DEFAULT_KIMODO_URL = 'http://127.0.0.1:8788';
const DEFAULT_PYTHON_FALLBACK = '/Users/cheolhwi/.omlx/bin/omlx-cluster-python';
const INSTALL_COMMAND = 'bash scripts/install_kimodo_m5.sh';
const START_COMMAND = 'npm run kimodo:server';
const HEALTH_TIMEOUT_MS = 1500;
const GENERATE_TIMEOUT_MS = 120_000;
const VALID_SKELETONS = new Set(['somaskel30', 'somaskel77']);
const SAFE_ID_RE = /^[a-zA-Z0-9_-]+$/;

function cleanMotionTitle(rawName, fallbackPrompt) {
  const base = (typeof rawName === 'string' && rawName.trim()) || (typeof fallbackPrompt === 'string' && fallbackPrompt.trim()) || 'Kimodo Motion';
  const stripped = base.replace(/^Kimodo:\s*/i, '').trim();
  return (stripped || base).slice(0, 60);
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function isExecutable(filePath) {
  try {
    fs.accessSync(filePath, fs.constants.X_OK);
    return true;
  } catch {
    return false;
  }
}

function resolvePort(urlString) {
  try {
    const parsed = new URL(urlString);
    if (parsed.port) return parsed.port;
    return parsed.protocol === 'https:' ? '443' : '80';
  } catch {
    return '8788';
  }
}

export function validateGenerateRequest(body) {
  if (!body || typeof body !== 'object' || Array.isArray(body)) {
    return { ok: false, error: 'Request body must be a JSON object' };
  }

  if (typeof body.prompt !== 'string') {
    return { ok: false, error: 'prompt must be a non-empty string' };
  }
  const prompt = body.prompt.trim();
  if (!prompt) {
    return { ok: false, error: 'prompt must be a non-empty string' };
  }
  if (prompt.length > 500) {
    return { ok: false, error: 'prompt must be at most 500 characters' };
  }

  let duration = 3.0;
  if (body.duration !== undefined && body.duration !== null) {
    if (typeof body.duration !== 'number' || !Number.isFinite(body.duration)) {
      return { ok: false, error: 'duration must be a finite number' };
    }
    duration = clamp(body.duration, 1.0, 10.0);
  }

  let seed;
  if (body.seed !== undefined && body.seed !== null) {
    if (typeof body.seed !== 'number' || !Number.isInteger(body.seed)) {
      return { ok: false, error: 'seed must be an integer' };
    }
    seed = body.seed;
  }

  let skeleton = 'somaskel30';
  if (body.skeleton !== undefined && body.skeleton !== null) {
    if (typeof body.skeleton !== 'string' || !VALID_SKELETONS.has(body.skeleton)) {
      return { ok: false, error: 'skeleton must be "somaskel30" or "somaskel77"' };
    }
    skeleton = body.skeleton;
  }

  let frontalLock = true;
  if (body.frontalLock !== undefined && body.frontalLock !== null) {
    if (typeof body.frontalLock !== 'boolean') {
      return { ok: false, error: 'frontalLock must be a boolean' };
    }
    frontalLock = body.frontalLock;
  }

  let numSteps = 25;
  if (body.numSteps !== undefined && body.numSteps !== null) {
    if (typeof body.numSteps !== 'number' || !Number.isInteger(body.numSteps)) {
      return { ok: false, error: 'numSteps must be an integer' };
    }
    numSteps = clamp(body.numSteps, 8, 100);
  }

  let name;
  if (body.name !== undefined && body.name !== null) {
    if (typeof body.name !== 'string') {
      return { ok: false, error: 'name must be a string' };
    }
    const trimmedName = body.name.trim();
    if (trimmedName.length > 120) {
      return { ok: false, error: 'name must be at most 120 characters' };
    }
    if (trimmedName) name = trimmedName;
  }

  const value = {
    prompt,
    duration,
    skeleton,
    frontalLock,
    numSteps,
  };
  if (seed !== undefined) value.seed = seed;
  if (name !== undefined) value.name = name;

  return { ok: true, value };
}

function httpJsonRequest({ url, method = 'GET', body = null, timeoutMs = 1500 }) {
  return new Promise((resolve, reject) => {
    let target;
    try {
      target = new URL(url);
    } catch (err) {
      reject(err);
      return;
    }

    const payload = body === null ? null : Buffer.from(JSON.stringify(body), 'utf-8');
    const headers = { Accept: 'application/json' };
    if (payload !== null) {
      headers['Content-Type'] = 'application/json; charset=utf-8';
      headers['Content-Length'] = String(payload.length);
    }

    let settled = false;
    const finish = (err, result) => {
      if (settled) return;
      settled = true;
      if (err) reject(err);
      else resolve(result);
    };

    const req = http.request(
      {
        protocol: target.protocol,
        hostname: target.hostname,
        port: target.port || 80,
        path: `${target.pathname}${target.search}`,
        method,
        headers,
      },
      (res) => {
        const chunks = [];
        res.on('data', (chunk) => chunks.push(chunk));
        res.on('end', () => {
          const raw = Buffer.concat(chunks).toString('utf-8');
          let json = null;
          if (raw) {
            try {
              json = JSON.parse(raw);
            } catch {
              json = null;
            }
          }
          finish(null, { status: res.statusCode || 0, raw, json });
        });
        res.on('error', (err) => finish(err));
      },
    );

    req.setTimeout(timeoutMs, () => {
      const err = new Error(`Kimodo request timed out after ${timeoutMs}ms`);
      err.code = 'ETIMEDOUT';
      req.destroy(err);
    });

    req.on('error', (err) => finish(err));

    if (payload !== null) {
      req.write(payload);
    }
    req.end();
  });
}

function writeJsonAtomic(filePath, data) {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  const serialized = JSON.stringify(data, null, 2);
  const tmpPath = `${filePath}.tmp.${process.pid}.${crypto.randomBytes(3).toString('hex')}`;
  try {
    fs.writeFileSync(tmpPath, serialized, 'utf-8');
    fs.renameSync(tmpPath, filePath);
  } catch (err) {
    try {
      if (fs.existsSync(tmpPath)) fs.unlinkSync(tmpPath);
    } catch {
      // ignore cleanup failure
    }
    throw err;
  }
}

export function createKimodoBridge(optionsOrRoot) {
  const opts =
    typeof optionsOrRoot === 'string'
      ? { rootDir: optionsOrRoot }
      : optionsOrRoot && typeof optionsOrRoot === 'object'
        ? optionsOrRoot
        : {};

  const rootDir = path.resolve(opts.rootDir || process.cwd());
  const kimodoUrl = (opts.kimodoUrl || process.env.KIMODO_URL || DEFAULT_KIMODO_URL).replace(/\/+$/, '');
  const autoStart =
    opts.autoStart !== undefined
      ? Boolean(opts.autoStart)
      : process.env.KIMODO_AUTOSTART === '1';
  const engineModeEnv = opts.engineMode ?? process.env.KIMODO_ENGINE_MODE;
  const motionsDir = path.resolve(opts.motionsDir || path.join(rootDir, '.kimodo', 'motions'));

  let childProc = null;

  function resolveMotionFiles(id) {
    if (typeof id !== 'string' || !SAFE_ID_RE.test(id)) return null;
    const motionPath = path.resolve(motionsDir, `${id}.kimodo.json`);
    const metaPath = path.resolve(motionsDir, `${id}.meta.json`);
    const prefix = motionsDir + path.sep;
    if (!motionPath.startsWith(prefix) || !metaPath.startsWith(prefix)) return null;
    return { motionPath, metaPath };
  }

  function listSavedMotions() {
    if (!fs.existsSync(motionsDir)) return [];
    let entries;
    try {
      entries = fs.readdirSync(motionsDir);
    } catch {
      return [];
    }

    const metas = [];
    for (const entry of entries) {
      if (!entry.endsWith('.meta.json')) continue;
      const id = entry.slice(0, -'.meta.json'.length);
      const files = resolveMotionFiles(id);
      if (!files || !fs.existsSync(files.motionPath)) continue;
      try {
        const meta = JSON.parse(fs.readFileSync(files.metaPath, 'utf-8'));
        if (meta && typeof meta === 'object' && typeof meta.id === 'string') {
          metas.push({
            ...meta,
            name: cleanMotionTitle(meta.name, meta.prompt),
            promoted: Boolean(meta.promoted),
          });
        }
      } catch {
        // ignore malformed metadata entry
      }
    }

    metas.sort((a, b) => {
      const ta = Date.parse(a.createdAt || '') || 0;
      const tb = Date.parse(b.createdAt || '') || 0;
      if (tb !== ta) return tb - ta;
      return String(b.id).localeCompare(String(a.id));
    });
    return metas;
  }

  function readSavedMotion(id) {
    const files = resolveMotionFiles(id);
    if (!files) return null;
    try {
      if (!fs.existsSync(files.motionPath) || !fs.statSync(files.motionPath).isFile()) {
        return null;
      }
      return fs.readFileSync(files.motionPath, 'utf-8');
    } catch {
      return null;
    }
  }

  function deleteSavedMotion(id) {
    const files = resolveMotionFiles(id);
    if (!files) return false;
    const motionExists = fs.existsSync(files.motionPath);
    const metaExists = fs.existsSync(files.metaPath);
    if (!motionExists && !metaExists) return false;

    if (motionExists) fs.rmSync(files.motionPath, { force: true });
    if (metaExists) fs.rmSync(files.metaPath, { force: true });
    return true;
  }

  function saveMotion(id, motion, meta) {
    const files = resolveMotionFiles(id);
    if (!files) throw new Error(`Invalid motion id: ${id}`);
    fs.mkdirSync(motionsDir, { recursive: true });
    writeJsonAtomic(files.motionPath, motion);
    writeJsonAtomic(files.metaPath, meta);
  }

  function spawnDaemon() {
    if (childProc && childProc.exitCode === null && !childProc.killed) {
      return childProc;
    }

    const scriptPath = path.join(rootDir, 'scripts', 'kimodo_server.py');
    if (!fs.existsSync(scriptPath)) {
      return null;
    }

    const venvPython = path.join(rootDir, '.kimodo', 'venv', 'bin', 'python');
    const pythonBin = isExecutable(venvPython) ? venvPython : DEFAULT_PYTHON_FALLBACK;
    const port = resolvePort(kimodoUrl);
    const args = [scriptPath, '--port', port, '--parent-pid', String(process.pid)];
    const env = { ...process.env };
    if (engineModeEnv) {
      env.KIMODO_ENGINE_MODE = String(engineModeEnv);
    }

    const proc = spawn(pythonBin, args, {
      cwd: rootDir,
      env,
      stdio: ['ignore', 'inherit', 'inherit'],
    });
    childProc = proc;

    proc.on('error', (err) => {
      console.error(`[Kimodo Bridge] Failed to start daemon (${pythonBin}): ${err.message}`);
      if (childProc === proc) childProc = null;
    });
    proc.on('exit', () => {
      if (childProc === proc) childProc = null;
    });

    return proc;
  }

  function stop() {
    const proc = childProc;
    childProc = null;
    if (proc && proc.exitCode === null && !proc.killed) {
      try {
        proc.kill('SIGTERM');
      } catch {
        // ignore if already exited
      }
    }
  }

  function offlineHealth(savedMotionCount) {
    return {
      ok: true,
      state: 'offline',
      ready: false,
      engineMode: 'offline',
      modelId: null,
      skeleton: 'somaskel30',
      installCommand: INSTALL_COMMAND,
      startCommand: START_COMMAND,
      message: `Kimodo MLX daemon offline at ${kimodoUrl}. Start it with "${START_COMMAND}".`,
      device: null,
      cache: null,
      savedMotionCount,
    };
  }

  async function getKimodoHealth() {
    const savedMotionCount = listSavedMotions().length;
    try {
      const resp = await httpJsonRequest({
        url: `${kimodoUrl}/health`,
        method: 'GET',
        timeoutMs: HEALTH_TIMEOUT_MS,
      });
      if (resp.status >= 200 && resp.status < 300 && resp.json && typeof resp.json === 'object') {
        return {
          installCommand: INSTALL_COMMAND,
          startCommand: START_COMMAND,
          ...resp.json,
          savedMotionCount,
        };
      }
      return offlineHealth(savedMotionCount);
    } catch {
      if (autoStart) {
        spawnDaemon();
      }
      return offlineHealth(savedMotionCount);
    }
  }

  if (autoStart) {
    // Probe asynchronously and spawn only if not already listening
    httpJsonRequest({
      url: `${kimodoUrl}/health`,
      method: 'GET',
      timeoutMs: HEALTH_TIMEOUT_MS,
    }).catch(() => {
      spawnDaemon();
    });
  }

  async function handleKimodoRoute(req, res, url, { sendJson, readBody }) {
    if (!url.pathname.startsWith('/api/kimodo')) {
      return false;
    }

    if (req.method === 'GET' && url.pathname === '/api/kimodo/health') {
      const health = await getKimodoHealth();
      sendJson(res, 200, health);
      return true;
    }

    if (req.method === 'GET' && url.pathname === '/api/kimodo/motions') {
      sendJson(res, 200, { motions: listSavedMotions() });
      return true;
    }

    const motionIdMatch = url.pathname.match(/^\/api\/kimodo\/motions\/([^/]+)$/);
    if (motionIdMatch && (req.method === 'GET' || req.method === 'HEAD')) {
      let id;
      try {
        id = decodeURIComponent(motionIdMatch[1]);
      } catch {
        sendJson(res, 400, { error: 'Invalid motion id' });
        return true;
      }
      if (!SAFE_ID_RE.test(id)) {
        sendJson(res, 400, { error: 'Invalid motion id' });
        return true;
      }
      const raw = readSavedMotion(id);
      if (raw === null) {
        sendJson(res, 404, { error: 'Motion not found' });
        return true;
      }
      res.writeHead(200, {
        'Content-Type': 'application/json; charset=utf-8',
        'Cache-Control': 'no-cache',
        'Access-Control-Allow-Origin': '*',
      });
      res.end(req.method === 'HEAD' ? undefined : raw);
      return true;
    }

    if (motionIdMatch && req.method === 'PATCH') {
      let id;
      try {
        id = decodeURIComponent(motionIdMatch[1]);
      } catch {
        sendJson(res, 400, { error: 'Invalid motion id' });
        return true;
      }
      const files = resolveMotionFiles(id);
      if (!files || !fs.existsSync(files.metaPath) || !fs.existsSync(files.motionPath)) {
        sendJson(res, 404, { error: 'Motion not found' });
        return true;
      }
      let body;
      try {
        const raw = await readBody(req);
        body = JSON.parse(raw);
      } catch (err) {
        sendJson(res, 400, {
          error: `Invalid JSON body: ${err instanceof Error ? err.message : String(err)}`,
        });
        return true;
      }
      if (!body || typeof body !== 'object' || Array.isArray(body)) {
        sendJson(res, 400, { error: 'Request body must be a JSON object' });
        return true;
      }
      try {
        const currentMeta = JSON.parse(fs.readFileSync(files.metaPath, 'utf-8'));
        const nextMeta = {
          ...currentMeta,
          name:
            typeof body.name === 'string' && body.name.trim()
              ? cleanMotionTitle(body.name, currentMeta.prompt)
              : cleanMotionTitle(currentMeta.name, currentMeta.prompt),
          promoted:
            typeof body.promoted === 'boolean' ? body.promoted : Boolean(currentMeta.promoted),
        };
        writeJsonAtomic(files.metaPath, nextMeta);
        sendJson(res, 200, {
          ok: true,
          motion: nextMeta,
        });
      } catch (err) {
        sendJson(res, 500, {
          error: `Failed to update motion metadata: ${err instanceof Error ? err.message : String(err)}`,
        });
      }
      return true;
    }

    if (motionIdMatch && req.method === 'DELETE') {
      let id;
      try {
        id = decodeURIComponent(motionIdMatch[1]);
      } catch {
        sendJson(res, 400, { error: 'Invalid motion id' });
        return true;
      }
      if (!SAFE_ID_RE.test(id)) {
        sendJson(res, 400, { error: 'Invalid motion id' });
        return true;
      }
      const deleted = deleteSavedMotion(id);
      if (!deleted) {
        sendJson(res, 404, { error: 'Motion not found' });
        return true;
      }
      sendJson(res, 200, {
        ok: true,
        id,
        motions: listSavedMotions(),
      });
      return true;
    }

    if (req.method === 'POST' && url.pathname === '/api/kimodo/generate') {
      let body;
      try {
        const raw = await readBody(req);
        body = JSON.parse(raw);
      } catch (err) {
        sendJson(res, 400, {
          error: `Invalid JSON body: ${err instanceof Error ? err.message : String(err)}`,
        });
        return true;
      }

      const validated = validateGenerateRequest(body);
      if (!validated.ok) {
        sendJson(res, 400, { error: validated.error });
        return true;
      }

      let upstream;
      try {
        upstream = await httpJsonRequest({
          url: `${kimodoUrl}/generate`,
          method: 'POST',
          body: validated.value,
          timeoutMs: GENERATE_TIMEOUT_MS,
        });
      } catch (err) {
        if (err && err.code === 'ETIMEDOUT') {
          sendJson(res, 504, { error: 'Kimodo generation timed out after 120s' });
          return true;
        }
        if (autoStart) {
          spawnDaemon();
        }
        sendJson(res, 503, {
          error: `Kimodo MLX daemon offline at ${kimodoUrl}. Start it with "${START_COMMAND}".`,
          startCommand: START_COMMAND,
          installCommand: INSTALL_COMMAND,
        });
        return true;
      }

      if (upstream.status < 200 || upstream.status >= 300 || !upstream.json || typeof upstream.json !== 'object') {
        const status = upstream.status >= 400 && upstream.status < 600 ? upstream.status : 502;
        const message =
          (upstream.json && (upstream.json.error || upstream.json.detail || upstream.json.message)) ||
          `Kimodo daemon returned HTTP ${upstream.status}`;
        sendJson(res, status, { error: String(message) });
        return true;
      }

      const payload = upstream.json;
      const rawMotion = payload.motion;
      if (
        !rawMotion ||
        typeof rawMotion !== 'object' ||
        !Array.isArray(rawMotion.posed_joints) ||
        !Array.isArray(rawMotion.global_rot_mats)
      ) {
        sendJson(res, 502, { error: 'Kimodo daemon returned an invalid motion payload' });
        return true;
      }

      const id = `motion_${Date.now()}_${crypto.randomBytes(3).toString('hex')}`;
      const engineMode =
        rawMotion.engineMode === 'benchmark-mlx' || payload.engineMode === 'benchmark-mlx'
          ? 'benchmark-mlx'
          : 'mlx';
      const fps = Number.isFinite(rawMotion.fps) && rawMotion.fps > 0 ? rawMotion.fps : 30;
      const frames = rawMotion.posed_joints.length;
      const joints = Array.isArray(rawMotion.posed_joints[0]) ? rawMotion.posed_joints[0].length : 0;
      const skeleton = VALID_SKELETONS.has(rawMotion.skeleton)
        ? rawMotion.skeleton
        : validated.value.skeleton;
      const motionName = cleanMotionTitle(
        validated.value.name || (typeof rawMotion.name === 'string' ? rawMotion.name : ''),
        validated.value.prompt,
      );

      const motion = {
        ...rawMotion,
        name: motionName,
        skeleton,
        fps,
        prompt: validated.value.prompt,
        ...(validated.value.seed !== undefined ? { seed: validated.value.seed } : {}),
        engineMode,
      };

      const saved = {
        id,
        name: motionName,
        prompt: validated.value.prompt,
        skeleton,
        fps,
        duration: frames > 0 ? Number((frames / fps).toFixed(3)) : validated.value.duration,
        frames,
        createdAt: new Date().toISOString(),
        engineMode,
        fileUrl: `/api/kimodo/motions/${encodeURIComponent(id)}`,
        promoted: false,
      };

      try {
        saveMotion(id, motion, saved);
      } catch (err) {
        sendJson(res, 500, {
          error: `Failed to persist generated motion: ${err instanceof Error ? err.message : String(err)}`,
        });
        return true;
      }

      const metrics =
        payload.metrics && typeof payload.metrics === 'object'
          ? payload.metrics
          : {
              encodeMs: 0,
              denoiseMs: 0,
              totalMs: 0,
              cacheTier: 'miss',
              frames,
              joints,
              activeMemoryGb: 0,
              wiredLimitGb: 0,
              activationDtype: 'bfloat16',
            };

      sendJson(res, 200, {
        ok: true,
        saved,
        motion,
        metrics,
      });
      return true;
    }

    return false;
  }

  return {
    kimodoUrl,
    motionsDir,
    getKimodoHealth,
    listSavedMotions,
    readSavedMotion,
    deleteSavedMotion,
    saveMotion,
    validateGenerateRequest,
    handleRoute: handleKimodoRoute,
    handleKimodoRoute,
    stop,
  };
}
