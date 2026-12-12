#!/usr/bin/env node
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, '..');

const BRIDGE_PORT = 18787;
const KIMODO_PORT = 18788;
const WATCHDOG_PORT = 18789;
const BRIDGE_URL = `http://127.0.0.1:${BRIDGE_PORT}`;
const KIMODO_URL = `http://127.0.0.1:${KIMODO_PORT}`;
const WATCHDOG_URL = `http://127.0.0.1:${WATCHDOG_PORT}`;

const DEFAULT_PYTHON_FALLBACK = '/Users/cheolhwi/.omlx/bin/omlx-cluster-python';
const TEST_PROMPT = 'standing and waving right hand happily';
const TEST_DURATION = 3.0;
const TEST_NUM_STEPS = 24;

function isExecutable(filePath) {
  try {
    fs.accessSync(filePath, fs.constants.X_OK);
    return true;
  } catch {
    return false;
  }
}

function resolvePythonBin() {
  const venvPy = path.join(ROOT, '.kimodo', 'venv', 'bin', 'python');
  if (isExecutable(venvPy)) return venvPy;
  if (isExecutable(DEFAULT_PYTHON_FALLBACK)) return DEFAULT_PYTHON_FALLBACK;
  throw new Error(`No suitable Python runtime found (checked ${venvPy} and ${DEFAULT_PYTHON_FALLBACK})`);
}

function computeEmbeddingCacheKey(prompt, modelTag = 'benchmark-mlx-v1', activationDtype = 'bfloat16') {
  const normalized = prompt.trim().toLowerCase().split(/\s+/).join(' ');
  return crypto.createHash('sha256').update(`${modelTag}|${activationDtype}|${normalized}`, 'utf-8').digest('hex');
}

function removePromptCacheFiles(cacheDir, key) {
  for (const ext of ['.safetensors', '.npz']) {
    const p = path.join(cacheDir, `${key}${ext}`);
    if (fs.existsSync(p)) {
      fs.rmSync(p, { force: true });
    }
  }
}

function findPromptCacheFile(cacheDir, key) {
  for (const ext of ['.safetensors', '.npz']) {
    const p = path.join(cacheDir, `${key}${ext}`);
    if (fs.existsSync(p)) return p;
  }
  return null;
}

function httpJson({ url, method = 'GET', body = null, timeoutMs = 30_000 }) {
  return new Promise((resolve, reject) => {
    const target = new URL(url);
    const payload = body === null ? null : Buffer.from(JSON.stringify(body), 'utf-8');
    const headers = { Accept: 'application/json' };
    if (payload !== null) {
      headers['Content-Type'] = 'application/json; charset=utf-8';
      headers['Content-Length'] = String(payload.length);
    }

    const req = http.request(
      {
        protocol: target.protocol,
        hostname: target.hostname,
        port: target.port,
        path: `${target.pathname}${target.search}`,
        method,
        headers,
      },
      (res) => {
        const chunks = [];
        res.on('data', (c) => chunks.push(c));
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
          resolve({ status: res.statusCode || 0, raw, json });
        });
        res.on('error', reject);
      },
    );

    req.setTimeout(timeoutMs, () => {
      req.destroy(new Error(`HTTP ${method} ${url} timed out after ${timeoutMs}ms`));
    });
    req.on('error', reject);
    if (payload !== null) req.write(payload);
    req.end();
  });
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

async function waitFor(label, checkFn, timeoutMs = 15_000, intervalMs = 150) {
  const deadline = Date.now() + timeoutMs;
  let lastErr = null;
  while (Date.now() < deadline) {
    try {
      const val = await checkFn();
      if (val) return val;
    } catch (err) {
      lastErr = err;
    }
    await sleep(intervalMs);
  }
  const suffix = lastErr ? ` (last error: ${lastErr.message})` : '';
  throw new Error(`Timed out waiting for ${label} after ${timeoutMs}ms${suffix}`);
}

function spawnLogged(cmd, args, opts = {}) {
  const stderrBuf = [];
  const stdoutBuf = [];
  const proc = spawn(cmd, args, {
    cwd: ROOT,
    stdio: ['ignore', 'pipe', 'pipe'],
    ...opts,
  });
  proc.stdout.on('data', (chunk) => {
    stdoutBuf.push(chunk.toString('utf-8'));
    if (stdoutBuf.length > 40) stdoutBuf.shift();
  });
  proc.stderr.on('data', (chunk) => {
    stderrBuf.push(chunk.toString('utf-8'));
    if (stderrBuf.length > 40) stderrBuf.shift();
  });
  return {
    proc,
    getLogs() {
      return `STDOUT:\n${stdoutBuf.join('')}\nSTDERR:\n${stderrBuf.join('')}`;
    },
  };
}

async function stopProcessCleanly(handle, label, timeoutMs = 6000) {
  if (!handle || !handle.proc) return { exited: true, code: 0, signal: null };
  const { proc } = handle;
  if (proc.exitCode !== null || proc.signalCode !== null) {
    return { exited: true, code: proc.exitCode, signal: proc.signalCode };
  }

  return new Promise((resolve) => {
    let done = false;
    const finish = (code, signal) => {
      if (done) return;
      done = true;
      clearTimeout(killTimer);
      resolve({ exited: true, code, signal });
    };

    proc.once('exit', (code, signal) => finish(code, signal));
    try {
      proc.kill('SIGTERM');
    } catch {
      finish(proc.exitCode, proc.signalCode);
      return;
    }

    const killTimer = setTimeout(() => {
      if (!done) {
        try {
          proc.kill('SIGKILL');
        } catch {
          // ignore
        }
        finish(-1, 'SIGKILL_TIMEOUT');
        console.error(`[WARN] ${label} did not exit within ${timeoutMs}ms after SIGTERM; sent SIGKILL`);
      }
    }, timeoutMs);
  });
}

function validateMotionGeometry(motion, expectedJoints = 30) {
  assert.ok(Array.isArray(motion.posed_joints) && motion.posed_joints.length > 0, 'posed_joints must be non-empty');
  assert.ok(Array.isArray(motion.global_rot_mats), 'global_rot_mats must be an array');
  const T = motion.posed_joints.length;
  assert.equal(motion.global_rot_mats.length, T, `global_rot_mats length (${motion.global_rot_mats.length}) !== T (${T})`);

  let nanCount = 0;
  let maxOrthoErr = 0;
  let maxDetErr = 0;

  for (let f = 0; f < T; f++) {
    const joints = motion.posed_joints[f];
    const rots = motion.global_rot_mats[f];
    assert.ok(Array.isArray(joints) && joints.length === expectedJoints, `frame ${f} posed_joints len !== ${expectedJoints}`);
    assert.ok(Array.isArray(rots) && rots.length === expectedJoints, `frame ${f} global_rot_mats len !== ${expectedJoints}`);

    for (let j = 0; j < expectedJoints; j++) {
      const p = joints[j];
      assert.ok(Array.isArray(p) && p.length === 3, `frame ${f} joint ${j} position must be [x,y,z]`);
      for (let k = 0; k < 3; k++) {
        if (typeof p[k] !== 'number' || !Number.isFinite(p[k])) nanCount++;
      }

      const r = rots[j];
      assert.ok(Array.isArray(r) && r.length === 3, `frame ${f} joint ${j} rot must be 3x3`);
      for (let row = 0; row < 3; row++) {
        assert.ok(Array.isArray(r[row]) && r[row].length === 3, `frame ${f} joint ${j} rot row ${row} must have len 3`);
        for (let col = 0; col < 3; col++) {
          if (typeof r[row][col] !== 'number' || !Number.isFinite(r[row][col])) nanCount++;
        }
      }

      // Check R^T * R == I and det(R) == +1 on sampled frames for speed + full NaN scan above
      if (f === 0 || f === Math.floor(T / 2) || f === T - 1) {
        for (let a = 0; a < 3; a++) {
          for (let b = 0; b < 3; b++) {
            const dot = r[0][a] * r[0][b] + r[1][a] * r[1][b] + r[2][a] * r[2][b];
            const err = Math.abs(dot - (a === b ? 1 : 0));
            if (err > maxOrthoErr) maxOrthoErr = err;
          }
        }
        const det =
          r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1]) -
          r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0]) +
          r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
        const detErr = Math.abs(det - 1);
        if (detErr > maxDetErr) maxDetErr = detErr;
      }
    }
  }

  assert.equal(nanCount, 0, `Detected ${nanCount} NaN/non-finite numbers in motion tensors`);
  assert.ok(maxOrthoErr < 1e-3, `Rotation matrix ortho error too large: ${maxOrthoErr}`);
  assert.ok(maxDetErr < 1e-3, `Rotation matrix det error too large: ${maxDetErr}`);
  return { frames: T, joints: expectedJoints, nanCount, maxOrthoErr, maxDetErr };
}

function maxJointPosDiff(motionA, motionB) {
  const frames = Math.min(motionA.posed_joints.length, motionB.posed_joints.length);
  let maxDiff = 0;
  for (let f = 0; f < frames; f++) {
    const ja = motionA.posed_joints[f];
    const jb = motionB.posed_joints[f];
    for (let j = 0; j < Math.min(ja.length, jb.length); j++) {
      for (let k = 0; k < 3; k++) {
        const d = Math.abs(ja[j][k] - jb[j][k]);
        if (d > maxDiff) maxDiff = d;
      }
    }
  }
  return maxDiff;
}

async function verifyRetargetAndRigDeformation(motion) {
  const esbuildPath = path.join(ROOT, 'node_modules', 'esbuild', 'lib', 'main.js');
  const esbuild = await import(pathToFileURL(esbuildPath).href);
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'kimodo-retarget-verify-'));
  const entryPath = path.join(tmpDir, 'retarget_harness.ts');
  const bundlePath = path.join(tmpDir, 'retarget_harness.mjs');

  const harnessSrc = `
import { readFileSync } from 'node:fs';
import { createDefaultParams, type RigManifest } from ${JSON.stringify(path.join(ROOT, 'src/types/live2d.ts'))};
import { Live2DMotionPlayer } from ${JSON.stringify(path.join(ROOT, 'src/engine/motionPlayer.ts'))};
import { evaluateArtMesh, evaluateDeformerStates } from ${JSON.stringify(path.join(ROOT, 'src/engine/deformerEvaluator.ts'))};
import { parseKimodoJson, retargetSkeletonToMotionClip } from ${JSON.stringify(path.join(ROOT, 'src/engine/skeletonRetargeter.ts'))};

export function runRetargetCheck(motionPayload: unknown, rigJsonPath: string) {
  const manifest = JSON.parse(readFileSync(rigJsonPath, 'utf-8')) as RigManifest;
  const tree = manifest.deformerTree;
  if (!tree) throw new Error('rig.json missing deformerTree');

  const seq = parseKimodoJson(motionPayload, 'Kimodo M5 Verification');
  const clip = retargetSkeletonToMotionClip(seq, manifest);

  const partMeshes = manifest.parts.map((part) => {
    const cols = Math.max(2, part.meshCols);
    const rows = Math.max(2, part.meshRows);
    const vertCount = (cols + 1) * (rows + 1);
    const basePositions = new Float32Array(vertCount * 2);
    const uvs = new Float32Array(vertCount * 2);
    let ptr = 0;
    for (let r = 0; r <= rows; r++) {
      const v = r / rows;
      const y = part.bounds.y + v * part.bounds.h;
      for (let c = 0; c <= cols; c++) {
        const u = c / cols;
        const x = part.bounds.x + u * part.bounds.w;
        basePositions[ptr] = x;
        basePositions[ptr + 1] = y;
        uvs[ptr] = u;
        uvs[ptr + 1] = v;
        ptr += 2;
      }
    }
    const meshNode = tree.artMeshes.find((m) => m.partId === part.id);
    if (!meshNode) throw new Error(\`Missing artMesh for part \${part.id}\`);
    return {
      part,
      meshNode,
      basePositions,
      uvs,
      outPositions: new Float32Array(vertCount * 2),
    };
  });

  const canvasSize: readonly [number, number] = [manifest.canvasWidth, manifest.canvasHeight];
  const player = new Live2DMotionPlayer();
  player.registerClip(clip);
  player.play(clip.id, { loop: false });

  const base = createDefaultParams();
  const dt = 1 / 30;
  let evaluatedFrames = 0;
  let totalVerticesChecked = 0;
  let nanCount = 0;
  let peakTorsoDeltaPx = 0;
  let minArmRUpperDeg = Infinity;
  let maxArmRUpperDeg = -Infinity;
  let minArmRForearmDeg = Infinity;
  let maxArmRForearmDeg = -Infinity;

  const maxSteps = Math.ceil(clip.duration * 30) + 5;
  for (let step = 0; step < maxSteps; step++) {
    const res = player.apply(dt, base);
    if (!res.active) break;
    evaluatedFrames++;

    const uR = res.boneOverrides?.D_armR_upper?.angleDeg;
    const fR = res.boneOverrides?.D_armR_forearm?.angleDeg;
    if (typeof uR === 'number') {
      if (uR < minArmRUpperDeg) minArmRUpperDeg = uR;
      if (uR > maxArmRUpperDeg) maxArmRUpperDeg = uR;
    }
    if (typeof fR === 'number') {
      if (fR < minArmRForearmDeg) minArmRForearmDeg = fR;
      if (fR > maxArmRForearmDeg) maxArmRForearmDeg = fR;
    }

    const evalTree = evaluateDeformerStates(tree, res.params, res.boneOverrides);
    for (const pm of partMeshes) {
      const meshRes = evaluateArtMesh(
        pm.meshNode,
        pm.part,
        pm.basePositions,
        pm.uvs,
        pm.outPositions,
        evalTree.states,
        evalTree.nodeMap,
        res.params,
        [0, 0],
        canvasSize
      );
      if (!Number.isFinite(meshRes.opacity) || !Number.isFinite(meshRes.drawOrder)) {
        nanCount++;
      }
      const isSkinnedTorso = Boolean(pm.meshNode.skinning && pm.meshNode.skinning.boneIds.length >= 3);
      for (let i = 0; i < pm.outPositions.length; i += 2) {
        const x = pm.outPositions[i];
        const y = pm.outPositions[i + 1];
        totalVerticesChecked++;
        if (!Number.isFinite(x) || !Number.isFinite(y)) {
          nanCount++;
        } else if (isSkinnedTorso) {
          const d = Math.hypot(x - pm.basePositions[i], y - pm.basePositions[i + 1]);
          if (d > peakTorsoDeltaPx) peakTorsoDeltaPx = d;
        }
      }
    }
  }

  return {
    sourceFormat: clip.sourceFormat,
    duration: clip.duration,
    paramTrackCount: clip.tracks.length,
    boneOverrideTrackCount: clip.boneOverrideTracks?.length ?? 0,
    boneOverrideIds: Array.from(new Set((clip.boneOverrideTracks ?? []).map((t) => t.deformerId))),
    evaluatedFrames,
    totalVerticesChecked,
    nanCount,
    peakTorsoDeltaPx,
    armRUpperSpanDeg: Number.isFinite(maxArmRUpperDeg - minArmRUpperDeg) ? maxArmRUpperDeg - minArmRUpperDeg : 0,
    armRForearmSpanDeg: Number.isFinite(maxArmRForearmDeg - minArmRForearmDeg) ? maxArmRForearmDeg - minArmRForearmDeg : 0,
  };
}
`;

  try {
    fs.writeFileSync(entryPath, harnessSrc, 'utf-8');
    await esbuild.build({
      entryPoints: [entryPath],
      outfile: bundlePath,
      bundle: true,
      platform: 'node',
      format: 'esm',
    });
    const mod = await import(`${pathToFileURL(bundlePath).href}?t=${Date.now()}`);
    const rigPath = path.join(ROOT, 'public', 'model', 'rig.json');
    return mod.runRetargetCheck(motion, rigPath);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

async function verifyParentPidWatchdog(pythonBin) {
  const dummyParent = spawnLogged(process.execPath, ['-e', 'setTimeout(() => {}, 60000)']);
  let watchdogDaemon = null;
  try {
    const parentPid = dummyParent.proc.pid;
    assert.ok(parentPid && parentPid > 0, 'Dummy parent process must have a valid PID');

    watchdogDaemon = spawnLogged(pythonBin, [
      path.join(ROOT, 'scripts', 'kimodo_server.py'),
      '--port',
      String(WATCHDOG_PORT),
      '--engine-mode',
      'benchmark-mlx',
      '--parent-pid',
      String(parentPid),
    ]);

    await waitFor('watchdog daemon /health', async () => {
      if (watchdogDaemon.proc.exitCode !== null) {
        throw new Error(`Watchdog daemon exited early (${watchdogDaemon.proc.exitCode})\n${watchdogDaemon.getLogs()}`);
      }
      const r = await httpJson({ url: `${WATCHDOG_URL}/health`, timeoutMs: 1500 });
      return r.status === 200 && r.json?.ready === true ? r.json : null;
    });

    const tKill = performance.now();
    dummyParent.proc.kill('SIGKILL');
    await new Promise((resolve) => {
      if (dummyParent.proc.exitCode !== null || dummyParent.proc.signalCode !== null) resolve();
      else dummyParent.proc.once('exit', () => resolve());
    });

    const exitResult = await new Promise((resolve, reject) => {
      if (watchdogDaemon.proc.exitCode !== null || watchdogDaemon.proc.signalCode !== null) {
        resolve({ code: watchdogDaemon.proc.exitCode, signal: watchdogDaemon.proc.signalCode });
        return;
      }
      const timer = setTimeout(() => {
        reject(new Error(`Parent-PID watchdog did not exit within 6000ms\n${watchdogDaemon.getLogs()}`));
      }, 6000);
      watchdogDaemon.proc.once('exit', (code, signal) => {
        clearTimeout(timer);
        resolve({ code, signal });
      });
    });

    const watchdogExitMs = Number((performance.now() - tKill).toFixed(1));
    assert.equal(exitResult.code, 0, `Expected watchdog exit code 0, got code=${exitResult.code} signal=${exitResult.signal}`);
    return { watchdogExitMs, exitCode: exitResult.code };
  } finally {
    await stopProcessCleanly(dummyParent, 'dummy-parent', 2000);
    await stopProcessCleanly(watchdogDaemon, 'watchdog-daemon', 3000);
  }
}

async function main() {
  const pythonBin = resolvePythonBin();
  const cacheDir = path.join(ROOT, '.kimodo', 'cache', 'embeddings');
  const motionsDir = path.join(ROOT, '.kimodo', 'motions');
  const promptKey = computeEmbeddingCacheKey(TEST_PROMPT, 'benchmark-mlx-v1', 'bfloat16');

  const createdMotionIds = [];
  let kimodoHandle = null;
  let bridgeHandle = null;

  const emergencyCleanup = () => {
    try {
      kimodoHandle?.proc?.kill('SIGTERM');
    } catch {
      // ignore
    }
    try {
      bridgeHandle?.proc?.kill('SIGTERM');
    } catch {
      // ignore
    }
  };
  process.once('SIGINT', () => {
    emergencyCleanup();
    process.exit(130);
  });
  process.once('SIGTERM', () => {
    emergencyCleanup();
    process.exit(143);
  });

  function startKimodoDaemon() {
    return spawnLogged(pythonBin, [
      path.join(ROOT, 'scripts', 'kimodo_server.py'),
      '--port',
      String(KIMODO_PORT),
      '--engine-mode',
      'benchmark-mlx',
      '--parent-pid',
      String(process.pid),
    ]);
  }

  try {
    console.log(`[1/7] Preparing clean cold-cache state for test prompt (python=${pythonBin})`);
    removePromptCacheFiles(cacheDir, promptKey);

    kimodoHandle = startKimodoDaemon();
    bridgeHandle = spawnLogged(process.execPath, [path.join(ROOT, 'server', 'index.mjs')], {
      env: {
        ...process.env,
        PORT: String(BRIDGE_PORT),
        KIMODO_URL,
      },
    });

    console.log('[2/7] Waiting for Node bridge (18787) and Kimodo MLX daemon (18788) /api/kimodo/health');
    const health = await waitFor('integrated /api/kimodo/health ready', async () => {
      if (kimodoHandle.proc.exitCode !== null) {
        throw new Error(`kimodo_server.py exited early (${kimodoHandle.proc.exitCode})\n${kimodoHandle.getLogs()}`);
      }
      if (bridgeHandle.proc.exitCode !== null) {
        throw new Error(`server/index.mjs exited early (${bridgeHandle.proc.exitCode})\n${bridgeHandle.getLogs()}`);
      }
      const r = await httpJson({ url: `${BRIDGE_URL}/api/kimodo/health`, timeoutMs: 2000 });
      if (r.status === 200 && r.json?.ready === true && r.json?.device) {
        return r.json;
      }
      return null;
    });

    assert.equal(health.ok, true, 'health.ok must be true');
    assert.equal(health.ready, true, 'health.ready must be true');
    assert.equal(health.engineMode, 'benchmark-mlx', `Expected engineMode=benchmark-mlx, got ${health.engineMode}`);
    assert.ok(
      typeof health.device?.deviceName === 'string' && health.device.deviceName.includes('M5'),
      `Expected device.deviceName to contain "M5", got ${JSON.stringify(health.device?.deviceName)}`,
    );
    assert.equal(health.device.naxEnabled, true, `Expected device.naxEnabled === true, got ${health.device.naxEnabled}`);
    assert.equal(
      health.device.activationDtype,
      'bfloat16',
      `Expected device.activationDtype === 'bfloat16', got ${health.device.activationDtype}`,
    );
    assert.ok(
      typeof health.device.wiredLimitGb === 'number' && health.device.wiredLimitGb > 0,
      `Expected device.wiredLimitGb > 0, got ${health.device.wiredLimitGb}`,
    );
    console.log(
      `  PASS health: device=${health.device.deviceName} (${health.device.architecture}), mlx=${health.device.mlxVersion}, ` +
        `nax=${health.device.naxEnabled}, dtype=${health.device.activationDtype}, wiredLimitGb=${health.device.wiredLimitGb}`,
    );

    console.log('[3/7] Running POST /api/kimodo/generate Pass 1 (cold miss) and Pass 2 (RAM hit, new seed)');
    const run1Resp = await httpJson({
      url: `${BRIDGE_URL}/api/kimodo/generate`,
      method: 'POST',
      body: {
        prompt: TEST_PROMPT,
        duration: TEST_DURATION,
        seed: 101,
        skeleton: 'somaskel30',
        frontalLock: true,
        numSteps: TEST_NUM_STEPS,
      },
    });
    assert.equal(run1Resp.status, 200, `Run 1 HTTP ${run1Resp.status}: ${run1Resp.raw}`);
    const run1 = run1Resp.json;
    assert.equal(run1.ok, true, 'Run 1 ok must be true');
    assert.equal(run1.metrics.cacheTier, 'miss', `Run 1 expected cacheTier='miss', got '${run1.metrics.cacheTier}'`);
    assert.ok(run1.saved?.id, 'Run 1 must return saved.id');
    createdMotionIds.push(run1.saved.id);

    const geom1 = validateMotionGeometry(run1.motion, 30);
    const savedMotionPath1 = path.join(motionsDir, `${run1.saved.id}.kimodo.json`);
    const savedMetaPath1 = path.join(motionsDir, `${run1.saved.id}.meta.json`);
    assert.ok(fs.existsSync(savedMotionPath1), `Saved motion file missing: ${savedMotionPath1}`);
    assert.ok(fs.existsSync(savedMetaPath1), `Saved meta file missing: ${savedMetaPath1}`);

    const ssdCacheFile = findPromptCacheFile(cacheDir, promptKey);
    assert.ok(ssdCacheFile, `Expected persisted SSD embedding cache file in ${cacheDir} for key ${promptKey}`);

    const run2Resp = await httpJson({
      url: `${BRIDGE_URL}/api/kimodo/generate`,
      method: 'POST',
      body: {
        prompt: TEST_PROMPT,
        duration: TEST_DURATION,
        seed: 202,
        skeleton: 'somaskel30',
        frontalLock: true,
        numSteps: TEST_NUM_STEPS,
      },
    });
    assert.equal(run2Resp.status, 200, `Run 2 HTTP ${run2Resp.status}: ${run2Resp.raw}`);
    const run2 = run2Resp.json;
    assert.equal(run2.ok, true, 'Run 2 ok must be true');
    assert.equal(run2.metrics.cacheTier, 'ram', `Run 2 expected cacheTier='ram', got '${run2.metrics.cacheTier}'`);
    assert.ok(
      run2.metrics.encodeMs <= run1.metrics.encodeMs,
      `Expected RAM encodeMs (${run2.metrics.encodeMs}) <= miss encodeMs (${run1.metrics.encodeMs})`,
    );
    assert.ok(run2.saved?.id, 'Run 2 must return saved.id');
    createdMotionIds.push(run2.saved.id);
    validateMotionGeometry(run2.motion, 30);

    const seedDelta = maxJointPosDiff(run1.motion, run2.motion);
    assert.ok(seedDelta > 1e-4, `Expected distinct motions for different seeds (101 vs 202), maxDiff=${seedDelta}`);

    console.log(
      `  PASS Run 1 (miss): encodeMs=${run1.metrics.encodeMs}, denoiseMs=${run1.metrics.denoiseMs}, totalMs=${run1.metrics.totalMs}, ` +
        `frames=${geom1.frames}, joints=${geom1.joints}, ssdFile=${path.basename(ssdCacheFile)}`,
    );
    console.log(
      `  PASS Run 2 (ram):  encodeMs=${run2.metrics.encodeMs}, denoiseMs=${run2.metrics.denoiseMs}, totalMs=${run2.metrics.totalMs}, ` +
        `seedDelta=${seedDelta.toFixed(5)}m`,
    );

    console.log('[4/7] Restarting ONLY Python Kimodo daemon to verify persistent SSD safetensors cache (Pass 3)');
    const stop1 = await stopProcessCleanly(kimodoHandle, 'kimodo-daemon-1');
    assert.equal(stop1.code, 0, `Expected daemon #1 clean exit code 0, got code=${stop1.code} signal=${stop1.signal}`);
    kimodoHandle = null;

    // Confirm Node bridge gracefully reports offline while Python daemon is down
    const offlineHealth = await httpJson({ url: `${BRIDGE_URL}/api/kimodo/health`, timeoutMs: 3000 });
    assert.equal(offlineHealth.status, 200);
    assert.equal(offlineHealth.json?.state, 'offline', `Expected offline while daemon stopped, got ${offlineHealth.json?.state}`);

    kimodoHandle = startKimodoDaemon();
    await waitFor('restarted Kimodo daemon /api/kimodo/health ready', async () => {
      if (kimodoHandle.proc.exitCode !== null) {
        throw new Error(`Restarted kimodo_server.py exited early (${kimodoHandle.proc.exitCode})\n${kimodoHandle.getLogs()}`);
      }
      const r = await httpJson({ url: `${BRIDGE_URL}/api/kimodo/health`, timeoutMs: 2000 });
      return r.status === 200 && r.json?.ready === true ? r.json : null;
    });

    const run3Resp = await httpJson({
      url: `${BRIDGE_URL}/api/kimodo/generate`,
      method: 'POST',
      body: {
        prompt: TEST_PROMPT,
        duration: TEST_DURATION,
        seed: 303,
        skeleton: 'somaskel30',
        frontalLock: true,
        numSteps: TEST_NUM_STEPS,
      },
    });
    assert.equal(run3Resp.status, 200, `Run 3 HTTP ${run3Resp.status}: ${run3Resp.raw}`);
    const run3 = run3Resp.json;
    assert.equal(run3.ok, true, 'Run 3 ok must be true');
    assert.equal(run3.metrics.cacheTier, 'ssd', `Run 3 expected cacheTier='ssd', got '${run3.metrics.cacheTier}'`);
    assert.ok(run3.saved?.id, 'Run 3 must return saved.id');
    createdMotionIds.push(run3.saved.id);
    validateMotionGeometry(run3.motion, 30);

    console.log(
      `  PASS Run 3 (ssd):  encodeMs=${run3.metrics.encodeMs}, denoiseMs=${run3.metrics.denoiseMs}, totalMs=${run3.metrics.totalMs}`,
    );

    console.log('[5/7] Retargeting generated Kimodo motion via parseKimodoJson + retargetSkeletonToMotionClip against public/model/rig.json');
    const retarget = await verifyRetargetAndRigDeformation(run3.motion);
    assert.equal(retarget.sourceFormat, 'kimodo', `Expected sourceFormat='kimodo', got '${retarget.sourceFormat}'`);
    assert.ok(
      retarget.boneOverrideTrackCount >= 10,
      `Expected >=10 boneOverrideTracks, got ${retarget.boneOverrideTrackCount}`,
    );
    assert.equal(retarget.nanCount, 0, `Expected 0 NaN deformed vertices, got ${retarget.nanCount}`);
    assert.ok(retarget.evaluatedFrames >= 80, `Expected >=80 evaluated frames, got ${retarget.evaluatedFrames}`);
    assert.ok(retarget.peakTorsoDeltaPx > 0.5, `Expected torso LBS deformation > 0.5px, got ${retarget.peakTorsoDeltaPx}`);
    assert.ok(retarget.armRUpperSpanDeg > 15, `Expected right upper arm wave lift > 15 deg, got ${retarget.armRUpperSpanDeg}`);
    assert.ok(retarget.armRForearmSpanDeg > 15, `Expected right forearm wave span > 15 deg, got ${retarget.armRForearmSpanDeg}`);
    console.log(
      `  PASS retarget: boneOverrideTracks=${retarget.boneOverrideTrackCount}, frames=${retarget.evaluatedFrames}, ` +
        `vertsChecked=${retarget.totalVerticesChecked}, nanCount=0, torsoLBS=${retarget.peakTorsoDeltaPx.toFixed(2)}px, ` +
        `armRUpperSpan=${retarget.armRUpperSpanDeg.toFixed(1)}deg, armRForearmSpan=${retarget.armRForearmSpanDeg.toFixed(1)}deg`,
    );

    console.log('[6/7] Verifying GET /api/kimodo/motions, GET /api/kimodo/motions/:id, and DELETE cleanup');
    const listResp = await httpJson({ url: `${BRIDGE_URL}/api/kimodo/motions` });
    assert.equal(listResp.status, 200, `GET /api/kimodo/motions failed (${listResp.status})`);
    const listedIds = new Set((listResp.json?.motions || []).map((m) => m.id));
    for (const id of createdMotionIds) {
      assert.ok(listedIds.has(id), `Expected saved motion ${id} to appear in GET /api/kimodo/motions`);
    }

    const fetchOne = await httpJson({ url: `${BRIDGE_URL}/api/kimodo/motions/${encodeURIComponent(createdMotionIds[0])}` });
    assert.equal(fetchOne.status, 200, `GET /api/kimodo/motions/:id failed (${fetchOne.status})`);
    assert.equal(fetchOne.json?.posed_joints?.length, geom1.frames, 'Fetched motion JSON frame count mismatch');

    const idsToDelete = [...createdMotionIds];
    createdMotionIds.length = 0;
    for (const id of idsToDelete) {
      const delResp = await httpJson({
        url: `${BRIDGE_URL}/api/kimodo/motions/${encodeURIComponent(id)}`,
        method: 'DELETE',
      });
      assert.equal(delResp.status, 200, `DELETE /api/kimodo/motions/${id} failed (${delResp.status})`);
      assert.equal(delResp.json?.ok, true, `DELETE /api/kimodo/motions/${id} ok !== true`);
      assert.ok(!fs.existsSync(path.join(motionsDir, `${id}.kimodo.json`)), `${id}.kimodo.json still exists after DELETE`);
      assert.ok(!fs.existsSync(path.join(motionsDir, `${id}.meta.json`)), `${id}.meta.json still exists after DELETE`);
    }
    console.log(`  PASS motions CRUD & cleanup: verified and deleted ${idsToDelete.length} test motion artifacts`);

    console.log('[7/7] Verifying parent-PID watchdog auto-exit and clean shutdown of both services');
    const watchdog = await verifyParentPidWatchdog(pythonBin);
    console.log(`  PASS parent-PID watchdog: exited cleanly (rc=${watchdog.exitCode}) in ${watchdog.watchdogExitMs}ms`);

    const bridgeStop = await stopProcessCleanly(bridgeHandle, 'node-bridge');
    bridgeHandle = null;
    const daemonStop = await stopProcessCleanly(kimodoHandle, 'kimodo-daemon-2');
    kimodoHandle = null;
    assert.equal(bridgeStop.code, 0, `Expected server/index.mjs clean exit code 0, got code=${bridgeStop.code} signal=${bridgeStop.signal}`);
    assert.equal(daemonStop.code, 0, `Expected kimodo_server.py clean exit code 0, got code=${daemonStop.code} signal=${daemonStop.signal}`);
    console.log(`  PASS clean shutdown: bridge rc=${bridgeStop.code}, kimodo daemon rc=${daemonStop.code}`);

    const summary = {
      ok: true,
      device: health.device,
      runs: {
        miss: {
          cacheTier: run1.metrics.cacheTier,
          encodeMs: run1.metrics.encodeMs,
          denoiseMs: run1.metrics.denoiseMs,
          totalMs: run1.metrics.totalMs,
          activeMemoryGb: run1.metrics.activeMemoryGb,
          wiredLimitGb: run1.metrics.wiredLimitGb,
        },
        ram: {
          cacheTier: run2.metrics.cacheTier,
          encodeMs: run2.metrics.encodeMs,
          denoiseMs: run2.metrics.denoiseMs,
          totalMs: run2.metrics.totalMs,
          activeMemoryGb: run2.metrics.activeMemoryGb,
          wiredLimitGb: run2.metrics.wiredLimitGb,
        },
        ssd: {
          cacheTier: run3.metrics.cacheTier,
          encodeMs: run3.metrics.encodeMs,
          denoiseMs: run3.metrics.denoiseMs,
          totalMs: run3.metrics.totalMs,
          activeMemoryGb: run3.metrics.activeMemoryGb,
          wiredLimitGb: run3.metrics.wiredLimitGb,
        },
      },
      geometry: {
        frames: geom1.frames,
        joints: geom1.joints,
        maxOrthoErr: Number(geom1.maxOrthoErr.toExponential(2)),
        maxDetErr: Number(geom1.maxDetErr.toExponential(2)),
        seedDeltaMeters: Number(seedDelta.toFixed(5)),
        cacheBackend: path.extname(ssdCacheFile),
      },
      retarget: {
        sourceFormat: retarget.sourceFormat,
        boneOverrideTrackCount: retarget.boneOverrideTrackCount,
        evaluatedFrames: retarget.evaluatedFrames,
        totalVerticesChecked: retarget.totalVerticesChecked,
        nanCount: retarget.nanCount,
        peakTorsoDeltaPx: Number(retarget.peakTorsoDeltaPx.toFixed(2)),
        armRUpperSpanDeg: Number(retarget.armRUpperSpanDeg.toFixed(1)),
        armRForearmSpanDeg: Number(retarget.armRForearmSpanDeg.toFixed(1)),
      },
      watchdog,
    };

    console.log('\n=== KIMODO M5 END-TO-END VERIFICATION REPORT ===');
    console.log(JSON.stringify(summary, null, 2));
  } finally {
    // Best-effort cleanup of any leftover test motions and test prompt cache entry
    for (const id of createdMotionIds) {
      for (const suffix of ['.kimodo.json', '.meta.json']) {
        const p = path.join(motionsDir, `${id}${suffix}`);
        if (fs.existsSync(p)) {
          try {
            fs.rmSync(p, { force: true });
          } catch {
            // ignore
          }
        }
      }
    }
    removePromptCacheFiles(cacheDir, promptKey);
    await stopProcessCleanly(bridgeHandle, 'node-bridge-finally', 4000);
    await stopProcessCleanly(kimodoHandle, 'kimodo-daemon-finally', 4000);
  }
}

main().catch((err) => {
  console.error('\n[FAIL] Kimodo M5 end-to-end verification failed:');
  console.error(err instanceof Error ? err.stack || err.message : String(err));
  process.exit(1);
});
