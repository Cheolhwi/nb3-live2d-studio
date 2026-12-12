#!/usr/bin/env node
/**
 * Zero-dependency Local Auto-Decomposition Server for NB3 Live2D Studio
 *
 * Endpoints:
 *   GET  /api/health              -> server status + whether NB3_API_KEY is pre-configured in env
 *   GET  /api/models              -> list default + user-decomposed models
 *   POST /api/decompose           -> upload front image (base64 data URL) & start async NB3 pipeline
 *   GET  /api/jobs/:id/events     -> Server-Sent Events live progress stream
 *   GET  /api/models/:id/files/*         -> serve model rig.json / parts/*.png / master_front.png directly (no Vite publicFiles lag)
 *   PUT  /api/models/:id/deformer-tree   -> validate & atomically persist updated deformerTree into rig.json (with .bak backup)
 *   GET  /api/models/:id/zip             -> download all decomposed RGBA parts + rig.json as a .zip archive
 */

import http from 'http';
import fs from 'fs';
import path from 'path';
import crypto from 'crypto';
import { spawn } from 'child_process';
import { callNb3, loadLocalEnv } from '../scripts/nb3_client.mjs';
import { buildMasterPrompt, runAutoDecompose } from '../scripts/auto_decompose.mjs';
import { deleteHandSwapPart, generateHandSwapPart } from '../scripts/generate_hand_swap.mjs';
import { createKimodoBridge } from './kimodoBridge.mjs';

loadLocalEnv();

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const PUBLIC_DIR = path.join(ROOT, 'public');
const MODELS_DIR = path.join(PUBLIC_DIR, 'models');
const JOBS_TMP_DIR = path.join(ROOT, '.jobs');
const PORT = parseInt(process.env.PORT || '8787', 10);

fs.mkdirSync(MODELS_DIR, { recursive: true });
fs.mkdirSync(JOBS_TMP_DIR, { recursive: true });

const kimodoBridge = createKimodoBridge(ROOT);

const jobs = new Map();

function sendJson(res, status, data) {
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'GET, POST, PUT, PATCH, DELETE, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type',
  });
  res.end(JSON.stringify(data));
}

function validateDeformerTree(deformerTree) {
  if (!deformerTree || typeof deformerTree !== 'object' || Array.isArray(deformerTree)) {
    return 'Missing or invalid deformerTree object';
  }
  if (deformerTree.version !== '2.0') {
    return `Unsupported deformerTree version: expected "2.0", got ${JSON.stringify(deformerTree.version)}`;
  }
  if (!Array.isArray(deformerTree.deformers)) {
    return 'deformerTree.deformers must be an array';
  }
  if (!Array.isArray(deformerTree.artMeshes)) {
    return 'deformerTree.artMeshes must be an array';
  }

  const parentMap = new Map();
  for (let i = 0; i < deformerTree.deformers.length; i++) {
    const d = deformerTree.deformers[i];
    if (!d || typeof d !== 'object' || typeof d.id !== 'string' || d.id.trim() === '') {
      return `Invalid deformer at index ${i}: missing non-empty string id`;
    }
    if (parentMap.has(d.id)) {
      return `Duplicate deformer id: "${d.id}"`;
    }
    if (d.parentId !== null && d.parentId !== undefined && typeof d.parentId !== 'string') {
      return `Invalid parentId on deformer "${d.id}"`;
    }
    parentMap.set(d.id, d.parentId ?? null);
  }

  // Detect any parent cycle (including self-parent) via 3-color traversal
  const state = new Map(); // 1 = visiting, 2 = visited
  for (const id of parentMap.keys()) {
    if (state.get(id) === 2) continue;
    let cur = id;
    const stack = [];
    while (cur !== null && parentMap.has(cur)) {
      const st = state.get(cur);
      if (st === 1) {
        return `Parent cycle detected involving deformer "${cur}"`;
      }
      if (st === 2) break;
      state.set(cur, 1);
      stack.push(cur);
      cur = parentMap.get(cur) ?? null;
    }
    for (const visitedId of stack) {
      state.set(visitedId, 2);
    }
  }

  return null;
}

function readBody(req, maxBytes = 25 * 1024 * 1024) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    req.on('data', (c) => {
      size += c.length;
      if (size > maxBytes) {
        reject(new Error('Request payload too large (>25MB)'));
        req.destroy();
        return;
      }
      chunks.push(c);
    });
    req.on('end', () => resolve(Buffer.concat(chunks).toString('utf-8')));
    req.on('error', reject);
  });
}

function listAvailableModels() {
  const list = [];
  const defaultRig = path.join(PUBLIC_DIR, 'model', 'rig.json');
  if (fs.existsSync(defaultRig)) {
    const m = JSON.parse(fs.readFileSync(defaultRig, 'utf-8'));
    list.push({
      id: 'default',
      name: m.modelName || 'Mint Kemono (Demo)',
      rigUrl: '/api/models/default/files/rig.json',
      partCount: m.parts?.length ?? 0,
      zipUrl: '/api/models/default/zip',
      isBuiltIn: true,
    });
  }
  if (fs.existsSync(MODELS_DIR)) {
    for (const dirName of fs.readdirSync(MODELS_DIR).sort().reverse()) {
      const rigPath = path.join(MODELS_DIR, dirName, 'rig.json');
      if (fs.existsSync(rigPath)) {
        try {
          const m = JSON.parse(fs.readFileSync(rigPath, 'utf-8'));
          const isBuiltIn = dirName === 'katana_girl';
          list.push({
            id: dirName,
            name: m.modelName || dirName,
            rigUrl: `/api/models/${encodeURIComponent(dirName)}/files/rig.json`,
            partCount: m.parts?.length ?? 0,
            zipUrl: `/api/models/${dirName}/zip`,
            isBuiltIn,
          });
        } catch {
          // ignore malformed dir
        }
      }
    }
  }
  return list;
}

function broadcast(job, event) {
  job.events.push(event);
  const payload = `data: ${JSON.stringify(event)}\n\n`;
  for (const res of job.clients) {
    try {
      res.write(payload);
    } catch {
      // client closed
    }
  }
}

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url || '/', `http://${req.headers.host || 'localhost'}`);

  if (req.method === 'OPTIONS') {
    res.writeHead(204, {
      'Access-Control-Allow-Origin': '*',
      'Access-Control-Allow-Methods': 'GET, POST, PUT, PATCH, DELETE, OPTIONS',
      'Access-Control-Allow-Headers': 'Content-Type',
    });
    res.end();
    return;
  }

  if (req.method === 'GET' && url.pathname === '/api/health') {
    const envKey = (process.env.NB3_API_KEY || '').trim().replace(/^Bearer\s+/i, '');
    const validEnvKey = Boolean(envKey && /^[\x21-\x7E]+$/.test(envKey));
    return sendJson(res, 200, {
      ok: true,
      hasServerKey: validEnvKey,
      invalidServerKey: Boolean(envKey && !validEnvKey),
    });
  }

  if (req.method === 'GET' && url.pathname === '/api/models') {
    return sendJson(res, 200, { models: listAvailableModels() });
  }

  // Delete a user auto-decomposed model directory (protects built-in demo models)
  const deleteModelMatch = url.pathname.match(/^\/api\/models\/([^/]+)$/);
  if (req.method === 'DELETE' && deleteModelMatch) {
    let id;
    try {
      id = decodeURIComponent(deleteModelMatch[1]);
    } catch {
      return sendJson(res, 400, { error: 'Invalid model id' });
    }
    if (id === 'default' || id === 'katana_girl') {
      return sendJson(res, 403, { error: '内置示例模型不可删除。' });
    }
    if (!/^[a-zA-Z0-9_-]+$/.test(id)) {
      return sendJson(res, 400, { error: 'Invalid model id' });
    }

    const targetDir = path.resolve(MODELS_DIR, id);
    if (!targetDir.startsWith(path.resolve(MODELS_DIR) + path.sep)) {
      return sendJson(res, 400, { error: 'Invalid model path' });
    }
    if (!fs.existsSync(targetDir)) {
      return sendJson(res, 404, { error: 'Model not found' });
    }

    try {
      fs.rmSync(targetDir, { recursive: true, force: true });
      const jobCacheDir = path.resolve(JOBS_TMP_DIR, id);
      if (jobCacheDir.startsWith(path.resolve(JOBS_TMP_DIR) + path.sep) && fs.existsSync(jobCacheDir)) {
        fs.rmSync(jobCacheDir, { recursive: true, force: true });
      }
      jobs.delete(id);
      return sendJson(res, 200, {
        ok: true,
        id,
        models: listAvailableModels(),
      });
    } catch (err) {
      return sendJson(res, 500, { error: err instanceof Error ? err.message : String(err) });
    }
  }

  // Fast Stage-1 preview: frontalize & normalize onto #FF00FF with strict art-style lock
  // so users can visually inspect & approve style fidelity before running the 17-layer decompose.
  if (req.method === 'POST' && url.pathname === '/api/frontalize-preview') {
    try {
      const raw = await readBody(req);
      const body = JSON.parse(raw);
      const { imageDataUrl, apiKey, apiUrl, alreadyFront = false, styleNote = '' } = body;

      const resolvedKey = (apiKey || process.env.NB3_API_KEY || '').trim().replace(/^Bearer\s+/i, '');
      if (!resolvedKey) {
        return sendJson(res, 400, { error: '请填写 Nano Banana 3 API Key（或配置 NB3_API_KEY 环境变量）。' });
      }
      if (!/^[\x21-\x7E]+$/.test(resolvedKey)) {
        return sendJson(res, 400, {
          error: 'API Key 格式无效：包含中文或非 ASCII 字符。',
        });
      }
      if (!imageDataUrl || typeof imageDataUrl !== 'string' || !imageDataUrl.includes('base64,')) {
        return sendJson(res, 400, { error: '请上传有效的图片文件（PNG/JPG/WebP）。' });
      }

      const prevKey = process.env.NB3_API_KEY;
      const prevUrl = process.env.NB3_API_URL;
      const tmpId = `preview_${Date.now()}_${crypto.randomBytes(3).toString('hex')}`;
      const mime = imageDataUrl.slice(5, imageDataUrl.indexOf(';'));
      const ext = mime.includes('jpeg') || mime.includes('jpg') ? '.jpg' : mime.includes('webp') ? '.webp' : '.png';
      const tmpInput = path.join(JOBS_TMP_DIR, `${tmpId}${ext}`);
      fs.writeFileSync(tmpInput, Buffer.from(imageDataUrl.split('base64,')[1], 'base64'));

      try {
        process.env.NB3_API_KEY = resolvedKey;
        if (apiUrl) process.env.NB3_API_URL = apiUrl;
        const { buffer, contentType } = await callNb3({
          mode: 'img2img',
          imagePath: tmpInput,
          prompt: buildMasterPrompt({ alreadyFront: Boolean(alreadyFront), styleNote }),
          aspectRatio: '3:4',
          imageSize: '2K',
          retries: 3,
        });
        const outMime = contentType && contentType.includes('jpeg') ? 'image/jpeg' : 'image/png';
        return sendJson(res, 200, {
          ok: true,
          masterFrontDataUrl: `data:${outMime};base64,${buffer.toString('base64')}`,
        });
      } finally {
        try {
          if (fs.existsSync(tmpInput)) fs.unlinkSync(tmpInput);
        } catch {
          // ignore cleanup failure
        }
        if (prevKey === undefined) delete process.env.NB3_API_KEY;
        else process.env.NB3_API_KEY = prevKey;
        if (prevUrl === undefined) delete process.env.NB3_API_URL;
        else process.env.NB3_API_URL = prevUrl;
      }
    } catch (err) {
      return sendJson(res, 500, { error: err instanceof Error ? err.message : String(err) });
    }
  }

  if (req.method === 'POST' && url.pathname === '/api/decompose') {
    try {
      const raw = await readBody(req);
      const body = JSON.parse(raw);
      const {
        imageDataUrl,
        masterFrontDataUrl,
        apiKey,
        apiUrl,
        modelName = '自定义角色',
        alreadyFront = true,
        styleNote = '',
      } = body;

      const resolvedKey = (apiKey || process.env.NB3_API_KEY || '').trim().replace(/^Bearer\s+/i, '');
      if (!resolvedKey) {
        return sendJson(res, 400, { error: '请填写 Nano Banana 3 API Key（或配置 NB3_API_KEY 环境变量）。' });
      }
      if (!/^[\x21-\x7E]+$/.test(resolvedKey)) {
        return sendJson(res, 400, {
          error: 'API Key 格式无效：包含中文或非 ASCII 字符（请检查是否误填了占位符「你的Key」，需填写真实的 API Key）。',
        });
      }
      if (!imageDataUrl || typeof imageDataUrl !== 'string' || !imageDataUrl.includes('base64,')) {
        return sendJson(res, 400, { error: '请上传有效的图片文件（PNG/JPG/WebP）。' });
      }

      const jobId = `char_${Date.now()}_${crypto.randomBytes(3).toString('hex')}`;
      const jobDir = path.join(JOBS_TMP_DIR, jobId);
      const targetModelDir = path.join(MODELS_DIR, jobId);
      fs.mkdirSync(jobDir, { recursive: true });

      const mime = imageDataUrl.slice(5, imageDataUrl.indexOf(';'));
      const ext = mime.includes('jpeg') || mime.includes('jpg') ? '.jpg' : mime.includes('webp') ? '.webp' : '.png';
      const inputPath = path.join(jobDir, `input${ext}`);
      const b64 = imageDataUrl.split('base64,')[1];
      fs.writeFileSync(inputPath, Buffer.from(b64, 'base64'));

      let preGeneratedMasterPath = '';
      if (masterFrontDataUrl && typeof masterFrontDataUrl === 'string' && masterFrontDataUrl.includes('base64,')) {
        preGeneratedMasterPath = path.join(jobDir, 'approved_master_front.png');
        fs.writeFileSync(preGeneratedMasterPath, Buffer.from(masterFrontDataUrl.split('base64,')[1], 'base64'));
      }

      const job = {
        id: jobId,
        status: 'running',
        events: [],
        clients: new Set(),
      };
      jobs.set(jobId, job);

      // Run async decomposition in background (strict concurrency=1 + sliding-window 4 req/min rate limit)
      runAutoDecompose({
        inputPath,
        outDir: jobDir,
        apiKey: resolvedKey,
        apiUrl: apiUrl || process.env.NB3_API_URL,
        modelName,
        alreadyFront: Boolean(alreadyFront),
        styleNote: typeof styleNote === 'string' ? styleNote : '',
        preGeneratedMasterPath,
        concurrency: 1,
        srcPrefix: `./models/${jobId}/parts`,
        onProgress: (ev) => broadcast(job, ev),
      })
        .then((manifest) => {
          // Copy generated model/ into public/models/<jobId>/ and serve via /api/models/<jobId>/files/*
          // so Vite 6's async publicFiles watcher cache never causes a 404/HTML fallback!
          fs.mkdirSync(targetModelDir, { recursive: true });
          fs.cpSync(path.join(jobDir, 'model'), targetModelDir, { recursive: true });
          const verifySrc = path.join(jobDir, 'verify', 'verify_universal.png');
          if (fs.existsSync(verifySrc)) {
            fs.copyFileSync(verifySrc, path.join(targetModelDir, 'verify_universal.png'));
          }
          job.status = 'done';
          broadcast(job, {
            stage: 'complete',
            jobId,
            rigUrl: `/api/models/${jobId}/files/rig.json`,
            zipUrl: `/api/models/${jobId}/zip`,
            partCount: manifest.parts.length,
            modelName: manifest.modelName,
          });
          for (const client of job.clients) client.end();
          job.clients.clear();
        })
        .catch((err) => {
          job.status = 'error';
          broadcast(job, {
            stage: 'error',
            error: err instanceof Error ? err.message : String(err),
          });
          for (const client of job.clients) client.end();
          job.clients.clear();
        });

      return sendJson(res, 200, { jobId });
    } catch (err) {
      return sendJson(res, 500, { error: err instanceof Error ? err.message : String(err) });
    }
  }

  // SSE Progress Stream
  const sseMatch = url.pathname.match(/^\/api\/jobs\/([^/]+)\/events$/);
  if (req.method === 'GET' && sseMatch) {
    const job = jobs.get(sseMatch[1]);
    if (!job) return sendJson(res, 404, { error: 'Job not found' });

    res.writeHead(200, {
      'Content-Type': 'text/event-stream',
      'Cache-Control': 'no-cache',
      Connection: 'keep-alive',
      'Access-Control-Allow-Origin': '*',
    });
    for (const ev of job.events) {
      res.write(`data: ${JSON.stringify(ev)}\n\n`);
    }
    if (job.status === 'done' || job.status === 'error') {
      res.end();
      return;
    }
    job.clients.add(res);
    req.on('close', () => job.clients.delete(res));
    return;
  }

  // AI Hand / Prop Swap generation via Nano Banana 3 (VTB-LIVE-2401 style toggleable hand overlays)
  const handSwapPostMatch = url.pathname.match(/^\/api\/models\/([^/]+)\/hand-swap$/);
  if (req.method === 'POST' && handSwapPostMatch) {
    let id;
    try {
      id = decodeURIComponent(handSwapPostMatch[1]);
    } catch {
      return sendJson(res, 400, { error: 'Invalid model id' });
    }
    if (id !== 'default' && !/^[a-zA-Z0-9_-]+$/.test(id)) {
      return sendJson(res, 400, { error: 'Invalid model id' });
    }
    const baseDir = id === 'default' ? path.join(PUBLIC_DIR, 'model') : path.join(MODELS_DIR, id);
    if (!fs.existsSync(path.join(baseDir, 'rig.json'))) {
      return sendJson(res, 404, { error: 'Model rig.json not found' });
    }
    try {
      const raw = await readBody(req);
      const body = JSON.parse(raw);
      const { prompt, label, side = 'both', apiKey, apiUrl } = body || {};
      const resolvedKey = (apiKey || process.env.NB3_API_KEY || '').trim().replace(/^Bearer\s+/i, '');
      if (!resolvedKey) {
        return sendJson(res, 400, { error: '请先配置 NB3_API_KEY（或在前台自动拆件页填写 API Key）。' });
      }
      if (!/^[\x21-\x7E]+$/.test(resolvedKey)) {
        return sendJson(res, 400, { error: 'NB3_API_KEY 格式无效（包含非 ASCII 字符）。' });
      }
      const result = await generateHandSwapPart({
        modelDir: baseDir,
        modelId: id,
        prompt,
        label,
        side,
        apiKey: resolvedKey,
        apiUrl: apiUrl || process.env.NB3_API_URL,
        tmpDir: path.join(JOBS_TMP_DIR, 'hand_swap'),
      });
      return sendJson(res, 200, { ok: true, id, ...result });
    } catch (err) {
      return sendJson(res, 500, { error: err instanceof Error ? err.message : String(err) });
    }
  }

  const handSwapDeleteMatch = url.pathname.match(/^\/api\/models\/([^/]+)\/hand-swap\/([^/]+)$/);
  if (req.method === 'DELETE' && handSwapDeleteMatch) {
    let id;
    let partId;
    try {
      id = decodeURIComponent(handSwapDeleteMatch[1]);
      partId = decodeURIComponent(handSwapDeleteMatch[2]);
    } catch {
      return sendJson(res, 400, { error: 'Invalid id' });
    }
    if ((id !== 'default' && !/^[a-zA-Z0-9_-]+$/.test(id)) || !/^hand_swap_[a-zA-Z0-9_-]+$/.test(partId)) {
      return sendJson(res, 400, { error: 'Invalid model or hand-swap partId' });
    }
    const baseDir = id === 'default' ? path.join(PUBLIC_DIR, 'model') : path.join(MODELS_DIR, id);
    try {
      const result = deleteHandSwapPart({ modelDir: baseDir, partId });
      return sendJson(res, 200, result);
    } catch (err) {
      return sendJson(res, 500, { error: err instanceof Error ? err.message : String(err) });
    }
  }

  // Persist updated deformerTree atomically to rig.json (with .bak backup)
  const deformerTreeMatch = url.pathname.match(/^\/api\/models\/([^/]+)\/deformer-tree$/);
  if (req.method === 'PUT' && deformerTreeMatch) {
    let id;
    try {
      id = decodeURIComponent(deformerTreeMatch[1]);
    } catch {
      return sendJson(res, 400, { error: 'Invalid model id' });
    }
    if (id !== 'default' && !/^[a-zA-Z0-9_-]+$/.test(id)) {
      return sendJson(res, 400, { error: 'Invalid model id' });
    }

    const baseDir = id === 'default' ? path.join(PUBLIC_DIR, 'model') : path.join(MODELS_DIR, id);
    const rigPath = path.resolve(baseDir, 'rig.json');
    if (!rigPath.startsWith(path.resolve(PUBLIC_DIR) + path.sep)) {
      return sendJson(res, 400, { error: 'Invalid model path' });
    }
    if (!fs.existsSync(rigPath) || !fs.statSync(rigPath).isFile()) {
      return sendJson(res, 404, { error: 'Model rig.json not found' });
    }

    let body;
    try {
      const raw = await readBody(req);
      body = JSON.parse(raw);
    } catch (err) {
      return sendJson(res, 400, { error: `Invalid JSON body: ${err instanceof Error ? err.message : String(err)}` });
    }

    const deformerTree = body && typeof body === 'object' ? body.deformerTree : undefined;
    const validationError = validateDeformerTree(deformerTree);
    if (validationError) {
      return sendJson(res, 400, { error: validationError });
    }

    try {
      const existingRaw = fs.readFileSync(rigPath, 'utf-8');
      const rig = JSON.parse(existingRaw);

      // Refresh backup cleanly before overwriting
      fs.writeFileSync(`${rigPath}.bak`, existingRaw, 'utf-8');

      rig.deformerTree = deformerTree;
      if (Array.isArray(rig.parts)) {
        const orderMap = new Map();
        for (const am of deformerTree.artMeshes) {
          if (am && typeof am.partId === 'string' && typeof am.baseDrawOrder === 'number' && Number.isFinite(am.baseDrawOrder)) {
            orderMap.set(am.partId, am.baseDrawOrder);
          }
        }
        for (const p of rig.parts) {
          if (orderMap.has(p.id)) {
            p.zIndex = orderMap.get(p.id);
          }
        }
      }
      const serialized = JSON.stringify(rig, null, 2);
      const tmpPath = `${rigPath}.tmp.${process.pid}`;
      try {
        fs.writeFileSync(tmpPath, serialized, 'utf-8');
        fs.renameSync(tmpPath, rigPath);
      } catch (writeErr) {
        try {
          if (fs.existsSync(tmpPath)) fs.unlinkSync(tmpPath);
        } catch {
          // ignore cleanup failure
        }
        throw writeErr;
      }

      return sendJson(res, 200, {
        ok: true,
        id,
        savedAt: new Date().toISOString(),
        deformerCount: deformerTree.deformers.length,
        artMeshCount: deformerTree.artMeshes.length,
        sizeBytes: Buffer.byteLength(serialized, 'utf-8'),
      });
    } catch (err) {
      return sendJson(res, 500, { error: err instanceof Error ? err.message : String(err) });
    }
  }

  // Serve model files directly from disk (avoids Vite 6 publicFiles cache race on newly created models)
  const fileMatch = url.pathname.match(/^\/api\/models\/([^/]+)\/files\/(.+)$/);
  if ((req.method === 'GET' || req.method === 'HEAD') && fileMatch) {
    const id = decodeURIComponent(fileMatch[1]);
    const relPath = decodeURIComponent(fileMatch[2]);
    if (id.includes('..') || id.includes('/') || relPath.includes('..')) {
      return sendJson(res, 400, { error: 'Invalid path' });
    }
    const baseDir = id === 'default' ? path.join(PUBLIC_DIR, 'model') : path.join(MODELS_DIR, id);
    const fullPath = path.resolve(baseDir, relPath);
    if (!fullPath.startsWith(path.resolve(baseDir) + path.sep) || !fs.existsSync(fullPath) || !fs.statSync(fullPath).isFile()) {
      return sendJson(res, 404, { error: 'File not found' });
    }

    if (relPath === 'rig.json') {
      const manifest = JSON.parse(fs.readFileSync(fullPath, 'utf-8'));
      if (Array.isArray(manifest.parts)) {
        manifest.parts = manifest.parts.map((p) => {
          const fileName = path.basename(String(p.src || ''));
          return fileName ? { ...p, src: `/api/models/${encodeURIComponent(id)}/files/parts/${encodeURIComponent(fileName)}` } : p;
        });
      }
      const body = JSON.stringify(manifest);
      res.writeHead(200, {
        'Content-Type': 'application/json; charset=utf-8',
        'Cache-Control': 'no-cache',
        'Access-Control-Allow-Origin': '*',
      });
      res.end(req.method === 'HEAD' ? undefined : body);
      return;
    }

    const ext = path.extname(fullPath).toLowerCase();
    const mime =
      ext === '.png'
        ? 'image/png'
        : ext === '.jpg' || ext === '.jpeg'
          ? 'image/jpeg'
          : ext === '.webp'
            ? 'image/webp'
            : ext === '.json'
              ? 'application/json; charset=utf-8'
              : 'application/octet-stream';
    res.writeHead(200, {
      'Content-Type': mime,
      'Cache-Control': 'no-cache',
      'Access-Control-Allow-Origin': '*',
    });
    if (req.method === 'HEAD') {
      res.end();
      return;
    }
    fs.createReadStream(fullPath).pipe(res);
    return;
  }

  // Download all parts as ZIP
  const zipMatch = url.pathname.match(/^\/api\/models\/([^/]+)\/zip$/);
  if (req.method === 'GET' && zipMatch) {
    const id = zipMatch[1];
    if (id.includes('..') || id.includes('/')) return sendJson(res, 400, { error: 'Invalid model id' });
    const dir = id === 'default' ? path.join(PUBLIC_DIR, 'model') : path.join(MODELS_DIR, id);
    if (!fs.existsSync(dir)) return sendJson(res, 404, { error: 'Model not found' });

    res.writeHead(200, {
      'Content-Type': 'application/zip',
      'Content-Disposition': `attachment; filename="${id}-live2d-parts.zip"`,
      'Access-Control-Allow-Origin': '*',
    });
    const zipProc = spawn('zip', ['-qr', '-', '.', '-x', '*.bak', '*.tmp.*'], { cwd: dir });
    zipProc.stdout.pipe(res);
    zipProc.on('error', () => res.end());
    return;
  }

  if (await kimodoBridge.handleRoute(req, res, url, { sendJson, readBody })) {
    return;
  }

  return sendJson(res, 404, { error: 'Not found' });
});

function shutdown() {
  kimodoBridge.stop();
  server.close(() => process.exit(0));
  setTimeout(() => process.exit(0), 2000).unref();
}

process.once('SIGINT', shutdown);
process.once('SIGTERM', shutdown);

server.listen(PORT, '127.0.0.1', () => {
  console.log(`[NB3 Live2D Server] Listening on http://127.0.0.1:${PORT}`);
});
