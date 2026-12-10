import fs from 'fs';
import path from 'path';

const DEFAULT_API_URL = 'https://nano-banana-pro-studio-2.ai.studio/api/v1/image';
const DEFAULT_MODEL = 'gemini-nano-banana-3';

// Auto-load local .env (gitignored) without external dependencies
export function loadLocalEnv(rootDir = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..')) {
  const envPath = path.join(rootDir, '.env');
  if (!fs.existsSync(envPath)) return;
  for (const rawLine of fs.readFileSync(envPath, 'utf-8').split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;
    const eq = line.indexOf('=');
    if (eq <= 0) continue;
    const key = line.slice(0, eq).trim();
    let val = line.slice(eq + 1).trim();
    if ((val.startsWith('"') && val.endsWith('"')) || (val.startsWith("'") && val.endsWith("'"))) {
      val = val.slice(1, -1);
    }
    const existing = (process.env[key] || '').trim();
    const existingInvalidKey = key === 'NB3_API_KEY' && existing && !/^[\x21-\x7E]+$/.test(existing.replace(/^Bearer\s+/i, ''));
    if ((!existing || existingInvalidKey) && val) {
      process.env[key] = val;
    }
  }
}
loadLocalEnv();

export function fileToDataUrl(filePath) {
  const ext = path.extname(filePath).toLowerCase();
  const mime =
    ext === '.jpg' || ext === '.jpeg'
      ? 'image/jpeg'
      : ext === '.webp'
        ? 'image/webp'
        : 'image/png';
  const b64 = fs.readFileSync(filePath).toString('base64');
  return `data:${mime};base64,${b64}`;
}

export async function callNb3({
  mode = 'img2img',
  prompt,
  imagePath,
  imagePaths,
  aspectRatio = '3:4',
  imageSize = '2K',
  model = process.env.NB3_MODEL || DEFAULT_MODEL,
  responseFormat = 'binary',
  retries = 5,
  beforeAttempt,
  onRetry,
}) {
  const rawKey = (process.env.NB3_API_KEY || '').trim().replace(/^Bearer\s+/i, '');
  const apiUrl = process.env.NB3_API_URL || DEFAULT_API_URL;
  if (!rawKey) {
    throw new Error('缺少 NB3_API_KEY，请在页面输入框或环境变量中填写真实的 Nano Banana 3 API Key。');
  }
  if (!/^[\x21-\x7E]+$/.test(rawKey)) {
    throw new Error(
      'NB3_API_KEY 包含中文或非法字符（不能放入 HTTP Authorization 请求头）。请检查是否误将示例占位符如「你的Key」直接作为环境变量启动，并替换为真实的 ASCII API Key。'
    );
  }
  const apiKey = rawKey;

  const body = {
    mode,
    prompt,
    model,
    aspectRatio,
    imageSize,
    responseFormat,
  };

  if (imagePaths && imagePaths.length > 0) {
    body.images = imagePaths.map(fileToDataUrl);
  } else if (imagePath) {
    body.image = fileToDataUrl(imagePath);
  }

  let lastErr;
  for (let attempt = 1; attempt <= retries; attempt++) {
    try {
      await beforeAttempt?.(attempt);

      const res = await fetch(apiUrl, {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${apiKey}`,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(body),
      });

      const ct = res.headers.get('content-type') || '';
      if (!res.ok) {
        const errText = await res.text();
        const err = new Error(`HTTP ${res.status}: ${errText.slice(0, 400)}`);
        err.status = res.status;
        const retryAfter = res.headers.get('retry-after');
        if (retryAfter && /^\d+$/.test(retryAfter.trim())) {
          err.retryAfterMs = parseInt(retryAfter.trim(), 10) * 1000;
        }
        throw err;
      }

      if (ct.includes('image/')) {
        const arrBuf = await res.arrayBuffer();
        return { buffer: Buffer.from(arrBuf), contentType: ct };
      }

      // JSON response fallback (extract data URL or base64)
      const json = await res.json();
      const raw =
        json.image ||
        json.data?.image ||
        json.data?.url ||
        json.url ||
        (Array.isArray(json.images) ? json.images[0] : null);
      if (!raw || typeof raw !== 'string') {
        throw new Error(`Unexpected JSON response keys: ${Object.keys(json).join(', ')}`);
      }
      const b64 = raw.includes('base64,') ? raw.split('base64,')[1] : raw;
      return { buffer: Buffer.from(b64, 'base64'), contentType: 'image/png' };
    } catch (err) {
      lastErr = err;
      if (attempt < retries) {
        const is429 = err.status === 429 || String(err.message).includes('HTTP 429');
        const delayMs = is429
          ? Math.max(err.retryAfterMs || 0, 20000 + (attempt - 1) * 15000)
          : 3000 * attempt;
        const waitSec = Math.round(delayMs / 1000);
        console.warn(`[NB3] Attempt ${attempt}/${retries} failed (${err.message}), retrying in ${waitSec}s...`);
        await onRetry?.({
          attempt,
          maxAttempts: retries,
          delayMs,
          is429,
          status: err.status,
          message: err.message,
        });
        await new Promise((r) => setTimeout(r, delayMs));
      }
    }
  }
  throw lastErr;
}

// CLI mode: node scripts/nb3_client.mjs --mode img2img --in input.jpg --out output.png --prompt "..."
if (process.argv[1] && path.resolve(process.argv[1]) === path.resolve(new URL(import.meta.url).pathname)) {
  const args = process.argv.slice(2);
  const getArg = (flag, fallback) => {
    const idx = args.indexOf(flag);
    return idx >= 0 && idx + 1 < args.length ? args[idx + 1] : fallback;
  };
  const getAllArgs = (flag) => {
    const out = [];
    for (let i = 0; i < args.length; i++) {
      if (args[i] === flag && i + 1 < args.length) out.push(args[i + 1]);
    }
    return out;
  };

  const mode = getArg('--mode', 'img2img');
  const inFiles = getAllArgs('--in');
  const outPath = getArg('--out', '');
  const prompt = getArg('--prompt', '');
  const aspectRatio = getArg('--aspect', '3:4');
  const imageSize = getArg('--size', '2K');

  if (!outPath || !prompt) {
    console.error('Usage: NB3_API_KEY=... node scripts/nb3_client.mjs --mode img2img --in ref.png --out out.png --prompt "..."');
    process.exit(1);
  }

  const { buffer, contentType } = await callNb3({
    mode,
    prompt,
    imagePath: inFiles.length === 1 ? inFiles[0] : undefined,
    imagePaths: inFiles.length > 1 ? inFiles : undefined,
    aspectRatio,
    imageSize,
  });

  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, buffer);
  console.log(`Saved ${outPath} (${buffer.length} bytes, ${contentType})`);
}
