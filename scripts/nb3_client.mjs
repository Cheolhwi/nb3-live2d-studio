import fs from 'fs';
import path from 'path';

const DEFAULT_API_URL = 'https://nano-banana-pro-studio-2.ai.studio/api/v1/image';
const DEFAULT_MODEL = 'gemini-nano-banana-3';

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
  retries = 3,
}) {
  const apiKey = process.env.NB3_API_KEY;
  const apiUrl = process.env.NB3_API_URL || DEFAULT_API_URL;
  if (!apiKey) {
    throw new Error('Missing NB3_API_KEY environment variable.');
  }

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
        const delayMs = is429 ? 18000 * attempt : 2500 * attempt;
        console.warn(`[NB3] Attempt ${attempt} failed (${err.message}), retrying in ${Math.round(delayMs / 1000)}s...`);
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
