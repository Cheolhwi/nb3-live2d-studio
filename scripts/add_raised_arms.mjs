#!/usr/bin/env node
/**
 * Nano Banana 3 Raised-Arm Pose-Swap Generator & Rig Splicer
 *
 * Generates 1 single 2K 3:4 image (`raw_arms_raised.png`) containing both raised
 * palm-forward waving/cheering arms on pure #FF00FF magenta, mattes & splits into
 * `parts/arm_R_raised.png` and `parts/arm_L_raised.png`, aligns shoulders to the
 * existing `arm_R`/`arm_L` shoulder sockets in `rig.json`, updates `rig.json`, and
 * emits a 3-panel verification composite `verify_raised.png`.
 *
 * Usage:
 *   node scripts/add_raised_arms.mjs --model-dir public/model [--master path/to/master_front.png] [--name custom] [--force] [--skip-nb3]
 */

import fs from 'fs';
import path from 'path';
import { spawn } from 'child_process';
import { callNb3 } from './nb3_client.mjs';
import { ARMS_RAISED_PROMPT } from './auto_decompose.mjs';

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');

function runPy(args, { onStdout } = {}) {
  return new Promise((resolve, reject) => {
    const proc = spawn('python3', args, { cwd: ROOT });
    let stdout = '';
    let stderr = '';
    proc.stdout.on('data', (d) => {
      const text = d.toString();
      stdout += text;
      if (onStdout) {
        for (const line of text.split('\n').filter(Boolean)) onStdout(line);
      }
    });
    proc.stderr.on('data', (d) => {
      stderr += d.toString();
    });
    proc.on('close', (code) => {
      if (code === 0) resolve(stdout.trim());
      else reject(new Error(`python3 exited ${code}: ${stderr.slice(0, 600)}`));
    });
  });
}

async function ensureMagentaRgbInput(masterPath, jobDir) {
  const flatPath = path.join(jobDir, 'input_master_magenta.png');
  const out = await runPy([
    '-c',
    `import sys, numpy as np
from PIL import Image
src, dst = sys.argv[1], sys.argv[2]
im = Image.open(src)
if im.mode in ('RGBA', 'LA') or ('transparency' in im.info):
    rgba = im.convert('RGBA')
    alpha = np.array(rgba)[:, :, 3]
    if int((alpha < 250).sum()) > 100:
        bg = Image.new('RGBA', rgba.size, (255, 0, 255, 255))
        comp = Image.alpha_composite(bg, rgba).convert('RGB')
        comp.save(dst)
        print('FLATTENED')
        sys.exit(0)
print('DIRECT')`,
    masterPath,
    flatPath,
  ]);
  return out.includes('FLATTENED') ? flatPath : masterPath;
}

async function checkForegroundRatio(imgPath) {
  const out = await runPy([
    '-c',
    `import sys, numpy as np
from PIL import Image
arr = np.array(Image.open(sys.argv[1]).convert('RGB'), dtype=np.int16)
m = np.minimum(arr[:,:,0], arr[:,:,2]) - arr[:,:,1]
print(f"{float((m < 140).mean()):.6f}")`,
    imgPath,
  ]);
  const val = parseFloat(out);
  return Number.isFinite(val) ? val : 0;
}

export async function addRaisedArms({
  modelDir,
  masterPath,
  jobName,
  force = false,
  skipNb3 = false,
  retryHint = '',
  maxAreaRatio = 0.45,
}) {
  const absModelDir = path.resolve(modelDir);
  const rigPath = path.join(absModelDir, 'rig.json');
  if (!fs.existsSync(rigPath)) {
    throw new Error(`Missing rig.json in ${absModelDir}`);
  }

  const effectiveMasterSource = path.resolve(masterPath || path.join(absModelDir, 'master_front.png'));
  if (!fs.existsSync(effectiveMasterSource)) {
    throw new Error(`Missing master_front image at ${effectiveMasterSource}`);
  }

  const safeName = (jobName || path.basename(absModelDir)).replace(/[^a-zA-Z0-9_-]/g, '_');
  const jobDir = path.join(ROOT, '.jobs', `raised_arms_${safeName}`);
  fs.mkdirSync(jobDir, { recursive: true });

  const rawArmsPath = path.join(jobDir, 'raw_arms_raised.png');
  const verifyPath = path.join(jobDir, 'verify_raised.png');

  if (!skipNb3 && (force || !fs.existsSync(rawArmsPath) || fs.statSync(rawArmsPath).size < 15000)) {
    const nb3Input = await ensureMagentaRgbInput(effectiveMasterSource, jobDir);
    console.log(`[AddRaisedArms] Generating 2K 3:4 raised arms for "${safeName}" from ${path.relative(ROOT, nb3Input)}...`);

    const basePrompt = retryHint ? `${ARMS_RAISED_PROMPT} ${retryHint}` : ARMS_RAISED_PROMPT;
    let attempt = 0;
    while (attempt < 2) {
      attempt += 1;
      const prompt =
        attempt === 1
          ? basePrompt
          : `${basePrompt} CRITICAL CORRECTION: Your previous output zoomed in or kept torso/extra pixels! Preserve the EXACT 1:1 full 3:4 canvas framing and exact shoulder socket positions where ONLY the two isolated raised waving arms exist and >=65% of the canvas is 100% solid #FF00FF magenta!`;

      const { buffer, contentType } = await callNb3({
        mode: 'img2img',
        imagePath: nb3Input,
        prompt,
        aspectRatio: '3:4',
        imageSize: '2K',
      });
      fs.writeFileSync(rawArmsPath, buffer);
      const fgRatio = await checkForegroundRatio(rawArmsPath);
      console.log(`[AddRaisedArms] Saved ${path.relative(ROOT, rawArmsPath)} (${buffer.length} bytes, ${contentType}, fg=${(fgRatio * 100).toFixed(1)}%)`);

      if ((fgRatio > maxAreaRatio || fgRatio < 0.008) && attempt < 2) {
        console.warn(`[AddRaisedArms] Foreground ratio ${(fgRatio * 100).toFixed(1)}% out of range — waiting 18s before retry...`);
        await new Promise((r) => setTimeout(r, 18000));
        continue;
      }
      break;
    }
  } else {
    console.log(`[AddRaisedArms] Reusing existing ${path.relative(ROOT, rawArmsPath)}`);
  }

  console.log(`[AddRaisedArms] Running chroma-key matting, shoulder alignment & rig.json update...`);
  const rigScript = path.join(ROOT, 'scripts', 'universal_process_rig.py');
  await runPy(
    [
      rigScript,
      '--add-raised-arms',
      '--raw-arms',
      rawArmsPath,
      '--model-dir',
      absModelDir,
      '--verify-out',
      verifyPath,
    ],
    { onStdout: (line) => console.log(line) }
  );

  return {
    modelDir: absModelDir,
    rawArmsPath,
    verifyPath,
    armRPath: path.join(absModelDir, 'parts', 'arm_R_raised.png'),
    armLPath: path.join(absModelDir, 'parts', 'arm_L_raised.png'),
  };
}

// CLI execution
if (process.argv[1] && path.resolve(process.argv[1]) === path.resolve(new URL(import.meta.url).pathname)) {
  const args = process.argv.slice(2);
  const getArg = (flag, fallback = '') => {
    const idx = args.indexOf(flag);
    return idx >= 0 && idx + 1 < args.length ? args[idx + 1] : fallback;
  };

  const modelDir = getArg('--model-dir');
  const masterPath = getArg('--master');
  const jobName = getArg('--name');
  const retryHint = getArg('--retry-hint');
  const force = args.includes('--force');
  const skipNb3 = args.includes('--skip-nb3');

  if (!modelDir) {
    console.error('Usage: node scripts/add_raised_arms.mjs --model-dir public/model [--master path/to/master_front.png] [--name label] [--force] [--skip-nb3]');
    process.exit(1);
  }

  addRaisedArms({ modelDir, masterPath: masterPath || undefined, jobName: jobName || undefined, force, skipNb3, retryHint })
    .then((res) => {
      console.log(`[AddRaisedArms] Done!`);
      console.log(`  arm_R_raised: ${res.armRPath}`);
      console.log(`  arm_L_raised: ${res.armLPath}`);
      console.log(`  verify_raised: ${res.verifyPath}`);
    })
    .catch((err) => {
      console.error(err);
      process.exit(1);
    });
}
