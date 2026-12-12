#!/usr/bin/env node
/**
 * Universal Any-Character Nano Banana 3 Live2D Auto-Decomposer
 *
 * Give it ANY character front-facing (or dynamic) image and an NB3_API_KEY:
 *   NB3_API_KEY="..." node scripts/auto_decompose.mjs --input my_char.png --out-dir public/models/my_char --already-front
 *
 * Runs:
 *   Stage 1: Master front A-pose normalization onto 100% pure #FF00FF magenta background
 *   Stage 2: 15 character-agnostic pixel-locked NB3 layer isolations (parallel concurrency=3 + anti-zoom retry)
 *   Stage 3: Universal zero-hardcoded-coordinate matting & auto-landmark splitting (universal_process_rig.py)
 */

import fs from 'fs';
import path from 'path';
import { spawn } from 'child_process';
import { callNb3 } from './nb3_client.mjs';
import { bakeDeformerTreeToRigJson } from './compile_deformer_tree.mjs';

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');

const STYLE_LOCK_CLAUSE =
  'STRICT ORIGINAL ART-STYLE & RENDERING LOCK: Treat this as painted by the EXACT SAME original illustrator using the EXACT SAME brush, pen, canvas texture, and color palette as the input image. ' +
  'Preserve 100% faithfully: (1) exact lineart thickness, stroke taper, sketchiness, and line color (keep colored/tinted/soft/painterly/lineless edges exactly as in the input — NEVER convert into generic uniform black outlines), ' +
  '(2) exact shading & coloring technique (whether thick-paint/impasto, watercolor, soft airbrush, semi-realistic, sketchy, textured, or cel-shaded — NEVER restyle into generic flat anime cel-shading), ' +
  '(3) exact color palette, saturation, value contrast, highlight brushwork, and lighting mood, ' +
  '(4) exact head-to-body ratio, facial bone structure, chin/cheek shape, eye shape, iris painting style, and eyebrow/mouth rendering. ' +
  'DO NOT beautify, smooth away brush texture, modernize, or alter the character into a generic VTuber house style.';

export const MASTER_FROM_FRONT_PROMPT =
  'LIVE2D MINIMAL-EDIT BACKGROUND NORMALIZATION: Keep this EXACT character illustration from the input image virtually pixel-faithful — identical face, identical brushwork, identical lineart, identical shading, identical colors, identical outfit, accessories, proportions, and front-facing standing pose (arms slightly separated from torso in a clean A-pose, knee-up 3/4 framing centered in a 3:4 canvas). ' +
  STYLE_LOCK_CLAUSE + ' ' +
  'ONLY replace the ENTIRE background with a 100% solid uniform pure neon magenta (#FF00FF) flat background — NO gradients, NO cast floor shadows, NO sparkles, NO patterns, NO text, NO watermarks.';

export const MASTER_FROM_ANY_POSE_PROMPT =
  'STRICT STYLE-LOCKED FRONTALIZATION (POSE RE-TARGETING ONLY — SAME ARTIST, SAME ARTWORK STYLE): Redraw ONLY the pose and camera angle of this EXACT character from the input image into a clean front-facing symmetrical standing A-pose (knee-up 3/4 framing, centered in a 3:4 canvas), as if the EXACT SAME original artist drew a front-facing version of this exact illustration. ' +
  STYLE_LOCK_CLAUSE + ' ' +
  'CHARACTER & DESIGN FIDELITY: Preserve 100% of every outfit seam, collar, lapel, sleeve fold, hair strand, hair gradient, eye color/pattern, accessory, animal ear, tail, and prop from the input without inventing, simplifying, or dropping details. ' +
  'POSE ADJUSTMENT ONLY: Straighten the head upright with zero tilt looking straight forward, open eyes matching the original artist\'s eye shape looking straight ahead, relaxed neutral closed mouth matching the original artist\'s mouth style, and lower BOTH arms symmetrically outward at ~25 degrees away from the torso so sleeves and hands do NOT overlap the torso/jacket/hips. ' +
  'BACKGROUND: 100% solid uniform pure neon magenta (#FF00FF) flat background ONLY — NO gradients, NO shadows, NO sparkles, NO hearts, NO text, NO watermarks.';

export function buildMasterPrompt({ alreadyFront = true, styleNote = '' } = {}) {
  const base = alreadyFront ? MASTER_FROM_FRONT_PROMPT : MASTER_FROM_ANY_POSE_PROMPT;
  const trimmed = typeof styleNote === 'string' ? styleNote.trim() : '';
  if (!trimmed) return base;
  return `${base} EXTRA ARTIST STYLE CONSTRAINTS FROM USER (MUST OBEY STRICTLY): ${trimmed}`;
}

export const ARMS_RAISED_PROMPT =
  'LIVE2D POSE-SWAP PART ISOLATION (PIXEL-LOCKED SHOULDERS, STRICT ORIGINAL ART STYLE, ZERO TORSO PANELS): Keep the EXACT same 3:4 canvas framing, scale, character outfit, sleeve/cuff design, hand skin tone, EXACT original artist brushwork/lineart color/shading technique (NEVER restyle to generic cel-shading), and EXACT left & right shoulder socket pixel coordinates as the input reference image! Output ONLY BOTH isolated raised waving/cheering arms (sleeves, elbows, forearms, and hands ONLY) on a 100% solid uniform pure neon magenta (#FF00FF) flat background. POSE OF BOTH ARMS: Both upper arms lift outward slightly at ~40-45 degrees from the EXACT original shoulder sockets, elbows bend cleanly upward ~90 degrees so both forearms point vertically UPWARD beside the character\'s cheeks/ears (staying comfortably INSIDE the 3:4 canvas margins), and BOTH open waving hands have PALMS FACING FORWARD toward the viewer with relaxed open fingers and anatomically correct thumbs pointing inward toward the face. Sleeve fabrics, cuffs, pockets, and any hanging sleeve straps drape naturally DOWNWARD with gravity. End each upper sleeve with a smooth, closed, ROUNDED SHOULDER CAP extending ~30px inward at the shoulder socket ONLY so it tucks cleanly behind the torso/jacket during motion. CRITICAL: STRICTLY DO NOT draw any jacket front panels, lapels, collars, hoods, zippers, torso buttons, drawstrings, or chest/waist fabric — ONLY the two isolated raised sleeves and hands floating on 100% solid #FF00FF magenta!';

export const UNIVERSAL_LAYERS = [
  {
    id: 'face_base',
    label: '无耳干净脸模',
    maxAreaRatio: 0.25,
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED): Keep the EXACT same 3:4 canvas framing, scale, and pixel position as the input reference image. Output ONLY the character\'s clean featureless face skin oval (from top of head dome down to chin) on a 100% solid uniform pure neon magenta (#FF00FF) background. COMPLETELY ERASE all hair, bangs, side locks, back hair, ears, animal ears, headgear, earrings, neck, body, clothes, and props. COMPLETELY ERASE all facial features (eyes, eyelashes, eyebrows, nose, mouth) and smoothly inpaint clean face skin with soft cheek blush across the entire face and forehead.',
  },
  {
    id: 'body_inner',
    label: '内搭躯干与下装',
    maxAreaRatio: 0.70,
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED + FULL INPAINTING): Keep the EXACT same 3:4 canvas framing, scale, and pixel position as the input reference image. Output ONLY the character\'s inner body layer on a 100% solid uniform pure neon magenta (#FF00FF) background: neck (extend the skin neck smoothly upward ~55px above the chin so tilting head up/down never reveals a gap), choker/collar if any, complete inner shirt/top/torso with CLEANLY CLOSED ARMPIT AND SIDE-RIB CONTOURS where arms were removed, and complete lower body/pants/skirt/legs — smoothly inpainting ALL areas previously covered by outer jacket, sleeves, hair, crossbody straps, or bags. COMPLETELY ERASE head, face, hair, headgear, outer jacket/coat, both sleeves/arms/hands, hanging bags/straps/props, and tail.',
  },
  {
    id: 'outerwear',
    label: '外套/马甲主体',
    optional: true,
    maxAreaRatio: 0.55,
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED + FULL ARMPIT INPAINTING + OPEN FRONT CUTOUT): Keep the EXACT same 3:4 canvas framing, scale, and pixel position as the input reference image. Output ONLY the character\'s visible FRONT outer jacket, hoodie, coat, cardigan, or vest torso panels (strictly excluding sleeves/arms) on a 100% solid uniform pure neon magenta (#FF00FF) background. Cleanly close and inpaint the outer shoulder seams, armholes, and armpit edges of the jacket torso so raising or lowering separate arm layers behind it NEVER exposes a gap. CRITICAL FOR OPEN-FRONT JACKETS/COATS/CARDIGANS: Keep the open front center chest gap 100% EMPTY solid #FF00FF magenta — STRICTLY DO NOT draw any inner back lining, rear interior fabric, or curved back hem spanning across the open chest opening (the inner shirt will render through that open gap)! Only keep visible front lapels, collars, buttons, badges, and front straps that sit IN FRONT OF the inner shirt. If the character does NOT wear an outer layer over their inner top, output a 100% solid pure #FF00FF magenta image. COMPLETELY ERASE sleeves/arms/hands, inner top, torso skin, pants/skirt, head, hair, bags, straps, and tail.',
  },
  {
    id: 'arms_sleeves',
    label: '独立双臂与袖子',
    maxAreaRatio: 0.55,
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED + ROUNDED SHOULDER CAPS): Keep the EXACT same 3:4 canvas framing, scale, and pixel position as the input reference image. Output ONLY BOTH arms, sleeves, and hands from upper shoulder seams down to fingertips on a 100% solid uniform pure neon magenta (#FF00FF) background. Extend smooth, closed, rounded shoulder caps ~30px inward past the shoulder seam so they tuck cleanly behind the torso/jacket with ZERO gaps when rotating. Strictly DO NOT include any jacket lapels, collars, hoods, front torso panels, or chest buttons! COMPLETELY ERASE torso, jacket front panels, inner shirt, pants/skirt, head, hair, bags, straps, and tail.',
  },
  {
    id: 'arms_raised',
    label: '举手挥舞双臂',
    optional: true,
    maxAreaRatio: 0.45,
    prompt: ARMS_RAISED_PROMPT,
  },
  {
    id: 'back_hair',
    label: '后发轮廓',
    maxAreaRatio: 0.50,
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED + CONTINUOUS BACK FILL): Keep the EXACT same 3:4 canvas framing, scale, and pixel position as the input reference image. Output ONLY the character\'s main back hair mass behind the head, ears, neck, and shoulders — smoothly and continuously inpainting solid hair behind the neck and back of head with ZERO empty holes — on a 100% solid uniform pure neon magenta (#FF00FF) background. Keep the top silhouette slightly tucked INSIDE the original head crown outline so it never pokes above the front crown during head turns. COMPLETELY ERASE front forehead bangs, cheek-framing side hair locks, ALL side pigtails / twin-tails / side buns / ear-level side tufts (those belong strictly to the separate hair_sides layer — NEVER duplicate pigtails or side locks onto back_hair!), top headgear/animal ears, face, neck, body, clothes, and tail.',
  },
  {
    id: 'hair_bangs',
    label: '前刘海与发冠',
    maxAreaRatio: 0.35,
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED): Keep the EXACT same 3:4 canvas framing, scale, and pixel position as the input reference image. Output ONLY the character\'s center front forehead bangs (between/above the eyes) AND top crown hair dome on a 100% solid uniform pure neon magenta (#FF00FF) background. COMPLETELY ERASE cheek-framing side hair locks/pigtails, back hair behind the neck, animal ears/hats/headgear, face skin, eyes, eyebrows, nose, mouth, and body.',
  },
  {
    id: 'hair_sides',
    label: '左右侧发',
    maxAreaRatio: 0.40,
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED + ROOT OVERHANG): Keep the EXACT same 3:4 canvas framing, scale, and pixel position as the input reference image. Output ONLY the character\'s left and right cheek-framing side hair locks/curls/pigtails on a 100% solid uniform pure neon magenta (#FF00FF) background, leaving the center forehead and face completely empty #FF00FF. Smoothly extend the top hair roots ~20px upward under the crown so swaying side locks never expose temple gaps. COMPLETELY ERASE center front bangs, top crown dome, back hair behind the neck, animal ears/hats/headgear, face, eyes, earrings, neck, and body.',
  },
  {
    id: 'headgear',
    label: '头饰/帽子/光环/兽耳',
    optional: true,
    maxAreaRatio: 0.25,
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED): Keep the EXACT same 3:4 canvas framing, scale, and pixel position as the input reference image. Output ONLY the character\'s actual headgear/head accessories visible in the input image — such as animal ears or horns (ONLY if the character truly has them — NEVER invent animal ears!), halos, hats, nurse caps, crowns, headbands, ribbons, bows, or hair clips — on a 100% solid uniform pure neon magenta (#FF00FF) background. Only extend the hidden bottom base slightly downward (~20px) for ears/horns/back-mounted hats that tuck behind the hair crown; keep front-pinned caps, clips, ribbons, and floating halos crisp with exact original silhouettes. If the character has NO headgear or animal ears, output 100% solid #FF00FF. COMPLETELY ERASE all hair, face, and body.',
  },
  {
    id: 'ears_human',
    label: '人耳与耳环',
    optional: true,
    maxAreaRatio: 0.15,
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED): Keep the EXACT same 3:4 canvas framing, scale, and pixel position as the input reference image. Output ONLY the character\'s left and right human ears (and earrings if any) at exact reference head-side coordinates on a 100% solid uniform pure neon magenta (#FF00FF) background. COMPLETELY ERASE face skin, hair, animal ears/headgear, neck, and body.',
  },
  {
    id: 'accessories_back',
    label: '后置尾巴/披风/武器',
    optional: true,
    maxAreaRatio: 0.45,
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED): Keep the EXACT same 3:4 canvas framing, scale, and pixel position as the input reference image. Output ONLY rear props and accessories behind the body such as a fluffy tail, rear cape, wings, swords/katanas/weapons behind the waist, floating blades, or rear waist ribbons (extending hidden roots ~60px behind the hip/back) on a 100% solid uniform pure neon magenta (#FF00FF) background. If the character has NO rear props/tail/weapons, output 100% solid #FF00FF. COMPLETELY ERASE body, clothes, hair, head, and front props.',
  },
  {
    id: 'accessories_front',
    label: '前置挎包/挂件',
    optional: true,
    maxAreaRatio: 0.40,
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED): Keep the EXACT same 3:4 canvas framing, scale, and pixel position as the input reference image. Output ONLY front hanging/crossbody props and accessories such as crossbody straps, cameras, hip pouches, bags, plush keychains, lanyards, or dangling front ribbons on a 100% solid uniform pure neon magenta (#FF00FF) background. If the character has NO front straps/bags/props, output 100% solid #FF00FF. COMPLETELY ERASE body, clothes, jacket, sleeves, hands, head, hair, and tail.',
  },
  {
    id: 'features_neutral',
    label: '中性五官层',
    maxAreaRatio: 0.12,
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED): Keep the EXACT same 3:4 canvas framing, scale, and pixel position as the input reference image. DO NOT zoom in! Output ONLY the character\'s small floating neutral facial features at their EXACT pixel coordinates on a 100% solid uniform pure neon magenta (#FF00FF) background: BOTH eyebrows, BOTH wide-open eyes (white sclera, iris, white highlights, upper & lower eyelashes, eyelid creases), tiny nose, and closed neutral smile mouth line. COMPLETELY ERASE face skin, cheek blush, jaw outline, hair, ears, neck, and body.',
  },
  {
    id: 'eyes_iris_only',
    label: '完整椭圆虹膜',
    maxAreaRatio: 0.06,
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED): Keep the EXACT same 3:4 canvas framing, scale, and pixel position as the input reference image. STRICTLY DO NOT ZOOM IN OR RE-CENTER — the two irises MUST stay tiny in the exact upper-center eye positions of the 3:4 canvas! Output ONLY the character\'s two complete oval irises/pupils (preserving their EXACT original iris color) on a 100% solid uniform pure neon magenta (#FF00FF) background. Smoothly complete the top of each iris oval and REMOVE all white specular highlight dots inside them. COMPLETELY ERASE white sclera, eyelashes, eyebrows, face skin, hair, ears, and body.',
  },
  {
    id: 'expr_alt',
    label: '微笑闭眼与张口',
    maxAreaRatio: 0.10,
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED): Keep the EXACT same 3:4 canvas framing, scale, original artist brushwork/lineart color/shading style, and pixel position as the input reference image. DO NOT zoom in! Output ONLY two small floating alternate facial parts matching the EXACT drawing style of the input artwork at the EXACT eye and mouth coordinates on a 100% solid uniform pure neon magenta (#FF00FF) background: (1) BOTH happy upward-curved closed smiling eyelash arcs matching the original eyelash color & stroke weight (completely closed, no open eyes/iris) and (2) an open happy "A" mouth matching the original lip lineart & coloring style (lip outline, pink-red cavity, white upper teeth row at top, soft pink tongue at bottom). COMPLETELY ERASE skin, eyebrows, nose, hair, ears, and body.',
  },
  {
    id: 'mouth_pout',
    label: 'O/U 嘟嘴圆唇',
    maxAreaRatio: 0.04,
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED): Keep the EXACT same 3:4 canvas framing, scale, original artist brushwork/lineart color/shading style, and pixel position as the input reference image. DO NOT zoom in! Output ONLY a single tiny rounded "O"/"U" open pout mouth matching the EXACT lip lineart color, brush weight, and coloring style of the input artwork at the EXACT mouth coordinates of the reference image on a 100% solid uniform pure neon magenta (#FF00FF) background. COMPLETELY ERASE everything else.',
  },
  {
    id: 'eyes_starry',
    label: '星星眼星芒',
    maxAreaRatio: 0.05,
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED): Keep the EXACT same 3:4 canvas framing, scale, original artist brushwork/coloring style, and pixel position as the input reference image. DO NOT zoom in! Output ONLY two tiny sparkling four-pointed star eye highlight overlays matching the input artwork\'s rendering style (bright white/pastel-gold stars + tiny sparkle dots) positioned cleanly inside the EXACT left and right iris centers on a 100% solid uniform pure neon magenta (#FF00FF) background. COMPLETELY ERASE everything else.',
  },
];

function checkForegroundRatio(imgPath) {
  return new Promise((resolve) => {
    const py = spawn('python3', [
      '-c',
      `import sys, numpy as np
from PIL import Image
arr = np.array(Image.open(sys.argv[1]).convert('RGB'), dtype=np.int16)
m = np.minimum(arr[:,:,0], arr[:,:,2]) - arr[:,:,1]
print(f"{float((m < 140).mean()):.6f}")`,
      imgPath,
    ]);
    let out = '';
    py.stdout.on('data', (d) => (out += d.toString()));
    py.on('close', () => {
      const val = parseFloat(out.trim());
      resolve(Number.isFinite(val) ? val : 0);
    });
  });
}

function runPythonRigProcessor({ rawDir, outDir, verifyDir, modelName, srcPrefix, onLog }) {
  return new Promise((resolve, reject) => {
    const scriptPath = path.join(ROOT, 'scripts', 'universal_process_rig.py');
    const pyArgs = [scriptPath, '--raw-dir', rawDir, '--out-dir', outDir, '--name', modelName, '--src-prefix', srcPrefix];
    if (verifyDir) pyArgs.push('--verify-dir', verifyDir);

    const proc = spawn('python3', pyArgs);
    let stderr = '';
    proc.stdout.on('data', (d) => {
      for (const line of d.toString().split('\n').filter(Boolean)) {
        onLog?.(line);
      }
    });
    proc.stderr.on('data', (d) => {
      stderr += d.toString();
    });
    proc.on('close', (code) => {
      if (code === 0) resolve();
      else reject(new Error(`universal_process_rig.py exited ${code}: ${stderr.slice(0, 500)}`));
    });
  });
}

export async function runAutoDecompose({
  inputPath,
  outDir,
  apiKey,
  apiUrl,
  modelName = 'Custom NB3 Character',
  alreadyFront = true,
  styleNote = '',
  preGeneratedMasterPath = '',
  concurrency = 1,
  minIntervalMs = 16800,
  maxPerMinute = 4,
  windowMs = 66000,
  resume = true,
  srcPrefix = './model/parts',
  onProgress,
}) {
  const prevKey = process.env.NB3_API_KEY;
  const prevUrl = process.env.NB3_API_URL;
  if (apiKey) process.env.NB3_API_KEY = apiKey;
  if (apiUrl) process.env.NB3_API_URL = apiUrl;

  const rawDir = path.join(outDir, 'raw');
  const modelDir = path.join(outDir, 'model');
  const verifyDir = path.join(outDir, 'verify');
  fs.mkdirSync(rawDir, { recursive: true });
  fs.mkdirSync(modelDir, { recursive: true });

  const totalSteps = UNIVERSAL_LAYERS.length + 2; // Master + 16 layers + Python rig build
  let completed = 0;

  // Strict serialized sliding-window + minimum-spacing rate limiter.
  // Keeps EVERY NB3 attempt (including internal retries) safely below 4 req/min.
  const requestTimestamps = [];
  let cooldownUntil = 0;
  let gateChain = Promise.resolve();

  const paceGate = () => {
    const run = gateChain.then(async () => {
      while (true) {
        const now = Date.now();
        while (requestTimestamps.length > 0 && now - requestTimestamps[0] >= windowMs) {
          requestTimestamps.shift();
        }
        let waitMs = 0;
        if (cooldownUntil > now) {
          waitMs = Math.max(waitMs, cooldownUntil - now);
        }
        if (requestTimestamps.length > 0) {
          const sinceLast = now - requestTimestamps[requestTimestamps.length - 1];
          if (sinceLast < minIntervalMs) {
            waitMs = Math.max(waitMs, minIntervalMs - sinceLast);
          }
        }
        if (requestTimestamps.length >= maxPerMinute) {
          const windowUnlock = requestTimestamps[0] + windowMs + 500 - now;
          waitMs = Math.max(waitMs, windowUnlock);
        }
        if (waitMs <= 0) {
          requestTimestamps.push(Date.now());
          return;
        }
        await new Promise((r) => setTimeout(r, waitMs));
      }
    });
    gateChain = run.catch(() => {});
    return run;
  };

  const notifyRateLimit = (delayMs) => {
    cooldownUntil = Math.max(cooldownUntil, Date.now() + delayMs);
  };

  const emit = (payload) => {
    onProgress?.({ completed, total: totalSteps, ...payload });
  };

  try {
    // Stage 1: Master Front Sheet on #FF00FF (supports pre-approved preview & checkpoint resume!)
    const masterPath = path.join(rawDir, 'master_front.png');
    if (preGeneratedMasterPath && fs.existsSync(preGeneratedMasterPath) && fs.statSync(preGeneratedMasterPath).size > 20000) {
      fs.copyFileSync(preGeneratedMasterPath, masterPath);
      completed += 1;
      emit({ stage: 'master', layerId: 'master_front', status: 'done', message: '已采用用户确认的正面化基准图，跳过 Stage 1 直接进入 17 组拆层...' });
    } else if (resume && fs.existsSync(masterPath) && fs.statSync(masterPath).size > 20000) {
      completed += 1;
      emit({ stage: 'master', layerId: 'master_front', status: 'done', message: '复用已有正面基准图 (checkpoint resume)...' });
    } else {
      emit({ stage: 'master', layerId: 'master_front', status: 'running', message: 'Stage 1: 正在以严格保留原画风模式生成纯品红正面基准图...' });
      const { buffer: masterBuf } = await callNb3({
        mode: 'img2img',
        imagePath: inputPath,
        prompt: buildMasterPrompt({ alreadyFront, styleNote }),
        aspectRatio: '3:4',
        imageSize: '2K',
        beforeAttempt: paceGate,
        onRetry: ({ attempt, maxAttempts, delayMs, is429 }) => {
          if (is429) notifyRateLimit(delayMs);
          emit({
            stage: 'master',
            layerId: 'master_front',
            status: 'retrying',
            message: is429
              ? `正面基准图触发 API 频率限制 (429)，冷却 ${Math.round(delayMs / 1000)}s 后重试 (${attempt}/${maxAttempts})...`
              : `正面基准图请求失败，${Math.round(delayMs / 1000)}s 后重试 (${attempt}/${maxAttempts})...`,
          });
        },
      });
      fs.writeFileSync(masterPath, masterBuf);
      completed += 1;
      emit({ stage: 'master', layerId: 'master_front', status: 'done', message: `正面基准图生成完成，按 4 req/min 节流顺序执行 ${UNIVERSAL_LAYERS.length} 组部件隔离...` });
    }

    // Stage 2: Rate-limited universal layer isolation with automatic anti-zoom QA retry & checkpoint resume
    const queue = [...UNIVERSAL_LAYERS];
    const workers = Array.from({ length: Math.max(1, Math.min(concurrency, 2)) }, async () => {
      while (queue.length > 0) {
        const spec = queue.shift();
        const layerPath = path.join(rawDir, `${spec.id}.png`);
        if (resume && fs.existsSync(layerPath) && fs.statSync(layerPath).size > 15000) {
          completed += 1;
          emit({ stage: 'layers', layerId: spec.id, status: 'done', message: `复用已有图层：${spec.label} (${spec.id})` });
          continue;
        }
        emit({ stage: 'layers', layerId: spec.id, status: 'running', message: `正在隔离生成：${spec.label} (${spec.id})...` });

        let attempt = 0;
        let ok = false;
        while (attempt < 2 && !ok) {
          attempt++;
          const prompt =
            attempt === 1
              ? spec.prompt
              : `${spec.prompt} CRITICAL CORRECTION: Your previous output zoomed in or kept extra regions! You MUST preserve the EXACT 1:1 full 3:4 canvas scale where the isolated part occupies ONLY its tiny original bounding box and >=92% of the canvas is solid #FF00FF magenta!`;

          const { buffer } = await callNb3({
            mode: 'img2img',
            imagePath: masterPath,
            prompt,
            aspectRatio: '3:4',
            imageSize: '2K',
            beforeAttempt: paceGate,
            onRetry: ({ attempt: rAttempt, maxAttempts, delayMs, is429 }) => {
              if (is429) notifyRateLimit(delayMs);
              emit({
                stage: 'layers',
                layerId: spec.id,
                status: 'retrying',
                message: is429
                  ? `${spec.label} 触发 API 频率限制 (429)，冷却 ${Math.round(delayMs / 1000)}s 后重试 (${rAttempt}/${maxAttempts})...`
                  : `${spec.label} 请求异常，${Math.round(delayMs / 1000)}s 后重试 (${rAttempt}/${maxAttempts})...`,
              });
            },
          });
          fs.writeFileSync(layerPath, buffer);

          const fgRatio = await checkForegroundRatio(layerPath);
          if (spec.maxAreaRatio && fgRatio > spec.maxAreaRatio && attempt < 2) {
            emit({
              stage: 'layers',
              layerId: spec.id,
              status: 'retrying',
              message: `${spec.label} 检测到构图放大/残留 (fg=${(fgRatio * 100).toFixed(1)}%)，自动强化像素锁定重试...`,
            });
            continue;
          }
          ok = true;
        }

        completed += 1;
        emit({ stage: 'layers', layerId: spec.id, status: 'done', message: `完成隔离：${spec.label} (${spec.id})` });
      }
    });
    await Promise.all(workers);

    // Stage 3: Universal chroma-key matting + auto-landmark Live2D part extraction + 3-segment arm joint splitting
    emit({ stage: 'rig', layerId: 'process_rig', status: 'running', message: 'Stage 3: 正在执行 2K 反混色抠像、自动地标定位、三段式关节臂拆分与 45+ 微件生成...' });
    await runPythonRigProcessor({
      rawDir,
      outDir: modelDir,
      verifyDir,
      modelName,
      srcPrefix,
      onLog: (line) => emit({ stage: 'rig', message: line }),
    });

    // Guarantee 3-segment arm joints exist even if an upstream rig script skipped them
    const manifestPath = path.join(modelDir, 'rig.json');
    let manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf-8'));
    if (!manifest.armJoints) {
      await new Promise((resolve, reject) => {
        const scriptPath = path.join(ROOT, 'scripts', 'universal_process_rig.py');
        const splitArgs = [scriptPath, '--split-arm-joints', '--model-dir', modelDir];
        if (verifyDir) splitArgs.push('--verify-out', path.join(verifyDir, 'verify_arm_joints.png'));
        const proc = spawn('python3', splitArgs);
        let stderr = '';
        proc.stdout.on('data', (d) => {
          for (const line of d.toString().split('\n').filter(Boolean)) {
            emit({ stage: 'rig', message: line });
          }
        });
        proc.stderr.on('data', (d) => (stderr += d.toString()));
        proc.on('close', (code) => {
          if (code === 0) resolve();
          else reject(new Error(`--split-arm-joints exited ${code}: ${stderr.slice(0, 500)}`));
        });
      });
      manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf-8'));
    }

    // Stage 4: Compile & bake universal Live2D Deformer Tree & N-dim Keyforms into rig.json
    emit({ stage: 'rig', layerId: 'deformer_tree', status: 'running', message: 'Stage 4: 正在自动编译通用 Deformer Tree 与多维 Keyform 绑定树...' });
    const bakeResult = bakeDeformerTreeToRigJson(manifestPath);
    manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf-8'));
    emit({
      stage: 'rig',
      layerId: 'deformer_tree',
      status: 'done',
      message: `Deformer Tree 烘焙完成：${bakeResult.stats.totalDeformers} 个变形器，${bakeResult.stats.totalKeyforms} 个 Keyform（${bakeResult.sizeKb} KB）。`,
    });

    completed = totalSteps;
    emit({
      stage: 'done',
      status: 'done',
      partCount: manifest.parts.length,
      message: `全部拆件完成！共生成 ${manifest.parts.length} 个独立 RGBA Live2D 部件（含三段式关节臂）。`,
    });
    return manifest;
  } finally {
    if (prevKey === undefined) delete process.env.NB3_API_KEY;
    else process.env.NB3_API_KEY = prevKey;
    if (prevUrl === undefined) delete process.env.NB3_API_URL;
    else process.env.NB3_API_URL = prevUrl;
  }
}

// CLI execution
if (process.argv[1] && path.resolve(process.argv[1]) === path.resolve(new URL(import.meta.url).pathname)) {
  const args = process.argv.slice(2);
  const getArg = (flag, fallback) => {
    const idx = args.indexOf(flag);
    return idx >= 0 && idx + 1 < args.length ? args[idx + 1] : fallback;
  };
  const inputPath = getArg('--input', '');
  const outDir = getArg('--out-dir', path.join(ROOT, 'output_rig'));
  const modelName = getArg('--name', 'Custom NB3 Character');
  const srcPrefix = getArg('--src-prefix', './model/parts');
  const alreadyFront = args.includes('--already-front');
  const concurrency = parseInt(getArg('--concurrency', '1'), 10);

  if (!inputPath) {
    console.error('Usage: NB3_API_KEY="..." node scripts/auto_decompose.mjs --input front.png --out-dir ./out [--already-front]');
    process.exit(1);
  }

  runAutoDecompose({
    inputPath: path.resolve(inputPath),
    outDir: path.resolve(outDir),
    modelName,
    srcPrefix,
    alreadyFront,
    concurrency,
    onProgress: (ev) => console.log(`[${ev.completed}/${ev.total}] ${ev.message}`),
  }).catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
