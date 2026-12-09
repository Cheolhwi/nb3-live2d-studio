#!/usr/bin/env node
/**
 * Reproducible Nano Banana 3 Live2D Part Isolation Pipeline
 *
 * Usage:
 *   NB3_API_KEY="your-key" node scripts/generate_all_parts.mjs --input assets/reference_input.jpg
 *
 * Stage 1: Generates canonical symmetrical front-facing A-pose master sheet on pure #FF00FF magenta background.
 * Stage 2: Generates 17 pixel-locked isolated RGBA-ready part layers with occlusion inpainting.
 * Then run: python3 scripts/process_rig.py
 */

import fs from 'fs';
import path from 'path';
import { callNb3 } from './nb3_client.mjs';

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const RAW_DIR = path.join(ROOT, 'assets', 'raw');

const MASTER_PROMPT =
  'Create a canonical Live2D VTuber model reference sheet (knee-up 3/4 body shot, centered symmetrically) of this EXACT anime kemonomimi girl character from the input image. ' +
  'Keep 100% of her design details identical: fluffy short wavy mint-green hair with soft pink-tinted tips, two fluffy mint-green/cream/pink-tipped wolf ears on top of her head, a big fluffy mint-green-to-pink tail curving out to the right behind her hip, big soft teal-green eyes looking straight ahead, gentle closed smile, small green heart earrings, black choker with small heart charm; cropped white graphic t-shirt with pastel rainbow heart design over a black inner crop band showing bare midriff; unzipped oversized white, warm-brown, and pastel-pink color-blocked streetwear hoodie jacket with puffy white sleeves, pink cuffs, brown shoulder panels, and a mint strap on the right sleeve pocket; diagonal mint-green crossbody strap holding a retro mint-and-silver camera at her left hip; dark brown cargo pants with pink belt, small pink thigh strap on her left thigh, golden star emblem on her right thigh; white hip pouch bag with pink ribbon and fluffy brown-and-cream puppy plush keychain hanging at her right hip. ' +
  'POSE: STRICTLY symmetrical straight front-facing standing A-pose, head completely upright with zero tilt, eyes looking directly forward, BOTH arms symmetrically lowered outward at a 25-degree angle away from her body so sleeves and hands do NOT overlap the jacket or hips. ' +
  'STYLE: crisp clean anime Live2D cel-shading with clean dark-brown lineart, even flat lighting. ' +
  'BACKGROUND: 100% solid uniform pure neon magenta (#FF00FF) flat background ONLY — NO hearts, NO sparkles, NO pink box, NO shadows, NO gradients, NO text, NO watermarks.';

export const LAYER_SPECS = [
  {
    id: 'face_base',
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED): Keep the exact same 3:4 canvas framing, scale, and exact pixel position as the input reference image. Output ONLY the character\'s clean featureless face skin base oval (head contour from top of head dome down to chin) on a 100% solid uniform pure neon magenta (#FF00FF) background. COMPLETELY ERASE and replace with solid #FF00FF: all hair, bangs, side locks, back hair, wolf ears, human ears, earrings, neck, choker, body, clothes, jacket, hands, bags, camera, tail. COMPLETELY ERASE all facial features (eyes, eyelashes, eyebrows, nose, mouth) and smoothly inpaint clean pale anime face skin with soft pink cheek blush across the entire face and forehead.',
  },
  {
    id: 'body_inner',
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED): Keep the exact same 3:4 canvas framing, scale, and exact pixel position as the input reference image. Output ONLY the character\'s inner body layer on a 100% solid uniform pure neon magenta (#FF00FF) background: her neck (extend the bare skin neck upward by ~50 pixels above the chin so the neck top is cleanly rounded with no head), black heart choker, the FULL cropped white graphic t-shirt with pastel rainbow heart print (cleanly inpaint where jacket lapels and diagonal mint strap covered it), black inner crop band, bare midriff/waist, and FULL dark brown cargo pants with pink belt, golden star emblem on right thigh, and pink thigh strap on left thigh (cleanly inpaint where hip bag and camera overlapped). COMPLETELY ERASE head, face, hair, wolf ears, jacket, sleeves, arms, hands, strap, camera, hip bag, plush, and tail.',
  },
  {
    id: 'jacket_torso',
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED): Keep the exact same 3:4 canvas framing, scale, and exact pixel position as the input reference image. Output ONLY the unzipped oversized white, warm-brown, and pastel-pink hoodie jacket torso (hood collar behind neck, pink inner lapels, brown shoulder yoke, white front panels, drawstrings, ribbed hem) on a 100% solid uniform pure neon magenta (#FF00FF) background with an empty #FF00FF center gap. COMPLETELY ERASE sleeves, arms, hands, inner t-shirt, body, pants, head, hair, wolf ears, strap, camera, hip bag, plush, and tail.',
  },
  {
    id: 'arms_sleeves',
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED): Keep the exact same 3:4 canvas framing, scale, and exact pixel position as the input reference image. Output ONLY BOTH puffy jacket sleeves (from shoulder seams down through puffy white/pink/brown sleeves including right sleeve pocket & dangling mint strap, pink ribbed cuffs) AND both open hands on a 100% solid uniform pure neon magenta (#FF00FF) background. Inpaint smooth rounded shoulder caps at top of each sleeve. COMPLETELY ERASE jacket torso, hood, body, pants, head, hair, strap, camera, hip bag, plush, and tail.',
  },
  {
    id: 'tail',
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED): Keep the exact same 3:4 canvas framing, scale, and exact pixel position as the input reference image. Output ONLY the big fluffy mint-green-to-pink kemono wolf tail behind her hip on the viewer\'s right side on a 100% solid uniform pure neon magenta (#FF00FF) background. Extend and smoothly round the hidden root ~80px inward behind the hip. COMPLETELY ERASE everything else.',
  },
  {
    id: 'camera_strap',
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED): Keep the exact same 3:4 canvas framing, scale, and exact pixel position as the input reference image. Output ONLY the diagonal mint-green crossbody camera strap (with pin badge and buckle) AND the retro mint-green-and-silver camera at her left hip on a 100% solid uniform pure neon magenta (#FF00FF) background. COMPLETELY ERASE everything else.',
  },
  {
    id: 'hip_bag_plush',
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED): Keep the exact same 3:4 canvas framing, scale, and exact pixel position as the input reference image. Output ONLY the white hip pouch bag (with silver clasp/chain, pastel-pink ribbon & mint bead ornament) AND the fluffy brown-and-cream puppy plush keychain hanging below it on a 100% solid uniform pure neon magenta (#FF00FF) background. COMPLETELY ERASE everything else.',
  },
  {
    id: 'ears_human_earring',
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED): Keep the exact same 3:4 canvas framing, scale, and exact pixel position as the input reference image. Output ONLY her two small anime human ears at left and right sides of her head AND the cute green heart-shaped earring dangling from her right ear on a 100% solid uniform pure neon magenta (#FF00FF) background. COMPLETELY ERASE everything else.',
  },
  {
    id: 'back_hair',
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED): Keep the exact same 3:4 canvas framing, scale, and exact pixel position as the input reference image. Output ONLY the fluffy wavy mint-green back hair with pink-tinted lower tips cleanly inpainted continuously behind her head and neck on a 100% solid uniform pure neon magenta (#FF00FF) background. COMPLETELY ERASE wolf ears, bangs, side locks, side tied tufts, face, body, clothes, and tail.',
  },
  {
    id: 'hair_bangs',
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED): Keep the exact same 3:4 canvas framing, scale, and exact pixel position as the input reference image. Output ONLY the center front bangs across the forehead/between the eyes AND the top crown mint-green hair dome on a 100% solid uniform pure neon magenta (#FF00FF) background. COMPLETELY ERASE side curls, side tied tufts, back hair, wolf ears, face, eyes, eyebrows, and body.',
  },
  {
    id: 'hair_sides',
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED): Keep the exact same 3:4 canvas framing, scale, and exact pixel position as the input reference image. Output ONLY the left and right cheek-framing fluffy mint-green side hair locks with pink-tinted tips, INCLUDING the two small side tied hair tufts with pink beads and the thin long pink-tipped strand near her chin on viewer\'s right, on a 100% solid uniform pure neon magenta (#FF00FF) background. Leave the center face completely empty #FF00FF. COMPLETELY ERASE center bangs, crown dome, back hair, wolf ears, face, earring, and body.',
  },
  {
    id: 'kemono_ears',
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED): Keep the exact same 3:4 canvas framing, scale, and exact pixel position as the input reference image. Output ONLY the two fluffy mint-green, cream, and pink-tipped wolf ears on top of her head on a 100% solid uniform pure neon magenta (#FF00FF) background, extending their rounded bases ~25px downward to tuck behind the crown hair. COMPLETELY ERASE all hair, face, and body.',
  },
  {
    id: 'features_neutral',
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED): Keep the exact same 3:4 canvas framing, scale, and exact pixel position as the input reference image. Output ONLY the floating neutral facial features on a 100% solid uniform pure neon magenta (#FF00FF) background: BOTH eyebrows, BOTH wide-open teal-green anime eyes (white sclera, teal iris, glossy white highlights, dark upper/lower eyelashes, eyelid creases), and the small closed smile mouth line at exact reference pixel positions. COMPLETELY ERASE all skin, cheek blush, jaw outline, hair, ears, and body.',
  },
  {
    id: 'eyes_iris_only',
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED): Keep the exact same 3:4 canvas framing, scale, and exact pixel position as the input reference image. DO NOT zoom in or re-center! Output ONLY the two small complete oval teal-green anime irises/pupils at their EXACT small pixel positions in the upper-center of the 3:4 canvas on a 100% solid uniform pure neon magenta (#FF00FF) background. Complete the top of each oval smoothly and REMOVE all white specular highlight dots inside the irises. COMPLETELY ERASE sclera, eyelashes, eyebrows, face skin, hair, and body.',
  },
  {
    id: 'expr_alt',
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED): Keep the exact same 3:4 canvas framing, scale, and exact pixel position as the input reference image. Output ONLY two floating alternate facial parts at the EXACT eye and mouth coordinates on a 100% solid uniform pure neon magenta (#FF00FF) background: (1) BOTH happy upward-curved closed smiling eyelash arcs (completely closed, no open eyes) and (2) an open happy anime \'A\' mouth (dark lip outline, pink-red cavity, white upper teeth row, soft pink tongue). COMPLETELY ERASE skin, eyebrows, nose, hair, and body.',
  },
  {
    id: 'mouth_pout',
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED): Keep the exact same 3:4 canvas framing, scale, and exact pixel position as the input reference image. Output ONLY a single small cute rounded anime \'O\'/\'U\' open pout mouth (crisp dark outline, soft pink interior) at the EXACT mouth coordinates on a 100% solid uniform pure neon magenta (#FF00FF) background. COMPLETELY ERASE everything else.',
  },
  {
    id: 'eyes_starry',
    prompt:
      'LIVE2D PART ISOLATION (PIXEL-LOCKED): Keep the exact same 3:4 canvas framing, scale, and exact pixel position as the input reference image. Output ONLY two cute sparkling anime star-shaped eye highlight overlays (bright pastel mint-white and pale-gold four-pointed stars + tiny sparkles) positioned cleanly inside the EXACT left and right iris centers on a 100% solid uniform pure neon magenta (#FF00FF) background. COMPLETELY ERASE everything else.',
  },
];

async function run() {
  const args = process.argv.slice(2);
  const inputIdx = args.indexOf('--input');
  const inputPath = inputIdx >= 0 ? path.resolve(args[inputIdx + 1]) : path.join(ROOT, 'assets', 'reference_input.jpg');
  const force = args.includes('--force');

  fs.mkdirSync(RAW_DIR, { recursive: true });
  const masterPath = path.join(RAW_DIR, 'master_front.png');

  if (!fs.existsSync(masterPath) || force) {
    console.log('[Stage 1] Generating canonical front A-pose master sheet...');
    const { buffer } = await callNb3({
      mode: 'img2img',
      imagePath: inputPath,
      prompt: MASTER_PROMPT,
      aspectRatio: '3:4',
      imageSize: '2K',
    });
    fs.writeFileSync(masterPath, buffer);
    console.log(`  -> Saved ${masterPath}`);
  } else {
    console.log('[Stage 1] Reusing existing assets/raw/master_front.png (pass --force to regenerate)');
  }

  console.log(`[Stage 2] Generating ${LAYER_SPECS.length} pixel-locked Live2D part layers (concurrency=3)...`);
  const queue = [...LAYER_SPECS];
  const workers = Array.from({ length: 3 }, async () => {
    while (queue.length > 0) {
      const spec = queue.shift();
      const outPath = path.join(RAW_DIR, `${spec.id}.png`);
      if (fs.existsSync(outPath) && !force) {
        console.log(`  [skip] ${spec.id} already exists`);
        continue;
      }
      console.log(`  [gen ] ${spec.id}...`);
      const { buffer } = await callNb3({
        mode: 'img2img',
        imagePath: masterPath,
        prompt: spec.prompt,
        aspectRatio: '3:4',
        imageSize: '2K',
      });
      fs.writeFileSync(outPath, buffer);
      console.log(`  [done] ${spec.id} (${buffer.length} bytes)`);
    }
  });
  await Promise.all(workers);
  console.log('All raw layers generated. Next step: python3 scripts/process_rig.py');
}

if (process.argv[1] && path.resolve(process.argv[1]) === path.resolve(new URL(import.meta.url).pathname)) {
  run().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
