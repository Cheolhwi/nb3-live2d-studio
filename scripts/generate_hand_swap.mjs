import fs from 'fs';
import path from 'path';
import crypto from 'crypto';
import { spawn } from 'child_process';
import { callNb3 } from './nb3_client.mjs';

/**
 * Nano Banana 3 AI Hand / Prop Swap Generator (v2 — 2-Pass In-Context Pose + Exact Isolation)
 *
 * Why 2-Pass instead of single-pass "erase body + draw floating arms":
 *  - Single-pass isolation loses the chest/collar/chin spatial anchor, causing hands to droop
 *    down to the belly/waist and upper-sleeve shoulder caps to overwrite the jacket lapels & straps.
 *  - Pass 1 (In-Context Full-Character Edit): sends a clean neutral character composite on #FF00FF
 *    (excluding alternate closed-eye / pout / open-hand layers) and edits ONLY the target arm(s)
 *    into a HIGH chest/collarbone/chin-level pose while locking head, hair, jacket lapels,
 *    drawstrings, T-shirt, straps, and #FF00FF background pixel-for-pixel.
 *  - Pass 2 (Pixel-Locked Layer Isolation): sends Pass 1's output to isolate ONLY the visible
 *    new arm(s)/hand(s)/prop onto pure #FF00FF with clean cutaway edges where sleeves tuck behind
 *    the jacket lapels/collar.
 *  - Step 3 (Deterministic Python Matting & Background-Leak Punch-Out): runs #FF00FF unmixing &
 *    edge despill, then uses boundary-connected pixel-diff against `ref_no_arms.png` to erase any
 *    untouched jacket lapel, drawstring, camera strap, hair, or body pixel that Pass 2 leaked.
 */

const STYLE_LOCK =
  'STRICT ORIGINAL ART-STYLE LOCK: Paint this as if drawn by the EXACT SAME original illustrator using the EXACT SAME brush, lineart weight & color, shading technique, skin tone, sleeve/cuff/glove/wrist-accessory design, and color palette as the input image — NEVER restyle, re-shade, thicken outlines, or alter colors.';

export function buildInContextPosePrompt({ side = 'both', prompt = '', layoutHint = '' }) {
  const cleanPrompt = String(prompt || '').trim();
  if (!cleanPrompt) {
    throw new Error('请填写换手动作或手持道具描述（例如：双手捧着游戏手柄、左手举起麦克风）。');
  }

  let sideClause = '';
  let heightClause = '';
  if (side === 'left') {
    sideClause =
      'TARGET ARM TO EDIT (CHARACTER\'S ANATOMICAL LEFT ARM ONLY — VIEWER\'S RIGHT SIDE): ' +
      'Change ONLY the character\'s anatomical LEFT arm (on the viewer\'s RIGHT side) from its hanging A-pose into the requested pose/prop. ' +
      'Keep the character\'s anatomical RIGHT arm (viewer\'s LEFT side) 100% IDENTICAL to the input image!';
    heightClause =
      'STRICT HIGH-POSITION ANATOMY: Bend the left elbow sharply UPWARD so the hand and held prop sit HIGH at UPPER-CHEST / COLLARBONE / CHIN-CHEEK level — NEVER drooping low down at the waist or belly! ' +
      'The upper left sleeve MUST emerge naturally from BEHIND the existing jacket collar, lapels, buttons, and drawstrings — NEVER draw extra brown/fabric shoulder flaps covering over the front jacket lapels or collar!';
  } else if (side === 'right') {
    sideClause =
      'TARGET ARM TO EDIT (CHARACTER\'S ANATOMICAL RIGHT ARM ONLY — VIEWER\'S LEFT SIDE): ' +
      'Change ONLY the character\'s anatomical RIGHT arm (on the viewer\'s LEFT side) from its hanging A-pose into the requested pose/prop. ' +
      'Keep the character\'s anatomical LEFT arm (viewer\'s RIGHT side) 100% IDENTICAL to the input image!';
    heightClause =
      'STRICT HIGH-POSITION ANATOMY: Bend the right elbow sharply UPWARD so the hand and held prop sit HIGH at UPPER-CHEST / COLLARBONE / CHIN-CHEEK level — NEVER drooping low down at the waist or belly! ' +
      'The upper right sleeve MUST emerge naturally from BEHIND the existing jacket collar, lapels, buttons, and drawstrings — NEVER draw extra shoulder flaps covering over the front jacket lapels or collar!';
  } else {
    sideClause =
      'TARGET ARMS TO EDIT (BOTH ARMS + HANDS + PROP): ' +
      'Change BOTH of the character\'s arms from their hanging A-pose into the requested pose/prop, erasing the old hanging forearms/hands cleanly back to pure #FF00FF magenta wherever they no longer exist.';
    heightClause =
      'STRICT HIGH-POSITION ANATOMY (CRITICAL — DO NOT DROOP LOW TO THE WAIST/BELLY!): ' +
      'Raise BOTH elbows and forearms HIGH (tucked comfortably at ribcage/mid-chest height — NEVER drooping down to the hips/pockets!) so BOTH hands and any held prop sit cleanly at UPPER-CHEST / COLLARBONE level (right over the upper chest graphic / just below the neck collar, well ABOVE the waist and navel!). ' +
      'Both upper sleeves MUST emerge naturally from BEHIND the existing jacket collar, pink/colored lapels, snap buttons, and white drawstrings — NEVER cover or redraw the jacket lapels, buttons, or drawstrings!';
  }

  const isGamepad = /手柄|gamepad|controller|摇杆|掌机/i.test(cleanPrompt);
  const propOrientationClause = isGamepad
    ? 'CRITICAL GAMEPAD HOLDING ORIENTATION (PLAYING PERSPECTIVE — NOT SHOWING OFF!): ' +
      'The character is ACTIVELY PLAYING a game facing forward toward the viewer, so the gamepad\'s front face (D-pad, joysticks, ABXY buttons) MUST face UPWARD & INWARD TOWARD THE CHARACTER (NOT facing the camera!). ' +
      'The viewer MUST see ONLY the BACK SHELL and TOP SHOULDER-TRIGGER EDGE (L1/L2/R1/R2 bumpers, sleek back housing, subtle lightbar) of the controller tilted slightly toward the character, with her hands gripping both side handles and index/middle fingers resting naturally on the top L/R shoulder triggers and back grips — NEVER draw the front D-pad/ABXY buttons facing the camera! '
    : '';

  return (
    'LIVE2D IN-CONTEXT HAND & PROP POSE EDIT (PIXEL-LOCKED BODY & #FF00FF BACKGROUND): ' +
    'Keep the EXACT same 3:4 canvas framing, character scale, head/shoulder/torso pixel coordinates, and 100% uniform flat pure neon magenta (#FF00FF) background — STRICTLY DO NOT zoom, pan, crop, re-center, or change the background! ' +
    `${STYLE_LOCK} ` +
    'STRICT NON-ARM PRESERVATION: The character\'s head, hair, ears, face, eyes, mouth, neck, choker/collar, jacket hood, jacket lapels, snap buttons, drawstrings, jacket front panels & hem, T-shirt, diagonal straps/camera, belt, pants/skirt, hip bag, legs, and tail MUST stay 100% pixel-identical to the input image (except where the raised forearms, hands, or held prop naturally pass in front of the chest)! ' +
    `${sideClause} ` +
    `${heightClause} ` +
    `${propOrientationClause}` +
    (layoutHint ? `${layoutHint} ` : '') +
    `REQUESTED POSE / PROP: ${cleanPrompt}. ` +
    'BACKGROUND: Keep the empty background 100% flat pure #FF00FF magenta with zero gradients, shadows, or artifacts.'
  );
}

export function buildIsolationPrompt({ side = 'both', prompt = '' }) {
  const cleanPrompt = String(prompt || '').trim();
  const targetDesc =
    side === 'left'
      ? 'ONLY the visible portion of the character\'s anatomical LEFT arm (viewer\'s RIGHT side: sleeve, forearm, cuff, hand, and held prop)'
      : side === 'right'
        ? 'ONLY the visible portion of the character\'s anatomical RIGHT arm (viewer\'s LEFT side: sleeve, forearm, cuff, hand, and held prop)'
        : 'ONLY the visible portion of BOTH of the character\'s raised arms (sleeves, forearms, cuffs, hands, and held prop)';

  return (
    'LIVE2D PIXEL-EXACT LAYER ISOLATION (100% SOLID #FF00FF MAGENTA BACKGROUND): ' +
    'Keep the EXACT SAME 3:4 canvas framing, scale, and pixel coordinates as the input image — DO NOT shift, zoom, redraw, or alter the pose by even 1 pixel! ' +
    `ISOLATE ${targetDesc} for the pose "${cleanPrompt}". ` +
    'COMPLETELY ERASE TO PURE #FF00FF MAGENTA: the head, hair, ears, face, neck, collar/choker, jacket hood, jacket lapels, snap buttons, drawstrings, jacket front chest panels, jacket lower hem/pockets, T-shirt, diagonal camera strap & camera, belt, pants/skirt, hip bag/plush, legs, tail, and any unedited arm! ' +
    'CRITICAL LAPEL CUTAWAY RULE: Where the upper sleeves tuck behind the jacket collar, lapels, or drawstrings, cut the sleeve cleanly along the jacket lapel boundary — STRICTLY DO NOT include any piece of the jacket front panel, lapel, button, drawstring, or camera strap in the output! ' +
    'Only the visible sleeves, forearms, cuffs, fingers, and held prop should remain on 100% uniform pure #FF00FF neon magenta background (no shadows, no halos, no gradients).'
  );
}

// Backwards-compatible export for quick unit tests
export function buildHandSwapPrompt({ side = 'both', prompt = '' }) {
  return buildInContextPosePrompt({ side, prompt });
}

function runPythonScript(code, args) {
  return new Promise((resolve, reject) => {
    const proc = spawn('python3', ['-c', code, ...args]);
    let stdout = '';
    let stderr = '';
    proc.stdout.on('data', (d) => (stdout += d.toString()));
    proc.stderr.on('data', (d) => (stderr += d.toString()));
    proc.on('close', (codeNum) => {
      if (codeNum === 0) resolve(stdout.trim());
      else reject(new Error(`Python exited ${codeNum}: ${stderr.slice(0, 600)}`));
    });
  });
}

/**
 * Renders TWO pixel-exact (cw x ch) clean neutral reference images on #FF00FF:
 *   1. `out_full`: pristine full character (uses `master_front.png` if present, else composites neutral
 *      rest-visible parts while excluding alternate closed-eye / starry / open-mouth / pout / open-hand overlays).
 *   2. `out_no_arms`: exact same neutral composite WITHOUT the target default arm(s), used later to
 *      deterministically detect & punch out any untouched jacket lapel / strap / body pixels leaked by Pass 2.
 */
const COMPOSITE_REFS_PY = `
import json, sys
from pathlib import Path
from PIL import Image

model_dir = Path(sys.argv[1])
out_full = Path(sys.argv[2])
out_no_arms = Path(sys.argv[3])
side = sys.argv[4]

rig = json.loads((model_dir / "rig.json").read_text("utf-8"))
cw, ch = int(rig["canvasWidth"]), int(rig["canvasHeight"])

# Alternate expression / hand-state layers that have visible=True in rig.json but opacity=0 at neutral rest
REST_HIDDEN_IDS = {
    "eye_R_closed", "eye_L_closed",
    "eye_R_starry", "eye_L_starry",
    "mouth_cavity", "mouth_tongue", "mouth_teeth", "mouth_lip_open", "mouth_pout",
    "arm_R_raised", "arm_L_raised",
    "hand_R_open", "hand_L_open",
}

ARM_L_IDS = {"arm_L", "arm_L_upper", "arm_L_forearm", "hand_L", "arm_L_raised", "hand_L_open"}
ARM_R_IDS = {"arm_R", "arm_R_upper", "arm_R_forearm", "hand_R", "arm_R_raised", "hand_R_open"}

exclude_arms = set()
if side in ("left", "both"):
    exclude_arms |= ARM_L_IDS
if side in ("right", "both"):
    exclude_arms |= ARM_R_IDS

parts_dir = model_dir / "parts"

def render_parts(skip_ids):
    canvas = Image.new("RGBA", (cw, ch), (255, 0, 255, 255))
    parts = [
        p for p in rig.get("parts", [])
        if p.get("visible", True)
        and not p.get("handSwap")
        and p.get("id") not in REST_HIDDEN_IDS
        and p.get("id") not in skip_ids
    ]
    parts.sort(key=lambda p: p.get("zIndex", 0))
    for p in parts:
        src_name = Path(p.get("src", "")).name
        img_path = parts_dir / src_name
        if not img_path.exists():
            continue
        im = Image.open(img_path).convert("RGBA")
        b = p["bounds"]
        tw, th = max(1, int(round(b["w"]))), max(1, int(round(b["h"])))
        if im.size != (tw, th):
            im = im.resize((tw, th), Image.Resampling.LANCZOS)
        bx, by = int(round(b["x"])), int(round(b["y"]))
        op = float(p.get("opacity", 1.0))
        if op < 0.999:
            a = im.getchannel("A").point(lambda v: int(v * op))
            im.putalpha(a)
        canvas.alpha_composite(im, (bx, by))
    return canvas

# 1. Full neutral character on #FF00FF: prefer master_front.png if it has alpha transparency, else clean composite
master_path = model_dir / "master_front.png"
used_master = False
if master_path.exists():
    m_im = Image.open(master_path).convert("RGBA")
    # Only use master_front.png directly if it actually has transparent background (alpha < 10 in corners)
    corners = [m_im.getpixel((2, 2))[3], m_im.getpixel((m_im.width - 3, 2))[3], m_im.getpixel((2, m_im.height - 3))[3]]
    if min(corners) < 16:
        if m_im.size != (cw, ch):
            m_im = m_im.resize((cw, ch), Image.Resampling.LANCZOS)
        bg = Image.new("RGBA", (cw, ch), (255, 0, 255, 255))
        bg.alpha_composite(m_im, (0, 0))
        bg.convert("RGB").save(out_full, "PNG")
        used_master = True

if not used_master:
    render_parts(set()).convert("RGB").save(out_full, "PNG")

# 2. Clean character WITHOUT target default arm(s), saved WITH alpha channel so we know exact non-arm occupancy
no_arms_rgba = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
parts = [
    p for p in rig.get("parts", [])
    if p.get("visible", True)
    and not p.get("handSwap")
    and p.get("id") not in REST_HIDDEN_IDS
    and p.get("id") not in exclude_arms
]
parts.sort(key=lambda p: p.get("zIndex", 0))
for p in parts:
    src_name = Path(p.get("src", "")).name
    img_path = parts_dir / src_name
    if not img_path.exists():
        continue
    im = Image.open(img_path).convert("RGBA")
    b = p["bounds"]
    tw, th = max(1, int(round(b["w"]))), max(1, int(round(b["h"])))
    if im.size != (tw, th):
        im = im.resize((tw, th), Image.Resampling.LANCZOS)
    bx, by = int(round(b["x"])), int(round(b["y"]))
    no_arms_rgba.alpha_composite(im, (bx, by))
no_arms_rgba.save(out_no_arms, "PNG")

# Compute helpful anatomical coordinates (face chin, torso top, chest center) for prompt & smart Z-order
part_by_id = {p["id"]: p for p in rig.get("parts", [])}
face_p = part_by_id.get("face_base")
jacket_p = part_by_id.get("jacket_torso") or part_by_id.get("body_inner")
face_bottom = int(round(face_p["bounds"]["y"] + face_p["bounds"]["h"])) if face_p else int(round(ch * 0.30))
torso_top = int(round(jacket_p["bounds"]["y"])) if jacket_p else int(round(ch * 0.29))
chest_y_pct = round(((face_bottom + (ch * 0.13)) / ch) * 100)

torso_z_ids = {"body_inner", "neck_shadow", "jacket_torso", "hip_bag_plush", "camera_strap", "skirt", "coat"}
torso_max_z = max((p.get("zIndex", 10) for p in rig.get("parts", []) if p.get("id") in torso_z_ids), default=14)
face_z = face_p.get("zIndex", 19) if face_p else 19
max_z = max((p.get("zIndex", 48) for p in rig.get("parts", []) if not p.get("handSwap")), default=48)

print(json.dumps({
    "width": cw,
    "height": ch,
    "usedMaster": used_master,
    "faceBottom": face_bottom,
    "torsoTop": torso_top,
    "chestYPct": chest_y_pct,
    "torsoMaxZ": torso_max_z,
    "faceZ": face_z,
    "maxZ": max_z,
}))
`;

/**
 * Chroma-keys #FF00FF with anti-aliased edge despill AND deterministically punches out any
 * untouched background/jacket/lapel/strap/hair/body pixels leaked by Pass 2 by comparing
 * (pose_full, raw_isolated) against `ref_no_arms.png` via boundary-connected flood fill.
 */
const MATTE_AND_CROP_PY = `
import json, sys
from collections import deque
from pathlib import Path
import numpy as np
from PIL import Image

raw_iso_path = Path(sys.argv[1])
pose_full_path = Path(sys.argv[2])
ref_no_arms_path = Path(sys.argv[3])
out_path = Path(sys.argv[4])
cw = int(sys.argv[5])
ch = int(sys.argv[6])

def dilate_bool(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    cur = mask
    for _ in range(radius):
        padded = np.pad(cur, 1, mode="constant", constant_values=False)
        cur = (
            padded[:-2, :-2] | padded[:-2, 1:-1] | padded[:-2, 2:] |
            padded[1:-1, :-2] | padded[1:-1, 1:-1] | padded[1:-1, 2:] |
            padded[2:, :-2] | padded[2:, 1:-1] | padded[2:, 2:]
        )
    return cur

def load_resized_rgb(p: Path) -> np.ndarray:
    im = Image.open(p).convert("RGB")
    if im.size != (cw, ch):
        im = im.resize((cw, ch), Image.Resampling.LANCZOS)
    return np.array(im, dtype=np.float32)

rgb = load_resized_rgb(raw_iso_path)
pose_rgb = load_resized_rgb(pose_full_path)

ref_rgba_im = Image.open(ref_no_arms_path).convert("RGBA")
if ref_rgba_im.size != (cw, ch):
    ref_rgba_im = ref_rgba_im.resize((cw, ch), Image.Resampling.LANCZOS)
ref_rgba = np.array(ref_rgba_im, dtype=np.float32)
ref_rgb = ref_rgba[:, :, :3]
ref_opaque = ref_rgba[:, :, 3] > 32.0

# 1. Exact #FF00FF chroma-key + edge despill on Pass-2 isolated output
r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
m = np.minimum(r, b) - g
rb_diff = np.abs(r - b)

m_low, m_high, edge_radius = 26.0, 155.0, 5
core_bg = (m > m_high) & (r > 175.0) & (b > 175.0) & (g < 95.0) & (rb_diff < 65.0)
edge_zone = dilate_bool(core_bg, edge_radius) & (~core_bg)

alpha = np.ones(rgb.shape[:2], dtype=np.float32)
alpha[core_bg] = 0.0

in_ramp = edge_zone & (m > m_low) & (rb_diff < 110.0)
a_est = 1.0 - np.clip((m[in_ramp] - m_low) / (255.0 - m_low), 0.0, 1.0)
a_est = np.where(a_est < 0.06, 0.0, a_est)
alpha[in_ramp] = a_est

out_rgb = rgb.copy()
semi = in_ramp & (alpha > 0.01) & (alpha < 0.995)
if np.any(semi):
    a_s = alpha[semi]
    inv_a = 1.0 / np.maximum(a_s, 0.12)
    bg_w = 1.0 - a_s
    r_fg = np.clip((r[semi] - bg_w * 255.0) * inv_a, 0.0, 255.0)
    g_fg = np.clip(g[semi] * inv_a, 0.0, 255.0)
    b_fg = np.clip((b[semi] - bg_w * 255.0) * inv_a, 0.0, 255.0)

    min_rb = np.minimum(r_fg, b_fg)
    excess = np.maximum(0.0, min_rb - g_fg - 14.0)
    r_fg = np.clip(r_fg - excess * 0.65, 0.0, 255.0)
    b_fg = np.clip(b_fg - excess * 0.85, 0.0, 255.0)
    out_rgb[semi, 0] = r_fg
    out_rgb[semi, 1] = g_fg
    out_rgb[semi, 2] = b_fg

rim = edge_zone & (~semi) & (alpha >= 0.995) & (m > 18.0) & (rb_diff < 70.0)
if np.any(rim):
    min_rb = np.minimum(out_rgb[rim, 0], out_rgb[rim, 2])
    excess = np.maximum(0.0, min_rb - out_rgb[rim, 1] - 14.0)
    out_rgb[rim, 0] = np.clip(out_rgb[rim, 0] - excess * 0.6, 0.0, 255.0)
    out_rgb[rim, 2] = np.clip(out_rgb[rim, 2] - excess * 0.75, 0.0, 255.0)

# 2. Deterministic untouched-jacket / body leak punch-out (boundary-connected so interior hand/cuff highlights stay safe!)
fg_init = alpha > 0.06
diff_pose_ref = np.linalg.norm(pose_rgb - ref_rgb, axis=2)
diff_iso_ref = np.linalg.norm(out_rgb - ref_rgb, axis=2)

# Candidate leak pixels: pixel lies on untouched torso/jacket/lapel/strap/head AND matches both Pass 1 & Pass 2
leak_candidate = fg_init & ref_opaque & (diff_pose_ref < 26.0) & (diff_iso_ref < 36.0)
if np.any(leak_candidate):
    # Seed BFS only from leak candidates touching the exterior of fg_init so interior white-on-white pixels are protected
    exterior = ~fg_init
    seeds = leak_candidate & dilate_bool(exterior, 2)
    punched = np.zeros_like(leak_candidate)
    q = deque()
    sy, sx = np.where(seeds)
    for y, x in zip(sy.tolist(), sx.tolist()):
        punched[y, x] = True
        q.append((y, x))
    while q:
        cy, cx = q.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < ch and 0 <= nx < cw and leak_candidate[ny, nx] and not punched[ny, nx]:
                punched[ny, nx] = True
                q.append((ny, nx))
    # Soften 1px seam next to punched jacket lapel boundary
    punched_rim = dilate_bool(punched, 1) & (~punched) & fg_init
    alpha[punched] = 0.0
    alpha[punched_rim] *= 0.55

# 3. Remove tiny floating dust blobs (< 60 px) outside main foreground components
fg_mask = alpha > 0.06
visited = np.zeros_like(fg_mask)
H, W = fg_mask.shape
for y in range(H):
    xs_row = np.where(fg_mask[y] & (~visited[y]))[0]
    for x in xs_row.tolist():
        if visited[y, x]:
            continue
        comp = []
        q = deque([(y, x)])
        visited[y, x] = True
        while q:
            cy, cx = q.popleft()
            comp.append((cy, cx))
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < H and 0 <= nx < W and fg_mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    q.append((ny, nx))
        if len(comp) < 60:
            for cy, cx in comp:
                alpha[cy, cx] = 0.0

alpha_u8 = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)
fg_final = alpha_u8 > 14
ys, xs = np.where(fg_final)
if ys.size < 64:
    raise RuntimeError("抠像后未检测到有效的手部/道具前景像素，请重试或换一个描述词。")

pad = 4
x0 = max(0, int(xs.min()) - pad)
y0 = max(0, int(ys.min()) - pad)
x1 = min(cw, int(xs.max()) + 1 + pad)
y1 = min(ch, int(ys.max()) + 1 + pad)

rgba = np.dstack([
    np.clip(np.round(out_rgb), 0, 255).astype(np.uint8),
    alpha_u8,
])
cropped = Image.fromarray(rgba[y0:y1, x0:x1], mode="RGBA")
cropped.save(out_path, "PNG")

fg_ratio = float(fg_final.mean())
print(json.dumps({
    "x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0,
    "fgRatio": round(fg_ratio, 4),
}))
`;

function sanitizeLabel(raw, fallback) {
  const t = String(raw || '').trim();
  return t ? t.slice(0, 24) : fallback;
}

export async function generateHandSwapPart({
  modelDir,
  modelId,
  prompt,
  label,
  side = 'both',
  apiKey,
  apiUrl,
  tmpDir,
}) {
  const rigPath = path.join(modelDir, 'rig.json');
  if (!fs.existsSync(rigPath)) {
    throw new Error(`未找到模型配置: ${rigPath}`);
  }
  const rigRaw = fs.readFileSync(rigPath, 'utf-8');
  const rig = JSON.parse(rigRaw);
  const cw = Math.max(1, Math.round(rig.canvasWidth || 876));
  const ch = Math.max(1, Math.round(rig.canvasHeight || 1168));

  const validSide = side === 'left' || side === 'right' || side === 'both' ? side : 'both';
  const cleanPrompt = String(prompt || '').trim();
  const displayLabel = sanitizeLabel(
    label || cleanPrompt.replace(/[，。！？,.!?]/g, ' ').trim().slice(0, 12),
    validSide === 'left' ? '自定义左手' : validSide === 'right' ? '自定义右手' : '自定义双手'
  );

  const workDir = tmpDir || path.join(modelDir, '.hand_swap_tmp');
  fs.mkdirSync(workDir, { recursive: true });
  const runTag = `${Date.now()}_${crypto.randomBytes(2).toString('hex')}`;
  const refFullPath = path.join(workDir, `ref_full_${runTag}.png`);
  const refNoArmsPath = path.join(workDir, `ref_no_arms_${runTag}.png`);
  const poseFullPath = path.join(workDir, `pose_full_${runTag}.png`);
  const rawIsoPath = path.join(workDir, `raw_iso_${runTag}.png`);

  const partsDir = path.join(modelDir, 'parts');
  fs.mkdirSync(partsDir, { recursive: true });
  const partId = `hand_swap_${validSide}_${runTag}`;
  const fileName = `${partId}.png`;
  const finalPngPath = path.join(partsDir, fileName);

  const prevKey = process.env.NB3_API_KEY;
  const prevUrl = process.env.NB3_API_URL;

  try {
    // 1. Build clean neutral full-character reference + non-arm body reference
    const refInfoRaw = await runPythonScript(COMPOSITE_REFS_PY, [
      modelDir,
      refFullPath,
      refNoArmsPath,
      validSide,
    ]);
    const refInfo = JSON.parse(refInfoRaw);

    if (apiKey) process.env.NB3_API_KEY = apiKey;
    if (apiUrl) process.env.NB3_API_URL = apiUrl;

    const layoutHint =
      `VERTICAL PLACEMENT ANCHOR: Place the main hands/prop center around the UPPER CHEST (${Math.max(30, Math.min(44, refInfo.chestYPct || 38))}% down from the top of the canvas, right over the upper chest / collarbone area, well ABOVE the belly/waist at 55%).`;

    // 2. Pass 1: In-context full-character pose edit (preserves exact jacket/lapels/straps & anchors chest height!)
    const pass1Prompt = buildInContextPosePrompt({
      side: validSide,
      prompt: cleanPrompt,
      layoutHint,
    });
    const pass1Res = await callNb3({
      mode: 'img2img',
      imagePath: refFullPath,
      prompt: pass1Prompt,
      aspectRatio: '3:4',
      imageSize: '2K',
      retries: 3,
    });
    fs.writeFileSync(poseFullPath, pass1Res.buffer);

    // 3. Pass 2: Pixel-locked isolation of ONLY the visible new arm(s) + hand(s) + prop onto #FF00FF
    const pass2Prompt = buildIsolationPrompt({
      side: validSide,
      prompt: cleanPrompt,
    });
    const pass2Res = await callNb3({
      mode: 'img2img',
      imagePath: poseFullPath,
      prompt: pass2Prompt,
      aspectRatio: '3:4',
      imageSize: '2K',
      retries: 3,
    });
    fs.writeFileSync(rawIsoPath, pass2Res.buffer);

    // 4. Deterministic chroma-key #FF00FF despill + untouched jacket/lapel leak punch-out + tight crop
    const cropOut = await runPythonScript(MATTE_AND_CROP_PY, [
      rawIsoPath,
      poseFullPath,
      refNoArmsPath,
      finalPngPath,
      String(cw),
      String(ch),
    ]);
    const crop = JSON.parse(cropOut);

    // 5. Smart Z-order:
    //    - If hands/prop stay below the chin/face, place right ABOVE torso/jacket/camera_strap
    //      and BELOW face/side-hair so falling hair strands & chin stay naturally in front.
    //    - If hands/prop rise into the face/cheek/chin zone (mic, peace sign near cheek), place above hair_bangs.
    const risesNearFace = crop.y < (refInfo.faceBottom || Math.round(ch * 0.3)) - 12;
    const zIndex = risesNearFace
      ? Math.round((refInfo.maxZ || 48) + 4)
      : Number(
          Math.min(
            (refInfo.faceZ || 19) - 0.5,
            (refInfo.torsoMaxZ || 14) + 0.5
          ).toFixed(2)
        );

    const src = `/api/models/${encodeURIComponent(modelId)}/files/parts/${fileName}`;
    const deformerId = `D_swap_${partId}`;

    const newPart = {
      id: partId,
      name: `道具 · ${displayLabel}`,
      nameZh: `道具 · ${displayLabel}`,
      group: 'accessory',
      src,
      zIndex,
      bounds: { x: crop.x, y: crop.y, w: crop.w, h: crop.h },
      pivot: [
        Number(((crop.x + crop.w * 0.5) / cw).toFixed(4)),
        Number(((crop.y + crop.h * 0.35) / ch).toFixed(4)),
      ],
      meshCols: 8,
      meshRows: 8,
      visible: false,
      opacity: 1,
      handSwap: {
        side: validSide,
        label: displayLabel,
        prompt: cleanPrompt,
        deformerId,
        createdAt: new Date().toISOString(),
      },
    };

    // Parent a dedicated RotationDeformer (`D_swap_<partId>`) under spine/chest so props naturally inherit torso breathing & sway.
    let torsoDeformerId = null;
    if (rig.deformerTree && Array.isArray(rig.deformerTree.deformers)) {
      const defIds = new Set(rig.deformerTree.deformers.map((d) => d.id));
      if (defIds.has('D_spine_chest')) torsoDeformerId = 'D_spine_chest';
      else if (defIds.has('D_body_sway')) torsoDeformerId = 'D_body_sway';
      else if (defIds.has('D_body_offset')) torsoDeformerId = 'D_body_offset';
    }

    const pivotPx = [
      Number((crop.x + crop.w * 0.5).toFixed(2)),
      Number((crop.y + crop.h * 0.35).toFixed(2)),
    ];

    const newDeformer = {
      id: deformerId,
      name: `道具 · ${displayLabel}`,
      nameZh: `道具 · ${displayLabel}`,
      type: 'rotation',
      parentId: torsoDeformerId,
      origin: pivotPx,
      bindings: [],
    };

    const newArtMesh = {
      partId,
      parentDeformerId: deformerId,
      baseDrawOrder: zIndex,
      pivot: pivotPx,
      bindings: [],
    };

    // 6. Persist atomically into rig.json (with .bak backup)
    fs.writeFileSync(`${rigPath}.bak`, rigRaw, 'utf-8');
    rig.parts = [...(rig.parts || []), newPart];
    if (rig.deformerTree && Array.isArray(rig.deformerTree.deformers)) {
      rig.deformerTree.deformers = [
        ...rig.deformerTree.deformers.filter((d) => d.id !== deformerId),
        newDeformer,
      ];
    }
    if (rig.deformerTree && Array.isArray(rig.deformerTree.artMeshes)) {
      rig.deformerTree.artMeshes = [
        ...rig.deformerTree.artMeshes.filter((m) => m.partId !== partId),
        newArtMesh,
      ];
    }
    const tmpRigPath = `${rigPath}.tmp.${process.pid}`;
    fs.writeFileSync(tmpRigPath, JSON.stringify(rig, null, 2), 'utf-8');
    fs.renameSync(tmpRigPath, rigPath);

    return {
      part: newPart,
      artMesh: newArtMesh,
      deformer: newDeformer,
      fgRatio: crop.fgRatio,
      imageUrl: `/api/models/${encodeURIComponent(modelId)}/files/parts/${fileName}`,
    };
  } finally {
    for (const p of [refFullPath, refNoArmsPath, poseFullPath, rawIsoPath]) {
      try {
        if (fs.existsSync(p)) fs.unlinkSync(p);
      } catch {
        // ignore cleanup failure
      }
    }
    if (prevKey === undefined) delete process.env.NB3_API_KEY;
    else process.env.NB3_API_KEY = prevKey;
    if (prevUrl === undefined) delete process.env.NB3_API_URL;
    else process.env.NB3_API_URL = prevUrl;
  }
}

export function deleteHandSwapPart({ modelDir, partId }) {
  if (!partId || !partId.startsWith('hand_swap_')) {
    throw new Error('仅允许删除 AI 生成的换手图层 (hand_swap_*)。');
  }
  const rigPath = path.join(modelDir, 'rig.json');
  if (!fs.existsSync(rigPath)) {
    throw new Error('Model rig.json not found');
  }
  const rigRaw = fs.readFileSync(rigPath, 'utf-8');
  const rig = JSON.parse(rigRaw);
  const target = (rig.parts || []).find((p) => p.id === partId);
  if (!target) {
    throw new Error(`未找到换手部件: ${partId}`);
  }

  const deformerId = target.handSwap?.deformerId || `D_swap_${partId}`;
  fs.writeFileSync(`${rigPath}.bak`, rigRaw, 'utf-8');
  rig.parts = (rig.parts || []).filter((p) => p.id !== partId);
  if (rig.deformerTree && Array.isArray(rig.deformerTree.deformers)) {
    rig.deformerTree.deformers = rig.deformerTree.deformers.filter((d) => d.id !== deformerId);
  }
  if (rig.deformerTree && Array.isArray(rig.deformerTree.artMeshes)) {
    rig.deformerTree.artMeshes = rig.deformerTree.artMeshes.filter((m) => m.partId !== partId);
  }
  const tmpRigPath = `${rigPath}.tmp.${process.pid}`;
  fs.writeFileSync(tmpRigPath, JSON.stringify(rig, null, 2), 'utf-8');
  fs.renameSync(tmpRigPath, rigPath);

  const fileName = path.basename(target.src || `${partId}.png`);
  const pngPath = path.resolve(modelDir, 'parts', fileName);
  if (pngPath.startsWith(path.resolve(modelDir, 'parts') + path.sep) && fs.existsSync(pngPath)) {
    fs.unlinkSync(pngPath);
  }
  return { ok: true, partId };
}
