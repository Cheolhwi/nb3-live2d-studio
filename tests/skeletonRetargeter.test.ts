import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { compileAutoDeformerTree } from '../src/engine/autoRigCompiler';
import {
  evaluateDeformerStates,
  transformPointThroughChain,
} from '../src/engine/deformerEvaluator';
import { Live2DMotionPlayer } from '../src/engine/motionPlayer';
import {
  SMPL22_JOINT_NAMES,
  SOMASKEL30_JOINT_NAMES,
  evaluateBoneOverrideTracks,
  getJointWorldPos,
  parseBvh,
  parseKimodoJson,
  resolveCanonicalUpperJoints,
  retargetSkeletonToMotionClip,
} from '../src/engine/skeletonRetargeter';
import type { MotionClip, MotionKeyframe, ParamId, RigManifest } from '../src/types/live2d';
import { createDefaultParams } from '../src/types/live2d';

interface TestResult {
  name: string;
  passed: boolean;
  detail: string;
}

const results: TestResult[] = [];
const DEG_TO_RAD = Math.PI / 180;
const RAD_TO_DEG = 180 / Math.PI;

function assert(cond: boolean, message: string): void {
  if (!cond) throw new Error(message);
}

function assertClose(actual: number, expected: number, tol: number, label: string): void {
  const err = Math.abs(actual - expected);
  if (!Number.isFinite(err) || err > tol) {
    throw new Error(
      `${label}: expected ${expected}, got ${actual} (err=${err.toExponential(3)} > tol=${tol.toExponential(3)})`
    );
  }
}

function runTest(name: string, fn: () => string | void): void {
  try {
    const detail = fn() ?? 'ok';
    results.push({ name, passed: true, detail });
  } catch (err) {
    results.push({
      name,
      passed: false,
      detail: err instanceof Error ? err.message : String(err),
    });
  }
}

function sampleLinear(keyframes: readonly MotionKeyframe[], t: number): number {
  const n = keyframes.length;
  if (n === 0) return 0;
  if (n === 1 || t <= keyframes[0].t) return keyframes[0].v;
  if (t >= keyframes[n - 1].t) return keyframes[n - 1].v;
  for (let i = 0; i < n - 1; i++) {
    const k0 = keyframes[i];
    const k1 = keyframes[i + 1];
    if (t <= k1.t) {
      const span = k1.t - k0.t;
      if (span <= 1e-9) return k1.v;
      return k0.v + (k1.v - k0.v) * ((t - k0.t) / span);
    }
  }
  return keyframes[n - 1].v;
}

function sampleClipParam(clip: MotionClip, param: ParamId, t: number): number {
  const tr = clip.tracks.find((x) => x.param === param);
  assert(Boolean(tr), `Missing track ${param}`);
  return sampleLinear(tr!.keyframes, t);
}

function wrapDeg(deg: number): number {
  let a = ((deg + 180) % 360 + 360) % 360 - 180;
  if (a === -180) a = 180;
  return a;
}

function loadDefaultManifest(): RigManifest {
  const rigPath = resolve(process.cwd(), 'public/model/rig.json');
  return JSON.parse(readFileSync(rigPath, 'utf8')) as RigManifest;
}

/**
 * Builds a synthetic multi-frame upper-body BVH with arbitrary Euler order.
 * Hierarchy (Y-up right-handed, facing +Z):
 *   Hips -> Spine -> Chest -> Neck -> Head -> End Site
 *                    Chest -> LeftShoulder -> LeftArm -> LeftForeArm -> LeftHand -> End Site
 *                    Chest -> RightShoulder -> RightArm -> RightForeArm -> RightHand -> End Site
 *
 * Rest pose is a clean frontal A-pose:
 *   - Right arm points down-left (-X, -Y)
 *   - Left arm points down-right (+X, -Y)
 */
interface SyntheticFrameSpec {
  hipsPos?: [number, number, number];
  hipsRot?: [number, number, number]; // [rx, ry, rz] degrees
  spineRot?: [number, number, number];
  chestRot?: [number, number, number];
  neckRot?: [number, number, number];
  headRot?: [number, number, number];
  leftArmRot?: [number, number, number];
  leftForearmRot?: [number, number, number];
  rightArmRot?: [number, number, number];
  rightForearmRot?: [number, number, number];
}

function buildSyntheticUpperBodyBvh(
  frames: SyntheticFrameSpec[],
  eulerOrder: 'ZXY' | 'XYZ' | 'YXZ' = 'ZXY',
  fps = 30
): string {
  const orderTokens = eulerOrder.split('').map((ax) => `${ax}rotation`).join(' ');
  const pickRot = (rot: [number, number, number] = [0, 0, 0]): number[] => {
    const map: Record<string, number> = { X: rot[0], Y: rot[1], Z: rot[2] };
    return eulerOrder.split('').map((ax) => map[ax]);
  };

  // A-pose arm offsets: right arm ~106 deg in screen coords (-x, -y in Y-up), left arm ~74 deg (+x, -y)
  const rUpperOff = [-0.083, -0.288, 0]; // len = 0.30, atan2(+0.288, -0.083) = 106.07 deg
  const rForeOff = [-0.105, -0.227, 0];  // len = 0.25, atan2(+0.227, -0.105) = 114.82 deg
  const lUpperOff = [0.083, -0.288, 0];  // len = 0.30, atan2(+0.288, +0.083) = 73.93 deg
  const lForeOff = [0.105, -0.227, 0];   // len = 0.25, atan2(+0.227, +0.105) = 65.18 deg

  const header = `HIERARCHY
ROOT Hips
{
  OFFSET 0.0 0.0 0.0
  CHANNELS 6 Xposition Yposition Zposition ${orderTokens}
  JOINT Spine
  {
    OFFSET 0.0 0.18 0.0
    CHANNELS 3 ${orderTokens}
    JOINT Chest
    {
      OFFSET 0.0 0.22 0.0
      CHANNELS 3 ${orderTokens}
      JOINT Neck
      {
        OFFSET 0.0 0.14 0.0
        CHANNELS 3 ${orderTokens}
        JOINT Head
        {
          OFFSET 0.0 0.10 0.0
          CHANNELS 3 ${orderTokens}
          End Site
          {
            OFFSET 0.0 0.16 0.0
          }
        }
      }
      JOINT LeftShoulder
      {
        OFFSET 0.06 0.10 0.0
        CHANNELS 3 ${orderTokens}
        JOINT LeftArm
        {
          OFFSET 0.12 0.0 0.0
          CHANNELS 3 ${orderTokens}
          JOINT LeftForeArm
          {
            OFFSET ${lUpperOff[0]} ${lUpperOff[1]} ${lUpperOff[2]}
            CHANNELS 3 ${orderTokens}
            JOINT LeftHand
            {
              OFFSET ${lForeOff[0]} ${lForeOff[1]} ${lForeOff[2]}
              CHANNELS 3 ${orderTokens}
              End Site
              {
                OFFSET 0.03 -0.08 0.0
              }
            }
          }
        }
      }
      JOINT RightShoulder
      {
        OFFSET -0.06 0.10 0.0
        CHANNELS 3 ${orderTokens}
        JOINT RightArm
        {
          OFFSET -0.12 0.0 0.0
          CHANNELS 3 ${orderTokens}
          JOINT RightForeArm
          {
            OFFSET ${rUpperOff[0]} ${rUpperOff[1]} ${rUpperOff[2]}
            CHANNELS 3 ${orderTokens}
            JOINT RightHand
            {
              OFFSET ${rForeOff[0]} ${rForeOff[1]} ${rForeOff[2]}
              CHANNELS 3 ${orderTokens}
              End Site
              {
                OFFSET -0.03 -0.08 0.0
              }
            }
          }
        }
      }
    }
  }
}
MOTION
Frames: ${frames.length}
Frame Time: ${(1 / fps).toFixed(8)}
`;

  const rows: string[] = [];
  for (const fr of frames) {
    const hp = fr.hipsPos ?? [0, 1.0, 0];
    const row = [
      hp[0], hp[1], hp[2],
      ...pickRot(fr.hipsRot),
      ...pickRot(fr.spineRot),
      ...pickRot(fr.chestRot),
      ...pickRot(fr.neckRot),
      ...pickRot(fr.headRot),
      ...pickRot([0, 0, 0]), // LeftShoulder
      ...pickRot(fr.leftArmRot),
      ...pickRot(fr.leftForearmRot),
      ...pickRot([0, 0, 0]), // LeftHand
      ...pickRot([0, 0, 0]), // RightShoulder
      ...pickRot(fr.rightArmRot),
      ...pickRot(fr.rightForearmRot),
      ...pickRot([0, 0, 0]), // RightHand
    ];
    rows.push(row.map((v) => v.toFixed(6)).join(' '));
  }

  return header + rows.join('\n') + '\n';
}

// Helper to verify analytic 3D rotation for R_z * R_x * R_y
function rotVecZXY(v: [number, number, number], rxDeg: number, ryDeg: number, rzDeg: number): [number, number, number] {
  const rx = rxDeg * DEG_TO_RAD;
  const ry = ryDeg * DEG_TO_RAD;
  const rz = rzDeg * DEG_TO_RAD;
  // Apply Y first, then X, then Z (intrinsic Z-X'-Y'' = Rz * Rx * Ry * v)
  const cy = Math.cos(ry), sy = Math.sin(ry);
  const x1 = cy * v[0] + sy * v[2];
  const y1 = v[1];
  const z1 = -sy * v[0] + cy * v[2];

  const cx = Math.cos(rx), sx = Math.sin(rx);
  const x2 = x1;
  const y2 = cx * y1 - sx * z1;
  const z2 = sx * y1 + cx * z1;

  const cz = Math.cos(rz), sz = Math.sin(rz);
  return [
    cz * x2 - sz * y2,
    sz * x2 + cz * y2,
    z2,
  ];
}

// ===========================================================================
// Test 1: Multi-frame synthetic BVH exact FK + arbitrary Euler channel orders
// ===========================================================================
runTest('parseBvh computes exact 3D FK world positions across ZXY and XYZ Euler orders', () => {
  const frames: SyntheticFrameSpec[] = [
    { hipsPos: [0, 1.0, 0] },
    {
      hipsPos: [0.05, 1.08, 0],
      chestRot: [0, 0, -10], // lean clockwise on screen (+10° roll)
      headRot: [12, 20, -8], // pitch down 12°, yaw right +20°, roll clockwise +8°
      rightArmRot: [0, 0, -74], // raise right upper arm horizontally left (106 + 74 = 180°)
      rightForearmRot: [0, 0, -80], // bend right forearm upward for waving
      leftArmRot: [25, 0, 45], // lift & reach left arm forward
    },
    {
      hipsPos: [0, 1.0, 0],
      rightArmRot: [0, 0, -90],
      rightForearmRot: [0, 0, -45],
    },
  ];

  const bvhZXY = buildSyntheticUpperBodyBvh(frames, 'ZXY', 30);
  const seqZXY = parseBvh(bvhZXY, 'WaveLeanHead');

  assert(seqZXY.sourceFormat === 'bvh', 'sourceFormat should be bvh');
  assertClose(seqZXY.fps, 30, 1e-3, 'fps');
  assert(seqZXY.framesWorldPos.length === 3, 'frame count should be 3');
  assert(seqZXY.framesWorldRot?.length === 3, 'world rotations populated');

  const joints = resolveCanonicalUpperJoints(seqZXY.jointNames);
  assert(joints.pelvis >= 0 && joints.chest >= 0 && joints.neck >= 0 && joints.head >= 0, 'torso/head resolved');
  assert(joints.rightShoulder >= 0 && joints.rightElbow >= 0 && joints.rightWrist >= 0, 'right arm resolved');
  assert(joints.leftShoulder >= 0 && joints.leftElbow >= 0 && joints.leftWrist >= 0, 'left arm resolved');

  // Frame 0 rest positions: Chest at (0, 1.40, 0), RightArm at (-0.18, 1.50, 0)
  const chest0 = getJointWorldPos(seqZXY, 0, joints.chest);
  assertClose(chest0[0], 0, 1e-5, 'chest0.x');
  assertClose(chest0[1], 1.4, 1e-5, 'chest0.y');
  assertClose(chest0[2], 0, 1e-5, 'chest0.z');

  const rSh0 = getJointWorldPos(seqZXY, 0, joints.rightShoulder);
  assertClose(rSh0[0], -0.18, 1e-5, 'rSh0.x');
  assertClose(rSh0[1], 1.5, 1e-5, 'rSh0.y');

  // Frame 1 exact analytical FK check:
  // Hips = (0.05, 1.08, 0) -> Spine = (0.05, 1.26, 0) -> Chest = (0.05, 1.48, 0), rotZ = -10°
  const chest1 = getJointWorldPos(seqZXY, 1, joints.chest);
  assertClose(chest1[0], 0.05, 1e-5, 'chest1.x');
  assertClose(chest1[1], 1.48, 1e-5, 'chest1.y');

  // RightArm relative to Chest: (-0.18, 0.10, 0) rotated by Chest Z=-10°
  const rShOffRot = rotVecZXY([-0.18, 0.10, 0], 0, 0, -10);
  const rSh1 = getJointWorldPos(seqZXY, 1, joints.rightShoulder);
  assertClose(rSh1[0], chest1[0] + rShOffRot[0], 1e-4, 'rSh1.x');
  assertClose(rSh1[1], chest1[1] + rShOffRot[1], 1e-4, 'rSh1.y');
  assertClose(rSh1[2], chest1[2] + rShOffRot[2], 1e-4, 'rSh1.z');

  // RightForeArm (elbow) relative to RightArm: (-0.083, -0.288, 0) rotated by Z = (-10 - 74) = -84°
  const rElOffRot = rotVecZXY([-0.083, -0.288, 0], 0, 0, -84);
  const rEl1 = getJointWorldPos(seqZXY, 1, joints.rightElbow);
  assertClose(rEl1[0], rSh1[0] + rElOffRot[0], 1e-4, 'rEl1.x');
  assertClose(rEl1[1], rSh1[1] + rElOffRot[1], 1e-4, 'rEl1.y');
  assertClose(rEl1[2], rSh1[2] + rElOffRot[2], 1e-4, 'rEl1.z');

  // Verify XYZ Euler order produces different (exact XYZ) 3D result when X & Z are both non-zero
  const bvhXYZ = buildSyntheticUpperBodyBvh(frames, 'XYZ', 30);
  const seqXYZ = parseBvh(bvhXYZ, 'WaveXYZ');
  const lElZXY = getJointWorldPos(seqZXY, 1, joints.leftElbow);
  const lElXYZ = getJointWorldPos(seqXYZ, 1, joints.leftElbow);
  // In XYZ order on LeftArm [25, 0, 45], R_x(25) * R_z(45) * (0.083, -0.288, 0)
  // vs ZXY order R_z(45) * R_x(25) * (0.083, -0.288, 0) must differ in Z!
  const diffZ = Math.abs(lElZXY[2] - lElXYZ[2]);
  assert(diffZ > 0.02, `Expected XYZ vs ZXY order distinction in Z, got diff=${diffZ}`);

  return `joints=${seqZXY.jointNames.length}, FK err < 1e-4, ZXY-vs-XYZ deltaZ=${diffZ.toFixed(4)}m`;
});

// ===========================================================================
// Test 2: Full BVH Retarget + ZERO double-rotation verification on real rig
// ===========================================================================
runTest('retargetSkeletonToMotionClip on waving+leaning+head-turn BVH has ZERO double-rotation on real rig', () => {
  const manifest = loadDefaultManifest();
  const tree = compileAutoDeformerTree(manifest);

  // Build 16-frame waving + leaning + head-turn BVH
  const frames: SyntheticFrameSpec[] = [];
  for (let i = 0; i <= 15; i++) {
    const phase = i / 15;
    const wave = Math.sin(phase * Math.PI * 2);
    const lift = Math.sin(phase * Math.PI);
    frames.push({
      hipsPos: [0.04 * Math.sin(phase * Math.PI), 1.0 + 0.06 * lift, 0],
      chestRot: [0, 6 * Math.sin(phase * Math.PI), -8 * lift],
      headRot: [-10 * lift, 22 * Math.sin(phase * Math.PI), -6 * lift],
      rightArmRot: [0, 0, -78 * lift], // raises right arm horizontally out & slightly up
      rightForearmRot: [0, 0, -(75 + 20 * wave) * lift], // waves right forearm up & down
      leftArmRot: [0, 0, 28 * lift], // subtle counter-swing left arm
      leftForearmRot: [0, 0, 35 * lift],
    });
  }

  const bvhText = buildSyntheticUpperBodyBvh(frames, 'ZXY', 30);
  const seq = parseBvh(bvhText, 'Cheerful Wave');
  const clip = retargetSkeletonToMotionClip(seq, manifest, { simplify: false });

  assert(clip.sourceFormat === 'bvh', 'clip.sourceFormat === bvh');
  assert(Boolean(clip.boneOverrideTracks && clip.boneOverrideTracks.length > 0), 'boneOverrideTracks present');

  // Verify arm boneOverrideTracks explicitly use mode: 'override'
  for (const boneId of ['D_armR_upper', 'D_armR_forearm', 'D_armL_upper', 'D_armL_forearm']) {
    const tr = clip.boneOverrideTracks!.find(
      (x) => x.deformerId === boneId && x.channel === 'angleDeg'
    );
    assert(Boolean(tr), `Missing boneOverrideTrack for ${boneId}.angleDeg`);
    assert(tr!.mode === 'override', `${boneId}.angleDeg must use mode: 'override' to prevent double-rotation`);
  }

  const joints = resolveCanonicalUpperJoints(seq.jointNames);
  const W = manifest.canvasWidth;
  const H = manifest.canvasHeight;
  const rRig = manifest.armJoints!.R!;
  const shRest: [number, number] = [rRig.shoulder[0] * W, rRig.shoulder[1] * H];
  const elRest: [number, number] = [rRig.elbow[0] * W, rRig.elbow[1] * H];
  const wrRest: [number, number] = [rRig.wrist[0] * W, rRig.wrist[1] * H];

  let maxDoubleRotErr = 0;
  let maxUpperWorldAngleErr = 0;
  let maxForearmWorldAngleErr = 0;
  let peakParamArmR = 0;
  let peakParamArmRBend = 0;
  let peakAngleX = 0;
  let peakAngleY = 0;

  for (let f = 0; f < frames.length; f++) {
    const t = f / seq.fps;
    const frameParams = createDefaultParams();
    for (const tr of clip.tracks) {
      frameParams[tr.param] = sampleLinear(tr.keyframes, t);
    }
    const boneOverrides = evaluateBoneOverrideTracks(clip.boneOverrideTracks, t);
    const evalTree = evaluateDeformerStates(tree, frameParams, boneOverrides);

    peakParamArmR = Math.max(peakParamArmR, frameParams.ParamArmR);
    peakParamArmRBend = Math.max(peakParamArmRBend, frameParams.ParamArmRBend);
    peakAngleX = Math.max(peakAngleX, frameParams.ParamAngleX);
    peakAngleY = Math.max(peakAngleY, frameParams.ParamAngleY);

    // 1) Mathematical proof of ZERO double-rotation:
    // Even though ParamArmR / ParamArmRBend are non-zero (driving hand supination & sleeve crease),
    // the evaluated deformer angleDeg MUST equal boneOverride.angleDeg (NOT keyform + override)!
    for (const boneId of ['D_armR_upper', 'D_armR_forearm', 'D_armL_upper', 'D_armL_forearm']) {
      const state = evalTree.states.get(boneId);
      assert(state && state.type === 'rotation', `${boneId} must be rotation deformer`);
      const ovAngle = boneOverrides[boneId]?.angleDeg;
      assert(typeof ovAngle === 'number', `override angleDeg defined for ${boneId}`);
      const err = Math.abs(state.angleDeg - ovAngle!);
      if (err > maxDoubleRotErr) maxDoubleRotErr = err;
      assertClose(state.angleDeg, ovAngle!, 1e-6, `frame ${f} ${boneId} zero double-rotation`);
    }

    // 2) Verify actual 2D world-space transformed arm vectors in deformerEvaluator match 3D BVH frontal projection!
    const upperState = evalTree.states.get('D_armR_upper')!;
    const forearmState = evalTree.states.get('D_armR_forearm')!;
    const upperChain = ['D_armR_upper', ...upperState.parentChain];
    const forearmChain = ['D_armR_forearm', ...forearmState.parentChain];

    const shWorld = transformPointThroughChain(shRest[0], shRest[1], upperChain, evalTree.states, evalTree.nodeMap);
    const elWorld = transformPointThroughChain(elRest[0], elRest[1], upperChain, evalTree.states, evalTree.nodeMap);
    const wrWorld = transformPointThroughChain(wrRest[0], wrRest[1], forearmChain, evalTree.states, evalTree.nodeMap);

    const rigUpperAngle = Math.atan2(elWorld.y - shWorld.y, elWorld.x - shWorld.x) * RAD_TO_DEG;
    const rigForearmAngle = Math.atan2(wrWorld.y - elWorld.y, wrWorld.x - elWorld.x) * RAD_TO_DEG;

    // 3D BVH frontal 2D target angles (+X right, +Y down = -3D_Y)
    const bvhSh = getJointWorldPos(seq, f, joints.rightShoulder);
    const bvhEl = getJointWorldPos(seq, f, joints.rightElbow);
    const bvhWr = getJointWorldPos(seq, f, joints.rightWrist);

    const bvhUpperAngle = Math.atan2(-(bvhEl[1] - bvhSh[1]), bvhEl[0] - bvhSh[0]) * RAD_TO_DEG;
    const bvhForearmAngle = Math.atan2(-(bvhWr[1] - bvhEl[1]), bvhWr[0] - bvhEl[0]) * RAD_TO_DEG;

    const uErr = Math.abs(wrapDeg(rigUpperAngle - bvhUpperAngle));
    const fErr = Math.abs(wrapDeg(rigForearmAngle - bvhForearmAngle));
    if (uErr > maxUpperWorldAngleErr) maxUpperWorldAngleErr = uErr;
    if (fErr > maxForearmWorldAngleErr) maxForearmWorldAngleErr = fErr;

    // Tolerance accounts for gentle D_body_sway warp on the shoulder/elbow cage (~1.5° max during lean)
    assert(uErr < 2.5, `frame ${f} upper arm world angle mismatch: rig=${rigUpperAngle.toFixed(2)}° vs bvh=${bvhUpperAngle.toFixed(2)}° (err=${uErr.toFixed(2)}°)`);
    assert(fErr < 2.5, `frame ${f} forearm world angle mismatch: rig=${rigForearmAngle.toFixed(2)}° vs bvh=${bvhForearmAngle.toFixed(2)}° (err=${fErr.toFixed(2)}°)`);
  }

  // Verify ParamArmR & ParamArmRBend actively drove hand supination / physics during wave peak
  assert(peakParamArmR > 0.85, `Expected ParamArmR > 0.85 during wave, got ${peakParamArmR}`);
  assert(peakParamArmRBend > 0.5, `Expected ParamArmRBend > 0.5 during wave, got ${peakParamArmRBend}`);
  // Verify head turn & pitch up (BVH ZXY headRot [-10, +22, -6] => exact world elevation ~6.95°, yaw ~22°+)
  assert(peakAngleX > 18 && peakAngleX <= 28, `Expected ParamAngleX in (18, 28], got ${peakAngleX}`);
  assert(peakAngleY > 6.5 && peakAngleY <= 28, `Expected ParamAngleY in (6.5, 28], got ${peakAngleY}`);

  // Also verify exact single-axis head yaw/pitch/roll fidelity with upright torso
  const pureHeadSeq = parseBvh(
    buildSyntheticUpperBodyBvh(
      [
        { hipsPos: [0, 1.0, 0] },
        { hipsPos: [0, 1.0, 0], headRot: [-15, 0, 0] }, // pure pitch up +15°
        { hipsPos: [0, 1.0, 0], headRot: [0, 20, 0] },  // pure yaw right +20°
        { hipsPos: [0, 1.0, 0], headRot: [0, 0, -12] }, // pure roll CW +12°
      ],
      'ZXY',
      30
    ),
    'Pure Head Axes'
  );
  const pureHeadClip = retargetSkeletonToMotionClip(pureHeadSeq, manifest, { simplify: false });
  assertClose(sampleClipParam(pureHeadClip, 'ParamAngleY', 1 / 30), 15, 0.05, 'pure head pitch +15°');
  assertClose(sampleClipParam(pureHeadClip, 'ParamAngleX', 2 / 30), 20, 0.05, 'pure head yaw +20°');
  assertClose(sampleClipParam(pureHeadClip, 'ParamAngleZ', 3 / 30), 12, 0.05, 'pure head roll +12°');

  return `maxDoubleRotErr=${maxDoubleRotErr.toExponential(1)}, maxUpperWorldErr=${maxUpperWorldAngleErr.toFixed(2)}°, maxForearmWorldErr=${maxForearmWorldAngleErr.toFixed(2)}°, peakArmR=${peakParamArmR.toFixed(2)}, peakHeadX=${peakAngleX.toFixed(1)}°`;
});

// ===========================================================================
// Test 3: Initial facing yaw invariance (180° rotated world BVH) & foreshortening clamp
// ===========================================================================
runTest('subject facing basis is yaw-invariant (180° rotated world) and clamps 2.5D foreshortening to [0.62, 1.0]', () => {
  // Same wave in standard +Z facing vs rotated 180° (-Z facing), plus direct forward punch toward camera
  const baseFrames: SyntheticFrameSpec[] = [
    { hipsPos: [0, 1.0, 0] },
    { hipsPos: [0, 1.0, 0], rightArmRot: [0, 0, -70], rightForearmRot: [0, 0, -60], headRot: [0, 18, 0] },
    { hipsPos: [0, 1.0, 0], rightArmRot: [-90, 0, 0], rightForearmRot: [0, 0, 0] }, // arm pointing almost straight toward camera (+Z)
  ];

  const rotatedFrames: SyntheticFrameSpec[] = baseFrames.map((f) => ({
    ...f,
    hipsRot: [0, 180, 0],
  }));

  const seqStd = parseBvh(buildSyntheticUpperBodyBvh(baseFrames, 'ZXY', 30), 'Std');
  const seqRot = parseBvh(buildSyntheticUpperBodyBvh(rotatedFrames, 'ZXY', 30), 'Rot180');

  const clipStd = retargetSkeletonToMotionClip(seqStd, null, { simplify: false });
  const clipRot = retargetSkeletonToMotionClip(seqRot, null, { simplify: false });

  // Frame 1 retargeted angles must match between 0° and 180° initial facing yaw!
  const t1 = 1 / 30;
  const ovStd1 = evaluateBoneOverrideTracks(clipStd.boneOverrideTracks, t1);
  const ovRot1 = evaluateBoneOverrideTracks(clipRot.boneOverrideTracks, t1);
  assertClose(ovRot1.D_armR_upper.angleDeg!, ovStd1.D_armR_upper.angleDeg!, 0.1, '180° yaw-invariant D_armR_upper');
  assertClose(ovRot1.D_armR_forearm.angleDeg!, ovStd1.D_armR_forearm.angleDeg!, 0.1, '180° yaw-invariant D_armR_forearm');
  assertClose(
    sampleClipParam(clipRot, 'ParamAngleX', t1),
    sampleClipParam(clipStd, 'ParamAngleX', t1),
    0.1,
    '180° yaw-invariant ParamAngleX'
  );

  // Frame 2: arm points straight along +Z toward camera -> foreshortening must clamp cleanly to 0.62 with 0 NaNs
  const t2 = 2 / 30;
  const ovStd2 = evaluateBoneOverrideTracks(clipStd.boneOverrideTracks, t2);
  assert(Number.isFinite(ovStd2.D_armR_upper.angleDeg!), 'finite upper angle on Z-axis punch');
  assert(Number.isFinite(ovStd2.D_armR_upper.scaleX!), 'finite upper scaleX on Z-axis punch');
  assertClose(ovStd2.D_armR_upper.scaleX!, 0.62, 0.02, 'foreshortening clamped at 0.62');
  assertClose(ovStd2.D_armR_upper.scaleY!, 0.62, 0.02, 'foreshortening scaleY clamped at 0.62');

  return `yaw180 diff < 0.1°, Z-punch foreshortenScale=${ovStd2.D_armR_upper.scaleX!.toFixed(3)}`;
});

// ===========================================================================
// Test 4: Kimodo posed_joints JSON (smpl22 & somaskel30) + aliases + safety bounds
// ===========================================================================
function makeSmpl22Frame(phase: number): number[][] {
  // Extreme synthetic motion: strong torso yaw, head pitch/roll, high jump, arms waving & punching Z
  const yawRad = 0.7 * Math.sin(phase * Math.PI * 2); // ~40° (must clamp to ±15° body)
  const cy = Math.cos(yawRad);
  const sy = Math.sin(yawRad);
  const bounce = 0.25 * Math.sin(phase * Math.PI * 2);
  const leanX = 0.14 * Math.sin(phase * Math.PI);

  const rotY = (x: number, y: number, z: number): [number, number, number] => [
    cy * x + sy * z,
    y,
    -sy * x + cy * z,
  ];

  const pelvis: [number, number, number] = [0, 0.95 + bounce, 0];
  const spine1: [number, number, number] = [leanX * 0.3, pelvis[1] + 0.12, 0];
  const spine2: [number, number, number] = [leanX * 0.65, pelvis[1] + 0.25, 0];
  const spine3: [number, number, number] = [leanX, pelvis[1] + 0.40, 0];
  const neck: [number, number, number] = [leanX * 1.1, pelvis[1] + 0.52, 0.02 * Math.sin(phase * 4)];
  const head: [number, number, number] = [
    neck[0] + 0.04 * Math.sin(phase * 3),
    neck[1] + 0.14,
    neck[2] + 0.09 * Math.cos(phase * 2),
  ];

  const [lShDx, lShDy, lShDz] = rotY(0.18, 0.02, 0);
  const [rShDx, rShDy, rShDz] = rotY(-0.18, 0.02, 0);
  const lCollar: [number, number, number] = [spine3[0] + lShDx * 0.4, spine3[1] + 0.04, spine3[2] + lShDz * 0.4];
  const rCollar: [number, number, number] = [spine3[0] + rShDx * 0.4, spine3[1] + 0.04, spine3[2] + rShDz * 0.4];
  const lShoulder: [number, number, number] = [spine3[0] + lShDx, spine3[1] + lShDy, spine3[2] + lShDz];
  const rShoulder: [number, number, number] = [spine3[0] + rShDx, spine3[1] + rShDy, spine3[2] + rShDz];

  // Left arm punches toward camera (+Z), right arm waves overhead
  const lElbow: [number, number, number] = [lShoulder[0] + 0.06, lShoulder[1] - 0.04, lShoulder[2] + 0.28];
  const lWrist: [number, number, number] = [lElbow[0] + 0.04, lElbow[1] + 0.06, lElbow[2] + 0.24];

  const rLift = Math.sin(phase * Math.PI);
  const rElbow: [number, number, number] = [
    rShoulder[0] - 0.26 * rLift - 0.08 * (1 - rLift),
    rShoulder[1] + 0.12 * rLift - 0.27 * (1 - rLift),
    rShoulder[2] + 0.05,
  ];
  const rWrist: [number, number, number] = [
    rElbow[0] + 0.08 * Math.sin(phase * Math.PI * 4),
    rElbow[1] + 0.24 * rLift - 0.22 * (1 - rLift),
    rElbow[2] + 0.04,
  ];

  // Fill all 22 SMPL joints in canonical SMPL-22 order
  const pts: number[][] = new Array(22);
  pts[0] = pelvis;
  pts[1] = [0.09, pelvis[1] - 0.06, 0];
  pts[2] = [-0.09, pelvis[1] - 0.06, 0];
  pts[3] = spine1;
  pts[4] = [0.09, pelvis[1] - 0.46, 0];
  pts[5] = [-0.09, pelvis[1] - 0.46, 0];
  pts[6] = spine2;
  pts[7] = [0.09, pelvis[1] - 0.86, 0];
  pts[8] = [-0.09, pelvis[1] - 0.86, 0];
  pts[9] = spine3;
  pts[10] = [0.09, pelvis[1] - 0.92, 0.12];
  pts[11] = [-0.09, pelvis[1] - 0.92, 0.12];
  pts[12] = neck;
  pts[13] = lCollar;
  pts[14] = rCollar;
  pts[15] = head;
  pts[16] = lShoulder;
  pts[17] = rShoulder;
  pts[18] = lElbow;
  pts[19] = rElbow;
  pts[20] = lWrist;
  pts[21] = rWrist;
  return pts;
}

function makeSomaSkel30Frame(phase: number): number[][] {
  const headYaw = 0.32 * Math.sin(phase * Math.PI * 2); // ~18.3° yaw visible via LeftEye/RightEye!
  const cy = Math.cos(headYaw);
  const sy = Math.sin(headYaw);

  const pts: number[][] = new Array(30);
  const hips: [number, number, number] = [0, 0.96 + 0.04 * Math.sin(phase * Math.PI * 2), 0];
  const spine1: [number, number, number] = [0, hips[1] + 0.12, 0];
  const spine2: [number, number, number] = [0, hips[1] + 0.25, 0];
  const chest: [number, number, number] = [0, hips[1] + 0.39, 0];
  const neck1: [number, number, number] = [0, hips[1] + 0.50, 0];
  const neck2: [number, number, number] = [0, hips[1] + 0.56, 0];
  const head: [number, number, number] = [0, hips[1] + 0.64, 0];
  const jaw: [number, number, number] = [head[0] + sy * 0.06, head[1] - 0.04, head[2] + cy * 0.06];
  // Rotate eye offsets around head Y axis by headYaw
  const lEyeOff: [number, number, number] = [cy * 0.035 + sy * 0.08, 0.02, -sy * 0.035 + cy * 0.08];
  const rEyeOff: [number, number, number] = [cy * -0.035 + sy * 0.08, 0.02, -sy * -0.035 + cy * 0.08];
  const lEye: [number, number, number] = [head[0] + lEyeOff[0], head[1] + lEyeOff[1], head[2] + lEyeOff[2]];
  const rEye: [number, number, number] = [head[0] + rEyeOff[0], head[1] + rEyeOff[1], head[2] + rEyeOff[2]];

  const lCollar: [number, number, number] = [0.07, chest[1] + 0.06, 0];
  const lArm: [number, number, number] = [0.19, chest[1] + 0.05, 0];
  const lForeArm: [number, number, number] = [0.38, chest[1] - 0.14 + 0.20 * Math.sin(phase * Math.PI), 0.04];
  const lHand: [number, number, number] = [0.46, lForeArm[1] + 0.18 * Math.sin(phase * Math.PI) - 0.14, 0.06];
  const lThumbEnd: [number, number, number] = [lHand[0] - 0.03, lHand[1] + 0.04, lHand[2] + 0.02];
  const lMidEnd: [number, number, number] = [lHand[0] + 0.04, lHand[1] + 0.06, lHand[2] + 0.01];

  const rCollar: [number, number, number] = [-0.07, chest[1] + 0.06, 0];
  const rArm: [number, number, number] = [-0.19, chest[1] + 0.05, 0];
  const rForeArm: [number, number, number] = [-0.30, chest[1] - 0.22, 0.02];
  const rHand: [number, number, number] = [-0.38, rForeArm[1] - 0.20, 0.03];
  const rThumbEnd: [number, number, number] = [rHand[0] + 0.02, rHand[1] - 0.04, rHand[2] + 0.02];
  const rMidEnd: [number, number, number] = [rHand[0] - 0.03, rHand[1] - 0.07, rHand[2] + 0.01];

  pts[0] = hips;
  pts[1] = spine1;
  pts[2] = spine2;
  pts[3] = chest;
  pts[4] = neck1;
  pts[5] = neck2;
  pts[6] = head;
  pts[7] = jaw;
  pts[8] = lEye;
  pts[9] = rEye;
  pts[10] = lCollar;
  pts[11] = lArm;
  pts[12] = lForeArm;
  pts[13] = lHand;
  pts[14] = lThumbEnd;
  pts[15] = lMidEnd;
  pts[16] = rCollar;
  pts[17] = rArm;
  pts[18] = rForeArm;
  pts[19] = rHand;
  pts[20] = rThumbEnd;
  pts[21] = rMidEnd;
  pts[22] = [0.09, hips[1] - 0.06, 0];
  pts[23] = [0.09, hips[1] - 0.48, 0];
  pts[24] = [0.09, hips[1] - 0.88, 0];
  pts[25] = [0.09, hips[1] - 0.94, 0.12];
  pts[26] = [-0.09, hips[1] - 0.06, 0];
  pts[27] = [-0.09, hips[1] - 0.48, 0];
  pts[28] = [-0.09, hips[1] - 0.88, 0];
  pts[29] = [-0.09, hips[1] - 0.94, 0.12];
  return pts;
}

function assertClipSafeBounds(clip: MotionClip, label: string): { totalKeyframes: number } {
  let totalKeyframes = 0;
  const paramLimits: Partial<Record<ParamId, [number, number]>> = {
    ParamAngleX: [-28, 28],
    ParamAngleY: [-28, 28],
    ParamAngleZ: [-28, 28],
    ParamBodyAngleX: [-15, 15],
    ParamBodyAngleY: [-10, 10],
    ParamBodyAngleZ: [-12, 12],
    ParamBodyOffsetY: [-1, 1],
    ParamArmR: [-1, 1],
    ParamArmL: [-1, 1],
    ParamArmRBend: [-1, 1],
    ParamArmLBend: [-1, 1],
    ParamWristR: [-1, 1],
    ParamWristL: [-1, 1],
  };

  for (const tr of clip.tracks) {
    assert(tr.keyframes.length > 0, `${label}: empty track ${tr.param}`);
    const lim = paramLimits[tr.param];
    for (const kf of tr.keyframes) {
      assert(Number.isFinite(kf.t) && Number.isFinite(kf.v), `${label}: NaN/Inf in track ${tr.param}`);
      if (lim) {
        assert(
          kf.v >= lim[0] - 1e-4 && kf.v <= lim[1] + 1e-4,
          `${label}: ${tr.param}=${kf.v} out of safe bounds [${lim[0]}, ${lim[1]}]`
        );
      }
      totalKeyframes++;
    }
  }

  assert(Boolean(clip.boneOverrideTracks && clip.boneOverrideTracks.length > 0), `${label}: missing boneOverrideTracks`);
  for (const btr of clip.boneOverrideTracks!) {
    assert(btr.keyframes.length > 0, `${label}: empty boneOverrideTrack ${btr.deformerId}.${btr.channel}`);
    for (const kf of btr.keyframes) {
      assert(
        Number.isFinite(kf.t) && Number.isFinite(kf.v),
        `${label}: NaN/Inf in ${btr.deformerId}.${btr.channel}`
      );
      if (
        (btr.deformerId === 'D_armR_upper' || btr.deformerId === 'D_armL_upper') &&
        (btr.channel === 'scaleX' || btr.channel === 'scaleY')
      ) {
        assert(
          kf.v >= 0.62 - 1e-4 && kf.v <= 1.0 + 1e-4,
          `${label}: ${btr.deformerId}.${btr.channel}=${kf.v} out of [0.62, 1.0]`
        );
      }
      totalKeyframes++;
    }
  }

  return { totalKeyframes };
}

runTest('parseKimodoJson handles smpl22 & somaskel30 payloads, aliases, and strictly obeys 2.5D bounds with 0 NaNs', () => {
  const manifest = loadDefaultManifest();
  const tree = compileAutoDeformerTree(manifest);

  // 1) smpl22 with posed_joints (omitting joint_names to test preset lookup)
  const smplFrames = Array.from({ length: 31 }, (_, i) => makeSmpl22Frame(i / 30));
  const smplSeq = parseKimodoJson({
    fps: 30,
    skeleton: 'smpl22',
    posed_joints: smplFrames,
  }, 'SMPL22 Dance');

  assert(smplSeq.sourceFormat === 'kimodo', 'smpl22 sourceFormat');
  assert(smplSeq.jointNames.length === 22, 'smpl22 22 joints');
  assert(smplSeq.jointNames[0] === SMPL22_JOINT_NAMES[0], 'smpl22 pelvis');
  const smplClip = retargetSkeletonToMotionClip(smplSeq, manifest);
  const smplStats = assertClipSafeBounds(smplClip, 'smpl22');

  // Verify left arm punching toward camera (+Z) foreshortens into [0.62, 0.85]
  const smplOvMid = evaluateBoneOverrideTracks(smplClip.boneOverrideTracks, 0.5);
  assert(
    smplOvMid.D_armL_upper.scaleX! >= 0.62 && smplOvMid.D_armL_upper.scaleX! < 0.85,
    `Expected foreshortened left upper arm on Z-punch, got ${smplOvMid.D_armL_upper.scaleX}`
  );

  // 2) somaskel30 with `positions` alias (testing alias support + LeftShoulder collar vs LeftArm upper arm + eye yaw)
  const somaFrames = Array.from({ length: 31 }, (_, i) => makeSomaSkel30Frame(i / 30));
  const somaSeq = parseKimodoJson({
    fps: 30,
    skeleton: 'somaskel30',
    positions: somaFrames,
  }, 'SOMA30 Greeting');

  assert(somaSeq.jointNames.length === 30, 'somaskel30 30 joints');
  assert(somaSeq.jointNames[11] === SOMASKEL30_JOINT_NAMES[11], 'somaskel30 LeftArm');

  const somaJoints = resolveCanonicalUpperJoints(somaSeq.jointNames);
  assert(somaJoints.leftCollar === 10, `somaskel30 leftCollar expected 10, got ${somaJoints.leftCollar}`);
  assert(somaJoints.leftShoulder === 11, `somaskel30 leftShoulder (upper arm) expected 11, got ${somaJoints.leftShoulder}`);
  assert(somaJoints.leftElbow === 12, `somaskel30 leftElbow expected 12, got ${somaJoints.leftElbow}`);
  assert(somaJoints.leftWrist === 13, `somaskel30 leftWrist expected 13, got ${somaJoints.leftWrist}`);
  assert(somaJoints.leftEye === 8 && somaJoints.rightEye === 9, 'somaskel30 eyes resolved');

  const somaClip = retargetSkeletonToMotionClip(somaSeq, manifest);
  const somaStats = assertClipSafeBounds(somaClip, 'somaskel30');

  // Verify SOMA30 eye landmarks captured the ~18° head yaw at phase = 0.25 (t = 0.25s)
  const somaHeadXAtQuarter = sampleClipParam(somaClip, 'ParamAngleX', 0.25);
  assert(
    somaHeadXAtQuarter > 12 && somaHeadXAtQuarter <= 28,
    `Expected SOMA30 eye-derived ParamAngleX > 12° at t=0.25s, got ${somaHeadXAtQuarter.toFixed(2)}°`
  );

  // 3) Verify `joints` and `frames` aliases parse identically
  const aliasSeqA = parseKimodoJson({ fps: 30, joints: smplFrames.slice(0, 5) });
  const aliasSeqB = parseKimodoJson({ fps: 30, frames: smplFrames.slice(0, 5) });
  assert(aliasSeqA.jointNames.length === 22 && aliasSeqB.jointNames.length === 22, 'auto-inferred smpl22 from count 22');

  // 4) Play through Live2DMotionPlayer + evaluateDeformerStates to verify runtime playback produces 0 NaNs
  const player = new Live2DMotionPlayer([smplClip, somaClip]);
  const baseParams = createDefaultParams();
  player.play(somaClip.id, { loop: false });
  for (let step = 0; step < 20; step++) {
    const res = player.apply(0.05, baseParams);
    const ov = evaluateBoneOverrideTracks(somaClip.boneOverrideTracks, step * 0.05);
    const evalTree = evaluateDeformerStates(tree, res.params, ov);
    for (const st of evalTree.states.values()) {
      if (st.type === 'rotation') {
        assert(
          Number.isFinite(st.angleDeg) && Number.isFinite(st.scaleX) && Number.isFinite(st.scaleY),
          `Non-finite rotation state on ${st.id}`
        );
      }
    }
  }

  return `smpl22Kfs=${smplStats.totalKeyframes}, soma30Kfs=${somaStats.totalKeyframes}, somaEyeYaw=${somaHeadXAtQuarter.toFixed(1)}°, 0 NaNs`;
});

// ===========================================================================
// Test 5: Fuzzy joint matcher across Mixamo & CMU BVH + 120fps resampling/pruning
// ===========================================================================
runTest('resolveCanonicalUpperJoints matches Mixamo/CMU aliases and resamples/prunes 120fps clips cleanly', () => {
  const mixamoNames = [
    'mixamorig:Hips',
    'mixamorig:Spine',
    'mixamorig:Spine1',
    'mixamorig:Spine2',
    'mixamorig:Neck',
    'mixamorig:Head',
    'mixamorig:HeadTop_End',
    'mixamorig:LeftShoulder',
    'mixamorig:LeftArm',
    'mixamorig:LeftForeArm',
    'mixamorig:LeftHand',
    'mixamorig:RightShoulder',
    'mixamorig:RightArm',
    'mixamorig:RightForeArm',
    'mixamorig:RightHand',
  ];
  const mix = resolveCanonicalUpperJoints(mixamoNames);
  assert(mix.pelvis === 0 && mix.chest === 3 && mix.neck === 4 && mix.head === 5, 'mixamo torso/head');
  assert(mix.leftCollar === 7 && mix.leftShoulder === 8 && mix.leftElbow === 9 && mix.leftWrist === 10, 'mixamo left arm');
  assert(mix.rightCollar === 11 && mix.rightShoulder === 12 && mix.rightElbow === 13 && mix.rightWrist === 14, 'mixamo right arm');

  const cmuNames = [
    'root', 'lowerback', 'upperback', 'thorax', 'lowerneck', 'upperneck', 'head',
    'lclavicle', 'lhumerus', 'lradius', 'lwrist', 'lhand', 'lfingers',
    'rclavicle', 'rhumerus', 'rradius', 'rwrist', 'rhand', 'rfingers',
  ];
  const cmu = resolveCanonicalUpperJoints(cmuNames);
  assert(cmu.pelvis === 0 && cmu.spine === 1 && cmu.chest === 3 && cmu.head === 6, 'cmu torso/head');
  assert(cmu.leftCollar === 7 && cmu.leftShoulder === 8 && cmu.leftElbow === 9 && cmu.leftWrist === 10, 'cmu left arm');
  assert(cmu.rightCollar === 13 && cmu.rightShoulder === 14 && cmu.rightElbow === 15 && cmu.rightWrist === 16, 'cmu right arm');

  // 120fps static-hold + ramp BVH -> must resample to <= 30fps and prune redundant collinear keyframes
  const frames120: SyntheticFrameSpec[] = [];
  for (let i = 0; i <= 120; i++) {
    const t = i / 120;
    const ramp = t < 0.5 ? 0 : (t - 0.5) * 2;
    frames120.push({
      hipsPos: [0, 1.0, 0],
      rightArmRot: [0, 0, -60 * ramp],
    });
  }
  const seq120 = parseBvh(buildSyntheticUpperBodyBvh(frames120, 'ZXY', 120), 'CMU 120fps');
  const clipCompact = retargetSkeletonToMotionClip(seq120, null);
  const armTrack = clipCompact.boneOverrideTracks!.find(
    (tr) => tr.deformerId === 'D_armR_upper' && tr.channel === 'angleDeg'
  )!;
  assert(armTrack.keyframes.length <= 10, `Expected compact pruned keyframes (<=10) from 121-frame 120fps input, got ${armTrack.keyframes.length}`);
  assertClose(clipCompact.duration, 1.0, 1e-3, '120fps resampled duration');

  return `mixamo+cmu resolved 100%, 121 raw 120fps frames compacted to ${armTrack.keyframes.length} keyframes`;
});

let passedCount = 0;
for (const r of results) {
  const tag = r.passed ? '[PASS]' : '[FAIL]';
  console.log(`${tag} ${r.name} — ${r.detail}`);
  if (r.passed) passedCount++;
}
console.log(`\nSummary: ${passedCount}/${results.length} passed`);
if (passedCount !== results.length) {
  process.exit(1);
}
