import type { BoneOverride, BoneOverrideMap } from '../types/deformerTree';
import type {
  BoneOverrideTrack,
  DrawOrderTrack,
  MotionClip,
  MotionKeyframe,
  MotionTrack,
  ParamId,
  RigManifest,
} from '../types/live2d';

/**
 * Pure TypeScript `.bvh` parser, NVIDIA Kimodo / SOMA / SMPL-X JSON parser,
 * and 3D-to-2D Upper-Body Live2D Retargeter.
 *
 * Coordinate conventions:
 * - 3D skeleton frames are stored in Y-up right-handed world space (or any
 *   orthonormal world frame; frame-0 subject facing basis automatically aligns
 *   to Live2D frontal view).
 * - Live2D canvas space: +X right (viewer's right = character's left), +Y down.
 * - Rotation deformers rotate clockwise for positive `angleDeg` in screen coords.
 */

const DEG_TO_RAD = Math.PI / 180;
const RAD_TO_DEG = 180 / Math.PI;

export type Vec3 = [number, number, number];

export type SkeletonSourceFormat = 'bvh' | 'kimodo';
export type KnownSkeletonPreset = 'somaskel30' | 'somaskel77' | 'smpl22' | 'smplx';

export interface SkeletonPoseSequence {
  fps: number;
  jointNames: string[];
  parents: number[];
  /** Per-frame flattened 3D world positions `[x0,y0,z0, x1,y1,z1, ...]` (length = jointNames.length * 3) */
  framesWorldPos: Float32Array[];
  /** Optional per-frame flattened 3x3 row-major world rotation matrices (length = jointNames.length * 9) */
  framesWorldRot?: Float32Array[];
  /** Optional rest/bind-pose flattened 3D world positions (length = jointNames.length * 3) */
  restWorldPos?: Float32Array;
  name: string;
  sourceFormat: SkeletonSourceFormat;
}

export interface CanonicalUpperJoints {
  pelvis: number;
  spine: number;
  chest: number;
  neck: number;
  head: number;
  headEnd: number;
  leftEye: number;
  rightEye: number;
  jaw: number;
  leftCollar: number;
  /** Glenohumeral shoulder joint (start of upper arm: SMPL left_shoulder, SOMA/Mixamo LeftArm, CMU lhumerus) */
  leftShoulder: number;
  /** Elbow joint (start of forearm: SMPL left_elbow, SOMA/Mixamo LeftForeArm, CMU lradius) */
  leftElbow: number;
  /** Wrist/hand joint (SMPL left_wrist, SOMA/Mixamo LeftHand, CMU lwrist/lhand) */
  leftWrist: number;
  leftHandTip: number;
  rightCollar: number;
  /** Glenohumeral shoulder joint (start of upper arm: SMPL right_shoulder, SOMA/Mixamo RightArm, CMU rhumerus) */
  rightShoulder: number;
  /** Elbow joint (start of forearm: SMPL right_elbow, SOMA/Mixamo RightForeArm, CMU rradius) */
  rightElbow: number;
  /** Wrist/hand joint (SMPL right_wrist, SOMA/Mixamo RightHand, CMU rwrist/rhand) */
  rightWrist: number;
  rightHandTip: number;
}

export interface RetargetOptions {
  /** Maximum output sampling rate in fps when resampling high-fps mocap (default 30) */
  maxFps?: number;
  /** Enable light RDP keyframe pruning (default true) */
  simplify?: boolean;
  /** Minimum foreshortening scale clamp (default 0.62) */
  minForeshortenScale?: number;
  /** Optional zero-phase moving-average smoothing window in frames (default 0 = exact) */
  smoothWindow?: number;
  /**
   * Enable frame-0 arm rest calibration, 3D-guided elbow flexion, and rig-safe soft limits
   * (default true for `kimodo`, false for `bvh`).
   */
  rigSafeLimits?: boolean;
}

// ---------------------------------------------------------------------------
// Canonical Skeleton Preset Tables (SMPL-22, SMPL-X, SOMASkel30, SOMASkel77)
// ---------------------------------------------------------------------------

export const SMPL22_JOINT_NAMES: readonly string[] = [
  'pelvis',
  'left_hip',
  'right_hip',
  'spine1',
  'left_knee',
  'right_knee',
  'spine2',
  'left_ankle',
  'right_ankle',
  'spine3',
  'left_foot',
  'right_foot',
  'neck',
  'left_collar',
  'right_collar',
  'head',
  'left_shoulder',
  'right_shoulder',
  'left_elbow',
  'right_elbow',
  'left_wrist',
  'right_wrist',
];

export const SMPL22_PARENTS: readonly number[] = [
  -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19,
];

export const SOMASKEL30_JOINT_NAMES: readonly string[] = [
  'Hips',
  'Spine1',
  'Spine2',
  'Chest',
  'Neck1',
  'Neck2',
  'Head',
  'Jaw',
  'LeftEye',
  'RightEye',
  'LeftShoulder',
  'LeftArm',
  'LeftForeArm',
  'LeftHand',
  'LeftHandThumbEnd',
  'LeftHandMiddleEnd',
  'RightShoulder',
  'RightArm',
  'RightForeArm',
  'RightHand',
  'RightHandThumbEnd',
  'RightHandMiddleEnd',
  'LeftLeg',
  'LeftShin',
  'LeftFoot',
  'LeftToeBase',
  'RightLeg',
  'RightShin',
  'RightFoot',
  'RightToeBase',
];

export const SOMASKEL30_PARENTS: readonly number[] = [
  -1, // 0 Hips
  0,  // 1 Spine1
  1,  // 2 Spine2
  2,  // 3 Chest
  3,  // 4 Neck1
  4,  // 5 Neck2
  5,  // 6 Head
  6,  // 7 Jaw
  6,  // 8 LeftEye
  6,  // 9 RightEye
  3,  // 10 LeftShoulder (collar)
  10, // 11 LeftArm (upper arm)
  11, // 12 LeftForeArm (elbow)
  12, // 13 LeftHand (wrist)
  13, // 14 LeftHandThumbEnd
  13, // 15 LeftHandMiddleEnd
  3,  // 16 RightShoulder (collar)
  16, // 17 RightArm (upper arm)
  17, // 18 RightForeArm (elbow)
  18, // 19 RightHand (wrist)
  19, // 20 RightHandThumbEnd
  19, // 21 RightHandMiddleEnd
  0,  // 22 LeftLeg
  22, // 23 LeftShin
  23, // 24 LeftFoot
  24, // 25 LeftToeBase
  0,  // 26 RightLeg
  26, // 27 RightShin
  27, // 28 RightFoot
  28, // 29 RightToeBase
];

const SMPLX_FINGER_NAMES = [
  'index1', 'index2', 'index3',
  'middle1', 'middle2', 'middle3',
  'pinky1', 'pinky2', 'pinky3',
  'ring1', 'ring2', 'ring3',
  'thumb1', 'thumb2', 'thumb3',
];

export const SMPLX_JOINT_NAMES: readonly string[] = [
  ...SMPL22_JOINT_NAMES,
  'jaw',
  'left_eye_smplhf',
  'right_eye_smplhf',
  ...SMPLX_FINGER_NAMES.map((f) => `left_${f}`),
  ...SMPLX_FINGER_NAMES.map((f) => `right_${f}`),
];

export const SMPLX_PARENTS: readonly number[] = (() => {
  const parents = [...SMPL22_PARENTS, 15, 15, 15];
  // 15 left hand joints (25..39), 5 chains of 3 parented to left_wrist (20)
  for (let chain = 0; chain < 5; chain++) {
    const base = 25 + chain * 3;
    parents.push(20, base, base + 1);
  }
  // 15 right hand joints (40..54), 5 chains of 3 parented to right_wrist (21)
  for (let chain = 0; chain < 5; chain++) {
    const base = 40 + chain * 3;
    parents.push(21, base, base + 1);
  }
  return parents;
})();

const SOMA_HAND_FINGERS = [
  'Thumb1', 'Thumb2', 'Thumb3', 'ThumbEnd',
  'IndexMeta', 'Index1', 'Index2', 'Index3', 'IndexEnd',
  'MiddleMeta', 'Middle1', 'Middle2', 'Middle3', 'MiddleEnd',
  'RingMeta', 'Ring1', 'Ring2', 'Ring3', 'RingEnd',
  'PinkyMeta', 'Pinky1', 'Pinky2', 'Pinky3', 'PinkyEnd',
];

export const SOMASKEL77_JOINT_NAMES: readonly string[] = [
  'Hips',
  'Spine1',
  'Spine2',
  'Chest',
  'Neck1',
  'Neck2',
  'Head',
  'HeadEnd',
  'Jaw',
  'LeftEye',
  'RightEye',
  'LeftShoulder',
  'LeftArm',
  'LeftForeArm',
  'LeftHand',
  ...SOMA_HAND_FINGERS.map((f) => `LeftHand${f}`),
  'RightShoulder',
  'RightArm',
  'RightForeArm',
  'RightHand',
  ...SOMA_HAND_FINGERS.map((f) => `RightHand${f}`),
  'LeftLeg',
  'LeftShin',
  'LeftFoot',
  'LeftToeBase',
  'LeftToeEnd',
  'RightLeg',
  'RightShin',
  'RightFoot',
  'RightToeBase',
  'RightToeEnd',
];

export const SOMASKEL77_PARENTS: readonly number[] = (() => {
  const parents: number[] = [
    -1, 0, 1, 2, 3, 4, 5, 6, 6, 6, 6, // 0..10 Hips..RightEye (incl. HeadEnd)
    3, 11, 12, 13, // 11..14 LeftShoulder..LeftHand
  ];
  const pushSomaFingers = (handIdx: number): void => {
    const t0 = parents.length;
    parents.push(handIdx, t0, t0 + 1, t0 + 2); // Thumb 4
    for (let f = 0; f < 4; f++) {
      const f0 = parents.length;
      parents.push(handIdx, f0, f0 + 1, f0 + 2, f0 + 3); // 4 fingers x 5
    }
  };
  pushSomaFingers(14); // 15..38 (24 joints)
  const rSh = parents.length; // 39
  parents.push(3, rSh, rSh + 1, rSh + 2); // 39..42 RightShoulder..RightHand
  pushSomaFingers(rSh + 3); // 43..66 (24 joints)
  const lLeg = parents.length; // 67
  parents.push(0, lLeg, lLeg + 1, lLeg + 2, lLeg + 3); // 67..71
  const rLeg = parents.length; // 72
  parents.push(0, rLeg, rLeg + 1, rLeg + 2, rLeg + 3); // 72..76
  return parents;
})();

// ---------------------------------------------------------------------------
// Math Helpers (3D vectors, 3x3 row-major matrices, angles)
// ---------------------------------------------------------------------------

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const span = edge1 - edge0;
  if (Math.abs(span) < 1e-8) return x >= edge1 ? 1 : 0;
  const t = clamp((x - edge0) / span, 0, 1);
  return t * t * (3 - 2 * t);
}

/**
 * C1-smooth signed soft clamp into `(minVal, maxVal)` (`minVal < 0 < maxVal`).
 * Stays exact 1:1 linear inside the knee region and compresses smoothly via `tanh` near limits.
 */
function softClampSigned(
  value: number,
  minVal: number,
  maxVal: number,
  kneeRatio = 0.65
): number {
  if (!Number.isFinite(value)) return 0;
  if (value >= 0) {
    const limit = Math.max(1e-4, maxVal);
    const knee = limit * kneeRatio;
    const margin = Math.max(1e-4, limit - knee);
    return value <= knee ? value : knee + margin * Math.tanh((value - knee) / margin);
  }
  const limit = Math.max(1e-4, -minVal);
  const knee = limit * kneeRatio;
  const margin = Math.max(1e-4, limit - knee);
  return -value <= knee ? value : -(knee + margin * Math.tanh((-value - knee) / margin));
}

function finiteOr(v: number, fallback = 0): number {
  return Number.isFinite(v) ? v : fallback;
}

function wrapAngleDeg(deg: number): number {
  if (!Number.isFinite(deg)) return 0;
  let a = ((deg + 180) % 360 + 360) % 360 - 180;
  if (a === -180) a = 180;
  return a;
}

function unwrapAngleNear(refDeg: number, rawDeg: number): number {
  return refDeg + wrapAngleDeg(rawDeg - refDeg);
}

function vecSub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function vecDot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function vecCross(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function vecLen(a: Vec3): number {
  return Math.hypot(a[0], a[1], a[2]);
}

function vecNorm(a: Vec3, fallback: Vec3): Vec3 {
  const len = vecLen(a);
  if (len < 1e-8 || !Number.isFinite(len)) return [fallback[0], fallback[1], fallback[2]];
  return [a[0] / len, a[1] / len, a[2] / len];
}

function readPos(buf: Float32Array, idx: number): Vec3 {
  const off = idx * 3;
  return [buf[off], buf[off + 1], buf[off + 2]];
}

export function getJointWorldPos(
  seq: SkeletonPoseSequence,
  frameIndex: number,
  jointIndex: number
): Vec3 {
  const f = clamp(Math.trunc(frameIndex), 0, Math.max(0, seq.framesWorldPos.length - 1));
  const buf = seq.framesWorldPos[f];
  if (!buf || jointIndex < 0 || jointIndex * 3 + 2 >= buf.length) {
    return [0, 0, 0];
  }
  return readPos(buf, jointIndex);
}

/** 3x3 row-major matrix multiplication: out = A * B */
function mat3Mul(a: ArrayLike<number>, aOff: number, b: ArrayLike<number>, bOff: number, out: Float32Array, oOff: number): void {
  const a00 = a[aOff], a01 = a[aOff + 1], a02 = a[aOff + 2];
  const a10 = a[aOff + 3], a11 = a[aOff + 4], a12 = a[aOff + 5];
  const a20 = a[aOff + 6], a21 = a[aOff + 7], a22 = a[aOff + 8];

  const b00 = b[bOff], b01 = b[bOff + 1], b02 = b[bOff + 2];
  const b10 = b[bOff + 3], b11 = b[bOff + 4], b12 = b[bOff + 5];
  const b20 = b[bOff + 6], b21 = b[bOff + 7], b22 = b[bOff + 8];

  out[oOff]     = a00 * b00 + a01 * b10 + a02 * b20;
  out[oOff + 1] = a00 * b01 + a01 * b11 + a02 * b21;
  out[oOff + 2] = a00 * b02 + a01 * b12 + a02 * b22;

  out[oOff + 3] = a10 * b00 + a11 * b10 + a12 * b20;
  out[oOff + 4] = a10 * b01 + a11 * b11 + a12 * b21;
  out[oOff + 5] = a10 * b02 + a11 * b12 + a12 * b22;

  out[oOff + 6] = a20 * b00 + a21 * b10 + a22 * b20;
  out[oOff + 7] = a20 * b01 + a21 * b11 + a22 * b21;
  out[oOff + 8] = a20 * b02 + a21 * b12 + a22 * b22;
}

/** 3x3 row-major matrix multiplication: out = A^T * B */
function mat3MulTransposeA(
  a: ArrayLike<number>,
  aOff: number,
  b: ArrayLike<number>,
  bOff: number,
  out: Float32Array,
  oOff: number
): void {
  const a00 = a[aOff], a01 = a[aOff + 3], a02 = a[aOff + 6];
  const a10 = a[aOff + 1], a11 = a[aOff + 4], a12 = a[aOff + 7];
  const a20 = a[aOff + 2], a21 = a[aOff + 5], a22 = a[aOff + 8];

  const b00 = b[bOff], b01 = b[bOff + 1], b02 = b[bOff + 2];
  const b10 = b[bOff + 3], b11 = b[bOff + 4], b12 = b[bOff + 5];
  const b20 = b[bOff + 6], b21 = b[bOff + 7], b22 = b[bOff + 8];

  out[oOff]     = a00 * b00 + a01 * b10 + a02 * b20;
  out[oOff + 1] = a00 * b01 + a01 * b11 + a02 * b21;
  out[oOff + 2] = a00 * b02 + a01 * b12 + a02 * b22;

  out[oOff + 3] = a10 * b00 + a11 * b10 + a12 * b20;
  out[oOff + 4] = a10 * b01 + a11 * b11 + a12 * b21;
  out[oOff + 5] = a10 * b02 + a11 * b12 + a12 * b22;

  out[oOff + 6] = a20 * b00 + a21 * b10 + a22 * b20;
  out[oOff + 7] = a20 * b01 + a21 * b11 + a22 * b21;
  out[oOff + 8] = a20 * b02 + a21 * b12 + a22 * b22;
}

/** 3x3 row-major matrix multiplication: out = A * B^T */
function mat3MulTransposeB(
  a: ArrayLike<number>,
  aOff: number,
  b: ArrayLike<number>,
  bOff: number,
  out: Float32Array,
  oOff: number
): void {
  const a00 = a[aOff], a01 = a[aOff + 1], a02 = a[aOff + 2];
  const a10 = a[aOff + 3], a11 = a[aOff + 4], a12 = a[aOff + 5];
  const a20 = a[aOff + 6], a21 = a[aOff + 7], a22 = a[aOff + 8];

  const b00 = b[bOff], b01 = b[bOff + 1], b02 = b[bOff + 2];
  const b10 = b[bOff + 3], b11 = b[bOff + 4], b12 = b[bOff + 5];
  const b20 = b[bOff + 6], b21 = b[bOff + 7], b22 = b[bOff + 8];

  out[oOff]     = a00 * b00 + a01 * b01 + a02 * b02;
  out[oOff + 1] = a00 * b10 + a01 * b11 + a02 * b12;
  out[oOff + 2] = a00 * b20 + a01 * b21 + a02 * b22;

  out[oOff + 3] = a10 * b00 + a11 * b01 + a12 * b02;
  out[oOff + 4] = a10 * b10 + a11 * b11 + a12 * b12;
  out[oOff + 5] = a10 * b20 + a11 * b21 + a12 * b22;

  out[oOff + 6] = a20 * b00 + a21 * b01 + a22 * b02;
  out[oOff + 7] = a20 * b10 + a21 * b11 + a22 * b12;
  out[oOff + 8] = a20 * b20 + a21 * b21 + a22 * b22;
}

function mat3SetIdentity(out: Float32Array, off: number): void {
  out[off] = 1;     out[off + 1] = 0; out[off + 2] = 0;
  out[off + 3] = 0; out[off + 4] = 1; out[off + 5] = 0;
  out[off + 6] = 0; out[off + 7] = 0; out[off + 8] = 1;
}

function mat3SetRotAxis(axis: 'X' | 'Y' | 'Z', rad: number, out: Float32Array): void {
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  if (axis === 'X') {
    out[0] = 1; out[1] = 0; out[2] = 0;
    out[3] = 0; out[4] = c; out[5] = -s;
    out[6] = 0; out[7] = s; out[8] = c;
  } else if (axis === 'Y') {
    out[0] = c;  out[1] = 0; out[2] = s;
    out[3] = 0;  out[4] = 1; out[5] = 0;
    out[6] = -s; out[7] = 0; out[8] = c;
  } else {
    out[0] = c; out[1] = -s; out[2] = 0;
    out[3] = s; out[4] = c;  out[5] = 0;
    out[6] = 0; out[7] = 0;  out[8] = 1;
  }
}

function mat3TransformVec(m: ArrayLike<number>, mOff: number, x: number, y: number, z: number): Vec3 {
  return [
    m[mOff] * x + m[mOff + 1] * y + m[mOff + 2] * z,
    m[mOff + 3] * x + m[mOff + 4] * y + m[mOff + 5] * z,
    m[mOff + 6] * x + m[mOff + 7] * y + m[mOff + 8] * z,
  ];
}

// ---------------------------------------------------------------------------
// 1. Pure TypeScript `.bvh` Parser with Exact 3x3 FK
// ---------------------------------------------------------------------------

type BvhChannelType = 'Xpos' | 'Ypos' | 'Zpos' | 'Xrot' | 'Yrot' | 'Zrot';

interface BvhJointDef {
  name: string;
  parent: number;
  offset: Vec3;
  channels: BvhChannelType[];
  channelOffset: number;
}

function parseBvhChannel(raw: string): BvhChannelType | null {
  const norm = raw.trim().toLowerCase();
  switch (norm) {
    case 'xposition':
    case 'xpos':
      return 'Xpos';
    case 'yposition':
    case 'ypos':
      return 'Ypos';
    case 'zposition':
    case 'zpos':
      return 'Zpos';
    case 'xrotation':
    case 'xrot':
      return 'Xrot';
    case 'yrotation':
    case 'yrot':
      return 'Yrot';
    case 'zrotation':
    case 'zrot':
      return 'Zrot';
    default:
      return null;
  }
}

/**
 * Parses a Biovision Hierarchy (`.bvh`) text string into a `SkeletonPoseSequence`
 * with exact per-frame 3D world positions and 3x3 world rotation matrices via FK.
 * Supports arbitrary Euler rotation channel orders (`ZXY`, `XYZ`, `YXZ`, `ZYX`, etc.),
 * multi-word joint names, and `End Site` leaf joints.
 */
export function parseBvh(bvhText: string, name = 'BVH Motion'): SkeletonPoseSequence {
  if (typeof bvhText !== 'string' || bvhText.trim().length === 0) {
    throw new Error('parseBvh: input BVH text is empty');
  }

  const lines = bvhText.replace(/\r\n?/g, '\n').split('\n');
  let lineIdx = 0;

  // Locate HIERARCHY
  while (lineIdx < lines.length && lines[lineIdx].trim() === '') lineIdx++;
  if (lineIdx >= lines.length || lines[lineIdx].trim().toUpperCase() !== 'HIERARCHY') {
    throw new Error('parseBvh: missing HIERARCHY header');
  }
  lineIdx++;

  const joints: BvhJointDef[] = [];
  const stack: number[] = [];
  let totalChannels = 0;
  let pendingJointIdx = -1;
  let foundMotion = false;

  for (; lineIdx < lines.length; lineIdx++) {
    const rawLine = lines[lineIdx].trim();
    if (!rawLine || rawLine.startsWith('#') || rawLine.startsWith('//')) continue;

    const upper = rawLine.toUpperCase();
    if (upper === 'MOTION') {
      foundMotion = true;
      lineIdx++;
      break;
    }

    if (upper.startsWith('ROOT ') || upper.startsWith('JOINT ')) {
      const isRoot = upper.startsWith('ROOT ');
      let rest = rawLine.slice(isRoot ? 5 : 6).trim();
      let inlineBrace = false;
      if (rest.endsWith('{')) {
        rest = rest.slice(0, -1).trim();
        inlineBrace = true;
      }
      const jointName = rest || (isRoot ? 'Hips' : `Joint_${joints.length}`);
      const parent = isRoot ? -1 : (stack.length > 0 ? stack[stack.length - 1] : -1);
      const idx = joints.length;
      joints.push({
        name: jointName,
        parent,
        offset: [0, 0, 0],
        channels: [],
        channelOffset: totalChannels,
      });
      if (inlineBrace) {
        stack.push(idx);
        pendingJointIdx = -1;
      } else {
        pendingJointIdx = idx;
      }
      continue;
    }

    if (upper.startsWith('END SITE')) {
      const parent = stack.length > 0 ? stack[stack.length - 1] : -1;
      const parentName = parent >= 0 ? joints[parent].name : 'Root';
      const inlineBrace = rawLine.endsWith('{');
      const idx = joints.length;
      joints.push({
        name: `${parentName}_End`,
        parent,
        offset: [0, 0, 0],
        channels: [],
        channelOffset: totalChannels,
      });
      if (inlineBrace) {
        stack.push(idx);
        pendingJointIdx = -1;
      } else {
        pendingJointIdx = idx;
      }
      continue;
    }

    if (rawLine === '{') {
      if (pendingJointIdx >= 0) {
        stack.push(pendingJointIdx);
        pendingJointIdx = -1;
      }
      continue;
    }

    if (rawLine === '}') {
      if (stack.length > 0) stack.pop();
      continue;
    }

    const currentIdx = stack.length > 0 ? stack[stack.length - 1] : pendingJointIdx;
    if (currentIdx < 0) continue;

    if (upper.startsWith('OFFSET')) {
      const parts = rawLine.split(/\s+/);
      if (parts.length >= 4) {
        const ox = Number(parts[1]);
        const oy = Number(parts[2]);
        const oz = Number(parts[3]);
        joints[currentIdx].offset = [finiteOr(ox), finiteOr(oy), finiteOr(oz)];
      }
      continue;
    }

    if (upper.startsWith('CHANNELS')) {
      const parts = rawLine.split(/\s+/);
      const count = Math.max(0, Number.parseInt(parts[1] ?? '0', 10) || 0);
      const chs: BvhChannelType[] = [];
      for (let c = 0; c < count && c + 2 < parts.length; c++) {
        const parsed = parseBvhChannel(parts[c + 2]);
        if (parsed) chs.push(parsed);
      }
      joints[currentIdx].channels = chs;
      joints[currentIdx].channelOffset = totalChannels;
      totalChannels += chs.length;
      continue;
    }
  }

  if (joints.length === 0) {
    throw new Error('parseBvh: no joints found in HIERARCHY');
  }
  if (!foundMotion) {
    throw new Error('parseBvh: missing MOTION section');
  }

  // Parse Frames: and Frame Time:
  let declaredFrames = -1;
  let frameTime = 1 / 30;
  for (; lineIdx < lines.length; lineIdx++) {
    const rawLine = lines[lineIdx].trim();
    if (!rawLine) continue;
    const framesMatch = rawLine.match(/^Frames\s*:\s*(\d+)/i);
    if (framesMatch) {
      declaredFrames = Number.parseInt(framesMatch[1], 10);
      continue;
    }
    const ftMatch = rawLine.match(/^Frame\s+Time\s*:\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)/i);
    if (ftMatch) {
      const parsedDt = Number.parseFloat(ftMatch[1]);
      if (Number.isFinite(parsedDt) && parsedDt > 0) {
        frameTime = parsedDt;
      }
      lineIdx++;
      break;
    }
  }

  // Collect all numeric motion tokens (supports both 1-line-per-frame and wrapped rows)
  const rawValues: number[] = [];
  for (; lineIdx < lines.length; lineIdx++) {
    const rawLine = lines[lineIdx].trim();
    if (!rawLine) continue;
    const tokens = rawLine.split(/\s+/);
    for (let t = 0; t < tokens.length; t++) {
      const v = Number(tokens[t]);
      if (Number.isFinite(v)) {
        rawValues.push(v);
      }
    }
  }

  const availableFrames =
    totalChannels > 0 ? Math.floor(rawValues.length / totalChannels) : Math.max(0, declaredFrames);
  const frameCount =
    declaredFrames > 0 ? Math.min(declaredFrames, availableFrames) : availableFrames;

  if (frameCount <= 0) {
    throw new Error('parseBvh: no valid motion frames found');
  }

  const jointCount = joints.length;
  const jointNames = joints.map((j) => j.name);
  const parents = joints.map((j) => j.parent);

  // Compute bind/rest world positions (all channels = 0)
  const restWorldPos = new Float32Array(jointCount * 3);
  for (let j = 0; j < jointCount; j++) {
    const def = joints[j];
    const p = def.parent;
    if (p < 0) {
      restWorldPos[j * 3] = def.offset[0];
      restWorldPos[j * 3 + 1] = def.offset[1];
      restWorldPos[j * 3 + 2] = def.offset[2];
    } else {
      restWorldPos[j * 3] = restWorldPos[p * 3] + def.offset[0];
      restWorldPos[j * 3 + 1] = restWorldPos[p * 3 + 1] + def.offset[1];
      restWorldPos[j * 3 + 2] = restWorldPos[p * 3 + 2] + def.offset[2];
    }
  }

  // Forward Kinematics across all frames
  const framesWorldPos: Float32Array[] = new Array(frameCount);
  const framesWorldRot: Float32Array[] = new Array(frameCount);

  const localRot = new Float32Array(9);
  const axisRot = new Float32Array(9);
  const tempRot = new Float32Array(9);

  for (let f = 0; f < frameCount; f++) {
    const frameBase = f * totalChannels;
    const posBuf = new Float32Array(jointCount * 3);
    const rotBuf = new Float32Array(jointCount * 9);

    for (let j = 0; j < jointCount; j++) {
      const def = joints[j];
      let dx = 0;
      let dy = 0;
      let dz = 0;
      mat3SetIdentity(localRot, 0);

      for (let c = 0; c < def.channels.length; c++) {
        const ch = def.channels[c];
        const val = rawValues[frameBase + def.channelOffset + c] ?? 0;
        switch (ch) {
          case 'Xpos':
            dx = val;
            break;
          case 'Ypos':
            dy = val;
            break;
          case 'Zpos':
            dz = val;
            break;
          case 'Xrot':
            mat3SetRotAxis('X', val * DEG_TO_RAD, axisRot);
            mat3Mul(localRot, 0, axisRot, 0, tempRot, 0);
            localRot.set(tempRot);
            break;
          case 'Yrot':
            mat3SetRotAxis('Y', val * DEG_TO_RAD, axisRot);
            mat3Mul(localRot, 0, axisRot, 0, tempRot, 0);
            localRot.set(tempRot);
            break;
          case 'Zrot':
            mat3SetRotAxis('Z', val * DEG_TO_RAD, axisRot);
            mat3Mul(localRot, 0, axisRot, 0, tempRot, 0);
            localRot.set(tempRot);
            break;
        }
      }

      const lx = def.offset[0] + dx;
      const ly = def.offset[1] + dy;
      const lz = def.offset[2] + dz;

      const p = def.parent;
      if (p < 0) {
        posBuf[j * 3] = lx;
        posBuf[j * 3 + 1] = ly;
        posBuf[j * 3 + 2] = lz;
        rotBuf.set(localRot, j * 9);
      } else {
        const rotatedOffset = mat3TransformVec(rotBuf, p * 9, lx, ly, lz);
        posBuf[j * 3] = posBuf[p * 3] + rotatedOffset[0];
        posBuf[j * 3 + 1] = posBuf[p * 3 + 1] + rotatedOffset[1];
        posBuf[j * 3 + 2] = posBuf[p * 3 + 2] + rotatedOffset[2];
        mat3Mul(rotBuf, p * 9, localRot, 0, rotBuf, j * 9);
      }
    }

    framesWorldPos[f] = posBuf;
    framesWorldRot[f] = rotBuf;
  }

  const fps = frameTime > 0 ? 1 / frameTime : 30;

  return {
    fps,
    jointNames,
    parents,
    framesWorldPos,
    framesWorldRot,
    restWorldPos,
    name,
    sourceFormat: 'bvh',
  };
}

// ---------------------------------------------------------------------------
// 2. NVIDIA Kimodo / SOMA / SMPL-X JSON Parser
// ---------------------------------------------------------------------------

function normalizeSkeletonPreset(raw: unknown, jointCount: number): KnownSkeletonPreset | null {
  if (typeof raw === 'string') {
    const key = raw.trim().toLowerCase().replace(/[\s_-]+/g, '');
    if (key === 'somaskel30' || key === 'soma30') return 'somaskel30';
    if (key === 'somaskel77' || key === 'soma77' || key === 'soma') return 'somaskel77';
    if (key === 'smpl22' || key === 'smpl' || key === 'humanml3d') return 'smpl22';
    if (key === 'smplx' || key === 'smplx55' || key === 'smplh') return 'smplx';
  }
  if (jointCount === 30) return 'somaskel30';
  if (jointCount === 22) return 'smpl22';
  if (jointCount === 55) return 'smplx';
  if (jointCount === 77) return 'somaskel77';
  return null;
}

function getPresetMetadata(preset: KnownSkeletonPreset, jointCount: number): {
  jointNames: string[];
  parents: number[];
} {
  let baseNames: readonly string[];
  let baseParents: readonly number[];
  switch (preset) {
    case 'somaskel30':
      baseNames = SOMASKEL30_JOINT_NAMES;
      baseParents = SOMASKEL30_PARENTS;
      break;
    case 'somaskel77':
      baseNames = SOMASKEL77_JOINT_NAMES;
      baseParents = SOMASKEL77_PARENTS;
      break;
    case 'smplx':
      baseNames = SMPLX_JOINT_NAMES;
      baseParents = SMPLX_PARENTS;
      break;
    case 'smpl22':
    default:
      baseNames = SMPL22_JOINT_NAMES;
      baseParents = SMPL22_PARENTS;
      break;
  }

  const jointNames = new Array<string>(jointCount);
  const parents = new Array<number>(jointCount);
  for (let i = 0; i < jointCount; i++) {
    jointNames[i] = i < baseNames.length ? baseNames[i] : `joint_${i}`;
    parents[i] = i < baseParents.length && baseParents[i] < jointCount ? baseParents[i] : -1;
  }
  return { jointNames, parents };
}

function isNestedNumberArray(v: unknown): v is unknown[] {
  return Array.isArray(v);
}

/**
 * Parses NVIDIA Kimodo `.npz`-to-JSON or SOMA / SMPL-X JSON motion payloads
 * into a canonical `SkeletonPoseSequence`.
 *
 * Accepts `posed_joints` as well as `joints`, `positions`, `frames`, `joint_positions` aliases,
 * and optional `global_rot_mats` / `posed_rotations` / `rotations` 3x3 rotation arrays.
 */
export function parseKimodoJson(jsonData: unknown, name?: string): SkeletonPoseSequence {
  let payload: unknown = jsonData;
  if (typeof payload === 'string') {
    payload = JSON.parse(payload);
  }
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
    throw new Error('parseKimodoJson: expected a JSON object payload');
  }
  const obj = payload as Record<string, unknown>;

  const rawFramesInput =
    obj.posed_joints ??
    obj.joints ??
    obj.positions ??
    obj.frames ??
    obj.joint_positions;

  if (!isNestedNumberArray(rawFramesInput) || rawFramesInput.length === 0) {
    throw new Error('parseKimodoJson: missing or empty posed_joints / joints / positions / frames array');
  }

  let rawFrames: unknown[] = rawFramesInput;

  // Unwrap batched 4D tensors `[1][T][J][3]` transparently
  if (
    rawFrames.length === 1 &&
    Array.isArray(rawFrames[0]) &&
    rawFrames[0].length > 0 &&
    Array.isArray((rawFrames[0] as unknown[])[0]) &&
    Array.isArray(((rawFrames[0] as unknown[])[0] as unknown[])[0])
  ) {
    rawFrames = rawFrames[0] as unknown[];
  }

  const rawJointNames =
    obj.joint_names ?? obj.jointNames ?? obj.bone_names ?? obj.boneNames ?? obj.bone_order_names;
  const explicitJointNames =
    Array.isArray(rawJointNames) && rawJointNames.every((s) => typeof s === 'string')
      ? (rawJointNames as string[])
      : null;

  // Determine joint count from first frame
  const firstFrame = rawFrames[0];
  if (!Array.isArray(firstFrame) || firstFrame.length === 0) {
    throw new Error('parseKimodoJson: invalid frame structure');
  }

  const is2DFrame = Array.isArray(firstFrame[0]);
  const jointCount = is2DFrame
    ? firstFrame.length
    : explicitJointNames
      ? explicitJointNames.length
      : Math.floor(firstFrame.length / 3);

  if (jointCount <= 0) {
    throw new Error('parseKimodoJson: could not infer joint count');
  }

  const preset = normalizeSkeletonPreset(
    obj.skeleton ?? obj.skeleton_type ?? obj.skeletonType,
    jointCount
  );

  let jointNames: string[];
  let parents: number[];

  if (explicitJointNames && explicitJointNames.length >= jointCount) {
    jointNames = explicitJointNames.slice(0, jointCount);
    const rawParents = obj.parents ?? obj.joint_parents ?? obj.jointParents;
    if (Array.isArray(rawParents) && rawParents.length >= jointCount) {
      parents = rawParents.slice(0, jointCount).map((p) => {
        const n = Number(p);
        return Number.isInteger(n) && n >= -1 && n < jointCount ? n : -1;
      });
    } else if (preset) {
      parents = getPresetMetadata(preset, jointCount).parents;
    } else {
      parents = new Array<number>(jointCount).fill(-1);
    }
  } else if (preset) {
    const meta = getPresetMetadata(preset, jointCount);
    jointNames = meta.jointNames;
    parents = meta.parents;
    const rawParents = obj.parents ?? obj.joint_parents ?? obj.jointParents;
    if (Array.isArray(rawParents) && rawParents.length >= jointCount) {
      parents = rawParents.slice(0, jointCount).map((p) => {
        const n = Number(p);
        return Number.isInteger(n) && n >= -1 && n < jointCount ? n : -1;
      });
    }
  } else {
    jointNames = Array.from({ length: jointCount }, (_, i) => `joint_${i}`);
    parents = new Array<number>(jointCount).fill(-1);
  }

  const rawFps = Number(obj.fps ?? obj.frame_rate ?? obj.frameRate);
  const fps = Number.isFinite(rawFps) && rawFps > 0 ? rawFps : 30;

  const frameCount = rawFrames.length;
  const framesWorldPos: Float32Array[] = new Array(frameCount);

  for (let f = 0; f < frameCount; f++) {
    const frame = rawFrames[f];
    const buf = new Float32Array(jointCount * 3);
    if (!Array.isArray(frame)) {
      if (f > 0) buf.set(framesWorldPos[f - 1]);
      framesWorldPos[f] = buf;
      continue;
    }

    if (is2DFrame) {
      for (let j = 0; j < jointCount; j++) {
        const pt = frame[j];
        if (Array.isArray(pt) && pt.length >= 3) {
          const px = Number(pt[0]);
          const py = Number(pt[1]);
          const pz = Number(pt[2]);
          buf[j * 3] = Number.isFinite(px) ? px : (f > 0 ? framesWorldPos[f - 1][j * 3] : 0);
          buf[j * 3 + 1] = Number.isFinite(py) ? py : (f > 0 ? framesWorldPos[f - 1][j * 3 + 1] : 0);
          buf[j * 3 + 2] = Number.isFinite(pz) ? pz : (f > 0 ? framesWorldPos[f - 1][j * 3 + 2] : 0);
        } else if (f > 0) {
          buf[j * 3] = framesWorldPos[f - 1][j * 3];
          buf[j * 3 + 1] = framesWorldPos[f - 1][j * 3 + 1];
          buf[j * 3 + 2] = framesWorldPos[f - 1][j * 3 + 2];
        }
      }
    } else {
      for (let i = 0; i < jointCount * 3; i++) {
        const v = Number(frame[i]);
        buf[i] = Number.isFinite(v) ? v : (f > 0 ? framesWorldPos[f - 1][i] : 0);
      }
    }
    framesWorldPos[f] = buf;
  }

  // Optional 3x3 global rotation matrices if exported alongside posed_joints
  let framesWorldRot: Float32Array[] | undefined;
  const rawRotsInput = obj.global_rot_mats ?? obj.posed_rotations ?? obj.rotations;
  if (Array.isArray(rawRotsInput) && rawRotsInput.length > 0) {
    let rawRots: unknown[] = rawRotsInput;
    if (
      rawRots.length === 1 &&
      Array.isArray(rawRots[0]) &&
      rawRots[0].length === frameCount
    ) {
      rawRots = rawRots[0] as unknown[];
    }
    if (rawRots.length >= frameCount) {
      framesWorldRot = new Array(frameCount);
      for (let f = 0; f < frameCount; f++) {
        const rotBuf = new Float32Array(jointCount * 9);
        const frameRot = rawRots[f];
        for (let j = 0; j < jointCount; j++) {
          mat3SetIdentity(rotBuf, j * 9);
          if (!Array.isArray(frameRot)) continue;
          const jr = frameRot[j];
          if (Array.isArray(jr)) {
            if (jr.length === 9 && typeof jr[0] === 'number') {
              for (let k = 0; k < 9; k++) {
                rotBuf[j * 9 + k] = finiteOr(Number(jr[k]), k % 4 === 0 ? 1 : 0);
              }
            } else if (jr.length === 3 && Array.isArray(jr[0])) {
              for (let r = 0; r < 3; r++) {
                const row = jr[r] as unknown[];
                for (let c = 0; c < 3; c++) {
                  rotBuf[j * 9 + r * 3 + c] = finiteOr(Number(row?.[c]), r === c ? 1 : 0);
                }
              }
            }
          }
        }
        framesWorldRot[f] = rotBuf;
      }
    }
  }

  const resolvedName =
    name ||
    (typeof obj.name === 'string' && obj.name.trim()) ||
    (typeof obj.id === 'string' && obj.id.trim()) ||
    (preset ? `Kimodo ${preset}` : 'Kimodo Motion');

  return {
    fps,
    jointNames,
    parents,
    framesWorldPos,
    framesWorldRot,
    name: resolvedName,
    sourceFormat: 'kimodo',
  };
}

// ---------------------------------------------------------------------------
// 3. Canonical Upper-Body Joint Resolver (SOMA / SMPL / Mixamo / CMU BVH)
// ---------------------------------------------------------------------------

interface TokenizedJoint {
  index: number;
  compact: string;
  tokens: string[];
  side: 'L' | 'R' | null;
}

const LEFT_CMU_RE = /^l(collar|clavicle|humerus|radius|wrist|hand|fingers|thumb|shldr|shoulder|arm|upperarm|uparm|forearm|elbow|eye)/;
const RIGHT_CMU_RE = /^r(collar|clavicle|humerus|radius|wrist|hand|fingers|thumb|shldr|shoulder|arm|upperarm|uparm|forearm|elbow|eye)/;

function tokenizeJointName(rawName: string, index: number): TokenizedJoint {
  // Strip namespace prefixes like "mixamorig:", "Bip01_", "Character1:"
  let cleaned = rawName.trim();
  const colonIdx = cleaned.lastIndexOf(':');
  if (colonIdx >= 0) {
    cleaned = cleaned.slice(colonIdx + 1);
  }
  cleaned = cleaned.replace(/^bip0*\d+[_\s-]*/i, '');

  // Split CamelCase, digits, and punctuation into lowercase tokens
  const spaced = cleaned
    .replace(/([a-z])([A-Z])/g, '$1 $2')
    .replace(/([A-Z]+)([A-Z][a-z])/g, '$1 $2')
    .replace(/([a-zA-Z])(\d)/g, '$1 $2')
    .replace(/(\d)([a-zA-Z])/g, '$1 $2')
    .replace(/[^a-zA-Z0-9]+/g, ' ')
    .trim()
    .toLowerCase();

  const tokens = spaced ? spaced.split(/\s+/) : [];
  const compact = tokens.join('');

  let side: 'L' | 'R' | null = null;
  if (tokens.includes('left') || tokens.includes('l') || tokens.includes('lt')) {
    side = 'L';
  } else if (tokens.includes('right') || tokens.includes('r') || tokens.includes('rt')) {
    side = 'R';
  } else if (LEFT_CMU_RE.test(compact)) {
    side = 'L';
  } else if (RIGHT_CMU_RE.test(compact)) {
    side = 'R';
  }

  return { index, compact, tokens, side };
}

function stripSideFromCompact(tj: TokenizedJoint): string {
  const filtered = tj.tokens.filter(
    (t) => t !== 'left' && t !== 'right' && t !== 'l' && t !== 'r' && t !== 'lt' && t !== 'rt'
  );
  let base = filtered.join('');
  if (tj.side === 'L' && LEFT_CMU_RE.test(base)) {
    base = base.slice(1);
  } else if (tj.side === 'R' && RIGHT_CMU_RE.test(base)) {
    base = base.slice(1);
  }
  return base;
}

function findBestJoint(
  items: TokenizedJoint[],
  scorer: (tj: TokenizedJoint, base: string) => number
): number {
  let bestIdx = -1;
  let bestScore = 0;
  for (let i = 0; i < items.length; i++) {
    const tj = items[i];
    const score = scorer(tj, stripSideFromCompact(tj));
    if (score > bestScore) {
      bestScore = score;
      bestIdx = tj.index;
    }
  }
  return bestIdx;
}

/**
 * Resolves canonical upper-body joint indices across SOMA (`somaskel30` / `somaskel77`),
 * SMPL / SMPL-X (`smpl22` / `smplx`), Mixamo (`mixamorig:*`), and CMU / custom BVH naming.
 *
 * Automatically distinguishes SOMA/Mixamo (`LeftShoulder` = collar, `LeftArm` = upper arm)
 * from SMPL/simple BVH (`left_shoulder` = upper arm, `left_elbow` = forearm).
 */
export function resolveCanonicalUpperJoints(jointNames: readonly string[]): CanonicalUpperJoints {
  const items = jointNames.map((n, idx) => tokenizeJointName(n, idx));

  const pelvis = findBestJoint(items, (tj, base) => {
    if (tj.side !== null) return 0;
    if (base === 'pelvis' || base === 'hips' || base === 'hip') return 100;
    if (base === 'root' || base === 'hipcenter' || base === 'pelvisroot') return 80;
    if (tj.tokens.includes('pelvis') || tj.tokens.includes('hips')) return 60;
    return 0;
  });

  const spine = findBestJoint(items, (tj, base) => {
    if (tj.side !== null || tj.tokens.includes('end')) return 0;
    if (base === 'spine1' || base === 'spine' || base === 'lowerback' || base === 'waist') return 100;
    if (base === 'abdomen' || base === 'spine0' || base === 'spinelower') return 85;
    if (base === 'spine2') return 60;
    return 0;
  });

  const chest = findBestJoint(items, (tj, base) => {
    if (tj.side !== null || tj.tokens.includes('end')) return 0;
    if (base === 'chest' || base === 'upperchest' || base === 'thorax') return 100;
    if (base === 'spine3') return 95;
    if (base === 'spine2' || base === 'upperback') return 85;
    if (base === 'spine1' && tj.index !== spine) return 65;
    return 0;
  });

  const neck = findBestJoint(items, (tj, base) => {
    if (tj.side !== null || tj.tokens.includes('end')) return 0;
    if (base === 'neck' || base === 'neck1') return 100;
    if (base === 'neckbase' || base === 'lowerneck') return 95;
    if (base === 'neck2' || base === 'upperneck') return 80;
    if (tj.tokens.includes('neck')) return 65;
    return 0;
  });

  const head = findBestJoint(items, (tj, base) => {
    if (tj.side !== null) return 0;
    if (tj.tokens.includes('end') || tj.tokens.includes('top') || tj.tokens.includes('tip')) return 0;
    if (base === 'head') return 100;
    if (base === 'head1' || base === 'headbase' || base === 'skull') return 85;
    return 0;
  });

  const headEnd = findBestJoint(items, (tj, base) => {
    if (tj.side !== null) return 0;
    if (base === 'headend' || base === 'headtopend' || base === 'headtop' || base === 'headtip' || base === 'nose') {
      return 100;
    }
    if (tj.tokens.includes('head') && (tj.tokens.includes('end') || tj.tokens.includes('top'))) return 85;
    return 0;
  });

  const jaw = findBestJoint(items, (tj, base) => {
    if (tj.side !== null) return 0;
    if (base === 'jaw' || base === 'chin') return 100;
    return 0;
  });

  const leftEye = findBestJoint(items, (tj, base) => {
    if (tj.side !== 'L') return 0;
    if (base === 'eye' || base === 'eyesmplhf' || base === 'eyeball') return 100;
    return 0;
  });

  const rightEye = findBestJoint(items, (tj, base) => {
    if (tj.side !== 'R') return 0;
    if (base === 'eye' || base === 'eyesmplhf' || base === 'eyeball') return 100;
    return 0;
  });

  const resolveArmSide = (side: 'L' | 'R') => {
    // Explicit upper-arm start joints (SOMA/Mixamo LeftArm, UpperArm, CMU lhumerus)
    const explicitUpperArm = findBestJoint(items, (tj, base) => {
      if (tj.side !== side || tj.tokens.includes('end')) return 0;
      if (base === 'upperarm' || base === 'uparm' || base === 'humerus') return 100;
      if (base === 'arm') return 95;
      return 0;
    });

    // Explicit shoulder joints (SMPL left_shoulder, SOMA/Mixamo LeftShoulder collar, Poser lShldr)
    const shoulderNamed = findBestJoint(items, (tj, base) => {
      if (tj.side !== side || tj.tokens.includes('end')) return 0;
      if (base === 'shoulder' || base === 'shldr') return 100;
      return 0;
    });

    // Explicit collar / clavicle joints (SMPL left_collar, CMU lclavicle)
    const explicitCollar = findBestJoint(items, (tj, base) => {
      if (tj.side !== side || tj.tokens.includes('end')) return 0;
      if (base === 'collar' || base === 'clavicle') return 100;
      return 0;
    });

    // If an explicit upper-arm joint (e.g. LeftArm / LeftUpperArm / lhumerus) exists,
    // then `LeftShoulder` is the clavicle/collar; otherwise `LeftShoulder` IS the upper-arm start!
    const shoulder = explicitUpperArm >= 0 ? explicitUpperArm : shoulderNamed;
    const collar =
      explicitCollar >= 0
        ? explicitCollar
        : explicitUpperArm >= 0
          ? shoulderNamed
          : -1;

    const elbow = findBestJoint(items, (tj, base) => {
      if (tj.side !== side || tj.tokens.includes('end')) return 0;
      if (base === 'elbow' || base === 'forearm' || base === 'lowerarm' || base === 'radius') return 100;
      if (base === 'forearm1' || base === 'elbowjoint') return 85;
      return 0;
    });

    const wrist = findBestJoint(items, (tj, base) => {
      if (tj.side !== side) return 0;
      if (tj.tokens.includes('end') || tj.tokens.includes('tip') || tj.tokens.includes('thumb') || tj.tokens.includes('middle') || tj.tokens.includes('index') || tj.tokens.includes('ring') || tj.tokens.includes('pinky')) {
        return 0;
      }
      if (base === 'wrist') return 100;
      if (base === 'hand') return 95;
      return 0;
    });

    const handTip = findBestJoint(items, (tj, base) => {
      if (tj.side !== side) return 0;
      if (base === 'handmiddleend' || base === 'handend' || base === 'wristend' || base === 'fingers' || base === 'handtip' || base === 'middle3' || base === 'handmiddle3') {
        return 100;
      }
      if (base === 'handmiddle1' || base === 'middle1' || base === 'handthumbend' || base === 'finger') {
        return 75;
      }
      return 0;
    });

    return { collar, shoulder, elbow, wrist, handTip };
  };

  const leftArm = resolveArmSide('L');
  const rightArm = resolveArmSide('R');

  return {
    pelvis,
    spine,
    chest: chest >= 0 ? chest : spine,
    neck,
    head,
    headEnd,
    leftEye,
    rightEye,
    jaw,
    leftCollar: leftArm.collar,
    leftShoulder: leftArm.shoulder,
    leftElbow: leftArm.elbow,
    leftWrist: leftArm.wrist,
    leftHandTip: leftArm.handTip,
    rightCollar: rightArm.collar,
    rightShoulder: rightArm.shoulder,
    rightElbow: rightArm.elbow,
    rightWrist: rightArm.wrist,
    rightHandTip: rightArm.handTip,
  };
}

// ---------------------------------------------------------------------------
// 4. Subject Facing Basis & 3D Orientation Utilities
// ---------------------------------------------------------------------------

interface Basis3 {
  /** Viewer's right (+screen X = character's left, rightShoulder -> leftShoulder) */
  x: Vec3;
  /** Subject up (-screen Y = pelvis -> neck) */
  y: Vec3;
  /** Subject forward (+Z toward viewer = x cross y) */
  z: Vec3;
  /** 3x3 column-major matrix `[x, y, z]` stored row-major so `B * v_subject = v_world` */
  mat: Float32Array;
}

function buildOrthonormalBasis(rawX: Vec3, rawY: Vec3): Basis3 {
  const y = vecNorm(rawY, [0, 1, 0]);
  // Orthogonalize rawX against y
  const dotXY = vecDot(rawX, y);
  const xOrtho: Vec3 = [
    rawX[0] - dotXY * y[0],
    rawX[1] - dotXY * y[1],
    rawX[2] - dotXY * y[2],
  ];
  let x = vecNorm(xOrtho, [1, 0, 0]);
  if (vecLen(xOrtho) < 1e-6) {
    // Fallback perpendicular axis
    const ref: Vec3 = Math.abs(y[0]) < 0.9 ? [1, 0, 0] : [0, 0, 1];
    x = vecNorm(vecCross(y, ref), [1, 0, 0]);
  }
  const z = vecNorm(vecCross(x, y), [0, 0, 1]);
  // Re-orthogonalize x = y cross z for exact right-handed orthogonality
  const xExact = vecNorm(vecCross(y, z), x);

  const mat = new Float32Array([
    xExact[0], y[0], z[0],
    xExact[1], y[1], z[1],
    xExact[2], y[2], z[2],
  ]);

  return { x: xExact, y, z, mat };
}

function computeBasisFromPosBuffer(posBuf: Float32Array, joints: CanonicalUpperJoints): Basis3 {
  const pelvisPos: Vec3 = joints.pelvis >= 0 ? readPos(posBuf, joints.pelvis) : [0, 0, 0];
  const upperTorsoIdx =
    joints.neck >= 0 ? joints.neck : joints.chest >= 0 ? joints.chest : joints.head;
  const neckPos: Vec3 =
    upperTorsoIdx >= 0 ? readPos(posBuf, upperTorsoIdx) : [pelvisPos[0], pelvisPos[1] + 1, pelvisPos[2]];

  const rawY = vecSub(neckPos, pelvisPos);

  let rawX: Vec3 = [1, 0, 0];
  if (joints.leftShoulder >= 0 && joints.rightShoulder >= 0) {
    rawX = vecSub(readPos(posBuf, joints.leftShoulder), readPos(posBuf, joints.rightShoulder));
  } else if (joints.leftCollar >= 0 && joints.rightCollar >= 0) {
    rawX = vecSub(readPos(posBuf, joints.leftCollar), readPos(posBuf, joints.rightCollar));
  }

  return buildOrthonormalBasis(rawX, rawY);
}

/**
 * Extracts Live2D head `(angleX=yaw, angleY=pitch, angleZ=roll)` in degrees from a
 * 3x3 relative rotation matrix `M` expressed in subject basis (`+X` viewer right, `+Y` up, `+Z` forward).
 *
 * Decomposition follows `M = R_y(yaw) * R_x(pitch) * R_z(roll)`:
 * - `+ParamAngleX` = looking toward viewer's right (`+yaw`)
 * - `+ParamAngleY` = looking up (`-pitch`, since right-hand `+X` tilts nose down)
 * - `+ParamAngleZ` = tilting crown clockwise toward viewer's right (`-roll`, since right-hand `+Z` tilts crown left)
 */
function extractHeadAnglesFromSubjectMatrix(m: Float32Array): {
  angleX: number;
  angleY: number;
  angleZ: number;
} {
  // M[1][2] = -sin(pitch) => asin(M[1][2]) = -pitch = Live2D AngleY
  const m12 = clamp(m[5], -1, 1);
  const angleYRad = Math.asin(m12);
  const cosPitch = Math.cos(angleYRad);

  let angleXRad: number;
  let angleZRad: number;

  if (Math.abs(cosPitch) > 1e-4) {
    angleXRad = Math.atan2(m[2], m[8]); // atan2(M[0][2], M[2][2])
    angleZRad = -Math.atan2(m[3], m[4]); // -atan2(M[1][0], M[1][1])
  } else {
    angleXRad = Math.atan2(-m[6], m[0]);
    angleZRad = 0;
  }

  return {
    angleX: angleXRad * RAD_TO_DEG,
    angleY: angleYRad * RAD_TO_DEG,
    angleZ: angleZRad * RAD_TO_DEG,
  };
}

// ---------------------------------------------------------------------------
// 5. Resampling, Smoothing & RDP Keyframe Simplification
// ---------------------------------------------------------------------------

function resampleSeries(
  times: number[],
  values: number[],
  targetTimes: number[]
): number[] {
  const n = times.length;
  if (n === 0) return targetTimes.map(() => 0);
  if (n === 1) return targetTimes.map(() => values[0]);

  const out = new Array<number>(targetTimes.length);
  let cursor = 0;
  for (let i = 0; i < targetTimes.length; i++) {
    const t = targetTimes[i];
    if (t <= times[0]) {
      out[i] = values[0];
      continue;
    }
    if (t >= times[n - 1]) {
      out[i] = values[n - 1];
      continue;
    }
    while (cursor + 1 < n - 1 && times[cursor + 1] < t) {
      cursor++;
    }
    const t0 = times[cursor];
    const t1 = times[cursor + 1];
    const span = t1 - t0;
    const alpha = span > 1e-9 ? (t - t0) / span : 0;
    out[i] = values[cursor] + (values[cursor + 1] - values[cursor]) * alpha;
  }
  return out;
}

function smoothSeriesZeroPhase(values: number[], windowSize: number): number[] {
  const half = Math.floor(windowSize / 2);
  if (half <= 0 || values.length < 3) return values;
  const n = values.length;
  const out = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    let sum = 0;
    let weightSum = 0;
    for (let k = -half; k <= half; k++) {
      const idx = clamp(i + k, 0, n - 1);
      const w = half + 1 - Math.abs(k);
      sum += values[idx] * w;
      weightSum += w;
    }
    out[i] = sum / weightSum;
  }
  return out;
}

function rdpMark(
  times: number[],
  values: number[],
  start: number,
  end: number,
  eps: number,
  keep: Uint8Array
): void {
  if (end <= start + 1) return;
  const t0 = times[start];
  const v0 = values[start];
  const t1 = times[end];
  const v1 = values[end];
  const dt = t1 - t0;

  let maxErr = -1;
  let splitIdx = -1;

  for (let i = start + 1; i < end; i++) {
    const alpha = dt > 1e-9 ? (times[i] - t0) / dt : 0;
    const interp = v0 + (v1 - v0) * alpha;
    const err = Math.abs(values[i] - interp);
    if (err > maxErr) {
      maxErr = err;
      splitIdx = i;
    }
  }

  if (maxErr > eps && splitIdx > start && splitIdx < end) {
    keep[splitIdx] = 1;
    rdpMark(times, values, start, splitIdx, eps, keep);
    rdpMark(times, values, splitIdx, end, eps, keep);
  }
}

function buildKeyframes(
  times: number[],
  values: number[],
  simplify: boolean,
  eps: number
): MotionKeyframe[] {
  const n = times.length;
  if (n === 0) return [{ t: 0, v: 0, ease: 'linear' }];
  if (n === 1) return [{ t: round4(times[0]), v: round4(finiteOr(values[0])), ease: 'linear' }];

  const keep = new Uint8Array(n);
  keep[0] = 1;
  keep[n - 1] = 1;

  if (simplify && eps > 0 && n > 2) {
    rdpMark(times, values, 0, n - 1, eps, keep);
  } else {
    keep.fill(1);
  }

  const keyframes: MotionKeyframe[] = [];
  for (let i = 0; i < n; i++) {
    if (keep[i]) {
      keyframes.push({
        t: round4(times[i]),
        v: round4(finiteOr(values[i])),
        ease: 'linear',
      });
    }
  }
  return keyframes;
}

function round4(v: number): number {
  return Math.round(v * 10000) / 10000;
}

function slugify(name: string): string {
  const s = name
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '');
  return s || 'motion';
}

// ---------------------------------------------------------------------------
// 6. 3D-to-2D Upper-Body Live2D Retargeter
// ---------------------------------------------------------------------------

// Clean A-pose defaults in degrees (matching rig.json: R 106°/115°, L 74°/64°)
const DEFAULT_REST_ARM_DEG = {
  R: { upper: 106, forearm: 115 },
  L: { upper: 74, forearm: 64 },
} as const;

// AutoRigCompiler arm keyform peak angles (used to keep ParamArm*/Bend synchronized for hand supination & physics)
const ARM_LIFT_POS_MAX_DEG = 1.12 * RAD_TO_DEG; // ~64.171°
const ARM_LIFT_NEG_MAX_DEG = 0.45 * RAD_TO_DEG; // ~25.783°
const ARM_BEND_POS_MAX_DEG = 1.98 * RAD_TO_DEG; // ~113.446°
const ARM_BEND_NEG_MAX_DEG = 0.35 * RAD_TO_DEG; // ~20.054°
const BODY_OFFSET_Z_RATIO = 0.52;

function getRestArmAnglesDeg(manifest: RigManifest | null | undefined, side: 'R' | 'L'): {
  upperDeg: number;
  forearmDeg: number;
} {
  const joint = manifest?.armJoints?.[side];
  if (
    joint &&
    Number.isFinite(joint.upperAxisAngle) &&
    Number.isFinite(joint.forearmAxisAngle)
  ) {
    return {
      upperDeg: joint.upperAxisAngle * RAD_TO_DEG,
      forearmDeg: joint.forearmAxisAngle * RAD_TO_DEG,
    };
  }
  return {
    upperDeg: DEFAULT_REST_ARM_DEG[side].upper,
    forearmDeg: DEFAULT_REST_ARM_DEG[side].forearm,
  };
}

function mapUpperDeltaToArmParam(upperLocalDeg: number, sideSign: 1 | -1): number {
  const signed = upperLocalDeg * sideSign;
  if (signed >= 0) {
    return clamp(signed / ARM_LIFT_POS_MAX_DEG, 0, 1);
  }
  return clamp(signed / ARM_LIFT_NEG_MAX_DEG, -1, 0);
}

function mapForearmDeltaToBendParam(forearmLocalDeg: number, sideSign: 1 | -1): number {
  const signed = forearmLocalDeg * sideSign;
  if (signed >= 0) {
    return clamp(signed / ARM_BEND_POS_MAX_DEG, 0, 1);
  }
  return clamp(signed / ARM_BEND_NEG_MAX_DEG, -1, 0);
}

interface RigArmAngleLimits {
  upperNegLimit: number;
  upperPosLimit: number;
  forearmNegLimit: number;
  forearmPosLimit: number;
}

function readSingleParamAngleRange(
  manifest: RigManifest | null | undefined,
  deformerId: string,
  paramId: ParamId,
  sideSign: 1 | -1
): { negMax: number; posMax: number } | null {
  const def = manifest?.deformerTree?.deformers?.find(
    (d) => d.id === deformerId && d.type === 'rotation'
  );
  if (!def || def.type !== 'rotation') return null;
  const binding = def.bindings.find(
    (b) => b.paramIds.length === 1 && b.paramIds[0] === paramId
  );
  if (!binding || binding.keyforms.length === 0) return null;
  let minSigned = 0;
  let maxSigned = 0;
  for (const kf of binding.keyforms) {
    if (!Number.isFinite(kf.angleDeg)) continue;
    const signed = kf.angleDeg * sideSign;
    if (signed < minSigned) minSigned = signed;
    if (signed > maxSigned) maxSigned = signed;
  }
  if (maxSigned <= 1e-3 && minSigned >= -1e-3) return null;
  return { negMax: Math.max(0, -minSigned), posMax: Math.max(0, maxSigned) };
}

function getRigArmAngleLimits(
  manifest: RigManifest | null | undefined,
  side: 'R' | 'L'
): RigArmAngleLimits {
  const sideSign: 1 | -1 = side === 'R' ? 1 : -1;
  const upperRange = readSingleParamAngleRange(
    manifest,
    `D_arm${side}_upper`,
    side === 'R' ? 'ParamArmR' : 'ParamArmL',
    sideSign
  );
  const forearmRange = readSingleParamAngleRange(
    manifest,
    `D_arm${side}_forearm`,
    side === 'R' ? 'ParamArmRBend' : 'ParamArmLBend',
    sideSign
  );
  const upperNegBase = upperRange ? upperRange.negMax : ARM_LIFT_NEG_MAX_DEG;
  const upperPosBase = upperRange ? upperRange.posMax : ARM_LIFT_POS_MAX_DEG;
  const forearmNegBase = forearmRange ? forearmRange.negMax : ARM_BEND_NEG_MAX_DEG;
  const forearmPosBase = forearmRange ? forearmRange.posMax : ARM_BEND_POS_MAX_DEG;
  return {
    upperNegLimit: Math.min(26.0, upperNegBase),
    upperPosLimit: Math.min(68.0, upperPosBase + 3.5),
    forearmNegLimit: Math.min(18.0, forearmNegBase),
    forearmPosLimit: Math.min(114.0, forearmPosBase + 0.55),
  };
}

interface ArmRestCalibration {
  isRelaxedRest: boolean;
  refUpperDeg: number;
  rigSignedRel2d: number;
  srcRestSignedRel2d: number;
  restBend3dDeg: number;
  restElev3dDeg: number;
}

function calibrateArmRestPose(
  frame0Pos: Float32Array,
  basis0: Basis3,
  sideSign: 1 | -1,
  shIdx: number,
  elIdx: number,
  wrIdx: number,
  rigUpperDeg: number,
  rigForearmDeg: number
): ArmRestCalibration {
  const rigSignedRel2d = wrapAngleDeg(rigForearmDeg - rigUpperDeg) * sideSign;
  const sh0 = readPos(frame0Pos, shIdx);
  const el0 = readPos(frame0Pos, elIdx);
  const wr0 = readPos(frame0Pos, wrIdx);
  const u0 = vecSub(el0, sh0);
  const f0 = vecSub(wr0, el0);
  const uLen0 = vecLen(u0);
  const fLen0 = vecLen(f0);

  if (uLen0 > 1e-6 && fLen0 > 1e-6) {
    const uDx0 = vecDot(u0, basis0.x);
    const uDy0 = -vecDot(u0, basis0.y);
    const fDx0 = vecDot(f0, basis0.x);
    const fDy0 = -vecDot(f0, basis0.y);
    const uProj0 = Math.hypot(uDx0, uDy0);
    const fProj0 = Math.hypot(fDx0, fDy0);
    const u0Norm = vecNorm(u0, [0, -1, 0]);
    const f0Norm = vecNorm(f0, [0, -1, 0]);
    const bend0Deg = Math.acos(clamp(vecDot(u0Norm, f0Norm), -1, 1)) * RAD_TO_DEG;
    const elev0Deg = Math.asin(clamp(vecDot(u0, basis0.y) / uLen0, -1, 1)) * RAD_TO_DEG;

    const isRelaxedRest =
      uDy0 > 0 &&
      fDy0 > 0 &&
      uProj0 > uLen0 * 0.25 &&
      fProj0 > fLen0 * 0.25 &&
      bend0Deg < 45;

    if (isRelaxedRest) {
      const restSrcUpperDeg = Math.atan2(uDy0, uDx0) * RAD_TO_DEG;
      const restSrcForearmDeg = Math.atan2(fDy0, fDx0) * RAD_TO_DEG;
      return {
        isRelaxedRest: true,
        refUpperDeg: restSrcUpperDeg,
        rigSignedRel2d,
        srcRestSignedRel2d: wrapAngleDeg(restSrcForearmDeg - restSrcUpperDeg) * sideSign,
        restBend3dDeg: bend0Deg,
        restElev3dDeg: elev0Deg,
      };
    }
  }

  return {
    isRelaxedRest: false,
    refUpperDeg: rigUpperDeg,
    rigSignedRel2d,
    srcRestSignedRel2d: rigSignedRel2d,
    restBend3dDeg: 0,
    restElev3dDeg: -70,
  };
}

interface ArmChannelBuffers {
  upperAngleDeg: number[];
  upperScale: number[];
  forearmAngleDeg: number[];
  forearmLocalScale: number[];
  paramArm: number[];
  paramBend: number[];
  paramWrist: number[];
  drawOrderOffset: number[];
  hasWrist: boolean;
}

/**
 * Retargets a 3D `SkeletonPoseSequence` (from `.bvh` or Kimodo/SOMA/SMPL-X JSON)
 * into a Live2D `MotionClip` with synchronized facial/body `tracks` and exact
 * `boneOverrideTracks` (`mode: 'override'` on `D_arm{R,L}_upper` & `D_arm{R,L}_forearm`
 * to prevent double-rotation while keeping hand supination & wrist-lag physics active).
 */
export function retargetSkeletonToMotionClip(
  seq: SkeletonPoseSequence,
  manifest?: RigManifest | null,
  options?: RetargetOptions
): MotionClip {
  const frameCount = seq.framesWorldPos.length;
  if (frameCount === 0) {
    throw new Error('retargetSkeletonToMotionClip: sequence has 0 frames');
  }

  const fps = Number.isFinite(seq.fps) && seq.fps > 0 ? seq.fps : 30;
  const duration = frameCount > 1 ? (frameCount - 1) / fps : 1 / fps;
  const maxFps = options?.maxFps ?? 30;
  const simplify = options?.simplify ?? true;
  const minForeshorten = clamp(options?.minForeshortenScale ?? 0.62, 0.35, 1.0);
  const smoothWindow = Math.max(0, Math.trunc(options?.smoothWindow ?? 0));
  const rigSafeLimits = options?.rigSafeLimits ?? seq.sourceFormat === 'kimodo';

  const joints = resolveCanonicalUpperJoints(seq.jointNames);

  // Subject facing basis on frame 0
  const frame0Pos = seq.framesWorldPos[0];
  const basis0 = computeBasisFromPosBuffer(frame0Pos, joints);

  const pelvis0: Vec3 = joints.pelvis >= 0 ? readPos(frame0Pos, joints.pelvis) : [0, 0, 0];
  const upperTorsoIdx =
    joints.neck >= 0 ? joints.neck : joints.chest >= 0 ? joints.chest : joints.head;
  const neck0: Vec3 =
    upperTorsoIdx >= 0 ? readPos(frame0Pos, upperTorsoIdx) : [pelvis0[0], pelvis0[1] + 0.5, pelvis0[2]];
  const torsoHeight = Math.max(1e-4, vecLen(vecSub(neck0, pelvis0)));
  const torsoWidth = (() => {
    if (joints.leftShoulder >= 0 && joints.rightShoulder >= 0) {
      const lSh0 = readPos(frame0Pos, joints.leftShoulder);
      const rSh0 = readPos(frame0Pos, joints.rightShoulder);
      return Math.max(torsoHeight * 0.35, vecLen(vecSub(lSh0, rSh0)));
    }
    return torsoHeight * 0.55;
  })();

  // Rest spine segment directions in basis0 (for relative spinal curvature)
  const spineIdx = joints.spine >= 0 ? joints.spine : joints.pelvis;
  const chestIdx = joints.chest >= 0 ? joints.chest : spineIdx;

  const getSegRollDegInBasis0 = (buf: Float32Array, fromIdx: number, toIdx: number): number => {
    if (fromIdx < 0 || toIdx < 0 || fromIdx === toIdx) return 0;
    const v = vecSub(readPos(buf, toIdx), readPos(buf, fromIdx));
    if (vecLen(v) < 1e-6) return 0;
    const sx = vecDot(v, basis0.x);
    const sy = vecDot(v, basis0.y);
    return Math.atan2(sx, sy) * RAD_TO_DEG;
  };

  const restLowerSegRoll = getSegRollDegInBasis0(frame0Pos, joints.pelvis, spineIdx);
  const restMidSegRoll = getSegRollDegInBasis0(frame0Pos, spineIdx, chestIdx);
  const restUpperSegRoll = getSegRollDegInBasis0(frame0Pos, chestIdx, upperTorsoIdx);

  // Rest head direction in frame-0 chest basis (used for position-only fallback)
  const restHeadDirInBasis0 = (() => {
    if (joints.head >= 0 && joints.neck >= 0) {
      const hv = vecNorm(vecSub(readPos(frame0Pos, joints.head), readPos(frame0Pos, joints.neck)), basis0.y);
      return {
        pitch: -Math.atan2(vecDot(hv, basis0.z), vecDot(hv, basis0.y)) * RAD_TO_DEG,
        roll: Math.atan2(vecDot(hv, basis0.x), vecDot(hv, basis0.y)) * RAD_TO_DEG,
      };
    }
    return { pitch: 0, roll: 0 };
  })();

  const restEyeRefInBasis0 = (() => {
    if (joints.leftEye >= 0 && joints.rightEye >= 0) {
      const lEye = readPos(frame0Pos, joints.leftEye);
      const rEye = readPos(frame0Pos, joints.rightEye);
      const ev = vecNorm(vecSub(lEye, rEye), basis0.x);
      const yaw = Math.atan2(-vecDot(ev, basis0.z), vecDot(ev, basis0.x)) * RAD_TO_DEG;
      let pitch = 0;
      if (joints.head >= 0) {
        const headPos0 = readPos(frame0Pos, joints.head);
        const eyeMid0: Vec3 = [
          (lEye[0] + rEye[0]) * 0.5,
          (lEye[1] + rEye[1]) * 0.5,
          (lEye[2] + rEye[2]) * 0.5,
        ];
        const ef = vecSub(eyeMid0, headPos0);
        if (vecLen(ef) > 1e-5) {
          const efNorm = vecNorm(ef, basis0.z);
          pitch = Math.atan2(vecDot(efNorm, basis0.y), Math.max(1e-4, vecDot(efNorm, basis0.z))) * RAD_TO_DEG;
        }
      }
      return { yaw, pitch };
    }
    return { yaw: 0, pitch: 0 };
  })();

  // Rest 2D arm axis angles from manifest (or A-pose defaults)
  const restArmR = getRestArmAnglesDeg(manifest, 'R');
  const restArmL = getRestArmAnglesDeg(manifest, 'L');
  const armLimitsR = getRigArmAngleLimits(manifest, 'R');
  const armLimitsL = getRigArmAngleLimits(manifest, 'L');

  // Frame-0 head/chest rotation zeroing in subject basis:
  // M_subj(f) = (basis0^T * R_chest(0)) * (R_chest(f)^T * R_head(f)) * (basis0^T * R_head(0))^T
  // Equals I at frame 0 (eliminating static SOMA-30 bone-axis offsets with zero cross-axis roll leak)
  // and reduces identically to R_chest(f)^T * R_head(f) when frame-0 rotations are identity.
  const headRotIdx = joints.head >= 0 ? joints.head : joints.neck;
  const torsoRotIdx =
    joints.chest >= 0 ? joints.chest : joints.spine >= 0 ? joints.spine : joints.pelvis;
  const hasSeparateTorsoRot = torsoRotIdx >= 0 && torsoRotIdx !== headRotIdx;
  const frame0Rot = seq.framesWorldRot?.[0];
  let headChest0InSubj: Float32Array | null = null;
  let headRot0InSubj: Float32Array | null = null;
  if (frame0Rot && headRotIdx >= 0) {
    headChest0InSubj = new Float32Array(9);
    headRot0InSubj = new Float32Array(9);
    mat3MulTransposeA(basis0.mat, 0, frame0Rot, headRotIdx * 9, headRot0InSubj, 0);
    if (hasSeparateTorsoRot) {
      mat3MulTransposeA(basis0.mat, 0, frame0Rot, torsoRotIdx * 9, headChest0InSubj, 0);
    } else {
      const m = basis0.mat;
      headChest0InSubj.set([
        m[0], m[3], m[6],
        m[1], m[4], m[7],
        m[2], m[5], m[8],
      ]);
    }
  }

  // Per-frame signal buffers
  const rawTimes = new Array<number>(frameCount);
  const angleXArr = new Array<number>(frameCount);
  const angleYArr = new Array<number>(frameCount);
  const angleZArr = new Array<number>(frameCount);
  const bodyAngleXArr = new Array<number>(frameCount);
  const bodyAngleYArr = new Array<number>(frameCount);
  const bodyAngleZArr = new Array<number>(frameCount);
  const bodyOffsetYArr = new Array<number>(frameCount);

  const spinePelvisAngle = new Array<number>(frameCount);
  const spinePelvisTx = new Array<number>(frameCount);
  const spinePelvisTy = new Array<number>(frameCount);
  const spineWaistAngle = new Array<number>(frameCount);
  const spineWaistTx = new Array<number>(frameCount);
  const spineWaistTy = new Array<number>(frameCount);
  const spineChestAngle = new Array<number>(frameCount);
  const spineChestTx = new Array<number>(frameCount);
  const spineChestTy = new Array<number>(frameCount);

  const hasRightArm =
    joints.rightShoulder >= 0 && joints.rightElbow >= 0 && joints.rightWrist >= 0;
  const hasLeftArm =
    joints.leftShoulder >= 0 && joints.leftElbow >= 0 && joints.leftWrist >= 0;

  const makeArmBuf = (hasWrist: boolean): ArmChannelBuffers => ({
    upperAngleDeg: new Array<number>(frameCount).fill(0),
    upperScale: new Array<number>(frameCount).fill(1),
    forearmAngleDeg: new Array<number>(frameCount).fill(0),
    forearmLocalScale: new Array<number>(frameCount).fill(1),
    paramArm: new Array<number>(frameCount).fill(0),
    paramBend: new Array<number>(frameCount).fill(0),
    paramWrist: new Array<number>(frameCount).fill(0),
    drawOrderOffset: new Array<number>(frameCount).fill(0),
    hasWrist,
  });

  const armR = makeArmBuf(hasRightArm && joints.rightHandTip >= 0);
  const armL = makeArmBuf(hasLeftArm && joints.leftHandTip >= 0);

  const armCalR =
    rigSafeLimits && hasRightArm
      ? calibrateArmRestPose(
          frame0Pos,
          basis0,
          1,
          joints.rightShoulder,
          joints.rightElbow,
          joints.rightWrist,
          restArmR.upperDeg,
          restArmR.forearmDeg
        )
      : null;
  const armCalL =
    rigSafeLimits && hasLeftArm
      ? calibrateArmRestPose(
          frame0Pos,
          basis0,
          -1,
          joints.leftShoulder,
          joints.leftElbow,
          joints.leftWrist,
          restArmL.upperDeg,
          restArmL.forearmDeg
        )
      : null;

  // Scratch 3x3 matrices for rotation extraction
  const tmpRelRot = new Float32Array(9);
  const tmpSubjRot = new Float32Array(9);
  const tmpFinalRot = new Float32Array(9);

  // Previous unwrapped arm angles for temporal continuity
  let prevUpperR = 55; // anatomical center for Right upper arm (+side)
  let prevForearmR = 45;
  let prevUpperL = -55; // anatomical center for Left upper arm (-side)
  let prevForearmL = -45;

  const maxForearmLocalScale = 1 / minForeshorten;

  for (let f = 0; f < frameCount; f++) {
    rawTimes[f] = f / fps;
    const posBuf = seq.framesWorldPos[f];
    const rotBuf = seq.framesWorldRot?.[f];

    // --- 1. Torso & Spine ---
    const pelvisPos = joints.pelvis >= 0 ? readPos(posBuf, joints.pelvis) : pelvis0;
    const neckPos = upperTorsoIdx >= 0 ? readPos(posBuf, upperTorsoIdx) : neck0;
    const torsoVec = vecSub(neckPos, pelvisPos);
    const curTorsoLen = Math.max(1e-4, vecLen(torsoVec));

    const torsoSx = vecDot(torsoVec, basis0.x);
    const torsoSy = vecDot(torsoVec, basis0.y);
    const torsoSz = vecDot(torsoVec, basis0.z);

    // Torso roll (+ = leaning toward viewer's right / clockwise on screen)
    const rawTorsoRollDeg = Math.atan2(torsoSx, Math.max(1e-4, torsoSy)) * RAD_TO_DEG;
    const clampedTorsoRollDeg = clamp(rawTorsoRollDeg, -20, 20);

    // Torso pitch (+ = leaning back / chest lift, - = bowing forward)
    const rawTorsoPitchDeg = -Math.atan2(torsoSz, Math.max(1e-4, torsoSy)) * RAD_TO_DEG;

    // Current torso frame (T_x, T_y, T_z) for torso yaw & head fallback
    const curBasis = computeBasisFromPosBuffer(posBuf, joints);
    const rawTorsoYawDeg = Math.atan2(vecDot(curBasis.z, basis0.x), vecDot(curBasis.z, basis0.z)) * RAD_TO_DEG;

    const bodyAngleX = clamp(rawTorsoYawDeg, -15, 15);
    const bodyAngleY = clamp(rawTorsoPitchDeg, -10, 10);
    const bodyAngleZ = clamp(clampedTorsoRollDeg, -12, 12);

    // Pelvis vertical bounce normalized by torso height
    const pelvisDelta = vecSub(pelvisPos, pelvis0);
    const deltaYNorm = vecDot(pelvisDelta, basis0.y) / torsoHeight;
    const deltaXNorm = vecDot(pelvisDelta, basis0.x) / torsoHeight;
    const bodyOffsetY = clamp(deltaYNorm * 2.5, -1, 1);

    bodyAngleXArr[f] = bodyAngleX;
    bodyAngleYArr[f] = bodyAngleY;
    bodyAngleZArr[f] = bodyAngleZ;
    bodyOffsetYArr[f] = bodyOffsetY;

    // 3-bone spine distribution:
    // D_body_offset already applies `0.52 * ParamBodyAngleZ`, so spine bones carry the remainder
    // plus subtle zero-sum S-curve curvature from lower/mid/upper spine segments (no double-roll!).
    const remainderRoll = clampedTorsoRollDeg - BODY_OFFSET_Z_RATIO * bodyAngleZ;
    const dLower = wrapAngleDeg(getSegRollDegInBasis0(posBuf, joints.pelvis, spineIdx) - restLowerSegRoll);
    const dMid = wrapAngleDeg(getSegRollDegInBasis0(posBuf, spineIdx, chestIdx) - restMidSegRoll);
    const dUpper = wrapAngleDeg(getSegRollDegInBasis0(posBuf, chestIdx, upperTorsoIdx) - restUpperSegRoll);
    const meanSeg = (dLower + dMid + dUpper) / 3;
    const curveScale = 0.25;

    const spPelvisDeg = clamp(remainderRoll * 0.28 + (dLower - meanSeg) * curveScale, -9, 9);
    const spWaistDeg = clamp(remainderRoll * 0.34 + (dMid - meanSeg) * curveScale, -9, 9);
    const spChestDeg = clamp(remainderRoll * 0.38 + (dUpper - meanSeg) * curveScale, -9, 9);

    const swayTx = clamp(deltaXNorm * 32, -22, 22);
    const stretchTy = clamp((curTorsoLen / torsoHeight - 1) * 14, -6, 6);

    spinePelvisAngle[f] = spPelvisDeg;
    spinePelvisTx[f] = swayTx * 0.5;
    spinePelvisTy[f] = 0;

    spineWaistAngle[f] = spWaistDeg;
    spineWaistTx[f] = swayTx * 0.3;
    spineWaistTy[f] = -stretchTy * 0.45;

    spineChestAngle[f] = spChestDeg;
    spineChestTx[f] = swayTx * 0.2;
    spineChestTy[f] = -stretchTy * 0.55;

    // Total world-space roll accumulated on D_spine_chest (parent of arms and neck)
    const chestWorldRollDeg =
      BODY_OFFSET_Z_RATIO * bodyAngleZ + spPelvisDeg + spWaistDeg + spChestDeg;

    // --- 2. Head & Neck 2.5D Angles ---
    let headAngleX = 0;
    let headAngleY = 0;
    let headAngleZ = 0;

    if (rotBuf && headRotIdx >= 0 && headChest0InSubj && headRot0InSubj) {
      // Exact frame-0-zeroed relative rotation in subject basis:
      // M_subj(f) = (basis0^T * R_chest(0)) * (R_chest(f)^T * R_head(f)) * (basis0^T * R_head(0))^T
      if (hasSeparateTorsoRot) {
        mat3MulTransposeA(rotBuf, torsoRotIdx * 9, rotBuf, headRotIdx * 9, tmpRelRot, 0);
      } else {
        tmpRelRot.set(rotBuf.subarray(headRotIdx * 9, headRotIdx * 9 + 9));
      }
      mat3Mul(headChest0InSubj, 0, tmpRelRot, 0, tmpSubjRot, 0);
      mat3MulTransposeB(tmpSubjRot, 0, headRot0InSubj, 0, tmpFinalRot, 0);

      const extracted = extractHeadAnglesFromSubjectMatrix(tmpFinalRot);
      // Note: D_neck/D_head_rot inherit chestWorldRollDeg from D_spine_chest, so relative
      // roll extracted from R_chest^T * R_head avoids double-rolling on top of torso lean!
      // For yaw/pitch, couple a modest share of torso yaw/pitch so global gaze feels natural.
      headAngleX = extracted.angleX + bodyAngleX * 0.25;
      headAngleY = extracted.angleY + bodyAngleY * 0.2;
      headAngleZ = extracted.angleZ;
    } else if (joints.head >= 0 && joints.neck >= 0) {
      // Position-only fallback (e.g. Kimodo posed_joints without rotation matrices)
      const headPos = readPos(posBuf, joints.head);
      const neckJointPos = readPos(posBuf, joints.neck);
      const hVec = vecNorm(vecSub(headPos, neckJointPos), curBasis.y);

      const hx = vecDot(hVec, curBasis.x);
      const hy = Math.max(1e-4, vecDot(hVec, curBasis.y));
      const hz = vecDot(hVec, curBasis.z);

      headAngleY = -Math.atan2(hz, hy) * RAD_TO_DEG - restHeadDirInBasis0.pitch;
      headAngleZ = Math.atan2(hx, hy) * RAD_TO_DEG - restHeadDirInBasis0.roll;

      if (joints.leftEye >= 0 && joints.rightEye >= 0) {
        // SOMASkel30 / SOMASkel77 / SMPL-X have LeftEye & RightEye -> exact head yaw!
        const eyeLine = vecNorm(
          vecSub(readPos(posBuf, joints.leftEye), readPos(posBuf, joints.rightEye)),
          curBasis.x
        );
        const rawEyeYaw =
          Math.atan2(-vecDot(eyeLine, curBasis.z), vecDot(eyeLine, curBasis.x)) * RAD_TO_DEG;
        headAngleX = wrapAngleDeg(rawEyeYaw - restEyeRefInBasis0.yaw) + bodyAngleX * 0.25;

        // Also refine pitch from midpoint(eyes) -> head relative to frame-0 neutral
        const lEye = readPos(posBuf, joints.leftEye);
        const rEye = readPos(posBuf, joints.rightEye);
        const eyeMid: Vec3 = [
          (lEye[0] + rEye[0]) * 0.5,
          (lEye[1] + rEye[1]) * 0.5,
          (lEye[2] + rEye[2]) * 0.5,
        ];
        const eyeFwd = vecSub(eyeMid, headPos);
        if (vecLen(eyeFwd) > 1e-5) {
          const efNorm = vecNorm(eyeFwd, curBasis.z);
          const eyePitch =
            Math.atan2(vecDot(efNorm, curBasis.y), Math.max(1e-4, vecDot(efNorm, curBasis.z))) *
              RAD_TO_DEG -
            restEyeRefInBasis0.pitch;
          headAngleY = headAngleY * 0.5 + eyePitch * 0.5;
        }
      } else if (joints.headEnd >= 0) {
        const tipVec = vecSub(readPos(posBuf, joints.headEnd), headPos);
        const tipLen = vecLen(tipVec);
        if (tipLen > 1e-5) {
          const tipZ = vecDot(tipVec, curBasis.z);
          const tipX = vecDot(tipVec, curBasis.x);
          if (Math.abs(tipZ) > tipLen * 0.15) {
            headAngleX = Math.atan2(tipX, tipZ) * RAD_TO_DEG;
          } else {
            headAngleX = bodyAngleX * 0.8 + headAngleZ * 0.25;
          }
        }
      } else {
        // Pure smpl22 without eyes/rotations: couple head yaw cleanly from torso yaw + neck tilt
        headAngleX = bodyAngleX * 0.85 + headAngleZ * 0.2;
      }
    }

    angleXArr[f] = clamp(finiteOr(headAngleX), -28, 28);
    angleYArr[f] = clamp(finiteOr(headAngleY), -28, 28);
    angleZArr[f] = clamp(finiteOr(headAngleZ), -28, 28);

    // --- 3. Left & Right 3-Segment Arms (Frontal 2D Projection + Clamped 2.5D Foreshortening) ---
    const chestPos: Vec3 =
      chestIdx >= 0
        ? readPos(posBuf, chestIdx)
        : [
            (pelvisPos[0] + neckPos[0]) * 0.5,
            (pelvisPos[1] + neckPos[1]) * 0.5,
            (pelvisPos[2] + neckPos[2]) * 0.5,
          ];

    const solveArm = (
      sideSign: 1 | -1,
      shIdx: number,
      elIdx: number,
      wrIdx: number,
      tipIdx: number,
      restUpperDeg: number,
      restForearmDeg: number,
      prevUpper: number,
      prevForearm: number,
      buf: ArmChannelBuffers,
      limits: RigArmAngleLimits,
      cal: ArmRestCalibration | null
    ): { upper: number; forearm: number } => {
      const sh = readPos(posBuf, shIdx);
      const el = readPos(posBuf, elIdx);
      const wr = readPos(posBuf, wrIdx);

      // Project 3D vectors onto frontal 2D screen plane (+X = basis0.x, +Y = -basis0.y)
      const u3 = vecSub(el, sh);
      const uLen3D = vecLen(u3);
      const uDx = vecDot(u3, basis0.x);
      const uDy = -vecDot(u3, basis0.y);
      const uProj2D = Math.hypot(uDx, uDy);
      const uProjRatio = uLen3D > 1e-6 ? uProj2D / uLen3D : 1.0;
      const uScale =
        uLen3D > 1e-6 ? clamp(uProjRatio, minForeshorten, 1.0) : 1.0;

      const f3 = vecSub(wr, el);
      const fLen3D = vecLen(f3);
      const fDx = vecDot(f3, basis0.x);
      const fDy = -vecDot(f3, basis0.y);
      const fProj2D = Math.hypot(fDx, fDy);
      const fProjRatio = fLen3D > 1e-6 ? fProj2D / fLen3D : 1.0;
      const fWorldScale =
        fLen3D > 1e-6 ? clamp(fProjRatio, minForeshorten, 1.0) : 1.0;

      let upperLocalDeg: number;
      let forearmLocalDeg: number;
      let nextPrevUpper: number;
      let nextPrevForearm: number;

      if (rigSafeLimits && cal) {
        const hasValidU2d = uLen3D > 1e-6 && uProj2D > uLen3D * 0.08;
        const targetUpperWorldDeg = hasValidU2d ? Math.atan2(uDy, uDx) * RAD_TO_DEG : cal.refUpperDeg;
        let rawUpperUnwrapped: number;
        if (hasValidU2d) {
          const rawUpperDelta = targetUpperWorldDeg - cal.refUpperDeg - chestWorldRollDeg;
          rawUpperUnwrapped = clamp(unwrapAngleNear(prevUpper, rawUpperDelta), -175, 175);
        } else {
          rawUpperUnwrapped = f === 0 ? 0 : prevUpper;
        }
        nextPrevUpper = rawUpperUnwrapped;

        // Smooth 3D forward-elevation lift coupling for forward-facing (+Z) waves
        let signedUpper = rawUpperUnwrapped * sideSign;
        if (uLen3D > 1e-6) {
          const uUpRatio = -uDy / uLen3D;
          const uFwdRatio = vecDot(u3, basis0.z) / uLen3D;
          const uElev3dDeg = Math.asin(clamp(uUpRatio, -1, 1)) * RAD_TO_DEG;
          const elevLiftDeg = Math.max(0, uElev3dDeg - cal.restElev3dDeg);
          const fwdWeight = smoothstep(0.25, 0.75, uFwdRatio);
          const elevWeight = smoothstep(-0.55, 0.05, uUpRatio);
          const projWeight = smoothstep(0.9, 0.35, uProjRatio);
          const liftCoupling = fwdWeight * elevWeight * projWeight;
          if (liftCoupling > 0 && elevLiftDeg * 0.85 > signedUpper) {
            signedUpper += (elevLiftDeg * 0.85 - signedUpper) * liftCoupling;
          }
        }

        const upperSafeSigned = softClampSigned(
          signedUpper,
          -limits.upperNegLimit,
          limits.upperPosLimit,
          0.65
        );
        upperLocalDeg = upperSafeSigned * sideSign;

        // 3D-guided anatomical elbow flexion with smooth frame-0 rest calibration fade
        const restFade = cal.isRelaxedRest ? smoothstep(50, 8, Math.abs(signedUpper)) : 0;
        const effRestRel2d =
          cal.rigSignedRel2d + (cal.srcRestSignedRel2d - cal.rigSignedRel2d) * restFade;
        const effRestBend3d = cal.restBend3dDeg * restFade;

        let bend3dDeg = 0;
        if (uLen3D > 1e-6 && fLen3D > 1e-6) {
          const u3Norm = vecNorm(u3, [0, -1, 0]);
          const f3Norm = vecNorm(f3, [0, -1, 0]);
          bend3dDeg = Math.acos(clamp(vecDot(u3Norm, f3Norm), -1, 1)) * RAD_TO_DEG;
        }
        const safe3dTarget = softClampSigned(
          bend3dDeg - effRestBend3d,
          -limits.forearmNegLimit,
          limits.forearmPosLimit,
          0.72
        );

        let signedForearm = safe3dTarget;
        if (hasValidU2d && fLen3D > 1e-6 && fProj2D > fLen3D * 0.08) {
          const targetForearmWorldDeg = Math.atan2(fDy, fDx) * RAD_TO_DEG;
          const signedRel2d = wrapAngleDeg(targetForearmWorldDeg - targetUpperWorldDeg) * sideSign;
          const raw2dTarget = signedRel2d - effRestRel2d;
          const safe2dTarget = softClampSigned(
            raw2dTarget,
            -limits.forearmNegLimit,
            limits.forearmPosLimit,
            0.72
          );

          // Blend cleanly to 3D flexion whenever foreshortened in Z, attempting backward
          // hyperextension, or approaching the ±180° 2D atan2 branch seam.
          const wProj = smoothstep(0.45, 0.78, fProjRatio) * smoothstep(0.2, 0.45, uProjRatio);
          const wBack = smoothstep(-18, 12, raw2dTarget);
          const wSeam = smoothstep(155, 100, signedRel2d);
          const w2d = wProj * wBack * wSeam;
          signedForearm = w2d * safe2dTarget + (1 - w2d) * safe3dTarget;
        }

        forearmLocalDeg = signedForearm * sideSign;
        nextPrevForearm = forearmLocalDeg;
      } else {
        if (uLen3D > 1e-6 && uProj2D > uLen3D * 0.08) {
          const targetUpperWorldDeg = Math.atan2(uDy, uDx) * RAD_TO_DEG;
          const rawUpperDelta = targetUpperWorldDeg - restUpperDeg - chestWorldRollDeg;
          upperLocalDeg = unwrapAngleNear(prevUpper, rawUpperDelta);
          upperLocalDeg = clamp(upperLocalDeg, -175, 175);
        } else {
          // Pointing nearly straight toward/away from camera: hold previous angle smoothly
          upperLocalDeg = f === 0 ? 0 : prevUpper;
        }
        nextPrevUpper = upperLocalDeg;

        // Forearm is a child of upper arm -> its inherited orientation is
        // `restForearmDeg + chestWorldRollDeg + upperLocalDeg`.
        // Computing exact residual delta guarantees ZERO double-rotation!
        if (fLen3D > 1e-6 && fProj2D > fLen3D * 0.08) {
          const targetForearmWorldDeg = Math.atan2(fDy, fDx) * RAD_TO_DEG;
          const inheritedForearmDeg = restForearmDeg + chestWorldRollDeg + upperLocalDeg;
          const rawForearmDelta = targetForearmWorldDeg - inheritedForearmDeg;
          forearmLocalDeg = unwrapAngleNear(prevForearm, rawForearmDelta);
          forearmLocalDeg = clamp(forearmLocalDeg, -175, 175);
        } else {
          forearmLocalDeg = f === 0 ? 0 : prevForearm;
        }
        nextPrevForearm = forearmLocalDeg;
      }

      // Compensate parent upper-arm isotropic scale so forearm achieves exact world foreshortening
      const forearmLocalScale = clamp(fWorldScale / Math.max(minForeshorten, uScale), minForeshorten, maxForearmLocalScale);

      buf.upperAngleDeg[f] = upperLocalDeg;
      buf.upperScale[f] = uScale;
      buf.forearmAngleDeg[f] = forearmLocalDeg;
      buf.forearmLocalScale[f] = forearmLocalScale;
      buf.paramArm[f] = mapUpperDeltaToArmParam(upperLocalDeg, sideSign);
      buf.paramBend[f] = mapForearmDeltaToBendParam(forearmLocalDeg, sideSign);

      // Depth-driven arm draw-order offset: lift forearm & hand in front of torso when crossing
      // in front of chest, or tuck behind when clearly reaching behind the torso.
      const wrRelChest = vecSub(wr, chestPos);
      const wristForwardZ = vecDot(wrRelChest, basis0.z) / torsoHeight;
      const wristCrossX = Math.abs(vecDot(wrRelChest, basis0.x));
      if (wristForwardZ > 0.16 && wristCrossX < torsoWidth * 0.55) {
        buf.drawOrderOffset[f] = 12;
      } else if (wristForwardZ < -0.18) {
        buf.drawOrderOffset[f] = -6;
      } else {
        buf.drawOrderOffset[f] = 0;
      }

      // Optional wrist bend when fingertip / hand-end joint exists
      if (tipIdx >= 0) {
        const h3 = vecSub(readPos(posBuf, tipIdx), wr);
        const hLen3D = vecLen(h3);
        const hDx = vecDot(h3, basis0.x);
        const hDy = -vecDot(h3, basis0.y);
        const hProj2D = Math.hypot(hDx, hDy);
        if (hLen3D > 1e-6 && hProj2D > hLen3D * 0.12 && fLen3D > 1e-6 && fProj2D > fLen3D * 0.12) {
          const handWorldDeg = Math.atan2(hDy, hDx) * RAD_TO_DEG;
          const forearmWorldDeg = Math.atan2(fDy, fDx) * RAD_TO_DEG;
          const wristDeltaDeg = clamp(wrapAngleDeg(handWorldDeg - forearmWorldDeg), -40, 40);
          buf.paramWrist[f] = clamp((wristDeltaDeg * sideSign) / 40, -1, 1);
        }
      }

      return { upper: nextPrevUpper, forearm: nextPrevForearm };
    };

    if (hasRightArm) {
      const nextR = solveArm(
        1,
        joints.rightShoulder,
        joints.rightElbow,
        joints.rightWrist,
        joints.rightHandTip,
        restArmR.upperDeg,
        restArmR.forearmDeg,
        prevUpperR,
        prevForearmR,
        armR,
        armLimitsR,
        armCalR
      );
      prevUpperR = nextR.upper;
      prevForearmR = nextR.forearm;
    }

    if (hasLeftArm) {
      const nextL = solveArm(
        -1,
        joints.leftShoulder,
        joints.leftElbow,
        joints.leftWrist,
        joints.leftHandTip,
        restArmL.upperDeg,
        restArmL.forearmDeg,
        prevUpperL,
        prevForearmL,
        armL,
        armLimitsL,
        armCalL
      );
      prevUpperL = nextL.upper;
      prevForearmL = nextL.forearm;
    }
  }

  // --- 4. Uniform Resampling (when input fps > maxFps) + Optional Smoothing ---
  let outTimes = rawTimes;
  const shouldResample = frameCount > 2 && fps > maxFps + 1;
  if (shouldResample) {
    const outCount = Math.max(2, Math.round(duration * maxFps) + 1);
    outTimes = new Array<number>(outCount);
    for (let i = 0; i < outCount; i++) {
      outTimes[i] = i === outCount - 1 ? duration : i / maxFps;
    }
  }

  const finalize = (series: number[], eps: number): MotionKeyframe[] => {
    const resampled = shouldResample ? resampleSeries(rawTimes, series, outTimes) : series;
    const smoothed = smoothWindow > 1 ? smoothSeriesZeroPhase(resampled, smoothWindow) : resampled;
    return buildKeyframes(outTimes, smoothed, simplify, eps);
  };

  // --- 5. Assemble MotionTracks & BoneOverrideTracks ---
  const tracks: MotionTrack[] = [
    { param: 'ParamAngleX', mode: 'override', keyframes: finalize(angleXArr, 0.08) },
    { param: 'ParamAngleY', mode: 'override', keyframes: finalize(angleYArr, 0.08) },
    { param: 'ParamAngleZ', mode: 'override', keyframes: finalize(angleZArr, 0.08) },
    { param: 'ParamBodyAngleX', mode: 'override', keyframes: finalize(bodyAngleXArr, 0.08) },
    { param: 'ParamBodyAngleY', mode: 'override', keyframes: finalize(bodyAngleYArr, 0.08) },
    { param: 'ParamBodyAngleZ', mode: 'override', keyframes: finalize(bodyAngleZArr, 0.08) },
    { param: 'ParamBodyOffsetY', mode: 'override', keyframes: finalize(bodyOffsetYArr, 0.003) },
  ];

  const boneOverrideTracks: BoneOverrideTrack[] = [
    { deformerId: 'D_spine_pelvis', channel: 'angleDeg', mode: 'override', keyframes: finalize(spinePelvisAngle, 0.06) },
    { deformerId: 'D_spine_pelvis', channel: 'tx', mode: 'override', keyframes: finalize(spinePelvisTx, 0.12) },
    { deformerId: 'D_spine_pelvis', channel: 'ty', mode: 'override', keyframes: finalize(spinePelvisTy, 0.12) },

    { deformerId: 'D_spine_waist', channel: 'angleDeg', mode: 'override', keyframes: finalize(spineWaistAngle, 0.06) },
    { deformerId: 'D_spine_waist', channel: 'tx', mode: 'override', keyframes: finalize(spineWaistTx, 0.12) },
    { deformerId: 'D_spine_waist', channel: 'ty', mode: 'override', keyframes: finalize(spineWaistTy, 0.12) },

    { deformerId: 'D_spine_chest', channel: 'angleDeg', mode: 'override', keyframes: finalize(spineChestAngle, 0.06) },
    { deformerId: 'D_spine_chest', channel: 'tx', mode: 'override', keyframes: finalize(spineChestTx, 0.12) },
    { deformerId: 'D_spine_chest', channel: 'ty', mode: 'override', keyframes: finalize(spineChestTy, 0.12) },
  ];

  const drawOrderTracks: DrawOrderTrack[] = [];

  const pushArmTracks = (side: 'R' | 'L', buf: ArmChannelBuffers): void => {
    const armParam: ParamId = side === 'R' ? 'ParamArmR' : 'ParamArmL';
    const bendParam: ParamId = side === 'R' ? 'ParamArmRBend' : 'ParamArmLBend';
    const wristParam: ParamId = side === 'R' ? 'ParamWristR' : 'ParamWristL';
    const upperId = `D_arm${side}_upper`;
    const forearmId = `D_arm${side}_forearm`;

    // Keep ParamArm* and ParamArm*Bend in sync so hand supination, sleeve crease tuck,
    // and ParamHand*Swing wrist-lag physics remain alive!
    tracks.push(
      { param: armParam, mode: 'override', keyframes: finalize(buf.paramArm, 0.003) },
      { param: bendParam, mode: 'override', keyframes: finalize(buf.paramBend, 0.003) }
    );
    if (buf.hasWrist) {
      tracks.push({ param: wristParam, mode: 'override', keyframes: finalize(buf.paramWrist, 0.005) });
    }

    // Emit mode: 'override' on D_arm{R,L}_upper and D_arm{R,L}_forearm angleDeg + scaleX/scaleY
    // so deformerEvaluator replaces keyform angles with exact retargeted angles (ZERO double-rotation!).
    const upperScaleKfs = finalize(buf.upperScale, 0.002);
    const forearmScaleKfs = finalize(buf.forearmLocalScale, 0.002);

    boneOverrideTracks.push(
      { deformerId: upperId, channel: 'angleDeg', mode: 'override', keyframes: finalize(buf.upperAngleDeg, 0.06) },
      { deformerId: upperId, channel: 'scaleX', mode: 'override', keyframes: upperScaleKfs },
      { deformerId: upperId, channel: 'scaleY', mode: 'override', keyframes: upperScaleKfs.map((k) => ({ ...k })) },

      { deformerId: forearmId, channel: 'angleDeg', mode: 'override', keyframes: finalize(buf.forearmAngleDeg, 0.06) },
      { deformerId: forearmId, channel: 'scaleX', mode: 'override', keyframes: forearmScaleKfs },
      { deformerId: forearmId, channel: 'scaleY', mode: 'override', keyframes: forearmScaleKfs.map((k) => ({ ...k })) }
    );

    let hasDrawOrderExcursion = false;
    for (let i = 0; i < buf.drawOrderOffset.length; i++) {
      if (Math.abs(buf.drawOrderOffset[i]) > 1e-3) {
        hasDrawOrderExcursion = true;
        break;
      }
    }
    if (hasDrawOrderExcursion) {
      const doKfs = finalize(buf.drawOrderOffset, 0.25);
      const armDrawOrderParts = [`arm_${side}_forearm`, `hand_${side}`, `hand_${side}_open`];
      for (const partId of armDrawOrderParts) {
        drawOrderTracks.push({
          partId,
          keyframes: doKfs.map((k) => ({ ...k })),
        });
      }
    }
  };

  if (hasRightArm) pushArmTracks('R', armR);
  if (hasLeftArm) pushArmTracks('L', armL);

  const safeDuration = round4(duration);
  const fadeIn = round4(Math.min(0.18, safeDuration * 0.15));
  const fadeOut = round4(Math.min(0.24, safeDuration * 0.2));

  return {
    id: `${seq.sourceFormat}_${slugify(seq.name)}`,
    name: seq.name,
    nameZh: seq.name,
    description: `${seq.sourceFormat.toUpperCase()} upper-body retarget (${frameCount} frames @ ${Math.round(fps)}fps, ${seq.jointNames.length} joints)`,
    duration: safeDuration,
    fadeIn,
    fadeOut,
    tracks,
    boneOverrideTracks,
    ...(drawOrderTracks.length > 0 ? { drawOrderTracks } : {}),
    sourceFormat: seq.sourceFormat,
  };
}

// ---------------------------------------------------------------------------
// 7. Utility: Sample BoneOverrideTracks at time t -> BoneOverrideMap
// ---------------------------------------------------------------------------

function sampleLinearKeyframes(keyframes: readonly MotionKeyframe[], t: number): number {
  const len = keyframes.length;
  if (len === 0) return 0;
  if (len === 1 || t <= keyframes[0].t) return keyframes[0].v;
  if (t >= keyframes[len - 1].t) return keyframes[len - 1].v;

  let lo = 0;
  let hi = len - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >>> 1;
    if (keyframes[mid].t <= t) {
      lo = mid;
    } else {
      hi = mid;
    }
  }

  const k0 = keyframes[lo];
  const k1 = keyframes[lo + 1];
  const span = k1.t - k0.t;
  if (span <= 1e-9) return k1.v;
  const alpha = (t - k0.t) / span;
  return k0.v + (k1.v - k0.v) * alpha;
}

/**
 * Evaluates a clip's `BoneOverrideTrack[]` at timestamp `t` (seconds) into a
 * `BoneOverrideMap` ready for `evaluateDeformerStates(tree, params, boneOverrides)`.
 */
export function evaluateBoneOverrideTracks(
  tracks: readonly BoneOverrideTrack[] | undefined,
  t: number
): BoneOverrideMap {
  const map: BoneOverrideMap = {};
  if (!tracks || tracks.length === 0) return map;

  for (let i = 0; i < tracks.length; i++) {
    const tr = tracks[i];
    const val = sampleLinearKeyframes(tr.keyframes, t);
    let entry: BoneOverride | undefined = map[tr.deformerId];
    if (!entry) {
      entry = { mode: tr.mode ?? 'add' };
      map[tr.deformerId] = entry;
    } else if (tr.mode === 'override') {
      entry.mode = 'override';
    }
    entry[tr.channel] = val;
  }

  return map;
}
