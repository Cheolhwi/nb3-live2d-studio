import {
  PARAM_DEFINITIONS,
  type MotionClip,
  type MotionKeyframe,
  type MotionTrack,
  type ParamId,
  type ParamValues,
} from '../types/live2d';

// ---------------------------------------------------------------------------
// 1. Canonical Apple ARKit-52 / NVIDIA Audio2Face-3D Blendshape Registry
// ---------------------------------------------------------------------------

/**
 * Canonical ordered list of all 52 Apple ARKit `ARFaceAnchor.BlendShapeLocation`
 * blendshape names (matching NVIDIA Audio2Face-3D export ordering).
 */
export const ARKIT_52_NAMES = [
  // Eyes (14)
  'eyeBlinkLeft',
  'eyeLookDownLeft',
  'eyeLookInLeft',
  'eyeLookOutLeft',
  'eyeLookUpLeft',
  'eyeSquintLeft',
  'eyeWideLeft',
  'eyeBlinkRight',
  'eyeLookDownRight',
  'eyeLookInRight',
  'eyeLookOutRight',
  'eyeLookUpRight',
  'eyeSquintRight',
  'eyeWideRight',
  // Jaw (4)
  'jawForward',
  'jawLeft',
  'jawRight',
  'jawOpen',
  // Mouth (23)
  'mouthClose',
  'mouthFunnel',
  'mouthPucker',
  'mouthLeft',
  'mouthRight',
  'mouthSmileLeft',
  'mouthSmileRight',
  'mouthFrownLeft',
  'mouthFrownRight',
  'mouthDimpleLeft',
  'mouthDimpleRight',
  'mouthStretchLeft',
  'mouthStretchRight',
  'mouthRollLower',
  'mouthRollUpper',
  'mouthShrugLower',
  'mouthShrugUpper',
  'mouthPressLeft',
  'mouthPressRight',
  'mouthLowerDownLeft',
  'mouthLowerDownRight',
  'mouthUpperUpLeft',
  'mouthUpperUpRight',
  // Brows (5)
  'browDownLeft',
  'browDownRight',
  'browInnerUp',
  'browOuterUpLeft',
  'browOuterUpRight',
  // Cheeks (3)
  'cheekPuff',
  'cheekSquintLeft',
  'cheekSquintRight',
  // Nose (2)
  'noseSneerLeft',
  'noseSneerRight',
  // Tongue (1)
  'tongueOut',
] as const;

export type ArkitBlendshapeName = (typeof ARKIT_52_NAMES)[number];

const ARKIT_NORMALIZED_LOOKUP: ReadonlyMap<string, ArkitBlendshapeName> = (() => {
  const map = new Map<string, ArkitBlendshapeName>();
  for (const name of ARKIT_52_NAMES) {
    map.set(name.toLowerCase(), name);
  }
  return map;
})();

const KNOWN_BLENDSHAPE_PREFIX = /^(?:blendshapes?|bs|arkit|a2f|face)[._:\-/]/i;

/**
 * Normalizes any ARKit / NVIDIA Audio2Face-3D / LiveLink blendshape name
 * (e.g. `blendShapes.jawOpen`, `blendShapes.JawOpen`, `JawOpen`, `jaw_open`,
 * `eyeBlink_L`, `mouthSmileR`) to its canonical camelCase `ArkitBlendshapeName`.
 * Returns `null` for unrecognized names.
 */
export function normalizeArkitBlendshapeName(rawName: string): ArkitBlendshapeName | null {
  if (typeof rawName !== 'string') return null;
  let cleaned = rawName.trim().replace(/^["']+|["']+$/g, '').trim();
  if (!cleaned) return null;

  // Strip one or more namespace prefixes such as `blendShapes.` or `ARKit.`
  while (KNOWN_BLENDSHAPE_PREFIX.test(cleaned)) {
    cleaned = cleaned.replace(KNOWN_BLENDSHAPE_PREFIX, '');
  }

  // Expand shorthand side suffixes (`eyeBlink_L`, `eyeBlink-R`, `mouthSmileL`, `browDownR`)
  // before lowercasing so words like `mouthFunnel` or `mouthRollLower` are untouched.
  if (/[_\-\s]l$/i.test(cleaned)) {
    cleaned = cleaned.replace(/[_\-\s]l$/i, 'Left');
  } else if (/[_\-\s]r$/i.test(cleaned)) {
    cleaned = cleaned.replace(/[_\-\s]r$/i, 'Right');
  } else if (/[a-z]L$/.test(cleaned)) {
    cleaned = `${cleaned.slice(0, -1)}Left`;
  } else if (/[a-z]R$/.test(cleaned)) {
    cleaned = `${cleaned.slice(0, -1)}Right`;
  }

  const key = cleaned.replace(/[^a-zA-Z0-9]/g, '').toLowerCase();
  return ARKIT_NORMALIZED_LOOKUP.get(key) ?? null;
}

/**
 * Normalizes a raw blendshape dictionary to canonical `ArkitBlendshapeName` keys
 * with finite values clamped to `[0, 1]`.
 */
export function normalizeArkitBlendshapes(
  raw: Partial<Record<string, number>>
): Partial<Record<ArkitBlendshapeName, number>> {
  const out: Partial<Record<ArkitBlendshapeName, number>> = {};
  if (!raw || typeof raw !== 'object') return out;
  for (const [key, val] of Object.entries(raw)) {
    if (typeof val !== 'number' || !Number.isFinite(val)) continue;
    const canonical = normalizeArkitBlendshapeName(key);
    if (!canonical) continue;
    out[canonical] = clamp(val, 0, 1);
  }
  return out;
}

// ---------------------------------------------------------------------------
// 2. Parameter Bounds & Math Utilities
// ---------------------------------------------------------------------------

const PARAM_BOUNDS: ReadonlyMap<ParamId, { min: number; max: number; defaultValue: number }> =
  new Map(
    PARAM_DEFINITIONS.map((d) => [
      d.id,
      { min: d.min, max: d.max, defaultValue: d.defaultValue },
    ])
  );

const RAD_TO_DEG = 180 / Math.PI;
const DEG_TO_RAD = Math.PI / 180;

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function clampParam(id: ParamId, value: number): number {
  const bounds = PARAM_BOUNDS.get(id);
  return bounds ? clamp(value, bounds.min, bounds.max) : value;
}

// ---------------------------------------------------------------------------
// 3. OneEuroFilter (Casiez, Roussel, Vogel 2012)
// ---------------------------------------------------------------------------

export interface OneEuroFilterConfig {
  /** Minimum cutoff frequency in Hz (lower = smoother at rest). Default: 1.0 */
  minCutoff?: number;
  /** Speed coefficient (higher = less lag during rapid motion). Default: 0.007 */
  beta?: number;
  /** Cutoff frequency in Hz for derivative estimation. Default: 1.0 */
  dCutoff?: number;
}

function smoothingFactor(dtSec: number, cutoffHz: number): number {
  const r = 2 * Math.PI * cutoffHz * dtSec;
  return r / (r + 1);
}

/**
 * Adaptive speed-dependent low-pass filter (1€ Filter) for jitter-free
 * real-time facial tracking (Audio2Face WebSocket / webcam ARKit streams).
 */
export class OneEuroFilter {
  public minCutoff: number;
  public beta: number;
  public dCutoff: number;

  private xPrev: number | null = null;
  private dxPrev = 0;
  private tPrev: number | null = null;

  constructor(config?: OneEuroFilterConfig);
  constructor(minCutoff?: number, beta?: number, dCutoff?: number);
  constructor(
    minCutoffOrConfig?: number | OneEuroFilterConfig,
    beta?: number,
    dCutoff?: number
  ) {
    if (typeof minCutoffOrConfig === 'object' && minCutoffOrConfig !== null) {
      this.minCutoff = Math.max(1e-4, minCutoffOrConfig.minCutoff ?? 1.0);
      this.beta = Math.max(0, minCutoffOrConfig.beta ?? 0.007);
      this.dCutoff = Math.max(1e-4, minCutoffOrConfig.dCutoff ?? 1.0);
    } else {
      this.minCutoff = Math.max(1e-4, minCutoffOrConfig ?? 1.0);
      this.beta = Math.max(0, beta ?? 0.007);
      this.dCutoff = Math.max(1e-4, dCutoff ?? 1.0);
    }
  }

  public get lastValue(): number | null {
    return this.xPrev;
  }

  public get lastTimestamp(): number | null {
    return this.tPrev;
  }

  public reset(): void {
    this.xPrev = null;
    this.dxPrev = 0;
    this.tPrev = null;
  }

  public clone(): OneEuroFilter {
    const copy = new OneEuroFilter(this.minCutoff, this.beta, this.dCutoff);
    copy.xPrev = this.xPrev;
    copy.dxPrev = this.dxPrev;
    copy.tPrev = this.tPrev;
    return copy;
  }

  /**
   * Filters a scalar sample at monotonic timestamp `timestampSec` (in seconds).
   * If `timestampSec` is omitted, advances internal time by `1 / 60` s.
   */
  public filter(value: number, timestampSec?: number): number {
    if (!Number.isFinite(value)) {
      return this.xPrev ?? 0;
    }

    const t =
      typeof timestampSec === 'number' && Number.isFinite(timestampSec)
        ? timestampSec
        : this.tPrev === null
          ? 0
          : this.tPrev + 1 / 60;

    if (this.xPrev === null || this.tPrev === null) {
      this.xPrev = value;
      this.dxPrev = 0;
      this.tPrev = t;
      return value;
    }

    const dt = t - this.tPrev;
    if (dt <= 1e-9) {
      return this.xPrev;
    }

    this.tPrev = t;
    return this.stepWithDt(value, dt);
  }

  /**
   * Filters a scalar sample given an explicit positive frame delta `dtSec`.
   */
  public filterWithDt(value: number, dtSec: number): number {
    if (!Number.isFinite(value)) {
      return this.xPrev ?? 0;
    }
    const dt = Number.isFinite(dtSec) && dtSec > 1e-9 ? dtSec : 1 / 60;

    if (this.xPrev === null) {
      this.xPrev = value;
      this.dxPrev = 0;
      this.tPrev = 0;
      return value;
    }

    this.tPrev = (this.tPrev ?? 0) + dt;
    return this.stepWithDt(value, dt);
  }

  private stepWithDt(value: number, dt: number): number {
    const xPrev = this.xPrev as number;
    const dx = (value - xPrev) / dt;
    const aD = smoothingFactor(dt, this.dCutoff);
    const dxHat = aD * dx + (1 - aD) * this.dxPrev;

    const cutoff = this.minCutoff + this.beta * Math.abs(dxHat);
    const a = smoothingFactor(dt, cutoff);
    const xHat = a * value + (1 - a) * xPrev;

    this.xPrev = xHat;
    this.dxPrev = dxHat;
    return xHat;
  }
}

// ---------------------------------------------------------------------------
// 4. 3x3 Head Rotation Matrix <-> Euler Degrees (YXZ Intrinsic: Ry * Rx * Rz)
// ---------------------------------------------------------------------------

export interface HeadEulerDeg {
  yawDeg: number;
  pitchDeg: number;
  rollDeg: number;
}

/**
 * Extracts `{ yawDeg, pitchDeg, rollDeg }` from a 9-element row-major 3×3
 * rotation matrix (`R = Ry(yaw) * Rx(pitch) * Rz(roll)` in right-handed Y-up
 * coordinates, matching ARKit / NVIDIA Audio2Face-3D head rotation exports).
 *
 * Applies row Gram-Schmidt orthonormalization so noisy ML pose matrices never
 * produce `NaN` or scale drift, and handles gimbal lock at `|pitch| ≈ 90°`.
 */
export function rotationMatrix3x3ToEulerDeg(matrix3x3: readonly number[]): HeadEulerDeg {
  if (!Array.isArray(matrix3x3) || matrix3x3.length < 9) {
    return { yawDeg: 0, pitchDeg: 0, rollDeg: 0 };
  }
  for (let i = 0; i < 9; i++) {
    if (typeof matrix3x3[i] !== 'number' || !Number.isFinite(matrix3x3[i])) {
      return { yawDeg: 0, pitchDeg: 0, rollDeg: 0 };
    }
  }

  // Row vectors with Gram-Schmidt orthonormalization to guard against scale/drift
  let r00 = matrix3x3[0];
  let r01 = matrix3x3[1];
  let r02 = matrix3x3[2];
  const len0 = Math.hypot(r00, r01, r02);
  if (len0 < 1e-8) return { yawDeg: 0, pitchDeg: 0, rollDeg: 0 };
  r00 /= len0;
  r01 /= len0;
  r02 /= len0;

  let r10 = matrix3x3[3];
  let r11 = matrix3x3[4];
  let r12 = matrix3x3[5];
  const dot01 = r00 * r10 + r01 * r11 + r02 * r12;
  r10 -= dot01 * r00;
  r11 -= dot01 * r01;
  r12 -= dot01 * r02;
  const len1 = Math.hypot(r10, r11, r12);
  if (len1 < 1e-8) return { yawDeg: 0, pitchDeg: 0, rollDeg: 0 };
  r10 /= len1;
  r11 /= len1;
  r12 /= len1;

  // Row 2 = Row 0 × Row 1 guarantees right-handed det(R) = +1 (only r20 and r22 needed)
  const r20 = r01 * r12 - r02 * r11;
  const r22 = r00 * r11 - r01 * r10;

  // For R = Ry(yaw) * Rx(pitch) * Rz(roll):
  //   r02 =  sin(yaw) * cos(pitch)
  //   r10 =  cos(pitch) * sin(roll)
  //   r11 =  cos(pitch) * cos(roll)
  //   r12 = -sin(pitch)
  //   r22 =  cos(yaw) * cos(pitch)
  const sinPitch = clamp(-r12, -1, 1);
  const pitchRad = Math.asin(sinPitch);
  const cosPitch = Math.cos(pitchRad);

  let yawRad: number;
  let rollRad: number;
  if (Math.abs(cosPitch) > 1e-5) {
    yawRad = Math.atan2(r02, r22);
    rollRad = Math.atan2(r10, r11);
  } else {
    // Gimbal lock fallback: collapse roll to 0 and solve yaw from r00 / r20
    rollRad = 0;
    yawRad = Math.atan2(-r20, r00);
  }

  return {
    yawDeg: yawRad * RAD_TO_DEG,
    pitchDeg: pitchRad * RAD_TO_DEG,
    rollDeg: rollRad * RAD_TO_DEG,
  };
}

/**
 * Composes a row-major 3×3 rotation matrix `R = Ry(yaw) * Rx(pitch) * Rz(roll)`
 * from Euler angles in degrees (inverse of `rotationMatrix3x3ToEulerDeg`).
 */
export function eulerDegToRotationMatrix3x3(
  yawDeg: number,
  pitchDeg: number,
  rollDeg: number
): number[] {
  const cy = Math.cos(yawDeg * DEG_TO_RAD);
  const sy = Math.sin(yawDeg * DEG_TO_RAD);
  const cp = Math.cos(pitchDeg * DEG_TO_RAD);
  const sp = Math.sin(pitchDeg * DEG_TO_RAD);
  const cr = Math.cos(rollDeg * DEG_TO_RAD);
  const sr = Math.sin(rollDeg * DEG_TO_RAD);

  return [
    cy * cr + sy * sp * sr,
    -cy * sr + sy * sp * cr,
    sy * cp,
    cp * sr,
    cp * cr,
    -sp,
    -sy * cr + cy * sp * sr,
    sy * sr + cy * sp * cr,
    cy * cp,
  ];
}

function flattenMatrix3x3(raw: unknown): number[] | undefined {
  if (!Array.isArray(raw)) return undefined;
  if (raw.length === 9 && raw.every((v) => typeof v === 'number' && Number.isFinite(v))) {
    return raw as number[];
  }
  if (
    raw.length === 3 &&
    raw.every(
      (row) =>
        Array.isArray(row) &&
        row.length === 3 &&
        row.every((v) => typeof v === 'number' && Number.isFinite(v))
    )
  ) {
    const rows = raw as number[][];
    return [
      rows[0][0], rows[0][1], rows[0][2],
      rows[1][0], rows[1][1], rows[1][2],
      rows[2][0], rows[2][1], rows[2][2],
    ];
  }
  return undefined;
}

// ---------------------------------------------------------------------------
// 5. Frame Retargeter: ARKit-52 -> Live2D Facial ParamValues
// ---------------------------------------------------------------------------

export interface ArkitFrameInput {
  blendshapes: Partial<Record<string, number>>;
  headYawDeg?: number;
  headPitchDeg?: number;
  headRollDeg?: number;
  /** Optional 9-element row-major 3×3 rotation matrix (e.g. NVIDIA Audio2Face-3D). */
  headRotMatrix3x3?: number[];
  /** Optional timestamp in seconds (used when OneEuroFilter smoothing is enabled). */
  timestampSec?: number;
}

export interface ArkitRetargetOptions {
  /** Mouth-open hysteresis close threshold (default `0.03`). */
  mouthCloseThreshold?: number;
  /** Mouth-open hysteresis open threshold (default `0.08`). */
  mouthOpenThreshold?: number;
  /** Enable OneEuroFilter temporal smoothing across frames (boolean or config). */
  smoothing?: boolean | OneEuroFilterConfig;
  /** Default frame delta in seconds if smoothing is enabled without timestamps (default `1/60`). */
  defaultDtSec?: number;
}

export interface ArkitRetargetState {
  mouthIsOpen: boolean;
  lastTimestampSec?: number;
  smoothingConfig?: OneEuroFilterConfig;
  filters?: Partial<Record<ParamId, OneEuroFilter>>;
}

export interface ArkitRetargetResult {
  params: Partial<ParamValues>;
  nextState: ArkitRetargetState;
}

export const DEFAULT_MOUTH_CLOSE_THRESHOLD = 0.03;
export const DEFAULT_MOUTH_OPEN_THRESHOLD = 0.08;

export const ARKIT_RETARGET_PARAMS: readonly ParamId[] = [
  'ParamAngleX',
  'ParamAngleY',
  'ParamAngleZ',
  'ParamEyeLOpen',
  'ParamEyeROpen',
  'ParamEyeLSmile',
  'ParamEyeRSmile',
  'ParamEyeBallX',
  'ParamEyeBallY',
  'ParamBrowLY',
  'ParamBrowRY',
  'ParamBrowLAngle',
  'ParamBrowRAngle',
  'ParamBrowLForm',
  'ParamBrowRForm',
  'ParamMouthOpenY',
  'ParamMouthClose',
  'ParamMouthForm',
  'ParamMouthFunnel',
  'ParamMouthPucker',
  'ParamMouthX',
  'ParamTongueOut',
  'ParamCheekPuff',
] as const;

export function createArkitRetargetState(options?: {
  smoothing?: boolean | OneEuroFilterConfig;
}): ArkitRetargetState {
  const smoothingConfig: OneEuroFilterConfig | undefined =
    options?.smoothing === true
      ? { minCutoff: 1.5, beta: 0.05, dCutoff: 1.0 }
      : typeof options?.smoothing === 'object' && options.smoothing !== null
        ? { ...options.smoothing }
        : undefined;

  return {
    mouthIsOpen: false,
    smoothingConfig,
    filters: smoothingConfig ? {} : undefined,
  };
}

/**
 * Retargets a single ARKit-52 / Audio2Face-3D frame into Live2D facial parameters.
 *
 * Pure with respect to `prevState`: returns a new `nextState` (cloning any
 * OneEuroFilter state) so callers can branch or replay frames deterministically.
 */
export function retargetArkitFrame(
  frame: ArkitFrameInput,
  prevState?: ArkitRetargetState,
  options?: ArkitRetargetOptions
): ArkitRetargetResult {
  const bs = normalizeArkitBlendshapes(frame.blendshapes);
  const g = (name: ArkitBlendshapeName): number => bs[name] ?? 0;

  // --- Head Rotation (explicit degrees take precedence over 3x3 matrix) ---
  const fromMatrix = frame.headRotMatrix3x3
    ? rotationMatrix3x3ToEulerDeg(frame.headRotMatrix3x3)
    : null;
  const rawYaw =
    typeof frame.headYawDeg === 'number' && Number.isFinite(frame.headYawDeg)
      ? frame.headYawDeg
      : fromMatrix?.yawDeg ?? 0;
  const rawPitch =
    typeof frame.headPitchDeg === 'number' && Number.isFinite(frame.headPitchDeg)
      ? frame.headPitchDeg
      : fromMatrix?.pitchDeg ?? 0;
  const rawRoll =
    typeof frame.headRollDeg === 'number' && Number.isFinite(frame.headRollDeg)
      ? frame.headRollDeg
      : fromMatrix?.rollDeg ?? 0;

  const angleX = clampParam('ParamAngleX', rawYaw);
  const angleY = clampParam('ParamAngleY', rawPitch);
  const angleZ = clampParam('ParamAngleZ', rawRoll);

  // --- Eyes ---
  const eyeBlinkL = g('eyeBlinkLeft');
  const eyeBlinkR = g('eyeBlinkRight');
  const eyeWideL = g('eyeWideLeft');
  const eyeWideR = g('eyeWideRight');
  const eyeSquintL = g('eyeSquintLeft');
  const eyeSquintR = g('eyeSquintRight');
  const cheekSquintL = g('cheekSquintLeft');
  const cheekSquintR = g('cheekSquintRight');
  const mouthSmileL = g('mouthSmileLeft');
  const mouthSmileR = g('mouthSmileRight');

  const eyeLOpen = clampParam('ParamEyeLOpen', 1 - eyeBlinkL + eyeWideL * 0.25);
  const eyeROpen = clampParam('ParamEyeROpen', 1 - eyeBlinkR + eyeWideR * 0.25);

  const eyeLSmile = clampParam(
    'ParamEyeLSmile',
    eyeSquintL + cheekSquintL + 0.35 * mouthSmileL
  );
  const eyeRSmile = clampParam(
    'ParamEyeRSmile',
    eyeSquintR + cheekSquintR + 0.35 * mouthSmileR
  );

  // Binocular gaze: +X = looking toward character's right (matching ParamMouthX), +Y = looking up
  const eyeBallX = clampParam(
    'ParamEyeBallX',
    ((g('eyeLookInLeft') - g('eyeLookOutLeft')) +
      (g('eyeLookOutRight') - g('eyeLookInRight'))) *
      0.5
  );
  const eyeBallY = clampParam(
    'ParamEyeBallY',
    ((g('eyeLookUpLeft') - g('eyeLookDownLeft')) +
      (g('eyeLookUpRight') - g('eyeLookDownRight'))) *
      0.5
  );

  // --- Brows ---
  const browInnerUp = g('browInnerUp');
  const browOuterUpL = g('browOuterUpLeft');
  const browOuterUpR = g('browOuterUpRight');
  const browDownL = g('browDownLeft');
  const browDownR = g('browDownRight');

  const browLY = clampParam('ParamBrowLY', 0.6 * browInnerUp + 0.5 * browOuterUpL - browDownL);
  const browRY = clampParam('ParamBrowRY', 0.6 * browInnerUp + 0.5 * browOuterUpR - browDownR);
  const browLAngle = clampParam(
    'ParamBrowLAngle',
    0.85 * browInnerUp - 0.75 * browDownL - 0.35 * browOuterUpL
  );
  const browRAngle = clampParam(
    'ParamBrowRAngle',
    0.85 * browInnerUp - 0.75 * browDownR - 0.35 * browOuterUpR
  );
  const browLForm = clampParam(
    'ParamBrowLForm',
    0.55 * browInnerUp + 0.45 * browOuterUpL - 0.8 * browDownL
  );
  const browRForm = clampParam(
    'ParamBrowRForm',
    0.55 * browInnerUp + 0.45 * browOuterUpR - 0.8 * browDownR
  );

  // --- Mouth & Cheek ---
  const jawOpen = g('jawOpen');
  const mouthClose = g('mouthClose');
  const rawMouthOpen = clamp(jawOpen - mouthClose, 0, 1);

  const closeThreshold = clamp(
    options?.mouthCloseThreshold ?? DEFAULT_MOUTH_CLOSE_THRESHOLD,
    0,
    0.5
  );
  const openThreshold = clamp(
    options?.mouthOpenThreshold ?? DEFAULT_MOUTH_OPEN_THRESHOLD,
    closeThreshold,
    0.8
  );

  const wasOpen = prevState?.mouthIsOpen ?? false;
  let nextMouthIsOpen = wasOpen;
  if (!wasOpen && rawMouthOpen >= openThreshold) {
    nextMouthIsOpen = true;
  } else if (wasOpen && rawMouthOpen <= closeThreshold) {
    nextMouthIsOpen = false;
  }

  const mouthOpenY = nextMouthIsOpen
    ? clampParam(
        'ParamMouthOpenY',
        closeThreshold < 1 ? (rawMouthOpen - closeThreshold) / (1 - closeThreshold) : rawMouthOpen
      )
    : 0;

  const mouthCloseParam = clampParam('ParamMouthClose', mouthClose);
  const mouthFrownL = g('mouthFrownLeft');
  const mouthFrownR = g('mouthFrownRight');
  const mouthForm = clampParam(
    'ParamMouthForm',
    (mouthSmileL + mouthSmileR) * 0.5 - (mouthFrownL + mouthFrownR) * 0.5
  );
  const mouthFunnel = clampParam('ParamMouthFunnel', g('mouthFunnel'));
  const mouthPucker = clampParam('ParamMouthPucker', g('mouthPucker'));
  const mouthX = clampParam(
    'ParamMouthX',
    g('mouthRight') - g('mouthLeft') + 0.4 * (g('jawRight') - g('jawLeft'))
  );
  const tongueOut = clampParam('ParamTongueOut', g('tongueOut'));
  const cheekPuff = clampParam('ParamCheekPuff', g('cheekPuff'));

  const rawParams: Partial<ParamValues> = {
    ParamAngleX: angleX,
    ParamAngleY: angleY,
    ParamAngleZ: angleZ,
    ParamEyeLOpen: eyeLOpen,
    ParamEyeROpen: eyeROpen,
    ParamEyeLSmile: eyeLSmile,
    ParamEyeRSmile: eyeRSmile,
    ParamEyeBallX: eyeBallX,
    ParamEyeBallY: eyeBallY,
    ParamBrowLY: browLY,
    ParamBrowRY: browRY,
    ParamBrowLAngle: browLAngle,
    ParamBrowRAngle: browRAngle,
    ParamBrowLForm: browLForm,
    ParamBrowRForm: browRForm,
    ParamMouthOpenY: mouthOpenY,
    ParamMouthClose: mouthCloseParam,
    ParamMouthForm: mouthForm,
    ParamMouthFunnel: mouthFunnel,
    ParamMouthPucker: mouthPucker,
    ParamMouthX: mouthX,
    ParamTongueOut: tongueOut,
    ParamCheekPuff: cheekPuff,
  };

  // --- Optional OneEuroFilter Temporal Smoothing ---
  const resolvedSmoothingConfig: OneEuroFilterConfig | undefined =
    options?.smoothing === false
      ? undefined
      : options?.smoothing === true
        ? { minCutoff: 1.5, beta: 0.05, dCutoff: 1.0 }
        : typeof options?.smoothing === 'object' && options.smoothing !== null
          ? { ...options.smoothing }
          : prevState?.smoothingConfig;

  let finalParams: Partial<ParamValues> = rawParams;
  let nextFilters: Partial<Record<ParamId, OneEuroFilter>> | undefined;
  let nextTimestampSec = frame.timestampSec ?? prevState?.lastTimestampSec;

  if (resolvedSmoothingConfig) {
    const defaultDt =
      typeof options?.defaultDtSec === 'number' && options.defaultDtSec > 1e-6
        ? options.defaultDtSec
        : 1 / 60;
    const useTimestamp =
      typeof frame.timestampSec === 'number' && Number.isFinite(frame.timestampSec);
    if (!useTimestamp) {
      nextTimestampSec = (prevState?.lastTimestampSec ?? -defaultDt) + defaultDt;
    }

    nextFilters = {};
    finalParams = {};
    for (const id of ARKIT_RETARGET_PARAMS) {
      const value = rawParams[id]!;
      const existing = prevState?.filters?.[id];
      const filter = existing ? existing.clone() : new OneEuroFilter(resolvedSmoothingConfig);
      const smoothed = useTimestamp
        ? filter.filter(value, frame.timestampSec)
        : filter.filterWithDt(value, defaultDt);
      nextFilters[id] = filter;
      finalParams[id] = clampParam(id, smoothed);
    }
  }

  return {
    params: finalParams,
    nextState: {
      mouthIsOpen: nextMouthIsOpen,
      lastTimestampSec: nextTimestampSec,
      smoothingConfig: resolvedSmoothingConfig,
      filters: nextFilters,
    },
  };
}

// Neutral reference output (all ARKit blendshapes = 0, zero head rotation)
const NEUTRAL_ARKIT_PARAMS: Partial<ParamValues> = retargetArkitFrame({
  blendshapes: {},
}).params;

// ---------------------------------------------------------------------------
// 6. MotionClip Compiler Shared by CSV & JSON Parsers
// ---------------------------------------------------------------------------

interface TimedArkitFrame extends ArkitFrameInput {
  t: number;
}

function compressFlatKeyframes(keyframes: MotionKeyframe[]): MotionKeyframe[] {
  if (keyframes.length <= 2) return keyframes;
  const out: MotionKeyframe[] = [keyframes[0]];
  for (let i = 1; i < keyframes.length - 1; i++) {
    const prev = out[out.length - 1];
    const curr = keyframes[i];
    const next = keyframes[i + 1];
    if (Math.abs(curr.v - prev.v) < 1e-6 && Math.abs(next.v - curr.v) < 1e-6) {
      continue;
    }
    out.push(curr);
  }
  out.push(keyframes[keyframes.length - 1]);
  return out;
}

function buildArkitMotionClip(
  frames: TimedArkitFrame[],
  clipName: string,
  fps: number,
  sourceLabel: string
): MotionClip {
  if (frames.length === 0) {
    throw new Error(`ARKit/Audio2Face ${sourceLabel} contains no valid frames`);
  }

  // Ensure monotonic timestamp order and normalize timeline start to t = 0
  const sorted = [...frames].sort((a, b) => a.t - b.t);
  const t0 = sorted[0].t;
  const normalizedFrames: TimedArkitFrame[] = sorted.map((f) => ({
    ...f,
    t: Math.max(0, f.t - t0),
  }));

  const samplesByParam = new Map<ParamId, MotionKeyframe[]>();
  for (const id of ARKIT_RETARGET_PARAMS) {
    samplesByParam.set(id, []);
  }

  let state: ArkitRetargetState | undefined;
  for (const frame of normalizedFrames) {
    const { params, nextState } = retargetArkitFrame(frame, state);
    state = nextState;
    for (const id of ARKIT_RETARGET_PARAMS) {
      const v = params[id];
      if (typeof v === 'number' && Number.isFinite(v)) {
        samplesByParam.get(id)!.push({ t: frame.t, v, ease: 'linear' });
      }
    }
  }

  const tracks: MotionTrack[] = [];
  for (const id of ARKIT_RETARGET_PARAMS) {
    const kfs = samplesByParam.get(id)!;
    if (kfs.length === 0) continue;

    let minV = Infinity;
    let maxV = -Infinity;
    for (const k of kfs) {
      if (k.v < minV) minV = k.v;
      if (k.v > maxV) maxV = k.v;
    }

    const neutral = NEUTRAL_ARKIT_PARAMS[id] ?? 0;
    const excursion = maxV - minV;
    const deviatesFromNeutral = Math.abs(kfs[0].v - neutral) > 1e-4;
    if (excursion < 1e-4 && !deviatesFromNeutral) {
      continue;
    }

    tracks.push({
      param: id,
      mode: 'override',
      keyframes: compressFlatKeyframes(kfs),
    });
  }

  // Keep a valid neutral mouth track if the clip is completely silent/neutral
  if (tracks.length === 0) {
    const neutralMouth = samplesByParam.get('ParamMouthOpenY') ?? [
      { t: 0, v: 0, ease: 'linear' as const },
    ];
    tracks.push({
      param: 'ParamMouthOpenY',
      mode: 'override',
      keyframes: compressFlatKeyframes(neutralMouth),
    });
  }

  const lastT = normalizedFrames[normalizedFrames.length - 1].t;
  const effectiveFps = Number.isFinite(fps) && fps > 0 ? fps : 30;
  const duration = lastT > 1e-6 ? lastT : 1 / effectiveFps;

  const cleanName =
    clipName
      .trim()
      .replace(/\.(csv|json)$/i, '')
      .trim() || 'Audio2Face Clip';
  const slug = cleanName.replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 32) || 'clip';

  return {
    id: `arkit_${slug}_${normalizedFrames.length}f`,
    name: cleanName,
    nameZh: cleanName.slice(0, 18),
    description: `ARKit-52 / Audio2Face (${sourceLabel}, ${normalizedFrames.length} frames, ${tracks.length} tracks)`,
    duration,
    fadeIn: Math.min(0.12, duration * 0.15),
    fadeOut: Math.min(0.15, duration * 0.2),
    tracks,
    sourceFormat: 'arkit',
  };
}

// ---------------------------------------------------------------------------
// 7. NVIDIA Audio2Face-3D CSV Parser
// ---------------------------------------------------------------------------

function splitCsvRow(line: string): string[] {
  const cells: string[] = [];
  let current = '';
  let inQuotes = false;

  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (inQuotes) {
      if (ch === '"') {
        if (i + 1 < line.length && line[i + 1] === '"') {
          current += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        current += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ',') {
      cells.push(current.trim());
      current = '';
    } else {
      current += ch;
    }
  }
  cells.push(current.trim());
  return cells;
}

function parseTimeValue(raw: string, fps: number): number | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;

  // Numeric seconds (e.g. "0.033333", "1.5")
  const asNum = Number(trimmed);
  if (Number.isFinite(asNum)) return asNum;

  // SMPTE timecode "HH:MM:SS:FF", "HH:MM:SS;FF", or "HH:MM:SS.mmm"
  const smpte = /^(\d+):(\d{1,2}):(\d{1,2})(?:[:;](\d+)|\.(\d+))?$/.exec(trimmed);
  if (smpte) {
    const hh = Number(smpte[1]);
    const mm = Number(smpte[2]);
    const ss = Number(smpte[3]);
    let frac = 0;
    if (smpte[4] !== undefined) {
      frac = Number(smpte[4]) / (fps > 0 ? fps : 30);
    } else if (smpte[5] !== undefined) {
      frac = Number(`0.${smpte[5]}`);
    }
    return hh * 3600 + mm * 60 + ss + frac;
  }

  return null;
}

type HeadAxisCol = {
  colIndex: number;
  axis: 'yaw' | 'pitch' | 'roll';
  inRadians: boolean;
};

function classifyHeadRotationHeader(rawHeader: string): {
  axis?: 'yaw' | 'pitch' | 'roll';
  inRadians?: boolean;
  matrixIndex?: number;
} {
  const cleaned = rawHeader
    .trim()
    .replace(/^["']+|["']+$/g, '')
    .replace(/^(?:head|headpose|pose|rotation)[._:\-/]/i, '');
  const compact = cleaned.replace(/[^a-zA-Z0-9]/g, '').toLowerCase();

  // 3x3 matrix columns like r00..r22, headRot00..headRot22, m00..m22, rotMat0..rotMat8
  const rcMatch = /^(?:r|m|rot|headrot|rotmat)([0-2])([0-2])$/.exec(compact);
  if (rcMatch) {
    return { matrixIndex: Number(rcMatch[1]) * 3 + Number(rcMatch[2]) };
  }
  const flatMatch = /^(?:rotmat|headrotmat|headrotmatrix|rotmatrix)([0-8])$/.exec(compact);
  if (flatMatch) {
    return { matrixIndex: Number(flatMatch[1]) };
  }

  const inRadians = compact.endsWith('rad') || compact.endsWith('radians');
  const stripped = compact.replace(/(?:deg|degrees|rad|radians)$/, '');

  if (stripped === 'headyaw' || stripped === 'yaw' || stripped === 'headroty' || stripped === 'roty') {
    return { axis: 'yaw', inRadians };
  }
  if (
    stripped === 'headpitch' ||
    stripped === 'pitch' ||
    stripped === 'headrotx' ||
    stripped === 'rotx'
  ) {
    return { axis: 'pitch', inRadians };
  }
  if (stripped === 'headroll' || stripped === 'roll' || stripped === 'headrotz' || stripped === 'rotz') {
    return { axis: 'roll', inRadians };
  }
  return {};
}

/**
 * Parses an NVIDIA Audio2Face-3D (or generic ARKit / LiveLink Face) CSV export
 * into a playable Live2D `MotionClip` with `sourceFormat: 'arkit'`.
 *
 * Supports:
 * - Time columns: `timeCode`, `time`, `time_sec`, `timestamp`, `seconds`, `t`
 *   (numeric seconds or SMPTE `HH:MM:SS:FF` / `HH:MM:SS.mmm`)
 * - Frame index columns: `frame`, `frameIndex`, `idx`, `index`
 * - Blendshape columns: `blendShapes.<Name>` or `<Name>` (case-insensitive)
 * - Optional head rotation columns: `headYaw`/`headPitch`/`headRoll` (deg or rad)
 *   or 9-column 3×3 rotation matrix (`r00`..`r22`, `headRot00`..`headRot22`)
 */
export function parseAudio2FaceCsv(
  csvText: string,
  name = 'Audio2Face CSV',
  fps = 30
): MotionClip {
  if (typeof csvText !== 'string' || !csvText.trim()) {
    throw new Error('Audio2Face CSV text is empty');
  }

  const effectiveFps = Number.isFinite(fps) && fps > 0 ? fps : 30;
  const cleanText = csvText.replace(/^\uFEFF/, '');
  const rawLines = cleanText.split(/\r\n|\n|\r/).filter((line) => line.trim().length > 0);
  if (rawLines.length < 2) {
    throw new Error('Audio2Face CSV must include a header row and at least one data row');
  }

  const headers = splitCsvRow(rawLines[0]);
  let timeCol = -1;
  let frameCol = -1;
  const blendshapeCols: Array<{ colIndex: number; name: ArkitBlendshapeName }> = [];
  const headAxisCols: HeadAxisCol[] = [];
  const headMatrixCols = new Map<number, number>(); // matrixIndex (0..8) -> colIndex

  for (let c = 0; c < headers.length; c++) {
    const h = headers[c];
    const compact = h.replace(/[^a-zA-Z0-9]/g, '').toLowerCase();
    if (!compact) continue;

    if (
      timeCol === -1 &&
      (compact === 'timecode' ||
        compact === 'time' ||
        compact === 'timesec' ||
        compact === 'timestamp' ||
        compact === 'seconds' ||
        compact === 't')
    ) {
      timeCol = c;
      continue;
    }

    if (
      frameCol === -1 &&
      (compact === 'frame' || compact === 'frameindex' || compact === 'idx' || compact === 'index')
    ) {
      frameCol = c;
      continue;
    }

    const canonical = normalizeArkitBlendshapeName(h);
    if (canonical) {
      blendshapeCols.push({ colIndex: c, name: canonical });
      continue;
    }

    const headCol = classifyHeadRotationHeader(h);
    if (headCol.axis) {
      headAxisCols.push({
        colIndex: c,
        axis: headCol.axis,
        inRadians: Boolean(headCol.inRadians),
      });
    } else if (headCol.matrixIndex !== undefined) {
      headMatrixCols.set(headCol.matrixIndex, c);
    }
  }

  if (blendshapeCols.length === 0 && headAxisCols.length === 0 && headMatrixCols.size < 9) {
    throw new Error('Audio2Face CSV header contains no recognized ARKit blendshape or head pose columns');
  }

  const hasFullMatrix = headMatrixCols.size === 9;
  const frames: TimedArkitFrame[] = [];
  let firstFrameNum: number | null = null;

  for (let r = 1; r < rawLines.length; r++) {
    const cells = splitCsvRow(rawLines[r]);
    if (cells.length === 0 || cells.every((c) => c === '')) continue;

    let t: number | null = null;
    if (timeCol !== -1 && timeCol < cells.length) {
      t = parseTimeValue(cells[timeCol], effectiveFps);
    }
    if (t === null && frameCol !== -1 && frameCol < cells.length) {
      const fNum = Number(cells[frameCol]);
      if (Number.isFinite(fNum)) {
        if (firstFrameNum === null) firstFrameNum = fNum;
        t = (fNum - firstFrameNum) / effectiveFps;
      }
    }
    if (t === null) {
      t = frames.length / effectiveFps;
    }

    const blendshapes: Partial<Record<ArkitBlendshapeName, number>> = {};
    for (const col of blendshapeCols) {
      if (col.colIndex >= cells.length) continue;
      const val = Number(cells[col.colIndex]);
      if (Number.isFinite(val)) {
        blendshapes[col.name] = val;
      }
    }

    let headYawDeg: number | undefined;
    let headPitchDeg: number | undefined;
    let headRollDeg: number | undefined;
    for (const hc of headAxisCols) {
      if (hc.colIndex >= cells.length) continue;
      const val = Number(cells[hc.colIndex]);
      if (!Number.isFinite(val)) continue;
      const deg = hc.inRadians ? val * RAD_TO_DEG : val;
      if (hc.axis === 'yaw') headYawDeg = deg;
      else if (hc.axis === 'pitch') headPitchDeg = deg;
      else if (hc.axis === 'roll') headRollDeg = deg;
    }

    let headRotMatrix3x3: number[] | undefined;
    if (hasFullMatrix) {
      const mat: number[] = [];
      let valid = true;
      for (let m = 0; m < 9; m++) {
        const colIdx = headMatrixCols.get(m)!;
        const val = colIdx < cells.length ? Number(cells[colIdx]) : NaN;
        if (!Number.isFinite(val)) {
          valid = false;
          break;
        }
        mat.push(val);
      }
      if (valid) headRotMatrix3x3 = mat;
    }

    frames.push({
      t,
      blendshapes,
      headYawDeg,
      headPitchDeg,
      headRollDeg,
      headRotMatrix3x3,
    });
  }

  return buildArkitMotionClip(frames, name, effectiveFps, 'CSV');
}

// ---------------------------------------------------------------------------
// 8. ARKit / NVIDIA Audio2Face-3D JSON Parser
// ---------------------------------------------------------------------------

function asRecord(value: unknown): Record<string, unknown> | null {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function asFiniteNumber(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined;
}

function isNumberMatrix(value: unknown): value is number[][] {
  return (
    Array.isArray(value) &&
    value.length > 0 &&
    Array.isArray(value[0]) &&
    (value[0] as unknown[]).every((v) => typeof v === 'number')
  );
}

/**
 * Parses ARKit / NVIDIA Audio2Face-3D JSON into a playable `MotionClip` with
 * `sourceFormat: 'arkit'`.
 *
 * Supported formats:
 * 1. Structured frames JSON:
 *    `{ fps?, frames: [{ t?, blendshapes, headYaw?, headPitch?, headRoll?, headRotMatrix? }] }`
 * 2. NVIDIA Audio2Face-3D blendshape solve JSON:
 *    `{ exportFps?, facsNames|names?, weightMat|facemask, numFrames?, numPoses?, headRotMatrices? }`
 *    (Also accepts a JSON string directly.)
 */
export function parseArkitJson(jsonData: unknown, name?: string): MotionClip {
  let parsed: unknown = jsonData;
  if (typeof jsonData === 'string') {
    try {
      parsed = JSON.parse(jsonData);
    } catch (err) {
      throw new Error(
        `Invalid ARKit JSON string: ${err instanceof Error ? err.message : String(err)}`
      );
    }
  }

  const root = asRecord(parsed);
  if (!root) {
    throw new Error('ARKit JSON root must be an object');
  }

  const clipName =
    name ??
    (typeof root.name === 'string' && root.name.trim() ? root.name.trim() : 'ARKit JSON');

  // --- Format A: `{ fps, frames: [...] }` ---
  if (Array.isArray(root.frames)) {
    const fps = asFiniteNumber(root.fps) ?? asFiniteNumber(root.exportFps) ?? 30;
    const effectiveFps = fps > 0 ? fps : 30;
    const frames: TimedArkitFrame[] = [];

    for (let i = 0; i < root.frames.length; i++) {
      const fRec = asRecord(root.frames[i]);
      if (!fRec) continue;

      const t =
        asFiniteNumber(fRec.t) ??
        asFiniteNumber(fRec.time) ??
        asFiniteNumber(fRec.timeCode) ??
        asFiniteNumber(fRec.timestamp) ??
        i / effectiveFps;

      const rawBs =
        asRecord(fRec.blendshapes) ??
        asRecord(fRec.blendShapes) ??
        asRecord(fRec.weights) ??
        {};
      const blendshapes: Partial<Record<string, number>> = {};
      for (const [k, v] of Object.entries(rawBs)) {
        if (typeof v === 'number' && Number.isFinite(v)) {
          blendshapes[k] = v;
        }
      }

      const headYawDeg = asFiniteNumber(fRec.headYawDeg) ?? asFiniteNumber(fRec.headYaw);
      const headPitchDeg = asFiniteNumber(fRec.headPitchDeg) ?? asFiniteNumber(fRec.headPitch);
      const headRollDeg = asFiniteNumber(fRec.headRollDeg) ?? asFiniteNumber(fRec.headRoll);
      const headRotMatrix3x3 =
        flattenMatrix3x3(fRec.headRotMatrix3x3) ?? flattenMatrix3x3(fRec.headRotMatrix);

      frames.push({
        t,
        blendshapes,
        headYawDeg,
        headPitchDeg,
        headRollDeg,
        headRotMatrix3x3,
      });
    }

    return buildArkitMotionClip(frames, clipName, effectiveFps, 'JSON');
  }

  // --- Format B: Audio2Face `{ exportFps, facemask / weightMat / names / facsNames }` ---
  const facemaskObj = asRecord(root.facemask) ?? asRecord(root.faceMask);
  const fps =
    asFiniteNumber(root.exportFps) ??
    asFiniteNumber(root.fps) ??
    asFiniteNumber(root.frameRate) ??
    asFiniteNumber(facemaskObj?.exportFps) ??
    asFiniteNumber(facemaskObj?.fps) ??
    30;
  const effectiveFps = fps > 0 ? fps : 30;

  const rawMatrix =
    root.weightMat ??
    facemaskObj?.weightMat ??
    facemaskObj?.weights ??
    (isNumberMatrix(root.facemask) ? root.facemask : undefined) ??
    (isNumberMatrix(root.faceMask) ? root.faceMask : undefined) ??
    root.weights ??
    root.blendshapeWeights;

  if (!isNumberMatrix(rawMatrix)) {
    throw new Error(
      'Unsupported ARKit JSON format: expected `{ frames: [...] }` or Audio2Face `{ exportFps, weightMat|facemask, names|facsNames }`'
    );
  }

  const rawNamesCandidate =
    root.facsNames ??
    root.names ??
    root.blendshapeNames ??
    root.blendShapeNames ??
    facemaskObj?.facsNames ??
    facemaskObj?.names;

  const namesList: string[] =
    Array.isArray(rawNamesCandidate) && rawNamesCandidate.every((n) => typeof n === 'string')
      ? (rawNamesCandidate as string[])
      : [...ARKIT_52_NAMES];

  // Auto-detect transposed [numPoses][numFrames] layout if numFrames / numPoses indicate it
  let matrix: number[][] = rawMatrix;
  const declaredFrames = asFiniteNumber(root.numFrames);
  const declaredPoses = asFiniteNumber(root.numPoses) ?? namesList.length;
  if (
    declaredFrames !== undefined &&
    declaredFrames !== declaredPoses &&
    matrix.length === declaredPoses &&
    matrix[0].length === declaredFrames
  ) {
    const transposed: number[][] = [];
    for (let f = 0; f < declaredFrames; f++) {
      const row = new Array<number>(declaredPoses);
      for (let p = 0; p < declaredPoses; p++) {
        row[p] = matrix[p][f];
      }
      transposed.push(row);
    }
    matrix = transposed;
  }

  const normalizedNames = namesList.map((n) => normalizeArkitBlendshapeName(n));
  const rawTimes = Array.isArray(root.timeCodes)
    ? root.timeCodes
    : Array.isArray(root.timestamps)
      ? root.timestamps
      : Array.isArray(root.times)
        ? root.times
        : null;
  const rawRotMats = Array.isArray(root.headRotMatrices)
    ? root.headRotMatrices
    : Array.isArray(root.headRotMat)
      ? root.headRotMat
      : null;
  const rawHeadPoses = Array.isArray(root.headPose)
    ? root.headPose
    : Array.isArray(root.headRotations)
      ? root.headRotations
      : null;

  const frames: TimedArkitFrame[] = [];
  for (let i = 0; i < matrix.length; i++) {
    const row = matrix[i];
    if (!Array.isArray(row)) continue;

    const t =
      rawTimes && typeof rawTimes[i] === 'number' && Number.isFinite(rawTimes[i])
        ? (rawTimes[i] as number)
        : i / effectiveFps;

    const blendshapes: Partial<Record<ArkitBlendshapeName, number>> = {};
    const limit = Math.min(row.length, normalizedNames.length);
    for (let j = 0; j < limit; j++) {
      const canonical = normalizedNames[j];
      const val = row[j];
      if (canonical && typeof val === 'number' && Number.isFinite(val)) {
        blendshapes[canonical] = val;
      }
    }

    let headYawDeg: number | undefined;
    let headPitchDeg: number | undefined;
    let headRollDeg: number | undefined;
    let headRotMatrix3x3: number[] | undefined;

    if (rawRotMats && i < rawRotMats.length) {
      headRotMatrix3x3 = flattenMatrix3x3(rawRotMats[i]);
    }
    if (rawHeadPoses && i < rawHeadPoses.length) {
      const pose = rawHeadPoses[i];
      if (Array.isArray(pose) && pose.length >= 3) {
        headYawDeg = asFiniteNumber(pose[0]);
        headPitchDeg = asFiniteNumber(pose[1]);
        headRollDeg = asFiniteNumber(pose[2]);
      } else {
        const pRec = asRecord(pose);
        if (pRec) {
          headYawDeg = asFiniteNumber(pRec.yaw) ?? asFiniteNumber(pRec.headYaw);
          headPitchDeg = asFiniteNumber(pRec.pitch) ?? asFiniteNumber(pRec.headPitch);
          headRollDeg = asFiniteNumber(pRec.roll) ?? asFiniteNumber(pRec.headRoll);
        }
      }
    }

    frames.push({
      t,
      blendshapes,
      headYawDeg,
      headPitchDeg,
      headRollDeg,
      headRotMatrix3x3,
    });
  }

  return buildArkitMotionClip(frames, clipName, effectiveFps, 'Audio2Face JSON');
}
