import type { ParamId, ParamValues } from '../types/live2d';
import {
  ARKIT_52_NAMES,
  createArkitRetargetState,
  retargetArkitFrame,
  type ArkitRetargetState,
  type OneEuroFilterConfig,
} from './arkitRetargeter';
import type {
  WebcamDelegateChoice,
  WebcamFaceWorkerRequest,
  WebcamFaceWorkerResponse,
} from './webcamFaceWorker';

/**
 * Real-time in-browser Webcam Head & 52-Blendshape Facial Expression Tracker
 * powered by Google MediaPipe Tasks Vision (`@mediapipe/tasks-vision` v1.4,
 * local `face_landmarker.task` float16 + WebGL GPU delegate) running in a
 * dedicated ES Module Web Worker with zero-copy `ImageBitmap` transfer and
 * a zero-allocation Float32Array / SoA OneEuroFilter retargeting pipeline.
 */

export type WebcamTrackerMode = 'idle' | 'loading' | 'running' | 'error';

export type WebcamDelegatePreference = WebcamDelegateChoice;

export type WebcamFilterPreset = 'low-latency' | 'balanced' | 'smooth';

export const WEBCAM_FILTER_PRESETS: Readonly<
  Record<WebcamFilterPreset, Required<OneEuroFilterConfig>>
> = {
  'low-latency': { minCutoff: 3.8, beta: 0.45, dCutoff: 1.5 },
  balanced: { minCutoff: 1.85, beta: 0.09, dCutoff: 1.2 },
  smooth: { minCutoff: 0.95, beta: 0.05, dCutoff: 1.0 },
};

/**
 * Per-preset 60/120 Hz render-frame exponential interpolation rates (1/s) that
 * smoothly bridge 30 Hz physical webcam updates across high-refresh displays
 * with zero allocations and faster eye-blink response (`ParamEyeLOpen`/`ParamEyeROpen`).
 */
export const WEBCAM_RENDER_INTERP_RATES: Readonly<
  Record<WebcamFilterPreset, { general: number; blink: number }>
> = {
  'low-latency': { general: 42, blink: 68 },
  balanced: { general: 28, blink: 50 },
  smooth: { general: 18, blink: 36 },
};

export function stepRenderInterpolationInPlace(
  display: Float32Array,
  target: Float32Array,
  dtSec: number,
  preset: WebcamFilterPreset
): void {
  const safeDt = dtSec > 0 && dtSec < 0.25 ? dtSec : 1 / 60;
  const rates = WEBCAM_RENDER_INTERP_RATES[preset];
  const alphaGen = 1 - Math.exp(-rates.general * safeDt);
  const alphaBlink = 1 - Math.exp(-rates.blink * safeDt);

  for (let i = 0; i < WEBCAM_PARAM_COUNT; i++) {
    const a = i === 6 || i === 7 ? alphaBlink : alphaGen;
    display[i] = display[i] + (target[i] - display[i]) * a;
  }
}

/**
 * Computes aspect-preserving target bitmap dimensions for `createImageBitmap`
 * so MediaPipe FaceLandmarker receives a compact ~192px-scale frame without
 * stretching faces (e.g. 640x480 -> 192x144, 1280x720 -> 256x144, 1:1 -> 192x192).
 * Returns `null` if the source video is already at or below the target dimensions.
 */
export function computeTrackerBitmapSize(
  videoWidth: number,
  videoHeight: number,
  targetShortEdge = 144,
  maxLongEdge = 256
): { resizeWidth: number; resizeHeight: number } | null {
  if (
    !Number.isFinite(videoWidth) ||
    !Number.isFinite(videoHeight) ||
    videoWidth <= 0 ||
    videoHeight <= 0
  ) {
    return null;
  }

  const shortSide = Math.min(videoWidth, videoHeight);
  const longSide = Math.max(videoWidth, videoHeight);
  if (longSide <= maxLongEdge && shortSide <= 192) {
    return null;
  }

  // Keep square frames at 192x192 (FaceMesh native size); otherwise target short edge 144px capped by maxLongEdge 256px
  const desiredShort = Math.abs(videoWidth - videoHeight) < 8 ? 192 : targetShortEdge;
  const scale = Math.min(1, desiredShort / shortSide, maxLongEdge / longSide);
  if (scale >= 0.98) return null;

  const resizeWidth = Math.max(64, Math.round((videoWidth * scale) / 2) * 2);
  const resizeHeight = Math.max(64, Math.round((videoHeight * scale) / 2) * 2);
  if (resizeWidth >= videoWidth && resizeHeight >= videoHeight) {
    return null;
  }
  return { resizeWidth, resizeHeight };
}

export interface MediaPipeRawFacePose {
  yawDeg: number;
  pitchDeg: number;
  rollDeg: number;
  blendshapes: Record<string, number>;
}

export interface WebcamTrackerOptions {
  /** Mirror avatar like a vanity mirror (default true) */
  mirrored: boolean;
  /** Head & expression response gain (default 1.15) */
  sensitivity: number;
}

export interface WebcamTrackerStatus {
  mode: WebcamTrackerMode;
  delegate: 'GPU' | 'CPU' | null;
  preferredDelegate: WebcamDelegatePreference;
  filterPreset: WebcamFilterPreset;
  switchingBackend: boolean;
  deliveryMode: 'rVFC' | 'rAF';
  bitmapSize: string | null;
  faceDetected: boolean;
  inferMs: number;
  fps: number;
  mirrored: boolean;
  sensitivity: number;
  calibrated: boolean;
  error: string | null;
}

export interface WebcamTrackerFrameResult {
  active: boolean;
  faceDetected: boolean;
  /** Blend weight 0..1 (smoothly fades to 0 if face leaves camera view) */
  weight: number;
  params: Partial<ParamValues>;
}

export interface WebcamTrackerFastFrameResult {
  active: boolean;
  faceDetected: boolean;
  /** Blend weight 0..1 (smoothly fades to 0 if face leaves camera view) */
  weight: number;
  /** Reused 27-element Float32Array ordered 1:1 with `WEBCAM_DRIVEN_PARAM_IDS` */
  values: Float32Array;
}

export const WEBCAM_HEAD_BODY_PARAM_IDS: readonly ParamId[] = [
  'ParamAngleX',
  'ParamAngleY',
  'ParamAngleZ',
  'ParamBodyAngleX',
  'ParamBodyAngleY',
  'ParamBodyAngleZ',
] as const;

export const WEBCAM_MOUTH_PARAM_IDS: ReadonlySet<ParamId> = new Set<ParamId>([
  'ParamMouthOpenY',
  'ParamMouthClose',
  'ParamMouthForm',
  'ParamMouthFunnel',
  'ParamMouthPucker',
  'ParamMouthX',
  'ParamTongueOut',
]);

export const WEBCAM_FACE_PARAM_IDS: readonly ParamId[] = [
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
  'ParamCheek',
] as const;

export const WEBCAM_DRIVEN_PARAM_IDS: readonly ParamId[] = [
  ...WEBCAM_HEAD_BODY_PARAM_IDS,
  ...WEBCAM_FACE_PARAM_IDS,
];

export const WEBCAM_PARAM_COUNT = 27;
export const WEBCAM_HEAD_BODY_COUNT = 6;

const RAD_TO_DEG = 180 / Math.PI;
const TWO_PI = 2 * Math.PI;

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function finiteClamp01(v: number): number {
  return v > 0 ? (v < 1 ? v : v === Infinity ? 0 : 1) : 0;
}

function wrapAngleDeltaDeg(value: number, neutral: number): number {
  return ((value - neutral + 540) % 360) - 180;
}

/**
 * Extracts head rotation Euler angles `(yawDeg, pitchDeg, rollDeg)` from
 * MediaPipe's column-major 4×4 `facialTransformationMatrixes[0].data`.
 */
export function extractMediaPipeMatrixEulerDeg(
  matrix16: ArrayLike<number> | null | undefined
): { yawDeg: number; pitchDeg: number; rollDeg: number } | null {
  if (!matrix16 || matrix16.length !== 16) return null;
  for (let i = 0; i < 16; i++) {
    if (!Number.isFinite(Number(matrix16[i]))) return null;
  }

  const m0 = Number(matrix16[0]);
  const m1 = Number(matrix16[1]);
  const m2 = Number(matrix16[2]);
  const len0 = Math.hypot(m0, m1, m2);
  if (len0 < 1e-6) return null;

  const m4 = Number(matrix16[4]);
  const m5 = Number(matrix16[5]);
  const m6 = Number(matrix16[6]);
  const len1 = Math.hypot(m4, m5, m6);
  if (len1 < 1e-6) return null;

  const m8 = Number(matrix16[8]);
  const m9 = Number(matrix16[9]);
  const m10 = Number(matrix16[10]);
  const len2 = Math.hypot(m8, m9, m10);
  if (len2 < 1e-6) return null;

  return {
    yawDeg: Math.atan2(m8 / len2, m10 / len2) * RAD_TO_DEG,
    pitchDeg: Math.asin(clamp(-(m9 / len2), -1, 1)) * RAD_TO_DEG,
    rollDeg: Math.atan2(m1 / len0, m5 / len1) * RAD_TO_DEG,
  };
}

function swapLeftRightBlendshapeKey(key: string): string {
  if (key.endsWith('Left')) return `${key.slice(0, -4)}Right`;
  if (key.endsWith('Right')) return `${key.slice(0, -5)}Left`;
  if (key === 'jawLeft') return 'jawRight';
  if (key === 'jawRight') return 'jawLeft';
  return key;
}

// ---------------------------------------------------------------------------
// Precomputed ARKit-52 index tables & Live2D 27-parameter bounds (zero runtime alloc)
// ---------------------------------------------------------------------------

const ARKIT_52_INDEX_MAP: ReadonlyMap<string, number> = (() => {
  const map = new Map<string, number>();
  for (let i = 0; i < ARKIT_52_NAMES.length; i++) {
    map.set(ARKIT_52_NAMES[i], i);
  }
  return map;
})();

const IDENTITY_INDEX_52 = new Uint8Array(52);
const MIRROR_INDEX_52 = new Uint8Array(52);
for (let i = 0; i < 52; i++) {
  IDENTITY_INDEX_52[i] = i;
  const swapped = swapLeftRightBlendshapeKey(ARKIT_52_NAMES[i]);
  const j = ARKIT_52_INDEX_MAP.get(swapped);
  MIRROR_INDEX_52[i] = j !== undefined ? j : i;
}

function idxOf(name: (typeof ARKIT_52_NAMES)[number]): number {
  return ARKIT_52_INDEX_MAP.get(name)!;
}

const IDX_EYE_BLINK_L = idxOf('eyeBlinkLeft');
const IDX_EYE_LOOK_DOWN_L = idxOf('eyeLookDownLeft');
const IDX_EYE_LOOK_IN_L = idxOf('eyeLookInLeft');
const IDX_EYE_LOOK_OUT_L = idxOf('eyeLookOutLeft');
const IDX_EYE_LOOK_UP_L = idxOf('eyeLookUpLeft');
const IDX_EYE_SQUINT_L = idxOf('eyeSquintLeft');
const IDX_EYE_WIDE_L = idxOf('eyeWideLeft');

const IDX_EYE_BLINK_R = idxOf('eyeBlinkRight');
const IDX_EYE_LOOK_DOWN_R = idxOf('eyeLookDownRight');
const IDX_EYE_LOOK_IN_R = idxOf('eyeLookInRight');
const IDX_EYE_LOOK_OUT_R = idxOf('eyeLookOutRight');
const IDX_EYE_LOOK_UP_R = idxOf('eyeLookUpRight');
const IDX_EYE_SQUINT_R = idxOf('eyeSquintRight');
const IDX_EYE_WIDE_R = idxOf('eyeWideRight');

const IDX_JAW_LEFT = idxOf('jawLeft');
const IDX_JAW_RIGHT = idxOf('jawRight');
const IDX_JAW_OPEN = idxOf('jawOpen');

const IDX_MOUTH_CLOSE = idxOf('mouthClose');
const IDX_MOUTH_FUNNEL = idxOf('mouthFunnel');
const IDX_MOUTH_PUCKER = idxOf('mouthPucker');
const IDX_MOUTH_LEFT = idxOf('mouthLeft');
const IDX_MOUTH_RIGHT = idxOf('mouthRight');
const IDX_MOUTH_SMILE_L = idxOf('mouthSmileLeft');
const IDX_MOUTH_SMILE_R = idxOf('mouthSmileRight');
const IDX_MOUTH_FROWN_L = idxOf('mouthFrownLeft');
const IDX_MOUTH_FROWN_R = idxOf('mouthFrownRight');

const IDX_BROW_DOWN_L = idxOf('browDownLeft');
const IDX_BROW_DOWN_R = idxOf('browDownRight');
const IDX_BROW_INNER_UP = idxOf('browInnerUp');
const IDX_BROW_OUTER_UP_L = idxOf('browOuterUpLeft');
const IDX_BROW_OUTER_UP_R = idxOf('browOuterUpRight');

const IDX_CHEEK_PUFF = idxOf('cheekPuff');
const IDX_CHEEK_SQUINT_L = idxOf('cheekSquintLeft');
const IDX_CHEEK_SQUINT_R = idxOf('cheekSquintRight');

const IDX_TONGUE_OUT = idxOf('tongueOut');

// Bounds ordered 1:1 with WEBCAM_DRIVEN_PARAM_IDS (indices 0..26)
const PARAM_MIN = new Float64Array([
  -30, -30, -30, -15, -10, -12, // 0..5: AngleX/Y/Z, BodyAngleX/Y/Z
  0, 0, 0, 0, -1, -1, // 6..11: EyeLOpen, EyeROpen, EyeLSmile, EyeRSmile, EyeBallX, EyeBallY
  -1, -1, -1, -1, -1, -1, // 12..17: BrowLY/RY, BrowLAngle/RAngle, BrowLForm/RForm
  0, 0, -1, 0, 0, -1, 0, 0, 0.22, // 18..26: MouthOpenY, MouthClose, MouthForm, MouthFunnel, MouthPucker, MouthX, TongueOut, CheekPuff, Cheek
]);

const PARAM_MAX = new Float64Array([
  30, 30, 30, 15, 10, 12, // 0..5
  1.25, 1.25, 1, 1, 1, 1, // 6..11
  1, 1, 1, 1, 1, 1, // 12..17
  1, 1, 1, 1, 1, 1, 1, 1, 0.95, // 18..26
]);

const DEFAULT_FILTER_CONFIG = {
  minCutoff: 1.85,
  beta: 0.09,
  dCutoff: 1.2,
};

const MOUTH_CLOSE_THRESHOLD = 0.04;
const MOUTH_OPEN_THRESHOLD = 0.09;
const INV_MOUTH_OPEN_RANGE = 1 / (1 - MOUTH_CLOSE_THRESHOLD);

/**
 * Zero-allocation Structure-of-Arrays (SoA) ARKit-52 -> Live2D 27-parameter
 * retargeter with inline OneEuroFilter smoothing and O(1) mirror index mapping.
 *
 * Output order matches `WEBCAM_DRIVEN_PARAM_IDS` (`0..5` head/body, `6..26` face).
 */
export class FastMediaPipeRetargeter {
  private smoothingEnabled: boolean;
  private minCutoff: number;
  private beta: number;
  private dCutoff: number;

  // Flat calibrated neutral pose fields (zero object allocation)
  private neutralYaw = 0;
  private neutralPitch = 0;
  private neutralRoll = 0;
  private neutralBlinkL = 0.08;
  private neutralBlinkR = 0.08;
  private neutralJaw = 0.02;
  private hasNeutral = false;

  // SoA OneEuroFilter state for all 27 parameter slots
  private readonly xPrev = new Float64Array(WEBCAM_PARAM_COUNT);
  private readonly dxPrev = new Float64Array(WEBCAM_PARAM_COUNT);
  private readonly tPrev = new Float64Array(WEBCAM_PARAM_COUNT);
  private readonly init = new Uint8Array(WEBCAM_PARAM_COUNT);
  private readonly rawBuf = new Float64Array(WEBCAM_PARAM_COUNT);
  private filterPrimed = false;
  private mouthIsOpen = false;

  constructor(filterConfig: OneEuroFilterConfig | false = DEFAULT_FILTER_CONFIG) {
    if (filterConfig === false) {
      this.smoothingEnabled = false;
      this.minCutoff = DEFAULT_FILTER_CONFIG.minCutoff;
      this.beta = DEFAULT_FILTER_CONFIG.beta;
      this.dCutoff = DEFAULT_FILTER_CONFIG.dCutoff;
    } else {
      this.smoothingEnabled = true;
      this.minCutoff = Math.max(1e-4, filterConfig.minCutoff ?? DEFAULT_FILTER_CONFIG.minCutoff);
      this.beta = Math.max(0, filterConfig.beta ?? DEFAULT_FILTER_CONFIG.beta);
      this.dCutoff = Math.max(1e-4, filterConfig.dCutoff ?? DEFAULT_FILTER_CONFIG.dCutoff);
    }
  }

  public get calibrated(): boolean {
    return this.hasNeutral;
  }

  /**
   * Live-updates OneEuroFilter responsiveness without resetting calibration or
   * allocating memory.
   */
  public setFilterConfig(filterConfig: OneEuroFilterConfig | false): void {
    if (filterConfig === false) {
      this.smoothingEnabled = false;
    } else {
      this.smoothingEnabled = true;
      this.minCutoff = Math.max(1e-4, filterConfig.minCutoff ?? DEFAULT_FILTER_CONFIG.minCutoff);
      this.beta = Math.max(0, filterConfig.beta ?? DEFAULT_FILTER_CONFIG.beta);
      this.dCutoff = Math.max(1e-4, filterConfig.dCutoff ?? DEFAULT_FILTER_CONFIG.dCutoff);
    }
  }

  public reset(): void {
    this.neutralYaw = 0;
    this.neutralPitch = 0;
    this.neutralRoll = 0;
    this.neutralBlinkL = 0.08;
    this.neutralBlinkR = 0.08;
    this.neutralJaw = 0.02;
    this.hasNeutral = false;
    this.xPrev.fill(0);
    this.dxPrev.fill(0);
    this.tPrev.fill(0);
    this.init.fill(0);
    this.rawBuf.fill(0);
    this.filterPrimed = false;
    this.mouthIsOpen = false;
  }

  public calibrateFromCurrent(
    matrix16: ArrayLike<number>,
    scores52: Float32Array | null
  ): boolean {
    if (!matrix16 || matrix16.length !== 16 || (scores52 !== null && scores52.length < 52)) {
      return false;
    }

    const m0 = matrix16[0];
    const m1 = matrix16[1];
    const m2 = matrix16[2];
    const len0 = Math.sqrt(m0 * m0 + m1 * m1 + m2 * m2);
    if (!(len0 >= 1e-6) || !Number.isFinite(len0)) return false;

    const m4 = matrix16[4];
    const m5 = matrix16[5];
    const m6 = matrix16[6];
    const len1 = Math.sqrt(m4 * m4 + m5 * m5 + m6 * m6);
    if (!(len1 >= 1e-6) || !Number.isFinite(len1)) return false;

    const m8 = matrix16[8];
    const m9 = matrix16[9];
    const m10 = matrix16[10];
    const len2 = Math.sqrt(m8 * m8 + m9 * m9 + m10 * m10);
    if (!(len2 >= 1e-6) || !Number.isFinite(len2)) return false;

    const inv2 = 1 / len2;
    const pitchSin = clamp(-m9 * inv2, -1, 1);

    this.neutralYaw = Math.atan2(m8 * inv2, m10 * inv2) * RAD_TO_DEG;
    this.neutralPitch = Math.asin(pitchSin) * RAD_TO_DEG;
    this.neutralRoll = Math.atan2(m1 / len0, m5 / len1) * RAD_TO_DEG;
    if (scores52) {
      this.neutralBlinkL = finiteClamp01(scores52[IDX_EYE_BLINK_L]);
      this.neutralBlinkR = finiteClamp01(scores52[IDX_EYE_BLINK_R]);
      this.neutralJaw = finiteClamp01(scores52[IDX_JAW_OPEN]);
    }
    this.hasNeutral = true;
    return true;
  }

  public process(
    matrix16: ArrayLike<number>,
    scores52: Float32Array,
    options: WebcamTrackerOptions,
    timestampSec: number,
    outValues: Float32Array
  ): boolean {
    if (
      !matrix16 ||
      matrix16.length !== 16 ||
      !scores52 ||
      scores52.length < 52 ||
      outValues.length < WEBCAM_PARAM_COUNT
    ) {
      return false;
    }

    // Inline column-major 4x4 Euler extraction (zero allocation)
    const m0 = matrix16[0];
    const m1 = matrix16[1];
    const m2 = matrix16[2];
    const len0 = Math.sqrt(m0 * m0 + m1 * m1 + m2 * m2);
    if (!(len0 >= 1e-6) || !Number.isFinite(len0)) return false;

    const m4 = matrix16[4];
    const m5 = matrix16[5];
    const m6 = matrix16[6];
    const len1 = Math.sqrt(m4 * m4 + m5 * m5 + m6 * m6);
    if (!(len1 >= 1e-6) || !Number.isFinite(len1)) return false;

    const m8 = matrix16[8];
    const m9 = matrix16[9];
    const m10 = matrix16[10];
    const len2 = Math.sqrt(m8 * m8 + m9 * m9 + m10 * m10);
    if (!(len2 >= 1e-6) || !Number.isFinite(len2)) return false;

    const inv2 = 1 / len2;
    const rawYawDeg = Math.atan2(m8 * inv2, m10 * inv2) * RAD_TO_DEG;
    const rawPitchDeg = Math.asin(clamp(-m9 * inv2, -1, 1)) * RAD_TO_DEG;
    const rawRollDeg = Math.atan2(m1 / len0, m5 / len1) * RAD_TO_DEG;

    const mirrored = options.mirrored;
    const mirrorSign = mirrored ? -1 : 1;
    const gain = clamp(options.sensitivity, 0.4, 2.5);

    const dYaw = wrapAngleDeltaDeg(rawYawDeg, this.hasNeutral ? this.neutralYaw : 0);
    const dPitch = wrapAngleDeltaDeg(rawPitchDeg, this.hasNeutral ? this.neutralPitch : 0);
    const dRoll = wrapAngleDeltaDeg(rawRollDeg, this.hasNeutral ? this.neutralRoll : 0);

    const headYawDeg = clamp(dYaw * gain * mirrorSign, -30, 30);
    const headPitchDeg = clamp(-dPitch * gain, -30, 30);
    const headRollDeg = clamp(-dRoll * gain * mirrorSign, -30, 30);

    // Calibrated blink baseline & snap closure
    const rawBlinkL = finiteClamp01(scores52[IDX_EYE_BLINK_L]);
    const rawBlinkR = finiteClamp01(scores52[IDX_EYE_BLINK_R]);
    const baseBlinkL = this.hasNeutral ? clamp(this.neutralBlinkL, 0, 0.45) : 0.08;
    const baseBlinkR = this.hasNeutral ? clamp(this.neutralBlinkR, 0, 0.45) : 0.08;

    const calBlinkL =
      rawBlinkL >= 0.68
        ? 1.0
        : clamp((rawBlinkL - baseBlinkL) / Math.max(0.25, 0.68 - baseBlinkL), 0, 1);
    const calBlinkR =
      rawBlinkR >= 0.68
        ? 1.0
        : clamp((rawBlinkR - baseBlinkR) / Math.max(0.25, 0.68 - baseBlinkR), 0, 1);

    const eyeBlinkL = mirrored ? calBlinkR : calBlinkL;
    const eyeBlinkR = mirrored ? calBlinkL : calBlinkR;

    // Calibrated jawOpen
    const jawBase = this.hasNeutral ? clamp(this.neutralJaw, 0, 0.25) : 0.02;
    const rawJaw = finiteClamp01(scores52[IDX_JAW_OPEN]);
    const jawOpen = clamp(
      ((rawJaw - jawBase) / Math.max(0.3, 0.72 - jawBase)) * clamp(gain, 0.7, 1.8),
      0,
      1
    );

    // O(1) mirror index mapping for all remaining ARKit-52 channels
    const idx = mirrored ? MIRROR_INDEX_52 : IDENTITY_INDEX_52;

    const eyeWideL = finiteClamp01(scores52[idx[IDX_EYE_WIDE_L]]);
    const eyeWideR = finiteClamp01(scores52[idx[IDX_EYE_WIDE_R]]);
    const eyeSquintL = finiteClamp01(scores52[idx[IDX_EYE_SQUINT_L]]);
    const eyeSquintR = finiteClamp01(scores52[idx[IDX_EYE_SQUINT_R]]);
    const cheekSquintL = finiteClamp01(scores52[idx[IDX_CHEEK_SQUINT_L]]);
    const cheekSquintR = finiteClamp01(scores52[idx[IDX_CHEEK_SQUINT_R]]);
    const mouthSmileL = finiteClamp01(scores52[idx[IDX_MOUTH_SMILE_L]]);
    const mouthSmileR = finiteClamp01(scores52[idx[IDX_MOUTH_SMILE_R]]);
    const mouthFrownL = finiteClamp01(scores52[idx[IDX_MOUTH_FROWN_L]]);
    const mouthFrownR = finiteClamp01(scores52[idx[IDX_MOUTH_FROWN_R]]);

    const eyeLookInL = finiteClamp01(scores52[idx[IDX_EYE_LOOK_IN_L]]);
    const eyeLookOutL = finiteClamp01(scores52[idx[IDX_EYE_LOOK_OUT_L]]);
    const eyeLookInR = finiteClamp01(scores52[idx[IDX_EYE_LOOK_IN_R]]);
    const eyeLookOutR = finiteClamp01(scores52[idx[IDX_EYE_LOOK_OUT_R]]);
    const eyeLookUpL = finiteClamp01(scores52[idx[IDX_EYE_LOOK_UP_L]]);
    const eyeLookDownL = finiteClamp01(scores52[idx[IDX_EYE_LOOK_DOWN_L]]);
    const eyeLookUpR = finiteClamp01(scores52[idx[IDX_EYE_LOOK_UP_R]]);
    const eyeLookDownR = finiteClamp01(scores52[idx[IDX_EYE_LOOK_DOWN_R]]);

    const browInnerUp = finiteClamp01(scores52[IDX_BROW_INNER_UP]);
    const browOuterUpL = finiteClamp01(scores52[idx[IDX_BROW_OUTER_UP_L]]);
    const browOuterUpR = finiteClamp01(scores52[idx[IDX_BROW_OUTER_UP_R]]);
    const browDownL = finiteClamp01(scores52[idx[IDX_BROW_DOWN_L]]);
    const browDownR = finiteClamp01(scores52[idx[IDX_BROW_DOWN_R]]);

    const mouthClose = finiteClamp01(scores52[IDX_MOUTH_CLOSE]);
    const mouthFunnel = finiteClamp01(scores52[IDX_MOUTH_FUNNEL]);
    const mouthPucker = finiteClamp01(scores52[IDX_MOUTH_PUCKER]);
    const mouthLeft = finiteClamp01(scores52[idx[IDX_MOUTH_LEFT]]);
    const mouthRight = finiteClamp01(scores52[idx[IDX_MOUTH_RIGHT]]);
    const jawLeft = finiteClamp01(scores52[idx[IDX_JAW_LEFT]]);
    const jawRight = finiteClamp01(scores52[idx[IDX_JAW_RIGHT]]);
    const tongueOut = finiteClamp01(scores52[IDX_TONGUE_OUT]);
    const cheekPuff = finiteClamp01(scores52[IDX_CHEEK_PUFF]);

    // Schmitt-trigger mouth hysteresis [0.04, 0.09]
    const rawMouthOpen = clamp(jawOpen - mouthClose, 0, 1);
    if (!this.mouthIsOpen && rawMouthOpen >= MOUTH_OPEN_THRESHOLD) {
      this.mouthIsOpen = true;
    } else if (this.mouthIsOpen && rawMouthOpen <= MOUTH_CLOSE_THRESHOLD) {
      this.mouthIsOpen = false;
    }
    const mouthOpenY = this.mouthIsOpen
      ? clamp((rawMouthOpen - MOUTH_CLOSE_THRESHOLD) * INV_MOUTH_OPEN_RANGE, 0, 1)
      : 0;

    // Populate rawBuf[0..2] (head) and rawBuf[6..25] (face) with exact ARKit-52 formulas
    const raw = this.rawBuf;
    raw[0] = headYawDeg;
    raw[1] = headPitchDeg;
    raw[2] = headRollDeg;

    raw[6] = clamp(1 - eyeBlinkL + eyeWideL * 0.25, 0, 1.25);
    raw[7] = clamp(1 - eyeBlinkR + eyeWideR * 0.25, 0, 1.25);
    raw[8] = clamp(eyeSquintL + cheekSquintL + 0.35 * mouthSmileL, 0, 1);
    raw[9] = clamp(eyeSquintR + cheekSquintR + 0.35 * mouthSmileR, 0, 1);
    raw[10] = clamp((eyeLookInL - eyeLookOutL + (eyeLookOutR - eyeLookInR)) * 0.5, -1, 1);
    raw[11] = clamp((eyeLookUpL - eyeLookDownL + (eyeLookUpR - eyeLookDownR)) * 0.5, -1, 1);

    raw[12] = clamp(0.6 * browInnerUp + 0.5 * browOuterUpL - browDownL, -1, 1);
    raw[13] = clamp(0.6 * browInnerUp + 0.5 * browOuterUpR - browDownR, -1, 1);
    raw[14] = clamp(0.85 * browInnerUp - 0.75 * browDownL - 0.35 * browOuterUpL, -1, 1);
    raw[15] = clamp(0.85 * browInnerUp - 0.75 * browDownR - 0.35 * browOuterUpR, -1, 1);
    raw[16] = clamp(0.55 * browInnerUp + 0.45 * browOuterUpL - 0.8 * browDownL, -1, 1);
    raw[17] = clamp(0.55 * browInnerUp + 0.45 * browOuterUpR - 0.8 * browDownR, -1, 1);

    raw[18] = mouthOpenY;
    raw[19] = mouthClose;
    raw[20] = clamp((mouthSmileL + mouthSmileR) * 0.5 - (mouthFrownL + mouthFrownR) * 0.5, -1, 1);
    raw[21] = mouthFunnel;
    raw[22] = mouthPucker;
    raw[23] = clamp(mouthRight - mouthLeft + 0.4 * (jawRight - jawLeft), -1, 1);
    raw[24] = tongueOut;
    raw[25] = cheekPuff;

    // Inline SoA OneEuroFilter pass over indices 0..2 and 6..25
    if (this.smoothingEnabled) {
      const hasTs = timestampSec === timestampSec && timestampSec !== Infinity && timestampSec !== -Infinity;
      const xPrev = this.xPrev;
      const dxPrev = this.dxPrev;
      const minCutoff = this.minCutoff;
      const beta = this.beta;

      if (this.filterPrimed) {
        const prevT = this.tPrev[0];
        const t = hasTs ? timestampSec : prevT + 1 / 60;
        const dt = t - prevT;
        if (dt > 1e-9) {
          this.tPrev[0] = t;
          const invDt = 1 / dt;
          const twoPiDt = TWO_PI * dt;
          const rD = twoPiDt * this.dCutoff;
          const aD = rD / (rD + 1);
          const oneMinusAD = 1 - aD;

          for (let i = 0; i < 26; i++) {
            if (i === 3) i = 6;
            const val = raw[i];
            const prev = xPrev[i];
            const dx = (val - prev) * invDt;
            const dxHat = aD * dx + oneMinusAD * dxPrev[i];
            const cutoff = minCutoff + beta * (dxHat < 0 ? -dxHat : dxHat);
            const r = twoPiDt * cutoff;
            const a = r / (r + 1);
            const xHat = a * val + (1 - a) * prev;
            xPrev[i] = xHat;
            dxPrev[i] = dxHat;
            const lo = PARAM_MIN[i];
            const hi = PARAM_MAX[i];
            raw[i] = xHat < lo ? lo : xHat > hi ? hi : xHat;
          }
        } else {
          for (let i = 0; i < 26; i++) {
            if (i === 3) i = 6;
            const prev = xPrev[i];
            const lo = PARAM_MIN[i];
            const hi = PARAM_MAX[i];
            raw[i] = prev < lo ? lo : prev > hi ? hi : prev;
          }
        }
      } else {
        const t = hasTs ? timestampSec : 0;
        const tPrev = this.tPrev;
        const init = this.init;
        for (let i = 0; i < 26; i++) {
          if (i === 3) i = 6;
          const val = raw[i];
          xPrev[i] = val;
          dxPrev[i] = 0;
          tPrev[i] = t;
          init[i] = 1;
        }
        this.filterPrimed = true;
      }
    }

    // Post-smoothing mirror flip on horizontal gaze & mouth-X
    if (mirrored) {
      raw[10] = clamp(-raw[10], -1, 1);
      raw[23] = clamp(-raw[23], -1, 1);
    }

    // Coupled body follow-through & smile cheek blush
    raw[3] = clamp(raw[0] * 0.34, -15, 15);
    raw[4] = clamp(raw[1] * 0.22, -10, 10);
    raw[5] = clamp(raw[2] * 0.30, -12, 12);

    const smileAvg = (mouthSmileL + mouthSmileR) * 0.5;
    const smileExcess = smileAvg - 0.22;
    raw[26] = clamp(0.22 + (smileExcess > 0 ? smileExcess : 0) * 0.85, 0.22, 0.95);

    // Copy all 27 finite clamped values into output Float32Array
    for (let i = 0; i < WEBCAM_PARAM_COUNT; i++) {
      outValues[i] = raw[i];
    }

    return true;
  }
}

/**
 * Pure, deterministic mapper converting a MediaPipe raw face frame + optional
 * calibrated neutral frame into Live2D facial, head, and coupled body parameters.
 */
export function mapMediaPipeToLive2DParams(
  raw: MediaPipeRawFacePose,
  neutral: MediaPipeRawFacePose | null,
  options: WebcamTrackerOptions,
  prevState: ArkitRetargetState,
  timestampSec: number
): { params: Partial<ParamValues>; nextState: ArkitRetargetState } {
  const mirrorSign = options.mirrored ? -1 : 1;
  const gain = clamp(options.sensitivity, 0.4, 2.5);

  const dYaw = wrapAngleDeltaDeg(raw.yawDeg, neutral?.yawDeg ?? 0);
  const dPitch = wrapAngleDeltaDeg(raw.pitchDeg, neutral?.pitchDeg ?? 0);
  const dRoll = wrapAngleDeltaDeg(raw.rollDeg, neutral?.rollDeg ?? 0);

  // Live2D conventions: +AngleX = turn viewer's right, +AngleY = look up, +AngleZ = tilt CW right
  const headYawDeg = clamp(dYaw * gain * mirrorSign, -30, 30);
  const headPitchDeg = clamp(-dPitch * gain, -30, 30);
  const headRollDeg = clamp(-dRoll * gain * mirrorSign, -30, 30);

  // Normalize blendshapes with neutral baseline compensation & mirror Left/Right swap
  const bs: Record<string, number> = {};
  for (const [k, rawScore] of Object.entries(raw.blendshapes)) {
    if (!Number.isFinite(rawScore)) continue;
    const score = clamp(rawScore, 0, 1);
    const outKey = options.mirrored ? swapLeftRightBlendshapeKey(k) : k;
    bs[outKey] = score;
  }

  // Calibrate resting eye-blink baseline & snap full closure for crisp natural blinks/winks
  const calibrateBlink = (rawSide: 'Left' | 'Right'): number => {
    const rawKey = `eyeBlink${rawSide}`;
    const rawVal = clamp(raw.blendshapes[rawKey] ?? 0, 0, 1);
    const baseVal = clamp(neutral?.blendshapes[rawKey] ?? 0.08, 0, 0.45);
    if (rawVal >= 0.68) return 1.0;
    const norm = (rawVal - baseVal) / Math.max(0.25, 0.68 - baseVal);
    return clamp(norm, 0, 1);
  };

  if (options.mirrored) {
    bs.eyeBlinkLeft = calibrateBlink('Right');
    bs.eyeBlinkRight = calibrateBlink('Left');
  } else {
    bs.eyeBlinkLeft = calibrateBlink('Left');
    bs.eyeBlinkRight = calibrateBlink('Right');
  }

  // Amplify jawOpen mildly against resting jaw baseline so normal speech reads clearly
  const jawBase = clamp(neutral?.blendshapes.jawOpen ?? 0.02, 0, 0.25);
  const rawJaw = clamp(raw.blendshapes.jawOpen ?? 0, 0, 1);
  bs.jawOpen = clamp(
    ((rawJaw - jawBase) / Math.max(0.3, 0.72 - jawBase)) * clamp(gain, 0.7, 1.8),
    0,
    1
  );

  const retargeted = retargetArkitFrame(
    {
      blendshapes: bs,
      headYawDeg,
      headPitchDeg,
      headRollDeg,
      timestampSec,
    },
    prevState,
    {
      mouthCloseThreshold: MOUTH_CLOSE_THRESHOLD,
      mouthOpenThreshold: MOUTH_OPEN_THRESHOLD,
    }
  );

  const out: Partial<ParamValues> = { ...retargeted.params };

  // Mirror horizontal gaze & mouth-X cleanly so eye contact matches reflection
  if (options.mirrored) {
    if (typeof out.ParamEyeBallX === 'number') {
      out.ParamEyeBallX = clamp(-out.ParamEyeBallX, -1, 1);
    }
    if (typeof out.ParamMouthX === 'number') {
      out.ParamMouthX = clamp(-out.ParamMouthX, -1, 1);
    }
  }

  // Smooth natural body follow-through coupled to head pose
  const ax = out.ParamAngleX ?? 0;
  const ay = out.ParamAngleY ?? 0;
  const az = out.ParamAngleZ ?? 0;
  out.ParamBodyAngleX = clamp(ax * 0.34, -15, 15);
  out.ParamBodyAngleY = clamp(ay * 0.22, -10, 10);
  out.ParamBodyAngleZ = clamp(az * 0.30, -12, 12);

  // Subtle blush boost on big smile
  const smileAvg = ((bs.mouthSmileLeft ?? 0) + (bs.mouthSmileRight ?? 0)) * 0.5;
  out.ParamCheek = clamp(0.22 + Math.max(0, smileAvg - 0.22) * 0.85, 0.22, 0.95);

  return { params: out, nextState: retargeted.nextState };
}

interface MediaPipeFaceLandmarkerLike {
  detectForVideo(video: HTMLVideoElement, timestampMs: number): {
    faceLandmarks?: unknown[][];
    faceBlendshapes?: Array<{ categories: Array<{ categoryName: string; score: number }> }>;
    facialTransformationMatrixes?: Array<{ data: ArrayLike<number> }>;
  };
  close(): void;
}

const WORKER_INIT_TIMEOUT_MS = 15000;

export class Live2DWebcamFaceTracker {
  private worker: Worker | null = null;
  private workerInFlight = false;
  private landmarker: MediaPipeFaceLandmarkerLike | null = null;
  private delegate: 'GPU' | 'CPU' | null = null;
  private preferredDelegate: WebcamDelegatePreference = 'GPU';
  private filterPreset: WebcamFilterPreset = 'low-latency';
  private headOnly = false;
  private switchingBackend = false;
  private mode: WebcamTrackerMode = 'idle';
  private error: string | null = null;

  private stream: MediaStream | null = null;
  private videoEl: HTMLVideoElement | null = null;
  private previewVideoEl: HTMLVideoElement | null = null;
  private rvfcHandle: number | null = null;
  private rvfcActive = false;

  private cachedVideoW = 0;
  private cachedVideoH = 0;
  private bitmapResizeOpts: ImageBitmapOptions | null = null;
  private bitmapSizeLabel: string | null = null;

  private readonly trackerOptions: WebcamTrackerOptions = {
    mirrored: true,
    sensitivity: 1.15,
  };

  private readonly fastRetargeter = new FastMediaPipeRetargeter(
    WEBCAM_FILTER_PRESETS['low-latency']
  );
  /** Latest 30/60 Hz camera-rate retargeted targets written on Worker/camera completion. */
  private readonly outValues = new Float32Array(WEBCAM_PARAM_COUNT);
  /** 60/120 Hz display-rate interpolated output read by the main WebGL2 render loop. */
  private readonly displayValues = new Float32Array(WEBCAM_PARAM_COUNT);
  private displayPrimed = false;
  private readonly lastMatrix16 = new Float32Array(16);
  private readonly lastScores52 = new Float32Array(52);
  private readonly emptyScores52 = new Float32Array(52);
  private readonly mainThreadScores52 = new Float32Array(52);
  private mainThreadCatMap: Int8Array | null = null;
  private hasLastRaw = false;
  private hasLastScores = false;
  private reconfigureWaiter: ((ok: boolean) => void) | null = null;
  private backendConfigGen = 0;

  private readonly fastResult: WebcamTrackerFastFrameResult = {
    active: false,
    faceDetected: false,
    weight: 0,
    values: this.displayValues,
  };
  private readonly compatParams: Partial<ParamValues> = {};
  private readonly compatResult: WebcamTrackerFrameResult = {
    active: false,
    faceDetected: false,
    weight: 0,
    params: this.compatParams,
  };

  private lastVideoTime = -1;
  private lastFaceSeenMs = -Infinity;
  private lastDetectMs = 0;
  private weight = 0;
  private faceDetected = false;

  private inferMsEma = 0;
  private fpsEma = 0;
  private sessionToken = 0;
  private statusVersion = 0;

  private setMode(next: WebcamTrackerMode): void {
    if (this.mode !== next) {
      this.mode = next;
      this.statusVersion++;
    }
  }

  private setDelegate(next: 'GPU' | 'CPU' | null): void {
    if (this.delegate !== next) {
      this.delegate = next;
      this.statusVersion++;
    }
  }

  private setFaceDetected(next: boolean): void {
    if (this.faceDetected !== next) {
      this.faceDetected = next;
      this.statusVersion++;
    }
  }

  private setError(next: string | null): void {
    if (this.error !== next) {
      this.error = next;
      this.statusVersion++;
    }
  }

  /**
   * Monotonically incremented ONLY when discrete UI-relevant status fields change
   * (`mode`, `faceDetected`, `delegate`, `mirrored`, `sensitivity`, `calibrated`, `error`).
   * Never bumped by continuous `inferMs` / `fps` EMA ticks.
   */
  public getStatusVersion(): number {
    return this.statusVersion;
  }

  public getTelemetryText(): string {
    if (this.mode === 'loading') return `加载 ${this.preferredDelegate} 模型...`;
    if (this.switchingBackend) return `切换 ${this.preferredDelegate}...`;
    if (this.mode === 'error') return '异常';
    if (this.faceDetected) {
      return `${this.delegate ?? this.preferredDelegate} · ${this.inferMsEma.toFixed(1)}ms · 相机${Math.round(this.fpsEma)}fps`;
    }
    return '等待人脸入镜';
  }

  public getStatus(): WebcamTrackerStatus {
    return {
      mode: this.mode,
      delegate: this.delegate,
      preferredDelegate: this.preferredDelegate,
      filterPreset: this.filterPreset,
      switchingBackend: this.switchingBackend,
      deliveryMode: this.rvfcActive ? 'rVFC' : 'rAF',
      bitmapSize: this.bitmapSizeLabel,
      faceDetected: this.faceDetected,
      inferMs: this.inferMsEma,
      fps: this.fpsEma,
      mirrored: this.trackerOptions.mirrored,
      sensitivity: this.trackerOptions.sensitivity,
      calibrated: this.fastRetargeter.calibrated,
      error: this.error,
    };
  }

  public setFilterPreset(preset: WebcamFilterPreset): void {
    if (this.filterPreset === preset) return;
    this.filterPreset = preset;
    this.fastRetargeter.setFilterConfig(WEBCAM_FILTER_PRESETS[preset]);
    this.statusVersion++;
  }

  public async setDelegatePreference(
    pref: WebcamDelegatePreference
  ): Promise<WebcamTrackerStatus> {
    if (this.preferredDelegate === pref && (this.delegate === pref || this.mode !== 'running')) {
      return this.getStatus();
    }
    this.preferredDelegate = pref;
    this.statusVersion++;
    if (this.mode === 'running' && (this.worker || this.landmarker)) {
      await this.reconfigureActiveBackend();
    }
    return this.getStatus();
  }

  public async setHeadOnly(headOnly: boolean): Promise<WebcamTrackerStatus> {
    if (this.headOnly === headOnly) return this.getStatus();
    this.headOnly = headOnly;
    this.statusVersion++;
    if (this.mode === 'running' && (this.worker || this.landmarker)) {
      await this.reconfigureActiveBackend();
    }
    return this.getStatus();
  }

  public setMirrored(mirrored: boolean): void {
    if (this.trackerOptions.mirrored !== mirrored) {
      this.trackerOptions.mirrored = mirrored;
      this.statusVersion++;
    }
  }

  public setSensitivity(sensitivity: number): void {
    const clamped = clamp(sensitivity, 0.4, 2.5);
    if (this.trackerOptions.sensitivity !== clamped) {
      this.trackerOptions.sensitivity = clamped;
      this.statusVersion++;
    }
  }

  public calibrate(): boolean {
    if (!this.hasLastRaw) return false;
    const wasCalibrated = this.fastRetargeter.calibrated;
    const ok = this.fastRetargeter.calibrateFromCurrent(
      this.lastMatrix16,
      this.hasLastScores ? this.lastScores52 : null
    );
    if (ok && !wasCalibrated) {
      this.statusVersion++;
    }
    return ok;
  }

  public attachPreviewVideo(el: HTMLVideoElement | null): void {
    this.previewVideoEl = el;
    if (el && this.stream) {
      el.srcObject = this.stream;
      el.muted = true;
      el.playsInline = true;
      void el.play().catch(() => {});
    }
  }

  private resolveMediaPipeUrls(): { wasmUrl: string; modelUrl: string } {
    const baseHref =
      typeof window !== 'undefined' && window.location?.href
        ? window.location.href
        : 'http://localhost/';
    return {
      wasmUrl: new URL('./mediapipe/wasm', baseHref).href,
      modelUrl: new URL('./mediapipe/face_landmarker.task', baseHref).href,
    };
  }

  private tryInitWorker(wasmUrl: string, modelUrl: string): Promise<boolean> {
    if (typeof Worker === 'undefined' || typeof createImageBitmap !== 'function') {
      return Promise.resolve(false);
    }

    return new Promise<boolean>((resolve) => {
      let worker: Worker;
      try {
        worker = new Worker(new URL('./webcamFaceWorker.ts', import.meta.url), {
          type: 'module',
        });
      } catch {
        resolve(false);
        return;
      }

      let settled = false;
      const timerId = setTimeout(() => {
        if (settled) return;
        settled = true;
        try {
          worker.terminate();
        } catch {
          // ignore
        }
        resolve(false);
      }, WORKER_INIT_TIMEOUT_MS);

      const fail = () => {
        if (settled) return;
        settled = true;
        clearTimeout(timerId);
        try {
          worker.terminate();
        } catch {
          // ignore
        }
        resolve(false);
      };

      worker.onerror = fail;
      worker.onmessageerror = fail;

      worker.onmessage = (event: MessageEvent<WebcamFaceWorkerResponse>) => {
        const msg = event.data;
        if (!msg) return;
        if (msg.type === 'ready') {
          if (settled) return;
          settled = true;
          clearTimeout(timerId);
          this.worker = worker;
          this.setDelegate(msg.delegate);
          worker.onmessage = (ev: MessageEvent<WebcamFaceWorkerResponse>) => {
            this.handleWorkerMessage(ev.data);
          };
          worker.onerror = () => {
            this.workerInFlight = false;
            this.setFaceDetected(false);
          };
          resolve(true);
        } else if (msg.type === 'error') {
          fail();
        }
      };

      const initReq: WebcamFaceWorkerRequest = {
        type: 'init',
        wasmUrl,
        modelUrl,
        preferredDelegate: this.preferredDelegate,
        outputBlendshapes: !this.headOnly,
      };
      worker.postMessage(initReq);
    });
  }

  private async ensureMainThreadLandmarker(forceRecreate = false): Promise<MediaPipeFaceLandmarkerLike> {
    if (this.landmarker && !forceRecreate) return this.landmarker;
    if (this.landmarker) {
      try {
        this.landmarker.close();
      } catch {
        // ignore
      }
      this.landmarker = null;
      this.mainThreadCatMap = null;
    }

    const vision = await import('@mediapipe/tasks-vision');
    const fileset = await vision.FilesetResolver.forVisionTasks('./mediapipe/wasm');

    const baseOpts = {
      runningMode: 'VIDEO' as const,
      numFaces: 1,
      minFaceDetectionConfidence: 0.45,
      minFacePresenceConfidence: 0.45,
      minTrackingConfidence: 0.45,
      outputFaceBlendshapes: !this.headOnly,
      outputFacialTransformationMatrixes: true,
    };

    if (this.preferredDelegate === 'CPU') {
      const cpuLandmarker = await vision.FaceLandmarker.createFromOptions(fileset, {
        ...baseOpts,
        baseOptions: {
          modelAssetPath: './mediapipe/face_landmarker.task',
          delegate: 'CPU',
        },
      });
      this.landmarker = cpuLandmarker;
      this.setDelegate('CPU');
      return cpuLandmarker;
    }

    try {
      const gpuLandmarker = await vision.FaceLandmarker.createFromOptions(fileset, {
        ...baseOpts,
        baseOptions: {
          modelAssetPath: './mediapipe/face_landmarker.task',
          delegate: 'GPU',
        },
      });
      this.landmarker = gpuLandmarker;
      this.setDelegate('GPU');
      return gpuLandmarker;
    } catch {
      const cpuLandmarker = await vision.FaceLandmarker.createFromOptions(fileset, {
        ...baseOpts,
        baseOptions: {
          modelAssetPath: './mediapipe/face_landmarker.task',
          delegate: 'CPU',
        },
      });
      this.landmarker = cpuLandmarker;
      this.setDelegate('CPU');
      return cpuLandmarker;
    }
  }

  /**
   * Live-reconfigures delegate (`GPU` <-> `CPU`) or `outputFaceBlendshapes`
   * without closing the active webcam MediaStream, resetting latency EMAs so
   * the user immediately observes true latency of the newly selected backend.
   */
  private async reconfigureActiveBackend(): Promise<void> {
    const gen = ++this.backendConfigGen;
    this.switchingBackend = true;
    this.workerInFlight = false;
    this.inferMsEma = 0;
    this.fpsEma = 0;
    this.lastDetectMs = 0;
    this.statusVersion++;

    try {
      if (this.worker) {
        const { wasmUrl, modelUrl } = this.resolveMediaPipeUrls();
        await new Promise<boolean>((resolve) => {
          if (this.reconfigureWaiter) {
            this.reconfigureWaiter(false);
          }
          const timer = setTimeout(() => {
            if (this.reconfigureWaiter === done) {
              this.reconfigureWaiter = null;
              resolve(false);
            }
          }, WORKER_INIT_TIMEOUT_MS);
          const done = (ok: boolean) => {
            clearTimeout(timer);
            if (this.reconfigureWaiter === done) {
              this.reconfigureWaiter = null;
            }
            resolve(ok);
          };
          this.reconfigureWaiter = done;
          const req: WebcamFaceWorkerRequest = {
            type: 'init',
            wasmUrl,
            modelUrl,
            preferredDelegate: this.preferredDelegate,
            outputBlendshapes: !this.headOnly,
          };
          this.worker?.postMessage(req);
        });
      } else if (this.landmarker) {
        await this.ensureMainThreadLandmarker(true);
      }
    } catch {
      // keep existing error handling non-fatal during live toggle
    } finally {
      if (gen === this.backendConfigGen) {
        this.switchingBackend = false;
        this.workerInFlight = false;
        this.statusVersion++;
      }
    }
  }

  private async ensureBackend(): Promise<void> {
    if (this.worker || this.landmarker) return;

    const { wasmUrl, modelUrl } = this.resolveMediaPipeUrls();
    const workerOk = await this.tryInitWorker(wasmUrl, modelUrl);
    if (workerOk) return;

    await this.ensureMainThreadLandmarker();
  }

  private updateTimingEma(inferMs: number, sampleNowMs: number): void {
    if (inferMs > 0 && Number.isFinite(inferMs)) {
      this.inferMsEma = this.inferMsEma === 0 ? inferMs : this.inferMsEma * 0.85 + inferMs * 0.15;
    }
    if (this.lastDetectMs > 0) {
      const frameGapMs = sampleNowMs - this.lastDetectMs;
      if (frameGapMs > 2 && frameGapMs < 1000) {
        const instFps = 1000 / frameGapMs;
        this.fpsEma = this.fpsEma === 0 ? instFps : this.fpsEma * 0.85 + instFps * 0.15;
      }
    }
    this.lastDetectMs = sampleNowMs;
  }

  private consumeRawDetection(
    matrix16: ArrayLike<number>,
    scores52: Float32Array | null,
    timestampMs: number
  ): void {
    for (let i = 0; i < 16; i++) {
      this.lastMatrix16[i] = matrix16[i];
    }
    if (scores52) {
      this.lastScores52.set(scores52);
      this.hasLastScores = true;
    }
    this.hasLastRaw = true;

    const activeScores = scores52 ?? (this.hasLastScores ? this.lastScores52 : this.emptyScores52);

    // Auto-calibrate on the very first clean frontal detection
    if (!this.fastRetargeter.calibrated) {
      if (this.fastRetargeter.calibrateFromCurrent(this.lastMatrix16, scores52)) {
        this.statusVersion++;
      }
    }

    const ok = this.fastRetargeter.process(
      this.lastMatrix16,
      activeScores,
      this.trackerOptions,
      timestampMs / 1000,
      this.outValues
    );

    if (ok) {
      if (!this.displayPrimed) {
        this.displayValues.set(this.outValues);
        this.displayPrimed = true;
      }
      this.setFaceDetected(true);
      this.lastFaceSeenMs = timestampMs;
    } else {
      this.setFaceDetected(false);
    }
  }

  private handleWorkerMessage(msg: WebcamFaceWorkerResponse): void {
    if (!msg) return;
    if (msg.type === 'ready') {
      this.setDelegate(msg.delegate);
      this.workerInFlight = false;
      if (this.reconfigureWaiter) {
        this.reconfigureWaiter(true);
      }
      return;
    }
    if (msg.type === 'error') {
      this.workerInFlight = false;
      if (this.reconfigureWaiter) {
        this.reconfigureWaiter(false);
      }
      return;
    }
    if (msg.type !== 'result') return;
    this.workerInFlight = false;
    if (this.mode !== 'running' || this.switchingBackend) return;

    const nowMs = msg.timestampMs > 0 ? msg.timestampMs : performance.now();
    this.updateTimingEma(msg.inferMs, nowMs);

    if (msg.faceDetected && msg.matrix16) {
      this.consumeRawDetection(msg.matrix16, msg.scores52, nowMs);
    } else {
      this.setFaceDetected(false);
    }
  }

  private updateBitmapResizeCache(video: HTMLVideoElement): void {
    const w = video.videoWidth;
    const h = video.videoHeight;
    if (w <= 0 || h <= 0) return;
    if (w === this.cachedVideoW && h === this.cachedVideoH) return;

    this.cachedVideoW = w;
    this.cachedVideoH = h;
    const target = computeTrackerBitmapSize(w, h);
    if (target) {
      this.bitmapResizeOpts = {
        resizeWidth: target.resizeWidth,
        resizeHeight: target.resizeHeight,
        resizeQuality: 'low',
      };
      this.bitmapSizeLabel = `${target.resizeWidth}×${target.resizeHeight}`;
    } else {
      this.bitmapResizeOpts = null;
      this.bitmapSizeLabel = `${w}×${h}`;
    }
    this.statusVersion++;
  }

  private dispatchWorkerFrame(video: HTMLVideoElement, frameTsMs: number): void {
    if (
      !this.worker ||
      this.workerInFlight ||
      this.switchingBackend ||
      this.mode !== 'running' ||
      video.readyState < 2 ||
      video.videoWidth <= 0
    ) {
      return;
    }

    this.lastVideoTime = video.currentTime;
    this.updateBitmapResizeCache(video);
    this.workerInFlight = true;
    const token = this.sessionToken;
    const resizeOpts = this.bitmapResizeOpts;

    const bitmapPromise = resizeOpts
      ? createImageBitmap(video, resizeOpts)
      : createImageBitmap(video);

    bitmapPromise
      .then((bitmap) => {
        if (
          token !== this.sessionToken ||
          this.mode !== 'running' ||
          this.switchingBackend ||
          !this.worker
        ) {
          bitmap.close();
          this.workerInFlight = false;
          return;
        }
        const req: WebcamFaceWorkerRequest = {
          type: 'frame',
          bitmap,
          timestampMs: frameTsMs,
        };
        this.worker.postMessage(req, [bitmap]);
      })
      .catch(() => {
        if (token === this.sessionToken) {
          this.workerInFlight = false;
        }
      });
  }

  private startVideoFrameLoop(video: HTMLVideoElement): void {
    this.stopVideoFrameLoop();
    if (typeof video.requestVideoFrameCallback !== 'function' || !this.worker) {
      if (this.rvfcActive) {
        this.rvfcActive = false;
        this.statusVersion++;
      }
      return;
    }

    const token = this.sessionToken;
    this.rvfcActive = true;
    this.statusVersion++;

    const onVideoFrame = (now: number) => {
      if (token !== this.sessionToken || this.mode !== 'running' || this.videoEl !== video) {
        this.rvfcHandle = null;
        return;
      }
      this.dispatchWorkerFrame(video, now);
      if (typeof video.requestVideoFrameCallback === 'function') {
        this.rvfcHandle = video.requestVideoFrameCallback(onVideoFrame);
      }
    };

    this.rvfcHandle = video.requestVideoFrameCallback(onVideoFrame);
  }

  private stopVideoFrameLoop(): void {
    if (this.rvfcHandle !== null && this.videoEl) {
      if (typeof this.videoEl.cancelVideoFrameCallback === 'function') {
        try {
          this.videoEl.cancelVideoFrameCallback(this.rvfcHandle);
        } catch {
          // ignore
        }
      }
    }
    this.rvfcHandle = null;
    if (this.rvfcActive) {
      this.rvfcActive = false;
      this.statusVersion++;
    }
  }

  public async start(): Promise<WebcamTrackerStatus> {
    if (this.mode === 'running' || this.mode === 'loading') {
      return this.getStatus();
    }

    const token = ++this.sessionToken;
    this.setMode('loading');
    this.setError(null);
    this.setFaceDetected(false);
    this.weight = 0;
    this.lastVideoTime = -1;
    this.lastDetectMs = 0;
    this.inferMsEma = 0;
    this.fpsEma = 0;
    this.workerInFlight = false;
    this.hasLastRaw = false;
    this.hasLastScores = false;
    this.outValues.fill(0);
    this.displayValues.fill(0);
    this.displayPrimed = false;
    if (this.fastRetargeter.calibrated) {
      this.statusVersion++;
    }
    this.fastRetargeter.reset();

    if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
      this.setError('当前浏览器不支持摄像头采集（需 HTTPS 或 localhost）');
      this.setMode('error');
      return this.getStatus();
    }

    try {
      // Load MediaPipe Worker/GPU model and open low-latency 320x240@60fps webcam in parallel
      const [_, stream] = await Promise.all([
        this.ensureBackend(),
        navigator.mediaDevices.getUserMedia({
          video: {
            width: { ideal: 320 },
            height: { ideal: 240 },
            frameRate: { ideal: 60 },
            facingMode: 'user',
          },
          audio: false,
        }),
      ]);

      if (token !== this.sessionToken) {
        for (const t of stream.getTracks()) t.stop();
        return this.getStatus();
      }

      const video = document.createElement('video');
      video.srcObject = stream;
      video.muted = true;
      video.playsInline = true;
      await video.play();

      if (token !== this.sessionToken) {
        video.pause();
        video.srcObject = null;
        for (const t of stream.getTracks()) t.stop();
        return this.getStatus();
      }

      this.stream = stream;
      this.videoEl = video;
      if (this.previewVideoEl) {
        this.previewVideoEl.srcObject = stream;
        this.previewVideoEl.muted = true;
        this.previewVideoEl.playsInline = true;
        void this.previewVideoEl.play().catch(() => {});
      }

      this.setError(null);
      this.setMode('running');
      this.startVideoFrameLoop(video);
      return this.getStatus();
    } catch (err) {
      if (token !== this.sessionToken) return this.getStatus();
      const rawMsg =
        err instanceof Error ? err.message || err.name : String(err);
      if (/Permission|NotAllowed|denied/i.test(rawMsg)) {
        this.setError('摄像头权限被拒绝，请在浏览器地址栏允许相机访问');
      } else if (/NotFound|DevicesNotFound/i.test(rawMsg)) {
        this.setError('未检测到可用摄像头设备');
      } else {
        this.setError(`面捕启动失败：${rawMsg}`);
      }
      this.setMode('error');
      return this.getStatus();
    }
  }

  public stop(): WebcamTrackerStatus {
    this.sessionToken++;
    this.backendConfigGen++;
    this.stopVideoFrameLoop();
    this.workerInFlight = false;
    this.switchingBackend = false;
    this.cachedVideoW = 0;
    this.cachedVideoH = 0;
    this.bitmapResizeOpts = null;
    this.bitmapSizeLabel = null;
    this.hasLastRaw = false;
    this.hasLastScores = false;
    this.outValues.fill(0);
    this.displayValues.fill(0);
    this.displayPrimed = false;
    if (this.reconfigureWaiter) {
      this.reconfigureWaiter(false);
    }
    if (this.videoEl) {
      this.videoEl.pause();
      this.videoEl.srcObject = null;
      this.videoEl = null;
    }
    if (this.previewVideoEl) {
      this.previewVideoEl.pause();
      this.previewVideoEl.srcObject = null;
    }
    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        track.stop();
      }
      this.stream = null;
    }
    this.weight = 0;
    this.lastVideoTime = -1;
    this.lastDetectMs = 0;
    this.hasLastRaw = false;
    this.hasLastScores = false;
    this.outValues.fill(0);
    this.displayValues.fill(0);
    this.displayPrimed = false;
    if (this.fastRetargeter.calibrated) {
      this.statusVersion++;
    }
    this.fastRetargeter.reset();
    for (let i = 0; i < WEBCAM_DRIVEN_PARAM_IDS.length; i++) {
      delete this.compatParams[WEBCAM_DRIVEN_PARAM_IDS[i]];
    }
    this.setFaceDetected(false);
    this.setError(null);
    this.setMode('idle');
    return this.getStatus();
  }

  public dispose(): void {
    this.stop();
    if (this.worker) {
      try {
        const req: WebcamFaceWorkerRequest = { type: 'dispose' };
        this.worker.postMessage(req);
        this.worker.terminate();
      } catch {
        // ignore dispose error
      }
      this.worker = null;
    }
    if (this.landmarker) {
      try {
        this.landmarker.close();
      } catch {
        // ignore close error
      }
      this.landmarker = null;
    }
    this.setDelegate(null);
  }

  /**
   * Zero-allocation rAF tick returning a reused struct with `Float32Array(27)` values.
   * In Worker mode, dispatches frames asynchronously via `createImageBitmap` + zero-copy
   * transfer with single-frame backpressure so the main thread never blocks on ML inference.
   */
  public tickFast(nowMs: number, dtSec: number): WebcamTrackerFastFrameResult {
    if (this.mode !== 'running' || (!this.worker && !this.landmarker) || !this.videoEl) {
      this.fastResult.active = false;
      this.fastResult.faceDetected = false;
      this.fastResult.weight = 0;
      return this.fastResult;
    }

    const video = this.videoEl;
    if (
      !this.switchingBackend &&
      video.readyState >= 2 &&
      video.videoWidth > 0 &&
      video.currentTime !== this.lastVideoTime
    ) {
      if (this.worker) {
        // When requestVideoFrameCallback is active, frames are dispatched immediately upon
        // camera arrival rather than waiting for the display rAF cadence.
        if (!this.rvfcActive) {
          this.dispatchWorkerFrame(video, nowMs);
        }
      } else if (this.landmarker) {
        this.lastVideoTime = video.currentTime;
        const t0 = performance.now();
        try {
          const res = this.landmarker.detectForVideo(video, t0);
          const inferMs = performance.now() - t0;
          this.updateTimingEma(inferMs, nowMs);

          const matrixData = res.facialTransformationMatrixes?.[0]?.data;
          const categories = res.faceBlendshapes?.[0]?.categories;
          const hasMatrix = Boolean(matrixData && matrixData.length === 16);
          const hasCategories = Boolean(categories && categories.length > 0);

          if (hasMatrix && (this.headOnly || hasCategories)) {
            if (!this.headOnly && hasCategories) {
              if (!this.mainThreadCatMap || this.mainThreadCatMap.length !== categories!.length) {
                const map = new Int8Array(categories!.length);
                for (let i = 0; i < categories!.length; i++) {
                  const idx = ARKIT_52_INDEX_MAP.get(categories![i].categoryName);
                  map[i] = idx !== undefined ? idx : -1;
                }
                this.mainThreadCatMap = map;
              }

              const scores = this.mainThreadScores52;
              scores.fill(0);
              const catMap = this.mainThreadCatMap;
              for (let i = 0, len = categories!.length; i < len; i++) {
                const idx = catMap[i];
                if (idx >= 0) {
                  const s = categories![i].score;
                  scores[idx] = s > 0 ? (s < 1 ? s : 1) : 0;
                }
              }
              this.consumeRawDetection(matrixData!, scores, nowMs);
            } else {
              this.consumeRawDetection(matrixData!, null, nowMs);
            }
          } else {
            this.setFaceDetected(false);
          }
        } catch {
          this.setFaceDetected(false);
        }
      }
    }

    // 60/120 Hz zero-allocation render-frame interpolation bridging 30 Hz camera updates
    if (this.hasLastRaw) {
      if (!this.displayPrimed) {
        this.displayValues.set(this.outValues);
        this.displayPrimed = true;
      } else {
        stepRenderInterpolationInPlace(
          this.displayValues,
          this.outValues,
          dtSec,
          this.filterPreset
        );
      }
    }

    // Smooth engagement / face-lost release envelope
    const sinceSeenMs = nowMs - this.lastFaceSeenMs;
    const targetWeight = sinceSeenMs < 550 ? 1 : 0;
    const rate = targetWeight > this.weight ? 10 : 3.2;
    this.weight += (targetWeight - this.weight) * Math.min(1, dtSec * rate);
    if (this.weight < 1e-4 && !this.faceDetected) {
      this.displayPrimed = false;
    }

    this.fastResult.active = true;
    this.fastResult.faceDetected = this.faceDetected;
    this.fastResult.weight = clamp(this.weight, 0, 1);
    return this.fastResult;
  }

  /**
   * Compatible rAF tick returning `Partial<ParamValues>` populated from the
   * zero-allocation `Float32Array(27)` fast path.
   */
  public tick(nowMs: number, dtSec: number): WebcamTrackerFrameResult {
    const fast = this.tickFast(nowMs, dtSec);
    if (!fast.active) {
      this.compatResult.active = false;
      this.compatResult.faceDetected = false;
      this.compatResult.weight = 0;
      return this.compatResult;
    }

    if (this.hasLastRaw) {
      const vals = fast.values;
      const params = this.compatParams;
      for (let i = 0; i < WEBCAM_PARAM_COUNT; i++) {
        params[WEBCAM_DRIVEN_PARAM_IDS[i]] = vals[i];
      }
    }

    this.compatResult.active = true;
    this.compatResult.faceDetected = fast.faceDetected;
    this.compatResult.weight = fast.weight;
    return this.compatResult;
  }
}

export { createArkitRetargetState };
