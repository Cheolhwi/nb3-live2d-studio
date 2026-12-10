import {
  PARAM_DEFINITIONS,
  type EasingType,
  type MotionClip,
  type MotionKeyframe,
  type MotionPlaybackState,
  type MotionTrack,
  type ParamId,
  type ParamValues,
} from '../types/live2d';
import { evaluateCubismSegments } from './motion3Parser';

// ---------------------------------------------------------------------------
// Parameter bounds lookup (strictly clamped to PARAM_DEFINITIONS [min, max])
// ---------------------------------------------------------------------------

interface ParamBounds {
  min: number;
  max: number;
  defaultValue: number;
}

const PARAM_BOUNDS: Record<ParamId, ParamBounds> = (() => {
  const map = {} as Record<ParamId, ParamBounds>;
  for (const def of PARAM_DEFINITIONS) {
    map[def.id] = {
      min: def.min,
      max: def.max,
      defaultValue: def.defaultValue,
    };
  }
  return map;
})();

const ALL_PARAM_IDS: ParamId[] = PARAM_DEFINITIONS.map((d) => d.id);

const EYE_DRIVEN_PARAMS: ReadonlySet<ParamId> = new Set<ParamId>([
  'ParamEyeLOpen',
  'ParamEyeROpen',
  'ParamEyeLSmile',
  'ParamEyeRSmile',
  'ParamEyeBallX',
  'ParamEyeBallY',
]);

function clamp(value: number, min: number, max: number): number {
  return value < min ? min : value > max ? max : value;
}

function clampParam(id: ParamId, value: number): number {
  const bounds = PARAM_BOUNDS[id];
  return bounds ? clamp(value, bounds.min, bounds.max) : value;
}

function smoothstep(t: number): number {
  const u = clamp(t, 0, 1);
  return u * u * (3 - 2 * u);
}

// ---------------------------------------------------------------------------
// Normalized Cubic Bezier solver for organic asymmetric anime timing curves
// ---------------------------------------------------------------------------

function evalCubicBezier1D(u: number, p1: number, p2: number): number {
  const inv = 1 - u;
  return 3 * inv * inv * u * p1 + 3 * inv * u * u * p2 + u * u * u;
}

function evalCubicBezierDerivative1D(u: number, p1: number, p2: number): number {
  const inv = 1 - u;
  return 3 * inv * inv * p1 + 6 * inv * u * (p2 - p1) + 3 * u * u * (1 - p2);
}

function solveCubicBezier(t: number, x1: number, y1: number, x2: number, y2: number): number {
  const x = clamp(t, 0, 1);
  if (x === 0 || x === 1) return x;

  let u = x;
  for (let i = 0; i < 6; i++) {
    const err = evalCubicBezier1D(u, x1, x2) - x;
    if (Math.abs(err) < 1e-5) break;
    const slope = evalCubicBezierDerivative1D(u, x1, x2);
    if (Math.abs(slope) < 1e-6) break;
    u = clamp(u - err / slope, 0, 1);
  }
  return evalCubicBezier1D(u, y1, y2);
}

function applyEasing(t: number, ease: EasingType = 'easeInOut'): number {
  const u = clamp(t, 0, 1);
  switch (ease) {
    case 'linear':
      return u;
    case 'easeIn':
      return u * u;
    case 'easeOut':
      return 1 - (1 - u) * (1 - u);
    case 'cubicIn':
      return u * u * u;
    case 'cubicOut': {
      const inv = 1 - u;
      return 1 - inv * inv * inv;
    }
    case 'backOut': {
      // ~10% damped overshoot matching anime settle inertia
      const c1 = 1.70158;
      const c3 = c1 + 1;
      const d = u - 1;
      return 1 + c3 * d * d * d + c1 * d * d;
    }
    case 'smooth':
      // Soft settle / relaxation Bezier (0.40, 0.0, 0.30, 1.0)
      return solveCubicBezier(u, 0.4, 0.0, 0.3, 1.0);
    case 'easeInOut':
      // Organic asymmetric anime Bezier (0.35, 0.0, 0.22, 1.0): brisk attack, cushioned brake
      return solveCubicBezier(u, 0.35, 0.0, 0.22, 1.0);
  }
}

function sampleKeyframes(keyframes: MotionKeyframe[], t: number): number {
  const len = keyframes.length;
  if (len === 0) return 0;
  if (len === 1 || t <= keyframes[0].t) return keyframes[0].v;
  if (t >= keyframes[len - 1].t) return keyframes[len - 1].v;

  // Binary search for segment [lo, lo + 1] containing t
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
  if (span <= 1e-6) return k1.v;

  const raw = (t - k0.t) / span;
  const eased = applyEasing(raw, k1.ease ?? k0.ease ?? 'easeInOut');
  return k0.v + (k1.v - k0.v) * eased;
}

// Compact keyframe helper to keep choreography timelines readable & exact
function kf(t: number, v: number, ease?: EasingType): MotionKeyframe {
  return ease ? { t, v, ease } : { t, v };
}

function track(
  param: ParamId,
  keyframes: MotionKeyframe[],
  mode: 'override' | 'add' = 'override'
): MotionTrack {
  return { param, mode, keyframes };
}

// ---------------------------------------------------------------------------
// 10 Human-Grade Anime Live2D Motions (BUILTIN_MOTIONS)
// Choreographed with:
//   - Anticipation -> Main Action -> Overshoot/Settle -> Living Hold/Recovery
//   - Hierarchy of Lag (Eye -> Brow -> Head -> Z-Tilt -> Body -> Arm -> Forearm)
//   - Arc Coupling (AngleX paired with AngleY arc + lagged AngleZ tilt)
//   - Anti-Twinning (staggered asymmetric L/R arms & brows, contrapposto)
//   - Asymmetric Blinks (40-60ms close, 20-40ms shut, 60-100ms open)
//   - Trailing 250-400ms physics settle tails
// ---------------------------------------------------------------------------

export const BUILTIN_MOTIONS: MotionClip[] = [
  // 1. NOD — Affirmation / Warm Double Nod (~1.55s)
  {
    id: 'nod',
    name: 'Nod',
    nameZh: '点头赞同',
    description: '向上微抬蓄力 → 干脆深点头配微笑软眼 → 轻弹二次确认点头 → 柔和回正',
    duration: 1.55,
    fadeIn: 0.14,
    fadeOut: 0.28,
    tracks: [
      // Head primary Y: brief chin lift -> crisp deep nod #1 -> rebound -> smaller/faster nod #2 -> overshoot -> settle
      track('ParamAngleY', [
        kf(0.0, 0),
        kf(0.15, 5.5, 'easeOut'),
        kf(0.39, -19.5, 'cubicOut'),
        kf(0.43, -21.0, 'easeOut'),
        kf(0.65, 4.6, 'easeInOut'),
        kf(0.87, -12.6, 'cubicOut'),
        kf(1.09, 3.0, 'easeInOut'),
        kf(1.30, 0, 'smooth'),
        kf(1.55, 0, 'linear'),
      ]),
      // Subtle warm X turn so nod never travels on a single sterile vertical rail
      track('ParamAngleX', [
        kf(0.0, 0),
        kf(0.18, -1.6, 'easeOut'),
        kf(0.46, 3.2, 'easeInOut'),
        kf(0.92, 2.0, 'smooth'),
        kf(1.32, 0, 'smooth'),
        kf(1.55, 0, 'linear'),
      ]),
      // Lagged Z tilt (+65ms behind AngleY) adding warmth and inertia
      track('ParamAngleZ', [
        kf(0.0, 0),
        kf(0.21, -1.8, 'easeOut'),
        kf(0.48, 5.2, 'easeInOut'),
        kf(0.73, 1.4, 'smooth'),
        kf(0.95, 3.6, 'easeInOut'),
        kf(1.34, 0, 'smooth'),
        kf(1.55, 0, 'linear'),
      ]),
      // Counter-tracking gaze Y so character maintains viewer eye contact during head dips
      track('ParamEyeBallY', [
        kf(0.0, 0),
        kf(0.12, -0.06, 'easeOut'),
        kf(0.40, 0.28, 'cubicOut'),
        kf(0.66, -0.04, 'easeInOut'),
        kf(0.88, 0.20, 'cubicOut'),
        kf(1.24, 0, 'smooth'),
        kf(1.55, 0, 'linear'),
      ]),
      // Asymmetric softening blink on nod #1 (50ms close, 35ms shut, 90ms open)
      track('ParamEyeLOpen', [
        kf(0.0, 1.0),
        kf(0.20, 1.0, 'linear'),
        kf(0.25, 0.01, 'linear'),
        kf(0.29, 0.01, 'linear'),
        kf(0.39, 0.88, 'easeOut'),
        kf(0.92, 0.92, 'smooth'),
        kf(1.34, 1.0, 'smooth'),
        kf(1.55, 1.0, 'linear'),
      ]),
      track('ParamEyeROpen', [
        kf(0.0, 1.0),
        kf(0.21, 1.0, 'linear'),
        kf(0.26, 0.02, 'linear'),
        kf(0.30, 0.02, 'linear'),
        kf(0.41, 0.90, 'easeOut'),
        kf(0.94, 0.93, 'smooth'),
        kf(1.36, 1.0, 'smooth'),
        kf(1.55, 1.0, 'linear'),
      ]),
      track('ParamEyeLSmile', [
        kf(0.0, 0),
        kf(0.24, 0.20, 'easeIn'),
        kf(0.44, 0.66, 'cubicOut'),
        kf(0.96, 0.56, 'smooth'),
        kf(1.42, 0, 'smooth'),
        kf(1.55, 0, 'linear'),
      ]),
      track('ParamEyeRSmile', [
        kf(0.0, 0),
        kf(0.27, 0.18, 'easeIn'),
        kf(0.47, 0.61, 'cubicOut'),
        kf(0.99, 0.52, 'smooth'),
        kf(1.44, 0, 'smooth'),
        kf(1.55, 0, 'linear'),
      ]),
      // Gentle brow lift on anticipation (L/R staggered 30ms)
      track('ParamBrowLY', [
        kf(0.0, 0),
        kf(0.13, 0.24, 'easeOut'),
        kf(0.42, 0.34, 'easeInOut'),
        kf(0.95, 0.22, 'smooth'),
        kf(1.36, 0, 'smooth'),
        kf(1.55, 0, 'linear'),
      ]),
      track('ParamBrowRY', [
        kf(0.0, 0),
        kf(0.16, 0.19, 'easeOut'),
        kf(0.45, 0.29, 'easeInOut'),
        kf(0.98, 0.18, 'smooth'),
        kf(1.38, 0, 'smooth'),
        kf(1.55, 0, 'linear'),
      ]),
      // Warm affirming smile + tiny gentle "un" breath opening
      track('ParamMouthForm', [
        kf(0.0, 0.25),
        kf(0.18, 0.45, 'easeOut'),
        kf(0.46, 0.84, 'cubicOut'),
        kf(1.06, 0.72, 'smooth'),
        kf(1.46, 0.25, 'smooth'),
        kf(1.55, 0.25, 'linear'),
      ]),
      track('ParamMouthOpenY', [
        kf(0.0, 0),
        kf(0.22, 0.04, 'easeIn'),
        kf(0.43, 0.20, 'cubicOut'),
        kf(0.72, 0.06, 'smooth'),
        kf(0.90, 0.13, 'easeOut'),
        kf(1.24, 0, 'smooth'),
        kf(1.55, 0, 'linear'),
      ]),
      track('ParamCheek', [
        kf(0.0, 0.22),
        kf(0.48, 0.46, 'easeOut'),
        kf(1.12, 0.40, 'smooth'),
        kf(1.48, 0.22, 'smooth'),
        kf(1.55, 0.22, 'linear'),
      ]),
      // Torso lags ~80ms behind head
      track('ParamBodyAngleY', [
        kf(0.0, 0),
        kf(0.20, 1.4, 'easeOut'),
        kf(0.48, -3.4, 'cubicOut'),
        kf(0.72, 0.6, 'easeInOut'),
        kf(0.95, -2.0, 'cubicOut'),
        kf(1.32, 0, 'smooth'),
        kf(1.55, 0, 'linear'),
      ]),
      track('ParamBodyAngleZ', [
        kf(0.0, 0),
        kf(0.52, -1.6, 'easeInOut'),
        kf(1.00, -1.0, 'smooth'),
        kf(1.36, 0, 'smooth'),
        kf(1.55, 0, 'linear'),
      ]),
      track('ParamBodyOffsetY', [
        kf(0.0, 0),
        kf(0.17, 0.08, 'easeOut'),
        kf(0.48, -0.17, 'cubicOut'),
        kf(0.72, 0.04, 'easeInOut'),
        kf(0.96, -0.10, 'cubicOut'),
        kf(1.18, 0.02, 'smooth'),
        kf(1.34, 0, 'smooth'),
        kf(1.55, 0, 'linear'),
      ]),
      // Subtle asymmetric arm response
      track('ParamArmL', [
        kf(0.0, 0),
        kf(0.54, -0.09, 'easeInOut'),
        kf(1.02, -0.05, 'smooth'),
        kf(1.38, 0, 'smooth'),
        kf(1.55, 0, 'linear'),
      ]),
      track('ParamArmR', [
        kf(0.0, 0),
        kf(0.60, -0.13, 'easeInOut'),
        kf(1.08, -0.07, 'smooth'),
        kf(1.42, 0, 'smooth'),
        kf(1.55, 0, 'linear'),
      ]),
      track('ParamBreath', [
        kf(0.0, 0.5),
        kf(0.16, 0.78, 'easeOut'),
        kf(0.54, 0.34, 'smooth'),
        kf(1.05, 0.56, 'smooth'),
        kf(1.42, 0.5, 'smooth'),
        kf(1.55, 0.5, 'linear'),
      ]),
    ],
  },

  // 2. SHAKE — Refusal / "No" (~1.75s)
  {
    id: 'shake',
    name: 'Head Shake',
    nameZh: '摇头否定',
    description: '轻吸微眨蓄力 → 衰减幅度左-右-左弧线摇头配反向歪头 → 轻皱眉嘟嘴 → 干净收势',
    duration: 1.75,
    fadeIn: 0.14,
    fadeOut: 0.30,
    tracks: [
      // Gaze leads initial left dart, then counter-rotates against AngleX to maintain contact
      track('ParamEyeBallX', [
        kf(0.0, 0),
        kf(0.09, -0.38, 'cubicOut'),
        kf(0.37, 0.34, 'easeInOut'),
        kf(0.64, -0.30, 'easeInOut'),
        kf(0.91, 0.20, 'easeInOut'),
        kf(1.16, -0.08, 'smooth'),
        kf(1.38, 0, 'smooth'),
        kf(1.75, 0, 'linear'),
      ]),
      // Decaying asymmetric swings: wind-up +4.5 -> -22 -> +19 -> -12.5 -> +5 -> 0
      track('ParamAngleX', [
        kf(0.0, 0),
        kf(0.14, 4.5, 'easeIn'),
        kf(0.37, -22.0, 'cubicOut'),
        kf(0.64, 19.0, 'easeInOut'),
        kf(0.91, -12.5, 'easeInOut'),
        kf(1.17, 5.2, 'smooth'),
        kf(1.42, 0, 'smooth'),
        kf(1.75, 0, 'linear'),
      ]),
      // Shallow U-arc on AngleY dipping through every center crossing
      track('ParamAngleY', [
        kf(0.0, 0),
        kf(0.14, 1.8, 'easeOut'),
        kf(0.25, -3.6, 'easeInOut'),
        kf(0.37, 1.2, 'easeOut'),
        kf(0.50, -3.4, 'easeInOut'),
        kf(0.64, 0.8, 'easeOut'),
        kf(0.77, -2.6, 'easeInOut'),
        kf(0.91, 0.5, 'easeOut'),
        kf(1.04, -1.5, 'smooth'),
        kf(1.38, 0, 'smooth'),
        kf(1.75, 0, 'linear'),
      ]),
      // Opposite Z tilt lagged +70ms behind AngleX
      track('ParamAngleZ', [
        kf(0.0, 0),
        kf(0.20, -1.8, 'easeIn'),
        kf(0.44, 6.8, 'easeInOut'),
        kf(0.71, -5.8, 'easeInOut'),
        kf(0.98, 3.6, 'easeInOut'),
        kf(1.24, -1.5, 'smooth'),
        kf(1.47, 0, 'smooth'),
        kf(1.75, 0, 'linear'),
      ]),
      // Asymmetric micro-blink on onset + soft settle blink on center arrival
      track('ParamEyeLOpen', [
        kf(0.0, 1.0),
        kf(0.06, 1.0, 'linear'),
        kf(0.11, 0.0, 'linear'),
        kf(0.14, 0.0, 'linear'),
        kf(0.23, 0.90, 'easeOut'),
        kf(1.10, 0.92, 'linear'),
        kf(1.15, 0.01, 'linear'),
        kf(1.18, 0.01, 'linear'),
        kf(1.28, 1.0, 'easeOut'),
        kf(1.75, 1.0, 'linear'),
      ]),
      track('ParamEyeROpen', [
        kf(0.0, 1.0),
        kf(0.07, 1.0, 'linear'),
        kf(0.12, 0.01, 'linear'),
        kf(0.15, 0.01, 'linear'),
        kf(0.24, 0.92, 'easeOut'),
        kf(1.11, 0.93, 'linear'),
        kf(1.16, 0.02, 'linear'),
        kf(1.19, 0.02, 'linear'),
        kf(1.29, 1.0, 'easeOut'),
        kf(1.75, 1.0, 'linear'),
      ]),
      // Slightly knit asymmetric brows
      track('ParamBrowLY', [
        kf(0.0, 0),
        kf(0.20, -0.24, 'easeOut'),
        kf(0.96, -0.18, 'smooth'),
        kf(1.44, 0, 'smooth'),
        kf(1.75, 0, 'linear'),
      ]),
      track('ParamBrowRY', [
        kf(0.0, 0),
        kf(0.23, -0.17, 'easeOut'),
        kf(0.99, -0.12, 'smooth'),
        kf(1.46, 0, 'smooth'),
        kf(1.75, 0, 'linear'),
      ]),
      track('ParamBrowLAngle', [
        kf(0.0, 0),
        kf(0.22, -0.40, 'easeOut'),
        kf(1.02, -0.28, 'smooth'),
        kf(1.46, 0, 'smooth'),
        kf(1.75, 0, 'linear'),
      ]),
      track('ParamBrowRAngle', [
        kf(0.0, 0),
        kf(0.25, -0.32, 'easeOut'),
        kf(1.04, -0.22, 'smooth'),
        kf(1.48, 0, 'smooth'),
        kf(1.75, 0, 'linear'),
      ]),
      // Subtle frown + pout
      track('ParamMouthForm', [
        kf(0.0, 0.25),
        kf(0.22, -0.36, 'easeOut'),
        kf(1.02, -0.26, 'smooth'),
        kf(1.50, 0.25, 'smooth'),
        kf(1.75, 0.25, 'linear'),
      ]),
      track('ParamMouthPucker', [
        kf(0.0, 0),
        kf(0.26, 0.42, 'easeOut'),
        kf(1.04, 0.30, 'smooth'),
        kf(1.48, 0, 'smooth'),
        kf(1.75, 0, 'linear'),
      ]),
      track('ParamMouthX', [
        kf(0.0, 0),
        kf(0.40, -0.22, 'easeOut'),
        kf(0.70, 0.14, 'easeInOut'),
        kf(1.02, -0.12, 'smooth'),
        kf(1.44, 0, 'smooth'),
        kf(1.75, 0, 'linear'),
      ]),
      // Counter-body sway lagged +100ms
      track('ParamBodyAngleX', [
        kf(0.0, 0),
        kf(0.47, 3.4, 'easeInOut'),
        kf(0.74, -2.8, 'easeInOut'),
        kf(1.01, 1.5, 'smooth'),
        kf(1.44, 0, 'smooth'),
        kf(1.75, 0, 'linear'),
      ]),
      track('ParamBodyAngleZ', [
        kf(0.0, 0),
        kf(0.49, -2.6, 'easeInOut'),
        kf(0.76, 2.1, 'easeInOut'),
        kf(1.03, -1.1, 'smooth'),
        kf(1.46, 0, 'smooth'),
        kf(1.75, 0, 'linear'),
      ]),
      track('ParamBodyOffsetY', [
        kf(0.0, 0),
        kf(0.13, 0.06, 'easeOut'),
        kf(0.46, -0.07, 'easeInOut'),
        kf(0.96, -0.04, 'smooth'),
        kf(1.42, 0, 'smooth'),
        kf(1.75, 0, 'linear'),
      ]),
      // Staggered subtle arm defensive shift
      track('ParamArmL', [
        kf(0.0, 0),
        kf(0.50, -0.11, 'easeInOut'),
        kf(1.06, -0.06, 'smooth'),
        kf(1.46, 0, 'smooth'),
        kf(1.75, 0, 'linear'),
      ]),
      track('ParamArmR', [
        kf(0.0, 0),
        kf(0.56, -0.07, 'easeInOut'),
        kf(1.12, -0.04, 'smooth'),
        kf(1.50, 0, 'smooth'),
        kf(1.75, 0, 'linear'),
      ]),
      track('ParamBreath', [
        kf(0.0, 0.5),
        kf(0.14, 0.76, 'easeOut'),
        kf(0.88, 0.36, 'smooth'),
        kf(1.46, 0.5, 'smooth'),
        kf(1.75, 0.5, 'linear'),
      ]),
    ],
  },

  // 3. WAVE — Greeting (~2.45s)
  {
    id: 'wave',
    name: 'Wave',
    nameZh: '挥手打招呼',
    description: '轻沉蓄力左倾 → 右臂抬起配前臂滞后三拍自然衰减挥手 → 左臂不对称平衡 + 暖心笑眼',
    duration: 2.45,
    fadeIn: 0.18,
    fadeOut: 0.32,
    tracks: [
      // Weight-driven torso lean left + playful bob
      track('ParamBodyOffsetY', [
        kf(0.0, 0),
        kf(0.19, -0.14, 'easeInOut'),
        kf(0.48, 0.14, 'backOut'),
        kf(0.86, 0.06, 'easeInOut'),
        kf(1.16, 0.13, 'easeInOut'),
        kf(1.46, 0.05, 'easeInOut'),
        kf(1.74, 0.10, 'smooth'),
        kf(2.14, -0.03, 'smooth'),
        kf(2.30, 0, 'smooth'),
        kf(2.45, 0, 'linear'),
      ]),
      track('ParamBodyAngleY', [
        kf(0.0, 0),
        kf(0.19, -2.2, 'easeInOut'),
        kf(0.50, 2.8, 'easeOut'),
        kf(1.66, 2.0, 'smooth'),
        kf(2.16, 0, 'smooth'),
        kf(2.45, 0, 'linear'),
      ]),
      track('ParamBodyAngleZ', [
        kf(0.0, 0),
        kf(0.18, 2.0, 'easeIn'),
        kf(0.48, -6.2, 'cubicOut'),
        kf(0.82, -7.2, 'easeInOut'),
        kf(1.12, -5.6, 'easeInOut'),
        kf(1.42, -6.6, 'easeInOut'),
        kf(1.70, -5.2, 'smooth'),
        kf(2.14, 0.8, 'smooth'),
        kf(2.30, 0, 'smooth'),
        kf(2.45, 0, 'linear'),
      ]),
      track('ParamBodyAngleX', [
        kf(0.0, 0),
        kf(0.52, -3.5, 'easeInOut'),
        kf(1.68, -2.8, 'smooth'),
        kf(2.16, 0, 'smooth'),
        kf(2.45, 0, 'linear'),
      ]),
      // Contrapposto happy head tilt right (+80ms behind torso) with loose wave sync
      track('ParamAngleZ', [
        kf(0.0, 0),
        kf(0.24, -2.0, 'easeIn'),
        kf(0.56, 8.6, 'backOut'),
        kf(0.88, 10.2, 'easeInOut'),
        kf(1.16, 7.2, 'easeInOut'),
        kf(1.46, 9.2, 'easeInOut'),
        kf(1.74, 6.8, 'smooth'),
        kf(2.18, -1.0, 'smooth'),
        kf(2.34, 0, 'smooth'),
        kf(2.45, 0, 'linear'),
      ]),
      track('ParamAngleX', [
        kf(0.0, 0),
        kf(0.54, -6.4, 'easeInOut'),
        kf(1.18, -5.2, 'smooth'),
        kf(1.72, -6.0, 'smooth'),
        kf(2.18, 0, 'smooth'),
        kf(2.45, 0, 'linear'),
      ]),
      track('ParamAngleY', [
        kf(0.0, 0),
        kf(0.22, -2.5, 'easeIn'),
        kf(0.54, 4.2, 'easeOut'),
        kf(1.14, 3.0, 'smooth'),
        kf(1.68, 3.6, 'smooth'),
        kf(2.16, 0, 'smooth'),
        kf(2.45, 0, 'linear'),
      ]),
      // Right arm lift + 3 organic asymmetric wave beats (decreasing on beat 3) + slower cushioned lower
      track('ParamArmR', [
        kf(0.0, 0),
        kf(0.16, -0.09, 'easeIn'),
        kf(0.50, 0.92, 'backOut'),
        kf(0.78, 0.58, 'easeInOut'),
        kf(1.04, 0.94, 'easeInOut'),
        kf(1.30, 0.62, 'easeInOut'),
        kf(1.54, 0.87, 'easeInOut'),
        kf(1.76, 0.66, 'smooth'),
        kf(2.16, -0.06, 'smooth'),
        kf(2.32, 0, 'smooth'),
        kf(2.45, 0, 'linear'),
      ]),
      // Right forearm lags ~0.10s behind upper arm for authentic wave whip
      track('ParamArmRBend', [
        kf(0.0, 0),
        kf(0.26, -0.14, 'easeIn'),
        kf(0.60, 0.84, 'cubicOut'),
        kf(0.88, 0.22, 'easeInOut'),
        kf(1.14, 0.88, 'easeInOut'),
        kf(1.40, 0.28, 'easeInOut'),
        kf(1.64, 0.74, 'easeInOut'),
        kf(1.86, 0.36, 'smooth'),
        kf(2.24, -0.05, 'smooth'),
        kf(2.38, 0, 'smooth'),
        kf(2.45, 0, 'linear'),
      ]),
      // Left arm gentle asymmetric counterbalance (~20% amplitude, staggered +80ms, zero twinning)
      track('ParamArmL', [
        kf(0.0, 0),
        kf(0.26, -0.04, 'easeIn'),
        kf(0.58, 0.19, 'easeOut'),
        kf(1.18, 0.14, 'smooth'),
        kf(1.74, 0.18, 'smooth'),
        kf(2.20, 0, 'smooth'),
        kf(2.45, 0, 'linear'),
      ]),
      track('ParamArmLBend', [
        kf(0.0, 0),
        kf(0.68, 0.16, 'easeOut'),
        kf(1.78, 0.12, 'smooth'),
        kf(2.26, 0, 'smooth'),
        kf(2.45, 0, 'linear'),
      ]),
      // Warm gaze lock countering head turn
      track('ParamEyeBallX', [
        kf(0.0, 0),
        kf(0.42, 0.24, 'easeOut'),
        kf(1.74, 0.20, 'smooth'),
        kf(2.18, 0, 'smooth'),
        kf(2.45, 0, 'linear'),
      ]),
      track('ParamEyeBallY', [
        kf(0.0, 0),
        kf(0.46, -0.06, 'easeOut'),
        kf(1.74, -0.04, 'smooth'),
        kf(2.18, 0, 'smooth'),
        kf(2.45, 0, 'linear'),
      ]),
      // Bright happy eye-smile + asymmetric blink during arm lowering
      track('ParamEyeLOpen', [
        kf(0.0, 1.0),
        kf(0.44, 0.90, 'easeOut'),
        kf(1.72, 0.92, 'linear'),
        kf(1.77, 0.0, 'linear'),
        kf(1.80, 0.0, 'linear'),
        kf(1.90, 1.0, 'easeOut'),
        kf(2.45, 1.0, 'linear'),
      ]),
      track('ParamEyeROpen', [
        kf(0.0, 1.0),
        kf(0.46, 0.91, 'easeOut'),
        kf(1.73, 0.92, 'linear'),
        kf(1.78, 0.01, 'linear'),
        kf(1.81, 0.01, 'linear'),
        kf(1.91, 1.0, 'easeOut'),
        kf(2.45, 1.0, 'linear'),
      ]),
      track('ParamEyeLSmile', [
        kf(0.0, 0),
        kf(0.32, 0.80, 'cubicOut'),
        kf(1.66, 0.72, 'smooth'),
        kf(2.26, 0, 'smooth'),
        kf(2.45, 0, 'linear'),
      ]),
      track('ParamEyeRSmile', [
        kf(0.0, 0),
        kf(0.35, 0.75, 'cubicOut'),
        kf(1.68, 0.68, 'smooth'),
        kf(2.28, 0, 'smooth'),
        kf(2.45, 0, 'linear'),
      ]),
      track('ParamEyeStarry', [
        kf(0.0, 0),
        kf(0.44, 0.34, 'easeOut'),
        kf(1.64, 0.26, 'smooth'),
        kf(2.20, 0, 'smooth'),
        kf(2.45, 0, 'linear'),
      ]),
      track('ParamBrowLY', [
        kf(0.0, 0),
        kf(0.34, 0.36, 'easeOut'),
        kf(1.66, 0.28, 'smooth'),
        kf(2.20, 0, 'smooth'),
        kf(2.45, 0, 'linear'),
      ]),
      track('ParamBrowRY', [
        kf(0.0, 0),
        kf(0.37, 0.29, 'easeOut'),
        kf(1.69, 0.22, 'smooth'),
        kf(2.22, 0, 'smooth'),
        kf(2.45, 0, 'linear'),
      ]),
      // Bright greeting smile
      track('ParamMouthForm', [
        kf(0.0, 0.25),
        kf(0.28, 0.92, 'cubicOut'),
        kf(1.76, 0.82, 'smooth'),
        kf(2.32, 0.25, 'smooth'),
        kf(2.45, 0.25, 'linear'),
      ]),
      track('ParamMouthOpenY', [
        kf(0.0, 0),
        kf(0.36, 0.44, 'cubicOut'),
        kf(0.92, 0.34, 'smooth'),
        kf(1.56, 0.22, 'smooth'),
        kf(2.08, 0, 'smooth'),
        kf(2.45, 0, 'linear'),
      ]),
      track('ParamCheek', [
        kf(0.0, 0.22),
        kf(0.42, 0.64, 'easeOut'),
        kf(1.76, 0.56, 'smooth'),
        kf(2.34, 0.22, 'smooth'),
        kf(2.45, 0.22, 'linear'),
      ]),
      track('ParamBreath', [
        kf(0.0, 0.5),
        kf(0.20, 0.82, 'easeOut'),
        kf(0.94, 0.44, 'smooth'),
        kf(1.66, 0.64, 'smooth'),
        kf(2.26, 0.5, 'smooth'),
        kf(2.45, 0.5, 'linear'),
      ]),
    ],
  },

  // 4. BOW — Polite / Grateful (~2.35s)
  {
    id: 'bow',
    name: 'Polite Bow',
    nameZh: '礼貌鞠躬',
    description: '挺身吸气起势 → 身体先弯腰头部顺势深低 + 闭眼微笑 → 礼貌微停顿 → 身体先起身再抬头睁眼致意',
    duration: 2.35,
    fadeIn: 0.18,
    fadeOut: 0.30,
    tracks: [
      // Spinal S-curve: torso leads both descent AND uncurl (recovery ~1.25x slower than descent)
      track('ParamBodyAngleY', [
        kf(0.0, 0),
        kf(0.22, 2.2, 'easeOut'),
        kf(0.78, -8.5, 'easeInOut'),
        kf(1.16, -9.2, 'smooth'), // Living hold cushion, never dead freeze
        kf(1.86, 1.4, 'smooth'),
        kf(2.08, 0, 'smooth'),
        kf(2.35, 0, 'linear'),
      ]),
      track('ParamBodyOffsetY', [
        kf(0.0, 0),
        kf(0.22, 0.10, 'easeOut'),
        kf(0.80, -0.44, 'easeInOut'),
        kf(1.18, -0.47, 'smooth'),
        kf(1.88, 0.05, 'smooth'),
        kf(2.10, 0, 'smooth'),
        kf(2.35, 0, 'linear'),
      ]),
      track('ParamBodyAngleZ', [
        kf(0.0, 0),
        kf(0.82, -1.5, 'easeInOut'),
        kf(1.20, -1.8, 'smooth'),
        kf(1.94, 0, 'smooth'),
        kf(2.35, 0, 'linear'),
      ]),
      // Head lags +100ms going down AND +110ms rising up
      track('ParamAngleY', [
        kf(0.0, 0),
        kf(0.25, 5.2, 'easeOut'),
        kf(0.89, -23.0, 'easeInOut'),
        kf(1.24, -24.5, 'smooth'),
        kf(1.97, 3.2, 'smooth'),
        kf(2.18, 0, 'smooth'),
        kf(2.35, 0, 'linear'),
      ]),
      track('ParamAngleZ', [
        kf(0.0, 0),
        kf(0.94, 2.8, 'easeInOut'),
        kf(1.28, 3.2, 'smooth'),
        kf(2.02, 0, 'smooth'),
        kf(2.35, 0, 'linear'),
      ]),
      track('ParamAngleX', [
        kf(0.0, 0),
        kf(0.92, -1.6, 'easeInOut'),
        kf(1.98, 0, 'smooth'),
        kf(2.35, 0, 'linear'),
      ]),
      // Arms tuck slightly inward asymmetrically (staggered 55ms)
      track('ParamArmL', [
        kf(0.0, 0),
        kf(0.24, 0.05, 'easeOut'),
        kf(0.82, -0.18, 'easeInOut'),
        kf(1.20, -0.20, 'smooth'),
        kf(1.92, 0, 'smooth'),
        kf(2.35, 0, 'linear'),
      ]),
      track('ParamArmR', [
        kf(0.0, 0),
        kf(0.28, 0.04, 'easeOut'),
        kf(0.88, -0.22, 'easeInOut'),
        kf(1.25, -0.24, 'smooth'),
        kf(1.98, 0, 'smooth'),
        kf(2.35, 0, 'linear'),
      ]),
      track('ParamArmLBend', [
        kf(0.0, 0),
        kf(0.90, -0.22, 'easeInOut'),
        kf(1.28, -0.24, 'smooth'),
        kf(2.00, 0, 'smooth'),
        kf(2.35, 0, 'linear'),
      ]),
      track('ParamArmRBend', [
        kf(0.0, 0),
        kf(0.96, -0.25, 'easeInOut'),
        kf(1.33, -0.28, 'smooth'),
        kf(2.05, 0, 'smooth'),
        kf(2.35, 0, 'linear'),
      ]),
      // Eyes close serenely halfway down, reopen gently as head crosses horizontal + warm blink
      track('ParamEyeLOpen', [
        kf(0.0, 1.0),
        kf(0.38, 0.96, 'easeIn'),
        kf(0.66, 0.0, 'easeInOut'),
        kf(1.48, 0.0, 'linear'),
        kf(1.78, 0.96, 'easeOut'),
        kf(1.98, 0.96, 'linear'),
        kf(2.03, 0.01, 'linear'),
        kf(2.06, 0.01, 'linear'),
        kf(2.16, 1.0, 'easeOut'),
        kf(2.35, 1.0, 'linear'),
      ]),
      track('ParamEyeROpen', [
        kf(0.0, 1.0),
        kf(0.39, 0.96, 'easeIn'),
        kf(0.68, 0.0, 'easeInOut'),
        kf(1.50, 0.0, 'linear'),
        kf(1.80, 0.97, 'easeOut'),
        kf(1.99, 0.97, 'linear'),
        kf(2.04, 0.02, 'linear'),
        kf(2.07, 0.02, 'linear'),
        kf(2.17, 1.0, 'easeOut'),
        kf(2.35, 1.0, 'linear'),
      ]),
      track('ParamEyeLSmile', [
        kf(0.0, 0),
        kf(0.64, 0.74, 'easeInOut'),
        kf(1.56, 0.68, 'smooth'),
        kf(2.18, 0.12, 'smooth'),
        kf(2.32, 0, 'smooth'),
        kf(2.35, 0, 'linear'),
      ]),
      track('ParamEyeRSmile', [
        kf(0.0, 0),
        kf(0.67, 0.70, 'easeInOut'),
        kf(1.58, 0.64, 'smooth'),
        kf(2.20, 0.10, 'smooth'),
        kf(2.33, 0, 'smooth'),
        kf(2.35, 0, 'linear'),
      ]),
      track('ParamEyeBallY', [
        kf(0.0, 0),
        kf(0.24, 0.08, 'easeOut'),
        kf(0.68, -0.22, 'easeInOut'),
        kf(1.58, -0.14, 'smooth'),
        kf(1.94, 0.04, 'easeOut'),
        kf(2.18, 0, 'smooth'),
        kf(2.35, 0, 'linear'),
      ]),
      track('ParamBrowLY', [
        kf(0.0, 0),
        kf(0.24, 0.16, 'easeOut'),
        kf(0.86, 0.24, 'smooth'),
        kf(1.96, 0.28, 'easeOut'),
        kf(2.26, 0, 'smooth'),
        kf(2.35, 0, 'linear'),
      ]),
      track('ParamBrowRY', [
        kf(0.0, 0),
        kf(0.27, 0.14, 'easeOut'),
        kf(0.89, 0.20, 'smooth'),
        kf(1.99, 0.24, 'easeOut'),
        kf(2.28, 0, 'smooth'),
        kf(2.35, 0, 'linear'),
      ]),
      // Warm courteous smile deepening on recovery
      track('ParamMouthForm', [
        kf(0.0, 0.25),
        kf(0.32, 0.66, 'easeOut'),
        kf(1.30, 0.62, 'smooth'),
        kf(1.88, 0.84, 'cubicOut'),
        kf(2.28, 0.25, 'smooth'),
        kf(2.35, 0.25, 'linear'),
      ]),
      track('ParamMouthOpenY', [
        kf(0.0, 0),
        kf(1.62, 0, 'linear'),
        kf(1.88, 0.18, 'easeOut'),
        kf(2.22, 0, 'smooth'),
        kf(2.35, 0, 'linear'),
      ]),
      track('ParamCheek', [
        kf(0.0, 0.22),
        kf(0.76, 0.42, 'easeOut'),
        kf(1.92, 0.50, 'smooth'),
        kf(2.30, 0.22, 'smooth'),
        kf(2.35, 0.22, 'linear'),
      ]),
      track('ParamBreath', [
        kf(0.0, 0.5),
        kf(0.22, 0.88, 'easeOut'),
        kf(1.02, 0.28, 'smooth'),
        kf(1.84, 0.66, 'smooth'),
        kf(2.22, 0.5, 'smooth'),
        kf(2.35, 0.5, 'linear'),
      ]),
    ],
  },

  // 5. JUMP — Joyful Double Hop (~1.85s)
  {
    id: 'jump',
    name: 'Joyful Jump',
    nameZh: '开心蹦跳',
    description: '深蹲蓄力 → 爆发高跳配不对称张臂与滞后前臂甩动 + 星星眼大笑 → 缓冲落地再轻跳一次 → 弹性回弹',
    duration: 1.85,
    fadeIn: 0.12,
    fadeOut: 0.28,
    tracks: [
      // Bouncing-ball spacing: deep crouch -> explosive main hop + apex float -> squash -> smaller hop #2 -> elastic settle
      track('ParamBodyOffsetY', [
        kf(0.0, 0),
        kf(0.24, -0.38, 'easeInOut'),
        kf(0.42, 0.92, 'cubicOut'),
        kf(0.55, 0.86, 'easeIn'),
        kf(0.77, -0.24, 'cubicIn'),
        kf(0.84, -0.26, 'easeOut'),
        kf(1.06, 0.52, 'cubicOut'),
        kf(1.16, 0.48, 'easeIn'),
        kf(1.36, -0.11, 'cubicIn'),
        kf(1.48, 0.04, 'easeOut'),
        kf(1.62, 0, 'smooth'),
        kf(1.85, 0, 'linear'),
      ]),
      track('ParamBodyAngleY', [
        kf(0.0, 0),
        kf(0.23, -5.2, 'easeInOut'),
        kf(0.41, 7.2, 'cubicOut'),
        kf(0.78, -4.4, 'easeInOut'),
        kf(1.05, 4.4, 'cubicOut'),
        kf(1.37, -1.8, 'easeInOut'),
        kf(1.58, 0, 'smooth'),
        kf(1.85, 0, 'linear'),
      ]),
      // Alternating playful tilt across Hop 1 vs Hop 2
      track('ParamBodyAngleZ', [
        kf(0.0, 0),
        kf(0.23, -2.8, 'easeInOut'),
        kf(0.46, 4.4, 'cubicOut'),
        kf(0.79, -2.2, 'easeInOut'),
        kf(1.08, -3.8, 'cubicOut'),
        kf(1.40, 1.0, 'smooth'),
        kf(1.62, 0, 'smooth'),
        kf(1.85, 0, 'linear'),
      ]),
      // Head peaks +70ms after body (apex overlap) and whips down on landing
      track('ParamAngleY', [
        kf(0.0, 0),
        kf(0.27, -9.5, 'easeInOut'),
        kf(0.50, 11.4, 'cubicOut'),
        kf(0.84, -8.8, 'cubicOut'),
        kf(1.13, 7.2, 'cubicOut'),
        kf(1.42, -3.2, 'easeInOut'),
        kf(1.64, 0, 'smooth'),
        kf(1.85, 0, 'linear'),
      ]),
      track('ParamAngleZ', [
        kf(0.0, 0),
        kf(0.28, 3.6, 'easeInOut'),
        kf(0.54, -7.2, 'backOut'),
        kf(0.85, 3.4, 'easeInOut'),
        kf(1.16, 6.2, 'backOut'),
        kf(1.45, -1.6, 'smooth'),
        kf(1.66, 0, 'smooth'),
        kf(1.85, 0, 'linear'),
      ]),
      track('ParamAngleX', [
        kf(0.0, 0),
        kf(0.52, -4.5, 'easeOut'),
        kf(1.14, 4.2, 'easeInOut'),
        kf(1.62, 0, 'smooth'),
        kf(1.85, 0, 'linear'),
      ]),
      // Asymmetric arm flare (R leads +50ms earlier and higher than L; flips emphasis on hop #2)
      track('ParamArmR', [
        kf(0.0, 0),
        kf(0.23, -0.32, 'easeInOut'),
        kf(0.48, 0.86, 'backOut'),
        kf(0.84, 0.16, 'easeInOut'),
        kf(1.15, 0.48, 'cubicOut'),
        kf(1.46, -0.06, 'smooth'),
        kf(1.66, 0, 'smooth'),
        kf(1.85, 0, 'linear'),
      ]),
      track('ParamArmL', [
        kf(0.0, 0),
        kf(0.27, -0.25, 'easeInOut'),
        kf(0.53, 0.78, 'backOut'),
        kf(0.89, 0.12, 'easeInOut'),
        kf(1.11, 0.56, 'cubicOut'),
        kf(1.42, -0.04, 'smooth'),
        kf(1.64, 0, 'smooth'),
        kf(1.85, 0, 'linear'),
      ]),
      // Forearms lag +90ms behind upper-arm swings
      track('ParamArmRBend', [
        kf(0.0, 0),
        kf(0.32, -0.24, 'easeIn'),
        kf(0.57, 0.74, 'cubicOut'),
        kf(0.92, 0.08, 'easeInOut'),
        kf(1.24, 0.44, 'cubicOut'),
        kf(1.54, 0, 'smooth'),
        kf(1.85, 0, 'linear'),
      ]),
      track('ParamArmLBend', [
        kf(0.0, 0),
        kf(0.36, -0.20, 'easeIn'),
        kf(0.62, 0.66, 'cubicOut'),
        kf(0.97, 0.06, 'easeInOut'),
        kf(1.20, 0.50, 'cubicOut'),
        kf(1.52, 0, 'smooth'),
        kf(1.85, 0, 'linear'),
      ]),
      // Joyful squint in crouch -> wide starry eyes in air -> impact blink on landing #1
      track('ParamEyeLOpen', [
        kf(0.0, 1.0),
        kf(0.22, 0.74, 'easeInOut'),
        kf(0.44, 1.12, 'cubicOut'),
        kf(0.73, 1.05, 'linear'),
        kf(0.78, 0.0, 'linear'),
        kf(0.81, 0.0, 'linear'),
        kf(0.90, 1.06, 'easeOut'),
        kf(1.56, 1.0, 'smooth'),
        kf(1.85, 1.0, 'linear'),
      ]),
      track('ParamEyeROpen', [
        kf(0.0, 1.0),
        kf(0.23, 0.76, 'easeInOut'),
        kf(0.45, 1.12, 'cubicOut'),
        kf(0.74, 1.05, 'linear'),
        kf(0.79, 0.01, 'linear'),
        kf(0.82, 0.01, 'linear'),
        kf(0.91, 1.06, 'easeOut'),
        kf(1.57, 1.0, 'smooth'),
        kf(1.85, 1.0, 'linear'),
      ]),
      track('ParamEyeLSmile', [
        kf(0.0, 0),
        kf(0.24, 0.48, 'easeOut'),
        kf(0.48, 0.84, 'cubicOut'),
        kf(1.16, 0.74, 'smooth'),
        kf(1.68, 0, 'smooth'),
        kf(1.85, 0, 'linear'),
      ]),
      track('ParamEyeRSmile', [
        kf(0.0, 0),
        kf(0.26, 0.45, 'easeOut'),
        kf(0.50, 0.80, 'cubicOut'),
        kf(1.18, 0.70, 'smooth'),
        kf(1.70, 0, 'smooth'),
        kf(1.85, 0, 'linear'),
      ]),
      track('ParamEyeStarry', [
        kf(0.0, 0),
        kf(0.34, 0.92, 'cubicOut'),
        kf(1.22, 0.78, 'smooth'),
        kf(1.68, 0, 'smooth'),
        kf(1.85, 0, 'linear'),
      ]),
      track('ParamBrowLY', [
        kf(0.0, 0),
        kf(0.22, -0.10, 'easeIn'),
        kf(0.44, 0.62, 'cubicOut'),
        kf(1.14, 0.44, 'smooth'),
        kf(1.64, 0, 'smooth'),
        kf(1.85, 0, 'linear'),
      ]),
      track('ParamBrowRY', [
        kf(0.0, 0),
        kf(0.24, -0.08, 'easeIn'),
        kf(0.47, 0.56, 'cubicOut'),
        kf(1.17, 0.39, 'smooth'),
        kf(1.66, 0, 'smooth'),
        kf(1.85, 0, 'linear'),
      ]),
      // Wide joyful laugh
      track('ParamMouthOpenY', [
        kf(0.0, 0),
        kf(0.22, 0.16, 'easeOut'),
        kf(0.44, 0.86, 'cubicOut'),
        kf(0.84, 0.54, 'easeInOut'),
        kf(1.10, 0.68, 'cubicOut'),
        kf(1.56, 0, 'smooth'),
        kf(1.85, 0, 'linear'),
      ]),
      track('ParamMouthForm', [
        kf(0.0, 0.25),
        kf(0.36, 0.96, 'cubicOut'),
        kf(1.26, 0.86, 'smooth'),
        kf(1.72, 0.25, 'smooth'),
        kf(1.85, 0.25, 'linear'),
      ]),
      track('ParamCheek', [
        kf(0.0, 0.22),
        kf(0.46, 0.78, 'easeOut'),
        kf(1.30, 0.64, 'smooth'),
        kf(1.76, 0.22, 'smooth'),
        kf(1.85, 0.22, 'linear'),
      ]),
      track('ParamBreath', [
        kf(0.0, 0.5),
        kf(0.24, 0.90, 'easeOut'),
        kf(0.78, 0.34, 'smooth'),
        kf(1.12, 0.72, 'easeOut'),
        kf(1.62, 0.5, 'smooth'),
        kf(1.85, 0.5, 'linear'),
      ]),
    ],
  },

  // 6. SHY — Bashful / Flustered (~2.55s)
  {
    id: 'shy',
    name: 'Shy Pout',
    nameZh: '害羞躲闪',
    description: '惊慌微眨缩身 → 视线先回避再偷瞄回来 + 侧头歪颈 → 满脸泛红鼓腮嘟嘴 + 紧张颤眨 → 羞怯回正',
    duration: 2.55,
    fadeIn: 0.16,
    fadeOut: 0.34,
    tracks: [
      // Gaze leads aversion, then peeks coyly back at viewer, with mid-hold shy dart & second peek!
      track('ParamEyeBallX', [
        kf(0.0, 0),
        kf(0.15, -0.58, 'cubicOut'),
        kf(0.34, -0.46, 'smooth'),
        kf(0.78, 0.72, 'easeInOut'),
        kf(1.18, 0.70, 'smooth'),
        kf(1.34, 0.10, 'cubicOut'),
        kf(1.56, 0.68, 'easeInOut'),
        kf(1.94, 0.54, 'smooth'),
        kf(2.26, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamEyeBallY', [
        kf(0.0, 0),
        kf(0.16, -0.34, 'cubicOut'),
        kf(0.78, 0.15, 'easeInOut'),
        kf(1.34, -0.30, 'cubicOut'),
        kf(1.58, 0.14, 'easeInOut'),
        kf(2.24, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      // Head turns & tilts away (+110ms behind initial eye dart) with living micro-sway
      track('ParamAngleX', [
        kf(0.0, 0),
        kf(0.14, 2.0, 'easeOut'),
        kf(0.72, -17.5, 'easeInOut'),
        kf(1.24, -18.4, 'smooth'),
        kf(1.66, -16.6, 'smooth'),
        kf(1.92, -17.2, 'smooth'),
        kf(2.34, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamAngleY', [
        kf(0.0, 0),
        kf(0.18, -2.5, 'easeIn'),
        kf(0.68, -9.4, 'easeInOut'),
        kf(1.30, -10.4, 'smooth'),
        kf(1.88, -8.8, 'smooth'),
        kf(2.32, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      // Coy head tilt opposite to body curl (lagged +70ms)
      track('ParamAngleZ', [
        kf(0.0, 0),
        kf(0.79, 12.4, 'easeInOut'),
        kf(1.28, 10.9, 'smooth'),
        kf(1.68, 13.0, 'smooth'),
        kf(1.96, 11.8, 'smooth'),
        kf(2.38, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      // Startled micro-blink + mid-hold rapid shy flutter-blink
      track('ParamEyeLOpen', [
        kf(0.0, 1.0),
        kf(0.05, 1.0, 'linear'),
        kf(0.10, 0.0, 'linear'),
        kf(0.13, 0.0, 'linear'),
        kf(0.22, 0.88, 'easeOut'),
        kf(1.22, 0.86, 'linear'),
        kf(1.27, 0.01, 'linear'),
        kf(1.30, 0.01, 'linear'),
        kf(1.38, 0.84, 'easeOut'),
        kf(1.44, 0.84, 'linear'),
        kf(1.49, 0.01, 'linear'),
        kf(1.52, 0.01, 'linear'),
        kf(1.61, 0.90, 'easeOut'),
        kf(2.34, 1.0, 'smooth'),
        kf(2.55, 1.0, 'linear'),
      ]),
      track('ParamEyeROpen', [
        kf(0.0, 1.0),
        kf(0.06, 1.0, 'linear'),
        kf(0.11, 0.01, 'linear'),
        kf(0.14, 0.01, 'linear'),
        kf(0.23, 0.90, 'easeOut'),
        kf(1.23, 0.88, 'linear'),
        kf(1.28, 0.02, 'linear'),
        kf(1.31, 0.02, 'linear'),
        kf(1.39, 0.86, 'easeOut'),
        kf(1.45, 0.86, 'linear'),
        kf(1.50, 0.02, 'linear'),
        kf(1.53, 0.02, 'linear'),
        kf(1.62, 0.91, 'easeOut'),
        kf(2.35, 1.0, 'smooth'),
        kf(2.55, 1.0, 'linear'),
      ]),
      track('ParamEyeLSmile', [
        kf(0.0, 0),
        kf(0.70, 0.28, 'easeOut'),
        kf(1.86, 0.24, 'smooth'),
        kf(2.36, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamEyeRSmile', [
        kf(0.0, 0),
        kf(0.73, 0.24, 'easeOut'),
        kf(1.88, 0.22, 'smooth'),
        kf(2.38, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      // Shy inner-lifted brows (staggered 35ms)
      track('ParamBrowLAngle', [
        kf(0.0, 0),
        kf(0.46, 0.54, 'easeOut'),
        kf(1.92, 0.48, 'smooth'),
        kf(2.38, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamBrowRAngle', [
        kf(0.0, 0),
        kf(0.50, 0.46, 'easeOut'),
        kf(1.95, 0.42, 'smooth'),
        kf(2.40, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamBrowLY', [
        kf(0.0, 0),
        kf(0.48, 0.24, 'easeOut'),
        kf(1.90, 0.20, 'smooth'),
        kf(2.36, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamBrowRY', [
        kf(0.0, 0),
        kf(0.52, 0.18, 'easeOut'),
        kf(1.93, 0.15, 'smooth'),
        kf(2.38, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      // Full blush (lingers slightly longer than head recovery) + cute cheek puff + pout
      track('ParamCheek', [
        kf(0.0, 0.22),
        kf(0.58, 1.0, 'easeOut'),
        kf(1.96, 0.96, 'smooth'),
        kf(2.32, 0.56, 'smooth'),
        kf(2.52, 0.22, 'smooth'),
        kf(2.55, 0.22, 'linear'),
      ]),
      track('ParamCheekPuff', [
        kf(0.0, 0),
        kf(0.64, 0.72, 'backOut'),
        kf(1.86, 0.68, 'smooth'),
        kf(2.30, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamMouthPucker', [
        kf(0.0, 0),
        kf(0.60, 0.85, 'cubicOut'),
        kf(1.88, 0.80, 'smooth'),
        kf(2.30, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamMouthForm', [
        kf(0.0, 0.25),
        kf(0.58, -0.38, 'easeOut'),
        kf(1.88, -0.32, 'smooth'),
        kf(2.34, 0.25, 'smooth'),
        kf(2.55, 0.25, 'linear'),
      ]),
      track('ParamMouthX', [
        kf(0.0, 0),
        kf(0.66, -0.24, 'easeOut'),
        kf(1.88, -0.18, 'smooth'),
        kf(2.32, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      // Slight shrink & nervous shoulder sway
      track('ParamBodyOffsetY', [
        kf(0.0, 0),
        kf(0.24, -0.14, 'cubicOut'),
        kf(0.84, -0.18, 'smooth'),
        kf(1.42, -0.13, 'smooth'),
        kf(1.88, -0.16, 'smooth'),
        kf(2.34, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamBodyAngleX', [
        kf(0.0, 0),
        kf(0.80, -5.4, 'easeInOut'),
        kf(1.88, -4.6, 'smooth'),
        kf(2.36, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamBodyAngleY', [
        kf(0.0, 0),
        kf(0.76, -3.0, 'easeInOut'),
        kf(1.86, -2.4, 'smooth'),
        kf(2.34, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamBodyAngleZ', [
        kf(0.0, 0),
        kf(0.82, -4.4, 'easeInOut'),
        kf(1.26, -2.6, 'smooth'),
        kf(1.66, -4.8, 'smooth'),
        kf(1.96, -3.4, 'smooth'),
        kf(2.38, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      // Asymmetric fidget arm tuck (staggered 85ms)
      track('ParamArmL', [
        kf(0.0, 0),
        kf(0.76, -0.24, 'easeInOut'),
        kf(1.36, -0.18, 'smooth'),
        kf(1.88, -0.22, 'smooth'),
        kf(2.36, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamArmR', [
        kf(0.0, 0),
        kf(0.85, -0.14, 'easeInOut'),
        kf(1.45, -0.19, 'smooth'),
        kf(1.94, -0.15, 'smooth'),
        kf(2.40, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamArmLBend', [
        kf(0.0, 0),
        kf(0.85, -0.40, 'easeInOut'),
        kf(1.92, -0.34, 'smooth'),
        kf(2.40, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamArmRBend', [
        kf(0.0, 0),
        kf(0.94, -0.28, 'easeInOut'),
        kf(1.98, -0.24, 'smooth'),
        kf(2.44, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamBreath', [
        kf(0.0, 0.5),
        kf(0.20, 0.84, 'cubicOut'),
        kf(1.10, 0.42, 'smooth'),
        kf(1.76, 0.62, 'smooth'),
        kf(2.36, 0.5, 'smooth'),
        kf(2.55, 0.5, 'linear'),
      ]),
    ],
  },

  // 7. SHOCK — Startle / Recoil (~1.80s)
  {
    id: 'shock',
    name: 'Shock Recoil',
    nameZh: '震惊后仰',
    description: '超短瞬发后仰弹跳 + 双臂惊张 + 瞪大星眼 O 型惊呼 → 微颤僵直定格 → 双眨回神长呼气放松',
    duration: 1.80,
    fadeIn: 0.06,
    fadeOut: 0.30,
    tracks: [
      // Explosive 2-frame snap recoil + dip settle + exhale recovery
      track('ParamBodyOffsetY', [
        kf(0.0, 0),
        kf(0.05, -0.08, 'linear'),
        kf(0.16, 0.46, 'cubicOut'),
        kf(0.34, -0.22, 'cubicIn'),
        kf(0.48, -0.10, 'easeOut'),
        kf(1.02, -0.12, 'smooth'),
        kf(1.42, -0.07, 'smooth'),
        kf(1.66, 0, 'smooth'),
        kf(1.80, 0, 'linear'),
      ]),
      track('ParamBodyAngleY', [
        kf(0.0, 0),
        kf(0.05, -1.2, 'linear'),
        kf(0.19, 7.6, 'cubicOut'),
        kf(0.36, 6.2, 'easeOut'),
        kf(1.04, 5.8, 'smooth'),
        kf(1.56, 0, 'smooth'),
        kf(1.80, 0, 'linear'),
      ]),
      track('ParamBodyAngleZ', [
        kf(0.0, 0),
        kf(0.20, 4.8, 'cubicOut'),
        kf(0.38, 3.8, 'easeOut'),
        kf(1.04, 3.4, 'smooth'),
        kf(1.58, 0, 'smooth'),
        kf(1.80, 0, 'linear'),
      ]),
      // Head jerks back/up with overshoot + anime adrenaline micro-shiver
      track('ParamAngleY', [
        kf(0.0, 0),
        kf(0.05, -2.2, 'linear'),
        kf(0.18, 15.2, 'cubicOut'),
        kf(0.23, 16.8, 'easeOut'),
        kf(0.36, 14.2, 'easeInOut'),
        kf(1.04, 13.4, 'smooth'),
        kf(1.54, -1.4, 'smooth'),
        kf(1.68, 0, 'smooth'),
        kf(1.80, 0, 'linear'),
      ]),
      track('ParamAngleX', [
        kf(0.0, 0),
        kf(0.18, 5.8, 'cubicOut'),
        kf(0.38, 4.4, 'linear'),
        kf(0.50, 6.4, 'linear'),
        kf(0.62, 4.6, 'linear'),
        kf(0.75, 6.0, 'linear'),
        kf(0.90, 4.8, 'smooth'),
        kf(1.54, 0, 'smooth'),
        kf(1.80, 0, 'linear'),
      ]),
      track('ParamAngleZ', [
        kf(0.0, 0),
        kf(0.22, -8.8, 'cubicOut'),
        kf(0.38, -7.4, 'linear'),
        kf(0.52, -9.5, 'linear'),
        kf(0.66, -7.7, 'linear'),
        kf(0.82, -9.0, 'linear'),
        kf(1.02, -8.2, 'smooth'),
        kf(1.58, 0, 'smooth'),
        kf(1.80, 0, 'linear'),
      ]),
      // Eyes snap wide (1.25) -> brief adrenaline jitter -> double rapid reboot blink!
      track('ParamEyeLOpen', [
        kf(0.0, 1.0),
        kf(0.05, 0.72, 'linear'),
        kf(0.13, 1.25, 'cubicOut'),
        kf(1.00, 1.22, 'linear'),
        kf(1.05, 0.0, 'linear'),
        kf(1.08, 0.0, 'linear'),
        kf(1.15, 1.02, 'easeOut'),
        kf(1.22, 1.02, 'linear'),
        kf(1.27, 0.01, 'linear'),
        kf(1.30, 0.01, 'linear'),
        kf(1.38, 1.0, 'easeOut'),
        kf(1.80, 1.0, 'linear'),
      ]),
      track('ParamEyeROpen', [
        kf(0.0, 1.0),
        kf(0.05, 0.74, 'linear'),
        kf(0.14, 1.25, 'cubicOut'),
        kf(1.01, 1.22, 'linear'),
        kf(1.06, 0.01, 'linear'),
        kf(1.09, 0.01, 'linear'),
        kf(1.16, 1.02, 'easeOut'),
        kf(1.23, 1.02, 'linear'),
        kf(1.28, 0.02, 'linear'),
        kf(1.31, 0.02, 'linear'),
        kf(1.39, 1.0, 'easeOut'),
        kf(1.80, 1.0, 'linear'),
      ]),
      track('ParamEyeStarry', [
        kf(0.0, 0),
        kf(0.04, 0, 'linear'),
        kf(0.15, 0.85, 'cubicOut'),
        kf(1.02, 0.76, 'smooth'),
        kf(1.48, 0, 'smooth'),
        kf(1.80, 0, 'linear'),
      ]),
      track('ParamEyeBallX', [
        kf(0.0, 0),
        kf(0.16, -0.08, 'cubicOut'),
        kf(0.42, 0.06, 'linear'),
        kf(0.58, -0.06, 'linear'),
        kf(0.76, 0.05, 'linear'),
        kf(1.04, 0, 'smooth'),
        kf(1.80, 0, 'linear'),
      ]),
      // Brows shoot up asymmetrically after brief crouch anticipation
      track('ParamBrowLY', [
        kf(0.0, 0),
        kf(0.04, -0.08, 'linear'),
        kf(0.14, 0.92, 'cubicOut'),
        kf(1.02, 0.84, 'smooth'),
        kf(1.52, 0, 'smooth'),
        kf(1.80, 0, 'linear'),
      ]),
      track('ParamBrowRY', [
        kf(0.0, 0),
        kf(0.04, -0.06, 'linear'),
        kf(0.16, 0.86, 'cubicOut'),
        kf(1.04, 0.78, 'smooth'),
        kf(1.54, 0, 'smooth'),
        kf(1.80, 0, 'linear'),
      ]),
      track('ParamBrowLForm', [
        kf(0.0, 0),
        kf(0.04, 0, 'linear'),
        kf(0.15, 0.65, 'cubicOut'),
        kf(1.02, 0.58, 'smooth'),
        kf(1.52, 0, 'smooth'),
        kf(1.80, 0, 'linear'),
      ]),
      track('ParamBrowRForm', [
        kf(0.0, 0),
        kf(0.04, 0, 'linear'),
        kf(0.17, 0.58, 'cubicOut'),
        kf(1.04, 0.52, 'smooth'),
        kf(1.54, 0, 'smooth'),
        kf(1.80, 0, 'linear'),
      ]),
      // O-mouth surprise snap aligned with recoil burst
      track('ParamMouthOpenY', [
        kf(0.0, 0),
        kf(0.04, 0, 'linear'),
        kf(0.15, 0.86, 'easeOut'),
        kf(1.00, 0.76, 'smooth'),
        kf(1.44, 0, 'smooth'),
        kf(1.80, 0, 'linear'),
      ]),
      track('ParamMouthFunnel', [
        kf(0.0, 0),
        kf(0.04, 0, 'linear'),
        kf(0.15, 0.92, 'easeOut'),
        kf(1.00, 0.82, 'smooth'),
        kf(1.46, 0, 'smooth'),
        kf(1.80, 0, 'linear'),
      ]),
      track('ParamMouthForm', [
        kf(0.0, 0.25),
        kf(0.04, 0.25, 'linear'),
        kf(0.15, -0.46, 'easeOut'),
        kf(1.02, -0.36, 'smooth'),
        kf(1.54, 0.25, 'smooth'),
        kf(1.80, 0.25, 'linear'),
      ]),
      // Arms jolt outward asymmetrically (staggered 45ms) + lagging forearm snap
      track('ParamArmR', [
        kf(0.0, 0),
        kf(0.20, 0.88, 'backOut'),
        kf(0.42, 0.74, 'easeOut'),
        kf(1.04, 0.68, 'smooth'),
        kf(1.56, -0.04, 'smooth'),
        kf(1.68, 0, 'smooth'),
        kf(1.80, 0, 'linear'),
      ]),
      track('ParamArmL', [
        kf(0.0, 0),
        kf(0.25, 0.80, 'backOut'),
        kf(0.46, 0.66, 'easeOut'),
        kf(1.08, 0.60, 'smooth'),
        kf(1.60, -0.03, 'smooth'),
        kf(1.70, 0, 'smooth'),
        kf(1.80, 0, 'linear'),
      ]),
      track('ParamArmRBend', [
        kf(0.0, 0),
        kf(0.27, 0.68, 'cubicOut'),
        kf(1.08, 0.56, 'smooth'),
        kf(1.62, 0, 'smooth'),
        kf(1.80, 0, 'linear'),
      ]),
      track('ParamArmLBend', [
        kf(0.0, 0),
        kf(0.32, 0.58, 'cubicOut'),
        kf(1.12, 0.48, 'smooth'),
        kf(1.66, 0, 'smooth'),
        kf(1.80, 0, 'linear'),
      ]),
      // Sharp gasp inhale -> long human exhale drop
      track('ParamBreath', [
        kf(0.0, 0.5),
        kf(0.16, 0.96, 'cubicOut'),
        kf(1.00, 0.88, 'smooth'),
        kf(1.46, 0.16, 'easeOut'),
        kf(1.72, 0.5, 'smooth'),
        kf(1.80, 0.5, 'linear'),
      ]),
    ],
  },

  // 8. LOOK_AROUND — Curiosity / Eye-Lead Scanning (~2.85s)
  {
    id: 'look_around',
    name: 'Look Around',
    nameZh: '好奇张望',
    description: '视线率先向左瞥 → 头部弧线滞后跟随配单眉好奇挑起 → 跨中线眨眼再向右张望与微转身 → 眨眼回正',
    duration: 2.85,
    fadeIn: 0.16,
    fadeOut: 0.32,
    tracks: [
      // Gaze leads EVERY turn by ~120ms, then counter-rotates smoothly as head catches up
      track('ParamEyeBallX', [
        kf(0.0, 0),
        kf(0.12, -0.88, 'cubicOut'),
        kf(0.48, -0.80, 'smooth'),
        kf(0.66, -0.42, 'easeInOut'),
        kf(1.02, -0.44, 'smooth'),
        kf(1.15, 0.88, 'cubicOut'),
        kf(1.60, 0.82, 'smooth'),
        kf(1.78, 0.44, 'easeInOut'),
        kf(2.14, 0.42, 'smooth'),
        kf(2.26, 0, 'cubicOut'),
        kf(2.85, 0, 'linear'),
      ]),
      track('ParamEyeBallY', [
        kf(0.0, 0),
        kf(0.14, 0.12, 'easeOut'),
        kf(0.76, 0.10, 'smooth'),
        kf(0.90, -0.10, 'easeInOut'), // Curious micro-saccade
        kf(1.18, 0.08, 'easeOut'),
        kf(1.88, 0.18, 'easeInOut'),
        kf(2.28, 0, 'smooth'),
        kf(2.85, 0, 'linear'),
      ]),
      // Head follows 0.12s after gaze with unequal angles/dwell times & explicit damped overshoots
      track('ParamAngleX', [
        kf(0.0, 0),
        kf(0.12, 0, 'linear'),
        kf(0.48, -21.0, 'easeInOut'),
        kf(0.53, -22.4, 'easeOut'),
        kf(0.64, -20.6, 'smooth'),
        kf(1.04, -20.2, 'smooth'),
        kf(1.16, -18.5, 'easeIn'),
        kf(1.60, 21.2, 'easeInOut'),
        kf(1.66, 22.8, 'easeOut'),
        kf(1.78, 21.0, 'smooth'),
        kf(2.18, 20.4, 'smooth'),
        kf(2.60, -1.8, 'easeInOut'),
        kf(2.74, 0, 'smooth'),
        kf(2.85, 0, 'linear'),
      ]),
      // Downward arc on AngleY through every horizontal sweep
      track('ParamAngleY', [
        kf(0.0, 0),
        kf(0.30, -4.4, 'easeInOut'),
        kf(0.54, 1.8, 'easeOut'),
        kf(1.02, 1.2, 'smooth'),
        kf(1.38, -5.2, 'easeInOut'),
        kf(1.66, 2.4, 'easeOut'),
        kf(2.16, 1.6, 'smooth'),
        kf(2.42, -2.6, 'easeInOut'),
        kf(2.68, 0, 'smooth'),
        kf(2.85, 0, 'linear'),
      ]),
      // Asymmetric lagged Z tilt (+80ms behind AngleX)
      track('ParamAngleZ', [
        kf(0.0, 0),
        kf(0.56, -6.2, 'easeInOut'),
        kf(0.98, -7.2, 'smooth'),
        kf(1.68, 8.2, 'easeInOut'),
        kf(2.16, 9.2, 'smooth'),
        kf(2.66, -0.8, 'smooth'),
        kf(2.78, 0, 'smooth'),
        kf(2.85, 0, 'linear'),
      ]),
      // Departure blink, mandatory cross-center sweep blink, and return blink
      track('ParamEyeLOpen', [
        kf(0.0, 1.0),
        kf(0.08, 1.0, 'linear'),
        kf(0.13, 0.01, 'linear'),
        kf(0.16, 0.01, 'linear'),
        kf(0.24, 1.0, 'easeOut'),
        kf(1.24, 1.0, 'linear'),
        kf(1.29, 0.0, 'linear'),
        kf(1.33, 0.0, 'linear'),
        kf(1.42, 1.0, 'easeOut'),
        kf(2.24, 1.0, 'linear'),
        kf(2.29, 0.01, 'linear'),
        kf(2.32, 0.01, 'linear'),
        kf(2.41, 1.0, 'easeOut'),
        kf(2.85, 1.0, 'linear'),
      ]),
      track('ParamEyeROpen', [
        kf(0.0, 1.0),
        kf(0.09, 1.0, 'linear'),
        kf(0.14, 0.02, 'linear'),
        kf(0.17, 0.02, 'linear'),
        kf(0.25, 1.0, 'easeOut'),
        kf(1.25, 1.0, 'linear'),
        kf(1.30, 0.01, 'linear'),
        kf(1.34, 0.01, 'linear'),
        kf(1.43, 1.0, 'easeOut'),
        kf(2.25, 1.0, 'linear'),
        kf(2.30, 0.02, 'linear'),
        kf(2.33, 0.02, 'linear'),
        kf(2.42, 1.0, 'easeOut'),
        kf(2.85, 1.0, 'linear'),
      ]),
      // Curious asymmetric brows: left brow lifts on beat 1, right brow lifts on beat 2
      track('ParamBrowLY', [
        kf(0.0, 0),
        kf(0.50, 0.38, 'easeOut'),
        kf(1.06, 0.30, 'smooth'),
        kf(1.66, 0.10, 'easeInOut'),
        kf(2.18, 0.12, 'smooth'),
        kf(2.62, 0, 'smooth'),
        kf(2.85, 0, 'linear'),
      ]),
      track('ParamBrowRY', [
        kf(0.0, 0),
        kf(0.52, 0.08, 'easeOut'),
        kf(1.08, 0.06, 'smooth'),
        kf(1.64, 0.40, 'easeOut'),
        kf(2.16, 0.34, 'smooth'),
        kf(2.62, 0, 'smooth'),
        kf(2.85, 0, 'linear'),
      ]),
      track('ParamBrowLForm', [
        kf(0.0, 0),
        kf(0.52, 0.30, 'easeOut'),
        kf(1.10, 0.22, 'smooth'),
        kf(1.68, 0.05, 'smooth'),
        kf(2.60, 0, 'smooth'),
        kf(2.85, 0, 'linear'),
      ]),
      track('ParamBrowRForm', [
        kf(0.0, 0),
        kf(1.10, 0.04, 'smooth'),
        kf(1.66, 0.32, 'easeOut'),
        kf(2.18, 0.26, 'smooth'),
        kf(2.60, 0, 'smooth'),
        kf(2.85, 0, 'linear'),
      ]),
      // Subtle curious "hmm?" mouth on right hold
      track('ParamMouthOpenY', [
        kf(0.0, 0),
        kf(0.58, 0.08, 'easeOut'),
        kf(1.10, 0.04, 'smooth'),
        kf(1.72, 0.16, 'easeOut'),
        kf(2.22, 0.10, 'smooth'),
        kf(2.58, 0, 'smooth'),
        kf(2.85, 0, 'linear'),
      ]),
      track('ParamMouthFunnel', [
        kf(0.0, 0),
        kf(1.72, 0.24, 'easeOut'),
        kf(2.22, 0.16, 'smooth'),
        kf(2.58, 0, 'smooth'),
        kf(2.85, 0, 'linear'),
      ]),
      // Torso twist follows head (+120ms lag), deeper on right side
      track('ParamBodyAngleX', [
        kf(0.0, 0),
        kf(0.60, -4.6, 'easeInOut'),
        kf(1.08, -4.2, 'smooth'),
        kf(1.72, 6.5, 'easeInOut'),
        kf(2.22, 6.2, 'smooth'),
        kf(2.68, 0, 'smooth'),
        kf(2.85, 0, 'linear'),
      ]),
      track('ParamBodyAngleZ', [
        kf(0.0, 0),
        kf(0.62, -2.6, 'easeInOut'),
        kf(1.74, 3.6, 'easeInOut'),
        kf(2.24, 3.2, 'smooth'),
        kf(2.70, 0, 'smooth'),
        kf(2.85, 0, 'linear'),
      ]),
      track('ParamArmL', [
        kf(0.0, 0),
        kf(0.66, 0.10, 'easeInOut'),
        kf(1.78, -0.10, 'easeInOut'),
        kf(2.70, 0, 'smooth'),
        kf(2.85, 0, 'linear'),
      ]),
      track('ParamArmR', [
        kf(0.0, 0),
        kf(0.72, -0.08, 'easeInOut'),
        kf(1.84, 0.14, 'easeInOut'),
        kf(2.74, 0, 'smooth'),
        kf(2.85, 0, 'linear'),
      ]),
      track('ParamBreath', [
        kf(0.0, 0.5),
        kf(0.62, 0.68, 'smooth'),
        kf(1.36, 0.42, 'smooth'),
        kf(1.94, 0.66, 'smooth'),
        kf(2.68, 0.5, 'smooth'),
        kf(2.85, 0.5, 'linear'),
      ]),
    ],
  },

  // 9. YAWN — Sleepy / Relaxed (~2.80s)
  {
    id: 'yawn',
    name: 'Sleepy Yawn',
    nameZh: '犯困打哈欠',
    description: '困倦半合眼微垂 → 慢速伸展吸气仰头与不对称抬臂 → 大口哈欠眯眼挤紧 → 满足呼气塌肩 → 慢眨清醒',
    duration: 2.80,
    fadeIn: 0.20,
    fadeOut: 0.34,
    tracks: [
      // Breath leads the slowest, heaviest arc
      track('ParamBreath', [
        kf(0.0, 0.5),
        kf(0.36, 0.34, 'smooth'),
        kf(1.52, 1.0, 'easeInOut'),
        kf(1.86, 1.0, 'linear'),
        kf(2.32, 0.14, 'easeOut'),
        kf(2.68, 0.5, 'smooth'),
        kf(2.80, 0.5, 'linear'),
      ]),
      // Torso slouch prep -> slow indulgent upward stretch -> satisfied exhale drop
      track('ParamBodyOffsetY', [
        kf(0.0, 0),
        kf(0.40, -0.09, 'smooth'),
        kf(1.44, 0.28, 'easeInOut'),
        kf(1.82, 0.31, 'smooth'),
        kf(2.26, -0.16, 'easeInOut'),
        kf(2.64, 0, 'smooth'),
        kf(2.80, 0, 'linear'),
      ]),
      track('ParamBodyAngleY', [
        kf(0.0, 0),
        kf(0.40, -2.4, 'smooth'),
        kf(1.42, 5.5, 'easeInOut'),
        kf(1.80, 6.0, 'smooth'),
        kf(2.24, -3.4, 'easeInOut'),
        kf(2.64, 0, 'smooth'),
        kf(2.80, 0, 'linear'),
      ]),
      track('ParamBodyAngleZ', [
        kf(0.0, 0),
        kf(0.44, -1.8, 'smooth'),
        kf(1.48, 3.4, 'easeInOut'),
        kf(1.84, 3.8, 'smooth'),
        kf(2.30, -1.6, 'smooth'),
        kf(2.66, 0, 'smooth'),
        kf(2.80, 0, 'linear'),
      ]),
      // Head lags +110ms behind torso, tilting back & gently sideways
      track('ParamAngleY', [
        kf(0.0, 0),
        kf(0.44, -4.8, 'smooth'),
        kf(1.54, 13.4, 'easeInOut'),
        kf(1.88, 14.8, 'smooth'), // Peak tension crest
        kf(2.34, -6.4, 'easeInOut'),
        kf(2.68, 0, 'smooth'),
        kf(2.80, 0, 'linear'),
      ]),
      track('ParamAngleZ', [
        kf(0.0, 0),
        kf(0.46, -3.2, 'smooth'),
        kf(1.60, 9.4, 'easeInOut'),
        kf(1.92, 10.2, 'smooth'),
        kf(2.38, -2.2, 'smooth'),
        kf(2.70, 0, 'smooth'),
        kf(2.80, 0, 'linear'),
      ]),
      track('ParamAngleX', [
        kf(0.0, 0),
        kf(1.58, 4.8, 'easeInOut'),
        kf(1.92, 5.4, 'smooth'),
        kf(2.58, 0, 'smooth'),
        kf(2.80, 0, 'linear'),
      ]),
      // Arms stretch softly upward with 100ms L/R stagger + lagging forearm bends
      track('ParamArmL', [
        kf(0.0, 0),
        kf(0.44, -0.06, 'smooth'),
        kf(1.46, 0.54, 'easeInOut'),
        kf(1.82, 0.58, 'smooth'),
        kf(2.24, -0.06, 'smooth'),
        kf(2.58, 0, 'smooth'),
        kf(2.80, 0, 'linear'),
      ]),
      track('ParamArmR', [
        kf(0.0, 0),
        kf(0.50, -0.05, 'smooth'),
        kf(1.56, 0.64, 'easeInOut'),
        kf(1.90, 0.68, 'smooth'),
        kf(2.33, -0.07, 'smooth'),
        kf(2.64, 0, 'smooth'),
        kf(2.80, 0, 'linear'),
      ]),
      track('ParamArmLBend', [
        kf(0.0, 0),
        kf(1.57, 0.62, 'easeInOut'),
        kf(1.92, 0.66, 'smooth'),
        kf(2.34, 0, 'smooth'),
        kf(2.80, 0, 'linear'),
      ]),
      track('ParamArmRBend', [
        kf(0.0, 0),
        kf(1.67, 0.72, 'easeInOut'),
        kf(2.00, 0.76, 'smooth'),
        kf(2.42, 0, 'smooth'),
        kf(2.80, 0, 'linear'),
      ]),
      // Heavy drowsy blink -> half-lidded (0.55) -> squeeze tightly shut (0.0) -> drowsy open -> sleepy blink awake
      track('ParamEyeLOpen', [
        kf(0.0, 1.0),
        kf(0.08, 0.96, 'easeIn'),
        kf(0.22, 0.01, 'easeInOut'),
        kf(0.42, 0.55, 'smooth'),
        kf(0.96, 0.44, 'smooth'),
        kf(1.42, 0.0, 'easeInOut'),
        kf(1.90, 0.0, 'linear'),
        kf(2.28, 0.68, 'smooth'),
        kf(2.38, 0.68, 'linear'),
        kf(2.46, 0.0, 'easeInOut'),
        kf(2.52, 0.0, 'linear'),
        kf(2.70, 1.0, 'easeOut'),
        kf(2.80, 1.0, 'linear'),
      ]),
      track('ParamEyeROpen', [
        kf(0.0, 1.0),
        kf(0.09, 0.96, 'easeIn'),
        kf(0.24, 0.02, 'easeInOut'),
        kf(0.44, 0.56, 'smooth'),
        kf(0.98, 0.46, 'smooth'),
        kf(1.44, 0.0, 'easeInOut'),
        kf(1.92, 0.0, 'linear'),
        kf(2.30, 0.70, 'smooth'),
        kf(2.40, 0.70, 'linear'),
        kf(2.48, 0.01, 'easeInOut'),
        kf(2.54, 0.01, 'linear'),
        kf(2.72, 1.0, 'easeOut'),
        kf(2.80, 1.0, 'linear'),
      ]),
      track('ParamEyeLSmile', [
        kf(0.0, 0),
        kf(0.92, 0.16, 'easeIn'),
        kf(1.48, 0.66, 'easeInOut'),
        kf(1.92, 0.62, 'smooth'),
        kf(2.34, 0.12, 'smooth'),
        kf(2.64, 0, 'smooth'),
        kf(2.80, 0, 'linear'),
      ]),
      track('ParamEyeRSmile', [
        kf(0.0, 0),
        kf(0.95, 0.14, 'easeIn'),
        kf(1.50, 0.62, 'easeInOut'),
        kf(1.94, 0.58, 'smooth'),
        kf(2.36, 0.10, 'smooth'),
        kf(2.66, 0, 'smooth'),
        kf(2.80, 0, 'linear'),
      ]),
      track('ParamBrowLY', [
        kf(0.0, 0),
        kf(0.42, -0.14, 'smooth'),
        kf(1.52, 0.30, 'easeInOut'),
        kf(1.90, 0.26, 'smooth'),
        kf(2.34, -0.08, 'smooth'),
        kf(2.68, 0, 'smooth'),
        kf(2.80, 0, 'linear'),
      ]),
      track('ParamBrowRY', [
        kf(0.0, 0),
        kf(0.45, -0.12, 'smooth'),
        kf(1.55, 0.25, 'easeInOut'),
        kf(1.93, 0.22, 'smooth'),
        kf(2.36, -0.06, 'smooth'),
        kf(2.70, 0, 'smooth'),
        kf(2.80, 0, 'linear'),
      ]),
      // Two-stage yawn mouth opening (slow start -> wide 0.95 -> faster close on exhale)
      track('ParamMouthOpenY', [
        kf(0.0, 0),
        kf(0.50, 0, 'linear'),
        kf(0.92, 0.34, 'easeIn'),
        kf(1.48, 0.95, 'easeInOut'),
        kf(1.86, 0.97, 'smooth'),
        kf(2.22, 0, 'cubicOut'),
        kf(2.80, 0, 'linear'),
      ]),
      track('ParamMouthFunnel', [
        kf(0.0, 0),
        kf(0.54, 0, 'linear'),
        kf(1.48, 0.37, 'easeInOut'),
        kf(1.86, 0.39, 'smooth'),
        kf(2.24, 0, 'easeOut'),
        kf(2.80, 0, 'linear'),
      ]),
      track('ParamMouthForm', [
        kf(0.0, 0.25),
        kf(0.88, -0.05, 'smooth'),
        kf(1.50, -0.26, 'easeInOut'),
        kf(1.92, -0.22, 'smooth'),
        kf(2.30, 0.12, 'smooth'),
        kf(2.66, 0.25, 'smooth'),
        kf(2.80, 0.25, 'linear'),
      ]),
      track('ParamMouthPucker', [
        kf(0.0, 0),
        kf(2.12, 0, 'linear'),
        kf(2.26, 0.24, 'easeOut'),
        kf(2.56, 0, 'smooth'),
        kf(2.80, 0, 'linear'),
      ]),
      track('ParamCheek', [
        kf(0.0, 0.22),
        kf(1.56, 0.46, 'easeOut'),
        kf(2.04, 0.40, 'smooth'),
        kf(2.68, 0.22, 'smooth'),
        kf(2.80, 0.22, 'linear'),
      ]),
    ],
  },

  // 10. CHEER — Celebration / Hype (~2.55s)
  {
    id: 'cheer',
    name: 'Energetic Cheer',
    nameZh: '元气应援',
    description: '下沉蓄力 → 三拍交替摇摆弹跳与左右臂轮番高举 → 第二拍俏皮 Wink → 第三拍双臂不对称收尾配星芒大笑',
    duration: 2.55,
    fadeIn: 0.14,
    fadeOut: 0.30,
    tracks: [
      // 3 energetic rhythm beats with upbeat living hold after beat 3
      track('ParamBodyOffsetY', [
        kf(0.0, 0),
        kf(0.21, -0.26, 'easeInOut'),
        kf(0.42, 0.46, 'backOut'),
        kf(0.72, -0.16, 'easeInOut'),
        kf(0.98, 0.50, 'backOut'),
        kf(1.28, -0.18, 'easeInOut'),
        kf(1.58, 0.62, 'backOut'),
        kf(1.80, 0.32, 'easeInOut'),
        kf(1.96, 0.40, 'smooth'),
        kf(2.26, -0.06, 'smooth'),
        kf(2.40, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamBodyAngleY', [
        kf(0.0, 0),
        kf(0.21, -4.2, 'easeInOut'),
        kf(0.43, 4.8, 'cubicOut'),
        kf(0.73, -2.0, 'easeInOut'),
        kf(0.99, 5.2, 'cubicOut'),
        kf(1.29, -2.2, 'easeInOut'),
        kf(1.60, 6.2, 'cubicOut'),
        kf(1.96, 4.4, 'smooth'),
        kf(2.34, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      // Alternating ±8° body sway across beats 1, 2, 3
      track('ParamBodyAngleZ', [
        kf(0.0, 0),
        kf(0.20, -4.0, 'easeInOut'),
        kf(0.44, 8.0, 'cubicOut'),
        kf(0.72, 1.5, 'easeIn'),
        kf(1.00, -8.2, 'cubicOut'),
        kf(1.28, -1.5, 'easeIn'),
        kf(1.60, 6.4, 'cubicOut'),
        kf(1.96, 5.0, 'smooth'),
        kf(2.34, -0.8, 'smooth'),
        kf(2.45, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamBodyAngleX', [
        kf(0.0, 0),
        kf(0.45, -4.5, 'easeOut'),
        kf(1.01, 5.2, 'easeInOut'),
        kf(1.61, -3.4, 'easeInOut'),
        kf(2.32, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      // Head counter-bobs lagged +70ms behind body sway
      track('ParamAngleZ', [
        kf(0.0, 0),
        kf(0.25, 4.2, 'easeInOut'),
        kf(0.51, -9.0, 'backOut'),
        kf(1.07, 9.6, 'backOut'),
        kf(1.67, -7.6, 'backOut'),
        kf(2.00, -6.2, 'smooth'),
        kf(2.38, 0.8, 'smooth'),
        kf(2.48, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamAngleY', [
        kf(0.0, 0),
        kf(0.24, -6.5, 'easeInOut'),
        kf(0.48, 9.6, 'cubicOut'),
        kf(0.76, -2.5, 'easeInOut'),
        kf(1.04, 8.6, 'cubicOut'),
        kf(1.33, -2.8, 'easeInOut'),
        kf(1.64, 10.6, 'cubicOut'),
        kf(1.98, 7.6, 'smooth'),
        kf(2.36, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamAngleX', [
        kf(0.0, 0),
        kf(0.49, -6.6, 'easeOut'),
        kf(1.05, 7.6, 'easeInOut'),
        kf(1.65, -3.2, 'easeInOut'),
        kf(2.34, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      // Alternating arm pumps: Beat 1 R high -> Beat 2 L high -> Beat 3 asymmetric double flourish (staggered 65ms)
      track('ParamArmR', [
        kf(0.0, 0),
        kf(0.19, -0.22, 'easeIn'),
        kf(0.45, 0.94, 'backOut'),
        kf(0.76, 0.34, 'easeInOut'),
        kf(1.06, 0.22, 'easeInOut'),
        kf(1.32, 0.08, 'easeIn'),
        kf(1.57, 0.96, 'backOut'),
        kf(1.94, 0.86, 'smooth'),
        kf(2.36, -0.05, 'smooth'),
        kf(2.46, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamArmL', [
        kf(0.0, 0),
        kf(0.24, -0.18, 'easeIn'),
        kf(0.51, 0.24, 'easeOut'),
        kf(0.78, 0.06, 'easeIn'),
        kf(1.01, 0.92, 'backOut'),
        kf(1.34, 0.28, 'easeInOut'),
        kf(1.63, 0.85, 'backOut'),
        kf(1.98, 0.76, 'smooth'),
        kf(2.30, -0.04, 'smooth'),
        kf(2.41, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      // Forearm bends lagging ~90ms behind upper arm impulses
      track('ParamArmRBend', [
        kf(0.0, 0),
        kf(0.28, -0.16, 'easeIn'),
        kf(0.54, 0.78, 'cubicOut'),
        kf(0.84, 0.24, 'easeInOut'),
        kf(1.15, 0.20, 'smooth'),
        kf(1.66, 0.72, 'cubicOut'),
        kf(2.02, 0.62, 'smooth'),
        kf(2.42, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamArmLBend', [
        kf(0.0, 0),
        kf(0.32, -0.12, 'easeIn'),
        kf(0.60, 0.28, 'easeOut'),
        kf(1.10, 0.80, 'cubicOut'),
        kf(1.42, 0.22, 'easeInOut'),
        kf(1.72, 0.62, 'cubicOut'),
        kf(2.06, 0.54, 'smooth'),
        kf(2.38, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      // Prep blink -> playful left-eye WINK on Beat 2 -> wide starry open on Beat 3 -> happy settle blink
      track('ParamEyeLOpen', [
        kf(0.0, 1.0),
        kf(0.06, 1.0, 'linear'),
        kf(0.11, 0.01, 'linear'),
        kf(0.14, 0.01, 'linear'),
        kf(0.22, 0.96, 'easeOut'),
        kf(0.76, 0.94, 'linear'),
        kf(0.84, 0.0, 'cubicOut'),
        kf(1.22, 0.0, 'linear'),
        kf(1.38, 1.10, 'cubicOut'),
        kf(2.08, 1.02, 'linear'),
        kf(2.13, 0.0, 'linear'),
        kf(2.16, 0.0, 'linear'),
        kf(2.26, 1.0, 'easeOut'),
        kf(2.55, 1.0, 'linear'),
      ]),
      track('ParamEyeROpen', [
        kf(0.0, 1.0),
        kf(0.07, 1.0, 'linear'),
        kf(0.12, 0.02, 'linear'),
        kf(0.15, 0.02, 'linear'),
        kf(0.23, 0.96, 'easeOut'),
        kf(0.96, 1.06, 'easeOut'),
        kf(1.44, 1.12, 'cubicOut'),
        kf(2.09, 1.02, 'linear'),
        kf(2.14, 0.01, 'linear'),
        kf(2.17, 0.01, 'linear'),
        kf(2.27, 1.0, 'easeOut'),
        kf(2.55, 1.0, 'linear'),
      ]),
      track('ParamEyeLSmile', [
        kf(0.0, 0),
        kf(0.42, 0.72, 'cubicOut'),
        kf(0.88, 1.0, 'cubicOut'),
        kf(1.28, 0.92, 'smooth'),
        kf(1.62, 0.88, 'easeOut'),
        kf(2.04, 0.76, 'smooth'),
        kf(2.44, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamEyeRSmile', [
        kf(0.0, 0),
        kf(0.44, 0.70, 'cubicOut'),
        kf(0.92, 0.36, 'easeInOut'),
        kf(1.58, 0.86, 'cubicOut'),
        kf(2.06, 0.74, 'smooth'),
        kf(2.46, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamEyeStarry', [
        kf(0.0, 0),
        kf(0.42, 0.42, 'easeOut'),
        kf(1.02, 0.48, 'smooth'),
        kf(1.52, 0.96, 'cubicOut'),
        kf(2.04, 0.82, 'smooth'),
        kf(2.42, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamEyeBallX', [
        kf(0.0, 0),
        kf(0.46, 0.24, 'easeOut'),
        kf(1.02, -0.26, 'easeInOut'),
        kf(1.60, 0.08, 'easeOut'),
        kf(2.26, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamBrowLY', [
        kf(0.0, 0),
        kf(0.42, 0.46, 'easeOut'),
        kf(0.96, 0.18, 'easeInOut'),
        kf(1.58, 0.56, 'cubicOut'),
        kf(2.36, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamBrowRY', [
        kf(0.0, 0),
        kf(0.44, 0.42, 'easeOut'),
        kf(0.98, 0.46, 'easeOut'),
        kf(1.60, 0.52, 'cubicOut'),
        kf(2.38, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      // Bright hype mouth + playful smirk shift during Beat 2 wink
      track('ParamMouthOpenY', [
        kf(0.0, 0),
        kf(0.42, 0.72, 'cubicOut'),
        kf(0.76, 0.44, 'easeInOut'),
        kf(1.02, 0.58, 'cubicOut'),
        kf(1.32, 0.46, 'easeInOut'),
        kf(1.58, 0.84, 'cubicOut'),
        kf(1.98, 0.64, 'smooth'),
        kf(2.34, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamMouthForm', [
        kf(0.0, 0.25),
        kf(0.36, 0.94, 'cubicOut'),
        kf(1.60, 0.98, 'smooth'),
        kf(2.12, 0.84, 'smooth'),
        kf(2.48, 0.25, 'smooth'),
        kf(2.55, 0.25, 'linear'),
      ]),
      track('ParamMouthX', [
        kf(0.0, 0),
        kf(0.86, 0.30, 'easeOut'),
        kf(1.28, 0.24, 'smooth'),
        kf(1.54, 0, 'easeOut'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamCheek', [
        kf(0.0, 0.22),
        kf(0.44, 0.58, 'easeOut'),
        kf(1.60, 0.78, 'cubicOut'),
        kf(2.14, 0.66, 'smooth'),
        kf(2.50, 0.22, 'smooth'),
        kf(2.55, 0.22, 'linear'),
      ]),
      track('ParamBreath', [
        kf(0.0, 0.5),
        kf(0.20, 0.86, 'easeOut'),
        kf(0.72, 0.42, 'smooth'),
        kf(1.02, 0.78, 'easeOut'),
        kf(1.62, 0.92, 'cubicOut'),
        kf(2.32, 0.5, 'smooth'),
        kf(2.55, 0.5, 'linear'),
      ]),
    ],
  },
];

export const DEFAULT_COMBO_IDS: string[] = ['wave', 'jump', 'shy', 'bow'];

// ---------------------------------------------------------------------------
// Live2DMotionPlayer
// ---------------------------------------------------------------------------

export interface MotionApplyResult {
  params: ParamValues;
  active: boolean;
  drivesEyes: boolean;
  drivesBreath: boolean;
  state: MotionPlaybackState;
}

const STOP_FADE_DURATION = 0.18;
const INTERRUPT_CROSSFADE_DURATION = 0.18;
const MAX_QUEUE_OVERLAP = 0.18;

export class Live2DMotionPlayer {
  private readonly clips = new Map<string, MotionClip>();

  private playing = false;
  private activeClipId: string | null = null;
  private queueIds: string[] = [];
  private queueIndex = 0;
  private elapsed = 0;
  private loop = false;
  private skipActiveFadeIn = false;

  // Cross-clip smooth transition state (live outgoing clip or frozen interrupt snapshot)
  private outgoingClip: MotionClip | null = null;
  private outgoingElapsed = 0;
  private outgoingSnapshot: ParamValues | null = null;
  private outgoingSnapshotDrivesEyes = false;
  private outgoingSnapshotDrivesBreath = false;
  private crossfadeElapsed = 0;
  private crossfadeDuration = 0;

  // Graceful stop fade-out state
  private stopFadeFrom: ParamValues | null = null;
  private stopFadeElapsed = 0;
  private stopFadeDrivesEyes = false;
  private stopFadeDrivesBreath = false;

  // Last emitted params for seamless mid-flight transitions or graceful stop
  private lastOutputParams: ParamValues | null = null;

  constructor(clips: MotionClip[] = BUILTIN_MOTIONS) {
    for (const clip of clips) {
      this.clips.set(clip.id, clip);
    }
  }

  public play(clipId: string, opts?: { loop?: boolean }): void {
    const nextClip = this.clips.get(clipId);
    if (!nextClip) return;

    const hasTransition = this.captureOutgoingForTransition(nextClip);

    this.playing = true;
    this.activeClipId = clipId;
    this.queueIds = [clipId];
    this.queueIndex = 0;
    this.elapsed = 0;
    this.skipActiveFadeIn = hasTransition;
    if (opts?.loop !== undefined) {
      this.loop = opts.loop;
    }
    this.stopFadeFrom = null;
    this.stopFadeElapsed = 0;
    this.stopFadeDrivesEyes = false;
    this.stopFadeDrivesBreath = false;
  }

  public playQueue(clipIds: string[], opts?: { loop?: boolean }): void {
    const validIds = clipIds.filter((id) => this.clips.has(id));
    if (validIds.length === 0) {
      this.stop();
      return;
    }

    const firstClip = this.clips.get(validIds[0]);
    if (!firstClip) return;

    const hasTransition = this.captureOutgoingForTransition(firstClip);

    this.playing = true;
    this.activeClipId = validIds[0];
    this.queueIds = validIds;
    this.queueIndex = 0;
    this.elapsed = 0;
    this.skipActiveFadeIn = hasTransition;
    if (opts?.loop !== undefined) {
      this.loop = opts.loop;
    }
    this.stopFadeFrom = null;
    this.stopFadeElapsed = 0;
    this.stopFadeDrivesEyes = false;
    this.stopFadeDrivesBreath = false;
  }

  public setLoop(loop: boolean): void {
    this.loop = loop;
  }

  public stop(): void {
    if (!this.playing && !this.stopFadeFrom) {
      this.clearAllState();
      return;
    }

    if (this.playing && this.lastOutputParams) {
      const currentClip = this.activeClipId ? this.clips.get(this.activeClipId) ?? null : null;
      this.stopFadeFrom = { ...this.lastOutputParams };
      this.stopFadeElapsed = 0;
      this.stopFadeDrivesEyes =
        (currentClip ? this.clipDrivesEyes(currentClip) : false) ||
        (this.outgoingClip ? this.clipDrivesEyes(this.outgoingClip) : false) ||
        this.outgoingSnapshotDrivesEyes;
      this.stopFadeDrivesBreath =
        (currentClip ? this.clipDrivesBreath(currentClip) : false) ||
        (this.outgoingClip ? this.clipDrivesBreath(this.outgoingClip) : false) ||
        this.outgoingSnapshotDrivesBreath;
    }

    this.playing = false;
    this.activeClipId = null;
    this.queueIds = [];
    this.queueIndex = 0;
    this.elapsed = 0;
    this.skipActiveFadeIn = false;
    this.outgoingClip = null;
    this.outgoingElapsed = 0;
    this.outgoingSnapshot = null;
    this.outgoingSnapshotDrivesEyes = false;
    this.outgoingSnapshotDrivesBreath = false;
    this.crossfadeElapsed = 0;
    this.crossfadeDuration = 0;
  }

  public isPlaying(): boolean {
    return this.playing;
  }

  public registerClip(clip: MotionClip): void {
    this.clips.set(clip.id, clip);
  }

  public getState(): MotionPlaybackState {
    const clip = this.activeClipId ? this.clips.get(this.activeClipId) ?? null : null;
    const progress =
      this.playing && clip && clip.duration > 0
        ? clamp(this.elapsed / clip.duration, 0, 1)
        : 0;

    return {
      playing: this.playing,
      activeClipId: this.activeClipId,
      queueIds: [...this.queueIds],
      queueIndex: this.queueIndex,
      progress,
      loop: this.loop,
    };
  }

  public apply(dt: number, baseParams: ParamValues): MotionApplyResult {
    const safeDt = Math.max(0, Math.min(Number.isFinite(dt) ? dt : 0, 0.1));

    // 1. Graceful stop fade-out back toward baseParams
    if (!this.playing) {
      if (this.stopFadeFrom) {
        this.stopFadeElapsed += safeDt;
        const progress = clamp(this.stopFadeElapsed / STOP_FADE_DURATION, 0, 1);
        const keepWeight = 1 - smoothstep(progress);

        const out = { ...baseParams };
        for (const id of ALL_PARAM_IDS) {
          const blended = baseParams[id] + (this.stopFadeFrom[id] - baseParams[id]) * keepWeight;
          out[id] = clampParam(id, blended);
        }

        const drivesEyes = this.stopFadeDrivesEyes && keepWeight > 0.01;
        const drivesBreath = this.stopFadeDrivesBreath && keepWeight > 0.01;
        this.lastOutputParams = { ...out };

        if (progress >= 1) {
          this.stopFadeFrom = null;
          this.stopFadeElapsed = 0;
          this.stopFadeDrivesEyes = false;
          this.stopFadeDrivesBreath = false;
          this.lastOutputParams = null;
          return {
            params: out,
            active: false,
            drivesEyes: false,
            drivesBreath: false,
            state: this.getState(),
          };
        }

        return {
          params: out,
          active: true,
          drivesEyes,
          drivesBreath,
          state: this.getState(),
        };
      }

      return {
        params: { ...baseParams },
        active: false,
        drivesEyes: false,
        drivesBreath: false,
        state: this.getState(),
      };
    }

    // 2. Active playback
    let activeClip = this.activeClipId ? this.clips.get(this.activeClipId) ?? null : null;
    if (!activeClip) {
      this.clearAllState();
      return {
        params: { ...baseParams },
        active: false,
        drivesEyes: false,
        drivesBreath: false,
        state: this.getState(),
      };
    }

    this.elapsed += safeDt;

    if (this.outgoingClip || this.outgoingSnapshot) {
      if (this.outgoingClip) {
        this.outgoingElapsed += safeDt;
      }
      this.crossfadeElapsed += safeDt;
      if (this.crossfadeElapsed >= this.crossfadeDuration) {
        this.outgoingClip = null;
        this.outgoingElapsed = 0;
        this.outgoingSnapshot = null;
        this.outgoingSnapshotDrivesEyes = false;
        this.outgoingSnapshotDrivesBreath = false;
        this.crossfadeElapsed = 0;
        this.crossfadeDuration = 0;
      }
    }

    // Check queue advance / loop / completion
    const hasNextInQueue = this.queueIndex + 1 < this.queueIds.length;
    const willContinue = hasNextInQueue || this.loop;

    if (willContinue) {
      const nextIndex = hasNextInQueue ? this.queueIndex + 1 : 0;
      const nextClipId = this.queueIds[nextIndex];
      const nextClip = this.clips.get(nextClipId) ?? null;

      if (nextClip) {
        const isMultiClipAdvance = this.queueIds.length > 1;
        const overlap = isMultiClipAdvance
          ? Math.min(MAX_QUEUE_OVERLAP, activeClip.fadeOut * 0.6, nextClip.fadeIn * 0.85)
          : 0;
        const switchAt = Math.max(0.05, activeClip.duration - overlap);

        if (this.elapsed >= switchAt) {
          const overflow = Math.max(0, this.elapsed - switchAt);
          this.outgoingClip = activeClip;
          this.outgoingElapsed = this.elapsed;
          this.outgoingSnapshot = null;
          this.outgoingSnapshotDrivesEyes = false;
          this.outgoingSnapshotDrivesBreath = false;
          this.crossfadeElapsed = 0;
          this.crossfadeDuration = isMultiClipAdvance
            ? Math.max(0.12, overlap)
            : Math.min(0.12, nextClip.fadeIn);

          this.queueIndex = nextIndex;
          this.activeClipId = nextClipId;
          this.elapsed = overflow;
          this.skipActiveFadeIn = true;
          activeClip = nextClip;
        }
      }
    } else if (this.elapsed >= activeClip.duration) {
      // Final clip completed cleanly; return to idle
      this.clearAllState();
      return {
        params: { ...baseParams },
        active: false,
        drivesEyes: false,
        drivesBreath: false,
        state: this.getState(),
      };
    }

    const willHaveNextAfterThis = this.queueIndex + 1 < this.queueIds.length || this.loop;
    const isCrossfading =
      (this.outgoingClip !== null || this.outgoingSnapshot !== null) && this.crossfadeDuration > 0;

    // Evaluate active clip pose (never re-enable fadeIn once clip entered via crossfade)
    const activeParams = this.evaluateClip(
      activeClip,
      this.elapsed,
      baseParams,
      !this.skipActiveFadeIn,
      !willHaveNextAfterThis
    );

    let finalParams: ParamValues;
    let drivesEyes = this.clipDrivesEyes(activeClip);
    let drivesBreath = this.clipDrivesBreath(activeClip);

    if (isCrossfading && (this.outgoingClip || this.outgoingSnapshot)) {
      const blendT = smoothstep(this.crossfadeElapsed / this.crossfadeDuration);
      const outgoingParams = this.outgoingSnapshot
        ? this.outgoingSnapshot
        : this.evaluateClip(
            this.outgoingClip!,
            Math.min(this.outgoingElapsed, this.outgoingClip!.duration),
            baseParams,
            false,
            false
          );

      finalParams = { ...baseParams };
      for (const id of ALL_PARAM_IDS) {
        const blended = outgoingParams[id] + (activeParams[id] - outgoingParams[id]) * blendT;
        finalParams[id] = clampParam(id, blended);
      }

      if (blendT < 0.99) {
        const outgoingEyes = this.outgoingSnapshot
          ? this.outgoingSnapshotDrivesEyes
          : this.clipDrivesEyes(this.outgoingClip!);
        const outgoingBreath = this.outgoingSnapshot
          ? this.outgoingSnapshotDrivesBreath
          : this.clipDrivesBreath(this.outgoingClip!);
        if (outgoingEyes) drivesEyes = true;
        if (outgoingBreath) drivesBreath = true;
      }
    } else {
      finalParams = activeParams;
    }

    this.lastOutputParams = { ...finalParams };

    return {
      params: finalParams,
      active: true,
      drivesEyes,
      drivesBreath,
      state: this.getState(),
    };
  }

  private captureOutgoingForTransition(nextClip: MotionClip): boolean {
    if (this.lastOutputParams && (this.playing || this.stopFadeFrom !== null)) {
      const currentClip = this.activeClipId ? this.clips.get(this.activeClipId) ?? null : null;
      this.outgoingSnapshot = { ...this.lastOutputParams };
      this.outgoingSnapshotDrivesEyes =
        (currentClip ? this.clipDrivesEyes(currentClip) : false) ||
        (this.outgoingClip ? this.clipDrivesEyes(this.outgoingClip) : false) ||
        this.outgoingSnapshotDrivesEyes ||
        this.stopFadeDrivesEyes;
      this.outgoingSnapshotDrivesBreath =
        (currentClip ? this.clipDrivesBreath(currentClip) : false) ||
        (this.outgoingClip ? this.clipDrivesBreath(this.outgoingClip) : false) ||
        this.outgoingSnapshotDrivesBreath ||
        this.stopFadeDrivesBreath;
      this.outgoingClip = null;
      this.outgoingElapsed = 0;
      this.crossfadeElapsed = 0;
      this.crossfadeDuration = Math.min(
        INTERRUPT_CROSSFADE_DURATION,
        Math.max(0.10, nextClip.fadeIn)
      );
      return true;
    }

    this.outgoingClip = null;
    this.outgoingElapsed = 0;
    this.outgoingSnapshot = null;
    this.outgoingSnapshotDrivesEyes = false;
    this.outgoingSnapshotDrivesBreath = false;
    this.crossfadeElapsed = 0;
    this.crossfadeDuration = 0;
    return false;
  }

  private evaluateClip(
    clip: MotionClip,
    t: number,
    baseParams: ParamValues,
    applyFadeIn: boolean,
    applyFadeOut: boolean
  ): ParamValues {
    const clampedT = clamp(t, 0, clip.duration);

    let envelope = 1;
    if (applyFadeIn && clip.fadeIn > 0 && clampedT < clip.fadeIn) {
      envelope *= smoothstep(clampedT / clip.fadeIn);
    }
    if (applyFadeOut && clip.fadeOut > 0 && clampedT > clip.duration - clip.fadeOut) {
      envelope *= smoothstep((clip.duration - clampedT) / clip.fadeOut);
    }

    const out = { ...baseParams };
    for (const tr of clip.tracks) {
      const sampled =
        tr.cubismSegments && tr.cubismSegments.length > 0
          ? evaluateCubismSegments(tr.cubismSegments, clampedT)
          : sampleKeyframes(tr.keyframes, clampedT);

      let trackEnv = envelope;
      if (tr.fadeIn !== undefined || tr.fadeOut !== undefined) {
        const fi = tr.fadeIn ?? clip.fadeIn;
        const fo = tr.fadeOut ?? clip.fadeOut;
        trackEnv = 1;
        if (applyFadeIn && fi > 0 && clampedT < fi) {
          trackEnv *= smoothstep(clampedT / fi);
        }
        if (applyFadeOut && fo > 0 && clampedT > clip.duration - fo) {
          trackEnv *= smoothstep((clip.duration - clampedT) / fo);
        }
      }

      const base = out[tr.param];
      const nextValue =
        tr.mode === 'add'
          ? base + sampled * trackEnv
          : base + (sampled - base) * trackEnv;
      out[tr.param] = clampParam(tr.param, nextValue);
    }
    return out;
  }

  private clipDrivesEyes(clip: MotionClip): boolean {
    for (const tr of clip.tracks) {
      if (EYE_DRIVEN_PARAMS.has(tr.param)) {
        return true;
      }
    }
    return false;
  }

  private clipDrivesBreath(clip: MotionClip): boolean {
    for (const tr of clip.tracks) {
      if (tr.param === 'ParamBreath') {
        return true;
      }
    }
    return false;
  }

  private clearAllState(): void {
    this.playing = false;
    this.activeClipId = null;
    this.queueIds = [];
    this.queueIndex = 0;
    this.elapsed = 0;
    this.skipActiveFadeIn = false;
    this.outgoingClip = null;
    this.outgoingElapsed = 0;
    this.outgoingSnapshot = null;
    this.outgoingSnapshotDrivesEyes = false;
    this.outgoingSnapshotDrivesBreath = false;
    this.crossfadeElapsed = 0;
    this.crossfadeDuration = 0;
    this.stopFadeFrom = null;
    this.stopFadeElapsed = 0;
    this.stopFadeDrivesEyes = false;
    this.stopFadeDrivesBreath = false;
    this.lastOutputParams = null;
  }
}
