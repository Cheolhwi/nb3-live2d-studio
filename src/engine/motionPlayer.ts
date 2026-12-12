import {
  PARAM_DEFINITIONS,
  type BoneOverride,
  type BoneOverrideMap,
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

// Only suppress automatic blinking when the active motion explicitly keys eyelid openness
const EYE_DRIVEN_PARAMS: ReadonlySet<ParamId> = new Set<ParamId>([
  'ParamEyeLOpen',
  'ParamEyeROpen',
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
      // Empirical Live2D Cubism Ease-In (0.333, 0.0, 0.667, 0.32): smooth acceleration out of rest
      return solveCubicBezier(u, 0.333, 0.0, 0.667, 0.32);
    case 'easeOut':
      // Empirical Live2D Cubism Ease-Out (0.333, 0.70, 0.667, 1.0): crisp attack, cushioned settle
      return solveCubicBezier(u, 0.333, 0.70, 0.667, 1.0);
    case 'cubicIn':
      // Deeper windup Ease-In (0.333, 0.0, 0.667, 0.18)
      return solveCubicBezier(u, 0.333, 0.0, 0.667, 0.18);
    case 'cubicOut':
      // Snappy impact Ease-Out (0.333, 0.84, 0.667, 1.0)
      return solveCubicBezier(u, 0.333, 0.84, 0.667, 1.0);
    case 'backOut':
      // Gentle cushioned overshoot (~6% peak) matching human keyframe settle without harsh snap
      return solveCubicBezier(u, 0.333, 0.86, 0.667, 1.16);
    case 'smooth':
    case 'easeInOut':
      // Canonical Live2D Cubism Flat-S (0.333, 0.0, 0.667, 1.0) — 71.3% of real human .motion3.json curves!
      // Analytically x(u) = u when x1 = 1/3, x2 = 2/3, giving exact smoothstep 3u^2 - 2u^3 with zero snap/stall.
      return u * u * (3 - 2 * u);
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
//   - Anti-Twinning (staggered asymmetric L/R arms & brows, Hiyori contrapposto)
//   - Natural Live2D Blinks (4f->2f->5f: ~130ms close, 60-70ms exact 0.0 hold, ~165ms reopen)
//   - Clean mouth articulation aligned to webglRenderer swap & pout thresholds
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
      // Head primary Y: brief chin lift -> crisp deep nod #1 -> rebound -> smaller/faster nod #2 -> ~23% overshoot -> 310ms settle
      track('ParamAngleY', [
        kf(0.0, 0),
        kf(0.15, 5.5, 'easeOut'),
        kf(0.40, -21.5, 'cubicOut'),
        kf(0.65, 4.8, 'easeInOut'),
        kf(0.87, -13.0, 'cubicOut'),
        kf(1.09, 3.0, 'easeInOut'),
        kf(1.40, 0, 'smooth'),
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
      // True VOR eye-contact lock (~ -0.028 * AngleY/X) so eyes stay fixed on viewer through dips
      track('ParamEyeBallY', [
        kf(0.0, 0),
        kf(0.15, -0.15, 'easeOut'),
        kf(0.41, 0.58, 'cubicOut'),
        kf(0.66, -0.12, 'easeInOut'),
        kf(0.88, 0.36, 'cubicOut'),
        kf(1.10, -0.08, 'easeInOut'),
        kf(1.38, 0, 'smooth'),
        kf(1.55, 0, 'linear'),
      ]),
      track('ParamEyeBallX', [
        kf(0.0, 0),
        kf(0.18, 0.05, 'easeOut'),
        kf(0.46, -0.10, 'easeInOut'),
        kf(0.92, -0.06, 'smooth'),
        kf(1.34, 0, 'smooth'),
        kf(1.55, 0, 'linear'),
      ]),
      // Strictly synced Live2D 4f->2f->5f blink (130ms close, 70ms exact 0.0 hold, 170ms reopen) across nod #1
      track('ParamEyeLOpen', [
        kf(0.0, 1.0),
        kf(0.15, 1.0, 'linear'),
        kf(0.28, 0.0, 'easeInOut'),
        kf(0.35, 0.0, 'linear'),
        kf(0.52, 0.88, 'easeOut'),
        kf(0.96, 0.92, 'smooth'),
        kf(1.38, 1.0, 'smooth'),
        kf(1.55, 1.0, 'linear'),
      ]),
      track('ParamEyeROpen', [
        kf(0.0, 1.0),
        kf(0.15, 1.0, 'linear'),
        kf(0.28, 0.0, 'easeInOut'),
        kf(0.35, 0.0, 'linear'),
        kf(0.52, 0.88, 'easeOut'),
        kf(0.96, 0.92, 'smooth'),
        kf(1.38, 1.0, 'smooth'),
        kf(1.55, 1.0, 'linear'),
      ]),
      // Soft eye-smile peaking right as eyes reopen from blink
      track('ParamEyeLSmile', [
        kf(0.0, 0),
        kf(0.28, 0.22, 'easeIn'),
        kf(0.50, 0.68, 'cubicOut'),
        kf(0.98, 0.58, 'smooth'),
        kf(1.44, 0, 'smooth'),
        kf(1.55, 0, 'linear'),
      ]),
      track('ParamEyeRSmile', [
        kf(0.0, 0),
        kf(0.30, 0.20, 'easeIn'),
        kf(0.52, 0.65, 'cubicOut'),
        kf(1.00, 0.55, 'smooth'),
        kf(1.46, 0, 'smooth'),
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
      // Clean warm closed smile (explicitly lock open/funnel/pucker at 0 for zero boundary jitter)
      track('ParamMouthForm', [
        kf(0.0, 0.25),
        kf(0.16, 0.42, 'easeOut'),
        kf(0.46, 0.86, 'easeInOut'),
        kf(0.96, 0.78, 'smooth'),
        kf(1.44, 0.25, 'smooth'),
        kf(1.55, 0.25, 'linear'),
      ]),
      track('ParamMouthOpenY', [kf(0.0, 0), kf(1.55, 0, 'linear')]),
      track('ParamMouthFunnel', [kf(0.0, 0), kf(1.55, 0, 'linear')]),
      track('ParamMouthPucker', [kf(0.0, 0), kf(1.55, 0, 'linear')]),
      track('ParamCheek', [
        kf(0.0, 0.22),
        kf(0.48, 0.46, 'easeOut'),
        kf(1.12, 0.40, 'smooth'),
        kf(1.48, 0.22, 'smooth'),
        kf(1.55, 0.22, 'linear'),
      ]),
      // Torso lags +75-80ms behind head with matching recovery settle & -0.35x contrapposto roll
      track('ParamBodyAngleY', [
        kf(0.0, 0),
        kf(0.22, 1.4, 'easeOut'),
        kf(0.48, -3.6, 'cubicOut'),
        kf(0.73, 0.7, 'easeInOut'),
        kf(0.95, -2.2, 'cubicOut'),
        kf(1.17, 0.8, 'easeInOut'),
        kf(1.42, 0, 'smooth'),
        kf(1.55, 0, 'linear'),
      ]),
      track('ParamBodyAngleZ', [
        kf(0.0, 0),
        kf(0.25, 0.6, 'easeOut'),
        kf(0.52, -1.8, 'easeInOut'),
        kf(0.78, -0.5, 'smooth'),
        kf(1.00, -1.3, 'easeInOut'),
        kf(1.40, 0, 'smooth'),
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
      // Subtle asymmetric arm + soft elbow response
      track('ParamArmL', [
        kf(0.0, 0),
        kf(0.54, -0.09, 'easeInOut'),
        kf(1.02, -0.05, 'smooth'),
        kf(1.38, 0, 'smooth'),
        kf(1.55, 0, 'linear'),
      ]),
      track('ParamArmR', [
        kf(0.0, 0),
        kf(0.60, -0.12, 'easeInOut'),
        kf(1.08, -0.06, 'smooth'),
        kf(1.42, 0, 'smooth'),
        kf(1.55, 0, 'linear'),
      ]),
      track('ParamArmLBend', [
        kf(0.0, 0),
        kf(0.60, 0.06, 'easeInOut'),
        kf(1.08, 0.03, 'smooth'),
        kf(1.42, 0, 'smooth'),
        kf(1.55, 0, 'linear'),
      ]),
      track('ParamArmRBend', [
        kf(0.0, 0),
        kf(0.66, 0.08, 'easeInOut'),
        kf(1.12, 0.04, 'smooth'),
        kf(1.46, 0, 'smooth'),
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
      // True VOR eye-contact lock (~ -0.028 * AngleX, 0..-10ms lead)
      track('ParamEyeBallX', [
        kf(0.0, 0),
        kf(0.13, -0.14, 'easeIn'),
        kf(0.36, 0.62, 'cubicOut'),
        kf(0.63, -0.54, 'easeInOut'),
        kf(0.90, 0.36, 'easeInOut'),
        kf(1.15, -0.12, 'smooth'),
        kf(1.44, 0, 'smooth'),
        kf(1.75, 0, 'linear'),
      ]),
      // Decaying asymmetric swings: wind-up +4.5 -> -22 -> +19 -> -12.5 -> +4.2 -> 310ms Flat-S settle
      track('ParamAngleX', [
        kf(0.0, 0),
        kf(0.14, 4.5, 'easeIn'),
        kf(0.37, -22.0, 'cubicOut'),
        kf(0.64, 19.0, 'easeInOut'),
        kf(0.91, -12.5, 'easeInOut'),
        kf(1.15, 4.2, 'smooth'),
        kf(1.46, 0, 'smooth'),
        kf(1.75, 0, 'linear'),
      ]),
      // Shallow U-arc on AngleY dipping precisely at actual AngleX = 0 center crossings
      track('ParamAngleY', [
        kf(0.0, 0),
        kf(0.14, 1.6, 'easeOut'),
        kf(0.20, -3.4, 'easeInOut'),
        kf(0.37, 1.2, 'easeOut'),
        kf(0.51, -3.8, 'easeInOut'),
        kf(0.64, 0.8, 'easeOut'),
        kf(0.79, -3.0, 'easeInOut'),
        kf(0.91, 0.5, 'easeOut'),
        kf(1.06, -1.6, 'smooth'),
        kf(1.42, 0, 'smooth'),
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
      // Strictly synced 4f->2f->5f blinks completely outside fadeIn (0.14) and fadeOut (1.45)
      track('ParamEyeLOpen', [
        kf(0.0, 1.0),
        kf(0.14, 1.0, 'linear'),
        kf(0.27, 0.0, 'easeInOut'),
        kf(0.33, 0.0, 'linear'),
        kf(0.50, 0.88, 'easeOut'),
        kf(1.04, 0.90, 'linear'),
        kf(1.17, 0.0, 'easeInOut'),
        kf(1.24, 0.0, 'linear'),
        kf(1.41, 1.0, 'easeOut'),
        kf(1.75, 1.0, 'linear'),
      ]),
      track('ParamEyeROpen', [
        kf(0.0, 1.0),
        kf(0.14, 1.0, 'linear'),
        kf(0.27, 0.0, 'easeInOut'),
        kf(0.33, 0.0, 'linear'),
        kf(0.50, 0.88, 'easeOut'),
        kf(1.04, 0.90, 'linear'),
        kf(1.17, 0.0, 'easeInOut'),
        kf(1.24, 0.0, 'linear'),
        kf(1.41, 1.0, 'easeOut'),
        kf(1.75, 1.0, 'linear'),
      ]),
      // Distinct furrowed refusal brows (staggered 30ms) + BrowForm knit
      track('ParamBrowLY', [
        kf(0.0, 0),
        kf(0.18, -0.38, 'easeOut'),
        kf(1.00, -0.30, 'smooth'),
        kf(1.46, 0, 'smooth'),
        kf(1.75, 0, 'linear'),
      ]),
      track('ParamBrowRY', [
        kf(0.0, 0),
        kf(0.21, -0.32, 'easeOut'),
        kf(1.03, -0.25, 'smooth'),
        kf(1.48, 0, 'smooth'),
        kf(1.75, 0, 'linear'),
      ]),
      track('ParamBrowLAngle', [
        kf(0.0, 0),
        kf(0.20, -0.56, 'easeOut'),
        kf(1.02, -0.44, 'smooth'),
        kf(1.48, 0, 'smooth'),
        kf(1.75, 0, 'linear'),
      ]),
      track('ParamBrowRAngle', [
        kf(0.0, 0),
        kf(0.23, -0.48, 'easeOut'),
        kf(1.05, -0.38, 'smooth'),
        kf(1.50, 0, 'smooth'),
        kf(1.75, 0, 'linear'),
      ]),
      track('ParamBrowLForm', [
        kf(0.0, 0),
        kf(0.20, -0.36, 'easeOut'),
        kf(1.02, -0.28, 'smooth'),
        kf(1.46, 0, 'smooth'),
        kf(1.75, 0, 'linear'),
      ]),
      track('ParamBrowRForm', [
        kf(0.0, 0),
        kf(0.23, -0.32, 'easeOut'),
        kf(1.05, -0.24, 'smooth'),
        kf(1.48, 0, 'smooth'),
        kf(1.75, 0, 'linear'),
      ]),
      // Crisp closed frown (lock MouthOpenY/Funnel at 0; keep Pucker well below 0.35 poutDrive threshold)
      track('ParamMouthOpenY', [kf(0.0, 0), kf(1.75, 0, 'linear')]),
      track('ParamMouthFunnel', [kf(0.0, 0), kf(1.75, 0, 'linear')]),
      track('ParamMouthForm', [
        kf(0.0, 0.25),
        kf(0.20, -0.55, 'easeOut'),
        kf(1.00, -0.52, 'smooth'),
        kf(1.24, -0.34, 'smooth'),
        kf(1.56, 0.25, 'smooth'),
        kf(1.75, 0.25, 'linear'),
      ]),
      track('ParamMouthPucker', [
        kf(0.0, 0),
        kf(0.24, 0.20, 'easeOut'),
        kf(1.02, 0.14, 'smooth'),
        kf(1.46, 0, 'smooth'),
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
      // Counter-body sway lagged +100ms with -0.36x contrapposto roll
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
        kf(1.03, -1.2, 'smooth'),
        kf(1.28, 0.4, 'smooth'),
        kf(1.52, 0, 'smooth'),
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

  // 3. WAVE — Greeting (~3.40s, calibrated to rice_mtn_01 / hiyori_m06 empirical timings)
  {
    id: 'wave',
    name: 'Wave',
    nameZh: '挥手打招呼',
    description: '轻沉蓄力左倾 → 柔顺连贯抬臂（~485ms Flat-S）→ 前臂滞后渐慢三拍自然挥手 → 缓冲重力缓落（~635ms）配暖心笑眼',
    duration: 3.40,
    fadeIn: 0.18,
    fadeOut: 0.28,
    tracks: [
      // Weight-driven playful bob synced to raise & decelerating wave beats
      track('ParamBodyOffsetY', [
        kf(0.0, 0),
        kf(0.18, -0.14, 'easeInOut'),
        kf(0.88, 0.14, 'easeInOut'),
        kf(1.18, 0.06, 'easeInOut'),
        kf(1.49, 0.13, 'easeInOut'),
        kf(1.82, 0.05, 'easeInOut'),
        kf(2.18, 0.10, 'smooth'),
        kf(3.08, -0.03, 'smooth'),
        kf(3.26, 0, 'smooth'),
        kf(3.40, 0, 'linear'),
      ]),
      track('ParamBodyAngleY', [
        kf(0.0, 0),
        kf(0.18, -2.2, 'easeInOut'),
        kf(0.90, 2.8, 'easeInOut'),
        kf(2.20, 2.0, 'smooth'),
        kf(3.10, 0, 'smooth'),
        kf(3.40, 0, 'linear'),
      ]),
      // Hiyori contrapposto (~ -0.35 * AngleZ) without over-leaning torso
      track('ParamBodyAngleZ', [
        kf(0.0, 0),
        kf(0.18, 0.8, 'easeIn'),
        kf(0.90, -3.8, 'easeInOut'),
        kf(1.20, -4.2, 'easeInOut'),
        kf(1.51, -2.9, 'easeInOut'),
        kf(1.84, -3.7, 'easeInOut'),
        kf(2.20, -2.6, 'smooth'),
        kf(3.10, 0.8, 'smooth'),
        kf(3.28, 0, 'smooth'),
        kf(3.40, 0, 'linear'),
      ]),
      track('ParamBodyAngleX', [
        kf(0.0, 0),
        kf(0.92, -3.5, 'easeInOut'),
        kf(2.22, -2.8, 'smooth'),
        kf(3.10, 0, 'smooth'),
        kf(3.40, 0, 'linear'),
      ]),
      // Contrapposto happy head tilt right (lags slightly behind arm raise)
      track('ParamAngleZ', [
        kf(0.0, 0),
        kf(0.22, -2.0, 'easeIn'),
        kf(0.96, 10.6, 'easeInOut'),
        kf(1.26, 11.8, 'easeInOut'),
        kf(1.56, 8.2, 'easeInOut'),
        kf(1.89, 10.4, 'easeInOut'),
        kf(2.24, 7.6, 'smooth'),
        kf(3.10, -1.6, 'smooth'),
        kf(3.28, 0, 'smooth'),
        kf(3.40, 0, 'linear'),
      ]),
      track('ParamAngleX', [
        kf(0.0, 0),
        kf(0.96, -6.4, 'easeInOut'),
        kf(1.60, -5.2, 'smooth'),
        kf(2.24, -6.0, 'smooth'),
        kf(3.12, 0, 'smooth'),
        kf(3.40, 0, 'linear'),
      ]),
      track('ParamAngleY', [
        kf(0.0, 0),
        kf(0.22, -2.5, 'easeIn'),
        kf(0.96, 4.2, 'easeInOut'),
        kf(1.56, 3.0, 'smooth'),
        kf(2.22, 3.6, 'smooth'),
        kf(3.10, 0, 'smooth'),
        kf(3.40, 0, 'linear'),
      ]),
      // Right upper arm: anticipation dip -> smooth Flat-S 500ms raise (0 -> 0.56, ~36 deg outward/upward)
      // -> gentle counter-rock (0.56 <-> 0.48) during wave -> cushioned ~640ms lower slightly trailing forearm unfold
      track('ParamArmR', [
        kf(0.0, 0),
        kf(0.16, -0.06, 'easeIn'),
        kf(0.66, 0.56, 'easeInOut'),
        kf(1.00, 0.48, 'easeInOut'),
        kf(1.30, 0.56, 'easeInOut'),
        kf(1.63, 0.48, 'easeInOut'),
        kf(2.01, 0.55, 'easeInOut'),
        kf(2.44, 0.50, 'smooth'),
        kf(3.08, -0.04, 'easeInOut'),
        kf(3.26, 0, 'smooth'),
        kf(3.40, 0, 'linear'),
      ]),
      // Right forearm: 500ms lift to cheek height (0 -> 0.88, ~100 deg) -> decelerating elbow wave beats
      // (0.88 -> 0.66 -> 0.96 -> 0.68 -> 0.92 -> 0.72, 300->300->333->383ms) -> 633ms cushioned unfold ahead of upper arm
      track('ParamArmRBend', [
        kf(0.0, 0),
        kf(0.22, -0.05, 'easeIn'),
        kf(0.72, 0.88, 'easeInOut'),
        kf(1.02, 0.66, 'easeInOut'),
        kf(1.32, 0.96, 'easeInOut'),
        kf(1.653, 0.68, 'easeInOut'),
        kf(2.036, 0.92, 'easeInOut'),
        kf(2.41, 0.72, 'easeInOut'),
        kf(3.043, -0.03, 'easeInOut'),
        kf(3.22, 0, 'smooth'),
        kf(3.40, 0, 'linear'),
      ]),
      // Left arm gentle asymmetric counterbalance (stays strictly below open-palm flip threshold)
      track('ParamArmL', [
        kf(0.0, 0),
        kf(0.26, -0.04, 'easeIn'),
        kf(0.78, 0.14, 'easeInOut'),
        kf(1.60, 0.10, 'smooth'),
        kf(2.38, 0.13, 'smooth'),
        kf(3.12, 0, 'smooth'),
        kf(3.40, 0, 'linear'),
      ]),
      track('ParamArmLBend', [
        kf(0.0, 0),
        kf(0.86, 0.20, 'easeInOut'),
        kf(2.42, 0.14, 'smooth'),
        kf(3.18, 0, 'smooth'),
        kf(3.40, 0, 'linear'),
      ]),
      // VOR gaze lock (-0.03 * AngleX/Y)
      track('ParamEyeBallX', [
        kf(0.0, 0),
        kf(0.94, 0.20, 'easeInOut'),
        kf(1.60, 0.16, 'smooth'),
        kf(2.22, 0.18, 'smooth'),
        kf(3.10, 0, 'smooth'),
        kf(3.40, 0, 'linear'),
      ]),
      track('ParamEyeBallY', [
        kf(0.0, 0),
        kf(0.22, 0.07, 'easeIn'),
        kf(0.94, -0.13, 'easeInOut'),
        kf(1.56, -0.09, 'smooth'),
        kf(2.20, -0.11, 'smooth'),
        kf(3.10, 0, 'smooth'),
        kf(3.40, 0, 'linear'),
      ]),
      // Strictly synced 4f->2f->5f blink (130ms -> 70ms -> 170ms) on arm-lower transition, before fadeOut (3.12)
      track('ParamEyeLOpen', [
        kf(0.0, 1.0),
        kf(0.70, 0.90, 'easeOut'),
        kf(2.48, 0.90, 'linear'),
        kf(2.61, 0.0, 'easeInOut'),
        kf(2.68, 0.0, 'linear'),
        kf(2.85, 1.0, 'easeOut'),
        kf(3.40, 1.0, 'linear'),
      ]),
      track('ParamEyeROpen', [
        kf(0.0, 1.0),
        kf(0.70, 0.90, 'easeOut'),
        kf(2.48, 0.90, 'linear'),
        kf(2.61, 0.0, 'easeInOut'),
        kf(2.68, 0.0, 'linear'),
        kf(2.85, 1.0, 'easeOut'),
        kf(3.40, 1.0, 'linear'),
      ]),
      track('ParamEyeLSmile', [
        kf(0.0, 0),
        kf(0.60, 0.80, 'easeInOut'),
        kf(2.26, 0.72, 'smooth'),
        kf(3.16, 0, 'smooth'),
        kf(3.40, 0, 'linear'),
      ]),
      track('ParamEyeRSmile', [
        kf(0.0, 0),
        kf(0.63, 0.75, 'easeInOut'),
        kf(2.28, 0.68, 'smooth'),
        kf(3.18, 0, 'smooth'),
        kf(3.40, 0, 'linear'),
      ]),
      track('ParamEyeStarry', [
        kf(0.0, 0),
        kf(0.74, 0.34, 'easeOut'),
        kf(2.24, 0.26, 'smooth'),
        kf(3.12, 0, 'smooth'),
        kf(3.40, 0, 'linear'),
      ]),
      track('ParamBrowLY', [
        kf(0.0, 0),
        kf(0.62, 0.36, 'easeOut'),
        kf(2.24, 0.28, 'smooth'),
        kf(3.12, 0, 'smooth'),
        kf(3.40, 0, 'linear'),
      ]),
      track('ParamBrowRY', [
        kf(0.0, 0),
        kf(0.65, 0.29, 'easeOut'),
        kf(2.27, 0.22, 'smooth'),
        kf(3.14, 0, 'smooth'),
        kf(3.40, 0, 'linear'),
      ]),
      // Cheerful 2-syllable greeting ("Ya-ho!") with crisp closure by 1.90s & bright closed smile hold
      track('ParamMouthForm', [
        kf(0.0, 0.25),
        kf(0.64, 0.94, 'easeInOut'),
        kf(2.10, 0.88, 'smooth'),
        kf(2.64, 0.78, 'smooth'),
        kf(3.24, 0.25, 'smooth'),
        kf(3.40, 0.25, 'linear'),
      ]),
      track('ParamMouthOpenY', [
        kf(0.0, 0),
        kf(0.44, 0, 'linear'),
        kf(0.78, 0.56, 'easeOut'),
        kf(1.18, 0.28, 'easeInOut'),
        kf(1.48, 0.48, 'easeOut'),
        kf(1.90, 0.0, 'easeInOut'),
        kf(3.40, 0.0, 'linear'),
      ]),
      track('ParamMouthFunnel', [kf(0.0, 0), kf(3.40, 0, 'linear')]),
      track('ParamMouthPucker', [kf(0.0, 0), kf(3.40, 0, 'linear')]),
      track('ParamCheek', [
        kf(0.0, 0.22),
        kf(0.70, 0.64, 'easeOut'),
        kf(2.38, 0.56, 'smooth'),
        kf(3.22, 0.22, 'smooth'),
        kf(3.40, 0.22, 'linear'),
      ]),
      track('ParamBreath', [
        kf(0.0, 0.5),
        kf(0.22, 0.82, 'easeOut'),
        kf(1.34, 0.44, 'smooth'),
        kf(2.26, 0.64, 'smooth'),
        kf(3.18, 0.5, 'smooth'),
        kf(3.40, 0.5, 'linear'),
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
    fadeOut: 0.26,
    tracks: [
      // Spinal S-curve: torso leads both descent AND uncurl by +100ms
      track('ParamBodyAngleY', [
        kf(0.0, 0),
        kf(0.22, 2.0, 'easeOut'),
        kf(0.78, -8.8, 'easeInOut'),
        kf(1.16, -9.2, 'smooth'), // Living hold cushion, never dead freeze
        kf(1.86, 1.2, 'smooth'),
        kf(2.14, 0, 'smooth'),
        kf(2.35, 0, 'linear'),
      ]),
      track('ParamBodyOffsetY', [
        kf(0.0, 0),
        kf(0.22, 0.10, 'easeOut'),
        kf(0.80, -0.45, 'easeInOut'),
        kf(1.18, -0.47, 'smooth'),
        kf(1.88, 0.05, 'smooth'),
        kf(2.14, 0, 'smooth'),
        kf(2.35, 0, 'linear'),
      ]),
      // -0.35 * AngleZ contrapposto against AngleZ = +3.2 deg
      track('ParamBodyAngleZ', [
        kf(0.0, 0),
        kf(0.86, -1.1, 'easeInOut'),
        kf(1.24, -1.2, 'smooth'),
        kf(1.98, 0, 'smooth'),
        kf(2.35, 0, 'linear'),
      ]),
      // Head lags +100ms going down AND rising up (crosses upright 0 deg at ~1.88s)
      track('ParamAngleY', [
        kf(0.0, 0),
        kf(0.24, 5.0, 'easeOut'),
        kf(0.88, -23.8, 'easeInOut'),
        kf(1.24, -24.5, 'smooth'),
        kf(1.96, 2.8, 'smooth'),
        kf(2.22, 0, 'smooth'),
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
      // Arms tuck politely inward with soft natural positive elbow relaxation (zero backward hyperextension)
      track('ParamArmL', [
        kf(0.0, 0),
        kf(0.24, 0.04, 'easeOut'),
        kf(0.84, -0.18, 'easeInOut'),
        kf(1.20, -0.20, 'smooth'),
        kf(1.94, 0.03, 'smooth'),
        kf(2.20, 0, 'smooth'),
        kf(2.35, 0, 'linear'),
      ]),
      track('ParamArmR', [
        kf(0.0, 0),
        kf(0.28, 0.04, 'easeOut'),
        kf(0.88, -0.20, 'easeInOut'),
        kf(1.24, -0.22, 'smooth'),
        kf(1.98, 0.03, 'smooth'),
        kf(2.22, 0, 'smooth'),
        kf(2.35, 0, 'linear'),
      ]),
      track('ParamArmLBend', [
        kf(0.0, 0),
        kf(0.92, 0.14, 'easeInOut'),
        kf(1.28, 0.16, 'smooth'),
        kf(2.02, 0.02, 'smooth'),
        kf(2.24, 0, 'smooth'),
        kf(2.35, 0, 'linear'),
      ]),
      track('ParamArmRBend', [
        kf(0.0, 0),
        kf(0.96, 0.16, 'easeInOut'),
        kf(1.32, 0.18, 'smooth'),
        kf(2.06, 0.02, 'smooth'),
        kf(2.26, 0, 'smooth'),
        kf(2.35, 0, 'linear'),
      ]),
      // Strictly synced natori_mtn_04 cadence: close +220ms after bow starts, reopen ~110ms before upright
      track('ParamEyeLOpen', [
        kf(0.0, 1.0),
        kf(0.46, 1.0, 'linear'),
        kf(0.72, 0.0, 'easeInOut'),
        kf(1.50, 0.0, 'linear'),
        kf(1.77, 1.0, 'easeOut'),
        kf(2.35, 1.0, 'linear'),
      ]),
      track('ParamEyeROpen', [
        kf(0.0, 1.0),
        kf(0.46, 1.0, 'linear'),
        kf(0.72, 0.0, 'easeInOut'),
        kf(1.50, 0.0, 'linear'),
        kf(1.77, 1.0, 'easeOut'),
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
      // In-phase polite downward gaze smoothly re-locking on camera as eyes reopen
      track('ParamEyeBallY', [
        kf(0.0, 0),
        kf(0.24, 0.08, 'easeOut'),
        kf(0.72, -0.45, 'easeInOut'),
        kf(1.50, -0.35, 'smooth'),
        kf(1.84, 0.02, 'easeOut'),
        kf(2.12, 0, 'smooth'),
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
      // Warm courteous closed smile throughout (explicitly lock open/funnel/pucker at 0)
      track('ParamMouthForm', [
        kf(0.0, 0.25),
        kf(0.34, 0.68, 'easeOut'),
        kf(1.30, 0.64, 'smooth'),
        kf(1.86, 0.82, 'easeInOut'),
        kf(2.26, 0.25, 'smooth'),
        kf(2.35, 0.25, 'linear'),
      ]),
      track('ParamMouthOpenY', [kf(0.0, 0), kf(2.35, 0, 'linear')]),
      track('ParamMouthFunnel', [kf(0.0, 0), kf(2.35, 0, 'linear')]),
      track('ParamMouthPucker', [kf(0.0, 0), kf(2.35, 0, 'linear')]),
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

  // 5. JUMP — Joyful Double Hop (~2.40s, calibrated to hiyori_m08 arm-lead launch & landing cushion)
  {
    id: 'jump',
    name: 'Joyful Jump',
    nameZh: '开心蹦跳',
    description: '170ms 深蹲蓄力 → 双臂领先头部 130ms 爆发高举（~270ms Flat-S）配高跳与滞后前臂甩动 + 星星眼大笑 → 缓冲落地轻跳再收势',
    duration: 2.40,
    fadeIn: 0.12,
    fadeOut: 0.24,
    tracks: [
      // Bouncing-ball spacing: anticipation crouch (-0.40) -> explosive hop (+0.95, +40ms behind arm) -> squash -> hop #2 (+0.58) -> elastic settle
      track('ParamBodyOffsetY', [
        kf(0.0, 0),
        kf(0.20, -0.40, 'easeInOut'),
        kf(0.66, 0.95, 'easeOut'),
        kf(0.78, 0.90, 'easeIn'),
        kf(1.10, -0.26, 'cubicIn'),
        kf(1.18, -0.28, 'easeOut'),
        kf(1.52, 0.58, 'easeOut'),
        kf(1.62, 0.53, 'easeIn'),
        kf(1.92, -0.14, 'cubicIn'),
        kf(2.08, 0.06, 'easeOut'),
        kf(2.24, 0, 'smooth'),
        kf(2.40, 0, 'linear'),
      ]),
      track('ParamBodyAngleY', [
        kf(0.0, 0),
        kf(0.20, -5.2, 'easeInOut'),
        kf(0.66, 7.2, 'easeOut'),
        kf(1.10, -4.4, 'easeInOut'),
        kf(1.52, 4.4, 'easeOut'),
        kf(1.92, -1.8, 'easeInOut'),
        kf(2.14, 0, 'smooth'),
        kf(2.40, 0, 'linear'),
      ]),
      // Hiyori contrapposto (~ -0.35 * AngleZ) alternating across Hop 1 vs Hop 2
      track('ParamBodyAngleZ', [
        kf(0.0, 0),
        kf(0.20, -1.6, 'easeInOut'),
        kf(0.70, 3.4, 'easeOut'),
        kf(1.12, -1.4, 'easeInOut'),
        kf(1.56, -2.8, 'easeOut'),
        kf(1.96, 0.8, 'smooth'),
        kf(2.18, 0, 'smooth'),
        kf(2.40, 0, 'linear'),
      ]),
      // Head peaks +130ms after arm peak (hiyori_m08 arm-lead hierarchy) and whips down on landing
      track('ParamAngleY', [
        kf(0.0, 0),
        kf(0.24, -9.5, 'easeInOut'),
        kf(0.75, 11.4, 'easeOut'),
        kf(1.16, -8.8, 'easeOut'),
        kf(1.62, 7.2, 'easeOut'),
        kf(1.98, -3.2, 'easeInOut'),
        kf(2.18, 0, 'smooth'),
        kf(2.40, 0, 'linear'),
      ]),
      track('ParamAngleZ', [
        kf(0.0, 0),
        kf(0.24, 3.8, 'easeInOut'),
        kf(0.75, -9.5, 'easeOut'),
        kf(0.86, -7.5, 'smooth'),
        kf(1.16, 3.4, 'easeInOut'),
        kf(1.62, 7.8, 'easeOut'),
        kf(1.72, 6.0, 'smooth'),
        kf(2.02, -1.6, 'smooth'),
        kf(2.20, 0, 'smooth'),
        kf(2.40, 0, 'linear'),
      ]),
      track('ParamAngleX', [
        kf(0.0, 0),
        kf(0.76, -4.5, 'easeOut'),
        kf(1.62, 4.2, 'easeInOut'),
        kf(2.16, 0, 'smooth'),
        kf(2.40, 0, 'linear'),
      ]),
      // True 3-joint jump choreography: crouch (-0.15, Bend 0.22) -> launch (0.78, Bend 0.35, leading head apex by ~60ms)
      // -> landing cushion (0.18) -> secondary hop -> cushioned final settle (0)
      track('ParamArmR', [
        kf(0.0, 0),
        kf(0.18, -0.15, 'easeInOut'),
        kf(0.68, 0.78, 'easeInOut'),
        kf(0.78, 0.74, 'smooth'),
        kf(1.16, 0.18, 'easeInOut'),
        kf(1.55, 0.66, 'easeInOut'),
        kf(1.98, 0.14, 'easeInOut'),
        kf(2.22, 0, 'smooth'),
        kf(2.40, 0, 'linear'),
      ]),
      track('ParamArmL', [
        kf(0.0, 0),
        kf(0.20, -0.15, 'easeInOut'),
        kf(0.70, 0.76, 'easeInOut'),
        kf(0.80, 0.72, 'smooth'),
        kf(1.18, 0.18, 'easeInOut'),
        kf(1.57, 0.68, 'easeInOut'),
        kf(2.00, 0.12, 'easeInOut'),
        kf(2.24, 0, 'smooth'),
        kf(2.40, 0, 'linear'),
      ]),
      // Forearms crouch-flex (0.22) -> open-flight swing (0.35) -> landing cushion (0.18 -> 0)
      track('ParamArmRBend', [
        kf(0.0, 0),
        kf(0.22, 0.22, 'easeInOut'),
        kf(0.74, 0.35, 'easeInOut'),
        kf(1.22, 0.18, 'easeInOut'),
        kf(1.61, 0.32, 'easeInOut'),
        kf(2.04, 0.10, 'easeInOut'),
        kf(2.26, 0, 'smooth'),
        kf(2.40, 0, 'linear'),
      ]),
      track('ParamArmLBend', [
        kf(0.0, 0),
        kf(0.24, 0.22, 'easeInOut'),
        kf(0.76, 0.34, 'easeInOut'),
        kf(1.24, 0.18, 'easeInOut'),
        kf(1.63, 0.33, 'easeInOut'),
        kf(2.06, 0.09, 'easeInOut'),
        kf(2.28, 0, 'smooth'),
        kf(2.40, 0, 'linear'),
      ]),
      // VOR eye-contact lock countering jump head pitch & yaw
      track('ParamEyeBallY', [
        kf(0.0, 0),
        kf(0.24, 0.26, 'easeInOut'),
        kf(0.75, -0.30, 'easeOut'),
        kf(1.16, 0.24, 'easeOut'),
        kf(1.62, -0.20, 'easeOut'),
        kf(1.98, 0.08, 'easeInOut'),
        kf(2.18, 0, 'smooth'),
        kf(2.40, 0, 'linear'),
      ]),
      track('ParamEyeBallX', [
        kf(0.0, 0),
        kf(0.76, 0.13, 'easeOut'),
        kf(1.62, -0.12, 'easeInOut'),
        kf(2.16, 0, 'smooth'),
        kf(2.40, 0, 'linear'),
      ]),
      // Joyful squint in crouch -> wide starry eyes in air -> strictly synced 4f->2f->5f impact blink on Landing #1
      track('ParamEyeLOpen', [
        kf(0.0, 1.0),
        kf(0.20, 0.76, 'easeInOut'),
        kf(0.66, 1.14, 'easeOut'),
        kf(0.98, 1.06, 'linear'),
        kf(1.11, 0.0, 'easeInOut'),
        kf(1.17, 0.0, 'linear'),
        kf(1.33, 1.08, 'easeOut'),
        kf(2.08, 1.0, 'smooth'),
        kf(2.40, 1.0, 'linear'),
      ]),
      track('ParamEyeROpen', [
        kf(0.0, 1.0),
        kf(0.20, 0.76, 'easeInOut'),
        kf(0.66, 1.14, 'easeOut'),
        kf(0.98, 1.06, 'linear'),
        kf(1.11, 0.0, 'easeInOut'),
        kf(1.17, 0.0, 'linear'),
        kf(1.33, 1.08, 'easeOut'),
        kf(2.08, 1.0, 'smooth'),
        kf(2.40, 1.0, 'linear'),
      ]),
      track('ParamEyeLSmile', [
        kf(0.0, 0),
        kf(0.24, 0.48, 'easeOut'),
        kf(0.70, 0.84, 'easeOut'),
        kf(1.64, 0.74, 'smooth'),
        kf(2.20, 0, 'smooth'),
        kf(2.40, 0, 'linear'),
      ]),
      track('ParamEyeRSmile', [
        kf(0.0, 0),
        kf(0.26, 0.45, 'easeOut'),
        kf(0.72, 0.80, 'easeOut'),
        kf(1.66, 0.70, 'smooth'),
        kf(2.22, 0, 'smooth'),
        kf(2.40, 0, 'linear'),
      ]),
      track('ParamEyeStarry', [
        kf(0.0, 0),
        kf(0.50, 0.92, 'easeOut'),
        kf(1.70, 0.78, 'smooth'),
        kf(2.20, 0, 'smooth'),
        kf(2.40, 0, 'linear'),
      ]),
      track('ParamBrowLY', [
        kf(0.0, 0),
        kf(0.20, -0.10, 'easeIn'),
        kf(0.66, 0.62, 'easeOut'),
        kf(1.62, 0.44, 'smooth'),
        kf(2.16, 0, 'smooth'),
        kf(2.40, 0, 'linear'),
      ]),
      track('ParamBrowRY', [
        kf(0.0, 0),
        kf(0.22, -0.08, 'easeIn'),
        kf(0.69, 0.56, 'easeOut'),
        kf(1.65, 0.39, 'smooth'),
        kf(2.18, 0, 'smooth'),
        kf(2.40, 0, 'linear'),
      ]),
      // Crisp joyous open laugh -> clean closure (explicit funnel/pucker = 0)
      track('ParamMouthOpenY', [
        kf(0.0, 0),
        kf(0.22, 0.0, 'linear'),
        kf(0.64, 0.85, 'easeOut'),
        kf(1.14, 0.52, 'easeInOut'),
        kf(1.54, 0.68, 'easeOut'),
        kf(1.92, 0.0, 'easeInOut'),
        kf(2.40, 0.0, 'linear'),
      ]),
      track('ParamMouthForm', [
        kf(0.0, 0.25),
        kf(0.54, 0.92, 'easeOut'),
        kf(1.68, 0.90, 'smooth'),
        kf(2.00, 0.68, 'smooth'),
        kf(2.24, 0.25, 'smooth'),
        kf(2.40, 0.25, 'linear'),
      ]),
      track('ParamMouthFunnel', [kf(0.0, 0), kf(2.40, 0, 'linear')]),
      track('ParamMouthPucker', [kf(0.0, 0), kf(2.40, 0, 'linear')]),
      track('ParamCheek', [
        kf(0.0, 0.22),
        kf(0.66, 0.78, 'easeOut'),
        kf(1.76, 0.64, 'smooth'),
        kf(2.26, 0.22, 'smooth'),
        kf(2.40, 0.22, 'linear'),
      ]),
      track('ParamBreath', [
        kf(0.0, 0.5),
        kf(0.22, 0.90, 'easeOut'),
        kf(1.10, 0.34, 'smooth'),
        kf(1.58, 0.72, 'easeOut'),
        kf(2.16, 0.5, 'smooth'),
        kf(2.40, 0.5, 'linear'),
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
    fadeIn: 0.12,
    fadeOut: 0.30,
    tracks: [
      // Gaze leads aversion, then peeks coyly back at viewer, with mid-hold shy dart & second peek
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
        kf(0.16, -0.38, 'cubicOut'),
        kf(0.78, 0.24, 'easeInOut'),
        kf(1.34, -0.34, 'cubicOut'),
        kf(1.58, 0.22, 'easeInOut'),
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
      // Coy head tilt opposite to body curl (lagged +65ms behind AngleX)
      track('ParamAngleZ', [
        kf(0.0, 0),
        kf(0.78, 12.6, 'easeInOut'),
        kf(1.28, 11.2, 'smooth'),
        kf(1.68, 13.0, 'smooth'),
        kf(1.96, 11.8, 'smooth'),
        kf(2.38, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      // Strictly synced 4f->2f->5f startled blink (outside fadeIn 0.12) + shy mid-hold double flutter-blink (exact 0.0)
      track('ParamEyeLOpen', [
        kf(0.0, 1.0),
        kf(0.12, 1.0, 'linear'),
        kf(0.25, 0.0, 'easeInOut'),
        kf(0.31, 0.0, 'linear'),
        kf(0.47, 0.88, 'easeOut'),
        kf(1.12, 0.86, 'linear'),
        kf(1.25, 0.0, 'easeInOut'),
        kf(1.31, 0.0, 'linear'),
        kf(1.46, 0.84, 'easeOut'),
        kf(1.50, 0.84, 'linear'),
        kf(1.63, 0.0, 'easeInOut'),
        kf(1.69, 0.0, 'linear'),
        kf(1.85, 0.90, 'easeOut'),
        kf(2.34, 1.0, 'smooth'),
        kf(2.55, 1.0, 'linear'),
      ]),
      track('ParamEyeROpen', [
        kf(0.0, 1.0),
        kf(0.12, 1.0, 'linear'),
        kf(0.25, 0.0, 'easeInOut'),
        kf(0.31, 0.0, 'linear'),
        kf(0.47, 0.88, 'easeOut'),
        kf(1.12, 0.86, 'linear'),
        kf(1.25, 0.0, 'easeInOut'),
        kf(1.31, 0.0, 'linear'),
        kf(1.46, 0.84, 'easeOut'),
        kf(1.50, 0.84, 'linear'),
        kf(1.63, 0.0, 'easeInOut'),
        kf(1.69, 0.0, 'linear'),
        kf(1.85, 0.90, 'easeOut'),
        kf(2.34, 1.0, 'smooth'),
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
      // Full rosy blush + cute cheek puff + crisp closed pout (zero open-mouth flicker)
      track('ParamCheek', [
        kf(0.0, 0.22),
        kf(0.56, 1.0, 'easeOut'),
        kf(2.00, 0.96, 'smooth'),
        kf(2.34, 0.52, 'smooth'),
        kf(2.52, 0.22, 'smooth'),
        kf(2.55, 0.22, 'linear'),
      ]),
      track('ParamCheekPuff', [
        kf(0.0, 0),
        kf(0.62, 0.75, 'backOut'),
        kf(1.88, 0.70, 'smooth'),
        kf(2.28, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamMouthOpenY', [kf(0.0, 0), kf(2.55, 0, 'linear')]),
      track('ParamMouthFunnel', [kf(0.0, 0), kf(2.55, 0, 'linear')]),
      track('ParamMouthPucker', [
        kf(0.0, 0),
        kf(0.58, 0.65, 'cubicOut'),
        kf(1.90, 0.62, 'smooth'),
        kf(2.30, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamMouthForm', [
        kf(0.0, 0.25),
        kf(0.56, -0.35, 'easeOut'),
        kf(1.90, -0.30, 'smooth'),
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
      // Slight shrink & hiyori_m04 flinch recoil anticipation + contrapposto shoulder sway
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
        kf(0.16, 2.2, 'cubicOut'),
        kf(0.78, -5.6, 'easeInOut'),
        kf(1.88, -4.8, 'smooth'),
        kf(2.34, 0, 'smooth'),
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
        kf(0.80, -4.8, 'easeInOut'),
        kf(1.26, -3.0, 'smooth'),
        kf(1.66, -4.8, 'smooth'),
        kf(1.96, -3.6, 'smooth'),
        kf(2.38, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      // Gentle inward shoulder tuck (-0.22) + soft positive forearm bend (0.38, armParam < 0.18 so zero open-palm flip)
      track('ParamArmL', [
        kf(0.0, 0),
        kf(0.72, -0.22, 'easeInOut'),
        kf(1.34, -0.18, 'smooth'),
        kf(1.86, -0.22, 'smooth'),
        kf(2.34, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamArmR', [
        kf(0.0, 0),
        kf(0.80, -0.20, 'easeInOut'),
        kf(1.42, -0.23, 'smooth'),
        kf(1.94, -0.19, 'smooth'),
        kf(2.38, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamArmLBend', [
        kf(0.0, 0),
        kf(0.80, 0.38, 'easeInOut'),
        kf(1.38, 0.32, 'smooth'),
        kf(1.90, 0.38, 'smooth'),
        kf(2.38, 0, 'smooth'),
        kf(2.55, 0, 'linear'),
      ]),
      track('ParamArmRBend', [
        kf(0.0, 0),
        kf(0.88, 0.36, 'easeInOut'),
        kf(1.46, 0.40, 'smooth'),
        kf(1.96, 0.34, 'smooth'),
        kf(2.42, 0, 'smooth'),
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

  // 7. SHOCK — Startle / Recoil (~2.25s, calibrated to hiyori_m07 / mao_mtn_04 startle & relieved settle)
  {
    id: 'shock',
    name: 'Shock Recoil',
    nameZh: '震惊后仰',
    description: '40ms 凝滞反应 → 230ms 惊吓防御抬臂与后仰弹跳 + 瞪大星眼 O 型惊呼 → 僵直颤眨 → 长呼气缓落放松（~600ms）',
    duration: 2.25,
    fadeIn: 0.04,
    fadeOut: 0.24,
    tracks: [
      // 40ms startle-registration freeze -> explosive recoil -> dip settle -> slow relieved exhale recovery
      track('ParamBodyOffsetY', [
        kf(0.0, 0),
        kf(0.04, 0, 'linear'),
        kf(0.22, 0.48, 'easeOut'),
        kf(0.42, -0.18, 'cubicIn'),
        kf(0.56, -0.08, 'easeOut'),
        kf(1.20, -0.10, 'smooth'),
        kf(1.86, -0.04, 'smooth'),
        kf(2.10, 0, 'smooth'),
        kf(2.25, 0, 'linear'),
      ]),
      track('ParamBodyAngleY', [
        kf(0.0, 0),
        kf(0.04, 0, 'linear'),
        kf(0.24, 8.0, 'easeOut'),
        kf(0.44, 6.4, 'easeOut'),
        kf(1.22, 5.8, 'smooth'),
        kf(1.98, 0, 'smooth'),
        kf(2.25, 0, 'linear'),
      ]),
      track('ParamBodyAngleZ', [
        kf(0.0, 0),
        kf(0.04, 0, 'linear'),
        kf(0.26, 4.8, 'easeOut'),
        kf(0.46, 3.8, 'easeOut'),
        kf(1.20, 3.4, 'smooth'),
        kf(1.98, 0, 'smooth'),
        kf(2.25, 0, 'linear'),
      ]),
      // Head jerks back/up with overshoot + adrenaline micro-shiver
      track('ParamAngleY', [
        kf(0.0, 0),
        kf(0.04, 0, 'linear'),
        kf(0.24, 15.0, 'easeOut'),
        kf(0.30, 16.2, 'easeOut'),
        kf(0.44, 14.0, 'easeInOut'),
        kf(1.22, 13.0, 'smooth'),
        kf(1.92, -1.2, 'smooth'),
        kf(2.10, 0, 'smooth'),
        kf(2.25, 0, 'linear'),
      ]),
      track('ParamAngleX', [
        kf(0.0, 0),
        kf(0.04, 0, 'linear'),
        kf(0.24, 5.8, 'easeOut'),
        kf(0.44, 4.4, 'linear'),
        kf(0.58, 6.2, 'linear'),
        kf(0.72, 4.6, 'linear'),
        kf(0.88, 6.0, 'linear'),
        kf(1.06, 4.8, 'smooth'),
        kf(1.20, 5.2, 'smooth'),
        kf(1.94, 0, 'smooth'),
        kf(2.25, 0, 'linear'),
      ]),
      track('ParamAngleZ', [
        kf(0.0, 0),
        kf(0.04, 0, 'linear'),
        kf(0.28, -8.8, 'easeOut'),
        kf(0.46, -7.4, 'linear'),
        kf(0.62, -9.4, 'linear'),
        kf(0.78, -7.6, 'linear'),
        kf(0.96, -9.0, 'linear'),
        kf(1.20, -8.2, 'smooth'),
        kf(1.98, 0, 'smooth'),
        kf(2.25, 0, 'linear'),
      ]),
      // Wide eyes (1.22) + hiyori_m07 double-blink flutter during frozen shock (strictly synced, exact 0.0, 60ms holds)
      track('ParamEyeLOpen', [
        kf(0.0, 1.0),
        kf(0.04, 1.0, 'linear'),
        kf(0.15, 1.22, 'easeOut'),
        kf(0.46, 1.22, 'linear'),
        kf(0.58, 0.0, 'easeInOut'),
        kf(0.64, 0.0, 'linear'),
        kf(0.79, 1.22, 'easeOut'),
        kf(0.86, 1.22, 'linear'),
        kf(0.98, 0.0, 'easeInOut'),
        kf(1.04, 0.0, 'linear'),
        kf(1.19, 1.20, 'easeOut'),
        kf(1.88, 1.0, 'smooth'),
        kf(2.25, 1.0, 'linear'),
      ]),
      track('ParamEyeROpen', [
        kf(0.0, 1.0),
        kf(0.04, 1.0, 'linear'),
        kf(0.15, 1.22, 'easeOut'),
        kf(0.46, 1.22, 'linear'),
        kf(0.58, 0.0, 'easeInOut'),
        kf(0.64, 0.0, 'linear'),
        kf(0.79, 1.22, 'easeOut'),
        kf(0.86, 1.22, 'linear'),
        kf(0.98, 0.0, 'easeInOut'),
        kf(1.04, 0.0, 'linear'),
        kf(1.19, 1.20, 'easeOut'),
        kf(1.88, 1.0, 'smooth'),
        kf(2.25, 1.0, 'linear'),
      ]),
      track('ParamEyeStarry', [
        kf(0.0, 0),
        kf(0.04, 0, 'linear'),
        kf(0.18, 0.85, 'easeOut'),
        kf(1.20, 0.76, 'smooth'),
        kf(1.88, 0, 'smooth'),
        kf(2.25, 0, 'linear'),
      ]),
      track('ParamEyeBallX', [
        kf(0.0, 0),
        kf(0.04, 0, 'linear'),
        kf(0.18, -0.08, 'easeOut'),
        kf(0.48, 0.06, 'linear'),
        kf(0.66, -0.06, 'linear'),
        kf(0.86, 0.05, 'linear'),
        kf(1.20, 0, 'smooth'),
        kf(2.25, 0, 'linear'),
      ]),
      // Brows shoot up asymmetrically after 40ms registration freeze
      track('ParamBrowLY', [
        kf(0.0, 0),
        kf(0.04, 0, 'linear'),
        kf(0.17, 0.92, 'easeOut'),
        kf(1.20, 0.84, 'smooth'),
        kf(1.90, 0, 'smooth'),
        kf(2.25, 0, 'linear'),
      ]),
      track('ParamBrowRY', [
        kf(0.0, 0),
        kf(0.04, 0, 'linear'),
        kf(0.19, 0.86, 'easeOut'),
        kf(1.22, 0.78, 'smooth'),
        kf(1.92, 0, 'smooth'),
        kf(2.25, 0, 'linear'),
      ]),
      track('ParamBrowLForm', [
        kf(0.0, 0),
        kf(0.04, 0, 'linear'),
        kf(0.17, 0.65, 'easeOut'),
        kf(1.20, 0.58, 'smooth'),
        kf(1.90, 0, 'smooth'),
        kf(2.25, 0, 'linear'),
      ]),
      track('ParamBrowRForm', [
        kf(0.0, 0),
        kf(0.04, 0, 'linear'),
        kf(0.19, 0.58, 'easeOut'),
        kf(1.22, 0.52, 'smooth'),
        kf(1.92, 0, 'smooth'),
        kf(2.25, 0, 'linear'),
      ]),
      // Clean rounded O-mouth: Funnel >= 0.86 BEFORE OpenY > 0 and stays >= 0.85 UNTIL OpenY == 0 (zero cavity/teeth flash)
      track('ParamMouthFunnel', [
        kf(0.0, 0),
        kf(0.04, 0, 'linear'),
        kf(0.08, 0.86, 'cubicOut'),
        kf(0.18, 0.95, 'easeOut'),
        kf(1.20, 0.92, 'smooth'),
        kf(1.66, 0.85, 'linear'),
        kf(1.92, 0, 'smooth'),
        kf(2.25, 0, 'linear'),
      ]),
      track('ParamMouthOpenY', [
        kf(0.0, 0),
        kf(0.08, 0, 'linear'),
        kf(0.18, 0.82, 'easeOut'),
        kf(1.20, 0.78, 'smooth'),
        kf(1.66, 0, 'easeOut'),
        kf(2.25, 0, 'linear'),
      ]),
      track('ParamMouthForm', [
        kf(0.0, 0.25),
        kf(0.04, 0.25, 'linear'),
        kf(0.18, -0.40, 'easeOut'),
        kf(1.22, -0.32, 'smooth'),
        kf(1.92, 0.25, 'smooth'),
        kf(2.25, 0.25, 'linear'),
      ]),
      track('ParamMouthPucker', [kf(0.0, 0), kf(2.25, 0, 'linear')]),
      // Quick defensive jolt (233ms): elbows pulled up (0.42) & forearms bent sharply (0.88) -> slow 633ms relieved lowering
      track('ParamArmR', [
        kf(0.0, 0),
        kf(0.04, 0, 'linear'),
        kf(0.273, 0.42, 'easeOut'),
        kf(0.45, 0.38, 'easeInOut'),
        kf(1.20, 0.36, 'smooth'),
        kf(1.833, -0.02, 'easeInOut'),
        kf(2.06, 0, 'smooth'),
        kf(2.25, 0, 'linear'),
      ]),
      track('ParamArmL', [
        kf(0.0, 0),
        kf(0.06, 0, 'linear'),
        kf(0.293, 0.42, 'easeOut'),
        kf(0.47, 0.37, 'easeInOut'),
        kf(1.22, 0.35, 'smooth'),
        kf(1.853, -0.02, 'easeInOut'),
        kf(2.08, 0, 'smooth'),
        kf(2.25, 0, 'linear'),
      ]),
      // Forearms snap sharply into defensive guard (0.88) -> 633ms slow relieved unfold
      track('ParamArmRBend', [
        kf(0.0, 0),
        kf(0.04, 0, 'linear'),
        kf(0.273, 0.88, 'easeOut'),
        kf(0.46, 0.82, 'easeInOut'),
        kf(1.22, 0.78, 'smooth'),
        kf(1.853, 0, 'easeInOut'),
        kf(2.25, 0, 'linear'),
      ]),
      track('ParamArmLBend', [
        kf(0.0, 0),
        kf(0.06, 0, 'linear'),
        kf(0.293, 0.88, 'easeOut'),
        kf(0.48, 0.80, 'easeInOut'),
        kf(1.24, 0.76, 'smooth'),
        kf(1.873, 0, 'easeInOut'),
        kf(2.25, 0, 'linear'),
      ]),
      // Sharp gasp inhale -> long human relieved exhale drop
      track('ParamBreath', [
        kf(0.0, 0.5),
        kf(0.04, 0.5, 'linear'),
        kf(0.20, 0.96, 'easeOut'),
        kf(1.20, 0.88, 'smooth'),
        kf(1.86, 0.16, 'easeOut'),
        kf(2.14, 0.5, 'smooth'),
        kf(2.25, 0.5, 'linear'),
      ]),
    ],
  },

  // 8. LOOK_AROUND — Curiosity / Eye-Lead Scanning (~2.85s)
  {
    id: 'look_around',
    name: 'Look Around',
    nameZh: '好奇张望',
    description: '视线率先向左瞥 → 头部弧线滞后跟随配单眉好奇挑起 → 跨中线眨眼再向右张望与好奇微张嘴 → 眨眼回正',
    duration: 2.85,
    fadeIn: 0.10,
    fadeOut: 0.28,
    tracks: [
      // Gaze leads EVERY turn by ~120ms, then VOR counter-rotates smoothly as head catches up
      track('ParamEyeBallX', [
        kf(0.0, 0),
        kf(0.14, -0.86, 'cubicOut'),
        kf(0.48, -0.78, 'smooth'),
        kf(0.66, -0.42, 'easeInOut'),
        kf(1.04, -0.44, 'smooth'),
        kf(1.18, 0.86, 'cubicOut'),
        kf(1.60, 0.80, 'smooth'),
        kf(1.78, 0.42, 'easeInOut'),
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
      // Head follows ~120ms after gaze with unequal angles/dwell times & explicit damped overshoots
      track('ParamAngleX', [
        kf(0.0, 0),
        kf(0.14, 0, 'linear'),
        kf(0.50, -21.0, 'easeInOut'),
        kf(0.55, -22.2, 'easeOut'),
        kf(0.66, -20.6, 'smooth'),
        kf(1.04, -20.2, 'smooth'),
        kf(1.16, -18.5, 'easeIn'),
        kf(1.60, 21.4, 'easeInOut'),
        kf(1.66, 22.8, 'easeOut'),
        kf(1.78, 21.0, 'smooth'),
        kf(2.18, 20.4, 'smooth'),
        kf(2.24, 19.6, 'easeIn'),
        kf(2.60, -1.6, 'easeInOut'),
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
      // Strictly synced 4f->2f->5f midpoint sweep blink (centered at 1.33s AngleX=0 crossing) + return blink (before fadeOut 2.57)
      track('ParamEyeLOpen', [
        kf(0.0, 1.0),
        kf(1.17, 1.0, 'linear'),
        kf(1.30, 0.0, 'easeInOut'),
        kf(1.37, 0.0, 'linear'),
        kf(1.54, 1.0, 'easeOut'),
        kf(2.18, 1.0, 'linear'),
        kf(2.31, 0.0, 'easeInOut'),
        kf(2.38, 0.0, 'linear'),
        kf(2.55, 1.0, 'easeOut'),
        kf(2.85, 1.0, 'linear'),
      ]),
      track('ParamEyeROpen', [
        kf(0.0, 1.0),
        kf(1.17, 1.0, 'linear'),
        kf(1.30, 0.0, 'easeInOut'),
        kf(1.37, 0.0, 'linear'),
        kf(1.54, 1.0, 'easeOut'),
        kf(2.18, 1.0, 'linear'),
        kf(2.31, 0.0, 'easeInOut'),
        kf(2.38, 0.0, 'linear'),
        kf(2.55, 1.0, 'easeOut'),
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
      // Curious closed-smile mouth + clean decisive "oh?" open beat (0.42, zero [0.02, 0.09] hovering)
      track('ParamMouthForm', [
        kf(0.0, 0.25),
        kf(0.50, 0.48, 'easeOut'),
        kf(1.06, 0.42, 'smooth'),
        kf(1.40, 0.32, 'smooth'),
        kf(1.72, 0.46, 'easeOut'),
        kf(2.18, 0.40, 'smooth'),
        kf(2.62, 0.25, 'smooth'),
        kf(2.85, 0.25, 'linear'),
      ]),
      track('ParamMouthOpenY', [
        kf(0.0, 0),
        kf(1.56, 0, 'linear'),
        kf(1.72, 0.42, 'cubicOut'),
        kf(1.98, 0.40, 'smooth'),
        kf(2.16, 0, 'cubicOut'),
        kf(2.85, 0, 'linear'),
      ]),
      track('ParamMouthFunnel', [
        kf(0.0, 0),
        kf(1.56, 0, 'linear'),
        kf(1.72, 0.22, 'easeOut'),
        kf(1.98, 0.18, 'smooth'),
        kf(2.16, 0, 'smooth'),
        kf(2.85, 0, 'linear'),
      ]),
      track('ParamMouthPucker', [kf(0.0, 0), kf(2.85, 0, 'linear')]),
      // Torso twist & gentle weight shift follow head (+120ms lag)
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
      track('ParamBodyOffsetY', [
        kf(0.0, 0),
        kf(0.58, 0.05, 'smooth'),
        kf(1.36, -0.04, 'smooth'),
        kf(1.74, 0.07, 'smooth'),
        kf(2.66, 0, 'smooth'),
        kf(2.85, 0, 'linear'),
      ]),
      // Subtle asymmetric arms + anatomical positive forearm follow-through (no open-palm flip)
      track('ParamArmL', [
        kf(0.0, 0),
        kf(0.64, 0.14, 'easeInOut'),
        kf(1.76, -0.08, 'easeInOut'),
        kf(2.68, 0, 'smooth'),
        kf(2.85, 0, 'linear'),
      ]),
      track('ParamArmR', [
        kf(0.0, 0),
        kf(0.70, -0.07, 'easeInOut'),
        kf(1.82, 0.16, 'easeInOut'),
        kf(2.72, 0, 'smooth'),
        kf(2.85, 0, 'linear'),
      ]),
      track('ParamArmLBend', [
        kf(0.0, 0),
        kf(0.74, 0.18, 'easeInOut'),
        kf(1.86, 0.04, 'easeInOut'),
        kf(2.74, 0, 'smooth'),
        kf(2.85, 0, 'linear'),
      ]),
      track('ParamArmRBend', [
        kf(0.0, 0),
        kf(0.80, 0.04, 'easeInOut'),
        kf(1.92, 0.22, 'easeInOut'),
        kf(2.78, 0, 'smooth'),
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

  // 9. YAWN — Sleepy / Relaxed (~3.60s, calibrated to hiyori_m05 / mao_special_03 slow lazy stretch)
  {
    id: 'yawn',
    name: 'Sleepy Yawn',
    nameZh: '犯困打哈欠',
    description: '困倦半合眼微垂 → 慵懒慢速伸展吸气仰头与舒展抬臂（~810ms Flat-S）→ 大口哈欠笑眯眼挤紧 → 沉重呼气缓落塌肩（~760ms）→ 困倦双眨清醒',
    duration: 3.60,
    fadeIn: 0.16,
    fadeOut: 0.26,
    tracks: [
      // Breath leads the slowest, heaviest arc
      track('ParamBreath', [
        kf(0.0, 0.5),
        kf(0.38, 0.34, 'smooth'),
        kf(1.70, 1.0, 'easeInOut'),
        kf(2.08, 1.0, 'linear'),
        kf(2.86, 0.14, 'easeInOut'),
        kf(3.32, 0.5, 'smooth'),
        kf(3.60, 0.5, 'linear'),
      ]),
      // Torso slouch prep -> luxurious upward stretch -> heavy relaxed exhale drop
      track('ParamBodyOffsetY', [
        kf(0.0, 0),
        kf(0.42, -0.09, 'smooth'),
        kf(1.66, 0.28, 'easeInOut'),
        kf(2.06, 0.30, 'smooth'),
        kf(2.88, -0.16, 'easeInOut'),
        kf(3.30, 0, 'smooth'),
        kf(3.60, 0, 'linear'),
      ]),
      track('ParamBodyAngleY', [
        kf(0.0, 0),
        kf(0.42, -2.4, 'smooth'),
        kf(1.64, 5.5, 'easeInOut'),
        kf(2.04, 6.0, 'smooth'),
        kf(2.86, -3.4, 'easeInOut'),
        kf(3.30, 0, 'smooth'),
        kf(3.60, 0, 'linear'),
      ]),
      track('ParamBodyAngleZ', [
        kf(0.0, 0),
        kf(0.46, -1.8, 'smooth'),
        kf(1.70, 3.4, 'easeInOut'),
        kf(2.08, 3.8, 'smooth'),
        kf(2.90, -1.6, 'easeInOut'),
        kf(3.32, 0, 'smooth'),
        kf(3.60, 0, 'linear'),
      ]),
      // Head lags +110ms behind torso, tilting back & gently sideways
      track('ParamAngleY', [
        kf(0.0, 0),
        kf(0.46, -4.8, 'smooth'),
        kf(1.76, 13.4, 'easeInOut'),
        kf(2.12, 14.8, 'smooth'), // Peak tension crest
        kf(2.96, -6.4, 'easeInOut'),
        kf(3.34, 0, 'smooth'),
        kf(3.60, 0, 'linear'),
      ]),
      track('ParamAngleZ', [
        kf(0.0, 0),
        kf(0.48, -3.2, 'smooth'),
        kf(1.80, 9.4, 'easeInOut'),
        kf(2.16, 10.2, 'smooth'),
        kf(2.98, -2.2, 'easeInOut'),
        kf(3.36, 0, 'smooth'),
        kf(3.60, 0, 'linear'),
      ]),
      track('ParamAngleX', [
        kf(0.0, 0),
        kf(1.78, 4.8, 'easeInOut'),
        kf(2.16, 5.4, 'smooth'),
        kf(3.30, 0, 'smooth'),
        kf(3.60, 0, 'linear'),
      ]),
      // Slow heavy stretch (833ms): upper arms lift to 0.84, elbows softly flexed (0.26), gentle 833ms drop
      track('ParamArmR', [
        kf(0.0, 0),
        kf(0.42, -0.05, 'smooth'),
        kf(1.253, 0.84, 'easeInOut'),
        kf(1.70, 0.86, 'smooth'),
        kf(2.08, 0.82, 'smooth'),
        kf(2.913, -0.05, 'easeInOut'),
        kf(3.28, 0, 'smooth'),
        kf(3.60, 0, 'linear'),
      ]),
      track('ParamArmL', [
        kf(0.0, 0),
        kf(0.46, -0.05, 'smooth'),
        kf(1.293, 0.84, 'easeInOut'),
        kf(1.74, 0.85, 'smooth'),
        kf(2.12, 0.80, 'smooth'),
        kf(2.953, -0.04, 'easeInOut'),
        kf(3.32, 0, 'smooth'),
        kf(3.60, 0, 'linear'),
      ]),
      track('ParamArmRBend', [
        kf(0.0, 0),
        kf(0.48, 0.04, 'smooth'),
        kf(1.313, 0.26, 'easeInOut'),
        kf(1.76, 0.28, 'smooth'),
        kf(2.14, 0.25, 'smooth'),
        kf(2.973, 0.02, 'easeInOut'),
        kf(3.32, 0, 'smooth'),
        kf(3.60, 0, 'linear'),
      ]),
      track('ParamArmLBend', [
        kf(0.0, 0),
        kf(0.52, 0.04, 'smooth'),
        kf(1.353, 0.26, 'easeInOut'),
        kf(1.80, 0.27, 'smooth'),
        kf(2.18, 0.24, 'smooth'),
        kf(3.013, 0.02, 'easeInOut'),
        kf(3.36, 0, 'smooth'),
        kf(3.60, 0, 'linear'),
      ]),
      // Strictly synced drowsy blink -> yawn squeeze shut -> sleepy double-blink settle (all inside [0.16, 3.34], exact 0.0)
      track('ParamEyeLOpen', [
        kf(0.0, 1.0),
        kf(0.16, 1.0, 'linear'),
        kf(0.29, 0.0, 'easeInOut'),
        kf(0.36, 0.0, 'linear'),
        kf(0.54, 0.56, 'smooth'),
        kf(1.12, 0.44, 'smooth'),
        kf(1.62, 0.0, 'easeInOut'),
        kf(2.16, 0.0, 'linear'),
        kf(2.50, 0.66, 'smooth'),
        kf(2.54, 0.66, 'linear'),
        kf(2.66, 0.0, 'easeInOut'),
        kf(2.72, 0.0, 'linear'),
        kf(2.86, 0.82, 'easeOut'),
        kf(2.92, 0.82, 'linear'),
        kf(3.04, 0.0, 'easeInOut'),
        kf(3.10, 0.0, 'linear'),
        kf(3.26, 1.0, 'easeOut'),
        kf(3.60, 1.0, 'linear'),
      ]),
      track('ParamEyeROpen', [
        kf(0.0, 1.0),
        kf(0.16, 1.0, 'linear'),
        kf(0.29, 0.0, 'easeInOut'),
        kf(0.36, 0.0, 'linear'),
        kf(0.54, 0.56, 'smooth'),
        kf(1.12, 0.44, 'smooth'),
        kf(1.62, 0.0, 'easeInOut'),
        kf(2.16, 0.0, 'linear'),
        kf(2.50, 0.66, 'smooth'),
        kf(2.54, 0.66, 'linear'),
        kf(2.66, 0.0, 'easeInOut'),
        kf(2.72, 0.0, 'linear'),
        kf(2.86, 0.82, 'easeOut'),
        kf(2.92, 0.82, 'linear'),
        kf(3.04, 0.0, 'easeInOut'),
        kf(3.10, 0.0, 'linear'),
        kf(3.26, 1.0, 'easeOut'),
        kf(3.60, 1.0, 'linear'),
      ]),
      // Boosted squinted-smiling yawn peak arch
      track('ParamEyeLSmile', [
        kf(0.0, 0),
        kf(1.10, 0.16, 'easeIn'),
        kf(1.66, 0.78, 'easeInOut'),
        kf(2.18, 0.76, 'smooth'),
        kf(2.86, 0.12, 'smooth'),
        kf(3.32, 0, 'smooth'),
        kf(3.60, 0, 'linear'),
      ]),
      track('ParamEyeRSmile', [
        kf(0.0, 0),
        kf(1.13, 0.14, 'easeIn'),
        kf(1.68, 0.74, 'easeInOut'),
        kf(2.20, 0.72, 'smooth'),
        kf(2.88, 0.10, 'smooth'),
        kf(3.34, 0, 'smooth'),
        kf(3.60, 0, 'linear'),
      ]),
      track('ParamBrowLY', [
        kf(0.0, 0),
        kf(0.44, -0.14, 'smooth'),
        kf(1.74, 0.30, 'easeInOut'),
        kf(2.14, 0.26, 'smooth'),
        kf(2.92, -0.08, 'smooth'),
        kf(3.34, 0, 'smooth'),
        kf(3.60, 0, 'linear'),
      ]),
      track('ParamBrowRY', [
        kf(0.0, 0),
        kf(0.47, -0.12, 'smooth'),
        kf(1.77, 0.25, 'easeInOut'),
        kf(2.17, 0.22, 'smooth'),
        kf(2.94, -0.06, 'smooth'),
        kf(3.36, 0, 'smooth'),
        kf(3.60, 0, 'linear'),
      ]),
      // Smooth wide open yawn (fast swap clearance, Funnel <= 0.22 & Pucker <= 0.08 strictly below pout threshold)
      track('ParamMouthOpenY', [
        kf(0.0, 0),
        kf(0.68, 0, 'linear'),
        kf(0.84, 0.22, 'easeOut'),
        kf(1.70, 0.95, 'easeInOut'),
        kf(2.08, 0.95, 'smooth'),
        kf(2.50, 0, 'easeOut'),
        kf(3.60, 0, 'linear'),
      ]),
      track('ParamMouthFunnel', [
        kf(0.0, 0),
        kf(0.70, 0, 'linear'),
        kf(1.70, 0.22, 'easeInOut'),
        kf(2.08, 0.22, 'smooth'),
        kf(2.52, 0, 'easeOut'),
        kf(3.60, 0, 'linear'),
      ]),
      track('ParamMouthForm', [
        kf(0.0, 0.25),
        kf(0.86, -0.02, 'smooth'),
        kf(1.70, -0.22, 'easeInOut'),
        kf(2.12, -0.22, 'smooth'),
        kf(2.84, 0.14, 'smooth'),
        kf(3.32, 0.25, 'smooth'),
        kf(3.60, 0.25, 'linear'),
      ]),
      track('ParamMouthPucker', [
        kf(0.0, 0),
        kf(2.52, 0, 'linear'),
        kf(2.68, 0.08, 'easeOut'),
        kf(3.08, 0, 'smooth'),
        kf(3.60, 0, 'linear'),
      ]),
      track('ParamCheek', [
        kf(0.0, 0.22),
        kf(1.76, 0.46, 'easeOut'),
        kf(2.36, 0.40, 'smooth'),
        kf(3.34, 0.22, 'smooth'),
        kf(3.60, 0.22, 'linear'),
      ]),
    ],
  },

  // 10. CHEER — Celebration / Hype (~3.85s, calibrated to rice_mtn_03 / mao_mtn_02 / hiyori_m08 arm-lead cadence)
  {
    id: 'cheer',
    name: 'Energetic Cheer',
    nameZh: '元气应援',
    description: '下沉蓄力 → 左右臂领先头部 130ms 清晰高举（~350ms Flat-S）与双拍前臂应援挥动 + 第二拍俏皮 Wink → 第三拍双臂高举冲刺配星芒大笑 → 缓冲缓落（~550ms）',
    duration: 3.85,
    fadeIn: 0.12,
    fadeOut: 0.28,
    tracks: [
      // Sub-beat bouncy rhythm matching Beat 1 (R double pump), Beat 2 (L double pump), Beat 3 (double high flourish)
      track('ParamBodyOffsetY', [
        kf(0.0, 0),
        kf(0.16, -0.26, 'easeInOut'),
        kf(0.76, 0.44, 'easeOut'),
        kf(1.00, 0.14, 'easeInOut'),
        kf(1.24, 0.48, 'easeOut'),
        kf(1.42, -0.16, 'easeInOut'),
        kf(1.66, 0.46, 'easeOut'),
        kf(1.90, 0.16, 'easeInOut'),
        kf(2.14, 0.52, 'easeOut'),
        kf(2.32, -0.18, 'easeInOut'),
        kf(2.58, 0.62, 'easeOut'),
        kf(2.78, 0.30, 'easeInOut'),
        kf(2.92, 0.44, 'smooth'),
        kf(3.58, -0.06, 'smooth'),
        kf(3.74, 0, 'smooth'),
        kf(3.85, 0, 'linear'),
      ]),
      track('ParamBodyAngleY', [
        kf(0.0, 0),
        kf(0.16, -4.2, 'easeInOut'),
        kf(0.78, 4.8, 'easeOut'),
        kf(1.40, -2.0, 'easeInOut'),
        kf(1.68, 5.2, 'easeOut'),
        kf(2.30, -2.2, 'easeInOut'),
        kf(2.60, 6.2, 'easeOut'),
        kf(2.92, 4.4, 'smooth'),
        kf(3.64, 0, 'smooth'),
        kf(3.85, 0, 'linear'),
      ]),
      // Alternating ±8 deg body sway across beats 1, 2, 3
      track('ParamBodyAngleZ', [
        kf(0.0, 0),
        kf(0.16, -4.0, 'easeInOut'),
        kf(0.78, 8.0, 'easeInOut'),
        kf(1.40, 1.5, 'easeIn'),
        kf(1.68, -8.2, 'easeInOut'),
        kf(2.30, -1.5, 'easeIn'),
        kf(2.60, 6.4, 'easeInOut'),
        kf(2.92, 5.0, 'smooth'),
        kf(3.62, -0.8, 'smooth'),
        kf(3.76, 0, 'smooth'),
        kf(3.85, 0, 'linear'),
      ]),
      track('ParamBodyAngleX', [
        kf(0.0, 0),
        kf(0.78, -4.5, 'easeInOut'),
        kf(1.68, 5.2, 'easeInOut'),
        kf(2.60, -3.4, 'easeInOut'),
        kf(3.62, 0, 'smooth'),
        kf(3.85, 0, 'linear'),
      ]),
      // Head counter-bobs arriving +130ms after arm peaks (true Live2D arm-lead anticipation!)
      track('ParamAngleZ', [
        kf(0.0, 0),
        kf(0.22, 4.2, 'easeInOut'),
        kf(0.85, -9.2, 'easeInOut'),
        kf(1.75, 9.8, 'easeInOut'),
        kf(2.66, -7.8, 'easeInOut'),
        kf(2.96, -6.2, 'smooth'),
        kf(3.64, 0.8, 'smooth'),
        kf(3.76, 0, 'smooth'),
        kf(3.85, 0, 'linear'),
      ]),
      track('ParamAngleY', [
        kf(0.0, 0),
        kf(0.20, -6.5, 'easeInOut'),
        kf(0.85, 9.6, 'easeInOut'),
        kf(1.44, -2.5, 'easeInOut'),
        kf(1.75, 8.6, 'easeInOut'),
        kf(2.34, -2.8, 'easeInOut'),
        kf(2.66, 10.6, 'easeInOut'),
        kf(2.96, 7.6, 'smooth'),
        kf(3.64, 0, 'smooth'),
        kf(3.85, 0, 'linear'),
      ]),
      track('ParamAngleX', [
        kf(0.0, 0),
        kf(0.85, -6.6, 'easeInOut'),
        kf(1.75, 7.6, 'easeInOut'),
        kf(2.66, -3.2, 'easeInOut'),
        kf(3.62, 0, 'smooth'),
        kf(3.85, 0, 'linear'),
      ]),
      // Both upper arms lift high (0 -> 0.88 over 350ms, subtle 35ms anti-twinning stagger)
      // -> energetic cheer pumps synced with body bounce -> cushioned 550ms lower
      track('ParamArmR', [
        kf(0.0, 0),
        kf(0.16, -0.14, 'easeIn'),
        kf(0.51, 0.88, 'easeInOut'),
        kf(0.76, 0.88, 'easeInOut'),
        kf(1.00, 0.78, 'easeInOut'),
        kf(1.24, 0.90, 'easeInOut'),
        kf(1.42, 0.76, 'easeInOut'),
        kf(1.66, 0.86, 'easeInOut'),
        kf(1.90, 0.78, 'easeInOut'),
        kf(2.14, 0.88, 'easeInOut'),
        kf(2.32, 0.76, 'easeInOut'),
        kf(2.58, 0.92, 'easeInOut'),
        kf(2.78, 0.82, 'easeInOut'),
        kf(2.94, 0.88, 'smooth'),
        kf(3.49, -0.04, 'easeInOut'),
        kf(3.68, 0, 'smooth'),
        kf(3.85, 0, 'linear'),
      ]),
      track('ParamArmL', [
        kf(0.0, 0),
        kf(0.195, -0.12, 'easeIn'),
        kf(0.545, 0.88, 'easeInOut'),
        kf(0.79, 0.84, 'easeInOut'),
        kf(1.03, 0.76, 'easeInOut'),
        kf(1.27, 0.86, 'easeInOut'),
        kf(1.45, 0.78, 'easeInOut'),
        kf(1.69, 0.90, 'easeInOut'),
        kf(1.93, 0.80, 'easeInOut'),
        kf(2.17, 0.90, 'easeInOut'),
        kf(2.35, 0.76, 'easeInOut'),
        kf(2.61, 0.90, 'easeInOut'),
        kf(2.81, 0.80, 'easeInOut'),
        kf(2.97, 0.86, 'smooth'),
        kf(3.52, -0.04, 'easeInOut'),
        kf(3.70, 0, 'smooth'),
        kf(3.85, 0, 'linear'),
      ]),
      // Elbows flex energetically (0 -> 0.48, pumping 0.48 <-> 0.68 in rhythm with body bounce, palms open forward)
      track('ParamArmRBend', [
        kf(0.0, 0),
        kf(0.20, 0.08, 'easeIn'),
        kf(0.57, 0.48, 'easeInOut'),
        kf(0.82, 0.68, 'easeInOut'),
        kf(1.06, 0.48, 'easeInOut'),
        kf(1.30, 0.68, 'easeInOut'),
        kf(1.48, 0.48, 'easeInOut'),
        kf(1.72, 0.66, 'easeInOut'),
        kf(1.96, 0.48, 'easeInOut'),
        kf(2.20, 0.68, 'easeInOut'),
        kf(2.38, 0.48, 'easeInOut'),
        kf(2.64, 0.68, 'easeInOut'),
        kf(2.84, 0.50, 'easeInOut'),
        kf(2.98, 0.64, 'smooth'),
        kf(3.53, -0.02, 'easeInOut'),
        kf(3.72, 0, 'smooth'),
        kf(3.85, 0, 'linear'),
      ]),
      track('ParamArmLBend', [
        kf(0.0, 0),
        kf(0.235, 0.08, 'easeIn'),
        kf(0.605, 0.48, 'easeInOut'),
        kf(0.85, 0.66, 'easeInOut'),
        kf(1.09, 0.48, 'easeInOut'),
        kf(1.33, 0.66, 'easeInOut'),
        kf(1.51, 0.48, 'easeInOut'),
        kf(1.75, 0.68, 'easeInOut'),
        kf(1.99, 0.48, 'easeInOut'),
        kf(2.23, 0.68, 'easeInOut'),
        kf(2.41, 0.48, 'easeInOut'),
        kf(2.67, 0.68, 'easeInOut'),
        kf(2.87, 0.50, 'easeInOut'),
        kf(3.01, 0.62, 'smooth'),
        kf(3.56, -0.02, 'easeInOut'),
        kf(3.74, 0, 'smooth'),
        kf(3.85, 0, 'linear'),
      ]),
      // Prep blink + playful Beat-2 left-eye WINK + happy settle blink (all strictly inside [0.12, 3.57], exact 0.0)
      track('ParamEyeLOpen', [
        kf(0.0, 1.0),
        kf(0.12, 1.0, 'linear'),
        kf(0.25, 0.0, 'easeInOut'),
        kf(0.31, 0.0, 'linear'),
        kf(0.47, 0.96, 'easeOut'),
        kf(1.48, 0.96, 'linear'),
        kf(1.60, 0.0, 'easeOut'),
        kf(2.12, 0.0, 'linear'),
        kf(2.28, 1.10, 'easeOut'),
        kf(3.06, 1.02, 'linear'),
        kf(3.19, 0.0, 'easeInOut'),
        kf(3.25, 0.0, 'linear'),
        kf(3.41, 1.0, 'easeOut'),
        kf(3.85, 1.0, 'linear'),
      ]),
      track('ParamEyeROpen', [
        kf(0.0, 1.0),
        kf(0.12, 1.0, 'linear'),
        kf(0.25, 0.0, 'easeInOut'),
        kf(0.31, 0.0, 'linear'),
        kf(0.47, 0.96, 'easeOut'),
        kf(1.62, 1.06, 'easeOut'),
        kf(2.32, 1.12, 'easeOut'),
        kf(3.06, 1.02, 'linear'),
        kf(3.19, 0.0, 'easeInOut'),
        kf(3.25, 0.0, 'linear'),
        kf(3.41, 1.0, 'easeOut'),
        kf(3.85, 1.0, 'linear'),
      ]),
      track('ParamEyeLSmile', [
        kf(0.0, 0),
        kf(0.72, 0.72, 'easeInOut'),
        kf(1.62, 1.0, 'easeOut'),
        kf(2.14, 0.96, 'smooth'),
        kf(2.60, 0.88, 'easeOut'),
        kf(3.02, 0.76, 'smooth'),
        kf(3.68, 0, 'smooth'),
        kf(3.85, 0, 'linear'),
      ]),
      track('ParamEyeRSmile', [
        kf(0.0, 0),
        kf(0.74, 0.70, 'easeInOut'),
        kf(1.64, 0.36, 'easeInOut'),
        kf(2.58, 0.86, 'easeOut'),
        kf(3.04, 0.74, 'smooth'),
        kf(3.70, 0, 'smooth'),
        kf(3.85, 0, 'linear'),
      ]),
      track('ParamEyeStarry', [
        kf(0.0, 0),
        kf(0.72, 0.42, 'easeOut'),
        kf(1.68, 0.48, 'smooth'),
        kf(2.54, 0.96, 'easeOut'),
        kf(3.02, 0.82, 'smooth'),
        kf(3.66, 0, 'smooth'),
        kf(3.85, 0, 'linear'),
      ]),
      track('ParamEyeBallX', [
        kf(0.0, 0),
        kf(0.80, 0.24, 'easeInOut'),
        kf(1.70, -0.26, 'easeInOut'),
        kf(2.62, 0.08, 'easeInOut'),
        kf(3.56, 0, 'smooth'),
        kf(3.85, 0, 'linear'),
      ]),
      track('ParamBrowLY', [
        kf(0.0, 0),
        kf(0.72, 0.46, 'easeOut'),
        kf(1.62, 0.18, 'easeInOut'),
        kf(2.56, 0.56, 'easeOut'),
        kf(3.60, 0, 'smooth'),
        kf(3.85, 0, 'linear'),
      ]),
      track('ParamBrowRY', [
        kf(0.0, 0),
        kf(0.74, 0.42, 'easeOut'),
        kf(1.64, 0.46, 'easeOut'),
        kf(2.58, 0.52, 'easeOut'),
        kf(3.62, 0, 'smooth'),
        kf(3.85, 0, 'linear'),
      ]),
      // Bright joyous open smile + playful Beat-2 smirk (explicit funnel/pucker = 0 for clean teeth & zero pout)
      track('ParamMouthOpenY', [
        kf(0.0, 0),
        kf(0.72, 0.78, 'easeOut'),
        kf(1.38, 0.48, 'easeInOut'),
        kf(1.68, 0.64, 'easeOut'),
        kf(2.28, 0.50, 'easeInOut'),
        kf(2.60, 0.78, 'easeOut'),
        kf(2.98, 0.66, 'smooth'),
        kf(3.48, 0, 'easeOut'),
        kf(3.85, 0, 'linear'),
      ]),
      track('ParamMouthForm', [
        kf(0.0, 0.25),
        kf(0.62, 0.95, 'easeOut'),
        kf(3.04, 0.95, 'smooth'),
        kf(3.68, 0.25, 'smooth'),
        kf(3.85, 0.25, 'linear'),
      ]),
      track('ParamMouthFunnel', [kf(0.0, 0), kf(3.85, 0, 'linear')]),
      track('ParamMouthPucker', [kf(0.0, 0), kf(3.85, 0, 'linear')]),
      track('ParamMouthX', [
        kf(0.0, 0),
        kf(1.58, 0.28, 'easeOut'),
        kf(2.12, 0.26, 'smooth'),
        kf(2.46, 0, 'easeOut'),
        kf(3.85, 0, 'linear'),
      ]),
      track('ParamCheek', [
        kf(0.0, 0.22),
        kf(0.74, 0.58, 'easeOut'),
        kf(2.60, 0.78, 'easeOut'),
        kf(3.16, 0.66, 'smooth'),
        kf(3.72, 0.22, 'smooth'),
        kf(3.85, 0.22, 'linear'),
      ]),
      track('ParamBreath', [
        kf(0.0, 0.5),
        kf(0.18, 0.86, 'easeOut'),
        kf(1.38, 0.42, 'smooth'),
        kf(1.68, 0.78, 'easeOut'),
        kf(2.60, 0.92, 'easeOut'),
        kf(3.62, 0.5, 'smooth'),
        kf(3.85, 0.5, 'linear'),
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
  boneOverrides?: BoneOverrideMap;
  drawOrderOverrides?: Record<string, number>;
  partOpacityOverrides?: Record<string, number>;
  active: boolean;
  drivesEyes: boolean;
  drivesBreath: boolean;
  state: MotionPlaybackState;
}

type BoneOverrideChannel = 'tx' | 'ty' | 'angleDeg' | 'scaleX' | 'scaleY' | 'opacity';
const BONE_OVERRIDE_CHANNELS: readonly BoneOverrideChannel[] = [
  'tx',
  'ty',
  'angleDeg',
  'scaleX',
  'scaleY',
  'opacity',
];

function boneChannelIdentity(ch: BoneOverrideChannel): number {
  return ch === 'scaleX' || ch === 'scaleY' || ch === 'opacity' ? 1 : 0;
}

function cloneBoneOverrideMap(map: BoneOverrideMap): BoneOverrideMap {
  const copy: BoneOverrideMap = {};
  for (const key in map) {
    copy[key] = { ...map[key] };
  }
  return copy;
}

function scaleBoneOverrideMap(
  map: BoneOverrideMap | null | undefined,
  weight: number
): BoneOverrideMap | undefined {
  if (!map || weight <= 1e-5) return undefined;
  const out: BoneOverrideMap = {};
  let hasAny = false;
  for (const key in map) {
    const src = map[key];
    const dst: BoneOverride = { mode: src.mode };
    for (let i = 0; i < BONE_OVERRIDE_CHANNELS.length; i++) {
      const ch = BONE_OVERRIDE_CHANNELS[i];
      const v = src[ch];
      if (v !== undefined) {
        const id = boneChannelIdentity(ch);
        dst[ch] = id + (v - id) * weight;
      }
    }
    out[key] = dst;
    hasAny = true;
  }
  return hasAny ? out : undefined;
}

function blendBoneOverrideMaps(
  outMap: BoneOverrideMap | undefined,
  actMap: BoneOverrideMap | undefined,
  blendT: number
): BoneOverrideMap | undefined {
  if (!outMap && !actMap) return undefined;
  if (!outMap) return scaleBoneOverrideMap(actMap, blendT);
  if (!actMap) return scaleBoneOverrideMap(outMap, 1 - blendT);

  const keys = new Set<string>([...Object.keys(outMap), ...Object.keys(actMap)]);
  const merged: BoneOverrideMap = {};
  for (const key of keys) {
    const o = outMap[key];
    const a = actMap[key];
    const dst: BoneOverride = {
      mode:
        a?.mode === 'override' || o?.mode === 'override'
          ? 'override'
          : (a?.mode ?? o?.mode ?? 'add'),
    };
    for (let i = 0; i < BONE_OVERRIDE_CHANNELS.length; i++) {
      const ch = BONE_OVERRIDE_CHANNELS[i];
      const ov = o?.[ch];
      const av = a?.[ch];
      if (ov !== undefined || av !== undefined) {
        const id = boneChannelIdentity(ch);
        const v0 = ov ?? id;
        const v1 = av ?? id;
        dst[ch] = v0 + (v1 - v0) * blendT;
      }
    }
    merged[key] = dst;
  }
  return merged;
}

function cloneDrawOrderMap(map: Record<string, number>): Record<string, number> {
  return { ...map };
}

function scaleDrawOrderMap(
  map: Record<string, number> | null | undefined,
  weight: number
): Record<string, number> | undefined {
  if (!map || weight <= 1e-5) return undefined;
  const out: Record<string, number> = {};
  let hasAny = false;
  for (const key in map) {
    const v = map[key] * weight;
    if (Math.abs(v) > 1e-5) {
      out[key] = v;
      hasAny = true;
    }
  }
  return hasAny ? out : undefined;
}

function blendDrawOrderMaps(
  outMap: Record<string, number> | undefined,
  actMap: Record<string, number> | undefined,
  blendT: number
): Record<string, number> | undefined {
  if (!outMap && !actMap) return undefined;
  if (!outMap) return scaleDrawOrderMap(actMap, blendT);
  if (!actMap) return scaleDrawOrderMap(outMap, 1 - blendT);

  const keys = new Set<string>([...Object.keys(outMap), ...Object.keys(actMap)]);
  const merged: Record<string, number> = {};
  let hasAny = false;
  for (const key of keys) {
    const v0 = outMap[key] ?? 0;
    const v1 = actMap[key] ?? 0;
    const v = v0 + (v1 - v0) * blendT;
    if (Math.abs(v) > 1e-5) {
      merged[key] = v;
      hasAny = true;
    }
  }
  return hasAny ? merged : undefined;
}

function blendPartOpacityMaps(
  outMap: Record<string, number> | undefined,
  actMap: Record<string, number> | undefined,
  blendT: number
): Record<string, number> | undefined {
  if (!outMap && !actMap) return undefined;
  const keys = new Set<string>([
    ...(outMap ? Object.keys(outMap) : []),
    ...(actMap ? Object.keys(actMap) : []),
  ]);
  const merged: Record<string, number> = {};
  for (const key of keys) {
    const neutral = key.startsWith('hand_swap_') ? 0 : 1;
    const v0 = outMap?.[key] ?? neutral;
    const v1 = actMap?.[key] ?? neutral;
    merged[key] = clamp(v0 + (v1 - v0) * blendT, 0, 1);
  }
  return merged;
}

function fadePartOpacityToNeutral(
  map: Record<string, number> | null | undefined,
  keepWeight: number
): Record<string, number> | undefined {
  if (!map || keepWeight <= 1e-5) return undefined;
  const out: Record<string, number> = {};
  for (const key in map) {
    const neutral = key.startsWith('hand_swap_') ? 0 : 1;
    out[key] = clamp(neutral + (map[key] - neutral) * keepWeight, 0, 1);
  }
  return out;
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
  private outgoingBoneOverridesSnapshot: BoneOverrideMap | null = null;
  private outgoingDrawOrderOverridesSnapshot: Record<string, number> | null = null;
  private outgoingPartOpacityOverridesSnapshot: Record<string, number> | null = null;
  private outgoingSnapshotDrivesEyes = false;
  private outgoingSnapshotDrivesBreath = false;
  private crossfadeElapsed = 0;
  private crossfadeDuration = 0;

  // Graceful stop fade-out state
  private stopFadeFrom: ParamValues | null = null;
  private stopFadeBoneOverrides: BoneOverrideMap | null = null;
  private stopFadeDrawOrderOverrides: Record<string, number> | null = null;
  private stopFadePartOpacityOverrides: Record<string, number> | null = null;
  private stopFadeElapsed = 0;
  private stopFadeDrivesEyes = false;
  private stopFadeDrivesBreath = false;

  // Last emitted params, bone overrides & draw-order overrides for seamless transitions/stop
  private lastOutputParams: ParamValues | null = null;
  private lastOutputBoneOverrides: BoneOverrideMap | null = null;
  private lastOutputDrawOrderOverrides: Record<string, number> | null = null;
  private lastOutputPartOpacityOverrides: Record<string, number> | null = null;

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
    this.stopFadeBoneOverrides = null;
    this.stopFadeDrawOrderOverrides = null;
    this.stopFadePartOpacityOverrides = null;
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
    this.stopFadeBoneOverrides = null;
    this.stopFadeDrawOrderOverrides = null;
    this.stopFadePartOpacityOverrides = null;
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
      this.stopFadeBoneOverrides = this.lastOutputBoneOverrides
        ? cloneBoneOverrideMap(this.lastOutputBoneOverrides)
        : null;
      this.stopFadeDrawOrderOverrides = this.lastOutputDrawOrderOverrides
        ? cloneDrawOrderMap(this.lastOutputDrawOrderOverrides)
        : null;
      this.stopFadePartOpacityOverrides = this.lastOutputPartOpacityOverrides
        ? { ...this.lastOutputPartOpacityOverrides }
        : null;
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
    this.outgoingBoneOverridesSnapshot = null;
    this.outgoingDrawOrderOverridesSnapshot = null;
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

  public unregisterClip(clipId: string): void {
    this.clips.delete(clipId);
    if (this.activeClipId === clipId) {
      this.stop();
    }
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

        const fadedBoneOverrides = scaleBoneOverrideMap(this.stopFadeBoneOverrides, keepWeight);
        const fadedDrawOrderOverrides = scaleDrawOrderMap(
          this.stopFadeDrawOrderOverrides,
          keepWeight
        );
        const fadedPartOpacityOverrides = fadePartOpacityToNeutral(
          this.stopFadePartOpacityOverrides,
          keepWeight
        );

        const drivesEyes = this.stopFadeDrivesEyes && keepWeight > 0.01;
        const drivesBreath = this.stopFadeDrivesBreath && keepWeight > 0.01;
        this.lastOutputParams = { ...out };
        this.lastOutputBoneOverrides = fadedBoneOverrides
          ? cloneBoneOverrideMap(fadedBoneOverrides)
          : null;
        this.lastOutputDrawOrderOverrides = fadedDrawOrderOverrides
          ? cloneDrawOrderMap(fadedDrawOrderOverrides)
          : null;
        this.lastOutputPartOpacityOverrides = fadedPartOpacityOverrides
          ? { ...fadedPartOpacityOverrides }
          : null;

        if (progress >= 1) {
          this.stopFadeFrom = null;
          this.stopFadeBoneOverrides = null;
          this.stopFadeDrawOrderOverrides = null;
          this.stopFadePartOpacityOverrides = null;
          this.stopFadeElapsed = 0;
          this.stopFadeDrivesEyes = false;
          this.stopFadeDrivesBreath = false;
          this.lastOutputParams = null;
          this.lastOutputBoneOverrides = null;
          this.lastOutputDrawOrderOverrides = null;
          this.lastOutputPartOpacityOverrides = null;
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
          boneOverrides: fadedBoneOverrides,
          drawOrderOverrides: fadedDrawOrderOverrides,
          partOpacityOverrides: fadedPartOpacityOverrides,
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
        this.outgoingBoneOverridesSnapshot = null;
        this.outgoingDrawOrderOverridesSnapshot = null;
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
          this.outgoingBoneOverridesSnapshot = null;
          this.outgoingDrawOrderOverridesSnapshot = null;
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
    const activeEval = this.evaluateClip(
      activeClip,
      this.elapsed,
      baseParams,
      !this.skipActiveFadeIn,
      !willHaveNextAfterThis
    );

    let finalParams: ParamValues;
    let finalBoneOverrides: BoneOverrideMap | undefined;
    let finalDrawOrderOverrides: Record<string, number> | undefined;
    let finalPartOpacityOverrides: Record<string, number> | undefined;
    let drivesEyes = this.clipDrivesEyes(activeClip);
    let drivesBreath = this.clipDrivesBreath(activeClip);

    if (isCrossfading && (this.outgoingClip || this.outgoingSnapshot)) {
      const blendT = smoothstep(this.crossfadeElapsed / this.crossfadeDuration);
      let outgoingParams: ParamValues;
      let outgoingBoneOverrides: BoneOverrideMap | undefined;
      let outgoingDrawOrderOverrides: Record<string, number> | undefined;
      let outgoingPartOpacityOverrides: Record<string, number> | undefined;

      if (this.outgoingSnapshot) {
        outgoingParams = this.outgoingSnapshot;
        outgoingBoneOverrides = this.outgoingBoneOverridesSnapshot ?? undefined;
        outgoingDrawOrderOverrides = this.outgoingDrawOrderOverridesSnapshot ?? undefined;
        outgoingPartOpacityOverrides = this.outgoingPartOpacityOverridesSnapshot ?? undefined;
      } else {
        const outEval = this.evaluateClip(
          this.outgoingClip!,
          Math.min(this.outgoingElapsed, this.outgoingClip!.duration),
          baseParams,
          false,
          false
        );
        outgoingParams = outEval.params;
        outgoingBoneOverrides = outEval.boneOverrides;
        outgoingDrawOrderOverrides = outEval.drawOrderOverrides;
        outgoingPartOpacityOverrides = outEval.partOpacityOverrides;
      }

      finalParams = { ...baseParams };
      for (const id of ALL_PARAM_IDS) {
        const blended = outgoingParams[id] + (activeEval.params[id] - outgoingParams[id]) * blendT;
        finalParams[id] = clampParam(id, blended);
      }

      finalBoneOverrides = blendBoneOverrideMaps(
        outgoingBoneOverrides,
        activeEval.boneOverrides,
        blendT
      );
      finalDrawOrderOverrides = blendDrawOrderMaps(
        outgoingDrawOrderOverrides,
        activeEval.drawOrderOverrides,
        blendT
      );
      finalPartOpacityOverrides = blendPartOpacityMaps(
        outgoingPartOpacityOverrides,
        activeEval.partOpacityOverrides,
        blendT
      );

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
      finalParams = activeEval.params;
      finalBoneOverrides = activeEval.boneOverrides;
      finalDrawOrderOverrides = activeEval.drawOrderOverrides;
      finalPartOpacityOverrides = activeEval.partOpacityOverrides;
    }

    this.lastOutputParams = { ...finalParams };
    this.lastOutputBoneOverrides = finalBoneOverrides
      ? cloneBoneOverrideMap(finalBoneOverrides)
      : null;
    this.lastOutputDrawOrderOverrides = finalDrawOrderOverrides
      ? cloneDrawOrderMap(finalDrawOrderOverrides)
      : null;
    this.lastOutputPartOpacityOverrides = finalPartOpacityOverrides
      ? { ...finalPartOpacityOverrides }
      : null;

    return {
      params: finalParams,
      boneOverrides: finalBoneOverrides,
      drawOrderOverrides: finalDrawOrderOverrides,
      partOpacityOverrides: finalPartOpacityOverrides,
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
      this.outgoingBoneOverridesSnapshot = this.lastOutputBoneOverrides
        ? cloneBoneOverrideMap(this.lastOutputBoneOverrides)
        : null;
      this.outgoingDrawOrderOverridesSnapshot = this.lastOutputDrawOrderOverrides
        ? cloneDrawOrderMap(this.lastOutputDrawOrderOverrides)
        : null;
      this.outgoingPartOpacityOverridesSnapshot = this.lastOutputPartOpacityOverrides
        ? { ...this.lastOutputPartOpacityOverrides }
        : null;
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
    this.outgoingBoneOverridesSnapshot = null;
    this.outgoingDrawOrderOverridesSnapshot = null;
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
  ): {
    params: ParamValues;
    boneOverrides?: BoneOverrideMap;
    drawOrderOverrides?: Record<string, number>;
    partOpacityOverrides?: Record<string, number>;
  } {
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

    let boneOverrides: BoneOverrideMap | undefined;
    const boneTracks = clip.boneOverrideTracks;
    if (boneTracks && boneTracks.length > 0 && envelope > 1e-5) {
      boneOverrides = {};
      for (let i = 0; i < boneTracks.length; i++) {
        const btr = boneTracks[i];
        const sampled = sampleKeyframes(btr.keyframes, clampedT);
        const idVal = boneChannelIdentity(btr.channel);
        const weighted = idVal + (sampled - idVal) * envelope;

        let entry = boneOverrides[btr.deformerId];
        if (!entry) {
          entry = { mode: btr.mode ?? 'add' };
          boneOverrides[btr.deformerId] = entry;
        } else if (btr.mode === 'override') {
          entry.mode = 'override';
        }
        entry[btr.channel] = weighted;
      }
    }

    let drawOrderOverrides: Record<string, number> | undefined;
    const drawOrderTracks = clip.drawOrderTracks;
    if (drawOrderTracks && drawOrderTracks.length > 0 && envelope > 1e-5) {
      for (let i = 0; i < drawOrderTracks.length; i++) {
        const dtr = drawOrderTracks[i];
        const sampled = sampleKeyframes(dtr.keyframes, clampedT);
        const weighted = sampled * envelope;
        if (Math.abs(weighted) > 1e-5) {
          if (!drawOrderOverrides) drawOrderOverrides = {};
          drawOrderOverrides[dtr.partId] = weighted;
        }
      }
    }

    let partOpacityOverrides: Record<string, number> | undefined;
    const partOpTracks = clip.partOpacityTracks;
    if (partOpTracks && partOpTracks.length > 0) {
      partOpacityOverrides = {};
      for (let i = 0; i < partOpTracks.length; i++) {
        const ptr = partOpTracks[i];
        partOpacityOverrides[ptr.partId] = clamp(sampleKeyframes(ptr.keyframes, clampedT), 0, 1);
      }
    }

    return { params: out, boneOverrides, drawOrderOverrides, partOpacityOverrides };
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
    this.outgoingBoneOverridesSnapshot = null;
    this.outgoingDrawOrderOverridesSnapshot = null;
    this.outgoingPartOpacityOverridesSnapshot = null;
    this.outgoingSnapshotDrivesEyes = false;
    this.outgoingSnapshotDrivesBreath = false;
    this.crossfadeElapsed = 0;
    this.crossfadeDuration = 0;
    this.stopFadeFrom = null;
    this.stopFadeBoneOverrides = null;
    this.stopFadeDrawOrderOverrides = null;
    this.stopFadePartOpacityOverrides = null;
    this.stopFadeElapsed = 0;
    this.stopFadeDrivesEyes = false;
    this.stopFadeDrivesBreath = false;
    this.lastOutputParams = null;
    this.lastOutputBoneOverrides = null;
    this.lastOutputDrawOrderOverrides = null;
    this.lastOutputPartOpacityOverrides = null;
  }
}
