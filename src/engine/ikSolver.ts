import type { ArmJointRig } from '../types/live2d';

const EPS = 1e-6;
const RAD_TO_DEG = 180 / Math.PI;
const TWO_PI = Math.PI * 2;

export const DEFAULT_SOFT_LIMIT_RATIO = 0.985;
export const MIN_FORESHORTEN_SCALE = 0.58;
export const MAX_FORESHORTEN_SCALE = 1.0;

// Smooth cosine-like 2.5D projection weights:
// At |z| = 1, upperScaleAlong = sqrt(1 - 0.42) ≈ 0.7616 and
// forearmScaleAlong = sqrt(1 - (1 - 0.58^2)) = 0.58.
const UPPER_FORESHORTEN_WEIGHT = 0.42;
const FOREARM_FORESHORTEN_WEIGHT = 1 - MIN_FORESHORTEN_SCALE * MIN_FORESHORTEN_SCALE;

export interface TwoBoneIKInput {
  shoulder: [number, number];
  upperLen: number;
  forearmLen: number;
  target: [number, number];
  restUpperAngleRad: number;
  restForearmAngleRad: number;
  /** `1` = viewer-left right arm natural elbow bend, `-1` = mirror left arm */
  bendDirection: 1 | -1;
  /** Prevents harsh straight-arm elbow pop (default `0.985`) */
  softLimitRatio?: number;
  /** Optional normalized `[-1, 1]` toward-camera depth for 2.5D axial foreshortening */
  zDepthHint?: number;
}

export interface TwoBoneIKOutput {
  shoulderDeltaDeg: number;
  elbowDeltaDeg: number;
  elbowWorld: [number, number];
  wristWorld: [number, number];
  upperScaleAlong: number;
  forearmScaleAlong: number;
  clamped: boolean;
  /** Unclamped target distance divided by total effective arm length */
  reachRatio: number;
}

function clamp(value: number, min: number, max: number): number {
  if (value < min) return min;
  if (value > max) return max;
  return value;
}

/**
 * Wraps an angle in radians to `[-PI, PI]` while preserving odd symmetry
 * (`wrapAngleRad(-x) === -wrapAngleRad(x)`), preventing 360-degree flips across the branch cut.
 */
function wrapAngleRad(rad: number): number {
  if (!Number.isFinite(rad)) return 0;
  if (rad >= -Math.PI && rad <= Math.PI) {
    return rad === 0 ? 0 : rad;
  }
  let wrapped = (rad + Math.PI) % TWO_PI;
  if (wrapped < 0) wrapped += TWO_PI;
  wrapped -= Math.PI;
  return wrapped === 0 ? 0 : wrapped;
}

/**
 * Computes clamped 2.5D axial foreshortening factors in `[0.58, 1.0]` from a normalized
 * toward-camera depth hint in `[-1, 1]`.
 */
function computeAxialForeshortening(zDepthHint?: number): {
  upperScaleAlong: number;
  forearmScaleAlong: number;
} {
  if (zDepthHint === undefined || !Number.isFinite(zDepthHint) || zDepthHint === 0) {
    return { upperScaleAlong: 1, forearmScaleAlong: 1 };
  }
  const z = clamp(zDepthHint, -1, 1);
  const z2 = z * z;
  const upperScaleAlong = clamp(
    Math.sqrt(Math.max(0, 1 - UPPER_FORESHORTEN_WEIGHT * z2)),
    MIN_FORESHORTEN_SCALE,
    MAX_FORESHORTEN_SCALE
  );
  const forearmScaleAlong = clamp(
    Math.sqrt(Math.max(0, 1 - FOREARM_FORESHORTEN_WEIGHT * z2)),
    MIN_FORESHORTEN_SCALE,
    MAX_FORESHORTEN_SCALE
  );
  return { upperScaleAlong, forearmScaleAlong };
}

/**
 * Analytic 2-bone 2D IK solver with soft reach clamping and optional 2.5D axial foreshortening.
 *
 * Angle convention matches the studio's 2D screen-space deformer rig (`+X` right, `+Y` down):
 * - `upperWorldAngle = restUpperAngleRad + shoulderDeltaDeg * DEG_TO_RAD`
 * - `forearmWorldAngle = restForearmAngleRad + (shoulderDeltaDeg + elbowDeltaDeg) * DEG_TO_RAD`
 * - `elbowWorld = shoulder + upperLen * upperScaleAlong * [cos(upperWorldAngle), sin(upperWorldAngle)]`
 * - `wristWorld = elbowWorld + forearmLen * forearmScaleAlong * [cos(forearmWorldAngle), sin(forearmWorldAngle)]`
 */
export function solveTwoBoneIK2D(input: TwoBoneIKInput): TwoBoneIKOutput {
  const shX = Number.isFinite(input.shoulder[0]) ? input.shoulder[0] : 0;
  const shY = Number.isFinite(input.shoulder[1]) ? input.shoulder[1] : 0;
  const tgtX = Number.isFinite(input.target[0]) ? input.target[0] : shX;
  const tgtY = Number.isFinite(input.target[1]) ? input.target[1] : shY;

  const restUpper = Number.isFinite(input.restUpperAngleRad) ? input.restUpperAngleRad : 0;
  const restForearm = Number.isFinite(input.restForearmAngleRad)
    ? input.restForearmAngleRad
    : restUpper;
  const bendDir: 1 | -1 = input.bendDirection === -1 ? -1 : 1;
  const softLimit =
    input.softLimitRatio !== undefined && Number.isFinite(input.softLimitRatio)
      ? clamp(input.softLimitRatio, 0.5, 1.0)
      : DEFAULT_SOFT_LIMIT_RATIO;

  const { upperScaleAlong, forearmScaleAlong } = computeAxialForeshortening(input.zDepthHint);

  const rawUpperLen = Number.isFinite(input.upperLen) ? Math.max(0, input.upperLen) : 0;
  const rawForearmLen = Number.isFinite(input.forearmLen) ? Math.max(0, input.forearmLen) : 0;
  const effUpper = rawUpperLen * upperScaleAlong;
  const effForearm = rawForearmLen * forearmScaleAlong;
  const totalLen = effUpper + effForearm;

  const dx = tgtX - shX;
  const dy = tgtY - shY;
  const rawDist = Math.hypot(dx, dy);
  const reachRatio = totalLen > EPS ? rawDist / totalLen : 0;

  // Guard degenerate zero-length segment(s)
  if (effUpper <= EPS || effForearm <= EPS) {
    const dirAngle = rawDist >= EPS ? Math.atan2(dy, dx) : restUpper;
    const elbowX = shX + effUpper * Math.cos(dirAngle);
    const elbowY = shY + effUpper * Math.sin(dirAngle);
    const wristX = elbowX + effForearm * Math.cos(dirAngle);
    const wristY = elbowY + effForearm * Math.sin(dirAngle);
    const restRelativeBend = wrapAngleRad(restForearm - restUpper);
    const shoulderDeltaDeg = wrapAngleRad(dirAngle - restUpper) * RAD_TO_DEG;
    const elbowDeltaDeg = wrapAngleRad(-restRelativeBend) * RAD_TO_DEG;
    return {
      shoulderDeltaDeg,
      elbowDeltaDeg,
      elbowWorld: [elbowX, elbowY],
      wristWorld: [wristX, wristY],
      upperScaleAlong,
      forearmScaleAlong,
      clamped: Math.hypot(tgtX - wristX, tgtY - wristY) > EPS,
      reachRatio,
    };
  }

  const minReach = Math.abs(effUpper - effForearm);
  const maxReach = Math.max(minReach, totalLen * softLimit);

  let clamped = false;
  let solvedDist = rawDist;
  if (rawDist > maxReach) {
    solvedDist = maxReach;
    clamped = true;
  } else if (rawDist < minReach) {
    solvedDist = minReach;
    clamped = true;
  }

  let upperWorldAngle: number;
  let relativeBendRad: number;

  if (rawDist < EPS) {
    // Target coincides with shoulder origin: keep upper arm at rest orientation and fold forearm back.
    upperWorldAngle = restUpper;
    relativeBendRad = bendDir * Math.PI;
  } else {
    const baseAngle = Math.atan2(dy, dx);
    const cosAlpha = clamp(
      (effUpper * effUpper + solvedDist * solvedDist - effForearm * effForearm) /
        (2 * effUpper * solvedDist),
      -1,
      1
    );
    const alpha = Math.acos(cosAlpha);

    const cosGamma = clamp(
      (effUpper * effUpper + effForearm * effForearm - solvedDist * solvedDist) /
        (2 * effUpper * effForearm),
      -1,
      1
    );
    const gamma = Math.acos(cosGamma);

    upperWorldAngle = baseAngle - bendDir * alpha;
    relativeBendRad = bendDir * (Math.PI - gamma);
  }

  const forearmWorldAngle = upperWorldAngle + relativeBendRad;

  const elbowX = shX + effUpper * Math.cos(upperWorldAngle);
  const elbowY = shY + effUpper * Math.sin(upperWorldAngle);
  const wristX = elbowX + effForearm * Math.cos(forearmWorldAngle);
  const wristY = elbowY + effForearm * Math.sin(forearmWorldAngle);

  const restRelativeBendRad = wrapAngleRad(restForearm - restUpper);
  const shoulderDeltaRad = wrapAngleRad(upperWorldAngle - restUpper);
  const elbowDeltaRad = wrapAngleRad(relativeBendRad - restRelativeBendRad);

  return {
    shoulderDeltaDeg: shoulderDeltaRad * RAD_TO_DEG,
    elbowDeltaDeg: elbowDeltaRad * RAD_TO_DEG,
    elbowWorld: [elbowX, elbowY],
    wristWorld: [wristX, wristY],
    upperScaleAlong,
    forearmScaleAlong,
    clamped,
    reachRatio,
  };
}

/**
 * Convenience wrapper solving 2-bone IK directly from an `ArmJointRig` manifest entry.
 *
 * Joint coordinates in `ArmJointRig` are normalized `[0..1]` canvas fractions, converted to
 * world pixels via `(canvasW, canvasH)`. `isLeft = false` (viewer-left right arm) uses
 * `bendDirection = 1`; `isLeft = true` (viewer-right left arm) uses `bendDirection = -1`.
 */
export function solveArmJointIK(
  joint: ArmJointRig,
  canvasW: number,
  canvasH: number,
  isLeft: boolean,
  targetWorld: [number, number],
  zDepthHint?: number
): TwoBoneIKOutput {
  const shX = joint.shoulder[0] * canvasW;
  const shY = joint.shoulder[1] * canvasH;
  const elX = joint.elbow[0] * canvasW;
  const elY = joint.elbow[1] * canvasH;
  const wrX = joint.wrist[0] * canvasW;
  const wrY = joint.wrist[1] * canvasH;

  const upperLen = Math.hypot(elX - shX, elY - shY);
  const forearmLen = Math.hypot(wrX - elX, wrY - elY);

  const restUpperAngleRad = Number.isFinite(joint.upperAxisAngle)
    ? joint.upperAxisAngle
    : Math.atan2(elY - shY, elX - shX);
  const restForearmAngleRad = Number.isFinite(joint.forearmAxisAngle)
    ? joint.forearmAxisAngle
    : Math.atan2(wrY - elY, wrX - elX);

  const bendDirection: 1 | -1 = isLeft ? -1 : 1;

  return solveTwoBoneIK2D({
    shoulder: [shX, shY],
    upperLen,
    forearmLen,
    target: targetWorld,
    restUpperAngleRad,
    restForearmAngleRad,
    bendDirection,
    zDepthHint,
  });
}
