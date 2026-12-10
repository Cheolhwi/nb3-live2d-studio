import {
  PARAM_DEFINITIONS,
  type CubismSegment,
  type MotionClip,
  type MotionTrack,
  type ParamId,
} from '../types/live2d';

interface RawMotion3Curve {
  Target?: string;
  Id?: string;
  FadeInTime?: number;
  FadeOutTime?: number;
  Segments?: number[];
}

interface RawMotion3Json {
  Version?: number;
  Meta?: {
    Duration?: number;
    Fps?: number;
    Loop?: boolean;
    AreBeziersRestricted?: boolean;
    FadeInTime?: number;
    FadeOutTime?: number;
  };
  Curves?: RawMotion3Curve[];
}

const VALID_PARAM_MAP = new Map<string, { id: ParamId; min: number; max: number; defaultValue: number }>(
  PARAM_DEFINITIONS.filter((d) => !d.readOnlyPhysics).map((d) => [
    d.id,
    { id: d.id, min: d.min, max: d.max, defaultValue: d.defaultValue },
  ])
);

// Real-world CubismWebSamples (Haru, Hiyori, Mao, Natori, Rice) parameter aliases
const CUBISM_PARAM_ALIASES: Record<string, { target: ParamId; scale: number }> = {
  ParamArmLA: { target: 'ParamArmL', scale: 0.1 },
  ParamArmLB: { target: 'ParamArmL', scale: 0.1 },
  ParamArmL01: { target: 'ParamArmL', scale: 0.1 },
  ParamArmL02: { target: 'ParamArmL', scale: 0.1 },
  ParamArmLA01: { target: 'ParamArmL', scale: 0.1 },
  ParamArmLA02: { target: 'ParamArmL', scale: 0.1 },
  ParamArmLB01: { target: 'ParamArmL', scale: 0.1 },
  ParamArmLB02: { target: 'ParamArmL', scale: 0.1 },
  ParamArmRA: { target: 'ParamArmR', scale: 0.1 },
  ParamArmRB: { target: 'ParamArmR', scale: 0.1 },
  ParamArmR01: { target: 'ParamArmR', scale: 0.1 },
  ParamArmR02: { target: 'ParamArmR', scale: 0.1 },
  ParamArmRA01: { target: 'ParamArmR', scale: 0.1 },
  ParamArmRA02: { target: 'ParamArmR', scale: 0.1 },
  ParamArmRB01: { target: 'ParamArmR', scale: 0.1 },
  ParamArmRB02: { target: 'ParamArmR', scale: 0.1 },
  ParamArmL03: { target: 'ParamArmLBend', scale: 0.1 },
  ParamArmLA03: { target: 'ParamArmLBend', scale: 0.1 },
  ParamArmLB03: { target: 'ParamArmLBend', scale: 0.1 },
  ParamHandL: { target: 'ParamArmLBend', scale: 0.1 },
  ParamHandLB: { target: 'ParamArmLBend', scale: 0.1 },
  ParamArmR03: { target: 'ParamArmRBend', scale: 0.1 },
  ParamArmRA03: { target: 'ParamArmRBend', scale: 0.1 },
  ParamArmRB03: { target: 'ParamArmRBend', scale: 0.1 },
  ParamHandR: { target: 'ParamArmRBend', scale: 0.1 },
  ParamHandRB: { target: 'ParamArmRBend', scale: 0.1 },
  ParamArmChange: { target: 'ParamArmR', scale: 0.85 },
  ParamShoulder: { target: 'ParamBodyOffsetY', scale: 0.35 },
};

const RAISED_ARM_PART_R = /^Part(01)?ArmR(B|02)/i;
const RAISED_ARM_PART_L = /^Part(01)?ArmL(B|02)/i;

function cubicAt(u: number, p0: number, p1: number, p2: number, p3: number): number {
  const inv = 1 - u;
  return (
    inv * inv * inv * p0 +
    3 * inv * inv * u * p1 +
    3 * inv * u * u * p2 +
    u * u * u * p3
  );
}

/**
 * Exact Live2D Cubism 3/4 segment evaluator supporting all 4 official segment types:
 * 0 = Linear, 1 = Cubic Bezier (unrestricted bisection solver for x(u)=t), 2 = Stepped, 3 = InverseStepped.
 */
export function evaluateCubismSegments(segments: CubismSegment[], t: number): number {
  const n = segments.length;
  if (n === 0) return 0;
  if (t <= segments[0].t0) return segments[0].v0;
  if (t >= segments[n - 1].t1) return segments[n - 1].v1;

  let lo = 0;
  let hi = n - 1;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (segments[mid].t1 < t) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }

  const seg = segments[lo];
  const dt = seg.t1 - seg.t0;
  if (dt <= 1e-6) return seg.v1;

  switch (seg.type) {
    case 0: {
      const ratio = (t - seg.t0) / dt;
      return seg.v0 + (seg.v1 - seg.v0) * ratio;
    }
    case 1: {
      const cx1 = seg.cx1 ?? seg.t0 + dt / 3;
      const cy1 = seg.cy1 ?? seg.v0;
      const cx2 = seg.cx2 ?? seg.t0 + (2 * dt) / 3;
      const cy2 = seg.cy2 ?? seg.v1;
      // Monotonic bisection solves x(u) = t accurately even when AreBeziersRestricted === false
      let uLo = 0;
      let uHi = 1;
      for (let i = 0; i < 16; i++) {
        const uMid = 0.5 * (uLo + uHi);
        const xMid = cubicAt(uMid, seg.t0, cx1, cx2, seg.t1);
        if (xMid < t) uLo = uMid;
        else uHi = uMid;
      }
      const u = 0.5 * (uLo + uHi);
      return cubicAt(u, seg.v0, cy1, cy2, seg.v1);
    }
    case 2:
      return t >= seg.t1 ? seg.v1 : seg.v0;
    case 3:
      return t <= seg.t0 ? seg.v0 : seg.v1;
  }
}

function decodeSegments(raw: number[], scale: number): { segments: CubismSegment[]; minV: number; maxV: number } {
  const segments: CubismSegment[] = [];
  if (!Array.isArray(raw) || raw.length < 2) {
    return { segments, minV: 0, maxV: 0 };
  }

  let t0 = Number(raw[0]);
  let v0 = Number(raw[1]) * scale;
  let minV = v0;
  let maxV = v0;
  let i = 2;

  while (i < raw.length) {
    const segType = raw[i];
    if (segType === 1 && i + 6 < raw.length) {
      const cx1 = Number(raw[i + 1]);
      const cy1 = Number(raw[i + 2]) * scale;
      const cx2 = Number(raw[i + 3]);
      const cy2 = Number(raw[i + 4]) * scale;
      const t1 = Number(raw[i + 5]);
      const v1 = Number(raw[i + 6]) * scale;
      segments.push({ type: 1, t0, v0, cx1, cy1, cx2, cy2, t1, v1 });
      minV = Math.min(minV, v1, cy1, cy2);
      maxV = Math.max(maxV, v1, cy1, cy2);
      t0 = t1;
      v0 = v1;
      i += 7;
    } else if ((segType === 0 || segType === 2 || segType === 3) && i + 2 < raw.length) {
      const t1 = Number(raw[i + 1]);
      const v1 = Number(raw[i + 2]) * scale;
      segments.push({ type: segType as 0 | 2 | 3, t0, v0, t1, v1 });
      minV = Math.min(minV, v1);
      maxV = Math.max(maxV, v1);
      t0 = t1;
      v0 = v1;
      i += 3;
    } else {
      break;
    }
  }

  return { segments, minV, maxV };
}

/**
 * Parses a standard Live2D Cubism 3/4 `.motion3.json` object into a playable `MotionClip`.
 */
export function parseMotion3Json(rawData: unknown, fileName = 'imported.motion3.json'): MotionClip {
  if (!rawData || typeof rawData !== 'object') {
    throw new Error('文件不是有效的 JSON 对象');
  }
  const data = rawData as RawMotion3Json;
  if (!Array.isArray(data.Curves) || data.Curves.length === 0) {
    throw new Error('缺少 Cubism `.motion3.json` 的 Curves 字段');
  }

  const meta = data.Meta ?? {};
  const duration =
    typeof meta.Duration === 'number' && Number.isFinite(meta.Duration) && meta.Duration > 0.05
      ? meta.Duration
      : 2.0;
  const defaultFadeIn =
    typeof meta.FadeInTime === 'number' && meta.FadeInTime >= 0
      ? Math.min(meta.FadeInTime, duration * 0.45)
      : Math.min(0.35, duration * 0.2);
  const defaultFadeOut =
    typeof meta.FadeOutTime === 'number' && meta.FadeOutTime >= 0
      ? Math.min(meta.FadeOutTime, duration * 0.45)
      : Math.min(0.35, duration * 0.25);

  const tracksByParam = new Map<ParamId, { track: MotionTrack; priority: number }>();

  for (const curve of data.Curves) {
    if (!curve.Id || !Array.isArray(curve.Segments)) {
      continue;
    }

    // Support PartOpacity raised-arm pose switches (Haru/Hiyori/Mao/Natori PartArmB/PartArmRB/PartArmLB)
    if (curve.Target === 'PartOpacity') {
      const targetArm: ParamId | null = RAISED_ARM_PART_R.test(curve.Id)
        ? 'ParamArmR'
        : RAISED_ARM_PART_L.test(curve.Id)
          ? 'ParamArmL'
          : null;
      if (!targetArm) continue;
      const decoded = decodeSegments(curve.Segments, 0.86);
      if (decoded.segments.length === 0 || decoded.maxV < 0.45) continue;
      const existing = tracksByParam.get(targetArm);
      if (!existing) {
        tracksByParam.set(targetArm, {
          priority: 0,
          track: {
            param: targetArm,
            mode: 'override',
            keyframes: [],
            cubismSegments: decoded.segments,
            fadeIn: typeof curve.FadeInTime === 'number' && curve.FadeInTime >= 0 ? curve.FadeInTime : undefined,
            fadeOut: typeof curve.FadeOutTime === 'number' && curve.FadeOutTime >= 0 ? curve.FadeOutTime : undefined,
          },
        });
      }
      continue;
    }

    if (curve.Target !== 'Parameter') {
      continue;
    }

    let mappedParam: ParamId | null = null;
    let scale = 1;
    let priority = 2; // Direct exact match beats alias

    const direct = VALID_PARAM_MAP.get(curve.Id);
    if (direct) {
      mappedParam = direct.id;
    } else {
      const alias = CUBISM_PARAM_ALIASES[curve.Id];
      if (alias) {
        mappedParam = alias.target;
        scale = alias.scale;
        priority = 1;
      }
    }

    if (!mappedParam) continue;
    const paramMeta = VALID_PARAM_MAP.get(mappedParam)!;

    // Auto-normalize Cubism models whose arm params run [-10, 10] or [-30, 30] instead of [-1, 1]
    const rawUnscaled = decodeSegments(curve.Segments, 1);
    if (rawUnscaled.segments.length === 0) continue;

    let effectiveScale = scale;
    const rawMaxAbs = Math.max(Math.abs(rawUnscaled.minV), Math.abs(rawUnscaled.maxV));
    if (
      mappedParam === 'ParamArmL' ||
      mappedParam === 'ParamArmR' ||
      mappedParam === 'ParamArmLBend' ||
      mappedParam === 'ParamArmRBend'
    ) {
      if (rawMaxAbs > 12) effectiveScale = 1 / 30;
      else if (rawMaxAbs > 1.5) effectiveScale = 0.1;
      else effectiveScale = scale === 0.1 ? 1.0 : scale;
    }

    const decoded = effectiveScale === 1 ? rawUnscaled : decodeSegments(curve.Segments, effectiveScale);
    const finalSegments = decoded.segments;
    const minV = decoded.minV;
    const maxV = decoded.maxV;

    // Skip inactive placeholder curves sitting flat at defaultValue (Cubism exports ~67% flat curves)
    const excursion = maxV - minV;
    if (excursion < 1e-4 && Math.abs(finalSegments[0].v0 - paramMeta.defaultValue) < 1e-4) {
      continue;
    }

    const existing = tracksByParam.get(mappedParam);
    if (existing && existing.priority > priority) {
      continue;
    }

    const tr: MotionTrack = {
      param: mappedParam,
      mode: 'override',
      keyframes: [],
      cubismSegments: finalSegments,
      fadeIn: typeof curve.FadeInTime === 'number' && curve.FadeInTime >= 0 ? curve.FadeInTime : undefined,
      fadeOut: typeof curve.FadeOutTime === 'number' && curve.FadeOutTime >= 0 ? curve.FadeOutTime : undefined,
    };
    tracksByParam.set(mappedParam, { track: tr, priority });
  }

  const tracks = Array.from(tracksByParam.values()).map((x) => x.track);
  if (tracks.length === 0) {
    throw new Error('该 `.motion3.json` 中没有可映射到当前模型的活跃参数曲线');
  }

  const cleanName = fileName.replace(/\.motion3\.json$/i, '').replace(/\.json$/i, '') || 'Imported';
  const id = `m3_${cleanName.replace(/[^a-zA-Z0-9_-]/g, '_')}_${Date.now().toString(36).slice(-4)}`;

  return {
    id,
    name: cleanName,
    nameZh: cleanName.slice(0, 14),
    description: `导入自 Cubism .motion3.json（${tracks.length} 条活跃曲线）`,
    duration,
    fadeIn: defaultFadeIn,
    fadeOut: defaultFadeOut,
    tracks,
    source: 'motion3',
    sourceFormat: 'motion3',
  };
}
