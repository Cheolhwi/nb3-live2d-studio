import type { MotionClip } from '../types/live2d';
import { parseMotion3Json } from './motion3Parser';

/**
 * Sample Live2D Cubism 3 `.motion3.json` motion curves adapted from
 * https://github.com/shinshin86/live2d-add-motion-sample-web-ui (`motion-defs/hiyori_pro_t11.py`)
 * MIT License — Copyright (c) 2026 Yuki Shindo
 *
 * Uses the exact Cubism Editor flat-tangent 1/3-spacing cubic Bezier curve
 * builder (`tools/gen_motions.py`, 30 FPS snapped) and parses through
 * `parseMotion3Json` so playback uses `evaluateCubismSegments` identically to
 * official `.motion3.json` imports.
 */

const FPS = 30;

function snap(t: number): number {
  return Math.round((Math.round(t * FPS) / FPS) * 1000) / 1000;
}

function round3(v: number): number {
  return Math.round(v * 1000) / 1000;
}

function flatBezierCurve(id: string, keys: ReadonlyArray<readonly [number, number]>) {
  const snapped = keys.map(([t, v]) => [snap(t), round3(v)] as const);
  const seg: number[] = [snapped[0][0], snapped[0][1]];
  for (let i = 0; i < snapped.length - 1; i++) {
    const [t0, v0] = snapped[i];
    const [t1, v1] = snapped[i + 1];
    const dt = (t1 - t0) / 3;
    const c1t = round3(t0 + dt);
    const c2t = round3(t1 - dt);
    seg.push(1, c1t, v0, c2t, v1, t1, v1);
  }
  return { Target: 'Parameter', Id: id, Segments: seg };
}

interface HiyoriSpec {
  id: string;
  name: string;
  nameZh: string;
  description: string;
  duration: number;
  fadeIn: number;
  fadeOut: number;
  curves: ReturnType<typeof flatBezierCurve>[];
}

const HIYORI_SPECS: HiyoriSpec[] = [
  {
    id: 'hiyori_happy',
    name: 'Hiyori Happy',
    nameZh: 'Hiyori 喜悦',
    description: 'shinshin86 Hiyori 喜ぶ：闭眼笑弧 + 上下欢快起伏 + 身体左右摇摆（平切线三次贝塞尔）',
    duration: 3.0,
    fadeIn: 0.5,
    fadeOut: 0.5,
    curves: [
      flatBezierCurve('ParamAngleY', [[0, 0], [0.4, 12], [0.8, -8], [1.2, 10], [1.6, -6], [2.2, 4], [3.0, 0]]),
      flatBezierCurve('ParamAngleZ', [[0, 0], [0.6, -8], [1.4, 8], [2.2, -3], [3.0, 0]]),
      flatBezierCurve('ParamBodyAngleY', [[0, 0], [0.4, 6], [0.8, -3], [1.2, 6], [1.6, -2], [2.2, 3], [3.0, 0]]),
      flatBezierCurve('ParamBodyAngleZ', [[0, 0], [0.7, -5], [1.5, 5], [2.3, -2], [3.0, 0]]),
      flatBezierCurve('ParamEyeLSmile', [[0, 0], [0.3, 1], [2.4, 1], [3.0, 0]]),
      flatBezierCurve('ParamEyeRSmile', [[0, 0], [0.3, 1], [2.4, 1], [3.0, 0]]),
      flatBezierCurve('ParamEyeLOpen', [[0, 1], [0.3, 0], [2.4, 0], [3.0, 1]]),
      flatBezierCurve('ParamEyeROpen', [[0, 1], [0.3, 0], [2.4, 0], [3.0, 1]]),
      flatBezierCurve('ParamBrowLY', [[0, 0], [0.3, 0.6], [2.4, 0.6], [3.0, 0]]),
      flatBezierCurve('ParamBrowRY', [[0, 0], [0.3, 0.6], [2.4, 0.6], [3.0, 0]]),
      flatBezierCurve('ParamCheek', [[0, 0], [0.3, 0.8], [2.4, 0.8], [3.0, 0]]),
      flatBezierCurve('ParamMouthForm', [[0, 1], [3.0, 1]]),
      flatBezierCurve('ParamMouthOpenY', [[0, 0], [0.35, 0.8], [0.9, 0.4], [1.3, 0.7], [2.0, 0.5], [2.6, 0], [3.0, 0]]),
      flatBezierCurve('ParamShoulder', [[0, 0], [0.4, 0.8], [0.9, 0.2], [1.3, 0.7], [2.0, 0.3], [2.6, 0], [3.0, 0]]),
    ],
  },
  {
    id: 'hiyori_wink',
    name: 'Hiyori Wink',
    nameZh: 'Hiyori 眨眼',
    description: 'shinshin86 Hiyori ウィンク：右眼闭合笑弧 + 歪头 -12° + 俏皮微张口',
    duration: 2.0,
    fadeIn: 0.5,
    fadeOut: 0.5,
    curves: [
      flatBezierCurve('ParamEyeROpen', [[0, 1], [0.3, 0], [1.2, 0], [1.5, 1], [2.0, 1]]),
      flatBezierCurve('ParamEyeRSmile', [[0, 0], [0.3, 1], [1.2, 1], [1.5, 0], [2.0, 0]]),
      flatBezierCurve('ParamEyeLOpen', [[0, 1], [2.0, 1]]),
      flatBezierCurve('ParamBrowRY', [[0, 0], [0.3, -0.3], [1.2, -0.3], [1.6, 0], [2.0, 0]]),
      flatBezierCurve('ParamAngleX', [[0, 0], [0.35, 6], [1.3, 6], [2.0, 0]]),
      flatBezierCurve('ParamAngleZ', [[0, 0], [0.35, -12], [1.3, -12], [2.0, 0]]),
      flatBezierCurve('ParamBodyAngleZ', [[0, 0], [0.4, -4], [1.3, -4], [2.0, 0]]),
      flatBezierCurve('ParamMouthForm', [[0, 1], [2.0, 1]]),
      flatBezierCurve('ParamMouthOpenY', [[0, 0], [0.35, 0.5], [1.2, 0.3], [1.7, 0], [2.0, 0]]),
    ],
  },
  {
    id: 'hiyori_nod',
    name: 'Hiyori Nod',
    nameZh: 'Hiyori 点头',
    description: 'shinshin86 Hiyori うなずき：轻柔双点头（-22° → -4° → -18°）配半合眼',
    duration: 2.2,
    fadeIn: 0.4,
    fadeOut: 0.5,
    curves: [
      flatBezierCurve('ParamAngleY', [[0, 0], [0.35, -22], [0.7, -4], [1.0, -18], [1.5, 0], [2.2, 0]]),
      flatBezierCurve('ParamBodyAngleY', [[0, 0], [0.4, -3], [1.1, -2], [1.6, 0], [2.2, 0]]),
      flatBezierCurve('ParamEyeLOpen', [[0, 1], [0.35, 0.55], [0.7, 0.9], [1.0, 0.6], [1.5, 1], [2.2, 1]]),
      flatBezierCurve('ParamEyeROpen', [[0, 1], [0.35, 0.55], [0.7, 0.9], [1.0, 0.6], [1.5, 1], [2.2, 1]]),
      flatBezierCurve('ParamBrowLY', [[0, 0], [0.35, 0.3], [1.5, 0], [2.2, 0]]),
      flatBezierCurve('ParamBrowRY', [[0, 0], [0.35, 0.3], [1.5, 0], [2.2, 0]]),
      flatBezierCurve('ParamMouthForm', [[0, 1], [2.2, 1]]),
    ],
  },
  {
    id: 'hiyori_thinking',
    name: 'Hiyori Thinking',
    nameZh: 'Hiyori 思考',
    description: 'shinshin86 Hiyori 考え中：歪头 +14° 视线斜上方游移 + 微微皱眉停顿',
    duration: 4.0,
    fadeIn: 0.5,
    fadeOut: 0.5,
    curves: [
      flatBezierCurve('ParamAngleX', [[0, 0], [0.8, -12], [3.2, -12], [4.0, 0]]),
      flatBezierCurve('ParamAngleY', [[0, 0], [0.8, 6], [3.2, 6], [4.0, 0]]),
      flatBezierCurve('ParamAngleZ', [[0, 0], [0.8, 14], [3.2, 14], [4.0, 0]]),
      flatBezierCurve('ParamEyeBallX', [[0, 0], [0.7, -0.8], [2.0, -0.8], [2.4, -0.5], [3.2, -0.8], [4.0, 0]]),
      flatBezierCurve('ParamEyeBallY', [[0, 0], [0.7, 0.7], [3.2, 0.7], [4.0, 0]]),
      flatBezierCurve('ParamEyeLOpen', [[0, 1], [0.8, 0.75], [3.2, 0.75], [4.0, 1]]),
      flatBezierCurve('ParamEyeROpen', [[0, 1], [0.8, 0.75], [3.2, 0.75], [4.0, 1]]),
      flatBezierCurve('ParamBrowLY', [[0, 0], [0.8, -0.3], [3.2, -0.3], [4.0, 0]]),
      flatBezierCurve('ParamBrowRY', [[0, 0], [0.8, -0.3], [3.2, -0.3], [4.0, 0]]),
      flatBezierCurve('ParamBrowLForm', [[0, 0], [0.8, -0.7], [3.2, -0.7], [4.0, 0]]),
      flatBezierCurve('ParamBrowRForm', [[0, 0], [0.8, -0.7], [3.2, -0.7], [4.0, 0]]),
      flatBezierCurve('ParamBrowLAngle', [[0, 0], [0.8, -0.5], [3.2, -0.5], [4.0, 0]]),
      flatBezierCurve('ParamBrowRAngle', [[0, 0], [0.8, -0.5], [3.2, -0.5], [4.0, 0]]),
      flatBezierCurve('ParamMouthForm', [[0, 1], [0.8, -1.2], [3.2, -1.2], [4.0, 1]]),
      flatBezierCurve('ParamMouthOpenY', [[0, 0], [4.0, 0]]),
      flatBezierCurve('ParamBodyAngleZ', [[0, 0], [0.9, 6], [3.2, 6], [4.0, 0]]),
    ],
  },
  {
    id: 'hiyori_surprised',
    name: 'Hiyori Surprised',
    nameZh: 'Hiyori 惊讶',
    description: 'shinshin86 Hiyori びっくり：0.15s 快速瞪眼后仰 + 耸肩张口保持再缓落',
    duration: 2.5,
    fadeIn: 0.2,
    fadeOut: 0.5,
    curves: [
      flatBezierCurve('ParamEyeLOpen', [[0, 1], [0.15, 1.2], [1.4, 1.2], [2.0, 1], [2.5, 1]]),
      flatBezierCurve('ParamEyeROpen', [[0, 1], [0.15, 1.2], [1.4, 1.2], [2.0, 1], [2.5, 1]]),
      flatBezierCurve('ParamBrowLY', [[0, 0], [0.15, 1], [1.4, 1], [2.0, 0], [2.5, 0]]),
      flatBezierCurve('ParamBrowRY', [[0, 0], [0.15, 1], [1.4, 1], [2.0, 0], [2.5, 0]]),
      flatBezierCurve('ParamBrowLForm', [[0, 0], [0.15, 0.3], [1.4, 0.3], [2.0, 0], [2.5, 0]]),
      flatBezierCurve('ParamBrowRForm', [[0, 0], [0.15, 0.2], [1.4, 0.2], [2.0, 0], [2.5, 0]]),
      flatBezierCurve('ParamMouthForm', [[0, 1], [0.15, -1.5], [1.4, -1.5], [2.1, 1], [2.5, 1]]),
      flatBezierCurve('ParamMouthOpenY', [[0, 0], [0.15, 0.9], [1.4, 0.8], [2.1, 0], [2.5, 0]]),
      flatBezierCurve('ParamAngleY', [[0, 0], [0.15, 18], [0.5, 12], [1.4, 12], [2.1, 0], [2.5, 0]]),
      flatBezierCurve('ParamBodyAngleY', [[0, 0], [0.18, 8], [1.4, 6], [2.2, 0], [2.5, 0]]),
      flatBezierCurve('ParamShoulder', [[0, 0], [0.15, 1], [1.4, 0.8], [2.1, 0], [2.5, 0]]),
    ],
  },
  {
    id: 'hiyori_shy',
    name: 'Hiyori Shy',
    nameZh: 'Hiyori 害羞',
    description: 'shinshin86 Hiyori 照れる：低头侧避视线 + 全脸红晕 + 反向身体微倾与微耸肩',
    duration: 4.0,
    fadeIn: 0.5,
    fadeOut: 0.5,
    curves: [
      flatBezierCurve('ParamCheek', [[0, 0], [0.6, 1], [3.4, 1], [4.0, 0]]),
      flatBezierCurve('ParamAngleX', [[0, 0], [0.8, 10], [2.0, 6], [3.3, 9], [4.0, 0]]),
      flatBezierCurve('ParamAngleY', [[0, 0], [0.7, -14], [3.3, -12], [4.0, 0]]),
      flatBezierCurve('ParamAngleZ', [[0, 0], [0.9, 7], [2.2, 4], [3.3, 7], [4.0, 0]]),
      flatBezierCurve('ParamEyeBallX', [[0, 0], [0.7, 0.6], [2.0, 0.4], [3.3, 0.6], [4.0, 0]]),
      flatBezierCurve('ParamEyeBallY', [[0, 0], [0.7, -0.6], [3.3, -0.5], [4.0, 0]]),
      flatBezierCurve('ParamEyeLOpen', [[0, 1], [0.7, 0.65], [3.3, 0.65], [4.0, 1]]),
      flatBezierCurve('ParamEyeROpen', [[0, 1], [0.7, 0.65], [3.3, 0.65], [4.0, 1]]),
      flatBezierCurve('ParamEyeLSmile', [[0, 0], [0.7, 0.5], [3.3, 0.5], [4.0, 0]]),
      flatBezierCurve('ParamEyeRSmile', [[0, 0], [0.7, 0.5], [3.3, 0.5], [4.0, 0]]),
      flatBezierCurve('ParamBrowLY', [[0, 0], [0.7, -0.2], [3.3, -0.2], [4.0, 0]]),
      flatBezierCurve('ParamBrowRY', [[0, 0], [0.7, -0.2], [3.3, -0.2], [4.0, 0]]),
      flatBezierCurve('ParamBrowLForm', [[0, 0], [0.7, -0.6], [3.3, -0.6], [4.0, 0]]),
      flatBezierCurve('ParamBrowRForm', [[0, 0], [0.7, -0.6], [3.3, -0.6], [4.0, 0]]),
      flatBezierCurve('ParamMouthForm', [[0, 1], [0.7, 0.3], [3.3, 0.3], [4.0, 1]]),
      flatBezierCurve('ParamMouthOpenY', [[0, 0], [0.7, 0.15], [3.3, 0.1], [4.0, 0]]),
      flatBezierCurve('ParamBodyAngleZ', [[0, 0], [1.0, -6], [2.2, -3], [3.4, -6], [4.0, 0]]),
      flatBezierCurve('ParamShoulder', [[0, 0], [0.7, 0.5], [3.3, 0.5], [4.0, 0]]),
    ],
  },
  {
    id: 'hiyori_shakehead',
    name: 'Hiyori Shake Head',
    nameZh: 'Hiyori 摇头',
    description: 'shinshin86 Hiyori 首ふり：衰减左右摇头（-24° → +20° → -16° → +10° → 0°）配微滞后身转',
    duration: 2.4,
    fadeIn: 0.4,
    fadeOut: 0.5,
    curves: [
      flatBezierCurve('ParamAngleX', [[0, 0], [0.3, -24], [0.7, 20], [1.1, -16], [1.5, 10], [1.9, 0], [2.4, 0]]),
      flatBezierCurve('ParamBodyAngleX', [[0, 0], [0.35, -4], [0.75, 4], [1.15, -3], [1.55, 2], [2.0, 0], [2.4, 0]]),
      flatBezierCurve('ParamEyeLOpen', [[0, 1], [0.3, 0.7], [1.5, 0.7], [1.9, 1], [2.4, 1]]),
      flatBezierCurve('ParamEyeROpen', [[0, 1], [0.3, 0.7], [1.5, 0.7], [1.9, 1], [2.4, 1]]),
      flatBezierCurve('ParamBrowLForm', [[0, 0], [0.3, -0.5], [1.6, -0.5], [2.1, 0], [2.4, 0]]),
      flatBezierCurve('ParamBrowRForm', [[0, 0], [0.3, -0.5], [1.6, -0.5], [2.1, 0], [2.4, 0]]),
      flatBezierCurve('ParamMouthForm', [[0, 1], [0.3, -0.8], [1.6, -0.8], [2.1, 1], [2.4, 1]]),
    ],
  },
];

export const HIYORI_SAMPLE_MOTIONS: MotionClip[] = HIYORI_SPECS.map((spec) => {
  const parsed = parseMotion3Json(
    {
      Version: 3,
      Meta: {
        Duration: snap(spec.duration),
        Fps: FPS,
        Loop: false,
        AreBeziersRestricted: true,
        FadeInTime: spec.fadeIn,
        FadeOutTime: spec.fadeOut,
      },
      Curves: spec.curves,
    },
    `${spec.id}.motion3.json`
  );
  return {
    ...parsed,
    id: spec.id,
    name: spec.name,
    nameZh: spec.nameZh,
    description: spec.description,
    fadeIn: spec.fadeIn,
    fadeOut: spec.fadeOut,
  };
});
