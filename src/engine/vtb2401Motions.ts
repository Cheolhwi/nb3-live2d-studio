import type { MotionClip } from '../types/live2d';
import { parseMotion3Json } from './motion3Parser';

/**
 * Curated 60 FPS Live2D Cubism 3 `.motion3.json` motion library adapted from
 * real commercial VTuber curves (`VTB-LIVE-2401` 动画/*.motion3.json):
 *   - 待机-睡觉 (`vtb_sleep_idle`, 15.85s): authentic 60fps dozing head-drop curve
 *   - 表情-wink (`vtb_wink`, 3.0s): anticipation dip -> pop -> 230ms wink + tongue-out -> hold
 *   - 表情-震惊 (`vtb_shock`, 2.0s): 250ms shock snap + 55ms high-frequency micro-tremble
 *   - 表情-生气 (`vtb_angry`, 3.0s): 3.0s sinusoidal huffing/fuming cycle + puffed cheeks
 *   - Plus 4 matched 60fps VTuber everyday interactions (nod, shake_no, shy_fidget, happy_sway)
 *
 * Every clip is parsed through `parseMotion3Json` so runtime playback uses exact
 * Cubism Bezier `evaluateCubismSegments` and `.motion3.json` export preserves exact curves.
 */

const FPS = 60;

function snap60(t: number): number {
  return Math.round((Math.round(t * FPS) / FPS) * 1000) / 1000;
}

function round3(v: number): number {
  return Math.round(v * 1000) / 1000;
}

function flatBezierCurve(id: string, keys: ReadonlyArray<readonly [number, number]>) {
  const snapped = keys.map(([t, v]) => [snap60(t), round3(v)] as const);
  const seg: number[] = [snapped[0][0], snapped[0][1]];
  for (let i = 0; i < snapped.length - 1; i++) {
    const [t0, v0] = snapped[i];
    const [t1, v1] = snapped[i + 1];
    const dt = (t1 - t0) / 3;
    seg.push(1, round3(t0 + dt), v0, round3(t1 - dt), v1, t1, v1);
  }
  return { Target: 'Parameter', Id: id, Segments: seg };
}

function rawCurve(id: string, segments: number[]) {
  return { Target: 'Parameter', Id: id, Segments: segments };
}

/**
 * Generates VTB-LIVE-2401 `表情-震惊.motion3.json`'s signature ~55ms high-frequency
 * shock micro-tremble across [0.25s .. 1.75s] with smooth ramp-in/out.
 */
function buildShockTrembleCurve(id: string, amp: number, phaseInvert = false) {
  const keys: Array<readonly [number, number]> = [[0, 0], [0.22, 0]];
  const step = 1 / 18; // ~55.6ms half-cycle matching VTB-LIVE-2401 Paramangry3 (0.055s)
  let sign = phaseInvert ? -1 : 1;
  for (let t = 0.25; t <= 1.72; t += step) {
    keys.push([t, round3(sign * amp)]);
    sign = -sign;
  }
  keys.push([1.82, 0], [2.0, 0]);
  return flatBezierCurve(id, keys);
}

interface VtbMotionSpec {
  id: string;
  name: string;
  nameZh: string;
  description: string;
  duration: number;
  fadeIn: number;
  fadeOut: number;
  loop?: boolean;
  curves: Array<{ Target: string; Id: string; Segments: number[] }>;
}

const VTB2401_SPECS: VtbMotionSpec[] = [
  // 1. 待机-睡觉 (15.85s, 60fps — exact ParamAngleY dozing head-drop curve from VTB-LIVE-2401)
  {
    id: 'vtb_sleep_idle',
    name: 'Sleepy Doze',
    nameZh: '瞌睡打盹',
    description: '60fps 商业级打盹待机曲线：闭眼轻歪头、缓慢低头点头惊醒与深呼吸循环',
    duration: 15.85,
    fadeIn: 0.45,
    fadeOut: 0.45,
    loop: true,
    curves: [
      rawCurve('ParamEyeLOpen', [0, 0, 0, 15.85, 0]),
      rawCurve('ParamEyeROpen', [0, 0, 0, 15.85, 0]),
      rawCurve('ParamEyeLSmile', [0, 0.15, 0, 15.85, 0.15]),
      rawCurve('ParamEyeRSmile', [0, 0.15, 0, 15.85, 0.15]),
      rawCurve('ParamBrowLY', [0, -0.3, 0, 15.85, -0.3]),
      rawCurve('ParamBrowRY', [0, -0.3, 0, 15.85, -0.3]),
      rawCurve('ParamMouthForm', [0, -0.55, 0, 15.85, -0.55]),
      rawCurve('ParamMouthOpenY', [0, 0.08, 0, 15.85, 0.08]),
      rawCurve('ParamMouthPucker', [0, 0.25, 0, 15.85, 0.25]),
      rawCurve('ParamAngleZ', [0, -5, 0, 15.85, -5]),
      // Exact 60fps Bezier dozing curve from VTB-LIVE-2401/动画/待机-睡觉.motion3.json
      rawCurve('ParamAngleY', [
        0, 0,
        1, 0.522, -5.85, 1.044, -13, 1.567, -13,
        1, 2.283, -13, 3, 0, 3.717, 0,
        1, 4.367, 0, 5.017, -3.082, 5.667, -12,
        1, 5.761, -13.296, 5.856, -24, 5.95, -24,
        1, 6.028, -24, 6.106, -20.31, 6.183, -18,
        1, 6.617, -5.129, 7.05, 0, 7.483, 0,
        1, 7.994, 0, 8.506, -8, 9.017, -8,
        1, 9.478, -8, 9.939, 4.819, 10.4, 0,
        1, 11.011, 0, 11.622, -10, 12.233, -10,
        1, 12.9, -10, 13.567, 8, 14.233, 8,
        1, 14.772, 8, 15.311, 4.535, 15.85, 0,
      ]),
      flatBezierCurve('ParamBodyAngleY', [
        [0, 0], [1.6, -2.5], [3.7, 0], [5.95, -4.5], [7.5, 0],
        [9.0, -1.8], [10.4, 0], [12.2, -2.2], [14.2, 1.5], [15.85, 0],
      ]),
      flatBezierCurve('ParamBodyAngleZ', [
        [0, -2.0], [5.95, -3.2], [7.5, -1.5], [12.2, -2.8], [15.85, -2.0],
      ]),
      flatBezierCurve('ParamBreath', [
        [0, 0.25], [2.0, 0.95], [4.0, 0.2], [6.0, 0.9], [8.0, 0.2],
        [10.0, 0.95], [12.0, 0.2], [14.0, 0.95], [15.85, 0.25],
      ]),
    ],
  },

  // 2. 表情-wink (3.0s, 60fps — exact timing & curves from VTB-LIVE-2401/动画/表情-wink.motion3.json)
  {
    id: 'vtb_wink',
    name: 'Playful Wink',
    nameZh: '俏皮 Wink',
    description: '60fps 商业级 Wink 吐舌：预备低头 → 轻抬头 → 230ms 眨左眼配歪头吐舌 → 柔和回正',
    duration: 3.0,
    fadeIn: 0.2,
    fadeOut: 0.3,
    curves: [
      rawCurve('ParamMouthForm', [
        0, 0.25, 0, 0.117, 0.25,
        1, 0.283, 0.25, 0.45, 1, 0.617, 1,
        1, 1.244, 1, 1.872, 1, 2.5, 1,
        1, 2.628, 1, 2.756, 0.25, 2.883, 0.25, 0, 3, 0.25,
      ]),
      rawCurve('ParamEyeLOpen', [
        0, 1,
        1, 0.317, 1, 0.633, 1, 0.95, 1,
        1, 1.028, 1, 1.106, 0, 1.183, 0,
        1, 1.622, 0, 2.061, 0, 2.5, 0,
        1, 2.628, 0, 2.756, 1, 2.883, 1, 0, 3, 1,
      ]),
      rawCurve('ParamEyeROpen', [0, 1, 0, 3, 1]),
      // Map VTB-LIVE-2401 EyeL/RSquint onto EyeSmile for warm smiling cheeks & eyelid curve
      rawCurve('ParamEyeLSmile', [
        0, 0, 0, 0.117, 0,
        1, 0.283, 0, 0.45, 1, 0.617, 1,
        1, 1.244, 1, 1.872, 1, 2.5, 1,
        1, 2.628, 1, 2.756, 0, 2.883, 0, 0, 3, 0,
      ]),
      rawCurve('ParamEyeRSmile', [
        0, 0, 0, 0.117, 0,
        1, 0.283, 0, 0.45, 0.55, 0.617, 0.55,
        1, 1.244, 0.55, 1.872, 0.55, 2.5, 0.55,
        1, 2.628, 0.55, 2.756, 0, 2.883, 0, 0, 3, 0,
      ]),
      rawCurve('ParamMouthX', [
        0, 0, 0, 0.95, 0,
        1, 1.028, 0, 1.106, 0.6, 1.183, 0.6,
        1, 1.622, 0.6, 2.061, 0.6, 2.5, 0.6,
        1, 2.628, 0.6, 2.756, 0, 2.883, 0, 0, 3, 0,
      ]),
      rawCurve('ParamMouthOpenY', [
        0, 0, 0, 0.95, 0,
        1, 1.028, 0, 1.106, 0.42, 1.183, 0.42,
        1, 1.622, 0.42, 2.061, 0.36, 2.5, 0.36,
        1, 2.628, 0.36, 2.756, 0, 2.883, 0, 0, 3, 0,
      ]),
      rawCurve('ParamTongueOut', [
        0, 0, 0, 0.95, 0,
        1, 1.028, 0, 1.106, 1, 1.183, 1,
        1, 1.422, 1, 1.661, 1, 1.9, 1,
        1, 2.144, 1, 2.389, 0, 2.633, 0, 0, 3, 0,
      ]),
      rawCurve('ParamAngleX', [
        0, 0,
        1, 0.144, 0, 0.289, -2, 0.433, -2,
        1, 0.589, -2, 0.744, 3, 0.9, 3,
        1, 1.5, 3, 2.2, 2, 2.7, 0, 0, 3, 0,
      ]),
      rawCurve('ParamAngleY', [
        0, 0,
        1, 0.144, 0, 0.289, -8, 0.433, -8,
        1, 0.589, -8, 0.744, 8, 0.9, 8,
        1, 0.994, 8, 1.089, 1.453, 1.183, -2,
        1, 1.244, -4.234, 1.306, -4, 1.367, -4,
        1, 1.789, -4, 2.211, 0, 2.633, 0, 0, 3, 0,
      ]),
      rawCurve('ParamAngleZ', [
        0, 0,
        1, 0.267, 0, 0.533, 0, 0.8, 0,
        1, 0.911, 0, 1.022, 2.5, 1.133, 7.5,
        1, 1.2, 9.2, 1.267, 9.6, 1.333, 9.6,
        1, 1.528, 9.6, 1.722, 9.6, 1.917, 9.4,
        1, 2.156, 9.2, 2.394, -0.8, 2.633, -0.8,
        1, 2.756, -0.8, 2.878, 0, 3, 0,
      ]),
      flatBezierCurve('ParamBodyAngleZ', [[0, 0], [0.85, 0], [1.3, 4.2], [2.3, 3.8], [2.85, 0], [3.0, 0]]),
      flatBezierCurve('ParamCheek', [[0, 0.22], [0.6, 0.75], [2.4, 0.75], [2.95, 0.22], [3.0, 0.22]]),
      flatBezierCurve('ParamEyeStarry', [[0, 0], [1.1, 0.45], [2.4, 0.45], [2.9, 0], [3.0, 0]]),
    ],
  },

  // 3. 表情-震惊 (2.0s, 60fps — exact timing + 55ms shock tremble from VTB-LIVE-2401/动画/表情-震惊.motion3.json)
  {
    id: 'vtb_shock',
    name: 'Shock Tremble',
    nameZh: '震惊颤抖',
    description: '60fps 商业级震惊：250ms 瞬开大眼挑眉倒吸气 + 55ms 高频惊吓微颤 → 干脆回稳',
    duration: 2.0,
    fadeIn: 0.12,
    fadeOut: 0.24,
    curves: [
      rawCurve('ParamMouthForm', [
        0, 0.25,
        1, 0.083, 0.25, 0.167, -1, 0.25, -1,
        1, 0.75, -1, 1.25, -1, 1.75, -1,
        1, 1.833, -1, 1.917, 0.25, 2, 0.25,
      ]),
      rawCurve('ParamMouthOpenY', [
        0, 0,
        1, 0.083, 0, 0.167, 0.52, 0.25, 0.52,
        1, 0.75, 0.52, 1.25, 0.52, 1.75, 0.52,
        1, 1.833, 0.52, 1.917, 0, 2, 0,
      ]),
      flatBezierCurve('ParamMouthFunnel', [[0, 0], [0.22, 0.55], [1.75, 0.55], [1.95, 0], [2.0, 0]]),
      rawCurve('ParamEyeLOpen', [
        0, 1,
        1, 0.083, 1, 0.167, 1.25, 0.25, 1.25,
        1, 0.75, 1.25, 1.25, 1.25, 1.75, 1.25,
        1, 1.833, 1.25, 1.917, 1, 2, 1,
      ]),
      rawCurve('ParamEyeROpen', [
        0, 1,
        1, 0.083, 1, 0.167, 1.25, 0.25, 1.25,
        1, 0.75, 1.25, 1.25, 1.25, 1.75, 1.25,
        1, 1.833, 1.25, 1.917, 1, 2, 1,
      ]),
      rawCurve('ParamBrowLY', [
        0, 0,
        1, 0.083, 0, 0.167, 1, 0.25, 1,
        1, 0.75, 1, 1.25, 1, 1.75, 1,
        1, 1.833, 1, 1.917, 0, 2, 0,
      ]),
      rawCurve('ParamBrowRY', [
        0, 0,
        1, 0.083, 0, 0.167, 1, 0.25, 1,
        1, 0.75, 1, 1.25, 1, 1.75, 1,
        1, 1.833, 1, 1.917, 0, 2, 0,
      ]),
      flatBezierCurve('ParamBrowLForm', [[0, 0], [0.22, 0.65], [1.75, 0.65], [1.95, 0], [2.0, 0]]),
      flatBezierCurve('ParamBrowRForm', [[0, 0], [0.22, 0.65], [1.75, 0.65], [1.95, 0], [2.0, 0]]),
      // Recoil + 55ms high-frequency tremble adapted from VTB-LIVE-2401 Paramangry3
      flatBezierCurve('ParamAngleY', [[0, 0], [0.2, 9], [0.35, 6], [1.72, 5.5], [1.95, 0], [2.0, 0]]),
      flatBezierCurve('ParamBodyAngleY', [[0, 0], [0.22, -4.5], [0.4, -3.0], [1.72, -2.5], [1.98, 0], [2.0, 0]]),
      flatBezierCurve('ParamBodyOffsetY', [[0, 0], [0.16, 0.35], [0.32, 0.08], [1.75, 0.04], [2.0, 0]]),
      buildShockTrembleCurve('ParamEyeBallX', 0.08, false),
      buildShockTrembleCurve('ParamEyeBallY', 0.06, true),
      buildShockTrembleCurve('ParamAngleZ', 1.35, false),
      flatBezierCurve('ParamCheek', [[0, 0.22], [0.2, 0.04], [1.75, 0.04], [2.0, 0.22]]),
    ],
  },

  // 4. 表情-生气 (3.0s, 60fps — exact 3.0s sinusoidal huffing cycle from VTB-LIVE-2401/动画/表情-生气.motion3.json)
  {
    id: 'vtb_angry',
    name: 'Angry Huff',
    nameZh: '气呼呼鼓腮',
    description: '60fps 生气循环：锐利八字眉 + 鼓腮撇嘴 + 节奏性气呼呼摇晃与急促呼吸',
    duration: 3.0,
    fadeIn: 0.2,
    fadeOut: 0.3,
    curves: [
      // Exact 3.0s sinusoidal Bezier phase from VTB-LIVE-2401 Paramangry / Paramangry2
      rawCurve('ParamAngleZ', [
        0, 0,
        1, 0.25, 2.7, 0.5, 6.2, 0.75, 6.2,
        1, 1.0, 6.2, 1.25, 4.1, 1.5, 0,
        1, 1.75, -4.1, 2.0, -6.2, 2.25, -6.2,
        1, 2.5, -6.2, 2.75, -2.7, 3.0, 0,
      ]),
      rawCurve('ParamAngleX', [
        0, 0,
        1, 0.25, -3.2, 0.5, -7.0, 0.75, -7.0,
        1, 1.0, -7.0, 1.25, -4.6, 1.5, 0,
        1, 1.75, 4.6, 2.0, 7.0, 2.25, 7.0,
        1, 2.5, 7.0, 2.75, 3.2, 3.0, 0,
      ]),
      rawCurve('ParamBodyAngleZ', [
        0, 0,
        1, 0.25, -1.6, 0.5, -3.5, 0.75, -3.5,
        1, 1.0, -3.5, 1.25, -2.3, 1.5, 0,
        1, 1.75, 2.3, 2.0, 3.5, 2.25, 3.5,
        1, 2.5, 3.5, 2.75, 1.6, 3.0, 0,
      ]),
      flatBezierCurve('ParamAngleY', [[0, 0], [0.5, -5], [1.5, -3], [2.0, -6], [2.75, 0], [3.0, 0]]),
      flatBezierCurve('ParamBrowLY', [[0, 0], [0.22, -0.72], [2.65, -0.72], [2.95, 0], [3.0, 0]]),
      flatBezierCurve('ParamBrowRY', [[0, 0], [0.22, -0.72], [2.65, -0.72], [2.95, 0], [3.0, 0]]),
      flatBezierCurve('ParamBrowLAngle', [[0, 0], [0.22, -0.95], [2.65, -0.95], [2.95, 0], [3.0, 0]]),
      flatBezierCurve('ParamBrowRAngle', [[0, 0], [0.22, -0.95], [2.65, -0.95], [2.95, 0], [3.0, 0]]),
      flatBezierCurve('ParamBrowLForm', [[0, 0], [0.22, -0.6], [2.65, -0.6], [2.95, 0], [3.0, 0]]),
      flatBezierCurve('ParamBrowRForm', [[0, 0], [0.22, -0.6], [2.65, -0.6], [2.95, 0], [3.0, 0]]),
      flatBezierCurve('ParamEyeLOpen', [[0, 1], [0.25, 0.78], [2.65, 0.78], [2.95, 1], [3.0, 1]]),
      flatBezierCurve('ParamEyeROpen', [[0, 1], [0.25, 0.78], [2.65, 0.78], [2.95, 1], [3.0, 1]]),
      flatBezierCurve('ParamMouthForm', [[0, 0.25], [0.22, -0.82], [2.65, -0.82], [2.95, 0.25], [3.0, 0.25]]),
      flatBezierCurve('ParamMouthPucker', [[0, 0], [0.25, 0.55], [2.65, 0.55], [2.95, 0], [3.0, 0]]),
      flatBezierCurve('ParamCheekPuff', [[0, 0], [0.25, 0.92], [1.4, 0.75], [2.0, 0.95], [2.65, 0.85], [2.95, 0], [3.0, 0]]),
      flatBezierCurve('ParamCheek', [[0, 0.22], [0.25, 0.58], [2.65, 0.58], [2.95, 0.22], [3.0, 0.22]]),
      flatBezierCurve('ParamBreath', [[0, 0.5], [0.45, 1.0], [0.95, 0.15], [1.45, 1.0], [1.95, 0.15], [2.45, 0.95], [3.0, 0.5]]),
    ],
  },

  // 5. 点头赞同 (1.9s, 60fps — warm double nod with natural blink & VOR gaze lock)
  {
    id: 'vtb_nod',
    name: 'Warm Nod',
    nameZh: '点头赞同',
    description: '轻柔双点头（-20° → -3° → -14°）配微笑眨眼与眼神对视',
    duration: 1.9,
    fadeIn: 0.2,
    fadeOut: 0.3,
    curves: [
      flatBezierCurve('ParamAngleY', [[0, 0], [0.16, 4], [0.44, -20], [0.76, -2], [1.06, -14], [1.48, 1.5], [1.78, 0], [1.9, 0]]),
      flatBezierCurve('ParamAngleZ', [[0, 0], [0.48, 4.5], [1.1, 3.2], [1.72, 0], [1.9, 0]]),
      flatBezierCurve('ParamBodyAngleY', [[0, 0], [0.48, -3.2], [1.12, -2.2], [1.75, 0], [1.9, 0]]),
      flatBezierCurve('ParamEyeBallY', [[0, 0], [0.44, 0.45], [0.76, 0.05], [1.06, 0.32], [1.65, 0], [1.9, 0]]),
      flatBezierCurve('ParamEyeLOpen', [[0, 1], [0.2, 1], [0.34, 0], [0.42, 0], [0.6, 0.92], [1.5, 1], [1.9, 1]]),
      flatBezierCurve('ParamEyeROpen', [[0, 1], [0.2, 1], [0.34, 0], [0.42, 0], [0.6, 0.92], [1.5, 1], [1.9, 1]]),
      flatBezierCurve('ParamEyeLSmile', [[0, 0], [0.48, 0.45], [1.25, 0.35], [1.78, 0], [1.9, 0]]),
      flatBezierCurve('ParamEyeRSmile', [[0, 0], [0.48, 0.45], [1.25, 0.35], [1.78, 0], [1.9, 0]]),
      flatBezierCurve('ParamBrowLY', [[0, 0], [0.42, 0.32], [1.45, 0], [1.9, 0]]),
      flatBezierCurve('ParamBrowRY', [[0, 0], [0.42, 0.32], [1.45, 0], [1.9, 0]]),
      flatBezierCurve('ParamMouthForm', [[0, 0.25], [0.42, 0.85], [1.45, 0.72], [1.85, 0.25], [1.9, 0.25]]),
    ],
  },

  // 6. 摇头否定 (2.1s, 60fps — clean asymmetric head shake with lagged Z & body counter-sway)
  {
    id: 'vtb_shake_no',
    name: 'Head Shake',
    nameZh: '摇头否定',
    description: '干脆左右摇头（-18° → +16° → -9°）配滞后歪头与轻蹙眉',
    duration: 2.1,
    fadeIn: 0.18,
    fadeOut: 0.3,
    curves: [
      flatBezierCurve('ParamAngleX', [[0, 0], [0.16, 4], [0.48, -18], [0.92, 16], [1.34, -9], [1.76, 1.5], [2.0, 0], [2.1, 0]]),
      flatBezierCurve('ParamAngleZ', [[0, 0], [0.54, -5.5], [0.98, 5.0], [1.42, -2.5], [1.92, 0], [2.1, 0]]),
      flatBezierCurve('ParamAngleY', [[0, 0], [0.5, -3.5], [0.95, -2.5], [1.8, 0], [2.1, 0]]),
      flatBezierCurve('ParamBodyAngleX', [[0, 0], [0.56, -4], [1.02, 3.5], [1.48, -1.8], [1.98, 0], [2.1, 0]]),
      flatBezierCurve('ParamEyeBallX', [[0, 0], [0.48, 0.42], [0.92, -0.38], [1.34, 0.2], [1.9, 0], [2.1, 0]]),
      flatBezierCurve('ParamBrowLY', [[0, 0], [0.35, -0.3], [1.45, -0.25], [1.95, 0], [2.1, 0]]),
      flatBezierCurve('ParamBrowRY', [[0, 0], [0.35, -0.3], [1.45, -0.25], [1.95, 0], [2.1, 0]]),
      flatBezierCurve('ParamBrowLAngle', [[0, 0], [0.35, -0.38], [1.45, -0.32], [1.95, 0], [2.1, 0]]),
      flatBezierCurve('ParamBrowRAngle', [[0, 0], [0.35, -0.38], [1.45, -0.32], [1.95, 0], [2.1, 0]]),
      flatBezierCurve('ParamMouthForm', [[0, 0.25], [0.35, -0.42], [1.5, -0.38], [2.0, 0.25], [2.1, 0.25]]),
    ],
  },

  // 7. 害羞躲闪 (2.8s, 60fps — bashful blush + shy glance away & peek back)
  {
    id: 'vtb_shy_fidget',
    name: 'Shy Blush',
    nameZh: '害羞脸红',
    description: '满颊泛红 + 歪头微微低眸躲闪 → 偷偷瞟回镜头微笑',
    duration: 2.8,
    fadeIn: 0.25,
    fadeOut: 0.35,
    curves: [
      flatBezierCurve('ParamAngleX', [[0, 0], [0.45, -14], [1.35, -12], [2.05, -6], [2.65, 0], [2.8, 0]]),
      flatBezierCurve('ParamAngleY', [[0, 0], [0.5, -10], [1.45, -8], [2.15, -4], [2.68, 0], [2.8, 0]]),
      flatBezierCurve('ParamAngleZ', [[0, 0], [0.52, 11], [1.45, 10], [2.15, 6], [2.7, 0], [2.8, 0]]),
      flatBezierCurve('ParamBodyAngleX', [[0, 0], [0.55, -5.5], [1.55, -4.5], [2.65, 0], [2.8, 0]]),
      flatBezierCurve('ParamBodyAngleZ', [[0, 0], [0.55, 4.5], [1.55, 4.0], [2.65, 0], [2.8, 0]]),
      flatBezierCurve('ParamEyeBallX', [[0, 0], [0.42, -0.45], [1.1, 0.55], [1.95, 0.45], [2.6, 0], [2.8, 0]]),
      flatBezierCurve('ParamEyeBallY', [[0, 0], [0.45, -0.22], [1.15, 0.25], [2.0, 0.18], [2.6, 0], [2.8, 0]]),
      flatBezierCurve('ParamEyeLOpen', [[0, 1], [0.22, 0], [0.3, 0], [0.5, 0.86], [2.25, 0.88], [2.72, 1], [2.8, 1]]),
      flatBezierCurve('ParamEyeROpen', [[0, 1], [0.22, 0], [0.3, 0], [0.5, 0.86], [2.25, 0.88], [2.72, 1], [2.8, 1]]),
      flatBezierCurve('ParamEyeLSmile', [[0, 0], [0.55, 0.32], [2.2, 0.38], [2.75, 0], [2.8, 0]]),
      flatBezierCurve('ParamEyeRSmile', [[0, 0], [0.55, 0.32], [2.2, 0.38], [2.75, 0], [2.8, 0]]),
      flatBezierCurve('ParamBrowLY', [[0, 0], [0.45, 0.24], [2.25, 0.22], [2.75, 0], [2.8, 0]]),
      flatBezierCurve('ParamBrowRY', [[0, 0], [0.45, 0.24], [2.25, 0.22], [2.75, 0], [2.8, 0]]),
      flatBezierCurve('ParamBrowLAngle', [[0, 0], [0.45, 0.58], [2.25, 0.52], [2.75, 0], [2.8, 0]]),
      flatBezierCurve('ParamBrowRAngle', [[0, 0], [0.45, 0.58], [2.25, 0.52], [2.75, 0], [2.8, 0]]),
      flatBezierCurve('ParamMouthForm', [[0, 0.25], [0.45, 0.52], [1.4, -0.15], [2.2, 0.58], [2.75, 0.25], [2.8, 0.25]]),
      flatBezierCurve('ParamMouthPucker', [[0, 0], [0.5, 0.45], [1.6, 0.52], [2.5, 0], [2.8, 0]]),
      flatBezierCurve('ParamCheek', [[0, 0.22], [0.38, 1.0], [2.3, 1.0], [2.78, 0.22], [2.8, 0.22]]),
    ],
  },

  // 8. 开心摇摆 (3.0s, 60fps — joyful closed-eye sway & starry sparkle bounce)
  {
    id: 'vtb_happy_sway',
    name: 'Happy Sway',
    nameZh: '开心摇摆',
    description: '笑眼星芒 + 欢快左右轻晃与呼吸起伏，充分带动头发与兽耳尾巴物理',
    duration: 3.0,
    fadeIn: 0.25,
    fadeOut: 0.35,
    curves: [
      flatBezierCurve('ParamAngleY', [[0, 0], [0.38, 10], [0.78, -5], [1.2, 9], [1.65, -4], [2.15, 6], [2.75, 0], [3.0, 0]]),
      flatBezierCurve('ParamAngleZ', [[0, 0], [0.55, -10], [1.35, 10], [2.15, -6], [2.8, 0], [3.0, 0]]),
      flatBezierCurve('ParamAngleX', [[0, 0], [0.55, -7], [1.35, 7], [2.15, -4], [2.8, 0], [3.0, 0]]),
      flatBezierCurve('ParamBodyAngleZ', [[0, 0], [0.62, -6], [1.42, 6], [2.22, -3.5], [2.85, 0], [3.0, 0]]),
      flatBezierCurve('ParamBodyAngleX', [[0, 0], [0.62, -4], [1.42, 4], [2.22, -2], [2.85, 0], [3.0, 0]]),
      flatBezierCurve('ParamBodyOffsetY', [[0, 0], [0.38, 0.32], [0.78, -0.14], [1.2, 0.28], [1.65, -0.1], [2.15, 0.18], [2.8, 0], [3.0, 0]]),
      flatBezierCurve('ParamEyeLOpen', [[0, 1], [0.25, 0], [2.35, 0], [2.72, 1], [3.0, 1]]),
      flatBezierCurve('ParamEyeROpen', [[0, 1], [0.25, 0], [2.35, 0], [2.72, 1], [3.0, 1]]),
      flatBezierCurve('ParamEyeLSmile', [[0, 0], [0.25, 1], [2.35, 1], [2.85, 0], [3.0, 0]]),
      flatBezierCurve('ParamEyeRSmile', [[0, 0], [0.25, 1], [2.35, 1], [2.85, 0], [3.0, 0]]),
      flatBezierCurve('ParamEyeStarry', [[0, 0], [0.3, 0.65], [2.4, 0.65], [2.9, 0], [3.0, 0]]),
      flatBezierCurve('ParamBrowLY', [[0, 0], [0.3, 0.55], [2.35, 0.55], [2.85, 0], [3.0, 0]]),
      flatBezierCurve('ParamBrowRY', [[0, 0], [0.3, 0.55], [2.35, 0.55], [2.85, 0], [3.0, 0]]),
      flatBezierCurve('ParamMouthForm', [[0, 0.25], [0.25, 1.0], [2.5, 1.0], [2.9, 0.25], [3.0, 0.25]]),
      flatBezierCurve('ParamMouthOpenY', [[0, 0], [0.35, 0.78], [0.9, 0.38], [1.3, 0.72], [2.0, 0.48], [2.6, 0], [3.0, 0]]),
      flatBezierCurve('ParamCheek', [[0, 0.22], [0.3, 0.85], [2.45, 0.85], [2.92, 0.22], [3.0, 0.22]]),
    ],
  },
];

export const VTB2401_MOTIONS: MotionClip[] = VTB2401_SPECS.map((spec) => {
  const parsed = parseMotion3Json(
    {
      Version: 3,
      Meta: {
        Duration: spec.duration,
        Fps: FPS,
        Loop: Boolean(spec.loop),
        AreBeziersRestricted: true,
        FadeInTime: spec.fadeIn,
        FadeOutTime: spec.fadeOut,
        CurveCount: spec.curves.length,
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
    source: 'motion3',
    sourceFormat: 'motion3',
  };
});

export const VTB2401_DEFAULT_COMBO_IDS: string[] = [
  'vtb_wink',
  'vtb_happy_sway',
  'vtb_shy_fidget',
  'vtb_nod',
];
