import {
  PARAM_DEFINITIONS,
  type EasingType,
  type MotionClip,
  type MotionKeyframe,
  type MotionTrack,
  type ParamId,
} from '../types/live2d';

export type KimodoFacialEmotion =
  | 'laugh'
  | 'happy_wave'
  | 'sleepy'
  | 'shy'
  | 'angry'
  | 'nod'
  | 'think'
  | 'surprise'
  | 'sad'
  | 'cheer'
  | 'neutral';

export interface NormalizedCurvePoint {
  readonly u: number;
  readonly v: number;
  readonly ease?: EasingType;
}

export interface OscillationSpec {
  readonly min: number;
  readonly max: number;
  readonly hz: number;
  readonly ease?: EasingType;
}

export interface ChannelSpec {
  readonly param: ParamId;
  readonly target?: number;
  readonly holdDrift?: number;
  readonly points?: readonly NormalizedCurvePoint[];
  readonly oscillation?: OscillationSpec;
  readonly lagSec?: number;
}

export interface BlinkProfile {
  readonly openLevel: number;
  readonly mode: 'periodic' | 'soft_single' | 'sleepy_droop';
  readonly intervalSec?: number;
  readonly closeSec?: number;
  readonly holdSec?: number;
  readonly openSec?: number;
}

export interface FacialPresetDefinition {
  readonly emotion: KimodoFacialEmotion;
  readonly label: string;
  readonly labelZh: string;
  readonly priority: number;
  readonly zhKeywords: readonly string[];
  readonly enKeywords: readonly string[];
  readonly blink: BlinkProfile;
  readonly vorEyeLock?: boolean;
  readonly channels: readonly ChannelSpec[];
}

interface ParamBounds {
  readonly min: number;
  readonly max: number;
  readonly defaultValue: number;
}

const PARAM_BOUNDS: Readonly<Record<ParamId, ParamBounds>> = (() => {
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

const DEFAULT_BLINK_CLOSE_SEC = 0.13;
const DEFAULT_BLINK_HOLD_SEC = 0.067;
const DEFAULT_BLINK_OPEN_SEC = 0.167;

export const FACIAL_PRESET_REGISTRY: Readonly<
  Record<KimodoFacialEmotion, FacialPresetDefinition>
> = {
  laugh: {
    emotion: 'laugh',
    label: 'Laugh',
    labelZh: '大笑',
    priority: 95,
    zhKeywords: ['大笑', '哈哈', '笑出声', '狂笑', '偷笑', '咯咯', '笑'],
    enKeywords: [
      'laugh',
      'laughs',
      'laughing',
      'laughed',
      'laughter',
      'giggle',
      'giggles',
      'giggling',
      'chuckle',
      'chuckles',
      'chuckling',
      'haha',
      'hehe',
      'lol',
    ],
    blink: { openLevel: 0.72, mode: 'periodic', intervalSec: 2.6 },
    channels: [
      {
        param: 'ParamEyeLSmile',
        oscillation: { min: 0.85, max: 0.98, hz: 2.2, ease: 'easeInOut' },
      },
      {
        param: 'ParamEyeRSmile',
        oscillation: { min: 0.85, max: 0.96, hz: 2.2, ease: 'easeInOut' },
        lagSec: 0.025,
      },
      {
        param: 'ParamMouthOpenY',
        oscillation: { min: 0.35, max: 0.85, hz: 3.0, ease: 'easeInOut' },
      },
      { param: 'ParamMouthForm', target: 0.85, holdDrift: -0.04 },
      { param: 'ParamMouthFunnel', target: 0 },
      { param: 'ParamMouthPucker', target: 0 },
      { param: 'ParamBrowLY', target: 0.46, holdDrift: -0.04 },
      { param: 'ParamBrowRY', target: 0.44, holdDrift: -0.04, lagSec: 0.025 },
      { param: 'ParamCheek', target: 0.55 },
    ],
  },

  sleepy: {
    emotion: 'sleepy',
    label: 'Sleepy',
    labelZh: '犯困打盹',
    priority: 92,
    zhKeywords: ['睡觉', '打盹', '打哈欠', '哈欠', '犯困', '午睡', '瞌睡', '困', '睡'],
    enKeywords: [
      'sleep',
      'sleeps',
      'sleeping',
      'sleepy',
      'sleepily',
      'drowsy',
      'nap',
      'naps',
      'napping',
      'yawn',
      'yawns',
      'yawning',
      'yawned',
      'tired',
      'doze',
      'dozing',
    ],
    blink: { openLevel: 0, mode: 'sleepy_droop' },
    channels: [
      {
        param: 'ParamEyeLSmile',
        points: [
          { u: 0.26, v: 0.12, ease: 'easeIn' },
          { u: 0.42, v: 0.28, ease: 'smooth' },
          { u: 0.72, v: 0.24, ease: 'smooth' },
        ],
      },
      {
        param: 'ParamEyeRSmile',
        points: [
          { u: 0.26, v: 0.1, ease: 'easeIn' },
          { u: 0.42, v: 0.26, ease: 'smooth' },
          { u: 0.72, v: 0.22, ease: 'smooth' },
        ],
        lagSec: 0.02,
      },
      { param: 'ParamBrowLY', target: -0.25 },
      { param: 'ParamBrowRY', target: -0.23, lagSec: 0.025 },
      { param: 'ParamBrowLAngle', target: 0.14 },
      { param: 'ParamBrowRAngle', target: 0.14, lagSec: 0.025 },
      { param: 'ParamEyeBallY', target: -0.26 },
      {
        param: 'ParamMouthOpenY',
        points: [
          { u: 0.22, v: 0.08, ease: 'smooth' },
          { u: 0.46, v: 0.2, ease: 'easeInOut' },
          { u: 0.7, v: 0.08, ease: 'smooth' },
        ],
      },
      { param: 'ParamMouthForm', target: 0.12 },
      { param: 'ParamMouthFunnel', target: 0.08 },
      { param: 'ParamMouthPucker', target: 0 },
      { param: 'ParamCheek', target: 0.32 },
    ],
  },

  surprise: {
    emotion: 'surprise',
    label: 'Surprise',
    labelZh: '惊讶',
    priority: 90,
    zhKeywords: ['惊讶', '震惊', '吃惊', '惊叹', '意外', '天啊', '吓', '哇'],
    enKeywords: [
      'surprise',
      'surprised',
      'surprising',
      'shock',
      'shocked',
      'shocking',
      'wow',
      'startled',
      'astonished',
      'gasp',
      'whoa',
    ],
    blink: { openLevel: 1.0, mode: 'periodic', intervalSec: 3.2 },
    vorEyeLock: true,
    channels: [
      { param: 'ParamBrowLY', target: 0.72, holdDrift: -0.06 },
      { param: 'ParamBrowRY', target: 0.68, holdDrift: -0.06, lagSec: 0.02 },
      { param: 'ParamBrowLForm', target: 0.48 },
      { param: 'ParamBrowRForm', target: 0.45, lagSec: 0.02 },
      {
        param: 'ParamMouthFunnel',
        points: [
          { u: 0.08, v: 0.55, ease: 'cubicOut' },
          { u: 0.74, v: 0.52, ease: 'smooth' },
        ],
      },
      {
        param: 'ParamMouthOpenY',
        points: [
          { u: 0.14, v: 0.75, ease: 'cubicOut' },
          { u: 0.68, v: 0.68, ease: 'smooth' },
        ],
      },
      { param: 'ParamMouthForm', target: -0.22 },
      { param: 'ParamMouthPucker', target: 0 },
      { param: 'ParamEyeStarry', target: 0.35 },
    ],
  },

  angry: {
    emotion: 'angry',
    label: 'Angry',
    labelZh: '生气叉腰',
    priority: 88,
    zhKeywords: ['生气', '愤怒', '气死', '叉腰', '恼火', '发怒', '不满', '嘟嘴', '哼'],
    enKeywords: [
      'angry',
      'angrily',
      'mad',
      'annoyed',
      'annoying',
      'pout',
      'pouts',
      'pouting',
      'furious',
      'grumpy',
    ],
    blink: { openLevel: 0.82, mode: 'periodic', intervalSec: 3.0 },
    vorEyeLock: true,
    channels: [
      { param: 'ParamBrowLAngle', target: -0.76, holdDrift: 0.04 },
      { param: 'ParamBrowRAngle', target: -0.74, holdDrift: 0.04, lagSec: 0.02 },
      { param: 'ParamBrowLY', target: -0.46, holdDrift: 0.04 },
      { param: 'ParamBrowRY', target: -0.44, holdDrift: 0.04, lagSec: 0.02 },
      { param: 'ParamBrowLForm', target: -0.38 },
      { param: 'ParamBrowRForm', target: -0.35, lagSec: 0.02 },
      { param: 'ParamMouthForm', target: -0.55, holdDrift: 0.04 },
      { param: 'ParamMouthPucker', target: 0.45, holdDrift: -0.04 },
      { param: 'ParamMouthOpenY', target: 0 },
      { param: 'ParamMouthFunnel', target: 0 },
      { param: 'ParamCheek', target: 0.34 },
    ],
  },

  sad: {
    emotion: 'sad',
    label: 'Sad',
    labelZh: '难过委屈',
    priority: 86,
    zhKeywords: ['难过', '伤心', '委屈', '悲伤', '沮丧', '抽泣', '落泪', '哭'],
    enKeywords: [
      'sad',
      'sadly',
      'cry',
      'cries',
      'crying',
      'cried',
      'upset',
      'sob',
      'sobs',
      'sobbing',
      'depressed',
      'lonely',
      'grief',
      'weeping',
    ],
    blink: {
      openLevel: 0.78,
      mode: 'soft_single',
      closeSec: 0.18,
      holdSec: 0.14,
      openSec: 0.22,
    },
    channels: [
      { param: 'ParamBrowLAngle', target: 0.6, holdDrift: -0.04 },
      { param: 'ParamBrowRAngle', target: 0.58, holdDrift: -0.04, lagSec: 0.025 },
      { param: 'ParamBrowLY', target: -0.35, holdDrift: 0.03 },
      { param: 'ParamBrowRY', target: -0.33, holdDrift: 0.03, lagSec: 0.025 },
      { param: 'ParamEyeBallY', target: -0.35, holdDrift: 0.04 },
      { param: 'ParamMouthForm', target: -0.65, holdDrift: 0.05 },
      { param: 'ParamMouthOpenY', target: 0 },
      { param: 'ParamMouthFunnel', target: 0 },
      { param: 'ParamMouthPucker', target: 0 },
      { param: 'ParamCheek', target: 0.34 },
    ],
  },

  shy: {
    emotion: 'shy',
    label: 'Shy',
    labelZh: '害羞脸红',
    priority: 84,
    zhKeywords: ['害羞', '不好意思', '脸红', '腼腆', '扭捏', '羞'],
    enKeywords: [
      'shy',
      'shyly',
      'embarrassed',
      'embarrassing',
      'blush',
      'blushes',
      'blushing',
      'bashful',
      'timid',
      'flustered',
    ],
    blink: { openLevel: 0.88, mode: 'periodic', intervalSec: 2.0 },
    channels: [
      { param: 'ParamCheek', target: 0.85, holdDrift: -0.04 },
      {
        param: 'ParamEyeBallX',
        points: [
          { u: 0.2, v: 0.45, ease: 'easeOut' },
          { u: 0.52, v: -0.45, ease: 'easeInOut' },
          { u: 0.78, v: 0.32, ease: 'smooth' },
        ],
      },
      { param: 'ParamEyeBallY', target: -0.18 },
      { param: 'ParamBrowLAngle', target: 0.36, holdDrift: -0.03 },
      { param: 'ParamBrowRAngle', target: 0.34, holdDrift: -0.03, lagSec: 0.025 },
      { param: 'ParamBrowLY', target: 0.16 },
      { param: 'ParamBrowRY', target: 0.14, lagSec: 0.025 },
      { param: 'ParamEyeLSmile', target: 0.24 },
      { param: 'ParamEyeRSmile', target: 0.22, lagSec: 0.025 },
      { param: 'ParamMouthPucker', target: 0.35, holdDrift: -0.03 },
      { param: 'ParamMouthForm', target: 0.4 },
      { param: 'ParamMouthOpenY', target: 0 },
      { param: 'ParamMouthFunnel', target: 0 },
    ],
  },

  happy_wave: {
    emotion: 'happy_wave',
    label: 'Happy Wave',
    labelZh: '微笑挥手',
    priority: 80,
    zhKeywords: ['挥手', '打招呼', '你好', '鼓掌', '拍手', '招手', '再见', '拜拜', '嗨'],
    enKeywords: [
      'wave',
      'waves',
      'waving',
      'waved',
      'greet',
      'greets',
      'greeting',
      'hello',
      'hi',
      'hey',
      'clap',
      'claps',
      'clapping',
      'clapped',
      'applaud',
      'applause',
    ],
    blink: { openLevel: 0.92, mode: 'periodic', intervalSec: 2.5 },
    vorEyeLock: true,
    channels: [
      { param: 'ParamMouthForm', target: 0.65, holdDrift: -0.04 },
      {
        param: 'ParamMouthOpenY',
        points: [
          { u: 0.18, v: 0.25, ease: 'easeOut' },
          { u: 0.5, v: 0.14, ease: 'smooth' },
          { u: 0.72, v: 0.25, ease: 'easeInOut' },
        ],
      },
      { param: 'ParamMouthFunnel', target: 0 },
      { param: 'ParamMouthPucker', target: 0 },
      { param: 'ParamEyeLSmile', target: 0.56, holdDrift: -0.04 },
      { param: 'ParamEyeRSmile', target: 0.54, holdDrift: -0.04, lagSec: 0.025 },
      { param: 'ParamBrowLY', target: 0.26, holdDrift: -0.04 },
      { param: 'ParamBrowRY', target: 0.24, holdDrift: -0.04, lagSec: 0.025 },
      { param: 'ParamCheek', target: 0.42 },
    ],
  },

  cheer: {
    emotion: 'cheer',
    label: 'Cheer',
    labelZh: '欢呼庆祝',
    priority: 75,
    zhKeywords: ['欢呼', '开心', '高兴', '庆祝', '激动', '兴奋', '太好了', '万岁', '耶'],
    enKeywords: [
      'cheer',
      'cheers',
      'cheering',
      'cheered',
      'celebrate',
      'celebrates',
      'celebrating',
      'celebration',
      'happy',
      'happily',
      'excited',
      'exciting',
      'yay',
      'hooray',
      'hurray',
      'joy',
      'joyful',
    ],
    blink: { openLevel: 1.0, mode: 'periodic', intervalSec: 2.7 },
    vorEyeLock: true,
    channels: [
      { param: 'ParamEyeStarry', target: 0.7, holdDrift: -0.06 },
      { param: 'ParamEyeLSmile', target: 0.68, holdDrift: -0.05 },
      { param: 'ParamEyeRSmile', target: 0.65, holdDrift: -0.05, lagSec: 0.025 },
      { param: 'ParamMouthForm', target: 0.85, holdDrift: -0.04 },
      {
        param: 'ParamMouthOpenY',
        points: [
          { u: 0.16, v: 0.65, ease: 'cubicOut' },
          { u: 0.48, v: 0.48, ease: 'smooth' },
          { u: 0.7, v: 0.64, ease: 'easeOut' },
        ],
      },
      { param: 'ParamMouthFunnel', target: 0 },
      { param: 'ParamMouthPucker', target: 0 },
      { param: 'ParamBrowLY', target: 0.56, holdDrift: -0.05 },
      { param: 'ParamBrowRY', target: 0.54, holdDrift: -0.05, lagSec: 0.025 },
      { param: 'ParamBrowLForm', target: 0.35 },
      { param: 'ParamBrowRForm', target: 0.32, lagSec: 0.025 },
      { param: 'ParamCheek', target: 0.4 },
    ],
  },

  nod: {
    emotion: 'nod',
    label: 'Nod',
    labelZh: '点头赞同',
    priority: 70,
    zhKeywords: ['点头', '赞同', '同意', '鞠躬', '行礼', '答应', '是的'],
    enKeywords: [
      'nod',
      'nods',
      'nodding',
      'nodded',
      'agree',
      'agrees',
      'agreeing',
      'agreed',
      'yes',
      'bow',
      'bows',
      'bowing',
    ],
    blink: { openLevel: 0.9, mode: 'periodic', intervalSec: 2.4 },
    vorEyeLock: true,
    channels: [
      { param: 'ParamEyeLSmile', target: 0.62, holdDrift: -0.06 },
      { param: 'ParamEyeRSmile', target: 0.58, holdDrift: -0.06, lagSec: 0.025 },
      { param: 'ParamBrowLY', target: 0.28, holdDrift: -0.05 },
      { param: 'ParamBrowRY', target: 0.24, holdDrift: -0.05, lagSec: 0.025 },
      { param: 'ParamMouthForm', target: 0.72, holdDrift: -0.06 },
      { param: 'ParamMouthOpenY', target: 0 },
      { param: 'ParamMouthFunnel', target: 0 },
      { param: 'ParamMouthPucker', target: 0 },
      { param: 'ParamCheek', target: 0.4 },
    ],
  },

  think: {
    emotion: 'think',
    label: 'Think',
    labelZh: '思考疑惑',
    priority: 50,
    zhKeywords: ['思考', '疑惑', '困惑', '沉思', '琢磨', '纳闷', '好奇', '想'],
    enKeywords: [
      'think',
      'thinks',
      'thinking',
      'thought',
      'wonder',
      'wonders',
      'wondering',
      'curious',
      'ponder',
      'ponders',
      'pondering',
      'confused',
      'hmm',
    ],
    blink: { openLevel: 0.9, mode: 'periodic', intervalSec: 2.8 },
    channels: [
      { param: 'ParamBrowLY', target: 0.35, holdDrift: -0.04 },
      { param: 'ParamBrowRY', target: -0.2, holdDrift: 0.03, lagSec: 0.025 },
      { param: 'ParamBrowLAngle', target: 0.16 },
      { param: 'ParamBrowRAngle', target: -0.2, lagSec: 0.025 },
      { param: 'ParamEyeBallX', target: 0.45, holdDrift: -0.06 },
      { param: 'ParamEyeBallY', target: 0.3, holdDrift: -0.04 },
      { param: 'ParamMouthPucker', target: 0.25, holdDrift: -0.03 },
      { param: 'ParamMouthForm', target: 0.05 },
      { param: 'ParamMouthX', target: 0.18 },
      { param: 'ParamMouthOpenY', target: 0 },
      { param: 'ParamMouthFunnel', target: 0 },
    ],
  },

  neutral: {
    emotion: 'neutral',
    label: 'Neutral',
    labelZh: '自然微笑',
    priority: 0,
    zhKeywords: [],
    enKeywords: [],
    blink: { openLevel: 1.0, mode: 'periodic', intervalSec: 2.6 },
    vorEyeLock: true,
    channels: [
      {
        param: 'ParamMouthForm',
        points: [
          { u: 0.22, v: 0.32, ease: 'easeOut' },
          { u: 0.74, v: 0.28, ease: 'smooth' },
        ],
      },
      { param: 'ParamEyeLSmile', target: 0.12 },
      { param: 'ParamEyeRSmile', target: 0.12, lagSec: 0.02 },
    ],
  },
};

interface CompiledMatcher {
  readonly emotion: KimodoFacialEmotion;
  readonly priority: number;
  readonly zhKeywords: readonly string[];
  readonly enRegexes: readonly RegExp[];
}

function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

const COMPILED_MATCHERS: readonly CompiledMatcher[] = (
  Object.values(FACIAL_PRESET_REGISTRY) as FacialPresetDefinition[]
)
  .filter((preset) => preset.emotion !== 'neutral')
  .map((preset) => ({
    emotion: preset.emotion,
    priority: preset.priority,
    zhKeywords: [...preset.zhKeywords].sort((a, b) => b.length - a.length),
    enRegexes: preset.enKeywords.map((kw) => new RegExp(`\\b${escapeRegExp(kw)}\\b`, 'i')),
  }));

function scoreMatcher(
  matcher: CompiledMatcher,
  rawLower: string,
  wordNormalized: string
): number {
  let score = 0;

  const matchedZh: string[] = [];
  for (const kw of matcher.zhKeywords) {
    if (!rawLower.includes(kw)) continue;
    if (matchedZh.some((longer) => longer.includes(kw))) continue;
    matchedZh.push(kw);
    score += kw.length >= 2 ? 10 + kw.length : 4;
  }

  for (const rx of matcher.enRegexes) {
    if (rx.test(wordNormalized)) {
      score += 12;
    }
  }

  return score;
}

export function classifyKimodoFacialEmotion(prompt: string): KimodoFacialEmotion {
  if (typeof prompt !== 'string' || prompt.trim().length === 0) {
    return 'neutral';
  }

  const rawLower = prompt.trim().toLowerCase();
  const wordNormalized = rawLower.replace(/[_-]+/g, ' ');

  let bestEmotion: KimodoFacialEmotion = 'neutral';
  let bestScore = 0;
  let bestPriority = -1;

  for (const matcher of COMPILED_MATCHERS) {
    const score = scoreMatcher(matcher, rawLower, wordNormalized);
    if (
      score > bestScore ||
      (score > 0 && score === bestScore && matcher.priority > bestPriority)
    ) {
      bestScore = score;
      bestPriority = matcher.priority;
      bestEmotion = matcher.emotion;
    }
  }

  return bestEmotion;
}

function clamp(value: number, min: number, max: number): number {
  return value < min ? min : value > max ? max : value;
}

function clampParamValue(param: ParamId, value: number): number {
  const bounds = PARAM_BOUNDS[param];
  const safeVal = Number.isFinite(value) ? value : bounds.defaultValue;
  return clamp(safeVal, bounds.min, bounds.max);
}

function round4(value: number): number {
  return Math.round(value * 10000) / 10000;
}

function smoothstep(t: number): number {
  const u = clamp(t, 0, 1);
  return u * u * (3 - 2 * u);
}

function kf(t: number, v: number, ease?: EasingType): MotionKeyframe {
  return ease ? { t, v, ease } : { t, v };
}

function sanitizeKeyframes(
  raw: readonly MotionKeyframe[],
  param: ParamId,
  duration: number
): MotionKeyframe[] {
  const bounds = PARAM_BOUNDS[param];
  const safeDur = round4(duration);
  const clamped = raw
    .map((k) => ({
      t: round4(clamp(Number.isFinite(k.t) ? k.t : 0, 0, safeDur)),
      v: round4(clampParamValue(param, k.v)),
      ...(k.ease ? { ease: k.ease } : {}),
    }))
    .sort((a, b) => a.t - b.t);

  const deduped: MotionKeyframe[] = [];
  for (const item of clamped) {
    const prev = deduped[deduped.length - 1];
    if (prev && Math.abs(item.t - prev.t) < 1e-4) {
      deduped[deduped.length - 1] = item;
    } else {
      deduped.push(item);
    }
  }

  const defVal = round4(clampParamValue(param, bounds.defaultValue));
  if (deduped.length === 0) {
    return [kf(0, defVal), kf(safeDur, defVal, 'linear')];
  }
  if (deduped[0].t > 1e-4) {
    deduped.unshift(kf(0, defVal));
  }
  if (deduped[deduped.length - 1].t < safeDur - 1e-4) {
    deduped.push(kf(safeDur, defVal, 'smooth'));
  }

  return deduped;
}

function buildBlinkKeyframes(
  profile: BlinkProfile,
  duration: number,
  fadeIn: number,
  fadeOut: number
): MotionKeyframe[] {
  const openLevel = clampParamValue('ParamEyeLOpen', profile.openLevel);

  if (profile.mode === 'sleepy_droop') {
    return sanitizeKeyframes(
      [
        kf(0, 1.0),
        kf(duration * 0.16, 0.56, 'smooth'),
        kf(duration * 0.32, 0.0, 'easeInOut'),
        kf(duration * 0.72, 0.0, 'linear'),
        kf(duration * 0.88, 0.62, 'smooth'),
        kf(duration, 1.0, 'smooth'),
      ],
      'ParamEyeLOpen',
      duration
    );
  }

  const activeStart = fadeIn;
  const activeEnd = Math.max(activeStart + 0.02, duration - fadeOut);
  const activeSpan = activeEnd - activeStart;

  const baseClose = profile.closeSec ?? DEFAULT_BLINK_CLOSE_SEC;
  const baseHold = profile.holdSec ?? DEFAULT_BLINK_HOLD_SEC;
  const baseOpen = profile.openSec ?? DEFAULT_BLINK_OPEN_SEC;
  const baseTotal = baseClose + baseHold + baseOpen;

  const frames: MotionKeyframe[] = [kf(0, 1.0)];
  if (Math.abs(openLevel - 1.0) > 1e-3) {
    frames.push(kf(activeStart, openLevel, 'easeOut'));
  }

  const blinkMargin = 0.04;
  const usableSpan = activeSpan - blinkMargin * 2;
  if (usableSpan >= 0.24) {
    const scale = usableSpan < baseTotal ? usableSpan / baseTotal : 1;
    const closeSec = baseClose * scale;
    const holdSec = baseHold * scale;
    const openSec = baseOpen * scale;
    const totalSec = closeSec + holdSec + openSec;

    const interval = profile.intervalSec ?? 2.6;
    const blinkCount =
      profile.mode === 'soft_single'
        ? 1
        : Math.max(1, Math.min(8, Math.floor((activeSpan + interval * 0.35) / interval)));

    let cursor = activeStart + blinkMargin;
    for (let i = 0; i < blinkCount; i++) {
      const center = activeStart + activeSpan * ((i + 1) / (blinkCount + 1));
      const bStart = Math.max(cursor, center - totalSec * 0.5);
      const bReopen = bStart + totalSec;
      if (bReopen > activeEnd - blinkMargin) break;

      const bClosed = bStart + closeSec;
      const bHoldEnd = bClosed + holdSec;
      frames.push(
        kf(bStart, openLevel, 'linear'),
        kf(bClosed, 0.0, 'easeInOut'),
        kf(bHoldEnd, 0.0, 'linear'),
        kf(bReopen, openLevel, 'easeOut')
      );
      cursor = bReopen + 0.14;
    }
  }

  if (Math.abs(openLevel - 1.0) > 1e-3) {
    frames.push(kf(activeEnd, openLevel, 'linear'));
  }
  frames.push(kf(duration, 1.0, 'smooth'));

  return sanitizeKeyframes(frames, 'ParamEyeLOpen', duration);
}

function buildChannelKeyframes(
  spec: ChannelSpec,
  duration: number,
  fadeIn: number,
  fadeOut: number
): MotionKeyframe[] {
  const defVal = PARAM_BOUNDS[spec.param].defaultValue;
  const lag = spec.lagSec ?? 0;
  const activeStart = clamp(fadeIn + lag, 0.01, Math.max(0.02, duration * 0.45));
  const activeEnd = clamp(duration - fadeOut + lag, activeStart + 0.01, Math.max(activeStart + 0.01, duration - 0.01));

  if (spec.oscillation) {
    const { min, max, hz, ease = 'easeInOut' } = spec.oscillation;
    const activeSpan = Math.max(0.02, activeEnd - activeStart);
    const halfCycles = Math.max(2, Math.min(24, Math.round(activeSpan * hz * 2)));
    const frames: MotionKeyframe[] = [kf(0, defVal)];

    for (let i = 0; i <= halfCycles; i++) {
      const u = i / halfCycles;
      const t = activeStart + activeSpan * u;
      const isPeak = i % 2 === 0;
      const taper = i >= halfCycles - 1 ? 0.9 : 1.0;
      const v = isPeak ? min + (max - min) * taper : min;
      frames.push(kf(t, v, i === 0 ? 'easeOut' : ease));
    }

    frames.push(kf(duration, defVal, 'smooth'));
    return sanitizeKeyframes(frames, spec.param, duration);
  }

  if (spec.points && spec.points.length > 0) {
    const frames: MotionKeyframe[] = [kf(0, defVal)];
    for (const pt of spec.points) {
      const t = clamp(pt.u * duration + lag, 0.01, Math.max(0.01, duration - 0.01));
      frames.push(kf(t, pt.v, pt.ease ?? 'smooth'));
    }
    frames.push(kf(duration, defVal, 'smooth'));
    return sanitizeKeyframes(frames, spec.param, duration);
  }

  const target = spec.target ?? defVal;
  const drift = spec.holdDrift ?? 0;

  if (Math.abs(target - defVal) < 1e-4 && Math.abs(drift) < 1e-4) {
    return sanitizeKeyframes(
      [kf(0, defVal), kf(duration, defVal, 'linear')],
      spec.param,
      duration
    );
  }

  return sanitizeKeyframes(
    [
      kf(0, defVal),
      kf(activeStart, target, 'easeOut'),
      kf(activeEnd, target + drift, 'smooth'),
      kf(duration, defVal, 'smooth'),
    ],
    spec.param,
    duration
  );
}

function sampleTrackLinear(track: MotionTrack | undefined, t: number): number {
  if (!track || track.keyframes.length === 0) return 0;
  const kfs = track.keyframes;
  if (kfs.length === 1 || t <= kfs[0].t) return kfs[0].v;
  if (t >= kfs[kfs.length - 1].t) return kfs[kfs.length - 1].v;

  let lo = 0;
  let hi = kfs.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >>> 1;
    if (kfs[mid].t <= t) {
      lo = mid;
    } else {
      hi = mid;
    }
  }

  const k0 = kfs[lo];
  const k1 = kfs[lo + 1];
  const span = k1.t - k0.t;
  if (span <= 1e-6) return k1.v;
  return k0.v + (k1.v - k0.v) * ((t - k0.t) / span);
}

function buildVorEyeTracks(
  clip: MotionClip,
  duration: number,
  fadeIn: number,
  fadeOut: number
): { eyeBallX: MotionTrack; eyeBallY: MotionTrack } {
  const angleXTrack = clip.tracks.find((tr) => tr.param === 'ParamAngleX');
  const angleYTrack = clip.tracks.find((tr) => tr.param === 'ParamAngleY');

  const sampleCount = Math.max(6, Math.min(36, Math.round(duration * 8)));
  const sampledAngles: { t: number; ax: number; ay: number }[] = [];
  let maxHeadMotion = 0;

  for (let i = 0; i <= sampleCount; i++) {
    const t = (duration * i) / sampleCount;
    const ax = sampleTrackLinear(angleXTrack, t);
    const ay = sampleTrackLinear(angleYTrack, t);
    const mag = Math.max(Math.abs(ax), Math.abs(ay));
    if (mag > maxHeadMotion) maxHeadMotion = mag;
    sampledAngles.push({ t, ax, ay });
  }

  const useLivingMicroGaze = maxHeadMotion < 1.5;
  const xFrames: MotionKeyframe[] = [];
  const yFrames: MotionKeyframe[] = [];

  for (let i = 0; i < sampledAngles.length; i++) {
    const { t, ax, ay } = sampledAngles[i];
    const inEnv = fadeIn > 1e-4 ? smoothstep(t / fadeIn) : 1;
    const outEnv = fadeOut > 1e-4 ? smoothstep((duration - t) / fadeOut) : 1;
    const env = i === 0 || i === sampledAngles.length - 1 ? 0 : inEnv * outEnv;

    const rawX = useLivingMicroGaze
      ? Math.sin((2 * Math.PI * t) / duration) * 0.06
      : clamp(-ax * 0.024, -0.38, 0.38);
    const rawY = useLivingMicroGaze
      ? Math.sin((4 * Math.PI * t) / duration) * 0.035
      : clamp(-ay * 0.024, -0.32, 0.32);

    const ease: EasingType | undefined = i === 0 ? undefined : 'smooth';
    xFrames.push(kf(t, rawX * env, ease));
    yFrames.push(kf(t, rawY * env, ease));
  }

  return {
    eyeBallX: {
      param: 'ParamEyeBallX',
      mode: 'override',
      keyframes: sanitizeKeyframes(xFrames, 'ParamEyeBallX', duration),
    },
    eyeBallY: {
      param: 'ParamEyeBallY',
      mode: 'override',
      keyframes: sanitizeKeyframes(yFrames, 'ParamEyeBallY', duration),
    },
  };
}

export function attachKimodoFacialTracks(
  clip: MotionClip,
  prompt: string
): MotionClip {
  const duration = clip.duration;
  if (!Number.isFinite(duration) || duration <= 1e-4) {
    return {
      ...clip,
      tracks: [...clip.tracks],
    };
  }

  const emotion = classifyKimodoFacialEmotion(prompt);
  const preset = FACIAL_PRESET_REGISTRY[emotion];

  const existingParams = new Set<ParamId>();
  for (const tr of clip.tracks) {
    existingParams.add(tr.param);
  }

  const fadeIn = Math.min(0.26, Math.max(0.06, duration * 0.14));
  const fadeOut = Math.min(0.32, Math.max(0.08, duration * 0.18));

  const appended: MotionTrack[] = [];
  const emittedParams = new Set<ParamId>();

  const pushIfNew = (track: MotionTrack): void => {
    if (existingParams.has(track.param) || emittedParams.has(track.param)) {
      return;
    }
    emittedParams.add(track.param);
    appended.push(track);
  };

  const blinkKeyframes = buildBlinkKeyframes(preset.blink, duration, fadeIn, fadeOut);
  pushIfNew({
    param: 'ParamEyeLOpen',
    mode: 'override',
    keyframes: blinkKeyframes,
  });
  pushIfNew({
    param: 'ParamEyeROpen',
    mode: 'override',
    keyframes: blinkKeyframes.map((k) => ({ ...k })),
  });

  for (const channel of preset.channels) {
    pushIfNew({
      param: channel.param,
      mode: 'override',
      keyframes: buildChannelKeyframes(channel, duration, fadeIn, fadeOut),
    });
  }

  if (preset.vorEyeLock) {
    const vor = buildVorEyeTracks(clip, duration, fadeIn, fadeOut);
    pushIfNew(vor.eyeBallX);
    pushIfNew(vor.eyeBallY);
  }

  return {
    ...clip,
    tracks: [...clip.tracks, ...appended],
  };
}
