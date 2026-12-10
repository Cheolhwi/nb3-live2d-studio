import type { DeformerTree } from './deformerTree';

export type {
  ArtMeshNode,
  ArtMeshSkinning,
  BoneOverride,
  BoneOverrideMap,
  DeformerNode,
  DeformerTree,
  MeshKeyform,
  MeshParamBinding,
  RotationDeformer,
  RotationKeyform,
  RotationParamBinding,
  WarpDeformer,
  WarpKeyform,
  WarpParamBinding,
} from './deformerTree';

export type ParamId =
  | 'ParamAngleX'
  | 'ParamAngleY'
  | 'ParamAngleZ'
  | 'ParamEyeLOpen'
  | 'ParamEyeROpen'
  | 'ParamEyeLSmile'
  | 'ParamEyeRSmile'
  | 'ParamEyeBallX'
  | 'ParamEyeBallY'
  | 'ParamEyeStarry'
  | 'ParamBrowLY'
  | 'ParamBrowRY'
  | 'ParamBrowLAngle'
  | 'ParamBrowRAngle'
  | 'ParamBrowLForm'
  | 'ParamBrowRForm'
  | 'ParamMouthOpenY'
  | 'ParamMouthForm'
  | 'ParamMouthFunnel'
  | 'ParamMouthPucker'
  | 'ParamMouthX'
  | 'ParamMouthClose'
  | 'ParamTongueOut'
  | 'ParamCheekPuff'
  | 'ParamCheek'
  | 'ParamBodyAngleX'
  | 'ParamBodyAngleY'
  | 'ParamBodyAngleZ'
  | 'ParamArmL'
  | 'ParamArmR'
  | 'ParamBodyOffsetY'
  | 'ParamArmLBend'
  | 'ParamArmRBend'
  | 'ParamWristL'
  | 'ParamWristR'
  | 'ParamBreath'
  // Physics3 Multi-Stage Pendulum Outputs
  | 'ParamHairFront'
  | 'ParamHairSide1'
  | 'ParamHairSide2'
  | 'ParamHairBack1'
  | 'ParamHairBack2'
  | 'ParamKemonoEarBounce'
  | 'ParamTailWag1'
  | 'ParamTailWag2'
  | 'ParamEarringSway'
  | 'ParamBagSway'
  | 'ParamCameraSway'
  | 'ParamEyeJellyX'
  | 'ParamEyeJellyY'
  | 'ParamLashWiggle'
  | 'ParamHandLSwing'
  | 'ParamHandRSwing';

export type ParamGroupId = 'head' | 'eyes' | 'brows' | 'mouth' | 'body' | 'physics';

export interface ParamDefinition {
  id: ParamId;
  label: string;
  labelZh: string;
  group: ParamGroupId;
  min: number;
  max: number;
  defaultValue: number;
  step: number;
  unit?: string;
  readOnlyPhysics?: boolean;
}

export type ParamValues = Record<ParamId, number>;

export interface PartRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface Live2DPartMeta {
  id: string;
  name: string;
  nameZh: string;
  group: 'hair' | 'head' | 'face' | 'accessory' | 'body';
  src: string;
  zIndex: number;
  pivot: [number, number];
  bounds: PartRect;
  meshCols: number;
  meshRows: number;
  visible: boolean;
  opacity: number;
  clipBy?: string;
}

export interface ArmJointRig {
  shoulder: [number, number];
  elbow: [number, number];
  wrist: [number, number];
  upperAxisAngle: number;
  forearmAxisAngle: number;
  elbowRadiusPx: number;
  wristWidthPx: number;
  sourceBounds?: PartRect;
  raisedSourceBounds?: PartRect;
}

export interface RigManifest {
  modelName: string;
  version: string;
  canvasWidth: number;
  canvasHeight: number;
  headPivot: [number, number];
  neckPivot: [number, number];
  eyeLCenter: [number, number];
  eyeRCenter: [number, number];
  mouthCenter: [number, number];
  parts: Live2DPartMeta[];
  armJoints?: {
    R?: ArmJointRig;
    L?: ArmJointRig;
  };
  deformerTree?: DeformerTree;
}

export interface ExpressionPreset {
  id: string;
  name: string;
  nameZh: string;
  description: string;
  params: Partial<ParamValues>;
}

export interface VowelPreset {
  id: 'REST' | 'A' | 'I' | 'U' | 'E' | 'O';
  label: string;
  kana: string;
  params: Partial<ParamValues>;
}

export interface PhysicsConfig {
  enabled: boolean;
  hairStiffness: number;
  hairDamping: number;
  eyeJellyIntensity: number;
  clothIntensity: number;
  earBounce: number;
  tailWagIntensity: number;
  breathEnabled: boolean;
  breathSpeed: number;
  breathAmp: number;
  autoBlink: boolean;
  blinkInterval: number;
}

export type StudioMode = 'cursor' | 'demo' | 'manual';

export interface RenderOptions {
  showMeshWireframe: boolean;
  backgroundStyle: 'paper' | 'soft' | 'grid' | 'dark';
  zoom: number;
  panX: number;
  panY: number;
  explode: number; // 0..1 exploded part-separation view
}

export type EasingType =
  | 'linear'
  | 'easeInOut'
  | 'easeOut'
  | 'easeIn'
  | 'backOut'
  | 'smooth'
  | 'cubicOut'
  | 'cubicIn';

export interface MotionKeyframe {
  t: number;
  v: number;
  ease?: EasingType;
}

export interface CubismSegment {
  type: 0 | 1 | 2 | 3; // 0=Linear, 1=Bezier, 2=Stepped, 3=InverseStepped
  t0: number;
  v0: number;
  t1: number;
  v1: number;
  cx1?: number;
  cy1?: number;
  cx2?: number;
  cy2?: number;
}

export interface MotionTrack {
  param: ParamId;
  mode?: 'override' | 'add';
  keyframes: MotionKeyframe[];
  cubismSegments?: CubismSegment[];
  fadeIn?: number;
  fadeOut?: number;
}

export interface BoneOverrideTrack {
  deformerId: string;
  channel: 'tx' | 'ty' | 'angleDeg' | 'scaleX' | 'scaleY';
  mode?: 'add' | 'override';
  keyframes: MotionKeyframe[];
}

export interface MotionClip {
  id: string;
  name: string;
  nameZh: string;
  description: string;
  duration: number;
  fadeIn: number;
  fadeOut: number;
  tracks: MotionTrack[];
  boneOverrideTracks?: BoneOverrideTrack[];
  source?: 'builtin' | 'motion3';
  sourceFormat?: 'builtin' | 'motion3' | 'bvh' | 'kimodo' | 'arkit';
}

export interface MotionPlaybackState {
  playing: boolean;
  activeClipId: string | null;
  queueIds: string[];
  queueIndex: number;
  progress: number;
  loop: boolean;
}

export const PARAM_DEFINITIONS: ParamDefinition[] = [
  // Head
  { id: 'ParamAngleX', label: 'Angle X', labelZh: '左右转 (X)', group: 'head', min: -30, max: 30, defaultValue: 0, step: 0.5, unit: '°' },
  { id: 'ParamAngleY', label: 'Angle Y', labelZh: '上下抬 (Y)', group: 'head', min: -30, max: 30, defaultValue: 0, step: 0.5, unit: '°' },
  { id: 'ParamAngleZ', label: 'Angle Z', labelZh: '歪头 (Z)', group: 'head', min: -30, max: 30, defaultValue: 0, step: 0.5, unit: '°' },

  // Eyes
  { id: 'ParamEyeLOpen', label: 'Left Eye Open', labelZh: '左眼开合', group: 'eyes', min: 0, max: 1.25, defaultValue: 1, step: 0.01 },
  { id: 'ParamEyeROpen', label: 'Right Eye Open', labelZh: '右眼开合', group: 'eyes', min: 0, max: 1.25, defaultValue: 1, step: 0.01 },
  { id: 'ParamEyeLSmile', label: 'Left Eye Smile', labelZh: '左眼微笑', group: 'eyes', min: 0, max: 1, defaultValue: 0, step: 0.01 },
  { id: 'ParamEyeRSmile', label: 'Right Eye Smile', labelZh: '右眼微笑', group: 'eyes', min: 0, max: 1, defaultValue: 0, step: 0.01 },
  { id: 'ParamEyeBallX', label: 'Gaze X', labelZh: '视线水平', group: 'eyes', min: -1, max: 1, defaultValue: 0, step: 0.01 },
  { id: 'ParamEyeBallY', label: 'Gaze Y', labelZh: '视线垂直', group: 'eyes', min: -1, max: 1, defaultValue: 0, step: 0.01 },
  { id: 'ParamEyeStarry', label: 'Starry Eyes', labelZh: '星星眼', group: 'eyes', min: 0, max: 1, defaultValue: 0, step: 0.01 },

  // Brows
  { id: 'ParamBrowLY', label: 'Left Brow Y', labelZh: '左眉高低', group: 'brows', min: -1, max: 1, defaultValue: 0, step: 0.01 },
  { id: 'ParamBrowRY', label: 'Right Brow Y', labelZh: '右眉高低', group: 'brows', min: -1, max: 1, defaultValue: 0, step: 0.01 },
  { id: 'ParamBrowLAngle', label: 'Left Brow Angle', labelZh: '左眉倾角', group: 'brows', min: -1, max: 1, defaultValue: 0, step: 0.01 },
  { id: 'ParamBrowRAngle', label: 'Right Brow Angle', labelZh: '右眉倾角', group: 'brows', min: -1, max: 1, defaultValue: 0, step: 0.01 },
  { id: 'ParamBrowLForm', label: 'Left Brow Arch', labelZh: '左眉弧度', group: 'brows', min: -1, max: 1, defaultValue: 0, step: 0.01 },
  { id: 'ParamBrowRForm', label: 'Right Brow Arch', labelZh: '右眉弧度', group: 'brows', min: -1, max: 1, defaultValue: 0, step: 0.01 },

  // Mouth
  { id: 'ParamMouthOpenY', label: 'Mouth Open', labelZh: '张口幅度', group: 'mouth', min: 0, max: 1, defaultValue: 0, step: 0.01 },
  { id: 'ParamMouthForm', label: 'Mouth Form', labelZh: '嘴角弧度', group: 'mouth', min: -1, max: 1, defaultValue: 0.25, step: 0.01 },
  { id: 'ParamMouthFunnel', label: 'Mouth Funnel (O)', labelZh: '圆唇 (O)', group: 'mouth', min: 0, max: 1, defaultValue: 0, step: 0.01 },
  { id: 'ParamMouthPucker', label: 'Mouth Pucker (U)', labelZh: '嘟嘴 (U)', group: 'mouth', min: 0, max: 1, defaultValue: 0, step: 0.01 },
  { id: 'ParamMouthX', label: 'Mouth X', labelZh: '嘴角偏移', group: 'mouth', min: -1, max: 1, defaultValue: 0, step: 0.01 },
  { id: 'ParamMouthClose', label: 'Mouth Close (M/B/P)', labelZh: '双唇抿合 (M/B/P)', group: 'mouth', min: 0, max: 1, defaultValue: 0, step: 0.01 },
  { id: 'ParamTongueOut', label: 'Tongue Out', labelZh: '吐舌', group: 'mouth', min: 0, max: 1, defaultValue: 0, step: 0.01 },
  { id: 'ParamCheekPuff', label: 'Cheek Puff', labelZh: '鼓腮', group: 'mouth', min: 0, max: 1, defaultValue: 0, step: 0.01 },
  { id: 'ParamCheek', label: 'Cheek Blush', labelZh: '脸颊红晕', group: 'mouth', min: 0, max: 1, defaultValue: 0.22, step: 0.01 },

  // Body
  { id: 'ParamBodyAngleX', label: 'Body X', labelZh: '身体左右转', group: 'body', min: -15, max: 15, defaultValue: 0, step: 0.5, unit: '°' },
  { id: 'ParamBodyAngleY', label: 'Body Y', labelZh: '身体前后仰', group: 'body', min: -10, max: 10, defaultValue: 0, step: 0.5, unit: '°' },
  { id: 'ParamBodyAngleZ', label: 'Body Z', labelZh: '身体倾斜', group: 'body', min: -12, max: 12, defaultValue: 0, step: 0.5, unit: '°' },
  { id: 'ParamArmL', label: 'Left Arm', labelZh: '左臂摆动', group: 'body', min: -1, max: 1, defaultValue: 0, step: 0.02 },
  { id: 'ParamArmR', label: 'Right Arm', labelZh: '右臂摆动', group: 'body', min: -1, max: 1, defaultValue: 0, step: 0.02 },
  { id: 'ParamBodyOffsetY', label: 'Body Bounce Y', labelZh: '身体起伏', group: 'body', min: -1, max: 1, defaultValue: 0, step: 0.02 },
  { id: 'ParamArmLBend', label: 'Left Forearm Bend', labelZh: '左前臂微弯', group: 'body', min: -1, max: 1, defaultValue: 0, step: 0.02 },
  { id: 'ParamArmRBend', label: 'Right Forearm Bend', labelZh: '右前臂微弯', group: 'body', min: -1, max: 1, defaultValue: 0, step: 0.02 },
  { id: 'ParamWristL', label: 'Left Wrist Rotate', labelZh: '左手腕旋转', group: 'body', min: -1, max: 1, defaultValue: 0, step: 0.02 },
  { id: 'ParamWristR', label: 'Right Wrist Rotate', labelZh: '右手腕旋转', group: 'body', min: -1, max: 1, defaultValue: 0, step: 0.02 },
  { id: 'ParamBreath', label: 'Breath', labelZh: '呼吸', group: 'body', min: 0, max: 1, defaultValue: 0.5, step: 0.01 },

  // Physics Outputs
  { id: 'ParamHairFront', label: 'Bangs', labelZh: '前刘海', group: 'physics', min: -1.2, max: 1.2, defaultValue: 0, step: 0.01, readOnlyPhysics: true },
  { id: 'ParamHairSide1', label: 'Side Hair Mid', labelZh: '侧发中段', group: 'physics', min: -1.2, max: 1.2, defaultValue: 0, step: 0.01, readOnlyPhysics: true },
  { id: 'ParamHairSide2', label: 'Side Hair Tip', labelZh: '侧发发梢', group: 'physics', min: -1.2, max: 1.2, defaultValue: 0, step: 0.01, readOnlyPhysics: true },
  { id: 'ParamHairBack1', label: 'Back Hair Mid', labelZh: '后发中段', group: 'physics', min: -1.2, max: 1.2, defaultValue: 0, step: 0.01, readOnlyPhysics: true },
  { id: 'ParamHairBack2', label: 'Back Hair Tip', labelZh: '后发发尾', group: 'physics', min: -1.2, max: 1.2, defaultValue: 0, step: 0.01, readOnlyPhysics: true },
  { id: 'ParamKemonoEarBounce', label: 'Wolf Ears', labelZh: '狼耳弹性', group: 'physics', min: -1.2, max: 1.2, defaultValue: 0, step: 0.01, readOnlyPhysics: true },
  { id: 'ParamTailWag1', label: 'Tail Mid', labelZh: '狼尾中段', group: 'physics', min: -1.2, max: 1.2, defaultValue: 0, step: 0.01, readOnlyPhysics: true },
  { id: 'ParamTailWag2', label: 'Tail Tip', labelZh: '狼尾尾尖', group: 'physics', min: -1.2, max: 1.2, defaultValue: 0, step: 0.01, readOnlyPhysics: true },
  { id: 'ParamEarringSway', label: 'Heart Earring', labelZh: '爱心耳环', group: 'physics', min: -1.2, max: 1.2, defaultValue: 0, step: 0.01, readOnlyPhysics: true },
  { id: 'ParamBagSway', label: 'Hip Bag & Plush', labelZh: '腰包与小狗挂件', group: 'physics', min: -1.2, max: 1.2, defaultValue: 0, step: 0.01, readOnlyPhysics: true },
  { id: 'ParamCameraSway', label: 'Retro Camera', labelZh: '复古相机惯性', group: 'physics', min: -1.2, max: 1.2, defaultValue: 0, step: 0.01, readOnlyPhysics: true },
  { id: 'ParamEyeJellyX', label: 'Eye Jelly X', labelZh: '眼部高光 X', group: 'physics', min: -1.2, max: 1.2, defaultValue: 0, step: 0.01, readOnlyPhysics: true },
  { id: 'ParamEyeJellyY', label: 'Eye Jelly Y', labelZh: '眼部高光 Y', group: 'physics', min: -1.2, max: 1.2, defaultValue: 0, step: 0.01, readOnlyPhysics: true },
  { id: 'ParamLashWiggle', label: 'Lash Wiggle', labelZh: '睫毛微颤', group: 'physics', min: -1.2, max: 1.2, defaultValue: 0, step: 0.01, readOnlyPhysics: true },
  { id: 'ParamHandLSwing', label: 'Left Wrist Lag', labelZh: '左手腕惯性', group: 'physics', min: -1, max: 1, defaultValue: 0, step: 0.01, readOnlyPhysics: true },
  { id: 'ParamHandRSwing', label: 'Right Wrist Lag', labelZh: '右手腕惯性', group: 'physics', min: -1, max: 1, defaultValue: 0, step: 0.01, readOnlyPhysics: true },
];

export function createDefaultParams(): ParamValues {
  const out = {} as ParamValues;
  for (const def of PARAM_DEFINITIONS) {
    out[def.id] = def.defaultValue;
  }
  return out;
}

export const VOWEL_PRESETS: VowelPreset[] = [
  { id: 'REST', label: '闭', kana: '–', params: { ParamMouthOpenY: 0, ParamMouthForm: 0.25, ParamMouthFunnel: 0, ParamMouthPucker: 0, ParamMouthX: 0 } },
  { id: 'A', label: 'A', kana: 'あ', params: { ParamMouthOpenY: 0.92, ParamMouthForm: 0.45, ParamMouthFunnel: 0.12, ParamMouthPucker: 0, ParamMouthX: 0 } },
  { id: 'I', label: 'I', kana: 'い', params: { ParamMouthOpenY: 0.34, ParamMouthForm: 1.0, ParamMouthFunnel: 0, ParamMouthPucker: 0, ParamMouthX: 0 } },
  { id: 'U', label: 'U', kana: 'う', params: { ParamMouthOpenY: 0.46, ParamMouthForm: -0.4, ParamMouthFunnel: 0.55, ParamMouthPucker: 0.92, ParamMouthX: 0 } },
  { id: 'E', label: 'E', kana: 'え', params: { ParamMouthOpenY: 0.62, ParamMouthForm: 0.65, ParamMouthFunnel: 0.05, ParamMouthPucker: 0, ParamMouthX: 0 } },
  { id: 'O', label: 'O', kana: 'お', params: { ParamMouthOpenY: 0.82, ParamMouthForm: -0.35, ParamMouthFunnel: 0.95, ParamMouthPucker: 0.48, ParamMouthX: 0 } },
];

export const EXPRESSION_PRESETS: ExpressionPreset[] = [
  {
    id: 'default',
    name: 'Neutral',
    nameZh: '默认待机',
    description: '标准正面柔和微笑',
    params: {
      ParamEyeLOpen: 1, ParamEyeROpen: 1, ParamEyeLSmile: 0, ParamEyeRSmile: 0, ParamEyeStarry: 0,
      ParamBrowLY: 0, ParamBrowRY: 0, ParamBrowLAngle: 0, ParamBrowRAngle: 0, ParamBrowLForm: 0, ParamBrowRForm: 0,
      ParamMouthOpenY: 0, ParamMouthForm: 0.25, ParamMouthFunnel: 0, ParamMouthPucker: 0, ParamMouthX: 0,
      ParamCheekPuff: 0, ParamCheek: 0.22,
    },
  },
  {
    id: 'happy',
    name: 'Happy',
    nameZh: '元气开心',
    description: '笑眼开口大笑 + 微微星芒',
    params: {
      ParamEyeLOpen: 0.94, ParamEyeROpen: 0.94, ParamEyeLSmile: 0.72, ParamEyeRSmile: 0.72, ParamEyeStarry: 0.4,
      ParamBrowLY: 0.45, ParamBrowRY: 0.45, ParamBrowLAngle: 0.22, ParamBrowRAngle: 0.22, ParamBrowLForm: 0.35, ParamBrowRForm: 0.35,
      ParamMouthOpenY: 0.88, ParamMouthForm: 0.95, ParamMouthFunnel: 0.08, ParamMouthPucker: 0, ParamMouthX: 0,
      ParamCheekPuff: 0, ParamCheek: 0.82,
    },
  },
  {
    id: 'wink',
    name: 'Wink',
    nameZh: '俏皮 Wink',
    description: '单眼闭眼微笑 + 俏皮开口',
    params: {
      ParamEyeLOpen: 0, ParamEyeROpen: 1.02, ParamEyeLSmile: 1.0, ParamEyeRSmile: 0.35, ParamEyeStarry: 0.35,
      ParamBrowLY: 0.2, ParamBrowRY: 0.45, ParamBrowLAngle: 0.3, ParamBrowRAngle: 0.15, ParamBrowLForm: 0.25, ParamBrowRForm: 0.35,
      ParamMouthOpenY: 0.56, ParamMouthForm: 0.88, ParamMouthFunnel: 0, ParamMouthPucker: 0, ParamMouthX: 0.35,
      ParamCheekPuff: 0, ParamCheek: 0.68,
    },
  },
  {
    id: 'starry',
    name: 'Starry Wow',
    nameZh: '星芒惊喜',
    description: '闪亮星星眼 + O 型嘟嘴',
    params: {
      ParamEyeLOpen: 1.2, ParamEyeROpen: 1.2, ParamEyeLSmile: 0.15, ParamEyeRSmile: 0.15, ParamEyeStarry: 1.0,
      ParamBrowLY: 0.85, ParamBrowRY: 0.85, ParamBrowLAngle: 0.3, ParamBrowRAngle: 0.3, ParamBrowLForm: 0.6, ParamBrowRForm: 0.6,
      ParamMouthOpenY: 0.84, ParamMouthForm: -0.25, ParamMouthFunnel: 0.92, ParamMouthPucker: 0.45, ParamMouthX: 0,
      ParamCheekPuff: 0, ParamCheek: 0.58,
    },
  },
  {
    id: 'shy',
    name: 'Shy Pout',
    nameZh: '鼓腮害羞',
    description: '脸颊鼓腮泛红 + 嘟嘴',
    params: {
      ParamEyeLOpen: 0.9, ParamEyeROpen: 0.9, ParamEyeLSmile: 0.25, ParamEyeRSmile: 0.25, ParamEyeStarry: 0,
      ParamBrowLY: 0.2, ParamBrowRY: 0.2, ParamBrowLAngle: 0.55, ParamBrowRAngle: 0.55, ParamBrowLForm: 0.4, ParamBrowRForm: 0.4,
      ParamMouthOpenY: 0.24, ParamMouthForm: -0.45, ParamMouthFunnel: 0.4, ParamMouthPucker: 0.95, ParamMouthX: -0.2,
      ParamCheekPuff: 0.92, ParamCheek: 1.0,
    },
  },
  {
    id: 'smile_closed',
    name: 'Sweet Smile',
    nameZh: '眯眼甜笑',
    description: '双眼微笑闭合 + 开口笑',
    params: {
      ParamEyeLOpen: 0, ParamEyeROpen: 0, ParamEyeLSmile: 1.0, ParamEyeRSmile: 1.0, ParamEyeStarry: 0,
      ParamBrowLY: 0.38, ParamBrowRY: 0.38, ParamBrowLAngle: 0.25, ParamBrowRAngle: 0.25, ParamBrowLForm: 0.3, ParamBrowRForm: 0.3,
      ParamMouthOpenY: 0.68, ParamMouthForm: 0.85, ParamMouthFunnel: 0, ParamMouthPucker: 0, ParamMouthX: 0,
      ParamCheekPuff: 0, ParamCheek: 0.78,
    },
  },
  {
    id: 'focused',
    name: 'Focused',
    nameZh: '专注观察',
    description: '微眯双目 + 认真神态',
    params: {
      ParamEyeLOpen: 0.82, ParamEyeROpen: 0.82, ParamEyeLSmile: 0, ParamEyeRSmile: 0, ParamEyeStarry: 0,
      ParamBrowLY: -0.35, ParamBrowRY: -0.35, ParamBrowLAngle: -0.45, ParamBrowRAngle: -0.45, ParamBrowLForm: -0.35, ParamBrowRForm: -0.35,
      ParamMouthOpenY: 0, ParamMouthForm: -0.35, ParamMouthFunnel: 0, ParamMouthPucker: 0.18, ParamMouthX: 0,
      ParamCheekPuff: 0, ParamCheek: 0.1,
    },
  },
  {
    id: 'smug',
    name: 'Smug',
    nameZh: '得意坏笑',
    description: '半眯眼 + 歪嘴自信笑',
    params: {
      ParamEyeLOpen: 0.72, ParamEyeROpen: 0.66, ParamEyeLSmile: 0.45, ParamEyeRSmile: 0.45, ParamEyeStarry: 0,
      ParamBrowLY: 0.32, ParamBrowRY: -0.22, ParamBrowLAngle: -0.35, ParamBrowRAngle: -0.15, ParamBrowLForm: 0.25, ParamBrowRForm: -0.25,
      ParamMouthOpenY: 0, ParamMouthForm: 0.85, ParamMouthFunnel: 0, ParamMouthPucker: 0, ParamMouthX: 0.68,
      ParamCheekPuff: 0, ParamCheek: 0.35,
    },
  },
];
