import type { DeformerTree, PartColorTint } from './deformerTree';

export type {
  ArtMeshNode,
  ArtMeshSkinning,
  BoneOverride,
  BoneOverrideMap,
  DeformerNode,
  DeformerTree,
  GlueBinding,
  GlueVertexPair,
  MeshKeyform,
  MeshParamBinding,
  PartColorTint,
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

export type HandSwapSide = 'left' | 'right' | 'both';

export interface HandSwapMeta {
  side: HandSwapSide;
  label: string;
  prompt: string;
  /** Dedicated RotationDeformer id (`D_swap_<partId>`) parented to torso sway */
  deformerId?: string;
  createdAt?: string;
}

/** Default arm/hand part IDs hidden when a left-side or both-side hand swap is active (mirrors VTB-LIVE-2401's s手消失L/R). */
export const DEFAULT_ARM_PART_IDS_L = [
  'arm_L',
  'arm_L_upper',
  'arm_L_forearm',
  'hand_L',
  'arm_L_raised',
  'hand_L_open',
] as const;

export const DEFAULT_ARM_PART_IDS_R = [
  'arm_R',
  'arm_R_upper',
  'arm_R_forearm',
  'hand_R',
  'arm_R_raised',
  'hand_R_open',
] as const;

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
  /** Present on AI-generated toggleable hand/prop swap overlays (VTB-LIVE-2401 handle/mic/tarot pattern) */
  handSwap?: HandSwapMeta;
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

export type StudioMode = 'cursor' | 'demo' | 'manual' | 'webcam';

export type PartTintScope = 'all' | Live2DPartMeta['group'];

export interface RenderOptions {
  showMeshWireframe: boolean;
  backgroundStyle: 'paper' | 'soft' | 'grid' | 'dark';
  zoom: number;
  panX: number;
  panY: number;
  explode: number; // 0..1 exploded part-separation view
  /** Toggle Glue seam bindings on/off for live before/after comparison (default true) */
  enableGlue?: boolean;
  /** Optional live global / per-group Multiply & Screen color tints */
  groupTints?: Partial<Record<PartTintScope, PartColorTint>>;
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

export interface DrawOrderTrack {
  partId: string;
  keyframes: MotionKeyframe[];
}

export interface PartOpacityTrack {
  partId: string;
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
  drawOrderTracks?: DrawOrderTrack[];
  partOpacityTracks?: PartOpacityTrack[];
  source?: 'builtin' | 'motion3' | 'gesture';
  sourceFormat?: 'builtin' | 'motion3' | 'bvh' | 'kimodo' | 'arkit' | 'gesture';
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
      ParamEyeBallX: 0, ParamEyeBallY: 0,
      ParamBrowLY: 0, ParamBrowRY: 0, ParamBrowLAngle: 0, ParamBrowRAngle: 0, ParamBrowLForm: 0, ParamBrowRForm: 0,
      ParamMouthOpenY: 0, ParamMouthForm: 0.25, ParamMouthFunnel: 0, ParamMouthPucker: 0, ParamMouthX: 0,
      ParamTongueOut: 0, ParamCheekPuff: 0, ParamCheek: 0.22,
    },
  },
  {
    id: 'shy',
    name: 'Shy Blush',
    nameZh: '脸红害羞',
    description: '双颊绯红泛晕 + 害羞微抿轻嘟嘴',
    params: {
      ParamEyeLOpen: 0.88, ParamEyeROpen: 0.88, ParamEyeLSmile: 0.28, ParamEyeRSmile: 0.28, ParamEyeStarry: 0,
      ParamEyeBallX: 0.22, ParamEyeBallY: -0.08,
      ParamBrowLY: 0.22, ParamBrowRY: 0.22, ParamBrowLAngle: 0.56, ParamBrowRAngle: 0.56, ParamBrowLForm: 0.42, ParamBrowRForm: 0.42,
      ParamMouthOpenY: 0.16, ParamMouthForm: -0.22, ParamMouthFunnel: 0.22, ParamMouthPucker: 0.65, ParamMouthX: -0.16,
      ParamTongueOut: 0, ParamCheekPuff: 0.45, ParamCheek: 1.0,
    },
  },
  {
    id: 'wink',
    name: 'Playful Wink',
    nameZh: '俏皮 Wink',
    description: '单眼闭眼笑弧 + 歪嘴俏皮吐舌',
    params: {
      ParamEyeLOpen: 0, ParamEyeROpen: 1.0, ParamEyeLSmile: 1.0, ParamEyeRSmile: 0.55, ParamEyeStarry: 0.42,
      ParamEyeBallX: 0, ParamEyeBallY: 0,
      ParamBrowLY: 0.18, ParamBrowRY: 0.42, ParamBrowLAngle: 0.28, ParamBrowRAngle: 0.16, ParamBrowLForm: 0.25, ParamBrowRForm: 0.35,
      ParamMouthOpenY: 0.42, ParamMouthForm: 1.0, ParamMouthFunnel: 0, ParamMouthPucker: 0, ParamMouthX: 0.6,
      ParamTongueOut: 1.0, ParamCheekPuff: 0, ParamCheek: 0.72,
    },
  },
  {
    id: 'starry',
    name: 'Starry Heart',
    nameZh: '星芒心动',
    description: '闪亮星星眼 + 绯红笑颊 + 雀跃开口笑',
    params: {
      ParamEyeLOpen: 1.18, ParamEyeROpen: 1.18, ParamEyeLSmile: 0.32, ParamEyeRSmile: 0.32, ParamEyeStarry: 1.0,
      ParamEyeBallX: 0, ParamEyeBallY: 0.08,
      ParamBrowLY: 0.65, ParamBrowRY: 0.65, ParamBrowLAngle: 0.25, ParamBrowRAngle: 0.25, ParamBrowLForm: 0.5, ParamBrowRForm: 0.5,
      ParamMouthOpenY: 0.62, ParamMouthForm: 0.92, ParamMouthFunnel: 0.15, ParamMouthPucker: 0, ParamMouthX: 0,
      ParamTongueOut: 0, ParamCheekPuff: 0, ParamCheek: 0.88,
    },
  },
  {
    id: 'smile_closed',
    name: 'Sweet Smile',
    nameZh: '眯眼甜笑',
    description: '双眼微笑闭合 + 开心开口笑',
    params: {
      ParamEyeLOpen: 0, ParamEyeROpen: 0, ParamEyeLSmile: 1.0, ParamEyeRSmile: 1.0, ParamEyeStarry: 0,
      ParamEyeBallX: 0, ParamEyeBallY: 0,
      ParamBrowLY: 0.42, ParamBrowRY: 0.42, ParamBrowLAngle: 0.25, ParamBrowRAngle: 0.25, ParamBrowLForm: 0.32, ParamBrowRForm: 0.32,
      ParamMouthOpenY: 0.68, ParamMouthForm: 0.92, ParamMouthFunnel: 0, ParamMouthPucker: 0, ParamMouthX: 0,
      ParamTongueOut: 0, ParamCheekPuff: 0, ParamCheek: 0.82,
    },
  },
  {
    id: 'sluggish',
    name: 'Sluggish',
    nameZh: '呆呆眼',
    description: '半合无神死鱼眼 + 低垂平眉 + 发呆微张嘴',
    params: {
      ParamEyeLOpen: 0.56, ParamEyeROpen: 0.56, ParamEyeLSmile: 0, ParamEyeRSmile: 0, ParamEyeStarry: 0,
      ParamEyeBallX: 0, ParamEyeBallY: -0.1,
      ParamBrowLY: -0.35, ParamBrowRY: -0.35, ParamBrowLAngle: 0.1, ParamBrowRAngle: 0.1, ParamBrowLForm: -0.15, ParamBrowRForm: -0.15,
      ParamMouthOpenY: 0.14, ParamMouthForm: -0.32, ParamMouthFunnel: 0.15, ParamMouthPucker: 0.12, ParamMouthX: 0,
      ParamTongueOut: 0, ParamCheekPuff: 0, ParamCheek: 0,
    },
  },
  {
    id: 'cry',
    name: 'Teary Cry',
    nameZh: '委屈哭哭',
    description: '上挑委屈眉 + 泪光星芒微眯眼 + 撇嘴委屈',
    params: {
      ParamEyeLOpen: 0.78, ParamEyeROpen: 0.78, ParamEyeLSmile: 0.15, ParamEyeRSmile: 0.15, ParamEyeStarry: 0.48,
      ParamEyeBallX: 0, ParamEyeBallY: 0.12,
      ParamBrowLY: 0.28, ParamBrowRY: 0.28, ParamBrowLAngle: 0.85, ParamBrowRAngle: 0.85, ParamBrowLForm: 0.65, ParamBrowRForm: 0.65,
      ParamMouthOpenY: 0.24, ParamMouthForm: -0.82, ParamMouthFunnel: 0.2, ParamMouthPucker: 0.42, ParamMouthX: 0,
      ParamTongueOut: 0, ParamCheekPuff: 0, ParamCheek: 0.65,
    },
  },
  {
    id: 'angry',
    name: 'Angry Pout',
    nameZh: '生气鼓腮',
    description: '锐利八字眉 + 凌厉眼神 + 气呼呼鼓腮',
    params: {
      ParamEyeLOpen: 0.8, ParamEyeROpen: 0.8, ParamEyeLSmile: 0, ParamEyeRSmile: 0, ParamEyeStarry: 0,
      ParamEyeBallX: 0, ParamEyeBallY: 0,
      ParamBrowLY: -0.68, ParamBrowRY: -0.68, ParamBrowLAngle: -0.92, ParamBrowRAngle: -0.92, ParamBrowLForm: -0.6, ParamBrowRForm: -0.6,
      ParamMouthOpenY: 0.16, ParamMouthForm: -0.82, ParamMouthFunnel: 0.15, ParamMouthPucker: 0.52, ParamMouthX: 0,
      ParamTongueOut: 0, ParamCheekPuff: 0.9, ParamCheek: 0.52,
    },
  },
  {
    id: 'shock',
    name: 'Shocked',
    nameZh: '震惊失色',
    description: '极度睁大双眼 + 眉毛上挑 + 惊愕倒吸气',
    params: {
      ParamEyeLOpen: 1.25, ParamEyeROpen: 1.25, ParamEyeLSmile: 0, ParamEyeRSmile: 0, ParamEyeStarry: 0,
      ParamEyeBallX: 0, ParamEyeBallY: 0,
      ParamBrowLY: 1.0, ParamBrowRY: 1.0, ParamBrowLAngle: 0.2, ParamBrowRAngle: 0.2, ParamBrowLForm: 0.62, ParamBrowRForm: 0.62,
      ParamMouthOpenY: 0.52, ParamMouthForm: -1.0, ParamMouthFunnel: 0.55, ParamMouthPucker: 0.2, ParamMouthX: 0,
      ParamTongueOut: 0, ParamCheekPuff: 0, ParamCheek: 0.05,
    },
  },
  {
    id: 'gloomy',
    name: 'Gloomy',
    nameZh: '黑脸阴沉',
    description: '低眉冷视 + 无高光压抑神态',
    params: {
      ParamEyeLOpen: 0.62, ParamEyeROpen: 0.62, ParamEyeLSmile: 0, ParamEyeRSmile: 0, ParamEyeStarry: 0,
      ParamEyeBallX: 0, ParamEyeBallY: -0.25,
      ParamBrowLY: -0.6, ParamBrowRY: -0.6, ParamBrowLAngle: -0.45, ParamBrowRAngle: -0.45, ParamBrowLForm: -0.4, ParamBrowRForm: -0.4,
      ParamMouthOpenY: 0, ParamMouthForm: -0.7, ParamMouthFunnel: 0, ParamMouthPucker: 0.1, ParamMouthX: 0,
      ParamTongueOut: 0, ParamCheekPuff: 0, ParamCheek: 0,
    },
  },
];
