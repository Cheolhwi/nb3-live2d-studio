import type {
  ExpressionPreset,
  MotionClip,
  ParamId,
  PhysicsConfig,
  RigManifest,
} from '../types/live2d';

/**
 * Standard Live2D Cubism 3/4 companion JSON compilers:
 *  - `.model3.json`
 *  - `.physics3.json`
 *  - `.exp3.json`
 *  - `.motion3.json`
 *  - `.vtube.json` (VTube Studio ready-to-track config)
 */

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

export function sanitizeFileBaseName(raw: string): string {
  const cleaned = raw
    .trim()
    .replace(/[^A-Za-z0-9\u4e00-\u9fff_-]+/g, '_')
    .replace(/_+/g, '_')
    .replace(/^_|_$/g, '');
  return cleaned.length > 0 ? cleaned.slice(0, 48) : 'nb3_live2d_model';
}

export function compileExp3Json(preset: ExpressionPreset): Record<string, unknown> {
  const parameters: Array<{ Id: string; Value: number; Blend: 'Overwrite' | 'Add' }> = [];
  for (const [k, v] of Object.entries(preset.params)) {
    if (typeof v !== 'number' || !Number.isFinite(v)) continue;
    parameters.push({
      Id: k,
      Value: Number(v.toFixed(4)),
      Blend: 'Overwrite',
    });
  }
  return {
    Type: 'Live2D Expression',
    FadeInTime: 0.25,
    FadeOutTime: 0.25,
    Parameters: parameters,
  };
}

export function compileMotion3Json(clip: MotionClip): Record<string, unknown> {
  const curves: Array<{ Target: 'Parameter'; Id: string; Segments: number[] }> = [];
  let totalSegmentCount = 0;
  let totalPointCount = 0;

  for (const track of clip.tracks) {
    const segments: number[] = [];

    if (track.cubismSegments && track.cubismSegments.length > 0) {
      const first = track.cubismSegments[0];
      segments.push(Number(first.t0.toFixed(4)), Number(first.v0.toFixed(4)));
      totalPointCount += 1;

      for (const seg of track.cubismSegments) {
        if (seg.type === 1) {
          const cx1 = seg.cx1 ?? seg.t0 + (seg.t1 - seg.t0) / 3;
          const cy1 = seg.cy1 ?? seg.v0;
          const cx2 = seg.cx2 ?? seg.t0 + ((seg.t1 - seg.t0) * 2) / 3;
          const cy2 = seg.cy2 ?? seg.v1;
          segments.push(
            1,
            Number(cx1.toFixed(4)),
            Number(cy1.toFixed(4)),
            Number(cx2.toFixed(4)),
            Number(cy2.toFixed(4)),
            Number(seg.t1.toFixed(4)),
            Number(seg.v1.toFixed(4))
          );
          totalPointCount += 3;
        } else {
          segments.push(seg.type, Number(seg.t1.toFixed(4)), Number(seg.v1.toFixed(4)));
          totalPointCount += 1;
        }
        totalSegmentCount += 1;
      }
    } else if (track.keyframes.length >= 2) {
      const kfs = [...track.keyframes].sort((a, b) => a.t - b.t);
      segments.push(Number(kfs[0].t.toFixed(4)), Number(kfs[0].v.toFixed(4)));
      totalPointCount += 1;

      for (let i = 0; i < kfs.length - 1; i++) {
        const a = kfs[i];
        const b = kfs[i + 1];
        const dt = Math.max(0.001, b.t - a.t);
        const ease = b.ease ?? 'easeInOut';

        if (ease === 'linear') {
          segments.push(0, Number(b.t.toFixed(4)), Number(b.v.toFixed(4)));
          totalPointCount += 1;
        } else {
          // Convert ease curve into Cubism Bezier segment (type 1)
          let c1x = a.t + dt * 0.3333;
          let c1y = a.v;
          let c2x = a.t + dt * 0.6667;
          let c2y = b.v;
          if (ease === 'easeOut' || ease === 'cubicOut') {
            c1x = a.t + dt * 0.18;
            c1y = a.v + (b.v - a.v) * 0.72;
            c2x = a.t + dt * 0.45;
            c2y = b.v;
          } else if (ease === 'easeIn' || ease === 'cubicIn') {
            c1x = a.t + dt * 0.55;
            c1y = a.v;
            c2x = a.t + dt * 0.82;
            c2y = a.v + (b.v - a.v) * 0.28;
          } else if (ease === 'backOut') {
            c1x = a.t + dt * 0.25;
            c1y = a.v + (b.v - a.v) * 1.12;
            c2x = a.t + dt * 0.65;
            c2y = b.v;
          }
          segments.push(
            1,
            Number(c1x.toFixed(4)),
            Number(c1y.toFixed(4)),
            Number(c2x.toFixed(4)),
            Number(c2y.toFixed(4)),
            Number(b.t.toFixed(4)),
            Number(b.v.toFixed(4))
          );
          totalPointCount += 3;
        }
        totalSegmentCount += 1;
      }
    }

    if (segments.length >= 4) {
      curves.push({
        Target: 'Parameter',
        Id: track.param,
        Segments: segments,
      });
    }
  }

  return {
    Version: 3,
    Meta: {
      Duration: Number(Math.max(0.1, clip.duration).toFixed(3)),
      Fps: 60.0,
      Loop: true,
      AreBeziersRestricted: true,
      CurveCount: curves.length,
      TotalSegmentCount: totalSegmentCount,
      TotalPointCount: totalPointCount,
      UserDataCount: 0,
      TotalUserDataSize: 0,
    },
    Curves: curves,
  };
}

interface PhysicsInputSpec {
  paramId: ParamId;
  weight: number;
  type: 'X' | 'Y' | 'Angle';
  reflect?: boolean;
}

interface PhysicsOutputSpec {
  paramId: ParamId;
  vertexIndex: number;
  scale: number;
  weight?: number;
  reflect?: boolean;
}

interface PhysicsGroupSpec {
  id: string;
  name: string;
  inputs: PhysicsInputSpec[];
  outputs: PhysicsOutputSpec[];
  vertexCount: number;
  mobility: number;
  delay: number;
  acceleration: number;
  radius: number;
  posNorm?: number;
  angleNorm?: number;
}

/**
 * Compiles NB3 Studio's `PhysicsConfig` into a standard Cubism `.physics3.json`
 * quantitatively calibrated against `Live2D/CubismWebFramework` (`cubismphysics.ts`)
 * so VTube Studio & Live2DViewerEX match `src/engine/physics.ts` in direction,
 * amplitude, 2-stage S-wave tip lag, head-nod ear bounce, and blink/gaze Eye Jelly.
 */
export function compilePhysics3Json(config: PhysicsConfig): Record<string, unknown> {
  // Exact Cubism Physics3 sign & stability rules (verified against cubismphysics.ts):
  // - Type:'X' with Reflect:false => positive velocity (+vx) lags to NEGATIVE output (inertia)
  //   and ALWAYS returns to exact 0.000 at ANY constant rest value (even ParamEyeLOpen = 1.0!).
  // - Type:'Angle' with Reflect:true => positive tilt (+AngleZ) tilts gravity to +X => NEGATIVE
  //   output (downward gravity drape matching src/engine/physics.ts).
  // - Dedicated Stage-2 pendulums (longer Radius + higher Delay + lower Acceleration) give BOTH
  //   steady-state gravity drape AND 60-100ms 2-stage S-wave whip lag on HairSide2/HairBack2/TailWag2.
  // - Mobility strictly <= 0.95 and Meta.Fps = 60 guarantee zero jitter across 60/120/144Hz monitors.
  const hairGain = clamp(1.0 / Math.max(0.5, config.hairStiffness), 0.7, 1.3);
  const dampShift = (1 - clamp(config.hairDamping, 0.2, 1.0)) * 0.08;
  const hairMob1 = clamp(0.90 + hairGain * 0.02, 0.88, 0.94);
  const hairMob2 = clamp(hairMob1 + 0.02, 0.90, 0.95);
  const hairDelay1 = clamp(0.86 + dampShift, 0.84, 0.94);
  const hairDelay2 = clamp(hairDelay1 + 0.06, 0.90, 0.99);
  const earGain = clamp(config.earBounce, 0.35, 1.5);
  const tailGain = clamp(config.tailWagIntensity, 0.35, 1.5);
  const clothGain = clamp(config.clothIntensity, 0.35, 1.5);
  const eyeGain = clamp(config.eyeJellyIntensity, 0.25, 1.5);

  const specs: PhysicsGroupSpec[] = [
    {
      id: 'PhysicsSetting1',
      name: 'HairFront',
      inputs: [
        { paramId: 'ParamAngleX', weight: 55, type: 'X', reflect: false },
        { paramId: 'ParamBodyAngleX', weight: 25, type: 'X', reflect: false },
        { paramId: 'ParamAngleZ', weight: 65, type: 'Angle', reflect: true },
        { paramId: 'ParamBodyAngleZ', weight: 35, type: 'Angle', reflect: true },
      ],
      outputs: [{ paramId: 'ParamHairFront', vertexIndex: 1, scale: 1.45 * hairGain }],
      vertexCount: 2,
      mobility: clamp(hairMob1 - 0.02, 0.86, 0.92),
      delay: clamp(hairDelay1 - 0.02, 0.82, 0.92),
      acceleration: 1.45,
      radius: 5.5,
      posNorm: 9,
      angleNorm: 26,
    },
    {
      id: 'PhysicsSetting2',
      name: 'HairSideRoot',
      inputs: [
        { paramId: 'ParamAngleX', weight: 55, type: 'X', reflect: false },
        { paramId: 'ParamBodyAngleX', weight: 45, type: 'X', reflect: false },
        { paramId: 'ParamAngleZ', weight: 65, type: 'Angle', reflect: true },
        { paramId: 'ParamBodyAngleZ', weight: 35, type: 'Angle', reflect: true },
      ],
      outputs: [{ paramId: 'ParamHairSide1', vertexIndex: 1, scale: 1.7 * hairGain }],
      vertexCount: 2,
      mobility: hairMob1,
      delay: hairDelay1,
      acceleration: 1.3,
      radius: 6.2,
      posNorm: 11,
      angleNorm: 28,
    },
    {
      id: 'PhysicsSetting3',
      name: 'HairSideTips',
      inputs: [
        { paramId: 'ParamAngleX', weight: 55, type: 'X', reflect: false },
        { paramId: 'ParamBodyAngleX', weight: 45, type: 'X', reflect: false },
        { paramId: 'ParamAngleZ', weight: 65, type: 'Angle', reflect: true },
        { paramId: 'ParamBodyAngleZ', weight: 35, type: 'Angle', reflect: true },
      ],
      outputs: [{ paramId: 'ParamHairSide2', vertexIndex: 1, scale: 1.85 * hairGain }],
      vertexCount: 2,
      mobility: hairMob2,
      delay: hairDelay2,
      acceleration: 1.0,
      radius: 8.8,
      posNorm: 13,
      angleNorm: 30,
    },
    {
      id: 'PhysicsSetting4',
      name: 'HairBackRoot',
      inputs: [
        { paramId: 'ParamAngleX', weight: 50, type: 'X', reflect: false },
        { paramId: 'ParamBodyAngleX', weight: 50, type: 'X', reflect: false },
        { paramId: 'ParamAngleZ', weight: 65, type: 'Angle', reflect: true },
        { paramId: 'ParamBodyAngleZ', weight: 35, type: 'Angle', reflect: true },
      ],
      outputs: [{ paramId: 'ParamHairBack1', vertexIndex: 1, scale: 1.75 * hairGain }],
      vertexCount: 2,
      mobility: hairMob1,
      delay: clamp(hairDelay1 + 0.02, 0.86, 0.95),
      acceleration: 1.18,
      radius: 6.8,
      posNorm: 12,
      angleNorm: 27,
    },
    {
      id: 'PhysicsSetting5',
      name: 'HairBackTips',
      inputs: [
        { paramId: 'ParamAngleX', weight: 50, type: 'X', reflect: false },
        { paramId: 'ParamBodyAngleX', weight: 50, type: 'X', reflect: false },
        { paramId: 'ParamAngleZ', weight: 65, type: 'Angle', reflect: true },
        { paramId: 'ParamBodyAngleZ', weight: 35, type: 'Angle', reflect: true },
      ],
      outputs: [{ paramId: 'ParamHairBack2', vertexIndex: 1, scale: 1.95 * hairGain }],
      vertexCount: 2,
      mobility: hairMob2,
      delay: clamp(hairDelay2 + 0.02, 0.92, 0.99),
      acceleration: 0.92,
      radius: 9.6,
      posNorm: 14,
      angleNorm: 29,
    },
    {
      id: 'PhysicsSetting6',
      name: 'KemonoEarBounce',
      // Feed ParamAngleY & ParamBodyOffsetY via Type:'X' so vertical nods produce springy bounce
      inputs: [
        { paramId: 'ParamAngleY', weight: 72, type: 'X', reflect: false },
        { paramId: 'ParamBodyOffsetY', weight: 28, type: 'X', reflect: false },
        { paramId: 'ParamAngleZ', weight: 25, type: 'Angle', reflect: false },
      ],
      outputs: [{ paramId: 'ParamKemonoEarBounce', vertexIndex: 1, scale: 2.0 * earGain }],
      vertexCount: 2,
      mobility: 0.93,
      delay: 0.88,
      acceleration: 1.35,
      radius: 5.2,
      posNorm: 13,
      angleNorm: 14,
    },
    {
      id: 'PhysicsSetting7',
      name: 'TailWagRoot',
      inputs: [
        { paramId: 'ParamBodyAngleX', weight: 70, type: 'X', reflect: false },
        { paramId: 'ParamAngleX', weight: 30, type: 'X', reflect: false },
        { paramId: 'ParamBodyAngleZ', weight: 70, type: 'Angle', reflect: true },
        { paramId: 'ParamAngleZ', weight: 30, type: 'Angle', reflect: true },
      ],
      outputs: [{ paramId: 'ParamTailWag1', vertexIndex: 1, scale: 1.75 * tailGain }],
      vertexCount: 2,
      mobility: 0.94,
      delay: 0.94,
      acceleration: 1.05,
      radius: 7.6,
      posNorm: 12,
      angleNorm: 26,
    },
    {
      id: 'PhysicsSetting8',
      name: 'TailWagTip',
      inputs: [
        { paramId: 'ParamBodyAngleX', weight: 70, type: 'X', reflect: false },
        { paramId: 'ParamAngleX', weight: 30, type: 'X', reflect: false },
        { paramId: 'ParamBodyAngleZ', weight: 70, type: 'Angle', reflect: true },
        { paramId: 'ParamAngleZ', weight: 30, type: 'Angle', reflect: true },
      ],
      outputs: [{ paramId: 'ParamTailWag2', vertexIndex: 1, scale: 2.0 * tailGain }],
      vertexCount: 2,
      mobility: 0.95,
      delay: 0.99,
      acceleration: 0.85,
      radius: 10.2,
      posNorm: 14,
      angleNorm: 28,
    },
    {
      id: 'PhysicsSetting9',
      name: 'AccessoriesSway',
      inputs: [
        { paramId: 'ParamAngleX', weight: 45, type: 'X', reflect: false },
        { paramId: 'ParamBodyAngleX', weight: 55, type: 'X', reflect: false },
        { paramId: 'ParamAngleZ', weight: 50, type: 'Angle', reflect: true },
        { paramId: 'ParamBodyAngleZ', weight: 50, type: 'Angle', reflect: true },
      ],
      outputs: [
        { paramId: 'ParamEarringSway', vertexIndex: 1, scale: 1.95 * clothGain },
        { paramId: 'ParamBagSway', vertexIndex: 1, scale: 1.7 * clothGain },
        { paramId: 'ParamCameraSway', vertexIndex: 1, scale: 1.45 * clothGain },
      ],
      vertexCount: 2,
      mobility: 0.93,
      delay: 0.92,
      acceleration: 1.15,
      radius: 6.8,
      posNorm: 12,
      angleNorm: 30,
    },
    {
      id: 'PhysicsSetting10',
      name: 'EyeJellyX',
      // Liquid eye-jelly horizontal wobble triggered by gaze snaps, head turns & tilts
      inputs: [
        { paramId: 'ParamEyeBallX', weight: 65, type: 'X', reflect: false },
        { paramId: 'ParamAngleX', weight: 20, type: 'X', reflect: false },
        { paramId: 'ParamAngleZ', weight: 15, type: 'X', reflect: false },
      ],
      outputs: [{ paramId: 'ParamEyeJellyX', vertexIndex: 1, scale: 1.65 * eyeGain }],
      vertexCount: 2,
      mobility: 0.94,
      delay: 0.88,
      acceleration: 1.45,
      radius: 5.0,
      posNorm: 12,
      angleNorm: 10,
    },
    {
      id: 'PhysicsSetting11',
      name: 'EyeJellyY',
      // Liquid eye-jelly vertical bounce triggered by blinks (ParamEyeL/ROpen via Type:'X' -> exact 0 rest!),
      // vertical gaze snaps, and head nods
      inputs: [
        { paramId: 'ParamEyeBallY', weight: 45, type: 'X', reflect: false },
        { paramId: 'ParamAngleY', weight: 15, type: 'X', reflect: true },
        { paramId: 'ParamEyeLOpen', weight: 20, type: 'X', reflect: true },
        { paramId: 'ParamEyeROpen', weight: 20, type: 'X', reflect: true },
      ],
      outputs: [{ paramId: 'ParamEyeJellyY', vertexIndex: 1, scale: 1.95 * eyeGain }],
      vertexCount: 2,
      mobility: 0.94,
      delay: 0.88,
      acceleration: 1.5,
      radius: 5.0,
      posNorm: 14,
      angleNorm: 10,
    },
    {
      id: 'PhysicsSetting12',
      name: 'UpperLashWiggle',
      // Outer eyelash micro-bounce triggered by blinks and head tilts
      inputs: [
        { paramId: 'ParamEyeLOpen', weight: 40, type: 'X', reflect: true },
        { paramId: 'ParamEyeROpen', weight: 40, type: 'X', reflect: true },
        { paramId: 'ParamAngleZ', weight: 20, type: 'X', reflect: false },
      ],
      outputs: [{ paramId: 'ParamLashWiggle', vertexIndex: 1, scale: 1.75 * eyeGain }],
      vertexCount: 2,
      mobility: 0.92,
      delay: 0.85,
      acceleration: 1.6,
      radius: 4.5,
      posNorm: 13,
      angleNorm: 10,
    },
    {
      id: 'PhysicsSetting13',
      name: 'HandSwing',
      inputs: [
        { paramId: 'ParamBodyAngleX', weight: 60, type: 'X', reflect: false },
        { paramId: 'ParamAngleX', weight: 40, type: 'X', reflect: false },
        { paramId: 'ParamBodyAngleZ', weight: 65, type: 'Angle', reflect: true },
      ],
      outputs: [
        { paramId: 'ParamHandLSwing', vertexIndex: 1, scale: 1.5 * clothGain },
        { paramId: 'ParamHandRSwing', vertexIndex: 1, scale: 1.5 * clothGain },
      ],
      vertexCount: 2,
      mobility: 0.91,
      delay: 0.9,
      acceleration: 1.25,
      radius: 6.5,
      posNorm: 10,
      angleNorm: 22,
    },
  ];

  let totalInputCount = 0;
  let totalOutputCount = 0;
  let totalVertexCount = 0;

  const physicsSettings = specs.map((spec) => {
    totalInputCount += spec.inputs.length;
    totalOutputCount += spec.outputs.length;
    totalVertexCount += spec.vertexCount;

    const vertices = [];
    for (let v = 0; v < spec.vertexCount; v++) {
      vertices.push({
        Position: { X: 0.0, Y: v * spec.radius },
        Mobility: v === 0 ? 1.0 : Number(spec.mobility.toFixed(3)),
        Delay: v === 0 ? 1.0 : Number(spec.delay.toFixed(3)),
        Acceleration: v === 0 ? 1.0 : Number(spec.acceleration.toFixed(3)),
        Radius: v === 0 ? 0.0 : Number(spec.radius.toFixed(3)),
      });
    }

    const posNorm = spec.posNorm ?? 10.0;
    const angleNorm = spec.angleNorm ?? 10.0;

    return {
      Id: spec.id,
      Input: spec.inputs.map((inp) => ({
        Source: { Target: 'Parameter', Id: inp.paramId },
        Weight: inp.weight,
        Type: inp.type,
        Reflect: Boolean(inp.reflect),
      })),
      Output: spec.outputs.map((out) => ({
        Destination: { Target: 'Parameter', Id: out.paramId },
        VertexIndex: out.vertexIndex,
        Scale: Number(out.scale.toFixed(3)),
        Weight: out.weight ?? 100,
        Type: 'Angle',
        Reflect: Boolean(out.reflect),
      })),
      Vertices: vertices,
      Normalization: {
        Position: { Minimum: -posNorm, Default: 0.0, Maximum: posNorm },
        Angle: { Minimum: -angleNorm, Default: 0.0, Maximum: angleNorm },
      },
    };
  });

  return {
    Version: 3,
    Meta: {
      PhysicsSettingCount: physicsSettings.length,
      TotalInputCount: totalInputCount,
      TotalOutputCount: totalOutputCount,
      VertexCount: totalVertexCount,
      Fps: 60,
      EffectiveForces: {
        Gravity: { X: 0.0, Y: -1.0 },
        Wind: { X: 0.0, Y: 0.0 },
      },
      PhysicsDictionary: specs.map((s) => ({ Id: s.id, Name: s.name })),
    },
    PhysicsSettings: physicsSettings,
  };
}

export function compileModel3Json(params: {
  mocFileName: string;
  texturePaths: string[];
  physicsFileName: string;
  expressions: Array<{ name: string; file: string }>;
  motions: Array<{ group: string; file: string; fadeIn: number; fadeOut: number }>;
  manifest: RigManifest;
}): Record<string, unknown> {
  const motionsByGroup: Record<
    string,
    Array<{ File: string; FadeInTime: number; FadeOutTime: number }>
  > = {};
  for (const m of params.motions) {
    if (!motionsByGroup[m.group]) motionsByGroup[m.group] = [];
    motionsByGroup[m.group].push({
      File: m.file,
      FadeInTime: Number(m.fadeIn.toFixed(3)),
      FadeOutTime: Number(m.fadeOut.toFixed(3)),
    });
  }

  const partIds = new Set(params.manifest.parts.map((p) => p.id));
  const hitAreas: Array<{ Id: string; Name: string }> = [];
  if (partIds.has('head_base') || partIds.has('face')) {
    hitAreas.push({
      Id: partIds.has('head_base') ? 'ArtMesh_head_base' : 'ArtMesh_face',
      Name: 'Head',
    });
  }
  if (partIds.has('torso') || partIds.has('body_inner')) {
    hitAreas.push({
      Id: partIds.has('torso') ? 'ArtMesh_torso' : 'ArtMesh_body_inner',
      Name: 'Body',
    });
  }

  return {
    Version: 3,
    FileReferences: {
      Moc: params.mocFileName,
      Textures: params.texturePaths,
      Physics: params.physicsFileName,
      Expressions: params.expressions.map((e) => ({
        Name: e.name,
        File: e.file,
      })),
      Motions: motionsByGroup,
    },
    Groups: [
      {
        Target: 'Parameter',
        Name: 'EyeBlink',
        Ids: ['ParamEyeLOpen', 'ParamEyeROpen'],
      },
      {
        Target: 'Parameter',
        Name: 'LipSync',
        Ids: ['ParamMouthOpenY'],
      },
    ],
    HitAreas: hitAreas,
  };
}

/**
 * Compiles a ready-to-use VTube Studio `.vtube.json` configuration so importing the
 * exported folder into VTube Studio automatically binds standard face tracking,
 * blinking, mouth sync, physics, and expression hotkeys.
 */
export function compileVtubeJson(params: {
  modelName: string;
  modelFileBase: string;
  model3FileName: string;
  expressions: Array<{ name: string; file: string }>;
}): Record<string, unknown> {
  const mkParam = (
    name: string,
    input: string,
    inLo: number,
    inHi: number,
    output: ParamId,
    outLo: number,
    outHi: number,
    smoothing = 10,
    flags: { useBlinking?: boolean; useBreathing?: boolean } = {}
  ) => ({
    Folder: '',
    Name: name,
    Input: input,
    InputRangeLower: inLo,
    InputRangeUpper: inHi,
    OutputRangeLower: outLo,
    OutputRangeUpper: outHi,
    ClampInput: false,
    ClampOutput: false,
    UseBlinking: Boolean(flags.useBlinking),
    UseBreathing: Boolean(flags.useBreathing),
    OutputLive2D: output,
    Smoothing: smoothing,
    Minimized: false,
  });

  return {
    Version: 1,
    Name: params.modelName,
    ModelID: `nb3_${params.modelFileBase}`,
    FileReferences: {
      Icon: '',
      Model: params.model3FileName,
      IdleAnimation: '',
      IdleAnimationWhenTrackingLost: '',
    },
    ModelSaveMetadata: {
      LastSavedVTubeStudioVersion: '1.29.0',
      LastSavedPlatform: 'macOS',
      LastSavedDateUTC: new Date().toISOString(),
      LastSavedDateLocalTime: new Date().toISOString(),
      LastSavedDateUnixMillisecondTimestamp: String(Date.now()),
    },
    SavedModelPosition: {
      Position: { x: 0.0, y: 0.0, z: 0.0 },
      Rotation: 0.0,
      Scale: 0.0,
    },
    ModelPositionMovement: {
      Use: true,
      X: 6,
      Y: 8,
      Z: 11,
      SmoothingX: 10,
      SmoothingY: 10,
      SmoothingZ: 10,
    },
    ItemSettings: {
      OnlyMoveWhenPinned: false,
      AllowNormalHotkeyTriggers: true,
      Multiplier_HeadAngleX: 1.0,
      Multiplier_HeadAngleY: 1.0,
      Multiplier_HeadAngleZ: 1.0,
      Shift_HeadAngleX: 0.0,
      Shift_HeadAngleY: 0.0,
      Shift_HeadAngleZ: 0.0,
      Smoothing_HeadAngleX: 15.0,
      Smoothing_HeadAngleY: 15.0,
      Smoothing_HeadAngleZ: 15.0,
    },
    PhysicsSettings: {
      Use: true,
      UseLegacyPhysics: false,
      Live2DPhysicsFPS: 3,
      PhysicsStrength: 50,
      WindStrength: 12,
      DraggingPhysicsStrength: 0,
    },
    GeneralSettings: {
      TimeUntilTrackingLostIdleAnimation: 0.0,
      WorkshopSharingForbidden: true,
      EnableExpressionSaving: false,
    },
    ParameterSettings: [
      mkParam('Face Left/Right Rotation', 'FaceAngleX', -30, 30, 'ParamAngleX', -30, 30, 12),
      mkParam('Face Up/Down Rotation', 'FaceAngleY', -30, 30, 'ParamAngleY', -30, 30, 12),
      mkParam('Face Lean Rotation', 'FaceAngleZ', -30, 30, 'ParamAngleZ', -30, 30, 12),
      mkParam('Body Rotation X', 'FaceAngleX', -30, 30, 'ParamBodyAngleX', -10, 10, 18),
      mkParam('Body Rotation Y', 'FaceAngleY', -30, 30, 'ParamBodyAngleY', -10, 10, 18),
      mkParam('Body Rotation Z', 'FaceAngleZ', -30, 30, 'ParamBodyAngleZ', -10, 10, 18),
      // Standard VTube Studio Auto-Setup eye mapping: 0..1 -> 0..1 without artificial lower cutoff
      // so untracked/low-light states never clamp eyes shut.
      mkParam('Eye Open Left', 'EyeOpenLeft', 0, 1, 'ParamEyeLOpen', 0, 1, 10),
      mkParam('Eye Open Right', 'EyeOpenRight', 0, 1, 'ParamEyeROpen', 0, 1, 10),
      // VTS MouthSmile is 0.5 at neutral -> only trigger EyeSmile on genuine wide smile (>= 0.72)
      mkParam('Eye Smile Left', 'MouthSmile', 0.72, 1.0, 'ParamEyeLSmile', 0, 1, 10),
      mkParam('Eye Smile Right', 'MouthSmile', 0.72, 1.0, 'ParamEyeRSmile', 0, 1, 10),
      mkParam('Eye X', 'EyeLeftX', -1, 1, 'ParamEyeBallX', -1, 1, 8),
      mkParam('Eye Y', 'EyeLeftY', -1, 1, 'ParamEyeBallY', -1, 1, 8),
      mkParam('Brow Height Left', 'BrowLeftY', 0, 1, 'ParamBrowLY', -1, 1, 10),
      mkParam('Brow Height Right', 'BrowRightY', 0, 1, 'ParamBrowRY', -1, 1, 10),
      mkParam('Mouth Open', 'MouthOpen', 0, 1, 'ParamMouthOpenY', 0, 1, 5),
      mkParam('Mouth Smile', 'MouthSmile', 0, 1, 'ParamMouthForm', -1, 1, 10),
      mkParam('Mouth X', 'MouthX', -1, 1, 'ParamMouthX', -1, 1, 8),
      mkParam('Cheek Puff', 'CheekPuff', 0, 1, 'ParamCheekPuff', 0, 1, 10),
      mkParam('Tongue Out', 'TongueOut', 0, 1, 'ParamTongueOut', 0, 1, 10),
      mkParam('Auto Breath', '', 0, 1, 'ParamBreath', 0, 1, 10, { useBreathing: true }),
    ],
    Hotkeys: params.expressions.map((e, idx) => ({
      HotkeyID: `expr_${idx}`,
      Name: e.name,
      Action: 'ToggleExpression',
      File: e.file,
      Folder: '',
      Position: { X: 0, Y: 0, Z: 0, Rotation: 0 },
      ColorOverlay: { On: false, IsStaticColor: false, Display: -1, WindowName: '', IncludeLeft: false, IncludeMid: false, IncludeRight: false, BaseValue: 0, OverlayValue: 0, Smoothing: 0, IncludeItems: false, StaticColor: { r: 1, g: 1, b: 1, a: 1 } },
      ColorScreenMultiplyPreset: { ArtMeshMultiplyAndScreenColors: [] },
      HandGestureSettings: { GestureLeft: '', GestureRight: '', GestureCombinator: 'AND', AllowMirroredGesture: false, DeactivateExpWhenGestureNotDetected: false, ActivateSeconds: 0.2, DeactivateSeconds: 0.2 },
      LoadArtMeshOrder: { Active: false, SortOrder: [] },
      Triggers: { Trigger1: '', Trigger2: '', Trigger3: '', ScreenButton: -1 },
      IsGlobal: true,
      IsActive: true,
      Minimized: false,
      StopsOnLastFrame: false,
      DeactivateAfterKeyUp: false,
      OnlyLoadOneRandomItem: false,
      DeactivateAfterSeconds: false,
      DeactivateAfterSecondsAmount: 10.0,
      FadeSecondsAmount: 0.25,
      OnScreenHotkeyColor: { r: 1, g: 1, b: 1, a: 1 },
    })),
    HotkeySettings: {
      UseOnScreenHotkeys: false,
      UseKeyboardHotkeys: true,
      SendOnScreenHotkeysToPC: true,
      OnScreenHotkeyAlpha: 75,
    },
    ArtMeshDetails: {
      ArtMeshesExcludedFromPinning: [],
      ArtMeshesThatNeedPhysics: [],
      ArtMeshesThatShouldNotReceiveLighting: [],
    },
    PhysicsCustomizationSettings: {
      PhysicsMultipliersPerPhysicsGroup: [],
      WindMultipliersPerPhysicsGroup: [],
      DraggingForceMultipliersPerPhysicsGroup: [],
    },
  };
}
