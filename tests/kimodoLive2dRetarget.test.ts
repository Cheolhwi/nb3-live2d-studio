import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import {
  evaluateBoneOverrideTracks,
  parseKimodoJson,
  retargetSkeletonToMotionClip,
  type SkeletonPoseSequence,
} from '../src/engine/skeletonRetargeter';
import {
  attachKimodoFacialTracks,
  classifyKimodoFacialEmotion,
  type KimodoFacialEmotion,
} from '../src/engine/kimodoExpressionMapper';
import { evaluateArtMesh, evaluateDeformerStates } from '../src/engine/deformerEvaluator';
import { Live2DMotionPlayer } from '../src/engine/motionPlayer';
import {
  createDefaultParams,
  PARAM_DEFINITIONS,
  type MotionClip,
  type MotionKeyframe,
  type ParamId,
  type RigManifest,
} from '../src/types/live2d';

interface TestResult {
  name: string;
  passed: boolean;
  detail: string;
}

interface RangeStats {
  min: number;
  max: number;
}

const results: TestResult[] = [];

function assert(cond: boolean, message: string): void {
  if (!cond) throw new Error(message);
}

function runTest(name: string, fn: () => string | void): void {
  try {
    const detail = fn() ?? 'ok';
    results.push({ name, passed: true, detail });
  } catch (err) {
    results.push({
      name,
      passed: false,
      detail: err instanceof Error ? err.message : String(err),
    });
  }
}

function sampleLinear(keyframes: readonly MotionKeyframe[], t: number): number {
  const n = keyframes.length;
  if (n === 0) return 0;
  if (n === 1 || t <= keyframes[0].t) return keyframes[0].v;
  if (t >= keyframes[n - 1].t) return keyframes[n - 1].v;
  for (let i = 0; i < n - 1; i++) {
    const k0 = keyframes[i];
    const k1 = keyframes[i + 1];
    if (t <= k1.t) {
      const span = k1.t - k0.t;
      if (span <= 1e-9) return k1.v;
      return k0.v + (k1.v - k0.v) * ((t - k0.t) / span);
    }
  }
  return keyframes[n - 1].v;
}

function sampleClipParam(clip: MotionClip, param: ParamId, t: number): number {
  const tr = clip.tracks.find((x) => x.param === param);
  assert(Boolean(tr), `Missing track ${param}`);
  return sampleLinear(tr!.keyframes, t);
}

function computeRange(values: readonly number[]): RangeStats {
  let min = Infinity;
  let max = -Infinity;
  for (const v of values) {
    if (v < min) min = v;
    if (v > max) max = v;
  }
  return { min, max };
}

function fmtSigned(value: number, digits = 1): string {
  const sign = value >= 0 ? '+' : '';
  return `${sign}${value.toFixed(digits)}`;
}

function loadDefaultManifest(): RigManifest {
  const rigPath = resolve(process.cwd(), 'public/model/rig.json');
  return JSON.parse(readFileSync(rigPath, 'utf8')) as RigManifest;
}

function loadRealKimodoWaveSequence(): SkeletonPoseSequence {
  const fixturePath = resolve(process.cwd(), 'tests/fixtures/real_kimodo_wave_soma30.json');
  const raw = JSON.parse(readFileSync(fixturePath, 'utf8')) as Record<string, unknown>;
  assert(raw.engineMode === 'mlx', `Expected real MLX Kimodo fixture, got engineMode=${String(raw.engineMode)}`);
  assert(raw.skeleton === 'somaskel30', `Expected somaskel30 fixture, got skeleton=${String(raw.skeleton)}`);
  const seq = parseKimodoJson(raw, 'Real Kimodo Wave SOMA-30');
  assert(seq.framesWorldPos.length === 60, `Expected 60 frames, got ${seq.framesWorldPos.length}`);
  assert(
    seq.framesWorldRot !== undefined && seq.framesWorldRot.length === 60,
    'Expected 60 frames of global_rot_mats'
  );
  return seq;
}

function sampleFrameTimes(seq: SkeletonPoseSequence): number[] {
  const count = seq.framesWorldPos.length;
  const times = new Array<number>(count);
  for (let f = 0; f < count; f++) {
    times[f] = f / seq.fps;
  }
  return times;
}

runTest('Test A: Real SOMA-30 neutral head rest keeps frame-0 ParamAngleY within ±3.0°', () => {
  const manifest = loadDefaultManifest();
  const seq = loadRealKimodoWaveSequence();
  const clip = retargetSkeletonToMotionClip(seq, manifest);

  const frame0AngleY = sampleClipParam(clip, 'ParamAngleY', 0);
  assert(
    Number.isFinite(frame0AngleY) && Math.abs(frame0AngleY) <= 3.0,
    `Frame-0 ParamAngleY=${fmtSigned(frame0AngleY)}° exceeds neutral bound [-3.0°, +3.0°]`
  );

  return `frame0 ParamAngleY=${fmtSigned(frame0AngleY)}°`;
});

runTest('Test B: Real SOMA-30 safe arm kinematics have zero backward elbow snap on rig.json', () => {
  const manifest = loadDefaultManifest();
  const seq = loadRealKimodoWaveSequence();
  const clip = retargetSkeletonToMotionClip(seq, manifest);
  const times = sampleFrameTimes(seq);

  const upperRAngles: number[] = [];
  const forearmRAngles: number[] = [];
  const forearmLAngles: number[] = [];
  const armRBends: number[] = [];

  for (const t of times) {
    const ov = evaluateBoneOverrideTracks(clip.boneOverrideTracks, t);
    const upperR = ov.D_armR_upper?.angleDeg;
    const forearmR = ov.D_armR_forearm?.angleDeg;
    const forearmL = ov.D_armL_forearm?.angleDeg;
    assert(typeof upperR === 'number' && Number.isFinite(upperR), `Invalid D_armR_upper.angleDeg at t=${t}`);
    assert(typeof forearmR === 'number' && Number.isFinite(forearmR), `Invalid D_armR_forearm.angleDeg at t=${t}`);
    assert(typeof forearmL === 'number' && Number.isFinite(forearmL), `Invalid D_armL_forearm.angleDeg at t=${t}`);
    upperRAngles.push(upperR!);
    forearmRAngles.push(forearmR!);
    forearmLAngles.push(forearmL!);
    armRBends.push(sampleClipParam(clip, 'ParamArmRBend', t));
  }

  const upperRRange = computeRange(upperRAngles);
  const forearmRRange = computeRange(forearmRAngles);
  const forearmLRange = computeRange(forearmLAngles);
  const bendRRange = computeRange(armRBends);

  const failures: string[] = [];

  if (upperRRange.min < -28.0 || upperRRange.max > 70.0) {
    failures.push(
      `D_armR_upper.angleDeg [${fmtSigned(upperRRange.min)}°, ${fmtSigned(upperRRange.max)}°] outside [-28.0°, +70.0°]`
    );
  }
  if (forearmRRange.min < -22.0 || forearmRRange.max > 118.0 || forearmRRange.max < 45.0) {
    failures.push(
      `D_armR_forearm.angleDeg [${fmtSigned(forearmRRange.min)}°, ${fmtSigned(forearmRRange.max)}°] outside [-22.0°, +118.0°] or max < +45.0°`
    );
  }
  if (forearmLRange.min < -118.0 || forearmLRange.max > 22.0) {
    failures.push(
      `D_armL_forearm.angleDeg [${fmtSigned(forearmLRange.min)}°, ${fmtSigned(forearmLRange.max)}°] outside [-118.0°, +22.0°]`
    );
  }
  if (bendRRange.max < 0.35) {
    failures.push(
      `ParamArmRBend [${fmtSigned(bendRRange.min, 2)}, ${fmtSigned(bendRRange.max, 2)}] never reaches positive flexion >= +0.35`
    );
  }

  assert(failures.length === 0, failures.join('; '));

  return (
    `D_armR_upper=[${fmtSigned(upperRRange.min)}°, ${fmtSigned(upperRRange.max)}°], ` +
    `D_armR_forearm=[${fmtSigned(forearmRRange.min)}°, ${fmtSigned(forearmRRange.max)}°], ` +
    `D_armL_forearm=[${fmtSigned(forearmLRange.min)}°, ${fmtSigned(forearmLRange.max)}°], ` +
    `ParamArmRBend max=${fmtSigned(bendRRange.max, 2)}`
  );
});

runTest('Test C: Gentle 2D foreshortening option ({ minForeshortenScale: 0.88 }) bounds arm scaleX', () => {
  const manifest = loadDefaultManifest();
  const seq = loadRealKimodoWaveSequence();
  const clip = retargetSkeletonToMotionClip(seq, manifest, { minForeshortenScale: 0.88 });
  const times = sampleFrameTimes(seq);

  const upperScales: number[] = [];
  const forearmScales: number[] = [];

  for (const t of times) {
    const ov = evaluateBoneOverrideTracks(clip.boneOverrideTracks, t);
    const uScaleX = ov.D_armR_upper?.scaleX;
    const fScaleX = ov.D_armR_forearm?.scaleX;
    assert(typeof uScaleX === 'number' && Number.isFinite(uScaleX), `Invalid D_armR_upper.scaleX at t=${t}`);
    assert(typeof fScaleX === 'number' && Number.isFinite(fScaleX), `Invalid D_armR_forearm.scaleX at t=${t}`);
    upperScales.push(uScaleX!);
    forearmScales.push(fScaleX!);
  }

  const upperRange = computeRange(upperScales);
  const forearmRange = computeRange(forearmScales);

  assert(
    upperRange.min >= 0.88 - 1e-4 && upperRange.max <= 1.0 + 1e-4,
    `D_armR_upper.scaleX [${upperRange.min.toFixed(4)}, ${upperRange.max.toFixed(4)}] outside [0.88, 1.0]`
  );
  assert(
    forearmRange.min >= 0.88 - 1e-4 && forearmRange.max <= 1.14 + 1e-4,
    `D_armR_forearm.scaleX [${forearmRange.min.toFixed(4)}, ${forearmRange.max.toFixed(4)}] outside [0.88, 1.14]`
  );

  return (
    `D_armR_upper.scaleX=[${upperRange.min.toFixed(4)}, ${upperRange.max.toFixed(4)}], ` +
    `D_armR_forearm.scaleX=[${forearmRange.min.toFixed(4)}, ${forearmRange.max.toFixed(4)}]`
  );
});

interface RigMeshHarness {
  manifest: RigManifest;
  canvasSize: readonly [number, number];
  partMeshes: Array<{
    part: RigManifest['parts'][number];
    meshNode: NonNullable<RigManifest['deformerTree']>['artMeshes'][number];
    basePositions: Float32Array;
    uvs: Float32Array;
    outPositions: Float32Array;
  }>;
}

function buildRigMeshHarness(rigRelPath: string): RigMeshHarness {
  const rigPath = resolve(process.cwd(), rigRelPath);
  const manifest = JSON.parse(readFileSync(rigPath, 'utf8')) as RigManifest;
  const tree = manifest.deformerTree;
  assert(Boolean(tree), `${rigRelPath} missing baked deformerTree`);

  const partMeshes = manifest.parts.map((part) => {
    const cols = Math.max(2, part.meshCols);
    const rows = Math.max(2, part.meshRows);
    const vertCount = (cols + 1) * (rows + 1);
    const basePositions = new Float32Array(vertCount * 2);
    const uvs = new Float32Array(vertCount * 2);
    let ptr = 0;
    for (let r = 0; r <= rows; r++) {
      const v = r / rows;
      const y = part.bounds.y + v * part.bounds.h;
      for (let c = 0; c <= cols; c++) {
        const u = c / cols;
        const x = part.bounds.x + u * part.bounds.w;
        basePositions[ptr] = x;
        basePositions[ptr + 1] = y;
        uvs[ptr] = u;
        uvs[ptr + 1] = v;
        ptr += 2;
      }
    }
    const meshNode = tree!.artMeshes.find((m) => m.partId === part.id);
    assert(Boolean(meshNode), `${rigRelPath} missing artMesh for part ${part.id}`);
    return {
      part,
      meshNode: meshNode!,
      basePositions,
      uvs,
      outPositions: new Float32Array(vertCount * 2),
    };
  });

  return {
    manifest,
    canvasSize: [manifest.canvasWidth, manifest.canvasHeight],
    partMeshes,
  };
}

function evaluateClipOnRig(harness: RigMeshHarness, clip: MotionClip): { frames: number; vertices: number; nanCount: number } {
  const tree = harness.manifest.deformerTree!;
  const player = new Live2DMotionPlayer();
  player.registerClip(clip);
  player.play(clip.id, { loop: false });

  const base = createDefaultParams();
  const dt = 1 / 30;
  const maxSteps = Math.ceil(clip.duration * 30) + 4;
  let frames = 0;
  let vertices = 0;
  let nanCount = 0;

  for (let step = 0; step < maxSteps; step++) {
    const res = player.apply(dt, base);
    if (!res.active) break;
    frames++;

    const evalTree = evaluateDeformerStates(tree, res.params, res.boneOverrides);
    for (const pm of harness.partMeshes) {
      const meshRes = evaluateArtMesh(
        pm.meshNode,
        pm.part,
        pm.basePositions,
        pm.uvs,
        pm.outPositions,
        evalTree.states,
        evalTree.nodeMap,
        res.params,
        [0, 0],
        harness.canvasSize
      );
      if (!Number.isFinite(meshRes.opacity) || !Number.isFinite(meshRes.drawOrder)) {
        nanCount++;
      }
      for (let i = 0; i < pm.outPositions.length; i += 2) {
        vertices++;
        if (!Number.isFinite(pm.outPositions[i]) || !Number.isFinite(pm.outPositions[i + 1])) {
          nanCount++;
        }
      }
    }
  }

  return { frames, vertices, nanCount };
}

runTest(
  'Test D: attachKimodoFacialTracks attaches valid in-bounds expressions without clobbering body/arm tracks across all 3 models',
  () => {
    const paramBoundsMap = new Map(PARAM_DEFINITIONS.map((def) => [def.id, def]));
    const seq = loadRealKimodoWaveSequence();

    const promptCases: Array<{
      prompt: string;
      expectedEmotion: KimodoFacialEmotion;
      verifySignature: (clip: MotionClip) => void;
    }> = [
      {
        prompt: '大笑',
        expectedEmotion: 'laugh',
        verifySignature: (clip) => {
          const smileL = computeRange(clip.tracks.find((t) => t.param === 'ParamEyeLSmile')!.keyframes.map((k) => k.v));
          const mouthOpen = computeRange(clip.tracks.find((t) => t.param === 'ParamMouthOpenY')!.keyframes.map((k) => k.v));
          assert(smileL.max >= 0.85, `大笑 ParamEyeLSmile max=${smileL.max} < 0.85`);
          assert(mouthOpen.max >= 0.7, `大笑 ParamMouthOpenY max=${mouthOpen.max} < 0.70`);
        },
      },
      {
        prompt: '睡觉',
        expectedEmotion: 'sleepy',
        verifySignature: (clip) => {
          const eyeL = computeRange(clip.tracks.find((t) => t.param === 'ParamEyeLOpen')!.keyframes.map((k) => k.v));
          const eyeR = computeRange(clip.tracks.find((t) => t.param === 'ParamEyeROpen')!.keyframes.map((k) => k.v));
          assert(eyeL.min <= 0.05 && eyeR.min <= 0.05, `睡觉 eyes did not close: L=${eyeL.min}, R=${eyeR.min}`);
        },
      },
      {
        prompt: '开心挥手',
        expectedEmotion: 'happy_wave',
        verifySignature: (clip) => {
          const mouthForm = computeRange(clip.tracks.find((t) => t.param === 'ParamMouthForm')!.keyframes.map((k) => k.v));
          const eyeSmile = computeRange(clip.tracks.find((t) => t.param === 'ParamEyeLSmile')!.keyframes.map((k) => k.v));
          assert(mouthForm.max >= 0.55, `开心挥手 ParamMouthForm max=${mouthForm.max} < 0.55`);
          assert(eyeSmile.max >= 0.5, `开心挥手 ParamEyeLSmile max=${eyeSmile.max} < 0.50`);
        },
      },
      {
        prompt: '害羞',
        expectedEmotion: 'shy',
        verifySignature: (clip) => {
          const cheek = computeRange(clip.tracks.find((t) => t.param === 'ParamCheek')!.keyframes.map((k) => k.v));
          const gazeX = computeRange(clip.tracks.find((t) => t.param === 'ParamEyeBallX')!.keyframes.map((k) => k.v));
          assert(cheek.max >= 0.8, `害羞 ParamCheek max=${cheek.max} < 0.80`);
          assert(gazeX.min <= -0.3 && gazeX.max >= 0.3, `害羞 ParamEyeBallX range [${gazeX.min}, ${gazeX.max}] lacks gaze aversion`);
        },
      },
      {
        prompt: '生气',
        expectedEmotion: 'angry',
        verifySignature: (clip) => {
          const browAngle = computeRange(clip.tracks.find((t) => t.param === 'ParamBrowLAngle')!.keyframes.map((k) => k.v));
          const mouthForm = computeRange(clip.tracks.find((t) => t.param === 'ParamMouthForm')!.keyframes.map((k) => k.v));
          assert(browAngle.min <= -0.65, `生气 ParamBrowLAngle min=${browAngle.min} > -0.65`);
          assert(mouthForm.min <= -0.45, `生气 ParamMouthForm min=${mouthForm.min} > -0.45`);
        },
      },
      {
        prompt: 'neutral',
        expectedEmotion: 'neutral',
        verifySignature: (clip) => {
          const mouthForm = computeRange(clip.tracks.find((t) => t.param === 'ParamMouthForm')!.keyframes.map((k) => k.v));
          const eyeL = computeRange(clip.tracks.find((t) => t.param === 'ParamEyeLOpen')!.keyframes.map((k) => k.v));
          assert(mouthForm.max >= 0.25 && mouthForm.max <= 0.4, `neutral ParamMouthForm max=${mouthForm.max} outside [0.25, 0.40]`);
          assert(eyeL.min >= 0 && eyeL.max <= 1, `neutral ParamEyeLOpen outside [0, 1]`);
        },
      },
    ];

    const rigPaths = [
      'public/model/rig.json',
      'public/models/katana_girl/rig.json',
      'public/models/char_1796925121207_cfbe4e/rig.json',
    ];
    const harnesses = rigPaths.map((p) => buildRigMeshHarness(p));

    const defaultManifest = harnesses[0].manifest;
    const baseClip = retargetSkeletonToMotionClip(seq, defaultManifest, {
      minForeshortenScale: 0.88,
      smoothWindow: 3,
    });
    const baseTrackCount = baseClip.tracks.length;
    const baseTrackSnapshot = new Map(
      baseClip.tracks.map((tr) => [tr.param, JSON.stringify(tr)])
    );
    const baseBoneOverrideSnapshot = JSON.stringify(baseClip.boneOverrideTracks ?? []);

    const attachedCounts: string[] = [];
    for (const tc of promptCases) {
      const detected = classifyKimodoFacialEmotion(tc.prompt);
      assert(
        detected === tc.expectedEmotion,
        `Prompt "${tc.prompt}" classified as ${detected}, expected ${tc.expectedEmotion}`
      );

      const enriched = attachKimodoFacialTracks(baseClip, tc.prompt);
      assert(baseClip.tracks.length === baseTrackCount, `attachKimodoFacialTracks mutated baseClip for "${tc.prompt}"`);
      assert(
        JSON.stringify(enriched.boneOverrideTracks ?? []) === baseBoneOverrideSnapshot,
        `boneOverrideTracks altered for "${tc.prompt}"`
      );

      const addedCount = enriched.tracks.length - baseTrackCount;
      assert(addedCount >= 4, `Prompt "${tc.prompt}" added only ${addedCount} facial tracks`);

      const seenParams = new Set<ParamId>();
      for (const tr of enriched.tracks) {
        assert(!seenParams.has(tr.param), `Duplicate param track ${tr.param} for "${tc.prompt}"`);
        seenParams.add(tr.param);

        const origJson = baseTrackSnapshot.get(tr.param);
        if (origJson !== undefined) {
          assert(
            JSON.stringify(tr) === origJson,
            `Pre-existing body/head/arm track ${tr.param} was clobbered for "${tc.prompt}"`
          );
          continue;
        }

        const def = paramBoundsMap.get(tr.param);
        assert(Boolean(def), `Unknown facial param ${tr.param} for "${tc.prompt}"`);
        assert(tr.keyframes.length >= 2, `Track ${tr.param} has < 2 keyframes for "${tc.prompt}"`);

        let prevT = -Infinity;
        for (const k of tr.keyframes) {
          assert(
            Number.isFinite(k.t) && k.t >= -1e-4 && k.t <= enriched.duration + 1e-4,
            `Track ${tr.param} keyframe t=${k.t} out of [0, ${enriched.duration}] for "${tc.prompt}"`
          );
          assert(k.t >= prevT - 1e-6, `Track ${tr.param} non-monotonic t (${k.t} < ${prevT}) for "${tc.prompt}"`);
          prevT = k.t;
          assert(
            Number.isFinite(k.v) && k.v >= def!.min - 1e-4 && k.v <= def!.max + 1e-4,
            `Track ${tr.param} value ${k.v} out of [${def!.min}, ${def!.max}] for "${tc.prompt}"`
          );
        }
      }

      tc.verifySignature(enriched);
      attachedCounts.push(`${tc.prompt}(+${addedCount})`);
    }

    let totalVerts = 0;
    let totalFrames = 0;
    for (const harness of harnesses) {
      const modelBase = retargetSkeletonToMotionClip(seq, harness.manifest, {
        minForeshortenScale: 0.88,
        smoothWindow: 3,
      });
      for (const tc of promptCases) {
        const enriched = attachKimodoFacialTracks(modelBase, tc.prompt);
        const evalRes = evaluateClipOnRig(harness, enriched);
        assert(
          evalRes.frames >= 55,
          `Model ${harness.manifest.modelName} prompt "${tc.prompt}" evaluated only ${evalRes.frames} frames`
        );
        assert(
          evalRes.nanCount === 0,
          `Model ${harness.manifest.modelName} prompt "${tc.prompt}" produced ${evalRes.nanCount} NaN vertices/states`
        );
        totalFrames += evalRes.frames;
        totalVerts += evalRes.vertices;
      }
    }

    return `prompts=[${attachedCounts.join(', ')}], models=3, frames=${totalFrames}, verts=${totalVerts}, 0 NaNs`;
  }
);

let passedCount = 0;
for (const r of results) {
  const tag = r.passed ? '[PASS]' : '[FAIL]';
  console.log(`${tag} ${r.name} — ${r.detail}`);
  if (r.passed) passedCount++;
}
console.log(`\nSummary: ${passedCount}/${results.length} passed`);
if (passedCount !== results.length) {
  process.exit(1);
}
