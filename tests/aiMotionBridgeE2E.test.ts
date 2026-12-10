import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { createDefaultParams, type RigManifest } from '../src/types/live2d';
import { BUILTIN_MOTIONS, Live2DMotionPlayer } from '../src/engine/motionPlayer';
import { evaluateArtMesh, evaluateDeformerStates } from '../src/engine/deformerEvaluator';
import { parseAudio2FaceCsv } from '../src/engine/arkitRetargeter';
import { parseBvh, retargetSkeletonToMotionClip } from '../src/engine/skeletonRetargeter';

interface TestResult {
  name: string;
  passed: boolean;
  detail: string;
}

const results: TestResult[] = [];

function runTest(name: string, fn: () => string): void {
  try {
    const detail = fn();
    results.push({ name, passed: true, detail });
    console.log(`[PASS] ${name} — ${detail}`);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    results.push({ name, passed: false, detail: msg });
    console.error(`[FAIL] ${name} — ${msg}`);
  }
}

function assert(cond: boolean, msg: string): void {
  if (!cond) throw new Error(msg);
}

const ROOT = resolve(process.cwd());
const rigPath = resolve(ROOT, 'public/model/rig.json');
const manifest = JSON.parse(readFileSync(rigPath, 'utf-8')) as RigManifest;
const tree = manifest.deformerTree!;
assert(Boolean(tree), 'public/model/rig.json must contain baked deformerTree');

// Build base mesh grids for every part in rig.json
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
  const meshNode = tree.artMeshes.find((m) => m.partId === part.id)!;
  return {
    part,
    meshNode,
    cols,
    rows,
    basePositions,
    uvs,
    outPositions: new Float32Array(vertCount * 2),
  };
});

const canvasSize: readonly [number, number] = [manifest.canvasWidth, manifest.canvasHeight];

function evaluateFullRigFrame(
  params: ReturnType<typeof createDefaultParams>,
  boneOverrides?: Record<string, any>
): { nanCount: number; maxTorsoDeltaPx: number; evalTree: ReturnType<typeof evaluateDeformerStates> } {
  const evalTree = evaluateDeformerStates(tree, params, boneOverrides);
  let nanCount = 0;
  let maxTorsoDeltaPx = 0;

  for (const pm of partMeshes) {
    const res = evaluateArtMesh(
      pm.meshNode,
      pm.part,
      pm.basePositions,
      pm.uvs,
      pm.outPositions,
      evalTree.states,
      evalTree.nodeMap,
      params,
      [0, 0],
      canvasSize
    );
    if (!Number.isFinite(res.opacity) || !Number.isFinite(res.drawOrder)) {
      nanCount++;
    }
    const isSkinnedTorso = Boolean(pm.meshNode.skinning && pm.meshNode.skinning.boneIds.length >= 3);
    for (let i = 0; i < pm.outPositions.length; i += 2) {
      const x = pm.outPositions[i];
      const y = pm.outPositions[i + 1];
      if (!Number.isFinite(x) || !Number.isFinite(y)) {
        nanCount++;
      } else if (isSkinnedTorso) {
        const d = Math.hypot(x - pm.basePositions[i], y - pm.basePositions[i + 1]);
        if (d > maxTorsoDeltaPx) maxTorsoDeltaPx = d;
      }
    }
  }
  return { nanCount, maxTorsoDeltaPx, evalTree };
}

runTest('Baked rig.json & katana_girl/rig.json contain 3-bone spine LBS skinning', () => {
  const paths = [
    resolve(ROOT, 'public/model/rig.json'),
    resolve(ROOT, 'public/models/katana_girl/rig.json'),
  ];
  const summary: string[] = [];
  for (const p of paths) {
    const m = JSON.parse(readFileSync(p, 'utf-8')) as RigManifest;
    const t = m.deformerTree!;
    assert(Boolean(t), `${p} missing deformerTree`);
    const ids = new Set(t.deformers.map((d) => d.id));
    for (const boneId of ['D_spine_pelvis', 'D_spine_waist', 'D_spine_chest']) {
      assert(ids.has(boneId), `${p} missing ${boneId}`);
    }
    const skinned = t.artMeshes.filter((am) => am.skinning && am.skinning.boneIds.length === 3);
    assert(skinned.length > 0, `${p} has no 3-bone LBS skinned ArtMeshes`);
    for (const am of skinned) {
      const sk = am.skinning!;
      const vertCount = sk.boneWeights.length / sk.influencesPerVertex;
      for (let v = 0; v < vertCount; v++) {
        let sum = 0;
        for (let k = 0; k < sk.influencesPerVertex; k++) {
          sum += sk.boneWeights[v * sk.influencesPerVertex + k];
        }
        assert(Math.abs(sum - 1) < 1e-4, `${p}:${am.partId} weight sum ${sum} != 1`);
      }
    }
    summary.push(`${m.modelName}:skinned=${skinned.length}`);
  }
  return summary.join(', ');
});

runTest('All 10 built-in motions emit boneOverrides === undefined (zero overhead)', () => {
  const player = new Live2DMotionPlayer();
  const base = createDefaultParams();
  let stepsChecked = 0;
  for (const clip of BUILTIN_MOTIONS) {
    player.play(clip.id, { loop: false });
    for (let s = 0; s < 12; s++) {
      const res = player.apply(0.1, base);
      assert(
        res.boneOverrides === undefined,
        `Built-in clip ${clip.id} emitted unexpected boneOverrides at step ${s}`
      );
      stepsChecked++;
    }
    player.stop();
    for (let s = 0; s < 4; s++) {
      const res = player.apply(0.06, base);
      assert(
        res.boneOverrides === undefined,
        `Built-in stop-fade for ${clip.id} emitted unexpected boneOverrides`
      );
    }
  }
  return `verified ${BUILTIN_MOTIONS.length} built-in clips (${stepsChecked} frames), boneOverrides=undefined`;
});

runTest('E2E: kimodo_upper_wave.bvh through Live2DMotionPlayer + LBS spine + arm boneOverrides', () => {
  const bvhText = readFileSync(resolve(ROOT, 'public/samples/kimodo_upper_wave.bvh'), 'utf-8');
  const seq = parseBvh(bvhText, 'BVH 挥手示例');
  assert(seq.framesWorldPos.length === 90, `Expected 90 BVH frames, got ${seq.framesWorldPos.length}`);
  assert(Math.abs(seq.fps - 30) < 0.2, `Expected 30 fps, got ${seq.fps}`);

  const clip = retargetSkeletonToMotionClip(seq, manifest);
  assert(clip.sourceFormat === 'bvh', `Expected sourceFormat=bvh, got ${clip.sourceFormat}`);
  assert(
    (clip.boneOverrideTracks?.length ?? 0) >= 15,
    `Expected >=15 boneOverrideTracks, got ${clip.boneOverrideTracks?.length ?? 0}`
  );

  const player = new Live2DMotionPlayer();
  player.registerClip(clip);
  player.play(clip.id, { loop: false });

  const base = createDefaultParams();
  let totalNans = 0;
  let activeFrames = 0;
  let peakSpineAngle = 0;
  let peakTorsoDeltaPx = 0;
  let minArmRUpperDeg = Infinity;
  let maxArmRUpperDeg = -Infinity;
  let minArmRForearmDeg = Infinity;
  let maxArmRForearmDeg = -Infinity;
  let minArmRScale = Infinity;
  let peakHeadX = 0;

  const dt = 1 / 30;
  for (let f = 0; f < 95; f++) {
    const res = player.apply(dt, base);
    if (!res.active) break;
    activeFrames++;
    if (res.boneOverrides) {
      const spPelvis = Math.abs(res.boneOverrides.D_spine_pelvis?.angleDeg ?? 0);
      const spWaist = Math.abs(res.boneOverrides.D_spine_waist?.angleDeg ?? 0);
      const spChest = Math.abs(res.boneOverrides.D_spine_chest?.angleDeg ?? 0);
      peakSpineAngle = Math.max(peakSpineAngle, spPelvis, spWaist, spChest);

      const uR = res.boneOverrides.D_armR_upper;
      const fR = res.boneOverrides.D_armR_forearm;
      if (uR?.angleDeg !== undefined) {
        minArmRUpperDeg = Math.min(minArmRUpperDeg, uR.angleDeg);
        maxArmRUpperDeg = Math.max(maxArmRUpperDeg, uR.angleDeg);
      }
      if (uR?.scaleX !== undefined) {
        minArmRScale = Math.min(minArmRScale, uR.scaleX);
      }
      if (fR?.angleDeg !== undefined) {
        minArmRForearmDeg = Math.min(minArmRForearmDeg, fR.angleDeg);
        maxArmRForearmDeg = Math.max(maxArmRForearmDeg, fR.angleDeg);
      }
    }
    peakHeadX = Math.max(peakHeadX, Math.abs(res.params.ParamAngleX));

    const frameCheck = evaluateFullRigFrame(res.params, res.boneOverrides);
    totalNans += frameCheck.nanCount;
    peakTorsoDeltaPx = Math.max(peakTorsoDeltaPx, frameCheck.maxTorsoDeltaPx);
  }

  assert(totalNans === 0, `Detected ${totalNans} NaNs during BVH playback`);
  assert(activeFrames >= 85, `Expected >=85 active frames, got ${activeFrames}`);
  assert(peakSpineAngle > 1.0, `Expected active spine LBS angles > 1°, got ${peakSpineAngle.toFixed(2)}°`);
  assert(peakTorsoDeltaPx > 2.0, `Expected visible skinned torso deformation > 2px, got ${peakTorsoDeltaPx.toFixed(2)}px`);
  const armRWaveSpan = maxArmRForearmDeg - minArmRForearmDeg;
  assert(armRWaveSpan > 30, `Expected expressive right forearm wave span > 30°, got ${armRWaveSpan.toFixed(1)}°`);
  assert(maxArmRUpperDeg > 30, `Expected right upper arm lift > 30°, got ${maxArmRUpperDeg.toFixed(1)}°`);
  assert(minArmRScale >= 0.62 && minArmRScale <= 1.0, `Arm foreshortening out of bounds: ${minArmRScale}`);
  assert(peakHeadX > 5, `Expected head yaw > 5°, got ${peakHeadX.toFixed(1)}°`);

  // Verify crossfade & stop-fade cleanly decay boneOverrides back to undefined
  player.play(clip.id, { loop: true });
  for (let i = 0; i < 30; i++) player.apply(dt, base);
  const mid = player.apply(dt, base);
  assert(mid.boneOverrides !== undefined, 'Mid-playback BVH must emit boneOverrides');
  const midUpper = Math.abs(mid.boneOverrides!.D_armR_upper?.angleDeg ?? 0);

  player.stop();
  const stopFadeMid = player.apply(0.09, base);
  assert(stopFadeMid.active && stopFadeMid.boneOverrides !== undefined, 'Stop-fade mid frame should still be fading');
  const fadedUpper = Math.abs(stopFadeMid.boneOverrides!.D_armR_upper?.angleDeg ?? 0);
  assert(fadedUpper < midUpper, `Stop-fade should attenuate boneOverride (${fadedUpper} < ${midUpper})`);

  const stopFadeDone = player.apply(0.15, base);
  assert(!stopFadeDone.active && stopFadeDone.boneOverrides === undefined, 'After stop-fade completion, boneOverrides must be undefined');

  // Verify crossfade from BVH -> built-in wave -> clears boneOverrides cleanly
  player.play(clip.id, { loop: true });
  for (let i = 0; i < 30; i++) player.apply(dt, base);
  player.play('wave', { loop: false });
  const cfMid = player.apply(0.08, base);
  assert(cfMid.boneOverrides !== undefined, 'Crossfade from BVH to built-in should smoothly fade out boneOverrides');
  for (let i = 0; i < 10; i++) player.apply(0.05, base);
  const afterCf = player.apply(0.05, base);
  assert(afterCf.boneOverrides === undefined, 'After crossfade to built-in completes, boneOverrides must be undefined');

  return `frames=${activeFrames}, 0 NaNs, peakSpine=${peakSpineAngle.toFixed(2)}°, torsoLBS=${peakTorsoDeltaPx.toFixed(1)}px, armRLift=${maxArmRUpperDeg.toFixed(1)}°, waveSpan=${armRWaveSpan.toFixed(1)}°, headYaw=${peakHeadX.toFixed(1)}°`;
});

runTest('E2E: audio2face_arkit52_greeting.csv through Live2DMotionPlayer + rig evaluation', () => {
  const csvText = readFileSync(
    resolve(ROOT, 'public/samples/audio2face_arkit52_greeting.csv'),
    'utf-8'
  );
  const clip = parseAudio2FaceCsv(csvText, 'ARKit 问候示例', 30);
  assert(clip.sourceFormat === 'arkit', `Expected sourceFormat=arkit, got ${clip.sourceFormat}`);
  assert(clip.tracks.length >= 12, `Expected >=12 active ARKit tracks, got ${clip.tracks.length}`);

  const player = new Live2DMotionPlayer();
  player.registerClip(clip);
  player.play(clip.id, { loop: false });

  const base = createDefaultParams();
  let totalNans = 0;
  let activeFrames = 0;
  let peakMouthOpen = 0;
  let peakMouthClose = 0;
  let peakMouthForm = 0;
  let peakFunnel = 0;
  let peakPucker = 0;
  let minEyeOpen = 1;
  let peakBrowY = 0;
  let peakCheekPuff = 0;
  let peakTongueOut = 0;
  let peakHeadYaw = 0;

  const dt = 1 / 30;
  for (let f = 0; f < 95; f++) {
    const res = player.apply(dt, base);
    if (!res.active) break;
    activeFrames++;
    assert(res.boneOverrides === undefined, 'ARKit clip must not emit boneOverrides');

    peakMouthOpen = Math.max(peakMouthOpen, res.params.ParamMouthOpenY);
    peakMouthClose = Math.max(peakMouthClose, res.params.ParamMouthClose);
    peakMouthForm = Math.max(peakMouthForm, res.params.ParamMouthForm);
    peakFunnel = Math.max(peakFunnel, res.params.ParamMouthFunnel);
    peakPucker = Math.max(peakPucker, res.params.ParamMouthPucker);
    minEyeOpen = Math.min(minEyeOpen, res.params.ParamEyeLOpen, res.params.ParamEyeROpen);
    peakBrowY = Math.max(peakBrowY, res.params.ParamBrowLY, res.params.ParamBrowRY);
    peakCheekPuff = Math.max(peakCheekPuff, res.params.ParamCheekPuff);
    peakTongueOut = Math.max(peakTongueOut, res.params.ParamTongueOut);
    peakHeadYaw = Math.max(peakHeadYaw, Math.abs(res.params.ParamAngleX));

    const frameCheck = evaluateFullRigFrame(res.params, res.boneOverrides);
    totalNans += frameCheck.nanCount;
  }

  assert(totalNans === 0, `Detected ${totalNans} NaNs during ARKit playback`);
  assert(activeFrames >= 85, `Expected >=85 active frames, got ${activeFrames}`);
  assert(peakMouthOpen > 0.55, `Expected peakMouthOpen > 0.55, got ${peakMouthOpen.toFixed(2)}`);
  assert(peakMouthClose > 0.4, `Expected peakMouthClose > 0.40, got ${peakMouthClose.toFixed(2)}`);
  assert(peakMouthForm > 0.6, `Expected peakMouthForm > 0.60, got ${peakMouthForm.toFixed(2)}`);
  assert(peakFunnel > 0.6, `Expected peakFunnel > 0.60, got ${peakFunnel.toFixed(2)}`);
  assert(peakPucker > 0.4, `Expected peakPucker > 0.40, got ${peakPucker.toFixed(2)}`);
  assert(minEyeOpen < 0.05, `Expected full eye blink < 0.05, got ${minEyeOpen.toFixed(2)}`);
  assert(peakBrowY > 0.3, `Expected active brow lift > 0.30, got ${peakBrowY.toFixed(2)}`);
  assert(peakCheekPuff > 0.4, `Expected cheekPuff > 0.40, got ${peakCheekPuff.toFixed(2)}`);
  assert(peakTongueOut > 0.3, `Expected tongueOut > 0.30, got ${peakTongueOut.toFixed(2)}`);
  assert(peakHeadYaw > 8, `Expected headYaw > 8°, got ${peakHeadYaw.toFixed(1)}°`);

  return `frames=${activeFrames}, 0 NaNs, mouthOpen=${peakMouthOpen.toFixed(2)}, close=${peakMouthClose.toFixed(2)}, funnel=${peakFunnel.toFixed(2)}, blinkMin=${minEyeOpen.toFixed(2)}, puff=${peakCheekPuff.toFixed(2)}, tongue=${peakTongueOut.toFixed(2)}, yaw=${peakHeadYaw.toFixed(1)}°`;
});

const passed = results.filter((r) => r.passed).length;
console.log(`\nSummary: ${passed}/${results.length} passed`);
if (passed !== results.length) {
  process.exit(1);
}
