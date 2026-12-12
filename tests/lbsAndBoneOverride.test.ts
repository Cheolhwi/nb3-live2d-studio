import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { compileAutoDeformerTree } from '../src/engine/autoRigCompiler';
import {
  evaluateArtMesh,
  evaluateDeformerStates,
  transformPointThroughChain,
  worldDeltaToMeshLocalDelta,
} from '../src/engine/deformerEvaluator';
import { BUILTIN_MOTIONS, Live2DMotionPlayer } from '../src/engine/motionPlayer';
import type {
  ArtMeshNode,
  BoneOverrideMap,
  DeformerTree,
  RotationDeformer,
} from '../src/types/deformerTree';
import type { Live2DPartMeta, ParamValues, RigManifest } from '../src/types/live2d';
import { createDefaultParams } from '../src/types/live2d';

interface TestResult {
  name: string;
  passed: boolean;
  detail: string;
}

const results: TestResult[] = [];

function assert(cond: boolean, message: string): void {
  if (!cond) throw new Error(message);
}

function assertClose(actual: number, expected: number, tol: number, label: string): void {
  const err = Math.abs(actual - expected);
  if (!Number.isFinite(err) || err > tol) {
    throw new Error(
      `${label}: expected ${expected}, got ${actual} (err=${err.toExponential(3)} > tol=${tol.toExponential(3)})`
    );
  }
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

function buildGridBuffers(part: Live2DPartMeta): {
  basePositions: Float32Array;
  uvs: Float32Array;
  outPositions: Float32Array;
  vertCount: number;
} {
  const cols = Math.max(2, part.meshCols);
  const rows = Math.max(2, part.meshRows);
  const vertCount = (cols + 1) * (rows + 1);
  const basePositions = new Float32Array(vertCount * 2);
  const uvs = new Float32Array(vertCount * 2);
  const outPositions = new Float32Array(vertCount * 2);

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
  return { basePositions, uvs, outPositions, vertCount };
}

function makePartMeta(
  id: string,
  bounds = { x: 400, y: 400, w: 100, h: 300 },
  meshCols = 2,
  meshRows = 6
): Live2DPartMeta {
  return {
    id,
    name: id,
    nameZh: id,
    group: 'body',
    src: '',
    zIndex: 10,
    pivot: [0.5, 0.5],
    bounds,
    meshCols,
    meshRows,
    visible: true,
    opacity: 1,
  };
}

// 1. boneOverrides in 'add' (default & explicit) and 'override' modes on RotationDeformer
runTest('boneOverrides add & override modes on RotationDeformer', () => {
  const bone: RotationDeformer = {
    id: 'D_test_bone',
    type: 'rotation',
    name: 'Test Bone',
    parentId: null,
    origin: [400, 500],
    bindings: [
      {
        id: 'b_arm',
        paramIds: ['ParamArmR'],
        keyValues: [[-1, 0, 1]],
        keyforms: [
          { tx: -10, ty: -5, angleDeg: -20, scaleX: 0.9, scaleY: 1.1, opacity: 0.8 },
          { tx: 0, ty: 0, angleDeg: 0, scaleX: 1, scaleY: 1, opacity: 1 },
          { tx: 10, ty: 5, angleDeg: 20, scaleX: 1.2, scaleY: 0.8, opacity: 0.9 },
        ],
      },
    ],
  };

  const tree: DeformerTree = { version: '2.0', deformers: [bone], artMeshes: [] };
  const params: ParamValues = { ...createDefaultParams(), ParamArmR: 1 };

  // Baseline without overrides
  const baseEval = evaluateDeformerStates(tree, params);
  const baseSt = baseEval.states.get('D_test_bone')!;
  assert(baseSt.type === 'rotation', 'baseSt is rotation');
  assertClose(baseSt.tx, 10, 1e-12, 'base tx');
  assertClose(baseSt.ty, 5, 1e-12, 'base ty');
  assertClose(baseSt.angleDeg, 20, 1e-12, 'base angleDeg');
  assertClose(baseSt.scaleX, 1.2, 1e-12, 'base scaleX');
  assertClose(baseSt.scaleY, 0.8, 1e-12, 'base scaleY');
  assertClose(baseSt.opacity, 0.9, 1e-12, 'base opacity');

  // Default mode ('add')
  const addOverrides: BoneOverrideMap = {
    D_test_bone: {
      tx: 4.5,
      ty: -2.5,
      angleDeg: 15,
      scaleX: 0.5,
      scaleY: 1.25,
      opacity: 0.5,
    },
  };
  const addEval = evaluateDeformerStates(tree, params, addOverrides);
  const addSt = addEval.states.get('D_test_bone')!;
  assert(addSt.type === 'rotation', 'addSt is rotation');
  assertClose(addSt.tx, 14.5, 1e-12, 'add tx');
  assertClose(addSt.ty, 2.5, 1e-12, 'add ty');
  assertClose(addSt.angleDeg, 35, 1e-12, 'add angleDeg');
  assertClose(addSt.angleRad, (35 * Math.PI) / 180, 1e-12, 'add angleRad');
  assertClose(addSt.cos, Math.cos((35 * Math.PI) / 180), 1e-12, 'add cos');
  assertClose(addSt.sin, Math.sin((35 * Math.PI) / 180), 1e-12, 'add sin');
  assertClose(addSt.scaleX, 0.6, 1e-12, 'add scaleX');
  assertClose(addSt.scaleY, 1.0, 1e-12, 'add scaleY');
  assertClose(addSt.opacity, 0.45, 1e-12, 'add opacity');

  // Override mode (partial fields override, undefined fields preserve keyform state)
  const overrideMap: BoneOverrideMap = {
    D_test_bone: {
      mode: 'override',
      tx: -3,
      angleDeg: -12,
      scaleX: 1.5,
    },
  };
  const ovEval = evaluateDeformerStates(tree, params, overrideMap);
  const ovSt = ovEval.states.get('D_test_bone')!;
  assert(ovSt.type === 'rotation', 'ovSt is rotation');
  assertClose(ovSt.tx, -3, 1e-12, 'override tx');
  assertClose(ovSt.ty, 5, 1e-12, 'override keeps undefined ty');
  assertClose(ovSt.angleDeg, -12, 1e-12, 'override angleDeg');
  assertClose(ovSt.scaleX, 1.5, 1e-12, 'override scaleX');
  assertClose(ovSt.scaleY, 0.8, 1e-12, 'override keeps undefined scaleY');
  assertClose(ovSt.opacity, 0.9, 1e-12, 'override keeps undefined opacity');

  // Full override mode
  const fullOvEval = evaluateDeformerStates(tree, params, {
    D_test_bone: {
      mode: 'override',
      tx: 0,
      ty: 0,
      angleDeg: 0,
      scaleX: 1,
      scaleY: 1,
      opacity: 0.25,
    },
  });
  const fullSt = fullOvEval.states.get('D_test_bone')!;
  assert(fullSt.type === 'rotation', 'fullSt is rotation');
  assertClose(fullSt.tx, 0, 1e-12, 'full override tx');
  assertClose(fullSt.ty, 0, 1e-12, 'full override ty');
  assertClose(fullSt.angleDeg, 0, 1e-12, 'full override angleDeg');
  assertClose(fullSt.scaleX, 1, 1e-12, 'full override scaleX');
  assertClose(fullSt.scaleY, 1, 1e-12, 'full override scaleY');
  assertClose(fullSt.opacity, 0.25, 1e-12, 'full override opacity');

  return 'add & override modes exact';
});

// 2. Multi-bone LBS skinning rest identity (0.00 px) + smooth spine bend monotonicity
runTest('Multi-bone LBS rest identity (0.00 px) & smooth spine bend monotonicity', () => {
  const pelvis: RotationDeformer = {
    id: 'D_spine_pelvis',
    type: 'rotation',
    name: 'Pelvis',
    parentId: null,
    origin: [450, 700],
    bindings: [],
  };
  const waist: RotationDeformer = {
    id: 'D_spine_waist',
    type: 'rotation',
    name: 'Waist',
    parentId: 'D_spine_pelvis',
    origin: [450, 580],
    bindings: [],
  };
  const chest: RotationDeformer = {
    id: 'D_spine_chest',
    type: 'rotation',
    name: 'Chest',
    parentId: 'D_spine_waist',
    origin: [450, 460],
    bindings: [],
  };

  const part = makePartMeta('torso_strip', { x: 400, y: 360, w: 100, h: 360 }, 2, 12);
  const { basePositions, uvs, outPositions, vertCount } = buildGridBuffers(part);

  // Joint-anchored vertical LBS weights:
  // pelvis(700) -> waist(580) -> chest(460) -> chestTop(380)
  const boneIndices: number[] = [];
  const boneWeights: number[] = [];
  for (let v = 0; v < vertCount; v++) {
    const y = basePositions[v * 2 + 1];
    if (y <= 380) {
      boneIndices.push(2, 1);
      boneWeights.push(1, 0);
    } else if (y < 460) {
      const t = (460 - y) / (460 - 380);
      boneIndices.push(2, 1);
      boneWeights.push(t, 1 - t);
    } else if (y < 580) {
      const t = (580 - y) / (580 - 460);
      boneIndices.push(1, 0);
      boneWeights.push(t, 1 - t);
    } else {
      boneIndices.push(0, 1);
      boneWeights.push(1, 0);
    }
  }

  const meshNode: ArtMeshNode = {
    partId: part.id,
    parentDeformerId: null,
    baseDrawOrder: 10,
    skinning: {
      boneIds: ['D_spine_pelvis', 'D_spine_waist', 'D_spine_chest'],
      influencesPerVertex: 2,
      boneIndices,
      boneWeights,
    },
    bindings: [],
  };

  const tree: DeformerTree = {
    version: '2.0',
    deformers: [pelvis, waist, chest],
    artMeshes: [meshNode],
  };

  const params = createDefaultParams();

  // A. Rest pose identity check (0.00 px error)
  const restEval = evaluateDeformerStates(tree, params);
  evaluateArtMesh(
    meshNode,
    part,
    basePositions,
    uvs,
    outPositions,
    restEval.states,
    restEval.nodeMap,
    params
  );

  let maxRestErr = 0;
  for (let i = 0; i < basePositions.length; i++) {
    maxRestErr = Math.max(maxRestErr, Math.abs(outPositions[i] - basePositions[i]));
  }
  assertClose(maxRestErr, 0, 1e-6, 'LBS rest pose error');

  // B. Spine bend monotonicity: bend all 3 bones clockwise (+angleDeg tilts top to +X in canvas coords)
  // Note: in canvas coords (+X right, +Y down), rotating a point ABOVE origin (y < oy) by +theta:
  // dx = (0)*cos - (y - oy)*sin = +(oy - y)*sin > 0!
  const bendOverrides: BoneOverrideMap = {
    D_spine_pelvis: { angleDeg: 6 },
    D_spine_waist: { angleDeg: 10 },
    D_spine_chest: { angleDeg: 14 },
  };
  const bentEval = evaluateDeformerStates(tree, params, bendOverrides);
  evaluateArtMesh(
    meshNode,
    part,
    basePositions,
    uvs,
    outPositions,
    bentEval.states,
    bentEval.nodeMap,
    params
  );

  // Sample centerline column (c = 1, x = 450) from bottom (r = 12, y = 760) to top (r = 0, y = 400)
  const cols = part.meshCols;
  const rows = part.meshRows;
  const centerXByRow: number[] = [];
  for (let r = rows; r >= 0; r--) {
    const vIdx = r * (cols + 1) + 1;
    centerXByRow.push(outPositions[vIdx * 2]);
  }
  for (let i = 1; i < centerXByRow.length; i++) {
    assert(
      centerXByRow[i] > centerXByRow[i - 1],
      `Expected monotonic +X bend going upward along spine: rowStep ${i} (${centerXByRow[i]} <= ${centerXByRow[i - 1]})`
    );
  }

  // Verify top vertex matches pure chest chain exactly and bottom vertex matches pure pelvis chain exactly
  const topV = 1; // r=0, c=1 -> (450, 400)
  const expectedTop = transformPointThroughChain(
    basePositions[topV * 2],
    basePositions[topV * 2 + 1],
    ['D_spine_chest', 'D_spine_waist', 'D_spine_pelvis'],
    bentEval.states,
    bentEval.nodeMap
  );
  const topErr = Math.hypot(
    outPositions[topV * 2] - expectedTop.x,
    outPositions[topV * 2 + 1] - expectedTop.y
  );
  assertClose(topErr, 0, 1e-4, 'LBS top vertex matches D_spine_chest chain');

  const botV = rows * (cols + 1) + 1; // r=12, c=1 -> (450, 760)
  const expectedBot = transformPointThroughChain(
    basePositions[botV * 2],
    basePositions[botV * 2 + 1],
    ['D_spine_pelvis'],
    bentEval.states,
    bentEval.nodeMap
  );
  const botErr = Math.hypot(
    outPositions[botV * 2] - expectedBot.x,
    outPositions[botV * 2 + 1] - expectedBot.y
  );
  assertClose(botErr, 0, 1e-4, 'LBS bottom vertex matches D_spine_pelvis chain');

  return `restErr=${maxRestErr.toExponential(2)} px, topSeamErr=${topErr.toExponential(2)} px, botX=${centerXByRow[0].toFixed(2)} -> topX=${centerXByRow[centerXByRow.length - 1].toFixed(2)}`;
});

// 3. worldDeltaToMeshLocalDelta inverse round-trip on a skinned ArtMesh (< 1e-4 px)
runTest('worldDeltaToMeshLocalDelta inverse round-trip on skinned ArtMesh (< 1e-4 px)', () => {
  const rigPath = resolve(process.cwd(), 'public/model/rig.json');
  const manifest = JSON.parse(readFileSync(rigPath, 'utf8')) as RigManifest;
  const tree = compileAutoDeformerTree(manifest);

  const bodyPart = manifest.parts.find((p) => p.id === 'body_inner')!;
  const bodyMesh = tree.artMeshes.find((m) => m.partId === 'body_inner')!;
  assert(Boolean(bodyPart && bodyMesh && bodyMesh.skinning), 'body_inner has LBS skinning');

  const { basePositions, uvs, outPositions, vertCount } = buildGridBuffers(bodyPart);

  // Active nonlinear body sway + neck warp + 3-bone spine overrides
  const params: ParamValues = {
    ...createDefaultParams(),
    ParamBodyAngleX: 11,
    ParamBodyAngleY: -6,
    ParamBodyAngleZ: 9,
    ParamBodyOffsetY: 0.4,
    ParamBreath: 0.85,
    ParamAngleX: 18,
    ParamAngleZ: -15,
  };
  const overrides: BoneOverrideMap = {
    D_spine_pelvis: { tx: 8, ty: -4, angleDeg: 7, scaleX: 1.04, scaleY: 0.97 },
    D_spine_waist: { angleDeg: -13 },
    D_spine_chest: { tx: -5, angleDeg: 19, scaleX: 0.96, scaleY: 1.05 },
  };

  const evalTree = evaluateDeformerStates(tree, params, overrides);

  // Probe vertices across chest, chest-waist blend, waist-pelvis blend, and pelvis zones
  const cols = Math.max(2, bodyPart.meshCols);
  const rows = Math.max(2, bodyPart.meshRows);
  const probeVertices = [
    Math.floor(rows * 0.12) * (cols + 1) + Math.floor(cols * 0.5),
    Math.floor(rows * 0.30) * (cols + 1) + Math.floor(cols * 0.3),
    Math.floor(rows * 0.44) * (cols + 1) + Math.floor(cols * 0.7),
    Math.floor(rows * 0.75) * (cols + 1) + Math.floor(cols * 0.5),
  ];

  const worldDrags: [number, number][] = [
    [23.5, -17.25],
    [-19.8, 28.4],
    [14.2, 19.6],
    [-26.1, -11.9],
  ];

  let maxErrWithIdx = 0;
  let maxErrWithoutIdx = 0;

  for (let p = 0; p < probeVertices.length; p++) {
    const vIdx = probeVertices[p];
    assert(vIdx >= 0 && vIdx < vertCount, 'probe vertex in bounds');
    const [wdx, wdy] = worldDrags[p];

    // Before drag
    evaluateArtMesh(
      bodyMesh,
      bodyPart,
      basePositions,
      uvs,
      outPositions,
      evalTree.states,
      evalTree.nodeMap,
      params
    );
    const beforeX = outPositions[vIdx * 2];
    const beforeY = outPositions[vIdx * 2 + 1];

    const lx = basePositions[vIdx * 2];
    const ly = basePositions[vIdx * 2 + 1];

    // A. With explicit vertexIndex
    const [ldx, ldy] = worldDeltaToMeshLocalDelta(
      'body_inner',
      lx,
      ly,
      wdx,
      wdy,
      tree,
      evalTree,
      vIdx
    );

    const movedBase = new Float32Array(basePositions);
    movedBase[vIdx * 2] += ldx;
    movedBase[vIdx * 2 + 1] += ldy;

    const afterPositions = new Float32Array(outPositions.length);
    evaluateArtMesh(
      bodyMesh,
      bodyPart,
      movedBase,
      uvs,
      afterPositions,
      evalTree.states,
      evalTree.nodeMap,
      params
    );

    const errWithIdx = Math.hypot(
      afterPositions[vIdx * 2] - beforeX - wdx,
      afterPositions[vIdx * 2 + 1] - beforeY - wdy
    );
    maxErrWithIdx = Math.max(maxErrWithIdx, errWithIdx);
    assertClose(errWithIdx, 0, 1e-4, `skinned round-trip (with vertexIndex) v=${vIdx}`);

    // B. Without vertexIndex (7-arg signature)
    const [ldx7, ldy7] = worldDeltaToMeshLocalDelta(
      'body_inner',
      lx,
      ly,
      wdx,
      wdy,
      tree,
      evalTree
    );

    const movedBase7 = new Float32Array(basePositions);
    movedBase7[vIdx * 2] += ldx7;
    movedBase7[vIdx * 2 + 1] += ldy7;

    const afterPositions7 = new Float32Array(outPositions.length);
    evaluateArtMesh(
      bodyMesh,
      bodyPart,
      movedBase7,
      uvs,
      afterPositions7,
      evalTree.states,
      evalTree.nodeMap,
      params
    );

    const errWithoutIdx = Math.hypot(
      afterPositions7[vIdx * 2] - beforeX - wdx,
      afterPositions7[vIdx * 2 + 1] - beforeY - wdy
    );
    maxErrWithoutIdx = Math.max(maxErrWithoutIdx, errWithoutIdx);
    assertClose(errWithoutIdx, 0, 1e-4, `skinned round-trip (7-arg) v=${vIdx}`);
  }

  return `maxErrWithIdx=${maxErrWithIdx.toExponential(2)} px, maxErr7Arg=${maxErrWithoutIdx.toExponential(2)} px`;
});

// 4. Compile public/model/rig.json: spine hierarchy, LBS weights, new params, 0 NaNs across all 10 motions
runTest('rig.json auto-compile: spine LBS weights (sum == 1), new params & 0 NaNs across 10 motions', () => {
  const rigPath = resolve(process.cwd(), 'public/model/rig.json');
  const manifest = JSON.parse(readFileSync(rigPath, 'utf8')) as RigManifest;
  const tree = compileAutoDeformerTree(manifest);

  const defMap = new Map(tree.deformers.map((d) => [d.id, d]));
  const meshMap = new Map(tree.artMeshes.map((m) => [m.partId, m]));

  // Verify 3-bone spine hierarchy
  const pelvis = defMap.get('D_spine_pelvis');
  const waist = defMap.get('D_spine_waist');
  const chest = defMap.get('D_spine_chest');
  assert(pelvis?.type === 'rotation' && pelvis.parentId === 'D_body_sway', 'D_spine_pelvis under D_body_sway');
  assert(waist?.type === 'rotation' && waist.parentId === 'D_spine_pelvis', 'D_spine_waist under D_spine_pelvis');
  assert(chest?.type === 'rotation' && chest.parentId === 'D_spine_waist', 'D_spine_chest under D_spine_waist');
  assert(
    chest.origin[1] < waist.origin[1] && waist.origin[1] < pelvis.origin[1],
    `Spine origins must be vertically ordered chest(${chest.origin[1]}) < waist(${waist.origin[1]}) < pelvis(${pelvis.origin[1]})`
  );

  // Verify reparenting under D_spine_chest / D_spine_pelvis
  assert(defMap.get('D_neck')?.parentId === 'D_spine_chest', 'D_neck under D_spine_chest');
  assert(defMap.get('D_armR_upper')?.parentId === 'D_spine_chest', 'D_armR_upper under D_spine_chest');
  assert(defMap.get('D_armL_upper')?.parentId === 'D_spine_chest', 'D_armL_upper under D_spine_chest');
  assert(defMap.get('D_camera_strap_rot')?.parentId === 'D_spine_chest', 'D_camera_strap_rot under D_spine_chest');
  assert(defMap.get('D_tail_rot')?.parentId === 'D_spine_pelvis', 'D_tail_rot under D_spine_pelvis');
  assert(defMap.get('D_hip_bag_rot')?.parentId === 'D_spine_pelvis', 'D_hip_bag_rot under D_spine_pelvis');

  // Verify LBS skinning weights on body_inner and jacket_torso
  let maxWeightSumErr = 0;
  let totalSkinnedVerts = 0;
  for (const partId of ['body_inner', 'jacket_torso']) {
    const part = manifest.parts.find((p) => p.id === partId)!;
    const mesh = meshMap.get(partId)!;
    assert(Boolean(mesh.skinning), `${partId} has skinning`);
    const sk = mesh.skinning!;
    assert(
      sk.boneIds.join(',') === 'D_spine_pelvis,D_spine_waist,D_spine_chest',
      `${partId} spine boneIds`
    );
    assert(sk.influencesPerVertex === 2, `${partId} influencesPerVertex === 2`);
    const vertCount = (Math.max(2, part.meshCols) + 1) * (Math.max(2, part.meshRows) + 1);
    assert(sk.boneIndices.length === vertCount * 2, `${partId} boneIndices length`);
    assert(sk.boneWeights.length === vertCount * 2, `${partId} boneWeights length`);

    const seenBones = new Set<number>();
    for (let v = 0; v < vertCount; v++) {
      const i0 = sk.boneIndices[v * 2];
      const i1 = sk.boneIndices[v * 2 + 1];
      const w0 = sk.boneWeights[v * 2];
      const w1 = sk.boneWeights[v * 2 + 1];
      assert(i0 >= 0 && i0 < 3 && i1 >= 0 && i1 < 3, `${partId} v=${v} valid bone index`);
      assert(w0 >= 0 && w0 <= 1 && w1 >= 0 && w1 <= 1, `${partId} v=${v} valid weight range`);
      if (w0 > 0) seenBones.add(i0);
      if (w1 > 0) seenBones.add(i1);
      const sumErr = Math.abs(w0 + w1 - 1);
      maxWeightSumErr = Math.max(maxWeightSumErr, sumErr);
      assertClose(w0 + w1, 1, 1e-12, `${partId} v=${v} weight sum`);
    }
    assert(seenBones.size === 3, `${partId} should span all 3 spine bones, saw ${seenBones.size}`);
    totalSkinnedVerts += vertCount;
  }

  // Verify new params: ParamWristL/R, ParamMouthClose, ParamTongueOut
  const wristEval = evaluateDeformerStates(tree, {
    ...createDefaultParams(),
    ParamWristL: 1,
    ParamWristR: -1,
  });
  const wristLSt = wristEval.states.get('D_handL_wrist')!;
  const wristRSt = wristEval.states.get('D_handR_wrist')!;
  assert(wristLSt.type === 'rotation' && wristRSt.type === 'rotation', 'wrist deformers are rotation');
  assertClose(Math.abs(wristLSt.angleDeg), 40, 1e-6, 'ParamWristL=1 -> ±40°');
  assertClose(Math.abs(wristRSt.angleDeg), 40, 1e-6, 'ParamWristR=-1 -> ±40°');

  // Verify ParamMouthClose compresses mouth_cavity & mouth_lip_open cleanly
  const openParams: ParamValues = { ...createDefaultParams(), ParamMouthOpenY: 0.85, ParamMouthClose: 0 };
  const closeParams: ParamValues = { ...createDefaultParams(), ParamMouthOpenY: 0.85, ParamMouthClose: 1 };
  const openEval = evaluateDeformerStates(tree, openParams);
  const closeEval = evaluateDeformerStates(tree, closeParams);
  for (const mpId of ['mouth_cavity', 'mouth_lip_open']) {
    const part = manifest.parts.find((p) => p.id === mpId)!;
    const mesh = meshMap.get(mpId)!;
    const bufs = buildGridBuffers(part);
    const resOpen = evaluateArtMesh(mesh, part, bufs.basePositions, bufs.uvs, bufs.outPositions, openEval.states, openEval.nodeMap, openParams);
    const resClose = evaluateArtMesh(mesh, part, bufs.basePositions, bufs.uvs, bufs.outPositions, closeEval.states, closeEval.nodeMap, closeParams);
    assert(resOpen.opacity > 0.9, `${mpId} visible when open`);
    assertClose(resClose.opacity, 0, 1e-6, `${mpId} hidden when ParamMouthClose=1`);
  }

  // Verify ParamTongueOut translates mouth_tongue downward and shows it
  const tonguePart = manifest.parts.find((p) => p.id === 'mouth_tongue')!;
  const tongueMesh = meshMap.get('mouth_tongue')!;
  const tBufOpen = buildGridBuffers(tonguePart);
  const tBufOut = buildGridBuffers(tonguePart);
  const tParamsBase: ParamValues = { ...createDefaultParams(), ParamMouthOpenY: 0.6, ParamTongueOut: 0 };
  const tParamsOut: ParamValues = { ...createDefaultParams(), ParamMouthOpenY: 0.6, ParamTongueOut: 1 };
  const tEvalBase = evaluateDeformerStates(tree, tParamsBase);
  const tEvalOut = evaluateDeformerStates(tree, tParamsOut);
  evaluateArtMesh(tongueMesh, tonguePart, tBufOpen.basePositions, tBufOpen.uvs, tBufOpen.outPositions, tEvalBase.states, tEvalBase.nodeMap, tParamsBase);
  const tOutRes = evaluateArtMesh(tongueMesh, tonguePart, tBufOut.basePositions, tBufOut.uvs, tBufOut.outPositions, tEvalOut.states, tEvalOut.nodeMap, tParamsOut);
  assert(tOutRes.opacity > 0.95, 'mouth_tongue visible when ParamTongueOut=1');
  const avgYBase =
    Array.from({ length: tBufOpen.vertCount }, (_, i) => tBufOpen.outPositions[i * 2 + 1]).reduce((a, b) => a + b, 0) /
    tBufOpen.vertCount;
  const avgYOut =
    Array.from({ length: tBufOut.vertCount }, (_, i) => tBufOut.outPositions[i * 2 + 1]).reduce((a, b) => a + b, 0) /
    tBufOut.vertCount;
  assert(avgYOut > avgYBase + 8, `mouth_tongue should shift downward on ParamTongueOut=1 (${avgYBase.toFixed(2)} -> ${avgYOut.toFixed(2)})`);

  // Verify ALL 10 existing built-in motions: 0 NaNs + zero double-roll on spine bones + identity equivalence with non-skinned baseline
  assert(BUILTIN_MOTIONS.length === 10, `Expected 10 builtin motions, got ${BUILTIN_MOTIONS.length}`);
  const partBuffers = manifest.parts.map((part) => ({
    part,
    mesh: meshMap.get(part.id)!,
    ...buildGridBuffers(part),
  }));

  const canvasSize: readonly [number, number] = [manifest.canvasWidth, manifest.canvasHeight];
  let totalFrameSamples = 0;
  let totalVertexEvaluations = 0;
  let maxSkinVsNoSkinDiff = 0;

  for (const clip of BUILTIN_MOTIONS) {
    const player = new Live2DMotionPlayer(BUILTIN_MOTIONS);
    const baseParams = createDefaultParams();
    player.play(clip.id, { loop: false });

    const steps = 6;
    const dt = clip.duration / steps;
    for (let s = 0; s <= steps; s++) {
      // Advance in <= 0.1s substeps because Live2DMotionPlayer clamps dt to 0.1s
      let rem = s === 0 ? 0.016 : dt;
      let frameParams = baseParams;
      while (rem > 1e-6) {
        const sub = Math.min(0.05, rem);
        frameParams = player.apply(sub, baseParams).params;
        rem -= sub;
      }

      const evalTree = evaluateDeformerStates(tree, frameParams);

      // Verify zero double-roll on spine bones when boneOverrides is empty
      for (const spineId of ['D_spine_pelvis', 'D_spine_waist', 'D_spine_chest']) {
        const st = evalTree.states.get(spineId)!;
        assert(st.type === 'rotation', `${spineId} is rotation`);
        assertClose(st.angleDeg, 0, 1e-12, `${clip.id} step=${s} ${spineId} zero roll`);
        assertClose(st.tx, 0, 1e-12, `${clip.id} step=${s} ${spineId} zero tx`);
        assertClose(st.ty, 0, 1e-12, `${clip.id} step=${s} ${spineId} zero ty`);
        assertClose(st.scaleX, 1, 1e-12, `${clip.id} step=${s} ${spineId} unit scaleX`);
        assertClose(st.scaleY, 1, 1e-12, `${clip.id} step=${s} ${spineId} unit scaleY`);
      }

      for (const pb of partBuffers) {
        const res = evaluateArtMesh(
          pb.mesh,
          pb.part,
          pb.basePositions,
          pb.uvs,
          pb.outPositions,
          evalTree.states,
          evalTree.nodeMap,
          frameParams,
          [0, 0],
          canvasSize
        );
        assert(Number.isFinite(res.opacity), `${clip.id} ${pb.part.id} finite opacity`);
        assert(Number.isFinite(res.drawOrder), `${clip.id} ${pb.part.id} finite drawOrder`);
        for (let i = 0; i < pb.outPositions.length; i++) {
          if (!Number.isFinite(pb.outPositions[i])) {
            throw new Error(`NaN/Inf vertex at clip=${clip.id} step=${s} part=${pb.part.id} idx=${i}`);
          }
        }
        totalVertexEvaluations += pb.vertCount;

        // Verify skinned mesh matches unskinned parentDeformerId evaluation to < 1e-4 px when boneOverrides is empty
        if (pb.mesh.skinning) {
          const unskinnedMesh: ArtMeshNode = { ...pb.mesh, skinning: undefined };
          const refOut = new Float32Array(pb.outPositions.length);
          evaluateArtMesh(
            unskinnedMesh,
            pb.part,
            pb.basePositions,
            pb.uvs,
            refOut,
            evalTree.states,
            evalTree.nodeMap,
            frameParams,
            [0, 0],
            canvasSize
          );
          for (let i = 0; i < refOut.length; i++) {
            const d = Math.abs(pb.outPositions[i] - refOut[i]);
            if (d > maxSkinVsNoSkinDiff) maxSkinVsNoSkinDiff = d;
          }
        }
      }
      totalFrameSamples++;
    }
  }

  assertClose(maxSkinVsNoSkinDiff, 0, 1e-4, 'skinned vs unskinned parity across all 10 motions');

  return `skinnedVerts=${totalSkinnedVerts}, maxWeightSumErr=${maxWeightSumErr.toExponential(2)}, motions=10, frames=${totalFrameSamples}, verts=${totalVertexEvaluations}, maxParityDiff=${maxSkinVsNoSkinDiff.toExponential(2)} px`;
});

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
