import {
  evaluateArtMesh,
  evaluateDeformerStates,
  transformPointThroughChain,
  worldDeltaToMeshLocalDelta,
} from '../src/engine/deformerEvaluator';
import type {
  DeformerTree,
  MeshParamBinding,
  RotationDeformer,
  WarpDeformer,
} from '../src/types/deformerTree';
import { createDefaultParams, type Live2DPartMeta } from '../src/types/live2d';
import {
  addParamBindingToDeformer,
  applyArtMeshBrushStrokeInPlace,
  createDeformerNode,
  deleteDeformerNode,
  ensureArtMeshSculptBinding,
  generateUniqueDeformerId,
  isDescendantDeformer,
  movePartDrawOrder,
  removeParamBindingFromDeformer,
  reorderPartRelativeToTarget,
  reparentArtMeshNode,
  reparentDeformerNode,
  resetAllDrawOrders,
  setPartDrawOrder,
  sortPartsBackToFront,
} from '../src/utils/deformerOps';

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

function makePartMeta(id: string, cols = 4, rows = 4): Live2DPartMeta {
  return {
    id,
    name: id,
    nameZh: id,
    group: 'face',
    src: `./parts/${id}.png`,
    zIndex: 10,
    pivot: [0.5, 0.5],
    bounds: { x: 100, y: 100, w: 200, h: 200 },
    meshCols: cols,
    meshRows: rows,
    visible: true,
    opacity: 1,
  };
}

function makeSampleTree(): DeformerTree {
  const rootRot: RotationDeformer = {
    id: 'rot_root',
    type: 'rotation',
    name: 'Root',
    parentId: null,
    origin: [200, 200],
    bindings: [
      {
        id: 'b_root',
        paramIds: ['ParamAngleZ'],
        keyValues: [[-30, 0, 30]],
        keyforms: [
          { tx: -10, ty: 5, angleDeg: -20, scaleX: 0.9, scaleY: 1.05, opacity: 1 },
          { tx: 0, ty: 0, angleDeg: 0, scaleX: 1, scaleY: 1, opacity: 1 },
          { tx: 14, ty: -8, angleDeg: 28, scaleX: 1.15, scaleY: 0.85, opacity: 1 },
        ],
      },
    ],
  };

  const childWarp: WarpDeformer = {
    id: 'warp_head',
    type: 'warp',
    name: 'Head Warp',
    parentId: 'rot_root',
    bounds: { x: 100, y: 100, w: 200, h: 200 },
    cols: 3,
    rows: 3,
    interp: 'cubicBezier',
    bindings: [
      {
        id: 'b_warp',
        paramIds: ['ParamAngleX'],
        keyValues: [[-30, 0, 30]],
        keyforms: [
          { dx: new Array(16).fill(0), dy: new Array(16).fill(0), opacity: 1 },
          { dx: new Array(16).fill(0), dy: new Array(16).fill(0), opacity: 1 },
          {
            dx: [0, 4, 8, 12, 2, 10, 14, 16, 4, 12, 18, 20, 1, 6, 10, 14],
            dy: [0, -3, -5, -2, 3, 6, 2, -4, 5, 9, 4, -3, 2, 4, 1, -1],
            opacity: 1,
          },
        ],
      },
    ],
  };

  const grandChildRot: RotationDeformer = {
    id: 'rot_ear',
    type: 'rotation',
    name: 'Ear',
    parentId: 'warp_head',
    origin: [150, 140],
    bindings: [],
  };

  return {
    version: '2.0',
    deformers: [rootRot, childWarp, grandChildRot],
    artMeshes: [
      {
        partId: 'face_base',
        parentDeformerId: 'warp_head',
        baseDrawOrder: 10,
        bindings: [],
      },
      {
        partId: 'ear_L',
        parentDeformerId: 'rot_ear',
        baseDrawOrder: 20,
        bindings: [],
      },
      {
        partId: 'bg_prop',
        parentDeformerId: null,
        baseDrawOrder: 1,
        bindings: [],
      },
    ],
  };
}

// 1. createDeformerNode & generateUniqueDeformerId
runTest('createDeformerNode creates unique rotation & warp nodes immutably', () => {
  const base = makeSampleTree();
  const id1 = generateUniqueDeformerId(base, 'rot_custom');
  assert(id1 === 'rot_custom_1', `expected rot_custom_1, got ${id1}`);

  const r1 = createDeformerNode(base, {
    type: 'rotation',
    parentId: 'rot_root',
    nameZh: '头饰旋转',
    origin: [320, 180],
    paramId: 'ParamAngleX',
  });
  assert(base.deformers.length === 3, 'original tree must not be mutated');
  assert(r1.tree.deformers.length === 4, 'new tree should have 4 deformers');
  const createdRot = r1.tree.deformers.find((d) => d.id === r1.createdId);
  assert(createdRot?.type === 'rotation', 'created node must be rotation');
  assert(createdRot.parentId === 'rot_root', 'parentId preserved');
  assert(createdRot.bindings.length === 1, '1D binding created');
  assert(
    JSON.stringify(createdRot.bindings[0].keyValues) === JSON.stringify([[-30, 0, 30]]),
    '1D default ticks from PARAM_DEFINITIONS'
  );
  assert(createdRot.bindings[0].keyforms.length === 3, '3 identity keyforms');

  // Create warp without paramId (0D editable identity keyform)
  const r2 = createDeformerNode(r1.tree, {
    type: 'warp',
    parentId: r1.createdId,
    bounds: { x: 10, y: 20, w: 120, h: 80 },
    cols: 2,
    rows: 3,
  });
  const createdWarp = r2.tree.deformers.find((d) => d.id === r2.createdId);
  assert(createdWarp?.type === 'warp', 'created node must be warp');
  assert(createdWarp.interp === 'bilinear', 'non-3x3 defaults to bilinear');
  assert(createdWarp.bindings.length === 1, '0D default binding created');
  assert(createdWarp.bindings[0].paramIds.length === 0, '0D paramIds empty');
  assert(createdWarp.bindings[0].keyforms.length === 1, 'single identity keyform');
  assert(createdWarp.bindings[0].keyforms[0].dx.length === 12, '(2+1)*(3+1)=12 control points');

  // Create another rotation to verify unique ID increment
  const r3 = createDeformerNode(r2.tree, {
    type: 'rotation',
    parentId: null,
  });
  assert(r3.createdId !== r1.createdId, 'IDs must be unique');
  return `created ${r1.createdId}, ${r2.createdId}, ${r3.createdId}`;
});

// 2. deleteDeformerNode promotes children & ArtMeshes with zero orphans
runTest('deleteDeformerNode reparents child deformers & ArtMeshes cleanly (zero orphans)', () => {
  const base = makeSampleTree();
  // Delete middle node 'warp_head' whose parent is 'rot_root'
  const afterMidDelete = deleteDeformerNode(base, 'warp_head');
  assert(base.deformers.length === 3, 'original tree untouched');
  assert(afterMidDelete.deformers.length === 2, 'warp_head removed');
  assert(!afterMidDelete.deformers.some((d) => d.id === 'warp_head'), 'warp_head gone');

  const earRot = afterMidDelete.deformers.find((d) => d.id === 'rot_ear');
  assert(earRot?.parentId === 'rot_root', 'child deformer promoted to grandparent rot_root');

  const faceMesh = afterMidDelete.artMeshes.find((m) => m.partId === 'face_base');
  assert(faceMesh?.parentDeformerId === 'rot_root', 'child ArtMesh promoted to rot_root');

  // Now delete root 'rot_root' -> everything under it promotes to null
  const afterRootDelete = deleteDeformerNode(afterMidDelete, 'rot_root');
  assert(afterRootDelete.deformers.length === 1, 'only rot_ear remains');
  assert(afterRootDelete.deformers[0].parentId === null, 'rot_ear promoted to root null');
  const faceMesh2 = afterRootDelete.artMeshes.find((m) => m.partId === 'face_base');
  assert(faceMesh2?.parentDeformerId === null, 'face_base promoted to root null');

  // Verify zero dangling parent references
  const idSet = new Set(afterRootDelete.deformers.map((d) => d.id));
  for (const d of afterRootDelete.deformers) {
    assert(d.parentId === null || idSet.has(d.parentId), `orphan deformer ${d.id}`);
  }
  for (const m of afterRootDelete.artMeshes) {
    assert(m.parentDeformerId === null || idSet.has(m.parentDeformerId), `orphan mesh ${m.partId}`);
  }
});

// 3. reparentDeformerNode & cycle rejection + reparentArtMeshNode
runTest('reparentDeformerNode rejects cycles/self/same and reparentArtMeshNode validates', () => {
  const base = makeSampleTree();

  assert(isDescendantDeformer(base, 'warp_head', 'rot_root') === true, 'direct child is descendant');
  assert(isDescendantDeformer(base, 'rot_ear', 'rot_root') === true, 'grandchild is descendant');
  assert(isDescendantDeformer(base, 'rot_root', 'rot_ear') === false, 'ancestor is not descendant');
  assert(isDescendantDeformer(base, 'rot_root', 'rot_root') === false, 'self is not strict descendant');
  assert(isDescendantDeformer(base, null, 'rot_root') === false, 'null is not descendant');

  // Invalid reparents
  assert(reparentDeformerNode(base, 'rot_root', 'rot_ear') === null, 'rejects 2-level cycle');
  assert(reparentDeformerNode(base, 'rot_root', 'warp_head') === null, 'rejects 1-level cycle');
  assert(reparentDeformerNode(base, 'warp_head', 'warp_head') === null, 'rejects self-parent');
  assert(reparentDeformerNode(base, 'warp_head', 'rot_root') === null, 'rejects same parent');
  assert(reparentDeformerNode(base, 'warp_head', 'does_not_exist') === null, 'rejects missing parent');

  // Valid reparent: promote rot_ear directly under rot_root, then to root null
  const moved1 = reparentDeformerNode(base, 'rot_ear', 'rot_root');
  assert(moved1 !== null, 'valid reparent succeeds');
  assert(moved1!.deformers.find((d) => d.id === 'rot_ear')?.parentId === 'rot_root', 'parent updated');
  const moved2 = reparentDeformerNode(moved1!, 'rot_ear', null);
  assert(moved2 !== null, 'reparent to null succeeds');
  assert(moved2!.deformers.find((d) => d.id === 'rot_ear')?.parentId === null, 'parent is null');

  // reparentArtMeshNode
  assert(reparentArtMeshNode(base, 'face_base', 'missing_def') === null, 'rejects missing deformer');
  assert(reparentArtMeshNode(base, 'missing_part', 'rot_root') === null, 'rejects missing part');
  const meshMoved = reparentArtMeshNode(base, 'face_base', 'rot_root');
  assert(meshMoved !== null, 'reparent ArtMesh to rot_root succeeds');
  assert(
    meshMoved!.artMeshes.find((m) => m.partId === 'face_base')?.parentDeformerId === 'rot_root',
    'ArtMesh parent updated'
  );
  const meshRoot = reparentArtMeshNode(meshMoved!, 'face_base', null);
  assert(meshRoot !== null, 'reparent ArtMesh to null succeeds');
  assert(
    meshRoot!.artMeshes.find((m) => m.partId === 'face_base')?.parentDeformerId === null,
    'ArtMesh parent is null'
  );
});

// 4. addParamBindingToDeformer & removeParamBindingFromDeformer
runTest('addParamBindingToDeformer builds 1D & 2D Cartesian identity tables and removes cleanly', () => {
  const base = makeSampleTree();
  // 2D 3x3 binding on warp_head
  const res2D = addParamBindingToDeformer(base, 'warp_head', ['ParamAngleX', 'ParamAngleY']);
  assert(res2D.bindingIndex === 1, `expected bindingIndex 1, got ${res2D.bindingIndex}`);
  const warpNode = res2D.tree.deformers.find((d) => d.id === 'warp_head') as WarpDeformer;
  assert(warpNode.bindings.length === 2, 'binding appended');
  const b2D = warpNode.bindings[1];
  assert(b2D.keyValues.length === 2, '2 axes');
  assert(b2D.keyValues[0].length === 3 && b2D.keyValues[1].length === 3, '3x3 ticks');
  assert(b2D.keyforms.length === 9, '3x3 = 9 identity keyforms');
  assert(b2D.keyforms[4].dx.length === 16 && b2D.keyforms[4].dy.length === 16, '16 CPs per keyform');

  // 1D binding where min === defaultValue (ParamMouthOpenY: [0, 1])
  const res1D = addParamBindingToDeformer(res2D.tree, 'rot_ear', ['ParamMouthOpenY']);
  const earNode = res1D.tree.deformers.find((d) => d.id === 'rot_ear') as RotationDeformer;
  assert(
    JSON.stringify(earNode.bindings[0].keyValues) === JSON.stringify([[0, 1]]),
    'deduplicates min===defaultValue ticks'
  );
  assert(earNode.bindings[0].keyforms.length === 2, '2 keyforms for [0, 1]');

  const removed = removeParamBindingFromDeformer(res1D.tree, 'warp_head', 1);
  const warpAfter = removed.deformers.find((d) => d.id === 'warp_head') as WarpDeformer;
  assert(warpAfter.bindings.length === 1, 'binding removed cleanly');
});

// 5. ensureArtMeshSculptBinding
runTest('ensureArtMeshSculptBinding creates and reuses full-mesh vertex sculpt bindings', () => {
  const base = makeSampleTree();
  const meta = makePartMeta('face_base', 5, 4); // (5+1)*(4+1) = 30 verts

  // Add a coarse-grid binding with the same paramIds first to ensure it is NOT confused with a sculpt binding
  base.artMeshes[0].bindings.push({
    id: 'coarse_x',
    paramIds: ['ParamAngleX'],
    keyValues: [[-30, 0, 30]],
    gridCols: 3,
    gridRows: 3,
    keyforms: [
      { dx: new Array(16).fill(0), dy: new Array(16).fill(0) },
      { dx: new Array(16).fill(0), dy: new Array(16).fill(0) },
      { dx: new Array(16).fill(0), dy: new Array(16).fill(0) },
    ],
  });

  const first = ensureArtMeshSculptBinding(base, meta, ['ParamAngleX']);
  assert(first.bindingIndex === 1, 'appended new sculpt binding after coarse binding');
  const b = first.tree.artMeshes[0].bindings[first.bindingIndex];
  assert(b.gridCols === undefined && b.gridRows === undefined, 'sculpt binding has no coarse grid');
  assert(b.keyforms.length === 3, '3 ticks for ParamAngleX');
  assert(b.keyforms[0].dx?.length === 30 && b.keyforms[0].dy?.length === 30, 'full 30-vertex arrays');

  // Calling again returns the exact same bindingIndex without duplicating
  const second = ensureArtMeshSculptBinding(first.tree, meta, ['ParamAngleX']);
  assert(second.bindingIndex === 1, 'reuses existing sculpt binding');
  assert(second.tree.artMeshes[0].bindings.length === 2, 'no duplicate binding created');
});

// 6. worldDeltaToMeshLocalDelta inverse round-trip (< 1e-4 px)
runTest('worldDeltaToMeshLocalDelta exact inverse round-trip through rotation + cubicBezier warp (< 1e-4 px)', () => {
  const tree = makeSampleTree();
  const params = {
    ...createDefaultParams(),
    ParamAngleZ: 30,
    ParamAngleX: 30,
  };
  const evalTree = evaluateDeformerStates(tree, params);

  // Unparented mesh returns exact delta
  const [unpDx, unpDy] = worldDeltaToMeshLocalDelta('bg_prop', 120, 140, 12.5, -7.25, tree, evalTree);
  assertClose(unpDx, 12.5, 1e-12, 'unparented dx');
  assertClose(unpDy, -7.25, 1e-12, 'unparented dy');

  // Parented to warp_head -> rot_root (nonlinear cubicBezier warp + rotation + non-uniform scale!)
  const localBaseX = 185;
  const localBaseY = 210;
  const desiredWorldDx = 16.4;
  const desiredWorldDy = -11.8;

  const [localDx, localDy] = worldDeltaToMeshLocalDelta(
    'face_base',
    localBaseX,
    localBaseY,
    desiredWorldDx,
    desiredWorldDy,
    tree,
    evalTree
  );

  const chain = ['warp_head', 'rot_root'];
  const before = transformPointThroughChain(localBaseX, localBaseY, chain, evalTree.states, evalTree.nodeMap);
  const after = transformPointThroughChain(
    localBaseX + localDx,
    localBaseY + localDy,
    chain,
    evalTree.states,
    evalTree.nodeMap
  );

  const errX = Math.abs(after.x - before.x - desiredWorldDx);
  const errY = Math.abs(after.y - before.y - desiredWorldDy);
  assert(errX < 1e-4, `round-trip errX=${errX} >= 1e-4`);
  assert(errY < 1e-4, `round-trip errY=${errY} >= 1e-4`);

  // Also verify full evaluateArtMesh pipeline round-trip with the computed localDx/localDy
  const meta = makePartMeta('face_base', 2, 2);
  const vertCount = 9;
  const basePos = new Float32Array(vertCount * 2);
  const uvs = new Float32Array(vertCount * 2);
  for (let r = 0; r <= 2; r++) {
    for (let c = 0; c <= 2; c++) {
      const v = r * 3 + c;
      basePos[v * 2] = 100 + c * 100;
      basePos[v * 2 + 1] = 100 + r * 100;
      uvs[v * 2] = c / 2;
      uvs[v * 2 + 1] = r / 2;
    }
  }
  const outBefore = new Float32Array(vertCount * 2);
  const outAfter = new Float32Array(vertCount * 2);
  const meshBefore = tree.artMeshes[0];
  evaluateArtMesh(meshBefore, meta, basePos, uvs, outBefore, evalTree.states, evalTree.nodeMap, params);

  // Center vertex v=4 is at (200, 200)
  const [centerLocalDx, centerLocalDy] = worldDeltaToMeshLocalDelta(
    'face_base',
    basePos[8],
    basePos[9],
    9.5,
    -6.25,
    tree,
    evalTree
  );
  const sculptedTree = ensureArtMeshSculptBinding(tree, meta, ['ParamAngleX']);
  const sculptBinding = sculptedTree.tree.artMeshes[0].bindings[sculptedTree.bindingIndex];
  sculptBinding.keyforms[2].dx![4] = centerLocalDx; // ParamAngleX = +30 is index 2
  sculptBinding.keyforms[2].dy![4] = centerLocalDy;
  evaluateArtMesh(
    sculptedTree.tree.artMeshes[0],
    meta,
    basePos,
    uvs,
    outAfter,
    evalTree.states,
    evalTree.nodeMap,
    params
  );

  // Float32Array precision is ~1e-5 at coordinates ~200
  assertClose(outAfter[8] - outBefore[8], 9.5, 1e-4, 'evaluateArtMesh center vertex world dx');
  assertClose(outAfter[9] - outBefore[9], -6.25, 1e-4, 'evaluateArtMesh center vertex world dy');

  return `chain err=(${errX.toExponential(2)}, ${errY.toExponential(2)}) px`;
});

// 7. applyArtMeshBrushStrokeInPlace (push, smooth, erase)
runTest('applyArtMeshBrushStrokeInPlace push, smooth, and erase math', () => {
  const cols = 4;
  const rows = 4;
  const stride = cols + 1;
  const vertCount = stride * (rows + 1);
  const liveVerts = new Float32Array(vertCount * 2);
  for (let r = 0; r <= rows; r++) {
    for (let c = 0; c <= cols; c++) {
      const v = r * stride + c;
      liveVerts[v * 2] = c * 50; // 0, 50, 100, 150, 200
      liveVerts[v * 2 + 1] = r * 50;
    }
  }

  const binding: MeshParamBinding = {
    id: 'sculpt_test',
    paramIds: [],
    keyValues: [],
    keyforms: [{ dx: new Array(vertCount).fill(0), dy: new Array(vertCount).fill(0) }],
  };

  const identityLocal = (_wx: number, _wy: number, wdx: number, wdy: number): [number, number] => [wdx, wdy];

  // Center vertex is (r=2, c=2) -> v=12 at (100, 100)
  // Radius = 80: center dist=0 -> falloff=1; orthogonal neighbors dist=50 -> (1 - (50/80)^2)^2 = (1 - 0.390625)^2 = 0.371337890625
  // Corner (0,0) dist=141.42 > 80 -> untouched
  const pushed = applyArtMeshBrushStrokeInPlace(
    binding,
    0,
    liveVerts,
    cols,
    rows,
    100,
    100,
    80,
    20,
    -10,
    0.5,
    'push',
    identityLocal
  );
  assert(pushed === true, 'push must report changed=true');
  assertClose(binding.keyforms[0].dx![12], 10, 1e-9, 'push center dx = 20 * 1 * 0.5');
  assertClose(binding.keyforms[0].dy![12], -5, 1e-9, 'push center dy = -10 * 1 * 0.5');
  const expectedNeighborW = Math.pow(1 - (50 / 80) ** 2, 2) * 0.5;
  assertClose(binding.keyforms[0].dx![11], 20 * expectedNeighborW, 1e-9, 'push left neighbor falloff');
  assertClose(binding.keyforms[0].dx![0], 0, 1e-12, 'outside radius vertex untouched');

  // Smooth mode: put a sharp spike at center v=12, neighbors at 0
  binding.keyforms[0].dx!.fill(0);
  binding.keyforms[0].dy!.fill(0);
  binding.keyforms[0].dx![12] = 40;
  binding.keyforms[0].dy![12] = -20;

  const smoothed = applyArtMeshBrushStrokeInPlace(
    binding,
    0,
    liveVerts,
    cols,
    rows,
    100,
    100,
    80,
    0,
    0,
    1.0,
    'smooth',
    identityLocal
  );
  assert(smoothed === true, 'smooth must report changed=true');
  // Center had avg=0, blend = 1.0 * 0.35 = 0.35 -> 40 * (1 - 0.35) = 26, -20 * 0.65 = -13
  assertClose(binding.keyforms[0].dx![12], 26, 1e-9, 'smooth center dx decays toward neighbor avg');
  assertClose(binding.keyforms[0].dy![12], -13, 1e-9, 'smooth center dy decays toward neighbor avg');
  // All 4 orthogonal neighbors (7, 11, 13, 17) must receive identical symmetric smoothing (Jacobi)
  const expectedNeighborSmooth = 10 * Math.pow(1 - (50 / 80) ** 2, 2) * 0.35;
  for (const nv of [7, 11, 13, 17]) {
    assertClose(binding.keyforms[0].dx![nv], expectedNeighborSmooth, 1e-9, `symmetric smooth neighbor ${nv}`);
  }

  // Erase mode: center v=12 has (26, -13), strength=1.0 -> keep = 1 - 0.45 = 0.55
  const erased = applyArtMeshBrushStrokeInPlace(
    binding,
    0,
    liveVerts,
    cols,
    rows,
    100,
    100,
    40,
    0,
    0,
    1.0,
    'erase',
    identityLocal
  );
  assert(erased === true, 'erase must report changed=true');
  assertClose(binding.keyforms[0].dx![12], 26 * 0.55, 1e-9, 'erase center dx decays by 1 - w*0.45');
  assertClose(binding.keyforms[0].dy![12], -13 * 0.55, 1e-9, 'erase center dy decays by 1 - w*0.45');
  // Neighbor v=11 at dist=50 > radius=40 must stay untouched
  assertClose(binding.keyforms[0].dx![11], expectedNeighborSmooth, 1e-9, 'erase outside radius untouched');
});

// 8. Layer DrawOrder operations (move up/down, drag reorder, set exact z, reset)
runTest('movePartDrawOrder, reorderPartRelativeToTarget, setPartDrawOrder, and resetAllDrawOrders', () => {
  const base = makeSampleTree(); // bg_prop=1, face_base=10, ear_L=20
  const parts = [
    { ...makePartMeta('bg_prop', 4, 4), zIndex: 1 },
    { ...makePartMeta('face_base', 4, 4), zIndex: 10 },
    { ...makePartMeta('ear_L', 4, 4), zIndex: 20 },
  ];

  const movedUp = movePartDrawOrder(base, parts, 'bg_prop', 'up')!;
  assert(movedUp !== null, 'bg_prop moves up');
  const orderAfterUp = sortPartsBackToFront(movedUp, parts).map((p) => p.id);
  assert(JSON.stringify(orderAfterUp) === JSON.stringify(['face_base', 'bg_prop', 'ear_L']), `unexpected order ${orderAfterUp}`);

  const draggedTop = reorderPartRelativeToTarget(movedUp, parts, 'face_base', 'ear_L', 'above')!;
  const orderAfterDrag = sortPartsBackToFront(draggedTop, parts).map((p) => p.id);
  assert(JSON.stringify(orderAfterDrag) === JSON.stringify(['bg_prop', 'ear_L', 'face_base']), `unexpected drag order ${orderAfterDrag}`);

  const exactSet = setPartDrawOrder(draggedTop, parts, 'bg_prop', 50)!;
  assert(exactSet.artMeshes.find((m) => m.partId === 'bg_prop')!.baseDrawOrder === 50, 'exact drawOrder applied');

  const restored = resetAllDrawOrders(exactSet, base, parts)!;
  assert(restored.artMeshes.find((m) => m.partId === 'bg_prop')!.baseDrawOrder === 1, 'restored bg_prop order');
  assert(restored.artMeshes.find((m) => m.partId === 'face_base')!.baseDrawOrder === 10, 'restored face_base order');
  assert(restored.artMeshes.find((m) => m.partId === 'ear_L')!.baseDrawOrder === 20, 'restored ear_L order');
});

let failed = 0;
for (const r of results) {
  const icon = r.passed ? 'PASS' : 'FAIL';
  console.log(`[${icon}] ${r.name} — ${r.detail}`);
  if (!r.passed) failed++;
}

console.log(`\nSummary: ${results.length - failed}/${results.length} tests passed.`);
if (failed > 0) {
  process.exit(1);
}
