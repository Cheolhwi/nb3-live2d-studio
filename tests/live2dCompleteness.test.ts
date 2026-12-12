import { applyGlueBindings } from '../src/engine/deformerEvaluator';
import type {
  DeformerTree,
  GlueBinding,
  MeshKeyform,
  RotationDeformer,
  RotationKeyform,
  WarpDeformer,
  WarpKeyform,
} from '../src/types/deformerTree';
import type { Live2DPartMeta } from '../src/types/live2d';
import {
  addOrReplaceGlueBinding,
  autoBuildGlueBinding,
  removeGlueBinding,
  resetAllArtMeshColorTints,
  setArtMeshColorTint,
  setGlueIntensity,
  synthesize4CornersOnDeformerBinding,
  synthesize4CornersOnMeshBinding,
  toggleGlueBinding,
} from '../src/utils/deformerOps';
import { get2DBindingMeta, getParamKeyformMarkers } from '../src/utils/keyformHelpers';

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

function makePartMeta(
  id: string,
  bounds: { x: number; y: number; w: number; h: number },
  cols = 2,
  rows = 2
): Live2DPartMeta {
  return {
    id,
    name: id,
    nameZh: id,
    group: 'head',
    src: `./parts/${id}.png`,
    zIndex: 10,
    pivot: [0.5, 0.5],
    bounds,
    meshCols: cols,
    meshRows: rows,
    visible: true,
    opacity: 1,
  };
}

function makeWarpKf(fillX: number, fillY: number, opacity = 1, count = 4): WarpKeyform {
  return {
    dx: new Array<number>(count).fill(fillX),
    dy: new Array<number>(count).fill(fillY),
    opacity,
  };
}

// 1. 4-corner synthesis on WarpDeformer & RotationDeformer + immutability + get2DBindingMeta
runTest('synthesize4CornersOnDeformerBinding (Warp & Rotation) exact diagonals and immutability', () => {
  // 3x3 grid on ParamAngleX [-30, 0, 30] x ParamAngleY [-30, 0, 30]
  // Flat indices: ix * 3 + iy
  // Neutral C = (1,1) = 4
  // Cardinals: X- = (0,1) = 1, X+ = (2,1) = 7, Y- = (1,0) = 3, Y+ = (1,2) = 5
  // Corners: (0,0)=0, (0,2)=2, (2,0)=6, (2,2)=8
  const warpKfs: WarpKeyform[] = new Array(9).fill(null).map(() => makeWarpKf(999, -999, 0.1, 4));
  // Neutral with non-zero baseline to test X + Y - C and X * Y / C
  warpKfs[4] = { dx: [2, -1, 0, 3], dy: [1, 2, -2, 0], opacity: 0.8 };
  warpKfs[1] = { dx: [-8, -5, -4, -1], dy: [3, 4, 0, 2], opacity: 0.6 }; // X-
  warpKfs[7] = { dx: [12, 7, 6, 9], dy: [-1, 0, -4, -2], opacity: 0.9 }; // X+
  warpKfs[3] = { dx: [4, 1, 2, 5], dy: [-9, -6, -10, -8], opacity: 0.7 }; // Y-
  warpKfs[5] = { dx: [0, -3, -2, 1], dy: [11, 12, 8, 10], opacity: 0.5 }; // Y+

  const warpNode: WarpDeformer = {
    id: 'warp_head',
    type: 'warp',
    name: 'Head Warp',
    parentId: null,
    bounds: { x: 0, y: 0, w: 100, h: 100 },
    cols: 1,
    rows: 1,
    interp: 'bilinear',
    bindings: [
      {
        id: 'b_warp_2d',
        paramIds: ['ParamAngleX', 'ParamAngleY'],
        keyValues: [
          [-30, 0, 30],
          [-30, 0, 30],
        ],
        keyforms: warpKfs,
      },
    ],
  };

  const rotKfs: RotationKeyform[] = new Array(9).fill(null).map(() => ({
    tx: 999,
    ty: -999,
    angleDeg: 999,
    scaleX: 9,
    scaleY: 9,
    opacity: 0.1,
  }));
  rotKfs[4] = { tx: 2, ty: -4, angleDeg: 5, scaleX: 0.8, scaleY: 1.25, opacity: 0.8 }; // C
  rotKfs[1] = { tx: -10, ty: -2, angleDeg: -15, scaleX: 0.96, scaleY: 1.0, opacity: 0.6 }; // X-
  rotKfs[7] = { tx: 14, ty: -6, angleDeg: 25, scaleX: 1.12, scaleY: 1.5, opacity: 1.0 }; // X+
  rotKfs[3] = { tx: 0, ty: -14, angleDeg: 1, scaleX: 0.72, scaleY: 1.1, opacity: 0.8 }; // Y-
  rotKfs[5] = { tx: 4, ty: 8, angleDeg: 9, scaleX: 0.88, scaleY: 1.375, opacity: 0.5 }; // Y+

  const rotNode: RotationDeformer = {
    id: 'rot_head',
    type: 'rotation',
    name: 'Head Rot',
    parentId: null,
    origin: [50, 50],
    bindings: [
      {
        id: 'b_rot_2d',
        paramIds: ['ParamAngleX', 'ParamAngleY'],
        keyValues: [
          [-30, 0, 30],
          [-30, 0, 30],
        ],
        keyforms: rotKfs,
      },
    ],
  };

  const tree: DeformerTree = {
    version: '2.0',
    deformers: [warpNode, rotNode],
    artMeshes: [],
  };
  const beforeSnapshot = JSON.stringify(tree);

  // Verify get2DBindingMeta
  const meta = get2DBindingMeta(warpNode.bindings[0]);
  assert(meta !== null, 'get2DBindingMeta returns non-null for 2D binding');
  assert(meta!.paramX === 'ParamAngleX' && meta!.paramY === 'ParamAngleY', 'meta param ids match');
  assert(meta!.keysX.length === 3 && meta!.keysY.length === 3, 'meta key lengths match');
  assert(
    get2DBindingMeta({ paramIds: ['ParamAngleX'], keyValues: [[-30, 0, 30]] }) === null,
    'get2DBindingMeta returns null for 1D binding'
  );
  assert(
    get2DBindingMeta({
      paramIds: ['ParamAngleX', 'ParamAngleY'],
      keyValues: [[0], [-30, 0, 30]],
    }) === null,
    'get2DBindingMeta returns null when axis has <2 ticks'
  );

  // Warp synthesis
  const warpRes = synthesize4CornersOnDeformerBinding(tree, 'warp_head', 0);
  assert(warpRes.updatedCorners === 4, `expected 4 updated warp corners, got ${warpRes.updatedCorners}`);
  assert(JSON.stringify(tree) === beforeSnapshot, 'original tree must remain immutable after warp synthesis');

  const nextWarp = warpRes.tree.deformers[0] as WarpDeformer;
  const outWarpKfs = nextWarp.bindings[0].keyforms;

  // Neutral & cardinals preserved
  for (const idx of [4, 1, 7, 3, 5]) {
    assert(
      JSON.stringify(outWarpKfs[idx]) === JSON.stringify(warpKfs[idx]),
      `warp neutral/cardinal keyform ${idx} must be preserved`
    );
  }

  // Exact diagonal corners: (0,0)=0 uses X-=1, Y-=3, C=4; (2,2)=8 uses X+=7, Y+=5, C=4
  const checkWarpCorner = (cornerIdx: number, xIdx: number, yIdx: number) => {
    const corner = outWarpKfs[cornerIdx];
    const kfX = warpKfs[xIdx];
    const kfY = warpKfs[yIdx];
    const kfC = warpKfs[4];
    for (let k = 0; k < 4; k++) {
      assertClose(corner.dx[k], kfX.dx[k] + kfY.dx[k] - kfC.dx[k], 1e-6, `warp[${cornerIdx}].dx[${k}]`);
      assertClose(corner.dy[k], kfX.dy[k] + kfY.dy[k] - kfC.dy[k], 1e-6, `warp[${cornerIdx}].dy[${k}]`);
    }
    const expOp = Math.min(1, Math.max(0, (kfX.opacity! * kfY.opacity!) / kfC.opacity!));
    assertClose(corner.opacity!, expOp, 1e-6, `warp[${cornerIdx}].opacity`);
  };
  checkWarpCorner(0, 1, 3);
  checkWarpCorner(2, 1, 5);
  checkWarpCorner(6, 7, 3);
  checkWarpCorner(8, 7, 5);

  // Rotation synthesis
  const rotRes = synthesize4CornersOnDeformerBinding(tree, 'rot_head', 0);
  assert(rotRes.updatedCorners === 4, `expected 4 updated rot corners, got ${rotRes.updatedCorners}`);
  assert(JSON.stringify(tree) === beforeSnapshot, 'original tree must remain immutable after rot synthesis');

  const nextRot = rotRes.tree.deformers[1] as RotationDeformer;
  const outRotKfs = nextRot.bindings[0].keyforms;

  for (const idx of [4, 1, 7, 3, 5]) {
    assert(
      JSON.stringify(outRotKfs[idx]) === JSON.stringify(rotKfs[idx]),
      `rotation neutral/cardinal keyform ${idx} must be preserved`
    );
  }

  const checkRotCorner = (cornerIdx: number, xIdx: number, yIdx: number) => {
    const corner = outRotKfs[cornerIdx];
    const kfX = rotKfs[xIdx];
    const kfY = rotKfs[yIdx];
    const kfC = rotKfs[4];
    assertClose(corner.tx, kfX.tx + kfY.tx - kfC.tx, 1e-6, `rot[${cornerIdx}].tx`);
    assertClose(corner.ty, kfX.ty + kfY.ty - kfC.ty, 1e-6, `rot[${cornerIdx}].ty`);
    assertClose(corner.angleDeg, kfX.angleDeg + kfY.angleDeg - kfC.angleDeg, 1e-6, `rot[${cornerIdx}].angleDeg`);
    assertClose(corner.scaleX, (kfX.scaleX * kfY.scaleX) / kfC.scaleX, 1e-6, `rot[${cornerIdx}].scaleX`);
    assertClose(corner.scaleY, (kfX.scaleY * kfY.scaleY) / kfC.scaleY, 1e-6, `rot[${cornerIdx}].scaleY`);
    const expOp = Math.min(1, Math.max(0, (kfX.opacity! * kfY.opacity!) / kfC.opacity!));
    assertClose(corner.opacity!, expOp, 1e-6, `rot[${cornerIdx}].opacity`);
  };
  checkRotCorner(0, 1, 3);
  checkRotCorner(2, 1, 5);
  checkRotCorner(6, 7, 3);
  checkRotCorner(8, 7, 5);

  return 'Warp & Rotation 4-corner synthesis exact (<1e-6) and immutable';
});

// 2. 4-corner synthesis on ArtMesh binding
runTest('synthesize4CornersOnMeshBinding exact diagonals, preserves cardinals, and keeps immutability', () => {
  const kfs: MeshKeyform[] = new Array(9).fill(null).map(() => ({
    dx: [99, 99],
    dy: [-99, -99],
    tx: 99,
    ty: 99,
    angleDeg: 99,
    drawOrderOffset: 99,
    scaleX: 5,
    scaleY: 5,
    opacity: 0.1,
  }));

  kfs[4] = {
    dx: [1, -1],
    dy: [0.5, 1.5],
    tx: 1,
    ty: 2,
    angleDeg: 3,
    drawOrderOffset: 1,
    scaleX: 1.0,
    scaleY: 0.8,
    opacity: 1.0,
  };
  kfs[1] = {
    dx: [-3, -5],
    dy: [1.5, 2.5],
    tx: -7,
    ty: 4,
    angleDeg: -10,
    drawOrderOffset: -2,
    scaleX: 0.9,
    scaleY: 0.88,
    opacity: 0.8,
  };
  kfs[7] = {
    dx: [5, 3],
    dy: [-0.5, 0.5],
    tx: 9,
    ty: 0,
    angleDeg: 16,
    drawOrderOffset: 4,
    scaleX: 1.15,
    scaleY: 0.72,
    opacity: 0.9,
  };
  kfs[3] = {
    dx: [2, 0],
    dy: [-5.5, -4.5],
    tx: 3,
    ty: -8,
    angleDeg: -2,
    drawOrderOffset: 0,
    scaleX: 1.05,
    scaleY: 0.64,
    opacity: 0.7,
  };
  kfs[5] = {
    dx: [0, -2],
    dy: [6.5, 7.5],
    tx: -1,
    ty: 12,
    angleDeg: 8,
    drawOrderOffset: 3,
    scaleX: 0.95,
    scaleY: 0.96,
    opacity: 0.6,
  };

  const tree: DeformerTree = {
    version: '2.0',
    deformers: [],
    artMeshes: [
      {
        partId: 'mouth_part',
        parentDeformerId: null,
        baseDrawOrder: 15,
        bindings: [
          {
            id: 'b_mouth_2d',
            paramIds: ['ParamMouthForm', 'ParamMouthOpenY'],
            keyValues: [
              [-1, 0, 1],
              [0, 0.5, 1],
            ],
            keyforms: kfs,
          },
        ],
      },
    ],
  };

  const before = JSON.stringify(tree);
  // Note: ParamMouthOpenY has 0 at index 0! Neutral on axis 0 is index 1 (val 0), on axis 1 is index 0 (val 0).
  // Wait: let's also verify non-zero-middle axis behavior vs exact-zero axis!
  // Here axis 0 = [-1, 0, 1] -> centerX = 1 (val 0), axis 1 = [0, 0.5, 1] -> centerY = 0 (val 0).
  // Let's use [-1, 0, 1] x [-1, 0, 1] here so center is (1,1)=4, and test non-zero axis fallback separately.
  tree.artMeshes[0].bindings[0].keyValues = [
    [-1, 0, 1],
    [-1, 0, 1],
  ];
  const beforeSynced = JSON.stringify(tree);

  const res = synthesize4CornersOnMeshBinding(tree, 'mouth_part', 0);
  assert(res.updatedCorners === 4, `expected 4 updated mesh corners, got ${res.updatedCorners}`);
  assert(JSON.stringify(tree) === beforeSynced, 'original tree untouched after mesh synthesis');
  void before;

  const outKfs = res.tree.artMeshes[0].bindings[0].keyforms;
  for (const idx of [4, 1, 7, 3, 5]) {
    assert(JSON.stringify(outKfs[idx]) === JSON.stringify(kfs[idx]), `mesh neutral/cardinal ${idx} preserved`);
  }

  for (const [cIdx, xIdx, yIdx] of [
    [0, 1, 3],
    [2, 1, 5],
    [6, 7, 3],
    [8, 7, 5],
  ]) {
    const corner = outKfs[cIdx];
    const kfX = kfs[xIdx];
    const kfY = kfs[yIdx];
    const kfC = kfs[4];
    for (let k = 0; k < 2; k++) {
      assertClose(corner.dx![k], kfX.dx![k] + kfY.dx![k] - kfC.dx![k], 1e-6, `mesh[${cIdx}].dx[${k}]`);
      assertClose(corner.dy![k], kfX.dy![k] + kfY.dy![k] - kfC.dy![k], 1e-6, `mesh[${cIdx}].dy[${k}]`);
    }
    assertClose(corner.tx!, kfX.tx! + kfY.tx! - kfC.tx!, 1e-6, `mesh[${cIdx}].tx`);
    assertClose(corner.ty!, kfX.ty! + kfY.ty! - kfC.ty!, 1e-6, `mesh[${cIdx}].ty`);
    assertClose(corner.angleDeg!, kfX.angleDeg! + kfY.angleDeg! - kfC.angleDeg!, 1e-6, `mesh[${cIdx}].angleDeg`);
    assertClose(
      corner.drawOrderOffset!,
      kfX.drawOrderOffset! + kfY.drawOrderOffset! - kfC.drawOrderOffset!,
      1e-6,
      `mesh[${cIdx}].drawOrderOffset`
    );
    assertClose(corner.scaleX!, (kfX.scaleX! * kfY.scaleX!) / kfC.scaleX!, 1e-6, `mesh[${cIdx}].scaleX`);
    assertClose(corner.scaleY!, (kfX.scaleY! * kfY.scaleY!) / kfC.scaleY!, 1e-6, `mesh[${cIdx}].scaleY`);
    assertClose(corner.opacity!, (kfX.opacity! * kfY.opacity!) / kfC.opacity!, 1e-6, `mesh[${cIdx}].opacity`);
  }

  return 'ArtMesh 4-corner synthesis exact across all additive & multiplicative fields';
});

// 3. Parameter Keyform markers (selected deformer/ArtMesh vs global fallback)
runTest('getParamKeyformMarkers returns exact sorted ticks for selected node vs global fallback', () => {
  const tree: DeformerTree = {
    version: '2.0',
    deformers: [
      {
        id: 'warp_a',
        type: 'warp',
        name: 'Warp A',
        parentId: null,
        bounds: { x: 0, y: 0, w: 100, h: 100 },
        cols: 1,
        rows: 1,
        interp: 'bilinear',
        bindings: [
          {
            id: 'ba',
            paramIds: ['ParamAngleX'],
            keyValues: [[-30, 0, 30]],
            keyforms: [makeWarpKf(0, 0), makeWarpKf(0, 0), makeWarpKf(0, 0)],
          },
        ],
      },
      {
        id: 'rot_b',
        type: 'rotation',
        name: 'Rot B',
        parentId: null,
        origin: [50, 50],
        bindings: [
          {
            id: 'bb',
            paramIds: ['ParamAngleX', 'ParamAngleY'],
            keyValues: [
              [-15, 0, 15],
              [-20, 0, 20],
            ],
            keyforms: [],
          },
        ],
      },
    ],
    artMeshes: [
      {
        partId: 'mesh_c',
        parentDeformerId: null,
        baseDrawOrder: 5,
        bindings: [
          {
            id: 'bc',
            paramIds: ['ParamAngleX'],
            keyValues: [[-30, -10, 0, 25]],
            keyforms: [],
          },
        ],
      },
    ],
  };

  assert(
    JSON.stringify(getParamKeyformMarkers(null, 'ParamAngleX')) === '[]',
    'null tree returns empty markers'
  );
  assert(
    JSON.stringify(getParamKeyformMarkers(tree, 'ParamAngleX', 'warp_a')) === JSON.stringify([-30, 0, 30]),
    'selected deformer warp_a returns its exact ticks'
  );
  assert(
    JSON.stringify(getParamKeyformMarkers(tree, 'ParamAngleX', 'rot_b')) === JSON.stringify([-15, 0, 15]),
    'selected deformer rot_b returns its exact ticks'
  );
  assert(
    JSON.stringify(getParamKeyformMarkers(tree, 'ParamAngleX', 'mesh_c')) ===
      JSON.stringify([-30, -10, 0, 25]),
    'selected ArtMesh mesh_c returns its exact ticks'
  );
  // Global fallback when selectedId is omitted
  assert(
    JSON.stringify(getParamKeyformMarkers(tree, 'ParamAngleX')) ===
      JSON.stringify([-30, -15, -10, 0, 15, 25, 30]),
    'global query deduplicates and sorts across all deformers and ArtMeshes'
  );
  // Global fallback when selectedId does not bind ParamAngleY
  assert(
    JSON.stringify(getParamKeyformMarkers(tree, 'ParamAngleY', 'warp_a')) === JSON.stringify([-20, 0, 20]),
    'selectedId without binding on ParamAngleY falls back to global ticks'
  );
  // Global fallback when selectedId does not exist
  assert(
    JSON.stringify(getParamKeyformMarkers(tree, 'ParamAngleY', 'nonexistent')) ===
      JSON.stringify([-20, 0, 20]),
    'unknown selectedId falls back to global ticks'
  );
  // Unbound param returns empty
  assert(
    JSON.stringify(getParamKeyformMarkers(tree, 'ParamBreath')) === '[]',
    'unbound param returns empty array'
  );

  return 'selected-node and global-fallback sorted ticks verified';
});

// 4. autoBuildGlueBinding + Glue CRUD helpers
runTest('autoBuildGlueBinding pairs touching boundary vertices and rejects non-overlapping meshes', () => {
  // Two 2x2 parts touching along x = 200 (y in [100, 200]):
  // partA: x in [100, 200], y in [100, 200] -> right edge vertices are c=2: indices 2, 5, 8
  // partB: x in [200, 300], y in [100, 200] -> left edge vertices are c=0: indices 0, 3, 6
  const partA = makePartMeta('neck_upper', { x: 100, y: 100, w: 100, h: 100 }, 2, 2);
  const partB = makePartMeta('neck_lower', { x: 200, y: 100, w: 100, h: 100 }, 2, 2);
  const partFar = makePartMeta('far_part', { x: 500, y: 500, w: 100, h: 100 }, 2, 2);

  const glue = autoBuildGlueBinding(partA, partB, { maxDistPx: 5, weightA: 0.4, intensity: 0.9 });
  assert(glue !== null, 'touching parts should produce a GlueBinding');
  assert(glue!.partA === 'neck_upper' && glue!.partB === 'neck_lower', 'part IDs match');
  assert(glue!.pairs.length === 3, `expected exactly 3 coincident edge pairs, got ${glue!.pairs.length}`);
  assertClose(glue!.intensity, 0.9, 1e-6, 'glue intensity');

  const pairKeys = glue!.pairs.map((p) => `${p.vertexA}:${p.vertexB}`).sort();
  assert(
    JSON.stringify(pairKeys) === JSON.stringify(['2:0', '5:3', '8:6']),
    `expected coincident edge pairs 2:0, 5:3, 8:6, got ${pairKeys.join(', ')}`
  );
  for (const p of glue!.pairs) {
    assertClose(p.weightA, 0.4, 1e-6, 'pair weightA');
  }

  // Reject non-overlapping meshes beyond maxDistPx
  const rejected = autoBuildGlueBinding(partA, partFar, { maxDistPx: 28 });
  assert(rejected === null, 'non-overlapping meshes far apart must return null');

  // Reject self-glue
  assert(autoBuildGlueBinding(partA, partA) === null, 'same part glue must return null');

  // Test CRUD ops immutability
  const baseTree: DeformerTree = { version: '2.0', deformers: [], artMeshes: [] };
  const t1 = addOrReplaceGlueBinding(baseTree, glue!);
  assert(baseTree.glues === undefined, 'addOrReplaceGlueBinding must not mutate input tree');
  assert(t1.glues?.length === 1, 'glue added');

  const t2 = toggleGlueBinding(t1, glue!.id);
  assert(t1.glues![0].enabled === true, 'toggleGlueBinding must not mutate input tree');
  assert(t2.glues![0].enabled === false, 'toggle flipped enabled to false');

  const t3 = toggleGlueBinding(t2, glue!.id, true);
  assert(t3.glues![0].enabled === true, 'explicit toggle enabled=true');

  const t4 = setGlueIntensity(t3, glue!.id, 0.35);
  assertClose(t3.glues![0].intensity, 0.9, 1e-6, 'setGlueIntensity immutable');
  assertClose(t4.glues![0].intensity, 0.35, 1e-6, 'setGlueIntensity updated');

  const t5 = addOrReplaceGlueBinding(t4, { ...glue!, intensity: 0.75 });
  assert(t5.glues!.length === 1 && Math.abs(t5.glues![0].intensity - 0.75) < 1e-6, 'replace existing glue');

  const t6 = removeGlueBinding(t5, glue!.id);
  assert(t5.glues!.length === 1, 'removeGlueBinding immutable');
  assert(t6.glues!.length === 0, 'removeGlueBinding removed glue');

  return '3/3 exact boundary vertex pairs, far-mesh rejection, and CRUD immutability verified';
});

// 5. applyGlueBindings seam closing math (15 px -> 0.00 px, 7.50 px, disabled untouched)
runTest('applyGlueBindings closes 15px seam split to 0.00px at k=1, 7.50px at k=0.5, and no-op when disabled', () => {
  const glue: GlueBinding = {
    id: 'glue_seam',
    name: 'Seam',
    partA: 'part_a',
    partB: 'part_b',
    intensity: 1,
    enabled: true,
    pairs: [
      { vertexA: 0, vertexB: 0, weightA: 0.5 },
      { vertexA: 1, vertexB: 1, weightA: 0.25 },
      // Out-of-bounds pair should be safely ignored
      { vertexA: 99, vertexB: 0, weightA: 0.5 },
    ],
  };

  const makePositions = () =>
    new Map<string, Float32Array>([
      // Vertex 0: A=(100, 200), B=(115, 200) -> 15 px horizontal split
      // Vertex 1: A=(50, 80), B=(50, 95) -> 15 px vertical split
      ['part_a', new Float32Array([100, 200, 50, 80])],
      ['part_b', new Float32Array([115, 200, 50, 95])],
    ]);

  // intensity = 1 -> 0.00 px gap
  const mapFull = makePositions();
  applyGlueBindings(mapFull, [glue], true);
  const aFull = mapFull.get('part_a')!;
  const bFull = mapFull.get('part_b')!;
  const gapFull0 = Math.hypot(bFull[0] - aFull[0], bFull[1] - aFull[1]);
  const gapFull1 = Math.hypot(bFull[2] - aFull[2], bFull[3] - aFull[3]);
  assertClose(gapFull0, 0, 1e-6, 'intensity=1 pair0 gap');
  assertClose(gapFull1, 0, 1e-6, 'intensity=1 pair1 gap');
  assertClose(aFull[0], 107.5, 1e-6, 'intensity=1 midpoint x');
  // weightA=0.25 => target y = 80*0.25 + 95*0.75 = 91.25
  assertClose(aFull[3], 91.25, 1e-6, 'intensity=1 weighted target y');
  assertClose(bFull[3], 91.25, 1e-6, 'intensity=1 weighted target y B');

  // intensity = 0.5 -> 7.50 px gap
  const mapHalf = makePositions();
  applyGlueBindings(mapHalf, [{ ...glue, intensity: 0.5 }], true);
  const aHalf = mapHalf.get('part_a')!;
  const bHalf = mapHalf.get('part_b')!;
  const gapHalf0 = Math.hypot(bHalf[0] - aHalf[0], bHalf[1] - aHalf[1]);
  const gapHalf1 = Math.hypot(bHalf[2] - aHalf[2], bHalf[3] - aHalf[3]);
  assertClose(gapHalf0, 7.5, 1e-6, 'intensity=0.5 pair0 gap');
  assertClose(gapHalf1, 7.5, 1e-6, 'intensity=0.5 pair1 gap');

  // enabled = false (global flag) -> completely untouched
  const mapDisabled = makePositions();
  applyGlueBindings(mapDisabled, [glue], false);
  assertClose(mapDisabled.get('part_a')![0], 100, 1e-6, 'disabled global A.x untouched');
  assertClose(mapDisabled.get('part_b')![0], 115, 1e-6, 'disabled global B.x untouched');

  // per-glue enabled = false -> completely untouched
  const mapGlueOff = makePositions();
  applyGlueBindings(mapGlueOff, [{ ...glue, enabled: false }], true);
  assertClose(mapGlueOff.get('part_a')![0], 100, 1e-6, 'glue.enabled=false A.x untouched');
  assertClose(mapGlueOff.get('part_b')![0], 115, 1e-6, 'glue.enabled=false B.x untouched');

  return '15px split -> 0.00px (k=1), 7.50px (k=0.5), untouched when disabled';
});

// 6. Per-part Multiply/Screen color tint mutations & immutability
runTest('setArtMeshColorTint & resetAllArtMeshColorTints preserve immutability and update/clear cleanly', () => {
  const tree: DeformerTree = {
    version: '2.0',
    deformers: [],
    artMeshes: [
      { partId: 'face_base', parentDeformerId: null, baseDrawOrder: 10, bindings: [] },
      { partId: 'hair_front', parentDeformerId: null, baseDrawOrder: 20, bindings: [] },
    ],
  };
  const originalSnap = JSON.stringify(tree);

  const t1 = setArtMeshColorTint(tree, 'face_base', {
    multiplyColor: [0.95, 0.85, 0.9, 1],
  });
  assert(JSON.stringify(tree) === originalSnap, 'setArtMeshColorTint must not mutate input tree');
  assert(
    JSON.stringify(t1.artMeshes[0].multiplyColor) === JSON.stringify([0.95, 0.85, 0.9, 1]),
    'multiplyColor applied'
  );
  assert(t1.artMeshes[0].screenColor === undefined, 'screenColor remains unset');

  // Add screenColor without erasing multiplyColor; also test clamping out-of-range values
  const t2 = setArtMeshColorTint(t1, 'face_base', {
    screenColor: [1.5, -0.2, 0.4, 0.75],
  });
  assert(
    JSON.stringify(t2.artMeshes[0].multiplyColor) === JSON.stringify([0.95, 0.85, 0.9, 1]),
    'multiplyColor preserved when updating only screenColor'
  );
  assert(
    JSON.stringify(t2.artMeshes[0].screenColor) === JSON.stringify([1, 0, 0.4, 0.75]),
    'screenColor clamped and applied'
  );

  // Set tint on second part too
  const t3 = setArtMeshColorTint(t2, 'hair_front', {
    multiplyColor: [0.8, 0.8, 1.0, 0.6],
    screenColor: [0.1, 0.2, 0.3, 0.5],
  });

  // Explicitly clear a single channel
  const t4 = setArtMeshColorTint(t3, 'face_base', { multiplyColor: undefined });
  assert(t4.artMeshes[0].multiplyColor === undefined, 'multiplyColor explicitly cleared');
  assert(
    JSON.stringify(t4.artMeshes[0].screenColor) === JSON.stringify([1, 0, 0.4, 0.75]),
    'screenColor preserved after clearing multiplyColor'
  );
  assert(
    t3.artMeshes[0].multiplyColor !== undefined,
    'clearing on t4 did not mutate t3'
  );

  // Reset all tints across tree
  const tReset = resetAllArtMeshColorTints(t3);
  assert(
    t3.artMeshes[0].multiplyColor !== undefined && t3.artMeshes[1].screenColor !== undefined,
    'resetAllArtMeshColorTints must not mutate input tree'
  );
  for (const m of tReset.artMeshes) {
    assert(m.multiplyColor === undefined, `${m.partId} multiplyColor cleared`);
    assert(m.screenColor === undefined, `${m.partId} screenColor cleared`);
  }

  return 'setArtMeshColorTint & resetAllArtMeshColorTints verified immutable and exact';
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
