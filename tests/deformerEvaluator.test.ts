import {
  computeDeformerWorldCage,
  evalNDimWeights,
  evalWarpDisplacement,
  evaluateArtMesh,
  evaluateDeformerStates,
  getKeyformFlatIndex,
  transformPointThroughChain,
  worldDeltaToDeformerLocalDelta,
} from '../src/engine/deformerEvaluator';
import type {
  ArtMeshNode,
  DeformerTree,
  RotationDeformer,
  WarpDeformer,
} from '../src/types/deformerTree';
import type { Live2DPartMeta, ParamValues } from '../src/types/live2d';
import { createDefaultParams } from '../src/types/live2d';

interface TestResult {
  name: string;
  passed: boolean;
  detail: string;
}

const results: TestResult[] = [];

function assertClose(actual: number, expected: number, tol: number, label: string): void {
  const err = Math.abs(actual - expected);
  if (!Number.isFinite(err) || err > tol) {
    throw new Error(
      `${label}: expected ${expected}, got ${actual} (err=${err.toExponential(3)} > tol=${tol.toExponential(3)})`
    );
  }
}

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

function rotate2D(x: number, y: number, ox: number, oy: number, rad: number): [number, number] {
  const dx = x - ox;
  const dy = y - oy;
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  return [ox + dx * c - dy * s, oy + dx * s + dy * c];
}

function makePartMeta(id: string, bounds = { x: 100, y: 100, w: 100, h: 100 }, opacity = 1): Live2DPartMeta {
  return {
    id,
    name: id,
    nameZh: id,
    group: 'body',
    src: '',
    zIndex: 0,
    pivot: [0.5, 0.5],
    bounds,
    meshCols: 2,
    meshRows: 2,
    visible: true,
    opacity,
  };
}

// 1. 0D, 1D, 2D (3x3), and 3D Keyform Multilinear Interpolation Exactness
runTest('N-Dim Keyform Interpolation (0D, 1D, 2D 3x3, 3D) & Clamping', () => {
  // Flat index verification
  assert(getKeyformFlatIndex([], []) === 0, '0D flat index should be 0');
  assert(getKeyformFlatIndex([2], [3]) === 2, '1D flat index');
  assert(getKeyformFlatIndex([1, 2], [3, 3]) === 5, '2D row-major flat index');
  assert(getKeyformFlatIndex([1, 2, 1], [2, 3, 4]) === 21, '3D row-major flat index');

  const params = createDefaultParams();

  // 0D constant
  const w0 = evalNDimWeights([], [], params);
  assert(w0.indices.length === 1 && w0.indices[0] === 0 && w0.weights[0] === 1, '0D constant weight');

  // 1D linear + clamping
  const ticks1D = [[-30, 0, 30]];
  const vals1D = [10, 25, 85];
  const sample1D = (pVal: number): number => {
    const res = evalNDimWeights(['ParamAngleX'], ticks1D, { ...params, ParamAngleX: pVal });
    let sum = 0;
    let wSum = 0;
    for (let i = 0; i < res.indices.length; i++) {
      sum += res.weights[i] * vals1D[res.indices[i]];
      wSum += res.weights[i];
    }
    assertClose(wSum, 1, 1e-15, '1D weight sum');
    return sum;
  };
  assertClose(sample1D(-100), 10, 1e-12, '1D low clamp');
  assertClose(sample1D(-30), 10, 1e-12, '1D tick 0');
  assertClose(sample1D(-15), 17.5, 1e-12, '1D mid lower');
  assertClose(sample1D(0), 25, 1e-12, '1D tick 1');
  assertClose(sample1D(12), 25 + 0.4 * 60, 1e-12, '1D 40% upper');
  assertClose(sample1D(30), 85, 1e-12, '1D tick 2');
  assertClose(sample1D(99), 85, 1e-12, '1D high clamp');

  // 2D 3x3 (9-keyform) exact bilinear verification
  const txTicks = [-30, 0, 30];
  const tyTicks = [-30, 0, 30];
  const bilinearFn = (x: number, y: number): number => 3 + 2 * x - 5 * y + 0.1 * x * y;
  const table2D: number[] = [];
  for (let ix = 0; ix < 3; ix++) {
    for (let iy = 0; iy < 3; iy++) {
      table2D.push(bilinearFn(txTicks[ix], tyTicks[iy]));
    }
  }
  const probe2D: [number, number][] = [
    [-30, -30],
    [0, 0],
    [30, 30],
    [-18, -12],
    [15, -6],
    [-7.5, 22.5],
    [21, 9],
    [-60, 45], // clamped to (-30, 30)
  ];
  let maxErr2D = 0;
  for (const [px, py] of probe2D) {
    const res = evalNDimWeights(['ParamAngleX', 'ParamAngleY'], [txTicks, tyTicks], {
      ...params,
      ParamAngleX: px,
      ParamAngleY: py,
    });
    if (px > -30 && px < 30 && px !== 0 && py > -30 && py < 30 && py !== 0) {
      assert(res.indices.length === 4, `2D interior should have 4 corners, got ${res.indices.length}`);
    }
    let acc = 0;
    let wSum = 0;
    for (let i = 0; i < res.indices.length; i++) {
      acc += res.weights[i] * table2D[res.indices[i]];
      wSum += res.weights[i];
    }
    assertClose(wSum, 1, 1e-14, '2D weight sum');
    const cx = Math.max(-30, Math.min(30, px));
    const cy = Math.max(-30, Math.min(30, py));
    const expected = bilinearFn(cx, cy);
    maxErr2D = Math.max(maxErr2D, Math.abs(acc - expected));
    assertClose(acc, expected, 1e-12, `2D probe (${px}, ${py})`);
  }

  // 3D (2x3x2 = 12 keyforms) exact trilinear verification
  const axTicks = [-30, 30];
  const ayTicks = [-20, 0, 20];
  const azTicks = [-10, 10];
  const trilinearFn = (x: number, y: number, z: number): number =>
    1.5 + 0.4 * x - 0.7 * y + 0.9 * z + 0.02 * x * y - 0.03 * x * z + 0.05 * y * z - 0.001 * x * y * z;
  const table3D: number[] = [];
  for (const x of axTicks) {
    for (const y of ayTicks) {
      for (const z of azTicks) {
        table3D.push(trilinearFn(x, y, z));
      }
    }
  }
  const probe3D: [number, number, number][] = [
    [-12, -8, 3],
    [18, 14, -6],
    [0, 5, 0],
    [50, -50, 25], // clamped to (30, -20, 10)
  ];
  let maxErr3D = 0;
  for (const [px, py, pz] of probe3D) {
    const res = evalNDimWeights(
      ['ParamAngleX', 'ParamAngleY', 'ParamAngleZ'],
      [axTicks, ayTicks, azTicks],
      { ...params, ParamAngleX: px, ParamAngleY: py, ParamAngleZ: pz }
    );
    if (px > -30 && px < 30 && py > -20 && py < 20 && py !== 0 && pz > -10 && pz < 10) {
      assert(res.indices.length === 8, `3D interior should have 8 corners, got ${res.indices.length}`);
    }
    let acc = 0;
    let wSum = 0;
    for (let i = 0; i < res.indices.length; i++) {
      acc += res.weights[i] * table3D[res.indices[i]];
      wSum += res.weights[i];
    }
    assertClose(wSum, 1, 1e-14, '3D weight sum');
    const expected = trilinearFn(
      Math.max(-30, Math.min(30, px)),
      Math.max(-20, Math.min(20, py)),
      Math.max(-10, Math.min(10, pz))
    );
    maxErr3D = Math.max(maxErr3D, Math.abs(acc - expected));
    assertClose(acc, expected, 1e-12, `3D probe (${px}, ${py}, ${pz})`);
  }

  return `maxErr2D=${maxErr2D.toExponential(2)}, maxErr3D=${maxErr3D.toExponential(2)}`;
});

// 2. Warp Displacement (cubicBezier C1 boundary continuity & bilinear grid)
runTest('Warp Displacement (cubicBezier C1 boundary extension & bilinear)', () => {
  const dx = [
    2, 6, 11, 14,
    3, 9, 13, 18,
    1, 7, 15, 21,
    -2, 4, 12, 19,
  ];
  const dy = [
    -3, -1, 4, 9,
    0, 3, 8, 12,
    5, 9, 13, 16,
    11, 14, 19, 25,
  ];

  // Exact corner interpolation
  assertClose(evalWarpDisplacement(0, 0, 3, 3, dx, dy, 'cubicBezier')[0], dx[0], 1e-12, 'cubic (0,0) dx');
  assertClose(evalWarpDisplacement(1, 0, 3, 3, dx, dy, 'cubicBezier')[0], dx[3], 1e-12, 'cubic (1,0) dx');
  assertClose(evalWarpDisplacement(0, 1, 3, 3, dx, dy, 'cubicBezier')[1], dy[12], 1e-12, 'cubic (0,1) dy');
  assertClose(evalWarpDisplacement(1, 1, 3, 3, dx, dy, 'cubicBezier')[1], dy[15], 1e-12, 'cubic (1,1) dy');

  // C1 continuity across u=0, u=1, v=0, v=1
  const h = 1e-6;
  const checkC1 = (u: number, v: number, du: number, dv: number, label: string): void => {
    const pMid = evalWarpDisplacement(u, v, 3, 3, dx, dy, 'cubicBezier');
    const pPlus = evalWarpDisplacement(u + du * h, v + dv * h, 3, 3, dx, dy, 'cubicBezier');
    const pMinus = evalWarpDisplacement(u - du * h, v - dv * h, 3, 3, dx, dy, 'cubicBezier');
    // Left vs right derivative match
    const dRightX = (pPlus[0] - pMid[0]) / h;
    const dLeftX = (pMid[0] - pMinus[0]) / h;
    const dRightY = (pPlus[1] - pMid[1]) / h;
    const dLeftY = (pMid[1] - pMinus[1]) / h;
    assertClose(dRightX, dLeftX, 1e-4, `${label} C1 dx`);
    assertClose(dRightY, dLeftY, 1e-4, `${label} C1 dy`);
  };
  checkC1(0, 0.37, 1, 0, 'u=0');
  checkC1(1, 0.62, 1, 0, 'u=1');
  checkC1(0.41, 0, 0, 1, 'v=0');
  checkC1(0.73, 1, 0, 1, 'v=1');

  // Constant displacement invariance outside [0, 1]
  const constDx = new Array(16).fill(12.5);
  const constDy = new Array(16).fill(-7.25);
  const outConst = evalWarpDisplacement(-0.4, 1.35, 3, 3, constDx, constDy, 'cubicBezier');
  assertClose(outConst[0], 12.5, 1e-12, 'const ext dx');
  assertClose(outConst[1], -7.25, 1e-12, 'const ext dy');

  // Bilinear 2x2 grid exactness + linear boundary extension
  const bDx = [0, 10, 20, 4, 14, 24, 8, 18, 28]; // dx(u,v) = 20u + 8v
  const bDy = [2, 2, 2, -2, -2, -2, -6, -6, -6]; // dy(u,v) = 2 - 8v
  const bIn = evalWarpDisplacement(0.25, 0.75, 2, 2, bDx, bDy, 'bilinear');
  assertClose(bIn[0], 20 * 0.25 + 8 * 0.75, 1e-12, 'bilinear interior dx');
  assertClose(bIn[1], 2 - 8 * 0.75, 1e-12, 'bilinear interior dy');
  const bExt = evalWarpDisplacement(1.25, -0.5, 2, 2, bDx, bDy, 'bilinear');
  assertClose(bExt[0], 20 * 1.25 + 8 * -0.5, 1e-12, 'bilinear exterior dx');
  assertClose(bExt[1], 2 - 8 * -0.5, 1e-12, 'bilinear exterior dy');

  return 'C1 boundary & bilinear extension exact';
});

// 3. Nested 3-Joint RotationDeformer FK Chain (body -> upper -> forearm -> hand)
runTest('3-Joint RotationDeformer FK Chain (< 1e-12 error vs analytic FK)', () => {
  const O_body: [number, number] = [500, 800];
  const O_upper: [number, number] = [380, 520];
  const O_forearm: [number, number] = [310, 640];
  const O_hand: [number, number] = [245, 760];

  const bodyDef: RotationDeformer = {
    id: 'rot_body',
    type: 'rotation',
    name: 'Body Root',
    parentId: null,
    origin: O_body,
    bindings: [
      {
        id: 'b_body_z',
        paramIds: ['ParamBodyAngleZ'],
        keyValues: [[-12, 0, 12]],
        keyforms: [
          { tx: -12, ty: 4, angleDeg: -15, scaleX: 1, scaleY: 1 },
          { tx: 0, ty: 0, angleDeg: 0, scaleX: 1, scaleY: 1 },
          { tx: 12, ty: -4, angleDeg: 15, scaleX: 1, scaleY: 1 },
        ],
      },
      {
        id: 'b_body_y',
        paramIds: ['ParamBodyOffsetY'],
        keyValues: [[-1, 0, 1]],
        keyforms: [
          { tx: 0, ty: 30, angleDeg: 0, scaleX: 1, scaleY: 1 },
          { tx: 0, ty: 0, angleDeg: 0, scaleX: 1, scaleY: 1 },
          { tx: 0, ty: -30, angleDeg: 0, scaleX: 1, scaleY: 1 },
        ],
      },
    ],
  };

  const upperDef: RotationDeformer = {
    id: 'rot_upper',
    type: 'rotation',
    name: 'Upper Joint',
    parentId: 'rot_body',
    origin: O_upper,
    bindings: [
      {
        id: 'b_upper',
        paramIds: ['ParamArmR'],
        keyValues: [[-1, 0, 1]],
        keyforms: [
          { tx: 0, ty: 0, angleDeg: -25, scaleX: 1, scaleY: 1 },
          { tx: 0, ty: 0, angleDeg: 0, scaleX: 1, scaleY: 1 },
          { tx: 0, ty: 0, angleDeg: 65, scaleX: 1, scaleY: 1 },
        ],
      },
    ],
  };

  const forearmDef: RotationDeformer = {
    id: 'rot_forearm',
    type: 'rotation',
    name: 'Forearm Joint',
    parentId: 'rot_upper',
    origin: O_forearm,
    bindings: [
      {
        id: 'b_forearm',
        paramIds: ['ParamArmRBend'],
        keyValues: [[-1, 0, 1]],
        keyforms: [
          { tx: 0, ty: 0, angleDeg: -20, scaleX: 1, scaleY: 1 },
          { tx: 0, ty: 0, angleDeg: 0, scaleX: 1, scaleY: 1 },
          { tx: 0, ty: 0, angleDeg: 95, scaleX: 1, scaleY: 1 },
        ],
      },
    ],
  };

  const handDef: RotationDeformer = {
    id: 'rot_hand',
    type: 'rotation',
    name: 'Hand Joint',
    parentId: 'rot_forearm',
    origin: O_hand,
    bindings: [
      {
        id: 'b_hand',
        paramIds: ['ParamHandRSwing'],
        keyValues: [[-1, 0, 1]],
        keyforms: [
          { tx: 0, ty: 0, angleDeg: -30, scaleX: 1, scaleY: 1 },
          { tx: 0, ty: 0, angleDeg: 0, scaleX: 1, scaleY: 1 },
          { tx: 0, ty: 0, angleDeg: 30, scaleX: 1, scaleY: 1 },
        ],
      },
    ],
  };

  const tree: DeformerTree = {
    version: '2.0',
    deformers: [bodyDef, upperDef, forearmDef, handDef],
    artMeshes: [],
  };

  const params: ParamValues = {
    ...createDefaultParams(),
    ParamBodyAngleZ: 7.2, // t = 0.6 -> tx = 7.2, ty = -2.4, deg = 9
    ParamBodyOffsetY: 0.5, // ty += -15
    ParamArmR: 0.7, // deg = 45.5
    ParamArmRBend: 0.4, // deg = 38
    ParamHandRSwing: -0.6, // deg = -18
  };

  const { states, nodeMap } = evaluateDeformerStates(tree, params);

  // Analytic FK calculation
  const deg2rad = Math.PI / 180;
  const bodyTx = 7.2;
  const bodyTy = -2.4 - 15;
  const thB = 9 * deg2rad;
  const thU = 45.5 * deg2rad;
  const thF = 38 * deg2rad;
  const thH = -18 * deg2rad;

  const [shRotX, shRotY] = rotate2D(O_upper[0], O_upper[1], O_body[0], O_body[1], thB);
  const liveShX = shRotX + bodyTx;
  const liveShY = shRotY + bodyTy;

  const [elVecX, elVecY] = rotate2D(O_forearm[0] - O_upper[0], O_forearm[1] - O_upper[1], 0, 0, thB + thU);
  const liveElX = liveShX + elVecX;
  const liveElY = liveShY + elVecY;

  const [wrVecX, wrVecY] = rotate2D(O_hand[0] - O_forearm[0], O_hand[1] - O_forearm[1], 0, 0, thB + thU + thF);
  const liveWrX = liveElX + wrVecX;
  const liveWrY = liveElY + wrVecY;

  const P: [number, number] = [212.5, 815.25];
  const [pVecX, pVecY] = rotate2D(P[0] - O_hand[0], P[1] - O_hand[1], 0, 0, thB + thU + thF + thH);
  const analyticX = liveWrX + pVecX;
  const analyticY = liveWrY + pVecY;

  const handState = states.get('rot_hand')!;
  const fullChain = ['rot_hand', ...handState.parentChain];
  const evaluated = transformPointThroughChain(P[0], P[1], fullChain, states, nodeMap);

  const posErr = Math.hypot(evaluated.x - analyticX, evaluated.y - analyticY);
  assertClose(posErr, 0, 1e-12, '3-joint FK point error');

  // Verify RotationWorldGizmo on rot_hand
  const gizmo = computeDeformerWorldCage('rot_hand', tree, states, nodeMap);
  assert(gizmo !== null && gizmo.type === 'rotation', 'rot_hand gizmo');
  if (gizmo && gizmo.type === 'rotation') {
    const originErr = Math.hypot(gizmo.origin[0] - liveWrX, gizmo.origin[1] - liveWrY);
    assertClose(originErr, 0, 1e-12, 'rot_hand world origin');
    const totalRad = thB + thU + thF + thH;
    assertClose(gizmo.axisX[0], Math.cos(totalRad), 1e-9, 'rot_hand axisX.x');
    assertClose(gizmo.axisX[1], Math.sin(totalRad), 1e-9, 'rot_hand axisX.y');
    assertClose(gizmo.axisY[0], -Math.sin(totalRad), 1e-9, 'rot_hand axisY.x');
    assertClose(gizmo.axisY[1], Math.cos(totalRad), 1e-9, 'rot_hand axisY.y');
    assertClose(gizmo.worldAngleRad, totalRad, 1e-9, 'rot_hand worldAngleRad');
  }

  return `fkErr=${posErr.toExponential(2)} px`;
});

// 4. Nested WarpDeformer -> RotationDeformer -> WarpDeformer Composition + ArtMesh evaluation
runTest('Nested Warp -> Rotation -> Warp Composition & ArtMesh Evaluation', () => {
  const outerWarp: WarpDeformer = {
    id: 'warp_outer',
    type: 'warp',
    name: 'Outer Cubic Warp',
    parentId: null,
    bounds: { x: 100, y: 100, w: 400, h: 400 },
    cols: 3,
    rows: 3,
    interp: 'cubicBezier',
    bindings: [
      {
        id: 'b_outer',
        paramIds: ['ParamAngleX'],
        keyValues: [[-30, 0, 30]],
        keyforms: [
          {
            dx: [-16, -12, -8, -4, -14, -6, 2, 6, -10, -2, 6, 10, -4, 0, 4, 8],
            dy: [4, 2, -2, -4, 6, 3, -1, -3, 2, 0, -2, -5, -2, -4, -6, -8],
          },
          { dx: new Array(16).fill(0), dy: new Array(16).fill(0) },
          {
            dx: [18, 14, 10, 6, 16, 8, -2, -6, 12, 4, -6, -12, 6, 2, -4, -10],
            dy: [-5, -2, 3, 6, -7, -3, 2, 5, -3, 1, 4, 7, 2, 5, 8, 10],
          },
        ],
      },
    ],
  };

  const midRot: RotationDeformer = {
    id: 'rot_mid',
    type: 'rotation',
    name: 'Mid Rotation',
    parentId: 'warp_outer',
    origin: [300, 300],
    bindings: [
      {
        id: 'b_mid',
        paramIds: ['ParamAngleZ'],
        keyValues: [[-30, 0, 30]],
        keyforms: [
          { tx: -15, ty: 10, angleDeg: -30, scaleX: 0.9, scaleY: 1.1 },
          { tx: 0, ty: 0, angleDeg: 0, scaleX: 1, scaleY: 1 },
          { tx: 18, ty: -12, angleDeg: 33, scaleX: 1.15, scaleY: 0.85 },
        ],
      },
    ],
  };

  const innerWarp: WarpDeformer = {
    id: 'warp_inner',
    type: 'warp',
    name: 'Inner Bilinear Warp',
    parentId: 'rot_mid',
    bounds: { x: 220, y: 220, w: 160, h: 160 },
    cols: 2,
    rows: 2,
    interp: 'bilinear',
    bindings: [
      {
        id: 'b_inner',
        paramIds: ['ParamMouthOpenY'],
        keyValues: [[0, 1]],
        keyforms: [
          { dx: new Array(9).fill(0), dy: new Array(9).fill(0) },
          {
            dx: [-6, 0, 6, -8, 0, 8, -4, 0, 4],
            dy: [-4, -6, -4, 0, 2, 0, 10, 14, 10],
          },
        ],
      },
    ],
  };

  const meshNode: ArtMeshNode = {
    partId: 'part_alpha',
    parentDeformerId: 'warp_inner',
    baseDrawOrder: 10,
    pivot: [300, 300],
    bindings: [
      {
        id: 'b_mesh_local',
        paramIds: ['ParamMouthForm'],
        keyValues: [[-1, 0, 1]],
        gridCols: 2,
        gridRows: 2,
        interp: 'bilinear',
        keyforms: [
          { dx: [-3, 0, 3, -2, 0, 2, -1, 0, 1], dy: [2, 0, 2, 1, 0, 1, 0, 0, 0], tx: -2, ty: 1, angleDeg: -5 },
          { tx: 0, ty: 0, angleDeg: 0 },
          { dx: [4, 0, -4, 2, 0, -2, 1, 0, -1], dy: [-3, 0, -3, -1, 0, -1, 0, 0, 0], tx: 3, ty: -2, angleDeg: 6 },
        ],
      },
    ],
  };

  const tree: DeformerTree = {
    version: '2.0',
    deformers: [outerWarp, midRot, innerWarp],
    artMeshes: [meshNode],
  };

  const params: ParamValues = {
    ...createDefaultParams(),
    ParamAngleX: 21,
    ParamAngleZ: 30,
    ParamMouthOpenY: 0.75,
    ParamMouthForm: 0.5,
  };

  const { states, nodeMap } = evaluateDeformerStates(tree, params);

  // Build 4 test vertices
  const basePos = new Float32Array([240, 240, 360, 240, 240, 360, 360, 360]);
  const uvs = new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]);
  const outPos = new Float32Array(basePos.length);
  const explodeOffset: [number, number] = [11.5, -7.25];

  const meta = makePartMeta('part_alpha', { x: 240, y: 240, w: 120, h: 120 });
  evaluateArtMesh(meshNode, meta, basePos, uvs, outPos, states, nodeMap, params, explodeOffset);

  // Independently compute expected vertex 0 (u=0, v=0)
  // 1. Local mesh binding at ParamMouthForm=0.5 (50% between keyform 1 and 2):
  //    dx(0,0) = 0.5 * 4 = 2, dy(0,0) = 0.5 * -3 = -1.5, tx = 1.5, ty = -1, angleDeg = 3
  let ex = 240 + 2;
  let ey = 240 - 1.5;
  [ex, ey] = rotate2D(ex, ey, 300, 300, (3 * Math.PI) / 180);
  ex += 1.5;
  ey -= 1;

  // 2. Inner warp
  const stInner = states.get('warp_inner')!;
  assert(stInner.type === 'warp', 'inner is warp');
  if (stInner.type === 'warp') {
    const uI = (ex - 220) / 160;
    const vI = (ey - 220) / 160;
    const [dxI, dyI] = evalWarpDisplacement(uI, vI, 2, 2, stInner.dx, stInner.dy, 'bilinear');
    ex += dxI;
    ey += dyI;
  }

  // 3. Mid rotation (at ParamAngleZ=30: scale=(1.15, 0.85), deg=33, tx=18, ty=-12)
  const lx = (ex - 300) * 1.15;
  const ly = (ey - 300) * 0.85;
  const radM = (33 * Math.PI) / 180;
  ex = 300 + (lx * Math.cos(radM) - ly * Math.sin(radM)) + 18;
  ey = 300 + (lx * Math.sin(radM) + ly * Math.cos(radM)) - 12;

  // 4. Outer warp
  const stOuter = states.get('warp_outer')!;
  assert(stOuter.type === 'warp', 'outer is warp');
  if (stOuter.type === 'warp') {
    const uO = (ex - 100) / 400;
    const vO = (ey - 100) / 400;
    const [dxO, dyO] = evalWarpDisplacement(uO, vO, 3, 3, stOuter.dx, stOuter.dy, 'cubicBezier');
    ex += dxO;
    ey += dyO;
  }

  // 5. Explode offset
  ex += explodeOffset[0];
  ey += explodeOffset[1];

  const v0Err = Math.hypot(outPos[0] - ex, outPos[1] - ey);
  assertClose(v0Err, 0, 1e-4, 'nested warp->rot->warp ArtMesh float32 precision');

  // Verify computeDeformerWorldCage on warp_inner matches manual chain on CP 4 (center)
  const cage = computeDeformerWorldCage('warp_inner', tree, states, nodeMap);
  assert(cage !== null && cage.type === 'warp' && cage.points.length === 9, 'inner warp cage');
  if (cage && cage.type === 'warp' && stInner.type === 'warp') {
    const cp4LocalX = 300 + stInner.dx[4];
    const cp4LocalY = 300 + stInner.dy[4];
    const expectedCp4 = transformPointThroughChain(cp4LocalX, cp4LocalY, ['rot_mid', 'warp_outer'], states, nodeMap);
    const cpErr = Math.hypot(cage.points[4][0] - expectedCp4.x, cage.points[4][1] - expectedCp4.y);
    assertClose(cpErr, 0, 1e-12, 'warp_inner world cage CP4');
  }

  return `nestedMeshErr=${v0Err.toExponential(2)} px`;
});

// 5. worldDeltaToDeformerLocalDelta Inverse Drag Round-Trip Accuracy (< 1e-4 px)
runTest('worldDeltaToDeformerLocalDelta Inverse Drag Round-Trip (< 1e-4 px)', () => {
  // Deep nonlinear ancestor stack: outer cubicBezier Warp -> mid anisotropic Rotation -> inner Warp
  const outerWarp: WarpDeformer = {
    id: 'd_outer_warp',
    type: 'warp',
    name: 'Outer Warp',
    parentId: null,
    bounds: { x: 50, y: 50, w: 500, h: 500 },
    cols: 3,
    rows: 3,
    interp: 'cubicBezier',
    bindings: [
      {
        id: 'b_ow',
        paramIds: ['ParamAngleX'],
        keyValues: [[0, 30]],
        keyforms: [
          { dx: new Array(16).fill(0), dy: new Array(16).fill(0) },
          {
            dx: [24, 16, 4, -8, 18, 10, -4, -14, 8, -2, -12, -20, -4, -10, -16, -24],
            dy: [-14, -6, 6, 16, -8, 2, 10, 18, 4, 12, 18, 22, 14, 18, 20, 26],
          },
        ],
      },
    ],
  };

  const midRot: RotationDeformer = {
    id: 'd_mid_rot',
    type: 'rotation',
    name: 'Mid Rot',
    parentId: 'd_outer_warp',
    origin: [300, 300],
    bindings: [
      {
        id: 'b_mr',
        paramIds: ['ParamAngleZ'],
        keyValues: [[0, 30]],
        keyforms: [
          { tx: 0, ty: 0, angleDeg: 0, scaleX: 1, scaleY: 1 },
          { tx: 22, ty: -17, angleDeg: 41, scaleX: 1.25, scaleY: 0.78 },
        ],
      },
    ],
  };

  const innerRot: RotationDeformer = {
    id: 'd_inner_rot',
    type: 'rotation',
    name: 'Inner Rot',
    parentId: 'd_mid_rot',
    origin: [260, 340],
    bindings: [
      {
        id: 'b_ir',
        paramIds: ['ParamBodyAngleZ'],
        keyValues: [[0, 12]],
        keyforms: [
          { tx: 0, ty: 0, angleDeg: 0, scaleX: 1, scaleY: 1 },
          { tx: -9, ty: 14, angleDeg: -28, scaleX: 0.92, scaleY: 1.18 },
        ],
      },
    ],
  };

  const childDx = [0, 2, -2, 3, -1, 4, -3, 1, 2];
  const childDy = [0, -1, 3, -2, 2, -4, 1, 3, -2];
  const childWarp: WarpDeformer = {
    id: 'd_child_warp',
    type: 'warp',
    name: 'Child Warp',
    parentId: 'd_inner_rot',
    bounds: { x: 200, y: 200, w: 180, h: 160 },
    cols: 2,
    rows: 2,
    interp: 'bilinear',
    bindings: [
      {
        id: 'b_cw',
        paramIds: ['ParamMouthOpenY'],
        keyValues: [[0, 1]],
        keyforms: [
          { dx: new Array(9).fill(0), dy: new Array(9).fill(0) },
          { dx: [...childDx], dy: [...childDy] },
        ],
      },
    ],
  };

  const tree: DeformerTree = {
    version: '2.0',
    deformers: [outerWarp, midRot, innerRot, childWarp],
    artMeshes: [],
  };

  const params: ParamValues = {
    ...createDefaultParams(),
    ParamAngleX: 24,
    ParamAngleZ: 27,
    ParamBodyAngleZ: 9,
    ParamMouthOpenY: 1, // exact keyform 1 so mutating keyform 1 applies with weight 1.0
  };

  const drags: [number, number, number][] = [
    [0, 27.5, -19.25],
    [4, -34.2, 22.8],
    [8, 15.75, 29.4],
    [2, -18.6, -24.1],
  ];

  let maxRoundTripErr = 0;
  for (const [cpIdx, wdx, wdy] of drags) {
    // Reset keyform 1 before each drag probe
    childWarp.bindings[0].keyforms[1].dx = [...childDx];
    childWarp.bindings[0].keyforms[1].dy = [...childDy];

    const evalBefore = evaluateDeformerStates(tree, params);
    const cageBefore = computeDeformerWorldCage('d_child_warp', tree, evalBefore.states, evalBefore.nodeMap);
    assert(cageBefore !== null && cageBefore.type === 'warp', 'cageBefore');
    const beforePt = (cageBefore as Extract<typeof cageBefore, { type: 'warp' }>).points[cpIdx];

    const [ldx, ldy] = worldDeltaToDeformerLocalDelta(
      'd_child_warp',
      cpIdx,
      wdx,
      wdy,
      tree,
      evalBefore.states,
      evalBefore.nodeMap
    );

    // Apply returned local delta to active keyform
    childWarp.bindings[0].keyforms[1].dx[cpIdx] += ldx;
    childWarp.bindings[0].keyforms[1].dy[cpIdx] += ldy;

    const evalAfter = evaluateDeformerStates(tree, params);
    const cageAfter = computeDeformerWorldCage('d_child_warp', tree, evalAfter.states, evalAfter.nodeMap);
    assert(cageAfter !== null && cageAfter.type === 'warp', 'cageAfter');
    const afterPt = (cageAfter as Extract<typeof cageAfter, { type: 'warp' }>).points[cpIdx];

    const actualWdx = afterPt[0] - beforePt[0];
    const actualWdy = afterPt[1] - beforePt[1];
    const err = Math.hypot(actualWdx - wdx, actualWdy - wdy);
    maxRoundTripErr = Math.max(maxRoundTripErr, err);
    assertClose(err, 0, 1e-4, `CP${cpIdx} inverse drag round-trip`);
  }

  // Also test RotationDeformer origin inverse drag inside nonlinear ancestor chain
  const rotBefore = evaluateDeformerStates(tree, { ...params, ParamBodyAngleZ: 12 });
  const rotGizmoBefore = computeDeformerWorldCage('d_inner_rot', tree, rotBefore.states, rotBefore.nodeMap);
  assert(rotGizmoBefore !== null && rotGizmoBefore.type === 'rotation', 'rotGizmoBefore');
  const [rLdx, rLdy] = worldDeltaToDeformerLocalDelta(
    'd_inner_rot',
    0,
    21.3,
    -14.7,
    tree,
    rotBefore.states,
    rotBefore.nodeMap
  );
  innerRot.bindings[0].keyforms[1].tx += rLdx;
  innerRot.bindings[0].keyforms[1].ty += rLdy;
  const rotAfter = evaluateDeformerStates(tree, { ...params, ParamBodyAngleZ: 12 });
  const rotGizmoAfter = computeDeformerWorldCage('d_inner_rot', tree, rotAfter.states, rotAfter.nodeMap);
  if (rotGizmoBefore?.type === 'rotation' && rotGizmoAfter?.type === 'rotation') {
    const rotErr = Math.hypot(
      rotGizmoAfter.origin[0] - rotGizmoBefore.origin[0] - 21.3,
      rotGizmoAfter.origin[1] - rotGizmoBefore.origin[1] - -14.7
    );
    maxRoundTripErr = Math.max(maxRoundTripErr, rotErr);
    assertClose(rotErr, 0, 1e-4, 'RotationDeformer origin inverse drag round-trip');
  }

  return `maxRoundTripErr=${maxRoundTripErr.toExponential(2)} px`;
});

// 6. Dynamic drawOrder Sorting, Multiplicative Opacity Inheritance, Shader Uniforms & Cycle Guard
runTest('Dynamic drawOrder, Multiplicative Opacity Inheritance & Cycle Guard', () => {
  const outerWarp: WarpDeformer = {
    id: 'w_parent',
    type: 'warp',
    name: 'Parent Warp',
    parentId: null,
    bounds: { x: 0, y: 0, w: 500, h: 500 },
    cols: 1,
    rows: 1,
    interp: 'bilinear',
    bindings: [
      {
        id: 'b_wp_op',
        paramIds: ['ParamBreath'],
        keyValues: [[0, 1]],
        keyforms: [
          { dx: [0, 0, 0, 0], dy: [0, 0, 0, 0], opacity: 0.8 },
          { dx: [0, 0, 0, 0], dy: [0, 0, 0, 0], opacity: 0.8 },
        ],
      },
    ],
  };

  const midRot: RotationDeformer = {
    id: 'r_child',
    type: 'rotation',
    name: 'Child Rot',
    parentId: 'w_parent',
    origin: [250, 250],
    bindings: [
      {
        id: 'b_rc_op',
        paramIds: ['ParamBreath'],
        keyValues: [[0, 1]],
        keyforms: [
          { tx: 0, ty: 0, angleDeg: 0, scaleX: 1, scaleY: 1, opacity: 0.5 },
          { tx: 0, ty: 0, angleDeg: 0, scaleX: 1, scaleY: 1, opacity: 0.5 },
        ],
      },
    ],
  };

  const innerWarp: WarpDeformer = {
    id: 'w_leaf',
    type: 'warp',
    name: 'Leaf Warp',
    parentId: 'r_child',
    bounds: { x: 100, y: 100, w: 200, h: 200 },
    cols: 1,
    rows: 1,
    interp: 'bilinear',
    bindings: [
      {
        id: 'b_wl_op',
        paramIds: [],
        keyValues: [],
        keyforms: [{ dx: [0, 0, 0, 0], dy: [0, 0, 0, 0], opacity: 0.75 }],
      },
    ],
  };

  // Intentional cycles to verify cycle-guard safety
  const selfCycle: RotationDeformer = {
    id: 'cyc_self',
    type: 'rotation',
    name: 'Self Cycle',
    parentId: 'cyc_self',
    origin: [0, 0],
    bindings: [],
  };
  const cycA: RotationDeformer = {
    id: 'cyc_a',
    type: 'rotation',
    name: 'Cycle A',
    parentId: 'cyc_b',
    origin: [0, 0],
    bindings: [],
  };
  const cycB: RotationDeformer = {
    id: 'cyc_b',
    type: 'rotation',
    name: 'Cycle B',
    parentId: 'cyc_a',
    origin: [0, 0],
    bindings: [],
  };

  const meshA: ArtMeshNode = {
    partId: 'layer_a',
    parentDeformerId: 'w_leaf',
    baseDrawOrder: 100,
    bindings: [
      {
        id: 'b_a_1',
        paramIds: ['ParamAngleX'],
        keyValues: [[-30, 30]],
        keyforms: [
          { opacity: 0.5, drawOrderOffset: -20, cheekBlush: 0.2, sparkleBoost: 0.1 },
          { opacity: 0.5, drawOrderOffset: 20, cheekBlush: 0.6, sparkleBoost: 0.5 },
        ],
      },
      {
        id: 'b_a_2',
        paramIds: ['ParamCheek'],
        keyValues: [[0, 1]],
        keyforms: [
          { opacity: 0.8, cheekBlush: 0, sparkleBoost: 0 },
          { opacity: 0.8, cheekBlush: 0.4, sparkleBoost: 0.3 },
        ],
      },
    ],
  };

  const meshB: ArtMeshNode = {
    partId: 'layer_b',
    parentDeformerId: null,
    baseDrawOrder: 105,
    bindings: [],
  };

  const tree: DeformerTree = {
    version: '2.0',
    deformers: [outerWarp, midRot, innerWarp, selfCycle, cycA, cycB],
    artMeshes: [meshA, meshB],
  };

  const base = new Float32Array([100, 100, 200, 100, 100, 200, 200, 200]);
  const uvs = new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]);
  const outA = new Float32Array(base.length);
  const outB = new Float32Array(base.length);
  const metaA = makePartMeta('layer_a', { x: 100, y: 100, w: 100, h: 100 }, 0.9);
  const metaB = makePartMeta('layer_b', { x: 100, y: 100, w: 100, h: 100 }, 1.0);

  // At ParamAngleX = -30 -> layer_a drawOrder = 80 < layer_b (105)
  const paramsNeg = { ...createDefaultParams(), ParamAngleX: -30, ParamCheek: 0.5 };
  const evalNeg = evaluateDeformerStates(tree, paramsNeg);
  assert(evalNeg.states.get('cyc_self')!.parentChain.length === 0, 'self-cycle chain empty');
  assert(evalNeg.states.get('cyc_a')!.parentChain.length === 1, 'mutual-cycle chain terminates');

  const resANeg = evaluateArtMesh(meshA, metaA, base, uvs, outA, evalNeg.states, evalNeg.nodeMap, paramsNeg);
  const resBNeg = evaluateArtMesh(meshB, metaB, base, uvs, outB, evalNeg.states, evalNeg.nodeMap, paramsNeg);
  const sortedNeg = [resANeg, resBNeg].sort((a, b) => a.drawOrder - b.drawOrder);
  assert(sortedNeg[0].partId === 'layer_a' && sortedNeg[1].partId === 'layer_b', 'drawOrder sort at -30');

  // Multiplicative opacity: 0.8 * 0.5 * 0.75 * 0.9 * 0.5 * 0.8 = 0.108
  const expectedOpacity = 0.8 * 0.5 * 0.75 * 0.9 * 0.5 * 0.8;
  assertClose(resANeg.opacity, expectedOpacity, 1e-12, 'multiplicative inherited opacity');
  assertClose(resANeg.cheekBlush, 0.2 + 0.2, 1e-12, 'additive cheekBlush');
  assertClose(resANeg.sparkleBoost, 0.1 + 0.15, 1e-12, 'additive sparkleBoost');

  // At ParamAngleX = +30 -> layer_a drawOrder = 120 > layer_b (105) => order swaps!
  const paramsPos = { ...createDefaultParams(), ParamAngleX: 30, ParamCheek: 1.0 };
  const evalPos = evaluateDeformerStates(tree, paramsPos);
  const resAPos = evaluateArtMesh(meshA, metaA, base, uvs, outA, evalPos.states, evalPos.nodeMap, paramsPos);
  const resBPos = evaluateArtMesh(meshB, metaB, base, uvs, outB, evalPos.states, evalPos.nodeMap, paramsPos);
  const sortedPos = [resAPos, resBPos].sort((a, b) => a.drawOrder - b.drawOrder);
  assert(sortedPos[0].partId === 'layer_b' && sortedPos[1].partId === 'layer_a', 'drawOrder swap at +30');
  assertClose(resAPos.drawOrder, 120, 1e-12, 'dynamic drawOrder at +30');
  assertClose(resAPos.cheekBlush, 1.0, 1e-12, 'additive cheekBlush at +30');
  assertClose(resAPos.sparkleBoost, 0.8, 1e-12, 'additive sparkleBoost at +30');

  return `opacity=${resANeg.opacity.toFixed(6)}, drawOrderSwap=80->120`;
});

let failed = 0;
for (const r of results) {
  const icon = r.passed ? 'PASS' : 'FAIL';
  console.log(`[${icon}] ${r.name} — ${r.detail}`);
  if (!r.passed) failed++;
}
console.log(`\nSummary: ${results.length - failed}/${results.length} passed`);
if (failed > 0) {
  throw new Error(`${failed} test(s) failed`);
}
