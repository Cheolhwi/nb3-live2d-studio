import type {
  ArtMeshNode,
  ArtMeshSkinning,
  DeformerNode,
  DeformerTree,
  GlueBinding,
  MeshKeyform,
  MeshParamBinding,
  RotationDeformer,
  RotationKeyform,
  WarpDeformer,
  WarpKeyform,
  WarpParamBinding,
} from '../types/deformerTree';
import type {
  ArmJointRig,
  Live2DPartMeta,
  ParamId,
  PartRect,
  RigManifest,
} from '../types/live2d';

/**
 * Self-contained Glue seam builder (mirrors `autoBuildGlueBinding` in deformerOps.ts)
 * so `autoRigCompiler.ts` stays directly executable by Node ESM (`scripts/compile_deformer_tree.mjs`)
 * without runtime extensionless `.ts` imports.
 */
function buildAutoGlueBinding(
  partA: Live2DPartMeta,
  partB: Live2DPartMeta,
  spec: {
    id: string;
    name: string;
    nameZh: string;
    maxDistPx: number;
    weightA: number;
    intensity: number;
    maxPairs: number;
  }
): GlueBinding | null {
  const buildVerts = (p: Live2DPartMeta): Float32Array => {
    const cols = Math.max(2, Math.round(p.meshCols));
    const rows = Math.max(2, Math.round(p.meshRows));
    const out = new Float32Array((cols + 1) * (rows + 1) * 2);
    let o = 0;
    for (let r = 0; r <= rows; r++) {
      const v = r / rows;
      const y = p.bounds.y + v * p.bounds.h;
      for (let c = 0; c <= cols; c++) {
        const u = c / cols;
        out[o++] = p.bounds.x + u * p.bounds.w;
        out[o++] = y;
      }
    }
    return out;
  };
  const vertsA = buildVerts(partA);
  const vertsB = buildVerts(partB);
  const countA = vertsA.length / 2;
  const countB = vertsB.length / 2;
  const maxDistSq = spec.maxDistPx * spec.maxDistPx;
  const cands: Array<{ a: number; b: number; distSq: number }> = [];
  for (let a = 0; a < countA; a++) {
    const ax = vertsA[a * 2];
    const ay = vertsA[a * 2 + 1];
    for (let b = 0; b < countB; b++) {
      const dx = ax - vertsB[b * 2];
      const dy = ay - vertsB[b * 2 + 1];
      const d2 = dx * dx + dy * dy;
      if (d2 <= maxDistSq) cands.push({ a, b, distSq: d2 });
    }
  }
  if (cands.length === 0) return null;
  cands.sort((p, q) => p.distSq - q.distSq);
  const usedA = new Set<number>();
  const usedB = new Set<number>();
  const pairs: GlueBinding['pairs'] = [];
  const wA = Math.max(0, Math.min(1, spec.weightA));
  for (const c of cands) {
    if (pairs.length >= spec.maxPairs) break;
    if (usedA.has(c.a) || usedB.has(c.b)) continue;
    usedA.add(c.a);
    usedB.add(c.b);
    pairs.push({ vertexA: c.a, vertexB: c.b, weightA: wA });
  }
  if (pairs.length === 0) return null;
  return {
    id: spec.id,
    name: spec.name,
    nameZh: spec.nameZh,
    partA: partA.id,
    partB: partB.id,
    intensity: Math.max(0, Math.min(1, spec.intensity)),
    enabled: true,
    pairs,
  };
}

/**
 * Universal, character-agnostic Auto-Rig Compiler.
 *
 * Compiles any `RigManifest` into a complete, serializable Live2D Cubism-style
 * `DeformerTree` (nested `RotationDeformer` + `WarpDeformer` hierarchy +
 * explicit N-dimensional parameter Keyforms) with zero hardcoded character dimensions.
 */

const RAD_TO_DEG = 180 / Math.PI;
const DEG_TO_RAD = Math.PI / 180;

/**
 * Exact inverse of the 4x4 cubic Bernstein basis matrix evaluated at t = [0, 1/3, 2/3, 1].
 * Given 4x4 grid samples S[r][c] at (u, v) = (c/3, r/3), `C = B_INV * S * B_INV^T`
 * produces the exact bicubic Bezier control points interpolating all 16 grid points.
 */
const B_INV: readonly (readonly [number, number, number, number])[] = [
  [1, 0, 0, 0],
  [-5 / 6, 3, -3 / 2, 1 / 3],
  [1 / 3, -3 / 2, 3, -5 / 6],
  [0, 0, 0, 1],
];

function finite(n: number, fallback = 0): number {
  return Number.isFinite(n) ? n : fallback;
}

function r3(n: number): number {
  const v = Math.round(finite(n) * 1000) / 1000;
  return v === 0 ? 0 : v;
}

function r4(n: number): number {
  const v = Math.round(finite(n) * 10000) / 10000;
  return v === 0 ? 0 : v;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(e0: number, e1: number, x: number): number {
  if (e1 === e0) return x < e0 ? 0 : 1;
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}

function rotate2D(
  x: number,
  y: number,
  cx: number,
  cy: number,
  rad: number
): [number, number] {
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  const dx = x - cx;
  const dy = y - cy;
  return [cx + dx * c - dy * s, cy + dx * s + dy * c];
}

function evalBezierPath1D(
  u: number,
  p0: number,
  p1: number,
  p2: number,
  p3: number
): number {
  const s = 1 - u;
  const s2 = s * s;
  const u2 = u * u;
  return s2 * s * p0 + 3 * s2 * u * p1 + 3 * s * u2 * p2 + u2 * u * p3;
}

function rotKf(
  tx = 0,
  ty = 0,
  angleDeg = 0,
  scaleX = 1,
  scaleY = 1,
  opacity?: number
): RotationKeyform {
  const kf: RotationKeyform = {
    tx: r3(tx),
    ty: r3(ty),
    angleDeg: r3(angleDeg),
    scaleX: r4(scaleX),
    scaleY: r4(scaleY),
  };
  if (opacity !== undefined && Math.abs(opacity - 1) > 1e-4) {
    kf.opacity = r4(clamp(opacity, 0, 1));
  }
  return kf;
}

function zeroWarpKf(cols: number, rows: number, opacity?: number): WarpKeyform {
  const len = (cols + 1) * (rows + 1);
  const kf: WarpKeyform = {
    dx: new Array<number>(len).fill(0),
    dy: new Array<number>(len).fill(0),
  };
  if (opacity !== undefined && Math.abs(opacity - 1) > 1e-4) {
    kf.opacity = r4(clamp(opacity, 0, 1));
  }
  return kf;
}

/**
 * Fits a 4x4 bicubic Bezier control-point grid (3x3 warp) that exactly interpolates
 * `sampleFn(u, v)` at the 16 uniform samples `(c/3, r/3)`.
 */
function fitCubicBezierGrid(
  sampleFn: (u: number, v: number) => [number, number],
  opacity?: number
): WarpKeyform {
  const sx = new Float64Array(16);
  const sy = new Float64Array(16);
  for (let r = 0; r < 4; r++) {
    const v = r / 3;
    for (let c = 0; c < 4; c++) {
      const u = c / 3;
      const [dx, dy] = sampleFn(u, v);
      sx[r * 4 + c] = finite(dx);
      sy[r * 4 + c] = finite(dy);
    }
  }

  // First multiply rows by B_INV^T (i.e. along columns u)
  const tx = new Float64Array(16);
  const ty = new Float64Array(16);
  for (let r = 0; r < 4; r++) {
    const row = r * 4;
    for (let c = 0; c < 4; c++) {
      const b = B_INV[c];
      tx[row + c] =
        b[0] * sx[row] + b[1] * sx[row + 1] + b[2] * sx[row + 2] + b[3] * sx[row + 3];
      ty[row + c] =
        b[0] * sy[row] + b[1] * sy[row + 1] + b[2] * sy[row + 2] + b[3] * sy[row + 3];
    }
  }

  // Then multiply columns by B_INV (along rows v)
  const dxOut = new Array<number>(16);
  const dyOut = new Array<number>(16);
  for (let r = 0; r < 4; r++) {
    const b = B_INV[r];
    for (let c = 0; c < 4; c++) {
      dxOut[r * 4 + c] = r3(
        b[0] * tx[c] + b[1] * tx[4 + c] + b[2] * tx[8 + c] + b[3] * tx[12 + c]
      );
      dyOut[r * 4 + c] = r3(
        b[0] * ty[c] + b[1] * ty[4 + c] + b[2] * ty[8 + c] + b[3] * ty[12 + c]
      );
    }
  }

  const kf: WarpKeyform = { dx: dxOut, dy: dyOut };
  if (opacity !== undefined && Math.abs(opacity - 1) > 1e-4) {
    kf.opacity = r4(clamp(opacity, 0, 1));
  }
  return kf;
}

/**
 * Samples a `(cols+1) x (rows+1)` bilinear control grid directly at `(c/cols, r/rows)`.
 */
function sampleBilinearGrid(
  cols: number,
  rows: number,
  sampleFn: (u: number, v: number) => [number, number],
  opacity?: number
): WarpKeyform {
  const cpCount = (cols + 1) * (rows + 1);
  const dx = new Array<number>(cpCount);
  const dy = new Array<number>(cpCount);
  let ptr = 0;
  for (let r = 0; r <= rows; r++) {
    const v = rows > 0 ? r / rows : 0;
    for (let c = 0; c <= cols; c++) {
      const u = cols > 0 ? c / cols : 0;
      const [vx, vy] = sampleFn(u, v);
      dx[ptr] = r3(vx);
      dy[ptr] = r3(vy);
      ptr++;
    }
  }
  const kf: WarpKeyform = { dx, dy };
  if (opacity !== undefined && Math.abs(opacity - 1) > 1e-4) {
    kf.opacity = r4(clamp(opacity, 0, 1));
  }
  return kf;
}

function unionRects(rects: readonly PartRect[], fallback: PartRect, pad = 0): PartRect {
  if (rects.length === 0) return { ...fallback };
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const r of rects) {
    if (r.x < minX) minX = r.x;
    if (r.y < minY) minY = r.y;
    if (r.x + r.w > maxX) maxX = r.x + r.w;
    if (r.y + r.h > maxY) maxY = r.y + r.h;
  }
  if (!Number.isFinite(minX)) return { ...fallback };
  return {
    x: r3(minX - pad),
    y: r3(minY - pad),
    w: r3(Math.max(1, maxX - minX + pad * 2)),
    h: r3(Math.max(1, maxY - minY + pad * 2)),
  };
}

function cleanRect(r: PartRect): PartRect {
  return {
    x: r3(r.x),
    y: r3(r.y),
    w: r3(Math.max(1, r.w)),
    h: r3(Math.max(1, r.h)),
  };
}

function calcArmPoseFade(armVal: number): { loweredVis: number; raisedVis: number } {
  const aIn = smoothstep(0.36, 0.54, armVal);
  if (aIn <= 0.001) return { loweredVis: 1, raisedVis: 0 };
  if (aIn >= 0.999) return { loweredVis: 0, raisedVis: 1 };
  let aOut = 1 - aIn;
  const backOpacity = (1 - aOut) * (1 - aIn);
  if (backOpacity > 0.15) {
    aOut = Math.min(1, 1 - 0.15 / (1 - aIn));
  }
  return { loweredVis: aOut, raisedVis: aIn };
}

function build1DBezierRowGrid(
  uCtrlX: readonly [number, number, number, number],
  uCtrlY: readonly [number, number, number, number],
  rowWeights: readonly [number, number, number, number] = [1, 1, 1, 1]
): { dx: number[]; dy: number[] } {
  const dx = new Array<number>(16);
  const dy = new Array<number>(16);
  for (let r = 0; r < 4; r++) {
    const rw = rowWeights[r];
    for (let c = 0; c < 4; c++) {
      dx[r * 4 + c] = r3(uCtrlX[c] * rw);
      dy[r * 4 + c] = r3(uCtrlY[c] * rw);
    }
  }
  return { dx, dy };
}

function buildVerticalSpineSkinning(
  part: Live2DPartMeta,
  _pelvisY: number,
  waistY: number,
  chestY: number
): ArtMeshSkinning {
  const cols = Math.max(2, part.meshCols);
  const rows = Math.max(2, part.meshRows);
  const vertCount = (cols + 1) * (rows + 1);
  const influencesPerVertex = 2;
  const boneIndices = new Array<number>(vertCount * influencesPerVertex);
  const boneWeights = new Array<number>(vertCount * influencesPerVertex);

  // Joint-anchored segment blending:
  // - Below waistY: 100% pelvis (prevents seesaw inversion below the waist pivot)
  // - [chestY, waistY]: C1 smoothstep pelvis -> waist strictly above waistY
  // - [chestTopY, chestY]: C1 smoothstep waist -> chest strictly above chestY
  // - Above chestTopY: 100% chest (seam-locked to D_neck & shoulder pivots)
  const chestTopY = chestY - Math.max(24, (waistY - chestY) * 0.85);

  let ptr = 0;
  for (let r = 0; r <= rows; r++) {
    const v = r / rows;
    const y = part.bounds.y + v * part.bounds.h;
    let i0: number;
    let i1: number;
    let w0: number;
    let w1: number;

    if (y <= chestTopY) {
      i0 = 2;
      i1 = 1;
      w0 = 1;
      w1 = 0;
    } else if (y < chestY) {
      const t = smoothstep(chestY, chestTopY, y);
      w0 = r4(t);
      w1 = r4(1 - w0);
      i0 = 2;
      i1 = 1;
    } else if (y < waistY) {
      const t = smoothstep(waistY, chestY, y);
      w0 = r4(t);
      w1 = r4(1 - w0);
      i0 = 1;
      i1 = 0;
    } else {
      i0 = 0;
      i1 = 1;
      w0 = 1;
      w1 = 0;
    }

    for (let c = 0; c <= cols; c++) {
      boneIndices[ptr] = i0;
      boneIndices[ptr + 1] = i1;
      boneWeights[ptr] = w0;
      boneWeights[ptr + 1] = w1;
      ptr += 2;
    }
  }

  return {
    boneIds: ['D_spine_pelvis', 'D_spine_waist', 'D_spine_chest'],
    influencesPerVertex,
    boneIndices,
    boneWeights,
  };
}

/**
 * Compiles any `RigManifest` into a complete Live2D `DeformerTree`.
 */
export function compileAutoRig(manifest: RigManifest): DeformerTree {
  const W = manifest.canvasWidth || 876;
  const H = manifest.canvasHeight || 1168;
  const bodyPivotX = W * 0.5;
  const bodyPivotY = H * 0.88;
  const neckBase0X = manifest.neckPivot[0] * W;
  const neckBase0Y = manifest.neckPivot[1] * H;
  const headBase0X = manifest.headPivot[0] * W;
  const headBase0Y = manifest.headPivot[1] * H;
  const neckCollarY = neckBase0Y + 8;

  const partMap = new Map<string, Live2DPartMeta>();
  for (const p of manifest.parts) {
    partMap.set(p.id, p);
  }

  const deformers: DeformerNode[] = [];
  const artMeshMap = new Map<string, ArtMeshNode>();

  const addDeformer = (node: DeformerNode): void => {
    deformers.push(node);
  };

  const setArtMesh = (node: ArtMeshNode): void => {
    artMeshMap.set(node.partId, node);
  };

  const calcUpperW = (canvasY: number): number =>
    clamp((bodyPivotY - canvasY) / Math.max(1, bodyPivotY - headBase0Y), 0, 1.05);

  const headParallaxDelta = (
    x: number,
    y: number,
    ax: number,
    ay: number,
    depthParallaxX: number,
    depthParallaxY: number,
    perspScale = 0.055
  ): [number, number] => {
    const rx0 = x - headBase0X + ax * 14.5 * depthParallaxX;
    const shrinkX = 1 - Math.abs(ax) * perspScale;
    const symCurveY = -Math.pow(rx0 / 180, 2) * ay * 2.2 * depthParallaxX;
    const nx = headBase0X + rx0 * shrinkX;
    const ny = y - ay * 10.5 * depthParallaxY + symCurveY;
    return [nx - x, ny - y];
  };

  const makeHead9AxisBinding = (
    id: string,
    bounds: PartRect,
    cols: number,
    rows: number,
    interp: 'bilinear' | 'cubicBezier',
    sampleAtAngle: (x: number, y: number, u: number, v: number, ax: number, ay: number) => [number, number]
  ): WarpParamBinding => {
    const ticks = [-30, 0, 30];
    const keyforms: WarpKeyform[] = [];
    for (const axDeg of ticks) {
      const ax = axDeg / 30;
      for (const ayDeg of ticks) {
        const ay = ayDeg / 30;
        if (axDeg === 0 && ayDeg === 0) {
          keyforms.push(zeroWarpKf(cols, rows));
          continue;
        }
        const sampler = (u: number, v: number): [number, number] => {
          const x = bounds.x + u * bounds.w;
          const y = bounds.y + v * bounds.h;
          return sampleAtAngle(x, y, u, v, ax, ay);
        };
        if (interp === 'cubicBezier' && cols === 3 && rows === 3) {
          keyforms.push(fitCubicBezierGrid(sampler));
        } else {
          keyforms.push(sampleBilinearGrid(cols, rows, sampler));
        }
      }
    }
    return {
      id,
      paramIds: ['ParamAngleX', 'ParamAngleY'],
      keyValues: [ticks, ticks],
      keyforms,
    };
  };

  // =========================================================================
  // 1. BODY ROOT HIERARCHY: D_body_offset -> D_body_sway
  // =========================================================================

  const bodyOffsetDef: RotationDeformer = {
    id: 'D_body_offset',
    type: 'rotation',
    name: 'Body Root Offset & Roll',
    nameZh: '身体根部起伏与倾斜',
    parentId: null,
    origin: [r3(bodyPivotX), r3(bodyPivotY)],
    bindings: [
      {
        id: 'body_offset_y',
        paramIds: ['ParamBodyOffsetY'],
        keyValues: [[-1, 0, 1]],
        keyforms: [-1, 0, 1].map((v) =>
          rotKf(0, -v * 38, 0, 1 - v * 0.015, 1 + v * 0.024)
        ),
      },
      {
        id: 'body_angle_z',
        paramIds: ['ParamBodyAngleZ'],
        keyValues: [[-12, 0, 12]],
        keyforms: [-12, 0, 12].map((bz) => rotKf(0, 0, bz * 0.52, 1, 1)),
      },
    ],
  };
  addDeformer(bodyOffsetDef);

  // Smooth upper-body cubic Bezier row weights (flat across crown/head so head moves rigidly)
  const uwNeck = calcUpperW(neckBase0Y);
  const uwLower = calcUpperW((2 / 3) * H);
  const bodyRowWeights: readonly [number, number, number, number] = [
    uwNeck,
    uwNeck,
    uwLower,
    0,
  ];
  const bodyBounds: PartRect = { x: 0, y: 0, w: W, h: H };

  const buildBodySwayXKf = (bxDeg: number): WarpKeyform => {
    const bx = bxDeg / 15;
    if (bx === 0) return zeroWarpKf(3, 3);
    const dx = new Array<number>(16);
    const dy = new Array<number>(16).fill(0);
    for (let r = 0; r < 4; r++) {
      const uw = bodyRowWeights[r];
      for (let c = 0; c < 4; c++) {
        const x = (c / 3) * W;
        const shiftedX = x + bx * 16 * uw;
        const squeezedX = bodyPivotX + (shiftedX - bodyPivotX) * (1 - Math.abs(bx) * 0.05 * uw);
        dx[r * 4 + c] = r3(squeezedX - x);
      }
    }
    return { dx, dy };
  };

  const buildBodySwayYKf = (byDeg: number): WarpKeyform => {
    const by = byDeg / 10;
    if (by === 0) return zeroWarpKf(3, 3);
    const dx = new Array<number>(16).fill(0);
    const dy = new Array<number>(16);
    for (let r = 0; r < 4; r++) {
      const val = r3(-by * 8.5 * bodyRowWeights[r]);
      for (let c = 0; c < 4; c++) dy[r * 4 + c] = val;
    }
    return { dx, dy };
  };

  const buildBodyBreathKf = (breath: number): WarpKeyform => {
    if (breath === 0) return zeroWarpKf(3, 3);
    const dx = new Array<number>(16).fill(0);
    const dy = new Array<number>(16);
    for (let r = 0; r < 4; r++) {
      const val = r3(-breath * 7.2 * bodyRowWeights[r]);
      for (let c = 0; c < 4; c++) dy[r * 4 + c] = val;
    }
    return { dx, dy };
  };

  const bodySwayDef: WarpDeformer = {
    id: 'D_body_sway',
    type: 'warp',
    name: 'Body Sway & Breath',
    nameZh: '躯干摆动与呼吸',
    parentId: 'D_body_offset',
    bounds: bodyBounds,
    cols: 3,
    rows: 3,
    interp: 'cubicBezier',
    bindings: [
      {
        id: 'body_sway_x',
        paramIds: ['ParamBodyAngleX'],
        keyValues: [[-15, 0, 15]],
        keyforms: [-15, 0, 15].map(buildBodySwayXKf),
      },
      {
        id: 'body_sway_y',
        paramIds: ['ParamBodyAngleY'],
        keyValues: [[-10, 0, 10]],
        keyforms: [-10, 0, 10].map(buildBodySwayYKf),
      },
      {
        id: 'body_breath',
        paramIds: ['ParamBreath'],
        keyValues: [[0, 0.5, 1]],
        keyforms: [0, 0.5, 1].map(buildBodyBreathKf),
      },
    ],
  };
  addDeformer(bodySwayDef);

  // =========================================================================
  // 1B. 3-BONE SPINE CHAIN (D_spine_pelvis -> D_spine_waist -> D_spine_chest)
  // Neutral identity keyforms keep neutral pose & all built-in motions 0.000 px
  // identical while enabling direct AI-motion boneOverrides & LBS torso skinning.
  // =========================================================================

  const jacketPartRef = partMap.get('jacket_torso');
  const bodyInnerPartRef = partMap.get('body_inner');
  const torsoBottom = jacketPartRef
    ? jacketPartRef.bounds.y + jacketPartRef.bounds.h
    : bodyInnerPartRef
      ? Math.min(bodyPivotY, bodyInnerPartRef.bounds.y + bodyInnerPartRef.bounds.h)
      : bodyPivotY;
  const torsoH = Math.max(60, torsoBottom - neckBase0Y);
  const spinePelvisY = torsoBottom - torsoH * 0.28;
  const spineWaistY = torsoBottom - torsoH * 0.54;
  const spineChestY = neckBase0Y + (torsoBottom - neckBase0Y) * 0.22;

  addDeformer({
    id: 'D_spine_pelvis',
    type: 'rotation',
    name: 'Spine Pelvis',
    nameZh: '脊柱骨盆关节',
    parentId: 'D_body_sway',
    origin: [r3(W * 0.5), r3(spinePelvisY)],
    bindings: [],
  });

  addDeformer({
    id: 'D_spine_waist',
    type: 'rotation',
    name: 'Spine Waist',
    nameZh: '脊柱腰部关节',
    parentId: 'D_spine_pelvis',
    origin: [r3(W * 0.5), r3(spineWaistY)],
    bindings: [],
  });

  addDeformer({
    id: 'D_spine_chest',
    type: 'rotation',
    name: 'Spine Chest',
    nameZh: '脊柱胸腔关节',
    parentId: 'D_spine_waist',
    origin: [r3(W * 0.5), r3(spineChestY)],
    bindings: [],
  });

  // =========================================================================
  // 2. TORSO, JACKET, TAIL, ACCESSORIES (under D_body_sway / D_spine_*)
  // =========================================================================

  const tailPart = partMap.get('tail');
  if (tailPart) {
    const rootX = tailPart.pivot[0] * W;
    const rootY = tailPart.pivot[1] * H;
    addDeformer({
      id: 'D_tail_rot',
      type: 'rotation',
      name: 'Tail Root Pivot',
      nameZh: '尾巴根部旋转器',
      parentId: 'D_spine_pelvis',
      origin: [r3(rootX), r3(rootY)],
      bindings: [
        {
          id: 'tail_root_wag',
          paramIds: ['ParamTailWag1'],
          keyValues: [[-1.2, 0, 1.2]],
          keyforms: [-1.2, 0, 1.2].map((w) => rotKf(0, 0, w * 0.08 * RAD_TO_DEG)),
        },
      ],
    });
    addDeformer({
      id: 'D_tail',
      type: 'warp',
      name: 'Tail S-Wave Warp',
      nameZh: '尾巴柔波变形器',
      parentId: 'D_tail_rot',
      bounds: cleanRect(tailPart.bounds),
      cols: 3,
      rows: 3,
      interp: 'cubicBezier',
      bindings: [
        {
          id: 'tail_wag1',
          paramIds: ['ParamTailWag1'],
          keyValues: [[-1.2, 0, 1.2]],
          keyforms: [-1.2, 0, 1.2].map((v) => {
            if (v === 0) return zeroWarpKf(3, 3);
            const wag1 = v * 24;
            return build1DBezierRowGrid(
              [0, wag1 * 0.35, wag1 * 0.85, 0],
              [0, -wag1 * 0.22, -wag1 * 0.65, 0]
            );
          }),
        },
        {
          id: 'tail_wag2',
          paramIds: ['ParamTailWag2'],
          keyValues: [[-1.2, 0, 1.2]],
          keyforms: [-1.2, 0, 1.2].map((v) => {
            if (v === 0) return zeroWarpKf(3, 3);
            const wag2 = v * 52;
            return build1DBezierRowGrid([0, 0, 0, wag2 * 0.55], [0, 0, 0, -wag2 * 0.95]);
          }),
        },
      ],
    });
    setArtMesh({
      partId: 'tail',
      parentDeformerId: 'D_tail',
      baseDrawOrder: tailPart.zIndex,
      pivot: [r3(rootX), r3(rootY)],
      bindings: [],
    });
  }

  const bodyInnerPart = partMap.get('body_inner');
  if (bodyInnerPart) {
    const b = cleanRect(bodyInnerPart.bounds);
    const neckSpan = Math.max(24, neckCollarY - headBase0Y);
    const evalNeckWeights = (y: number): { clampedT: number; smoothW: number; overTab: number } => {
      const neckT = clamp((neckCollarY - y) / neckSpan, 0, 1.45);
      const clampedT = Math.min(1, neckT);
      const smoothW = clampedT * clampedT * (3 - 2 * clampedT);
      const overTab = Math.max(0, neckT - 1);
      return { clampedT, smoothW, overTab };
    };

    addDeformer({
      id: 'D_body_inner',
      type: 'warp',
      name: 'Inner Body & Neck Follow',
      nameZh: '躯干内搭与颈部跟随',
      parentId: 'D_body_sway',
      bounds: b,
      cols: 3,
      rows: 3,
      interp: 'cubicBezier',
      bindings: [
        {
          id: 'body_inner_breath',
          paramIds: ['ParamBreath'],
          keyValues: [[0, 0.5, 1]],
          keyforms: [0, 0.5, 1].map((breath) => {
            if (breath === 0) return zeroWarpKf(3, 3);
            return fitCubicBezierGrid((u, v) => {
              const y = b.y + v * b.h;
              if (y < neckCollarY) return [0, 0];
              const chestBell = Math.sin(clamp((y - neckCollarY) / 240, 0, 1) * Math.PI);
              return [(u - 0.5) * chestBell * breath * 4.8, 0];
            });
          }),
        },
        {
          id: 'body_inner_neck_x',
          paramIds: ['ParamAngleX'],
          keyValues: [[-30, 0, 30]],
          keyforms: [-30, 0, 30].map((axDeg) => {
            const ax = axDeg / 30;
            if (ax === 0) return zeroWarpKf(3, 3);
            return fitCubicBezierGrid((u, v) => {
              const x = b.x + u * b.w;
              const y = b.y + v * b.h;
              if (y >= neckCollarY) return [0, 0];
              const { smoothW, overTab } = evalNeckWeights(y);
              const dx = ax * 6.5 * smoothW - (x - neckBase0X) * overTab * Math.abs(ax) * 0.16;
              return [dx, 0];
            });
          }),
        },
        {
          id: 'body_inner_neck_y',
          paramIds: ['ParamAngleY'],
          keyValues: [[-30, 0, 30]],
          keyforms: [-30, 0, 30].map((ayDeg) => {
            const ay = ayDeg / 30;
            if (ay === 0) return zeroWarpKf(3, 3);
            return fitCubicBezierGrid((_u, v) => {
              const y = b.y + v * b.h;
              if (y >= neckCollarY) return [0, 0];
              const { clampedT } = evalNeckWeights(y);
              return [0, (y - neckBase0Y) * ay * 0.14 * clampedT];
            });
          }),
        },
        {
          id: 'body_inner_neck_z',
          paramIds: ['ParamAngleZ'],
          keyValues: [[-30, 0, 30]],
          keyforms: [-30, 0, 30].map((azDeg) => {
            const azRad = azDeg * DEG_TO_RAD;
            if (azDeg === 0) return zeroWarpKf(3, 3);
            return fitCubicBezierGrid((u, v) => {
              const x = b.x + u * b.w;
              const y = b.y + v * b.h;
              if (y >= neckCollarY) return [0, 0];
              const { smoothW, overTab } = evalNeckWeights(y);
              const localBend = azRad * (0.32 * smoothW + 0.36 * overTab);
              const [rx, ry] = rotate2D(x, y, neckBase0X, neckBase0Y, localBend);
              return [rx - x, ry - y];
            });
          }),
        },
      ],
    });
    setArtMesh({
      partId: 'body_inner',
      parentDeformerId: 'D_body_inner',
      baseDrawOrder: bodyInnerPart.zIndex,
      skinning: buildVerticalSpineSkinning(bodyInnerPart, spinePelvisY, spineWaistY, spineChestY),
      bindings: [],
    });
  }

  const jacketPart = partMap.get('jacket_torso');
  if (jacketPart) {
    const b = cleanRect(jacketPart.bounds);
    addDeformer({
      id: 'D_jacket',
      type: 'warp',
      name: 'Jacket Torso Cloth',
      nameZh: '外套布料变形器',
      parentId: 'D_body_sway',
      bounds: b,
      cols: 3,
      rows: 3,
      interp: 'cubicBezier',
      bindings: [
        {
          id: 'jacket_breath',
          paramIds: ['ParamBreath'],
          keyValues: [[0, 0.5, 1]],
          keyforms: [0, 0.5, 1].map((breath) => {
            if (breath === 0) return zeroWarpKf(3, 3);
            return fitCubicBezierGrid((u, v) => [
              (u - 0.5) * breath * 7.5 * (0.35 + v * 0.65),
              0,
            ]);
          }),
        },
        {
          id: 'jacket_body_x',
          paramIds: ['ParamBodyAngleX'],
          keyValues: [[-15, 0, 15]],
          keyforms: [-15, 0, 15].map((bxDeg) => {
            const bx = bxDeg / 15;
            if (bx === 0) return zeroWarpKf(3, 3);
            return fitCubicBezierGrid((u, v) => {
              const y = b.y + v * b.h;
              const uw = calcUpperW(y);
              const lapel = (u - 0.5) * Math.abs(bx) * 3.5 * (0.35 + v * 0.65);
              const extraParallax = bx * 1.6 * uw;
              return [lapel + extraParallax, 0];
            });
          }),
        },
        {
          id: 'jacket_hem_sway',
          paramIds: ['ParamBagSway'],
          keyValues: [[-1.2, 0, 1.2]],
          keyforms: [-1.2, 0, 1.2].map((sway) => {
            if (sway === 0) return zeroWarpKf(3, 3);
            return fitCubicBezierGrid((_u, v) => [sway * 6.0 * Math.pow(v, 1.5), 0]);
          }),
        },
      ],
    });
    setArtMesh({
      partId: 'jacket_torso',
      parentDeformerId: 'D_jacket',
      baseDrawOrder: jacketPart.zIndex,
      skinning: buildVerticalSpineSkinning(jacketPart, spinePelvisY, spineWaistY, spineChestY),
      bindings: [],
    });
  }

  const hipBagPart = partMap.get('hip_bag_plush');
  if (hipBagPart) {
    const rootX = hipBagPart.pivot[0] * W;
    const rootY = hipBagPart.pivot[1] * H;
    addDeformer({
      id: 'D_hip_bag_rot',
      type: 'rotation',
      name: 'Hip Bag Pivot',
      nameZh: '腰包悬挂旋转器',
      parentId: 'D_spine_pelvis',
      origin: [r3(rootX), r3(rootY)],
      bindings: [
        {
          id: 'hip_bag_rot_sway',
          paramIds: ['ParamBagSway'],
          keyValues: [[-1.2, 0, 1.2]],
          keyforms: [-1.2, 0, 1.2].map((s) => rotKf(0, 0, s * 0.11 * RAD_TO_DEG)),
        },
      ],
    });
    addDeformer({
      id: 'D_hip_bag',
      type: 'warp',
      name: 'Hip Bag & Plush Whip',
      nameZh: '腰包与挂件柔体变形器',
      parentId: 'D_hip_bag_rot',
      bounds: cleanRect(hipBagPart.bounds),
      cols: 3,
      rows: 3,
      interp: 'cubicBezier',
      bindings: [
        {
          id: 'hip_bag_sway',
          paramIds: ['ParamBagSway'],
          keyValues: [[-1.2, 0, 1.2]],
          keyforms: [-1.2, 0, 1.2].map((sway) => {
            if (sway === 0) return zeroWarpKf(3, 3);
            return fitCubicBezierGrid((_u, v) => {
              const pouchW = Math.min(1, v / 0.52);
              const plushW = Math.pow(Math.max(0, (v - 0.45) / 0.55), 1.45);
              return [
                sway * (14 * pouchW + 26 * plushW),
                -Math.abs(sway) * 5.0 * plushW,
              ];
            });
          }),
        },
      ],
    });
    setArtMesh({
      partId: 'hip_bag_plush',
      parentDeformerId: 'D_hip_bag',
      baseDrawOrder: hipBagPart.zIndex,
      pivot: [r3(rootX), r3(rootY)],
      bindings: [],
    });
  }

  const cameraPart = partMap.get('camera_strap');
  if (cameraPart) {
    const rootX = cameraPart.pivot[0] * W;
    const rootY = cameraPart.pivot[1] * H;
    addDeformer({
      id: 'D_camera_strap_rot',
      type: 'rotation',
      name: 'Camera Strap Pivot',
      nameZh: '相机背带旋转器',
      parentId: 'D_spine_chest',
      origin: [r3(rootX), r3(rootY)],
      bindings: [
        {
          id: 'camera_strap_rot_sway',
          paramIds: ['ParamCameraSway'],
          keyValues: [[-1.2, 0, 1.2]],
          keyforms: [-1.2, 0, 1.2].map((s) => rotKf(0, 0, s * 0.065 * RAD_TO_DEG)),
        },
      ],
    });
    addDeformer({
      id: 'D_camera_strap',
      type: 'warp',
      name: 'Camera Strap Pendulum',
      nameZh: '相机背带惯性变形器',
      parentId: 'D_camera_strap_rot',
      bounds: cleanRect(cameraPart.bounds),
      cols: 3,
      rows: 3,
      interp: 'cubicBezier',
      bindings: [
        {
          id: 'camera_strap_sway',
          paramIds: ['ParamCameraSway'],
          keyValues: [[-1.2, 0, 1.2]],
          keyforms: [-1.2, 0, 1.2].map((sway) => {
            if (sway === 0) return zeroWarpKf(3, 3);
            return fitCubicBezierGrid((_u, v) => {
              const camW = Math.pow(v, 1.45);
              return [sway * 22 * camW, -Math.abs(sway) * 4.0 * camW];
            });
          }),
        },
      ],
    });
    setArtMesh({
      partId: 'camera_strap',
      parentDeformerId: 'D_camera_strap',
      baseDrawOrder: cameraPart.zIndex,
      pivot: [r3(rootX), r3(rootY)],
      bindings: [],
    });
  }

  // =========================================================================
  // 3. TRUE 3-SEGMENT ARTICULATED ARM FK TREE (+ LEGACY FALLBACK)
  // =========================================================================

  const compile3SegmentArm = (side: 'R' | 'L', joint: ArmJointRig): void => {
    const isLeft = side === 'L';
    const sideSign = isLeft ? -1 : 1;
    const labelEn = isLeft ? 'Left' : 'Right';
    const labelZh = isLeft ? '左' : '右';
    const armParam: ParamId = isLeft ? 'ParamArmL' : 'ParamArmR';
    const bendParam: ParamId = isLeft ? 'ParamArmLBend' : 'ParamArmRBend';
    const wristParam: ParamId = isLeft ? 'ParamWristL' : 'ParamWristR';
    const handSwingParam: ParamId = isLeft ? 'ParamHandLSwing' : 'ParamHandRSwing';

    const shX = joint.shoulder[0] * W;
    const shY = joint.shoulder[1] * H;
    const elX = joint.elbow[0] * W;
    const elY = joint.elbow[1] * H;
    const wrX = joint.wrist[0] * W;
    const wrY = joint.wrist[1] * H;
    const elbowR = Math.max(24, joint.elbowRadiusPx || 56);

    const uUx = Math.cos(joint.upperAxisAngle);
    const uUy = Math.sin(joint.upperAxisAngle);
    const innerUx = sideSign * -uUy;
    const innerUy = sideSign * uUx;

    const uFx = Math.cos(joint.forearmAxisAngle);
    const uFy = Math.sin(joint.forearmAxisAngle);
    const nFx = -uFy;
    const nFy = uFx;
    const innerFx = sideSign * -uFy;
    const innerFy = sideSign * uFx;

    const upperDefId = `D_arm${side}_upper`;
    const forearmDefId = `D_arm${side}_forearm`;
    const wristDefId = `D_hand${side}_wrist`;

    // Upper Arm Rotation Deformer (shoulder pivot)
    const camTicks = [-1.2, 0, 1.2];
    const camArmTicks = [0, 1];
    const camKeyforms: RotationKeyform[] = [];
    for (const cs of camTicks) {
      for (const ap of camArmTicks) {
        const rad = cs * 0.032 * (1 - ap * 0.55);
        camKeyforms.push(rotKf(0, 0, rad * RAD_TO_DEG));
      }
    }

    addDeformer({
      id: upperDefId,
      type: 'rotation',
      name: `${labelEn} Upper Arm`,
      nameZh: `${labelZh}上臂关节`,
      parentId: 'D_spine_chest',
      origin: [r3(shX), r3(shY)],
      bindings: [
        {
          id: `arm${side}_lift`,
          paramIds: [armParam],
          keyValues: [[-1, 0, 1]],
          keyforms: [-1, 0, 1].map((ap) => {
            const rad = (ap >= 0 ? ap * 1.12 : ap * 0.45) * sideSign;
            return rotKf(0, 0, rad * RAD_TO_DEG);
          }),
        },
        {
          id: `arm${side}_breath`,
          paramIds: ['ParamBreath'],
          keyValues: [[0, 0.5, 1]],
          keyforms: [0, 0.5, 1].map((br) =>
            rotKf(0, 0, (br - 0.5) * 0.042 * sideSign * RAD_TO_DEG)
          ),
        },
        {
          id: `arm${side}_cam_sway`,
          paramIds: ['ParamCameraSway', armParam],
          keyValues: [camTicks, camArmTicks],
          keyforms: camKeyforms,
        },
      ],
    });

    // Forearm Rotation Deformer (elbow pivot, child of upper arm)
    addDeformer({
      id: forearmDefId,
      type: 'rotation',
      name: `${labelEn} Forearm`,
      nameZh: `${labelZh}前臂肘关节`,
      parentId: upperDefId,
      origin: [r3(elX), r3(elY)],
      bindings: [
        {
          id: `arm${side}_bend`,
          paramIds: [bendParam],
          keyValues: [[-1, 0, 1]],
          keyforms: [-1, 0, 1].map((bp) => {
            const rad = (bp >= 0 ? bp * 1.98 : bp * 0.35) * sideSign;
            return rotKf(0, 0, rad * RAD_TO_DEG);
          }),
        },
      ],
    });

    // Wrist Rotation Deformer (wrist pivot, child of forearm)
    const armSupinTicks = [0, 0.2, 0.45, 0.8, 1.0];
    const bendSupinTicks = [0, 0.42, 0.5, 0.59, 0.76, 1.0];

    const evalSupin = (armVal: number, bendVal: number): { supinDrive: number; cosSpin: number } => {
      const highLiftAssist =
        smoothstep(0.62, 0.8, armVal) * smoothstep(0.38, 0.48, bendVal) * 0.28;
      const supinDrive =
        smoothstep(0.42, 0.76, bendVal + highLiftAssist) * smoothstep(0.18, 0.45, armVal);
      return { supinDrive, cosSpin: Math.cos(supinDrive * Math.PI) };
    };

    const wristWaveKfs: RotationKeyform[] = [];
    for (const ap of armSupinTicks) {
      for (const bp of bendSupinTicks) {
        const { supinDrive } = evalSupin(ap, bp);
        const waveExpress = supinDrive * (bp - 0.8) * 0.08 * sideSign;
        wristWaveKfs.push(rotKf(0, 0, waveExpress * RAD_TO_DEG));
      }
    }

    addDeformer({
      id: wristDefId,
      type: 'rotation',
      name: `${labelEn} Wrist`,
      nameZh: `${labelZh}手腕关节`,
      parentId: forearmDefId,
      origin: [r3(wrX), r3(wrY)],
      bindings: [
        {
          id: `hand${side}_swing`,
          paramIds: [handSwingParam],
          keyValues: [[-1, 0, 1]],
          keyforms: [-1, 0, 1].map((hs) => rotKf(0, 0, hs * 0.24 * sideSign * RAD_TO_DEG)),
        },
        {
          id: `hand${side}_wrist_rot`,
          paramIds: [wristParam],
          keyValues: [[-1, 0, 1]],
          keyforms: [-1, 0, 1].map((w) => rotKf(0, 0, w * 40 * sideSign)),
        },
        {
          id: `hand${side}_wave_express`,
          paramIds: [armParam, bendParam],
          keyValues: [armSupinTicks, bendSupinTicks],
          keyforms: wristWaveKfs,
        },
      ],
    });

    // Upper Arm ArtMesh (with inner-elbow sleeve tuck)
    const upperPart = partMap.get(`arm_${side}_upper`);
    if (upperPart) {
      const ub = upperPart.bounds;
      const tuckTicks = [0, 0.35, 0.7, 1.0];
      const tuckKfs: MeshKeyform[] = tuckTicks.map((bp) => {
        if (bp <= 0.35) return {};
        const grid = fitCubicBezierGrid((u, v) => {
          const x = ub.x + u * ub.w;
          const y = ub.y + v * ub.h;
          const dxE = x - elX;
          const dyE = y - elY;
          const distE = Math.hypot(dxE, dyE);
          const innerE = dxE * innerUx + dyE * innerUy;
          if (innerE <= 0 || distE >= elbowR * 1.45) return [0, 0];
          const bendCrease = smoothstep(0.35, 1.0, bp);
          const proxE = 1 - smoothstep(elbowR * 0.15, elbowR * 1.45, distE);
          const innerW = smoothstep(0, elbowR * 0.65, innerE);
          const tuckPx = bendCrease * proxE * innerW * elbowR * 0.16;
          return [-innerUx * tuckPx, -innerUy * tuckPx];
        });
        return { dx: grid.dx, dy: grid.dy };
      });
      setArtMesh({
        partId: upperPart.id,
        parentDeformerId: upperDefId,
        baseDrawOrder: upperPart.zIndex,
        pivot: [r3(shX), r3(shY)],
        bindings: [
          {
            id: `arm${side}_upper_sleeve_tuck`,
            paramIds: [bendParam],
            keyValues: [tuckTicks],
            keyforms: tuckKfs,
            gridCols: 3,
            gridRows: 3,
            interp: 'cubicBezier',
          },
        ],
      });
    }

    // Forearm ArtMesh (with elbow crease softening & outer dome roundness)
    const forearmPart = partMap.get(`arm_${side}_forearm`);
    if (forearmPart) {
      const fb = forearmPart.bounds;
      const creaseTicks = [0, 0.15, 0.6, 1.0];
      const creaseKfs: MeshKeyform[] = creaseTicks.map((bp) => {
        if (bp <= 0.15) return {};
        const grid = fitCubicBezierGrid((u, v) => {
          const x = fb.x + u * fb.w;
          const y = fb.y + v * fb.h;
          const dxE = x - elX;
          const dyE = y - elY;
          const distE = Math.hypot(dxE, dyE);
          if (distE >= elbowR * 1.35) return [0, 0];
          const bendSoft = smoothstep(0.15, 1.0, bp);
          const proxE = 1 - smoothstep(elbowR * 0.12, elbowR * 1.35, distE);
          const alongF = dxE * uFx + dyE * uFy;
          const innerF = dxE * innerFx + dyE * innerFy;
          if (innerF > 0) {
            const inW = smoothstep(0, elbowR * 0.65, innerF);
            const creaseTuck = bendSoft * proxE * inW * elbowR * 0.14;
            return [-innerFx * creaseTuck, -innerFy * creaseTuck];
          }
          const outW =
            smoothstep(0, elbowR * 0.7, -innerF) *
            smoothstep(elbowR * 0.85, -elbowR * 0.15, alongF);
          const domePush = bendSoft * proxE * outW * elbowR * 0.05;
          return [-innerFx * domePush, -innerFy * domePush];
        });
        return { dx: grid.dx, dy: grid.dy };
      });
      setArtMesh({
        partId: forearmPart.id,
        parentDeformerId: forearmDefId,
        baseDrawOrder: forearmPart.zIndex,
        pivot: [r3(elX), r3(elY)],
        bindings: [
          {
            id: `arm${side}_forearm_elbow_crease`,
            paramIds: [bendParam],
            keyValues: [creaseTicks],
            keyforms: creaseKfs,
            gridCols: 3,
            gridRows: 3,
            interp: 'cubicBezier',
          },
        ],
      });
    }

    // Hand ArtMeshes (2.5D wrist-axis supination scale + relaxed/open opacity handoff)
    const relaxedHand = partMap.get(`hand_${side}`);
    const openHand = partMap.get(`hand_${side}_open`);
    const hasOpenHand = Boolean(openHand && openHand.visible);

    const buildHandSupinBinding = (
      part: Live2DPartMeta,
      isOpen: boolean
    ): MeshParamBinding => {
      const hb = part.bounds;
      const keyforms: MeshKeyform[] = [];
      for (const ap of armSupinTicks) {
        for (const bp of bendSupinTicks) {
          const { cosSpin } = evalSupin(ap, bp);
          let perpScale: number;
          let opacity: number;
          if (hasOpenHand) {
            perpScale = isOpen ? Math.max(0.08, -cosSpin) : Math.max(0.08, cosSpin);
            opacity = isOpen
              ? smoothstep(-0.02, 0.16, -cosSpin)
              : smoothstep(-0.02, 0.16, cosSpin);
          } else {
            perpScale = isOpen
              ? 0.08
              : cosSpin >= 0
                ? Math.max(0.08, cosSpin)
                : Math.min(-0.08, cosSpin);
            opacity = isOpen ? 0 : 1;
          }

          // Exact affine perpendicular scale along forearm normal (nFx, nFy) on a 1x1 bilinear grid (4 CPs)
          const grid = sampleBilinearGrid(1, 1, (u, v) => {
            const x = hb.x + u * hb.w;
            const y = hb.y + v * hb.h;
            const perp = (x - wrX) * nFx + (y - wrY) * nFy;
            const delta = (perpScale - 1) * perp;
            return [delta * nFx, delta * nFy];
          });
          keyforms.push({
            dx: grid.dx,
            dy: grid.dy,
            opacity: r4(opacity),
          });
        }
      }
      return {
        id: `hand${side}${isOpen ? '_open' : ''}_supination`,
        paramIds: [armParam, bendParam],
        keyValues: [armSupinTicks, bendSupinTicks],
        keyforms,
        gridCols: 1,
        gridRows: 1,
        interp: 'bilinear',
      };
    };

    if (relaxedHand) {
      setArtMesh({
        partId: relaxedHand.id,
        parentDeformerId: wristDefId,
        baseDrawOrder: relaxedHand.zIndex,
        pivot: [r3(wrX), r3(wrY)],
        bindings: [buildHandSupinBinding(relaxedHand, false)],
      });
    }
    if (openHand) {
      setArtMesh({
        partId: openHand.id,
        parentDeformerId: wristDefId,
        baseDrawOrder: openHand.zIndex,
        pivot: [r3(wrX), r3(wrY)],
        bindings: [buildHandSupinBinding(openHand, true)],
      });
    }
  };

  const compileLegacyArm = (side: 'R' | 'L'): void => {
    const isLeft = side === 'L';
    const sideSign = isLeft ? -1 : 1;
    const labelEn = isLeft ? 'Left' : 'Right';
    const labelZh = isLeft ? '左' : '右';
    const armParam: ParamId = isLeft ? 'ParamArmL' : 'ParamArmR';
    const bendParam: ParamId = isLeft ? 'ParamArmLBend' : 'ParamArmRBend';

    const loweredPart = partMap.get(`arm_${side}`);
    const raisedPart = partMap.get(`arm_${side}_raised`);
    const hasRaised = Boolean(raisedPart && raisedPart.visible);
    const fadeTicks = [0, 0.36, 0.42, 0.45, 0.48, 0.54, 1.0];

    if (loweredPart) {
      const shX = loweredPart.pivot[0] * W;
      const shY = loweredPart.pivot[1] * H;
      const lb = loweredPart.bounds;
      const defId = `D_arm${side}_legacy`;
      const liftTicks = hasRaised ? [-1, 0, 0.55, 1] : [-1, 0, 1];

      addDeformer({
        id: defId,
        type: 'rotation',
        name: `${labelEn} Arm (Legacy)`,
        nameZh: `${labelZh}臂旋转器`,
        parentId: 'D_spine_chest',
        origin: [r3(shX), r3(shY)],
        bindings: [
          {
            id: `arm${side}_legacy_lift`,
            paramIds: [armParam],
            keyValues: [liftTicks],
            keyforms: liftTicks.map((ap) => {
              const rad = hasRaised
                ? ap >= 0
                  ? Math.min(1.06, ap / 0.55) * 0.88
                  : ap * 0.3
                : ap >= 0
                  ? ap * 0.56
                  : ap * 0.3;
              return rotKf(0, 0, rad * sideSign * RAD_TO_DEG);
            }),
          },
          {
            id: `arm${side}_legacy_breath`,
            paramIds: ['ParamBreath'],
            keyValues: [[0, 0.5, 1]],
            keyforms: [0, 0.5, 1].map((br) =>
              rotKf(0, 0, (br - 0.5) * 0.048 * sideSign * RAD_TO_DEG)
            ),
          },
          {
            id: `arm${side}_legacy_cam`,
            paramIds: ['ParamCameraSway'],
            keyValues: [[-1.2, 0, 1.2]],
            keyforms: [-1.2, 0, 1.2].map((cs) => rotKf(0, 0, cs * 0.055 * RAD_TO_DEG)),
          },
        ],
      });

      const elbowY = lb.y + lb.h * 0.46;
      const elbowX = clamp(shX + (isLeft ? 1 : -1) * lb.w * 0.3, lb.x + lb.w * 0.18, lb.x + lb.w * 0.82);
      const maxBendPos = hasRaised ? 1.15 : 1.45;
      const meshBindings: MeshParamBinding[] = [
        {
          id: `arm${side}_legacy_bend`,
          paramIds: [bendParam],
          keyValues: [[-1, 0, 1]],
          keyforms: [-1, 0, 1].map((bp) => {
            if (bp === 0) return {};
            const grid = fitCubicBezierGrid((u, v) => {
              const wBend = smoothstep(0.3, 0.58, v);
              if (wBend <= 0) return [0, 0];
              const x0 = lb.x + u * lb.w;
              const y0 = lb.y + v * lb.h;
              const bendRad = bp >= 0 ? bp * maxBendPos : bp * 0.42;
              const [rx, ry] = rotate2D(x0, y0, elbowX, elbowY, bendRad * sideSign * wBend);
              let dx = rx - x0;
              let dy = ry - y0;
              if (bp > 0) {
                dx += (isLeft ? -1 : 1) * bp * (hasRaised ? 12 : 14) * wBend;
                dy -= bp * 6 * wBend;
              }
              return [dx, dy];
            });
            return { dx: grid.dx, dy: grid.dy };
          }),
          gridCols: 3,
          gridRows: 3,
          interp: 'cubicBezier',
        },
      ];
      if (hasRaised) {
        meshBindings.push({
          id: `arm${side}_legacy_pose_fade`,
          paramIds: [armParam],
          keyValues: [fadeTicks],
          keyforms: fadeTicks.map((ap) => ({ opacity: r4(calcArmPoseFade(ap).loweredVis) })),
        });
      }
      setArtMesh({
        partId: loweredPart.id,
        parentDeformerId: defId,
        baseDrawOrder: loweredPart.zIndex,
        pivot: [r3(shX), r3(shY)],
        bindings: meshBindings,
      });
    }

    if (raisedPart) {
      const shX = raisedPart.pivot[0] * W;
      const shY = raisedPart.pivot[1] * H;
      const rb = raisedPart.bounds;
      const defId = `D_arm${side}_raised_legacy`;
      const sweepTicks = [0, 0.36, 0.45, 0.65, 0.84, 1.0];

      addDeformer({
        id: defId,
        type: 'rotation',
        name: `${labelEn} Raised Arm (Legacy)`,
        nameZh: `${labelZh}抬臂旋转器`,
        parentId: 'D_spine_chest',
        origin: [r3(shX), r3(shY)],
        bindings: [
          {
            id: `arm${side}_raised_sweep`,
            paramIds: [armParam],
            keyValues: [sweepTicks],
            keyforms: sweepTicks.map((ap) => {
              const liftT = clamp((ap - 0.36) / 0.64, 0, 1);
              const liftInRad = -0.68 + 0.74 * (1 - Math.pow(1 - liftT, 1.42));
              const cheerPop = Math.max(0, ap - 0.84) * 0.12;
              return rotKf(0, 0, liftInRad * sideSign * RAD_TO_DEG, 1, 1 + cheerPop);
            }),
          },
          {
            id: `arm${side}_raised_breath`,
            paramIds: ['ParamBreath'],
            keyValues: [[0, 0.5, 1]],
            keyforms: [0, 0.5, 1].map((br) =>
              rotKf(0, 0, (br - 0.5) * 0.032 * sideSign * RAD_TO_DEG)
            ),
          },
        ],
      });

      const wavePivotX = rb.x + rb.w * (isLeft ? 0.48 : 0.52);
      const wavePivotY = rb.y + rb.h * 0.78;
      setArtMesh({
        partId: raisedPart.id,
        parentDeformerId: defId,
        baseDrawOrder: raisedPart.zIndex,
        pivot: [r3(shX), r3(shY)],
        bindings: [
          {
            id: `arm${side}_raised_wave`,
            paramIds: [bendParam],
            keyValues: [[-1, 0.68, 1]],
            keyforms: [-1, 0.68, 1].map((bp) => {
              if (Math.abs(bp - 0.68) < 1e-4) return {};
              const grid = fitCubicBezierGrid((u, v) => {
                const outerMask = isLeft ? smoothstep(0.28, 0.56, u) : smoothstep(0.72, 0.44, u);
                const waveW = smoothstep(0.84, 0.32, v) * outerMask;
                if (waveW <= 0.001) return [0, 0];
                const x0 = rb.x + u * rb.w;
                const y0 = rb.y + v * rb.h;
                const waveAngle = (bp - 0.68) * 0.44 * sideSign * waveW;
                const [rx, ry] = rotate2D(x0, y0, wavePivotX, wavePivotY, waveAngle);
                return [rx - x0, ry - y0];
              });
              return { dx: grid.dx, dy: grid.dy };
            }),
            gridCols: 3,
            gridRows: 3,
            interp: 'cubicBezier',
          },
          {
            id: `arm${side}_raised_fade`,
            paramIds: [armParam],
            keyValues: [fadeTicks],
            keyforms: fadeTicks.map((ap) => ({
              opacity: r4(hasRaised ? calcArmPoseFade(ap).raisedVis : 0),
            })),
          },
        ],
      });
    }
  };

  for (const side of ['R', 'L'] as const) {
    const joint = manifest.armJoints?.[side];
    const has3SegParts =
      partMap.has(`arm_${side}_upper`) ||
      partMap.has(`arm_${side}_forearm`) ||
      partMap.has(`hand_${side}`);
    if (joint && has3SegParts) {
      compile3SegmentArm(side, joint);
    }
    if (partMap.has(`arm_${side}`) || partMap.has(`arm_${side}_raised`)) {
      compileLegacyArm(side);
    }
  }

  // =========================================================================
  // 4. NECK & HEAD 9-AXIS SPHERICAL DEFORMER TREE (under D_spine_chest)
  // =========================================================================

  const neckVecY0 = headBase0Y - neckBase0Y;

  addDeformer({
    id: 'D_neck',
    type: 'rotation',
    name: 'Neck Pivot',
    nameZh: '颈部旋转器',
    parentId: 'D_spine_chest',
    origin: [r3(neckBase0X), r3(neckBase0Y)],
    bindings: [
      {
        id: 'neck_angle_z',
        paramIds: ['ParamAngleZ'],
        keyValues: [[-30, 0, 30]],
        keyforms: [-30, 0, 30].map((az) => rotKf(0, 0, 0.32 * az)),
      },
      {
        id: 'neck_angle_x',
        paramIds: ['ParamAngleX'],
        keyValues: [[-30, 0, 30]],
        keyforms: [-30, 0, 30].map((axDeg) => rotKf((axDeg / 30) * 6.5, 0, 0)),
      },
      {
        id: 'neck_angle_y',
        paramIds: ['ParamAngleY'],
        keyValues: [[-30, 0, 30]],
        keyforms: [-30, 0, 30].map((ayDeg) => {
          const ay = ayDeg / 30;
          // Splits the 14% neck length change into 10% pivot translation + 4% neck stretch
          // so D_head_rot lands at the exact liveHeadPivotY with minimal child shear.
          return rotKf(0, neckVecY0 * ay * 0.1, 0, 1, 1 + ay * 0.04);
        }),
      },
    ],
  });

  const neckShadowPart = partMap.get('neck_shadow');
  if (neckShadowPart) {
    setArtMesh({
      partId: 'neck_shadow',
      parentDeformerId: 'D_neck',
      baseDrawOrder: neckShadowPart.zIndex,
      pivot: [r3(neckBase0X), r3(neckBase0Y)],
      bindings: [
        {
          id: 'neck_shadow_y',
          paramIds: ['ParamAngleY'],
          keyValues: [[-30, 0, 30]],
          keyforms: [-30, 0, 30].map((ayDeg) => {
            const ay = ayDeg / 30;
            return {
              ty: r3(-ay * 4.5),
              scaleY: r4(1 + ay * 0.1),
              opacity: r4(clamp(0.72 - ay * 0.35, 0.35, 1.0)),
            };
          }),
        },
        {
          id: 'neck_shadow_x',
          paramIds: ['ParamAngleX'],
          keyValues: [[-30, 0, 30]],
          keyforms: [-30, 0, 30].map((axDeg) => ({ tx: r3((axDeg / 30) * 4.5) })),
        },
      ],
    });
  }

  addDeformer({
    id: 'D_head_rot',
    type: 'rotation',
    name: 'Head Rotation Pivot',
    nameZh: '头部旋转器',
    parentId: 'D_neck',
    origin: [r3(headBase0X), r3(headBase0Y)],
    bindings: [
      {
        id: 'head_angle_z',
        paramIds: ['ParamAngleZ'],
        keyValues: [[-30, 0, 30]],
        keyforms: [-30, 0, 30].map((az) => rotKf(0, 0, 0.68 * az)),
      },
      {
        id: 'head_neck_scale_comp',
        paramIds: ['ParamAngleY'],
        keyValues: [[-30, 0, 30]],
        keyforms: [-30, 0, 30].map((ayDeg) => {
          const ay = ayDeg / 30;
          return rotKf(0, 0, 0, 1, 1 / (1 + ay * 0.04));
        }),
      },
    ],
  });

  // --- 4A. Back Hair: D_back_hair_9axis -> D_back_hair_phys ---
  const backHairPart = partMap.get('back_hair');
  if (backHairPart) {
    const bhBounds = cleanRect(backHairPart.bounds);
    const backHairLenRatio = clamp((bhBounds.h - 180) / 420, 0, 1);

    addDeformer({
      id: 'D_back_hair_9axis',
      type: 'warp',
      name: 'Back Hair 9-Axis Spherical',
      nameZh: '后发九轴球面变形器',
      parentId: 'D_head_rot',
      bounds: bhBounds,
      cols: 3,
      rows: 3,
      interp: 'cubicBezier',
      bindings: [
        makeHead9AxisBinding(
          'back_hair_9axis',
          bhBounds,
          3,
          3,
          'cubicBezier',
          (x0, y0, u, v, ax, ay) => {
            const axAbs = Math.abs(ax);
            const crownW = 1 - smoothstep(0.06, 0.42, v);
            const parallaxX = 0.58 * crownW - 0.24 * (1 - crownW);
            const parallaxY = 0.54 * crownW - 0.16 * (1 - crownW);

            let rx = x0 - headBase0X + ax * 14.5 * parallaxX;
            let ry = y0 - headBase0Y - ay * 10.5 * parallaxY;

            const sideU = (u - 0.5) * 2;
            const trailingSide =
              axAbs > 0.001 ? smoothstep(0.05, 0.85, sideU * (ax >= 0 ? 1 : -1)) : 0;
            const midBandW = Math.exp(-Math.pow((v - 0.32) / 0.24, 2));
            const dirScaleX =
              trailingSide > 0
                ? 1 - axAbs * (0.05 + (0.14 + 0.1 * midBandW) * trailingSide)
                : 1 + axAbs * 0.045 * (1 - crownW) - axAbs * 0.05 * crownW;
            rx *= dirScaleX;
            ry *= 1 - Math.abs(ay) * (0.04 * crownW);

            // Four-corner AngleX * AngleY diagonal compensation
            ry += ay * axAbs * 5.5 * (1 - crownW);
            if (ay < 0) rx *= 1 + -ay * 0.035 * crownW;

            return [headBase0X + rx - x0, headBase0Y + ry - y0];
          }
        ),
      ],
    });

    addDeformer({
      id: 'D_back_hair_phys',
      type: 'warp',
      name: 'Back Hair Physics & Gravity',
      nameZh: '后发物理与重力悬垂',
      parentId: 'D_back_hair_9axis',
      bounds: bhBounds,
      cols: 3,
      rows: 3,
      interp: 'cubicBezier',
      bindings: [
        {
          id: 'back_hair_phys1',
          paramIds: ['ParamHairBack1'],
          keyValues: [[-1.2, 0, 1.2]],
          keyforms: [-1.2, 0, 1.2].map((s) => {
            if (s === 0) return zeroWarpKf(3, 3);
            const swayAmp = 26 + backHairLenRatio * 18;
            const flareAmp = 10 + backHairLenRatio * 6;
            const liftAmp = 4.5 + backHairLenRatio * 2.5;
            return fitCubicBezierGrid((u, v) => {
              // Keep top crown (v <= 0.14) locked to the skull so back hair never peeks above bangs
              const w = smoothstep(0.14, 0.88, v);
              const sideSpread = (u - 0.5) * 2;
              return [
                s * swayAmp * w + Math.abs(s) * sideSpread * flareAmp * w * 0.5,
                -Math.abs(s) * liftAmp * w,
              ];
            });
          }),
        },
        {
          id: 'back_hair_phys2',
          paramIds: ['ParamHairBack2'],
          keyValues: [[-1.2, 0, 1.2]],
          keyforms: [-1.2, 0, 1.2].map((s) => {
            if (s === 0) return zeroWarpKf(3, 3);
            const tipAmp = 38 + backHairLenRatio * 24;
            const flareAmp = 14 + backHairLenRatio * 8;
            const liftAmp = 7.5 + backHairLenRatio * 4.0;
            return fitCubicBezierGrid((u, v) => {
              const w = Math.pow(smoothstep(0.26, 1.0, v), 1.35);
              const sideSpread = (u - 0.5) * 2;
              return [
                s * tipAmp * w + Math.abs(s) * sideSpread * flareAmp * w * 0.5,
                -Math.abs(s) * liftAmp * w,
              ];
            });
          }),
        },
        {
          id: 'back_hair_breath',
          paramIds: ['ParamBreath'],
          keyValues: [[0, 0.5, 1]],
          keyforms: [0, 0.5, 1].map((br) => {
            if (br === 0) return zeroWarpKf(3, 3);
            const spread = br * 5.0;
            const dx = new Array<number>(16).fill(0);
            const dy = new Array<number>(16).fill(0);
            for (let c = 0; c < 4; c++) {
              const side = (c - 1.5) / 1.5;
              dx[8 + c] = r3(side * spread * 0.45);
              dx[12 + c] = r3(side * spread);
            }
            return { dx, dy };
          }),
        },
        {
          id: 'back_hair_jump_flare',
          paramIds: ['ParamBodyOffsetY'],
          keyValues: [[-1, 0, 1]],
          keyforms: [-1, 0, 1].map((oy) => {
            if (oy === 0) return zeroWarpKf(3, 3);
            return fitCubicBezierGrid((u, v) => {
              const x0 = bhBounds.x + u * bhBounds.w;
              const hangW = smoothstep(0.24, 0.72, v);
              const flareX =
                oy > 0
                  ? (x0 - headBase0X) * oy * 0.028 * hangW * (0.35 + backHairLenRatio * 0.65)
                  : 0;
              const dropY = oy * 10.0 * hangW * (0.4 + backHairLenRatio * 0.6);
              return [flareX, dropY];
            });
          }),
        },
        {
          id: 'back_hair_gravity_z',
          paramIds: ['ParamAngleZ'],
          keyValues: [[-30, 0, 30]],
          keyforms: [-30, 0, 30].map((azDeg) => {
            if (azDeg === 0) return zeroWarpKf(3, 3);
            const azRad = azDeg * DEG_TO_RAD;
            // Short hair (bob) stays mostly rigid with the skull and only drapes softly at the tips;
            // long hair keeps the upper crown locked (v < 0.42) and drapes below the neck/shoulders.
            const vStart = 0.48 - backHairLenRatio * 0.10; // 0.48 (short) .. 0.38 (long)
            const vEnd = 0.92 - backHairLenRatio * 0.06;   // 0.92 (short) .. 0.86 (long)
            const drapeStrength = 0.16 + backHairLenRatio * 0.36; // 0.16 (short) .. 0.52 (long)
            const swayShift = 1.5 + backHairLenRatio * 3.5;
            return fitCubicBezierGrid((u, v) => {
              const x0 = bhBounds.x + u * bhBounds.w;
              const y0 = bhBounds.y + v * bhBounds.h;
              const hangW = smoothstep(vStart, vEnd, v);
              const counterRoll = -azRad * hangW * drapeStrength;
              const [rx, ry] = rotate2D(x0, y0, headBase0X, headBase0Y, counterRoll);
              return [rx - x0 - Math.sin(azRad) * swayShift * hangW, ry - y0];
            });
          }),
        },
      ],
    });

    setArtMesh({
      partId: 'back_hair',
      parentDeformerId: 'D_back_hair_phys',
      baseDrawOrder: backHairPart.zIndex,
      bindings: [],
    });
  }

  // --- 4B. Face & Nose: D_face_9axis -> D_face_expr ---
  const facePart = partMap.get('face_base');
  const nosePart = partMap.get('nose');
  if (facePart || nosePart) {
    const faceBounds = cleanRect(facePart ? facePart.bounds : nosePart!.bounds);
    const evalFace9Axis = (
      x: number,
      y: number,
      _u: number,
      v: number,
      ax: number,
      ay: number
    ): [number, number] => {
      const chinLock = 1 - Math.pow(Math.max(0, (v - 0.58) / 0.42), 1.5) * 0.68;
      return headParallaxDelta(x, y, ax, ay, 0.42 * chinLock, 0.36 * chinLock, 0.055);
    };

    addDeformer({
      id: 'D_face_9axis',
      type: 'warp',
      name: 'Face 9-Axis Spherical',
      nameZh: '脸部九轴球面变形器',
      parentId: 'D_head_rot',
      bounds: faceBounds,
      cols: 3,
      rows: 3,
      interp: 'cubicBezier',
      bindings: [
        makeHead9AxisBinding('face_9axis', faceBounds, 3, 3, 'cubicBezier', evalFace9Axis),
      ],
    });

    addDeformer({
      id: 'D_face_expr',
      type: 'warp',
      name: 'Face Cheek & Jaw Expression',
      nameZh: '脸颊鼓腮与下颌变形器',
      parentId: 'D_face_9axis',
      bounds: faceBounds,
      cols: 3,
      rows: 3,
      interp: 'cubicBezier',
      bindings: [
        {
          id: 'face_cheek_puff',
          paramIds: ['ParamCheekPuff'],
          keyValues: [[0, 1]],
          keyforms: [0, 1].map((puff) => {
            if (puff === 0) return zeroWarpKf(3, 3);
            const dx = new Array<number>(16).fill(0);
            const dy = new Array<number>(16).fill(0);
            const puffX = puff * 12.0;
            dx[8] = r3(-puffX);
            dx[9] = r3(-puffX * 0.3);
            dx[10] = r3(puffX * 0.3);
            dx[11] = r3(puffX);
            dy[8] = r3(puff * 2.5);
            dy[11] = r3(puff * 2.5);
            dx[12] = r3(-puffX * 0.4);
            dx[15] = r3(puffX * 0.4);
            return { dx, dy };
          }),
        },
        {
          id: 'face_jaw_drop',
          paramIds: ['ParamMouthOpenY'],
          keyValues: [[0, 1]],
          keyforms: [0, 1].map((open) => {
            if (open === 0) return zeroWarpKf(3, 3);
            const dx = new Array<number>(16).fill(0);
            const dy = new Array<number>(16).fill(0);
            dy[13] = r3(open * 5.8);
            dy[14] = r3(open * 5.8);
            return { dx, dy };
          }),
        },
        {
          id: 'face_turn_cheek',
          paramIds: ['ParamAngleX'],
          keyValues: [[-30, 0, 30]],
          keyforms: [-30, 0, 30].map((axDeg) => {
            const ax = axDeg / 30;
            if (ax === 0) return zeroWarpKf(3, 3);
            const dx = new Array<number>(16).fill(0);
            const dy = new Array<number>(16).fill(0);
            const tc = ax * 6.2;
            dx[8] = r3(tc * 0.65);
            dx[9] = r3(tc);
            dx[10] = r3(tc);
            dx[11] = r3(tc * 0.65);
            dx[12] = r3(tc * 0.22);
            dx[13] = r3(tc * 0.18);
            dx[14] = r3(tc * 0.18);
            dx[15] = r3(tc * 0.22);
            return { dx, dy };
          }),
        },
      ],
    });

    if (facePart) {
      setArtMesh({
        partId: 'face_base',
        parentDeformerId: 'D_face_expr',
        baseDrawOrder: facePart.zIndex,
        bindings: [
          {
            id: 'face_cheek_blush',
            paramIds: ['ParamCheek'],
            keyValues: [[0, 1]],
            keyforms: [{ cheekBlush: 0 }, { cheekBlush: 1 }],
          },
        ],
      });
    }

    if (nosePart) {
      const nb = nosePart.bounds;
      const ncx = nb.x + nb.w * 0.5;
      const ncy = nb.y + nb.h * 0.5;
      const nu = clamp((ncx - faceBounds.x) / faceBounds.w, 0, 1);
      const nv = clamp((ncy - faceBounds.y) / faceBounds.h, 0, 1);
      const noseTicks = [-30, 0, 30];
      const noseKfs: MeshKeyform[] = [];
      for (const axDeg of noseTicks) {
        const ax = axDeg / 30;
        for (const ayDeg of noseTicks) {
          const ay = ayDeg / 30;
          if (axDeg === 0 && ayDeg === 0) {
            noseKfs.push({});
            continue;
          }
          const [wantX, wantY] = headParallaxDelta(ncx, ncy, ax, ay, 0.88, 0.78, 0.04);
          const [baseX, baseY] = evalFace9Axis(ncx, ncy, nu, nv, ax, ay);
          noseKfs.push({
            tx: r3(wantX - baseX),
            ty: r3(wantY - baseY),
          });
        }
      }
      setArtMesh({
        partId: 'nose',
        parentDeformerId: 'D_face_9axis',
        baseDrawOrder: nosePart.zIndex,
        bindings: [
          {
            id: 'nose_high_parallax',
            paramIds: ['ParamAngleX', 'ParamAngleY'],
            keyValues: [noseTicks, noseTicks],
            keyforms: noseKfs,
          },
        ],
      });
    }
  }

  // --- 4C. Human Ears, Kemono Ears, Earrings, Hairpins & Ribbons ---
  const earParts = [partMap.get('ear_R'), partMap.get('ear_L')].filter(
    (p): p is Live2DPartMeta => Boolean(p)
  );
  if (earParts.length > 0) {
    const earsBounds = unionRects(
      earParts.map((p) => p.bounds),
      earParts[0].bounds,
      2
    );
    addDeformer({
      id: 'D_ears_9axis',
      type: 'warp',
      name: 'Ears 9-Axis Rear Parallax',
      nameZh: '人耳九轴反视差变形器',
      parentId: 'D_head_rot',
      bounds: earsBounds,
      cols: 3,
      rows: 3,
      interp: 'cubicBezier',
      bindings: [
        makeHead9AxisBinding('ears_9axis', earsBounds, 3, 3, 'cubicBezier', (x, y, _u, _v, ax, ay) =>
          headParallaxDelta(x, y, ax, ay, -0.32, -0.18, 0.04)
        ),
      ],
    });

    for (const ear of earParts) {
      const isLeft = ear.id === 'ear_L';
      const sideSign = isLeft ? 1 : -1;
      const epX = ear.pivot[0] * W;
      const epY = ear.pivot[1] * H;
      const earDrawOrderBinding: MeshParamBinding = isLeft
        ? {
            id: `${ear.id}_draw_order`,
            paramIds: ['ParamAngleX'],
            keyValues: [[-30, -14, 0, 6, 14, 30]],
            keyforms: [
              { drawOrderOffset: 1 },
              { drawOrderOffset: 1 },
              { drawOrderOffset: 0 },
              { drawOrderOffset: 0 },
              { drawOrderOffset: -6 },
              { drawOrderOffset: -6 },
            ],
          }
        : {
            id: `${ear.id}_draw_order`,
            paramIds: ['ParamAngleX'],
            keyValues: [[-30, -14, -6, 0, 14, 30]],
            keyforms: [
              { drawOrderOffset: -6 },
              { drawOrderOffset: -6 },
              { drawOrderOffset: 0 },
              { drawOrderOffset: 0 },
              { drawOrderOffset: 1 },
              { drawOrderOffset: 1 },
            ],
          };
      setArtMesh({
        partId: ear.id,
        parentDeformerId: 'D_ears_9axis',
        baseDrawOrder: ear.zIndex,
        pivot: [r3(epX), r3(epY)],
        bindings: [
          {
            id: `${ear.id}_foreshorten`,
            paramIds: ['ParamAngleX'],
            keyValues: [[-30, 0, 30]],
            keyforms: [-30, 0, 30].map((axDeg) => {
              const ax = axDeg / 30;
              return { scaleX: r4(Math.max(0.62, 1 - ax * sideSign * 0.2)) };
            }),
          },
          earDrawOrderBinding,
        ],
      });
    }
  }

  for (const side of ['L', 'R'] as const) {
    const kemonoPart = partMap.get(`kemono_ear_${side}`);
    if (!kemonoPart) continue;
    const isLeft = side === 'L';
    const sideFactor = isLeft ? 1 : -1;
    const kb = cleanRect(kemonoPart.bounds);
    const epX = kemonoPart.pivot[0] * W;
    const epY = kemonoPart.pivot[1] * H;

    addDeformer({
      id: `D_kemono_${side}`,
      type: 'warp',
      name: `${isLeft ? 'Left' : 'Right'} Kemono Ear 9-Axis`,
      nameZh: `${isLeft ? '左' : '右'}兽耳九轴变形器`,
      parentId: 'D_head_rot',
      bounds: kb,
      cols: 2,
      rows: 2,
      interp: 'bilinear',
      bindings: [
        makeHead9AxisBinding(`kemono_${side}_9axis`, kb, 2, 2, 'bilinear', (x0, y0, _u, _v, ax, ay) => {
          const x1 = epX + (x0 - epX) * (1 - ax * sideFactor * 0.14);
          const y1 = epY + (y0 - epY) * (1 - ay * 0.07);
          const [hx, hy] = headParallaxDelta(x1, y1, ax, ay, -0.08, 0.12, 0.05);
          return [x1 + hx - x0, y1 + hy - y0];
        }),
      ],
    });

    addDeformer({
      id: `D_kemono_${side}_rot`,
      type: 'rotation',
      name: `${isLeft ? 'Left' : 'Right'} Kemono Ear Bounce`,
      nameZh: `${isLeft ? '左' : '右'}兽耳弹性旋转器`,
      parentId: `D_kemono_${side}`,
      origin: [r3(epX), r3(epY)],
      bindings: [
        {
          id: `kemono_${side}_bounce`,
          paramIds: ['ParamKemonoEarBounce'],
          keyValues: [[-1.2, 0, 1.2]],
          keyforms: [-1.2, 0, 1.2].map((b) =>
            rotKf(0, 0, b * 0.2 * sideFactor * RAD_TO_DEG, 1, 1 + b * 0.06)
          ),
        },
        {
          id: `kemono_${side}_smile_L`,
          paramIds: ['ParamEyeLSmile'],
          keyValues: [[0, 1]],
          keyforms: [0, 1].map((s) => rotKf(0, 0, s * 0.07 * sideFactor * RAD_TO_DEG)),
        },
        {
          id: `kemono_${side}_smile_R`,
          paramIds: ['ParamEyeRSmile'],
          keyValues: [[0, 1]],
          keyforms: [0, 1].map((s) => rotKf(0, 0, s * 0.07 * sideFactor * RAD_TO_DEG)),
        },
      ],
    });

    setArtMesh({
      partId: kemonoPart.id,
      parentDeformerId: `D_kemono_${side}_rot`,
      baseDrawOrder: kemonoPart.zIndex,
      pivot: [r3(epX), r3(epY)],
      bindings: [],
    });
  }

  for (const side of ['R', 'L'] as const) {
    const earringPart = partMap.get(`earring_${side}`);
    if (!earringPart) continue;
    const isLeft = side === 'L';
    const eb = cleanRect(earringPart.bounds);
    const rx = earringPart.pivot[0] * W;
    const ry = earringPart.pivot[1] * H;

    addDeformer({
      id: `D_earring_${side}_9axis`,
      type: 'warp',
      name: `${isLeft ? 'Left' : 'Right'} Earring 9-Axis`,
      nameZh: `${isLeft ? '左' : '右'}耳饰九轴变形器`,
      parentId: 'D_head_rot',
      bounds: eb,
      cols: 2,
      rows: 2,
      interp: 'bilinear',
      bindings: [
        makeHead9AxisBinding(`earring_${side}_9axis`, eb, 2, 2, 'bilinear', (x, y, _u, _v, ax, ay) =>
          headParallaxDelta(x, y, ax, ay, 0.55, 0.45, 0.05)
        ),
      ],
    });

    addDeformer({
      id: `D_earring_${side}`,
      type: 'rotation',
      name: `${isLeft ? 'Left' : 'Right'} Earring Pendulum`,
      nameZh: `${isLeft ? '左' : '右'}耳饰摆锤旋转器`,
      parentId: `D_earring_${side}_9axis`,
      origin: [r3(rx), r3(ry)],
      bindings: [
        {
          id: `earring_${side}_sway`,
          paramIds: ['ParamEarringSway'],
          keyValues: [[-1.2, 0, 1.2]],
          keyforms: [-1.2, 0, 1.2].map((s) => rotKf(0, 0, s * 0.34 * RAD_TO_DEG)),
        },
        {
          id: `earring_${side}_gravity_z`,
          paramIds: ['ParamAngleZ'],
          keyValues: [[-30, 0, 30]],
          keyforms: [-30, 0, 30].map((az) => rotKf(0, 0, -az * 0.4)),
        },
      ],
    });

    setArtMesh({
      partId: earringPart.id,
      parentDeformerId: `D_earring_${side}`,
      baseDrawOrder: earringPart.zIndex,
      pivot: [r3(rx), r3(ry)],
      bindings: [],
    });
  }

  for (const prefix of ['hairpin', 'hair_ribbon'] as const) {
    for (const side of ['R', 'L'] as const) {
      const accPart = partMap.get(`${prefix}_${side}`);
      if (!accPart) continue;
      const isLeft = side === 'L';
      const isRibbon = prefix === 'hair_ribbon';
      const ab = cleanRect(accPart.bounds);
      const rx = accPart.pivot[0] * W;
      const ry = accPart.pivot[1] * H;
      const pX = isRibbon ? 0.68 : 0.9;
      const pY = isRibbon ? 0.65 : 0.84;

      addDeformer({
        id: `D_${prefix}_${side}_9axis`,
        type: 'warp',
        name: `${isLeft ? 'Left' : 'Right'} ${isRibbon ? 'Hair Ribbon' : 'Hairpin'} 9-Axis`,
        nameZh: `${isLeft ? '左' : '右'}${isRibbon ? '发带' : '发饰'}九轴变形器`,
        parentId: 'D_head_rot',
        bounds: ab,
        cols: 2,
        rows: 2,
        interp: 'bilinear',
        bindings: [
          makeHead9AxisBinding(`${prefix}_${side}_9axis`, ab, 2, 2, 'bilinear', (x, y, _u, _v, ax, ay) =>
            headParallaxDelta(x, y, ax, ay, pX, pY, 0.05)
          ),
        ],
      });

      addDeformer({
        id: `D_${prefix}_${side}`,
        type: 'rotation',
        name: `${isLeft ? 'Left' : 'Right'} ${isRibbon ? 'Hair Ribbon' : 'Hairpin'} Sway`,
        nameZh: `${isLeft ? '左' : '右'}${isRibbon ? '发带' : '发饰'}微摆旋转器`,
        parentId: `D_${prefix}_${side}_9axis`,
        origin: [r3(rx), r3(ry)],
        bindings: [
          {
            id: `${prefix}_${side}_sway`,
            paramIds: [isRibbon ? 'ParamHairSide1' : 'ParamHairFront'],
            keyValues: [[-1.2, 0, 1.2]],
            keyforms: [-1.2, 0, 1.2].map((v) =>
              rotKf(0, 0, v * (isRibbon ? 0.12 : 0.06) * RAD_TO_DEG)
            ),
          },
        ],
      });

      setArtMesh({
        partId: accPart.id,
        parentDeformerId: `D_${prefix}_${side}`,
        baseDrawOrder: accPart.zIndex,
        pivot: [r3(rx), r3(ry)],
        bindings: [],
      });
    }
  }

  for (const hgId of ['headgear_front', 'headgear_back'] as const) {
    const hgPart = partMap.get(hgId);
    if (!hgPart) continue;
    const isFront = hgId === 'headgear_front';
    const hb = cleanRect(hgPart.bounds);
    const rx = hgPart.pivot[0] * W;
    const ry = hgPart.pivot[1] * H;
    const pX = isFront ? 0.86 : 0.25;
    const pY = isFront ? 0.82 : 0.3;

    addDeformer({
      id: `D_${hgId}_9axis`,
      type: 'warp',
      name: isFront ? 'Front Headgear / Hat / Halo 9-Axis' : 'Back Headgear 9-Axis',
      nameZh: isFront ? '前置头饰/帽子/光环九轴变形器' : '后置头饰九轴变形器',
      parentId: 'D_head_rot',
      bounds: hb,
      cols: 2,
      rows: 2,
      interp: 'bilinear',
      bindings: [
        makeHead9AxisBinding(`${hgId}_9axis`, hb, 2, 2, 'bilinear', (x, y, _u, _v, ax, ay) =>
          headParallaxDelta(x, y, ax, ay, pX, pY, 0.045)
        ),
      ],
    });

    addDeformer({
      id: `D_${hgId}`,
      type: 'rotation',
      name: isFront ? 'Front Headgear Sway' : 'Back Headgear Sway',
      nameZh: isFront ? '前置头饰随动旋转器' : '后置头饰随动旋转器',
      parentId: `D_${hgId}_9axis`,
      origin: [r3(rx), r3(ry)],
      bindings: [
        {
          id: `${hgId}_sway`,
          paramIds: ['ParamHairFront'],
          keyValues: [[-1.2, 0, 1.2]],
          keyforms: [-1.2, 0, 1.2].map((v) => rotKf(0, 0, v * 0.035 * RAD_TO_DEG)),
        },
      ],
    });

    setArtMesh({
      partId: hgPart.id,
      parentDeformerId: `D_${hgId}`,
      baseDrawOrder: hgPart.zIndex,
      pivot: [r3(rx), r3(ry)],
      bindings: [],
    });
  }

  // --- 4D. Eyes: D_eyes_9axis -> D_eye_L / D_eye_R -> Eye ArtMeshes ---
  const eyePartsAll = manifest.parts.filter((p) => p.id.startsWith('eye_'));
  if (eyePartsAll.length > 0) {
    const eyesBounds = unionRects(
      eyePartsAll.map((p) => p.bounds),
      eyePartsAll[0].bounds,
      4
    );
    addDeformer({
      id: 'D_eyes_9axis',
      type: 'warp',
      name: 'Eyes 9-Axis Spherical',
      nameZh: '眼部九轴球面变形器',
      parentId: 'D_head_rot',
      bounds: eyesBounds,
      cols: 2,
      rows: 2,
      interp: 'bilinear',
      bindings: [
        makeHead9AxisBinding('eyes_9axis', eyesBounds, 2, 2, 'bilinear', (x, y, _u, _v, ax, ay) =>
          headParallaxDelta(x, y, ax, ay, 0.73, 0.69, 0.05)
        ),
      ],
    });

    const sparkleBindings = (idPrefix: string): MeshParamBinding[] => [
      {
        id: `${idPrefix}_sparkle_base`,
        paramIds: [],
        keyValues: [],
        keyforms: [{ sparkleBoost: 0.65 }],
      },
      {
        id: `${idPrefix}_sparkle_smileL`,
        paramIds: ['ParamEyeLSmile'],
        keyValues: [[0, 1]],
        keyforms: [{ sparkleBoost: 0 }, { sparkleBoost: 0.32 }],
      },
      {
        id: `${idPrefix}_sparkle_smileR`,
        paramIds: ['ParamEyeRSmile'],
        keyValues: [[0, 1]],
        keyforms: [{ sparkleBoost: 0 }, { sparkleBoost: 0.32 }],
      },
      {
        id: `${idPrefix}_sparkle_starry`,
        paramIds: ['ParamEyeStarry'],
        keyValues: [[0, 1]],
        keyforms: [{ sparkleBoost: 0 }, { sparkleBoost: 0.4 }],
      },
    ];

    for (const side of ['L', 'R'] as const) {
      const isLeft = side === 'L';
      const sideSign = isLeft ? 1 : -1;
      const openParam: ParamId = isLeft ? 'ParamEyeLOpen' : 'ParamEyeROpen';
      const smileParam: ParamId = isLeft ? 'ParamEyeLSmile' : 'ParamEyeRSmile';

      const sclera = partMap.get(`eye_${side}_sclera`);
      const iris = partMap.get(`eye_${side}_iris`);
      const hlMain = partMap.get(`eye_${side}_highlight_main`);
      const hlSub = partMap.get(`eye_${side}_highlight_sub`);
      const starry = partMap.get(`eye_${side}_starry`);
      const lashUpper = partMap.get(`eye_${side}_lashes_upper`);
      const lashLower = partMap.get(`eye_${side}_lashes_lower`);
      const eyeClosed = partMap.get(`eye_${side}_closed`);

      const sideEyeParts = [sclera, iris, hlMain, hlSub, starry, lashUpper, lashLower, eyeClosed].filter(
        (p): p is Live2DPartMeta => Boolean(p)
      );
      if (sideEyeParts.length === 0) continue;

      const eyeCenter = isLeft ? manifest.eyeLCenter : manifest.eyeRCenter;
      const socketCx = sclera
        ? sclera.bounds.x + sclera.bounds.w * 0.5
        : eyeCenter[0] * W;
      const socketCy = sclera
        ? sclera.bounds.y + sclera.bounds.h * 0.5
        : eyeCenter[1] * H;
      const eyeH = sclera ? sclera.bounds.h : 40;
      const scleraTopY = sclera ? sclera.bounds.y + 4 : socketCy - eyeH * 0.45;
      const scleraBotY = sclera ? sclera.bounds.y + sclera.bounds.h - 4 : socketCy + eyeH * 0.45;
      const closeY = eyeClosed
        ? eyeClosed.bounds.y + eyeClosed.bounds.h * 0.54
        : sclera
          ? sclera.bounds.y + sclera.bounds.h * 0.6
          : socketCy + eyeH * 0.1;

      const socketDefId = `D_eye_${side}`;
      addDeformer({
        id: socketDefId,
        type: 'rotation',
        name: `${isLeft ? 'Left' : 'Right'} Eye Socket`,
        nameZh: `${isLeft ? '左' : '右'}眼眶透视器`,
        parentId: 'D_eyes_9axis',
        origin: [r3(socketCx), r3(socketCy)],
        bindings: [
          {
            id: `eye_${side}_persp_x`,
            paramIds: ['ParamAngleX'],
            keyValues: [[-30, 0, 30]],
            keyforms: [-30, 0, 30].map((axDeg) => {
              const ax = axDeg / 30;
              return rotKf(0, 0, 0, 1 - Math.max(0, -ax * sideSign) * 0.1, 1);
            }),
          },
        ],
      });

      if (sclera) {
        const sb = sclera.bounds;
        const scx = sb.x + sb.w * 0.5;
        const openTicks = [0, 0.02, 0.08, 0.16, 1.0, 1.25];
        setArtMesh({
          partId: sclera.id,
          parentDeformerId: socketDefId,
          baseDrawOrder: sclera.zIndex,
          pivot: [r3(scx), r3(closeY)],
          bindings: [
            {
              id: `eye_${side}_sclera_open`,
              paramIds: [openParam],
              keyValues: [openTicks],
              keyforms: openTicks.map((open) => ({
                scaleY: r4(Math.max(0, open)),
                opacity: r4(smoothstep(0.02, 0.08, open)),
              })),
            },
            {
              id: `eye_${side}_sclera_smile`,
              paramIds: [smileParam],
              keyValues: [[0, 1]],
              keyforms: [
                {},
                (() => {
                  const g = fitCubicBezierGrid((u, v) => {
                    if (v <= 0.5) return [0, 0];
                    const arch = evalBezierPath1D(u, 0, 1.0, 1.0, 0);
                    return [0, -(sb.h * 0.1) * arch * ((v - 0.5) / 0.5)];
                  });
                  return { dx: g.dx, dy: g.dy };
                })(),
              ],
              gridCols: 3,
              gridRows: 3,
              interp: 'cubicBezier',
            },
          ],
        });
      }

      if (iris) {
        const ib = iris.bounds;
        const icx = ib.x + ib.w * 0.5;
        const icy = ib.y + ib.h * 0.5;
        const irisOpenTicks = [0, 0.02, 0.08, 1.0, 1.02, 1.25];
        setArtMesh({
          partId: iris.id,
          parentDeformerId: socketDefId,
          baseDrawOrder: iris.zIndex,
          pivot: [r3(icx), r3(icy)],
          bindings: [
            {
              id: `eye_${side}_iris_open`,
              paramIds: [openParam],
              keyValues: [irisOpenTicks],
              keyforms: irisOpenTicks.map((open) => {
                const pupilScale = open > 1.02 ? 1 - (open - 1.02) * 0.18 : 1.0;
                return {
                  scaleX: r4(pupilScale),
                  scaleY: r4(pupilScale),
                  opacity: r4(smoothstep(0.02, 0.08, open)),
                };
              }),
            },
            {
              id: `eye_${side}_iris_gaze_x`,
              paramIds: ['ParamEyeBallX'],
              keyValues: [[-1, 0, 1]],
              keyforms: [-1, 0, 1].map((g) => ({ tx: r3(g * 9.0) })),
            },
            {
              id: `eye_${side}_iris_gaze_y`,
              paramIds: ['ParamEyeBallY'],
              keyValues: [[-1, 0, 1]],
              keyforms: [-1, 0, 1].map((g) => ({ ty: r3(-g * 6.0) })),
            },
            {
              id: `eye_${side}_iris_jelly_x`,
              paramIds: ['ParamEyeJellyX'],
              keyValues: [[-1.2, 0, 1.2]],
              keyforms: [-1.2, 0, 1.2].map((j) => ({
                tx: r3(j * 1.2),
                scaleX: r4(1 + j * 0.038),
                scaleY: r4(1 - j * 0.028),
              })),
            },
            {
              id: `eye_${side}_iris_jelly_y`,
              paramIds: ['ParamEyeJellyY'],
              keyValues: [[-1.2, 0, 1.2]],
              keyforms: [-1.2, 0, 1.2].map((j) => ({
                ty: r3(j * 1.0),
                scaleX: r4(1 - j * 0.028),
                scaleY: r4(1 + j * 0.042),
              })),
            },
          ],
        });
      }

      if (hlMain) {
        const hb = hlMain.bounds;
        const hcx = hb.x + hb.w * 0.5;
        const hcy = hb.y + hb.h * 0.5;
        const hlOpenTicks = [0, 0.02, 0.08, 1.0, 1.25];
        setArtMesh({
          partId: hlMain.id,
          parentDeformerId: socketDefId,
          baseDrawOrder: hlMain.zIndex,
          pivot: [r3(hcx), r3(hcy)],
          bindings: [
            {
              id: `eye_${side}_hl_main_open`,
              paramIds: [openParam],
              keyValues: [hlOpenTicks],
              keyforms: hlOpenTicks.map((open) => {
                const cOpen = Math.min(1, open);
                return {
                  scaleX: r4(1 + (1 - cOpen) * 0.16),
                  scaleY: r4(0.7 + cOpen * 0.3),
                  opacity: r4(smoothstep(0.02, 0.08, open)),
                };
              }),
            },
            {
              id: `eye_${side}_hl_main_gaze_x`,
              paramIds: ['ParamEyeBallX'],
              keyValues: [[-1, 0, 1]],
              keyforms: [-1, 0, 1].map((g) => ({ tx: r3(g * 9.5) })),
            },
            {
              id: `eye_${side}_hl_main_gaze_y`,
              paramIds: ['ParamEyeBallY'],
              keyValues: [[-1, 0, 1]],
              keyforms: [-1, 0, 1].map((g) => ({ ty: r3(-g * 6.4) })),
            },
            {
              id: `eye_${side}_hl_main_jelly_x`,
              paramIds: ['ParamEyeJellyX'],
              keyValues: [[-1.2, 0, 1.2]],
              keyforms: [-1.2, 0, 1.2].map((j) => ({ tx: r3(j * 3.4) })),
            },
            {
              id: `eye_${side}_hl_main_jelly_y`,
              paramIds: ['ParamEyeJellyY'],
              keyValues: [[-1.2, 0, 1.2]],
              keyforms: [-1.2, 0, 1.2].map((j) => ({ ty: r3(j * 2.8) })),
            },
            ...sparkleBindings(`eye_${side}_hl_main`),
          ],
        });
      }

      if (hlSub) {
        const hb = hlSub.bounds;
        const hcx = hb.x + hb.w * 0.5;
        const hcy = hb.y + hb.h * 0.5;
        setArtMesh({
          partId: hlSub.id,
          parentDeformerId: socketDefId,
          baseDrawOrder: hlSub.zIndex,
          pivot: [r3(hcx), r3(hcy)],
          bindings: [
            {
              id: `eye_${side}_hl_sub_open`,
              paramIds: [openParam],
              keyValues: [[0, 0.02, 0.08, 1.0]],
              keyforms: [0, 0.02, 0.08, 1.0].map((open) => ({
                opacity: r4(smoothstep(0.02, 0.08, open)),
              })),
            },
            {
              id: `eye_${side}_hl_sub_gaze_x`,
              paramIds: ['ParamEyeBallX'],
              keyValues: [[-1, 0, 1]],
              keyforms: [-1, 0, 1].map((g) => ({ tx: r3(g * 8.6) })),
            },
            {
              id: `eye_${side}_hl_sub_gaze_y`,
              paramIds: ['ParamEyeBallY'],
              keyValues: [[-1, 0, 1]],
              keyforms: [-1, 0, 1].map((g) => ({ ty: r3(-g * 5.6) })),
            },
            {
              id: `eye_${side}_hl_sub_jelly_x`,
              paramIds: ['ParamEyeJellyX'],
              keyValues: [[-1.2, 0, 1.2]],
              keyforms: [-1.2, 0, 1.2].map((j) => ({ tx: r3(-j * 1.6) })),
            },
            {
              id: `eye_${side}_hl_sub_jelly_y`,
              paramIds: ['ParamEyeJellyY'],
              keyValues: [[-1.2, 0, 1.2]],
              keyforms: [-1.2, 0, 1.2].map((j) => ({ ty: r3(j * 2.0) })),
            },
            ...sparkleBindings(`eye_${side}_hl_sub`),
          ],
        });
      }

      if (starry) {
        const stb = starry.bounds;
        const stcx = stb.x + stb.w * 0.5;
        const stcy = stb.y + stb.h * 0.5;
        setArtMesh({
          partId: starry.id,
          parentDeformerId: socketDefId,
          baseDrawOrder: starry.zIndex,
          pivot: [r3(stcx), r3(stcy)],
          bindings: [
            {
              id: `eye_${side}_starry_open`,
              paramIds: [openParam],
              keyValues: [[0, 0.02, 0.08, 1.0]],
              keyforms: [0, 0.02, 0.08, 1.0].map((open) => ({
                opacity: r4(smoothstep(0.02, 0.08, open)),
              })),
            },
            {
              id: `eye_${side}_starry_vis`,
              paramIds: ['ParamEyeStarry'],
              keyValues: [[0, 1]],
              keyforms: [
                { opacity: 0, scaleX: 0.78, scaleY: 0.78 },
                { opacity: 1, scaleX: 0.84, scaleY: 0.84 },
              ],
            },
            {
              id: `eye_${side}_starry_gaze_x`,
              paramIds: ['ParamEyeBallX'],
              keyValues: [[-1, 0, 1]],
              keyforms: [-1, 0, 1].map((g) => ({ tx: r3(g * 9.0) })),
            },
            {
              id: `eye_${side}_starry_gaze_y`,
              paramIds: ['ParamEyeBallY'],
              keyValues: [[-1, 0, 1]],
              keyforms: [-1, 0, 1].map((g) => ({ ty: r3(-g * 6.0) })),
            },
            {
              id: `eye_${side}_starry_jelly_x`,
              paramIds: ['ParamEyeJellyX'],
              keyValues: [[-1.2, 0, 1.2]],
              keyforms: [-1.2, 0, 1.2].map((j) => ({
                tx: r3(j * 2.8),
                angleDeg: r3(j * 4.5),
              })),
            },
            {
              id: `eye_${side}_starry_jelly_y`,
              paramIds: ['ParamEyeJellyY'],
              keyValues: [[-1.2, 0, 1.2]],
              keyforms: [-1.2, 0, 1.2].map((j) => ({ ty: r3(j * 2.4) })),
            },
            ...sparkleBindings(`eye_${side}_starry`),
          ],
        });
      }

      if (lashUpper) {
        const ub = lashUpper.bounds;
        const ucx = ub.x + ub.w * 0.5;
        const travel = Math.max(4.0, closeY - scleraTopY);
        const upperOpenTicks = [0, 0.05, 0.085, 0.12, 1.0, 1.25];
        const zero16 = new Array<number>(16).fill(0);

        setArtMesh({
          partId: lashUpper.id,
          parentDeformerId: socketDefId,
          baseDrawOrder: lashUpper.zIndex,
          pivot: [r3(ucx), r3(closeY)],
          bindings: [
            {
              id: `eye_${side}_upper_lash_open`,
              paramIds: [openParam],
              keyValues: [upperOpenTicks],
              keyforms: upperOpenTicks.map((open) => {
                const clampedOpen = Math.min(1, open);
                const closeAmt = Math.max(0, 1 - open);
                const wideAmt = Math.max(0, open - 1);
                const compressY = 0.44 + 0.56 * clampedOpen;
                const op = r4(smoothstep(0.05, 0.12, open));
                if (Math.abs(open - 1.0) < 1e-4) {
                  return { dx: zero16, dy: zero16, opacity: op };
                }
                const g = fitCubicBezierGrid((u, v) => {
                  const y0 = ub.y + v * ub.h;
                  const dropCurve = evalBezierPath1D(u, 0.72, 1.0, 1.0, 0.72);
                  const y1 =
                    closeY +
                    (y0 - closeY) * compressY +
                    closeAmt * travel * 0.48 * dropCurve -
                    wideAmt * (eyeH * 0.09) * dropCurve;
                  return [0, y1 - y0];
                });
                return { dx: g.dx, dy: g.dy, opacity: op };
              }),
              gridCols: 3,
              gridRows: 3,
              interp: 'cubicBezier',
            },
            {
              id: `eye_${side}_upper_lash_smile`,
              paramIds: [smileParam],
              keyValues: [[0, 1]],
              keyforms: [
                {},
                (() => {
                  const amp = eyeH * 0.07;
                  const g = build1DBezierRowGrid(
                    [0, 0, 0, 0],
                    [0.08 * amp, -0.55 * amp, -0.55 * amp, 0.08 * amp]
                  );
                  return { dx: g.dx, dy: g.dy };
                })(),
              ],
              gridCols: 3,
              gridRows: 3,
              interp: 'cubicBezier',
            },
            {
              id: `eye_${side}_upper_lash_wiggle`,
              paramIds: ['ParamLashWiggle'],
              keyValues: [[-1.2, 0, 1.2]],
              keyforms: [-1.2, 0, 1.2].map((w) => {
                if (w === 0) return {};
                const g = fitCubicBezierGrid((u) => {
                  const wingWeight = isLeft ? Math.pow(u, 2.2) : Math.pow(1 - u, 2.2);
                  return [w * 0.8 * wingWeight * sideSign, w * 2.2 * wingWeight];
                });
                return { dx: g.dx, dy: g.dy };
              }),
              gridCols: 3,
              gridRows: 3,
              interp: 'cubicBezier',
            },
          ],
        });
      }

      if (lashLower) {
        const lb = lashLower.bounds;
        const lcx = lb.x + lb.w * 0.5;
        const lowerTicks = [0, 0.1, 0.17, 0.24, 1.0, 1.25];
        setArtMesh({
          partId: lashLower.id,
          parentDeformerId: socketDefId,
          baseDrawOrder: lashLower.zIndex,
          pivot: [r3(lcx), r3(closeY)],
          bindings: [
            {
              id: `eye_${side}_lower_lash_open`,
              paramIds: [openParam],
              keyValues: [lowerTicks],
              keyforms: lowerTicks.map((open) => ({
                ty: r3(Math.max(0, 1 - open) * (closeY - scleraBotY) * 0.85),
                opacity: r4(smoothstep(0.1, 0.24, open)),
              })),
            },
            {
              id: `eye_${side}_lower_lash_smile`,
              paramIds: [smileParam],
              keyValues: [[0, 1]],
              keyforms: [
                {},
                (() => {
                  const amp = -eyeH * 0.09;
                  const g = build1DBezierRowGrid(
                    [0, 0, 0, 0],
                    [0.1 * amp, 1.0 * amp, 1.0 * amp, 0.1 * amp]
                  );
                  return { dx: g.dx, dy: g.dy };
                })(),
              ],
              gridCols: 3,
              gridRows: 3,
              interp: 'cubicBezier',
            },
          ],
        });
      }

      if (eyeClosed) {
        const cb = eyeClosed.bounds;
        const ccx = cb.x + cb.w * 0.5;
        const closedTicks = [0, 0.04, 0.075, 0.11, 1.0];
        const amp0 = 0.68 * eyeH * 0.085;
        const amp1 = -0.32 * eyeH * 0.085;
        const flatGrid = build1DBezierRowGrid(
          [0, 0, 0, 0],
          [0.05 * amp0, 1.0 * amp0, 1.0 * amp0, 0.05 * amp0]
        );
        const smileGrid = build1DBezierRowGrid(
          [0, 0, 0, 0],
          [0.05 * amp1, 1.0 * amp1, 1.0 * amp1, 0.05 * amp1]
        );
        setArtMesh({
          partId: eyeClosed.id,
          parentDeformerId: socketDefId,
          baseDrawOrder: eyeClosed.zIndex,
          pivot: [r3(ccx), r3(closeY)],
          bindings: [
            {
              id: `eye_${side}_closed_open`,
              paramIds: [openParam],
              keyValues: [closedTicks],
              keyforms: closedTicks.map((open) => ({
                opacity: r4(1 - smoothstep(0.04, 0.11, open)),
              })),
            },
            {
              id: `eye_${side}_closed_smile`,
              paramIds: [smileParam],
              keyValues: [[0, 1]],
              keyforms: [
                { dx: flatGrid.dx, dy: flatGrid.dy },
                { dx: smileGrid.dx, dy: smileGrid.dy },
              ],
              gridCols: 3,
              gridRows: 3,
              interp: 'cubicBezier',
            },
          ],
        });
      }
    }
  }

  // --- 4E. Eyebrows: D_brows_9axis -> D_brow_L/R -> D_brow_L/R_form ---
  const browParts = [partMap.get('brow_R'), partMap.get('brow_L')].filter(
    (p): p is Live2DPartMeta => Boolean(p)
  );
  if (browParts.length > 0) {
    const browsBounds = unionRects(
      browParts.map((p) => p.bounds),
      browParts[0].bounds,
      4
    );
    addDeformer({
      id: 'D_brows_9axis',
      type: 'warp',
      name: 'Brows 9-Axis Spherical',
      nameZh: '眉部九轴球面变形器',
      parentId: 'D_head_rot',
      bounds: browsBounds,
      cols: 2,
      rows: 2,
      interp: 'bilinear',
      bindings: [
        makeHead9AxisBinding('brows_9axis', browsBounds, 2, 2, 'bilinear', (x, y, _u, _v, ax, ay) =>
          headParallaxDelta(x, y, ax, ay, 0.76, 0.74, 0.05)
        ),
      ],
    });

    for (const side of ['L', 'R'] as const) {
      const brow = partMap.get(`brow_${side}`);
      if (!brow) continue;
      const isLeft = side === 'L';
      const bb = cleanRect(brow.bounds);
      const bcx = bb.x + bb.w * 0.5;
      const bcy = bb.y + bb.h * 0.5;
      const yParam: ParamId = isLeft ? 'ParamBrowLY' : 'ParamBrowRY';
      const angParam: ParamId = isLeft ? 'ParamBrowLAngle' : 'ParamBrowRAngle';
      const formParam: ParamId = isLeft ? 'ParamBrowLForm' : 'ParamBrowRForm';

      addDeformer({
        id: `D_brow_${side}`,
        type: 'rotation',
        name: `${isLeft ? 'Left' : 'Right'} Brow Transform`,
        nameZh: `${isLeft ? '左' : '右'}眉高低与倾角`,
        parentId: 'D_brows_9axis',
        origin: [r3(bcx), r3(bcy)],
        bindings: [
          {
            id: `brow_${side}_y`,
            paramIds: [yParam],
            keyValues: [[-1, 0, 1]],
            keyforms: [-1, 0, 1].map((v) => rotKf(0, -v * 10.0)),
          },
          {
            id: `brow_${side}_angle`,
            paramIds: [angParam],
            keyValues: [[-1, 0, 1]],
            keyforms: [-1, 0, 1].map((v) =>
              rotKf(0, 0, v * 0.22 * (isLeft ? -1 : 1) * RAD_TO_DEG)
            ),
          },
        ],
      });

      addDeformer({
        id: `D_brow_${side}_form`,
        type: 'warp',
        name: `${isLeft ? 'Left' : 'Right'} Brow Arch`,
        nameZh: `${isLeft ? '左' : '右'}眉弧度变形器`,
        parentId: `D_brow_${side}`,
        bounds: bb,
        cols: 3,
        rows: 3,
        interp: 'cubicBezier',
        bindings: [
          {
            id: `brow_${side}_form`,
            paramIds: [formParam],
            keyValues: [[-1, 0, 1]],
            keyforms: [-1, 0, 1].map((f) => {
              if (f === 0) return zeroWarpKf(3, 3);
              const amp = -f * 3.8;
              return build1DBezierRowGrid(
                [0, 0, 0, 0],
                [-0.3 * amp, 1.0 * amp, 1.0 * amp, -0.3 * amp]
              );
            }),
          },
        ],
      });

      setArtMesh({
        partId: brow.id,
        parentDeformerId: `D_brow_${side}_form`,
        baseDrawOrder: brow.zIndex,
        pivot: [r3(bcx), r3(bcy)],
        bindings: [],
      });
    }
  }

  // --- 4F. Mouth: D_mouth_9axis -> D_mouth_root -> Mouth ArtMeshes ---
  const mouthIds = [
    'mouth_cavity',
    'mouth_tongue',
    'mouth_teeth',
    'mouth_lip_open',
    'mouth_pout',
    'mouth_closed',
  ] as const;
  const mouthParts = mouthIds
    .map((id) => partMap.get(id))
    .filter((p): p is Live2DPartMeta => Boolean(p));

  if (mouthParts.length > 0) {
    const mouthBounds = unionRects(
      mouthParts.map((p) => p.bounds),
      mouthParts[0].bounds,
      4
    );
    const closedMouthMeta = partMap.get('mouth_closed');
    const cavityMouthMeta = partMap.get('mouth_cavity');
    const mouthLineY = closedMouthMeta
      ? closedMouthMeta.bounds.y + closedMouthMeta.bounds.h * 0.52
      : manifest.mouthCenter[1] * H;
    const mouthCenterX = closedMouthMeta
      ? closedMouthMeta.bounds.x + closedMouthMeta.bounds.w * 0.5
      : manifest.mouthCenter[0] * W;
    const cavTopY = cavityMouthMeta
      ? cavityMouthMeta.bounds.y + cavityMouthMeta.bounds.h * 0.16
      : mouthLineY - 8;

    addDeformer({
      id: 'D_mouth_9axis',
      type: 'warp',
      name: 'Mouth 9-Axis Spherical',
      nameZh: '口部九轴球面变形器',
      parentId: 'D_head_rot',
      bounds: mouthBounds,
      cols: 2,
      rows: 2,
      interp: 'bilinear',
      bindings: [
        makeHead9AxisBinding('mouth_9axis', mouthBounds, 2, 2, 'bilinear', (x, y, _u, _v, ax, ay) =>
          headParallaxDelta(x, y, ax, ay, 0.76, 0.7, 0.05)
        ),
      ],
    });

    addDeformer({
      id: 'D_mouth_root',
      type: 'rotation',
      name: 'Mouth Root Offset',
      nameZh: '口部根部偏移器',
      parentId: 'D_mouth_9axis',
      origin: [r3(mouthCenterX), r3(mouthLineY)],
      bindings: [
        {
          id: 'mouth_root_x',
          paramIds: ['ParamMouthX'],
          keyValues: [[-1, 0, 1]],
          keyforms: [-1, 0, 1].map((mx) => rotKf(mx * 7.5, 0)),
        },
      ],
    });

    const puckerTicks = [0, 0.6, 0.67, 0.75, 1.0];
    const funnelTicks = [0, 0.68, 0.74, 0.81, 1.0];
    const calcPoutBlend = (pucker: number, funnel: number): number => {
      const poutDrive = clamp(
        Math.max((pucker - 0.35) / 0.55, (funnel - 0.48) / 0.45),
        0,
        1
      );
      return smoothstep(0.45, 0.72, poutDrive);
    };

    const makeMouthXSkewBinding = (id: string): MeshParamBinding => ({
      id,
      paramIds: ['ParamMouthX'],
      keyValues: [[-1, 0, 1]],
      keyforms: [-1, 0, 1].map((mx) => {
        if (mx === 0) return {};
        const g = sampleBilinearGrid(1, 1, (u) => [0, -mx * (u - 0.5) * 4.0]);
        return { dx: g.dx, dy: g.dy };
      }),
      gridCols: 1,
      gridRows: 1,
      interp: 'bilinear',
    });

    const makeMouthPoutMaskBinding = (
      id: string,
      isPoutPart: boolean,
      isTeeth = false
    ): MeshParamBinding => {
      const kfs: MeshKeyform[] = [];
      for (const pk of puckerTicks) {
        for (const fn of funnelTicks) {
          const pb = calcPoutBlend(pk, fn);
          let op = isPoutPart ? pb : 1 - pb;
          if (isTeeth) {
            op *= Math.max(0, 1 - pk * 0.85 - fn * 0.55);
          }
          const kf: MeshKeyform = { opacity: r4(op) };
          if (isPoutPart) {
            kf.scaleX = r4(Math.max(0.38, 0.62 + fn * 0.38 - pk * 0.22));
            kf.scaleY = r4(Math.max(0.5, 1 + fn * 0.16 - pk * 0.14));
          }
          kfs.push(kf);
        }
      }
      return {
        id,
        paramIds: ['ParamMouthPucker', 'ParamMouthFunnel'],
        keyValues: [puckerTicks, funnelTicks],
        keyforms: kfs,
      };
    };

    const mouthOpenTicks = [0, 0.02, 0.09, 0.25, 0.55, 1.0];
    const alignShift = (open: number): number => {
      const c = Math.pow(open, 0.88);
      return (mouthLineY - cavTopY) * (1 - c * 0.72) - 2.0 * c;
    };

    const mouthClosedPart = partMap.get('mouth_closed');
    if (mouthClosedPart) {
      const closedOpenTicks = [0, 0.02, 0.05, 0.08, 0.09, 1.0];
      const closedCloseTicks = [0, 1];
      const closedOpenKfs: MeshKeyform[] = [];
      for (const open of closedOpenTicks) {
        for (const close of closedCloseTicks) {
          const baseScaleY = Math.max(0.55, 1 - smoothstep(0.02, 0.09, open) * 0.35);
          const baseOp = 1 - smoothstep(0.02, 0.08, open);
          closedOpenKfs.push({
            scaleY: r4(close > 0.5 ? Math.max(baseScaleY, 0.85) : baseScaleY),
            opacity: r4(close > 0.5 ? 1 : baseOp),
          });
        }
      }
      setArtMesh({
        partId: 'mouth_closed',
        parentDeformerId: 'D_mouth_root',
        baseDrawOrder: mouthClosedPart.zIndex,
        pivot: [r3(mouthCenterX), r3(mouthLineY)],
        bindings: [
          {
            id: 'mouth_closed_open',
            paramIds: ['ParamMouthOpenY', 'ParamMouthClose'],
            keyValues: [closedOpenTicks, closedCloseTicks],
            keyforms: closedOpenKfs,
          },
          {
            id: 'mouth_closed_form',
            paramIds: ['ParamMouthForm'],
            keyValues: [[-1, 0, 1]],
            keyforms: [-1, 0, 1].map((form) => {
              const sx = r4(0.86 + form * 0.24);
              if (form === 0) return { scaleX: sx };
              const amp = -form * 4.4;
              const g = build1DBezierRowGrid(
                [0, 0, 0, 0],
                [1.0 * amp, -0.22 * amp, -0.22 * amp, 1.0 * amp]
              );
              return { dx: g.dx, dy: g.dy, scaleX: sx };
            }),
            gridCols: 3,
            gridRows: 3,
            interp: 'cubicBezier',
          },
          {
            id: 'mouth_closed_funnel',
            paramIds: ['ParamMouthFunnel'],
            keyValues: [[0, 1]],
            keyforms: [{ scaleX: 1 }, { scaleX: 0.605 }],
          },
          {
            id: 'mouth_closed_pucker',
            paramIds: ['ParamMouthPucker'],
            keyValues: [[0, 1]],
            keyforms: [{ scaleX: 1 }, { scaleX: 0.535 }],
          },
          makeMouthXSkewBinding('mouth_closed_x_skew'),
        ],
      });
    }

    for (const partId of ['mouth_cavity', 'mouth_lip_open'] as const) {
      const part = partMap.get(partId);
      if (!part) continue;
      setArtMesh({
        partId,
        parentDeformerId: 'D_mouth_root',
        baseDrawOrder: part.zIndex,
        pivot: [r3(mouthCenterX), r3(cavTopY)],
        bindings: [
          {
            id: `${partId}_open`,
            paramIds: ['ParamMouthOpenY'],
            keyValues: [mouthOpenTicks],
            keyforms: mouthOpenTicks.map((open) => {
              const c = Math.pow(open, 0.88);
              return {
                ty: r3(alignShift(open)),
                scaleY: r4(Math.max(0.05, 0.07 + c * 0.98)),
                opacity: r4(smoothstep(0.02, 0.09, open)),
              };
            }),
          },
          {
            id: `${partId}_form`,
            paramIds: ['ParamMouthForm'],
            keyValues: [[-1, 0, 1]],
            keyforms: [-1, 0, 1].map((form) => {
              const sx = r4(0.86 + form * 0.24);
              if (form === 0) return { scaleX: sx };
              const amp = -form * 4.4;
              const g = build1DBezierRowGrid(
                [0, 0, 0, 0],
                [1.0 * amp, -0.18 * amp, -0.18 * amp, 1.0 * amp],
                [1.0, 1 - (1 / 3) * 0.55, 1 - (2 / 3) * 0.55, 0.45]
              );
              return { dx: g.dx, dy: g.dy, scaleX: sx };
            }),
            gridCols: 3,
            gridRows: 3,
            interp: 'cubicBezier',
          },
          {
            id: `${partId}_funnel`,
            paramIds: ['ParamMouthFunnel'],
            keyValues: [[0, 1]],
            keyforms: [
              { scaleX: 1, scaleY: 1 },
              { scaleX: 0.605, scaleY: 1.14 },
            ],
          },
          {
            id: `${partId}_pucker`,
            paramIds: ['ParamMouthPucker'],
            keyValues: [[0, 1]],
            keyforms: [
              { scaleX: 1, scaleY: 1 },
              { scaleX: 0.535, scaleY: 0.88 },
            ],
          },
          {
            id: `${partId}_close`,
            paramIds: ['ParamMouthClose'],
            keyValues: [[0, 0.5, 1]],
            keyforms: [
              { scaleY: 1, opacity: 1 },
              { scaleY: 0.45, opacity: 0.6 },
              { scaleY: 0.08, opacity: 0 },
            ],
          },
          makeMouthPoutMaskBinding(`${partId}_pout_fade`, false),
          makeMouthXSkewBinding(`${partId}_x_skew`),
        ],
      });
    }

    const teethPart = partMap.get('mouth_teeth');
    if (teethPart) {
      const teethOpenTicks = [0, 0.02, 0.09, 0.14, 0.23, 0.32, 1.0];
      setArtMesh({
        partId: 'mouth_teeth',
        parentDeformerId: 'D_mouth_root',
        baseDrawOrder: teethPart.zIndex,
        pivot: [r3(mouthCenterX), r3(cavTopY)],
        bindings: [
          {
            id: 'mouth_teeth_open',
            paramIds: ['ParamMouthOpenY'],
            keyValues: [teethOpenTicks],
            keyforms: teethOpenTicks.map((open) => {
              const c = Math.pow(open, 0.88);
              return {
                ty: r3(alignShift(open)),
                scaleY: r4(Math.min(1.0, 0.35 + c * 0.68)),
                opacity: r4(smoothstep(0.02, 0.09, open) * smoothstep(0.14, 0.32, open)),
              };
            }),
          },
          {
            id: 'mouth_teeth_form',
            paramIds: ['ParamMouthForm'],
            keyValues: [[-1, 0, 1]],
            keyforms: [-1, 0, 1].map((form) => {
              const sx = r4(0.86 + form * 0.24);
              if (form === 0) return { scaleX: sx };
              const g = fitCubicBezierGrid((u) => [
                0,
                -form * 1.8 * (1 - Math.abs(u - 0.5) * 1.4),
              ]);
              return { dx: g.dx, dy: g.dy, scaleX: sx };
            }),
            gridCols: 3,
            gridRows: 3,
            interp: 'cubicBezier',
          },
          {
            id: 'mouth_teeth_funnel',
            paramIds: ['ParamMouthFunnel'],
            keyValues: [[0, 1]],
            keyforms: [{ scaleX: 1 }, { scaleX: 0.605 }],
          },
          {
            id: 'mouth_teeth_pucker',
            paramIds: ['ParamMouthPucker'],
            keyValues: [[0, 1]],
            keyforms: [{ scaleX: 1 }, { scaleX: 0.535 }],
          },
          {
            id: 'mouth_teeth_close',
            paramIds: ['ParamMouthClose'],
            keyValues: [[0, 0.4, 1]],
            keyforms: [
              { scaleY: 1, opacity: 1 },
              { scaleY: 0.45, opacity: 0.35 },
              { scaleY: 0.1, opacity: 0 },
            ],
          },
          makeMouthPoutMaskBinding('mouth_teeth_pout_fade', false, true),
          makeMouthXSkewBinding('mouth_teeth_x_skew'),
        ],
      });
    }

    const tonguePart = partMap.get('mouth_tongue');
    if (tonguePart) {
      const tongueOutTicks = [0, 1];
      const tongueOpenKfs: MeshKeyform[] = [];
      for (const open of mouthOpenTicks) {
        const c = Math.pow(open, 0.88);
        const baseTy = alignShift(open) + c * 1.8;
        const baseScaleY = Math.max(0.05, 0.07 + c * 0.98);
        const baseOp = smoothstep(0.02, 0.09, open);
        for (const tOut of tongueOutTicks) {
          if (tOut === 0) {
            tongueOpenKfs.push({
              ty: r3(baseTy),
              scaleY: r4(baseScaleY),
              opacity: r4(baseOp),
            });
          } else {
            tongueOpenKfs.push({
              ty: r3(baseTy + 10.0),
              scaleY: r4(Math.max(0.75, baseScaleY) * 1.28),
              opacity: 1,
            });
          }
        }
      }
      setArtMesh({
        partId: 'mouth_tongue',
        parentDeformerId: 'D_mouth_root',
        baseDrawOrder: tonguePart.zIndex,
        pivot: [r3(mouthCenterX), r3(cavTopY)],
        bindings: [
          {
            id: 'mouth_tongue_open',
            paramIds: ['ParamMouthOpenY', 'ParamTongueOut'],
            keyValues: [mouthOpenTicks, tongueOutTicks],
            keyforms: tongueOpenKfs,
          },
          {
            id: 'mouth_tongue_close',
            paramIds: ['ParamMouthClose'],
            keyValues: [[0, 0.5, 1]],
            keyforms: [
              { scaleY: 1, opacity: 1 },
              { scaleY: 0.45, opacity: 0.5 },
              { scaleY: 0.08, opacity: 0 },
            ],
          },
          {
            id: 'mouth_tongue_form',
            paramIds: ['ParamMouthForm'],
            keyValues: [[-1, 0, 1]],
            keyforms: [-1, 0, 1].map((form) => ({ scaleX: r4(0.86 + form * 0.24) })),
          },
          {
            id: 'mouth_tongue_funnel',
            paramIds: ['ParamMouthFunnel'],
            keyValues: [[0, 1]],
            keyforms: [
              { scaleX: 1, scaleY: 1 },
              { scaleX: 0.605, scaleY: 1.14 },
            ],
          },
          {
            id: 'mouth_tongue_pucker',
            paramIds: ['ParamMouthPucker'],
            keyValues: [[0, 1]],
            keyforms: [
              { scaleX: 1, scaleY: 1 },
              { scaleX: 0.535, scaleY: 0.88 },
            ],
          },
          makeMouthPoutMaskBinding('mouth_tongue_pout_fade', false),
          makeMouthXSkewBinding('mouth_tongue_x_skew'),
        ],
      });
    }

    const poutPart = partMap.get('mouth_pout');
    if (poutPart) {
      const pb = poutPart.bounds;
      const pcx = pb.x + pb.w * 0.5;
      const pcy = pb.y + pb.h * 0.5;
      const dxCenter = mouthCenterX - pcx;
      const dyCenter = mouthLineY - pcy;
      setArtMesh({
        partId: 'mouth_pout',
        parentDeformerId: 'D_mouth_root',
        baseDrawOrder: poutPart.zIndex,
        pivot: [r3(pcx), r3(pcy)],
        bindings: [
          {
            id: 'mouth_pout_open',
            paramIds: ['ParamMouthOpenY'],
            keyValues: [mouthOpenTicks],
            keyforms: mouthOpenTicks.map((open) => {
              const c = Math.pow(open, 0.88);
              return {
                tx: r3(dxCenter),
                ty: r3(dyCenter + c * 4.0),
                scaleY: r4(Math.max(0.06, 0.16 + c * 0.92)),
                opacity: r4(smoothstep(0.02, 0.09, open)),
              };
            }),
          },
          makeMouthPoutMaskBinding('mouth_pout_shape', true),
          {
            id: 'mouth_pout_x_comp',
            paramIds: ['ParamMouthX'],
            keyValues: [[-1, 0, 1]],
            keyforms: [-1, 0, 1].map((mx) => ({ tx: r3(-mx * 1.125) })),
          },
        ],
      });
    }
  }

  // --- 4G. Side Hair (D_hair_side_L / D_hair_side_R) & Bangs (D_hair_bangs) ---
  for (const side of ['L', 'R'] as const) {
    const sideHair = partMap.get(`hair_side_${side}`);
    if (!sideHair) continue;
    const isLeft = side === 'L';
    const sideSign = isLeft ? 1 : -1;
    const asym = isLeft ? 1.05 : 0.95;
    const shBounds = cleanRect(sideHair.bounds);
    const rootX = sideHair.pivot[0] * W;
    const rootY = sideHair.pivot[1] * H;

    addDeformer({
      id: `D_hair_side_${side}`,
      type: 'warp',
      name: `${isLeft ? 'Left' : 'Right'} Side Hair 9-Axis`,
      nameZh: `${isLeft ? '左' : '右'}侧发九轴变形器`,
      parentId: 'D_head_rot',
      bounds: shBounds,
      cols: 3,
      rows: 3,
      interp: 'cubicBezier',
      bindings: [
        makeHead9AxisBinding(
          `hair_side_${side}_9axis`,
          shBounds,
          3,
          3,
          'cubicBezier',
          (x0, y0, _u, _v, ax, ay) => {
            const turnToward = ax * sideSign;
            const sideScaleX =
              1 - Math.max(0, turnToward) * 0.14 + Math.max(0, -turnToward) * 0.04;
            const x1 = rootX + (x0 - rootX) * sideScaleX;
            const [hx, hy] = headParallaxDelta(
              x1,
              y0,
              ax,
              ay,
              0.7 - turnToward * 0.1,
              0.72,
              0.05
            );
            return [x1 + hx - x0, hy];
          }
        ),
      ],
    });

    addDeformer({
      id: `D_hair_side_${side}_rot`,
      type: 'rotation',
      name: `${isLeft ? 'Left' : 'Right'} Side Hair Root Pivot`,
      nameZh: `${isLeft ? '左' : '右'}侧发根部旋转器`,
      parentId: `D_hair_side_${side}`,
      origin: [r3(rootX), r3(rootY)],
      bindings: [
        {
          id: `hair_side_${side}_root_sway`,
          paramIds: ['ParamHairSide1'],
          keyValues: [[-1.2, 0, 1.2]],
          keyforms: [-1.2, 0, 1.2].map((s) => rotKf(0, 0, s * 0.07 * RAD_TO_DEG)),
        },
      ],
    });

    addDeformer({
      id: `D_hair_side_${side}_phys`,
      type: 'warp',
      name: `${isLeft ? 'Left' : 'Right'} Side Hair Physics`,
      nameZh: `${isLeft ? '左' : '右'}侧发物理变形器`,
      parentId: `D_hair_side_${side}_rot`,
      bounds: shBounds,
      cols: 3,
      rows: 3,
      interp: 'cubicBezier',
      bindings: [
        {
          id: `hair_side_${side}_phys1`,
          paramIds: ['ParamHairSide1'],
          keyValues: [[-1.2, 0, 1.2]],
          keyforms: [-1.2, 0, 1.2].map((s) => {
            if (s === 0) return zeroWarpKf(3, 3);
            return fitCubicBezierGrid((_u, v) => [
              s * 14 * Math.sin(v * Math.PI * 0.85) * asym,
              0,
            ]);
          }),
        },
        {
          id: `hair_side_${side}_phys2`,
          paramIds: ['ParamHairSide2'],
          keyValues: [[-1.2, 0, 1.2]],
          keyforms: [-1.2, 0, 1.2].map((s) => {
            if (s === 0) return zeroWarpKf(3, 3);
            return fitCubicBezierGrid((_u, v) => {
              const tipW = Math.pow(v, 1.75);
              return [s * 26 * tipW * asym, -Math.abs(s) * 5.2 * tipW];
            });
          }),
        },
      ],
    });

    const sideHairBindings: MeshParamBinding[] = [];
    if (facePart) {
      const behindFaceOffset = Math.min(-2, facePart.zIndex - sideHair.zIndex - 2);
      sideHairBindings.push(
        isLeft
          ? {
              id: `hair_side_${side}_draw_order`,
              paramIds: ['ParamAngleX'],
              keyValues: [[-30, -18, 0, 18, 24, 30]],
              keyforms: [
                { drawOrderOffset: 0 },
                { drawOrderOffset: 0 },
                { drawOrderOffset: 0 },
                { drawOrderOffset: 0 },
                { drawOrderOffset: behindFaceOffset },
                { drawOrderOffset: behindFaceOffset },
              ],
            }
          : {
              id: `hair_side_${side}_draw_order`,
              paramIds: ['ParamAngleX'],
              keyValues: [[-30, -24, -18, 0, 18, 30]],
              keyforms: [
                { drawOrderOffset: behindFaceOffset },
                { drawOrderOffset: behindFaceOffset },
                { drawOrderOffset: 0 },
                { drawOrderOffset: 0 },
                { drawOrderOffset: 0 },
                { drawOrderOffset: 0 },
              ],
            }
      );
    }

    setArtMesh({
      partId: sideHair.id,
      parentDeformerId: `D_hair_side_${side}_phys`,
      baseDrawOrder: sideHair.zIndex,
      pivot: [r3(rootX), r3(rootY)],
      bindings: sideHairBindings,
    });
  }

  const bangsPart = partMap.get('hair_bangs');
  if (bangsPart) {
    const bangsBounds = cleanRect(bangsPart.bounds);
    addDeformer({
      id: 'D_hair_bangs',
      type: 'warp',
      name: 'Front Bangs 9-Axis Crown-Locked',
      nameZh: '前刘海九轴冠锁变形器',
      parentId: 'D_head_rot',
      bounds: bangsBounds,
      cols: 3,
      rows: 3,
      interp: 'cubicBezier',
      bindings: [
        makeHead9AxisBinding(
          'hair_bangs_9axis',
          bangsBounds,
          3,
          3,
          'cubicBezier',
          (x0, y0, _u, v, ax, ay) => {
            const bangsCrownW = 1 - smoothstep(0.06, 0.38, v);
            const bangsPX = 0.58 * bangsCrownW + 0.88 * (1 - bangsCrownW);
            const bangsPY = 0.54 * bangsCrownW + 0.82 * (1 - bangsCrownW);
            return headParallaxDelta(x0, y0, ax, ay, bangsPX, bangsPY, 0.05);
          }
        ),
      ],
    });

    addDeformer({
      id: 'D_hair_bangs_phys',
      type: 'warp',
      name: 'Front Bangs Physics',
      nameZh: '前刘海物理变形器',
      parentId: 'D_hair_bangs',
      bounds: bangsBounds,
      cols: 3,
      rows: 3,
      interp: 'cubicBezier',
      bindings: [
        {
          id: 'hair_bangs_phys',
          paramIds: ['ParamHairFront'],
          keyValues: [[-1.2, 0, 1.2]],
          keyforms: [-1.2, 0, 1.2].map((hf) => {
            if (hf === 0) return zeroWarpKf(3, 3);
            return fitCubicBezierGrid((_u, v) => {
              const tipW = Math.pow(Math.max(0, (v - 0.18) / 0.82), 1.65);
              return [hf * 14 * tipW, -Math.abs(hf) * 2.6 * tipW];
            });
          }),
        },
      ],
    });

    setArtMesh({
      partId: 'hair_bangs',
      parentDeformerId: 'D_hair_bangs_phys',
      baseDrawOrder: bangsPart.zIndex,
      bindings: [],
    });
  }

  // =========================================================================
  // 5. UNIVERSAL FALLBACK FOR ANY UNRECOGNIZED PART IDS
  // =========================================================================

  const artMeshes: ArtMeshNode[] = manifest.parts.map((part) => {
    const existing = artMeshMap.get(part.id);
    if (existing) return existing;
    const isHeadGroup =
      part.group === 'head' || part.group === 'hair' || part.group === 'face';
    return {
      partId: part.id,
      parentDeformerId: isHeadGroup ? 'D_head_rot' : 'D_body_sway',
      baseDrawOrder: part.zIndex,
      bindings: [],
    };
  });

  // =========================================================================
  // 6. AUTOMATIC JOINT SEAM GLUE BINDINGS (Elbows & Wrists)
  // =========================================================================

  const glues: GlueBinding[] = [];
  const defaultGlueSpecs: ReadonlyArray<{
    id: string;
    name: string;
    nameZh: string;
    partAId: string;
    partBId: string;
    maxDistPx: number;
    weightA: number;
    intensity: number;
    maxPairs: number;
  }> = [
    {
      id: 'glue_elbow_R',
      name: 'Right Elbow Seam',
      nameZh: '右肘接缝胶水',
      partAId: 'arm_R_upper',
      partBId: 'arm_R_forearm',
      maxDistPx: 12,
      weightA: 0.5,
      intensity: 0.5,
      maxPairs: 24,
    },
    {
      id: 'glue_elbow_L',
      name: 'Left Elbow Seam',
      nameZh: '左肘接缝胶水',
      partAId: 'arm_L_upper',
      partBId: 'arm_L_forearm',
      maxDistPx: 12,
      weightA: 0.5,
      intensity: 0.5,
      maxPairs: 24,
    },
    {
      id: 'glue_wrist_R',
      name: 'Right Wrist Seam',
      nameZh: '右腕接缝胶水',
      partAId: 'arm_R_forearm',
      partBId: 'hand_R',
      maxDistPx: 12,
      weightA: 0.5,
      intensity: 0.5,
      maxPairs: 16,
    },
    {
      id: 'glue_wrist_L',
      name: 'Left Wrist Seam',
      nameZh: '左腕接缝胶水',
      partAId: 'arm_L_forearm',
      partBId: 'hand_L',
      maxDistPx: 12,
      weightA: 0.5,
      intensity: 0.5,
      maxPairs: 16,
    },
  ];

  for (const spec of defaultGlueSpecs) {
    const partA = partMap.get(spec.partAId);
    const partB = partMap.get(spec.partBId);
    if (!partA || !partB) continue;
    const glue = buildAutoGlueBinding(partA, partB, spec);
    if (glue) {
      glues.push(glue);
    }
  }

  return {
    version: '2.0',
    deformers,
    artMeshes,
    glues,
  };
}

export const compileAutoDeformerTree = compileAutoRig;
