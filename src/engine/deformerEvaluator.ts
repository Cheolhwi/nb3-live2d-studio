import type {
  ArtMeshNode,
  BoneOverride,
  BoneOverrideMap,
  DeformerNode,
  DeformerTree,
  GlueBinding,
  RotationDeformer,
  WarpDeformer,
} from '../types/deformerTree';
import type { Live2DPartMeta, ParamId, ParamValues } from '../types/live2d';

/**
 * 100% generic, data-driven Live2D Cubism-style Deformer Tree & N-Dimensional Keyform Evaluator.
 * Contains zero hardcoded part or deformer identifiers.
 */

const DEG_TO_RAD = Math.PI / 180;

export interface AxisBracket {
  paramId: ParamId;
  lowIndex: number;
  highIndex: number;
  t: number;
}

export interface NDimWeightResult {
  brackets: AxisBracket[];
  dims: number[];
  /** Flat row-major indices of active keyform corners */
  indices: number[];
  /** Multilinear interpolation weights corresponding to `indices` (sum === 1) */
  weights: number[];
}

export interface EvaluatedRotationState {
  type: 'rotation';
  id: string;
  tx: number;
  ty: number;
  angleDeg: number;
  angleRad: number;
  cos: number;
  sin: number;
  scaleX: number;
  scaleY: number;
  opacity: number;
  /** Bottom-up ancestor chain (immediate parent -> ... -> root), excluding self */
  parentChain: string[];
}

export interface EvaluatedWarpState {
  type: 'warp';
  id: string;
  cols: number;
  rows: number;
  dx: Float32Array;
  dy: Float32Array;
  opacity: number;
  /** Bottom-up ancestor chain (immediate parent -> ... -> root), excluding self */
  parentChain: string[];
}

export type EvaluatedDeformerState = EvaluatedRotationState | EvaluatedWarpState;

export interface EvaluatedDeformerTree {
  states: Map<string, EvaluatedDeformerState>;
  nodeMap: Map<string, DeformerNode>;
}

export interface TransformedPoint {
  x: number;
  y: number;
  opacity: number;
}

export interface EvaluatedArtMeshResult {
  partId: string;
  opacity: number;
  drawOrder: number;
  cheekBlush: number;
  sparkleBoost: number;
}

export interface WarpWorldCage {
  type: 'warp';
  deformerId: string;
  cols: number;
  rows: number;
  /** Live world-space positions of the (cols + 1) * (rows + 1) control points in row-major order */
  points: [number, number][];
  /** Rest-space positions of the control points before self warp or ancestor transforms */
  restPoints: [number, number][];
  opacity: number;
}

export interface RotationWorldGizmo {
  type: 'rotation';
  deformerId: string;
  /** Live world-space origin of the rotation deformer */
  origin: [number, number];
  /** Live world-space local +X axis tangent vector */
  axisX: [number, number];
  /** Live world-space local +Y axis tangent vector */
  axisY: [number, number];
  /** World-space angle in radians of local +X axis */
  worldAngleRad: number;
  opacity: number;
}

export type DeformerWorldCage = WarpWorldCage | RotationWorldGizmo;

interface ResolvedChainStep {
  node: DeformerNode;
  state: EvaluatedDeformerState;
}

interface ActiveCoarseGrid {
  cols: number;
  rows: number;
  interp: 'bilinear' | 'cubicBezier';
  dx: Float32Array;
  dy: Float32Array;
}

function clamp01(v: number): number {
  return v <= 0 ? 0 : v >= 1 ? 1 : v;
}

/**
 * Converts an N-dimensional index tuple into a flat row-major table index.
 */
export function getKeyformFlatIndex(indices: readonly number[], dims: readonly number[]): number {
  const n = Math.min(indices.length, dims.length);
  let flat = 0;
  for (let d = 0; d < n; d++) {
    flat = flat * dims[d] + indices[d];
  }
  return flat;
}

/**
 * Evaluates exact N-dimensional multilinear interpolation brackets & corner weights
 * for any N >= 0 (N=0 constant, N=1 linear, N=2 bilinear, N=3 trilinear, etc.)
 * with clamping at each parameter's outer keyform ticks.
 */
export function evalNDimWeights(
  paramIds: readonly ParamId[],
  keyValues: readonly (readonly number[])[],
  params: Partial<ParamValues>
): NDimWeightResult {
  const n = Math.min(paramIds.length, keyValues.length);
  if (n === 0) {
    return {
      brackets: [],
      dims: [],
      indices: [0],
      weights: [1],
    };
  }

  const brackets: AxisBracket[] = new Array(n);
  const dims: number[] = new Array(n);

  let indices: number[] = [0];
  let weights: number[] = [1];

  for (let d = 0; d < n; d++) {
    const paramId = paramIds[d];
    const ticks = keyValues[d];
    const dim = ticks ? ticks.length : 0;
    const safeDim = Math.max(1, dim);
    dims[d] = safeDim;

    const rawVal = params[paramId];
    const val = typeof rawVal === 'number' && Number.isFinite(rawVal) ? rawVal : 0;

    let lowIndex = 0;
    let highIndex = 0;
    let t = 0;

    if (dim <= 1) {
      lowIndex = 0;
      highIndex = 0;
      t = 0;
    } else if (val <= ticks[0]) {
      lowIndex = 0;
      highIndex = 0;
      t = 0;
    } else if (val >= ticks[dim - 1]) {
      lowIndex = dim - 1;
      highIndex = dim - 1;
      t = 0;
    } else {
      for (let k = 0; k < dim - 1; k++) {
        const t0 = ticks[k];
        const t1 = ticks[k + 1];
        if (val <= t1) {
          if (val === t0 || t1 <= t0) {
            lowIndex = k;
            highIndex = k;
            t = 0;
          } else if (val === t1) {
            lowIndex = k + 1;
            highIndex = k + 1;
            t = 0;
          } else {
            lowIndex = k;
            highIndex = k + 1;
            t = (val - t0) / (t1 - t0);
          }
          break;
        }
      }
    }

    brackets[d] = { paramId, lowIndex, highIndex, t };

    if (lowIndex === highIndex) {
      for (let i = 0; i < indices.length; i++) {
        indices[i] = indices[i] * safeDim + lowIndex;
      }
    } else {
      const w0 = 1 - t;
      const w1 = t;
      const prevLen = indices.length;
      const nextIndices = new Array<number>(prevLen * 2);
      const nextWeights = new Array<number>(prevLen * 2);
      let outPtr = 0;
      for (let i = 0; i < prevLen; i++) {
        const baseIdx = indices[i] * safeDim;
        const baseW = weights[i];
        nextIndices[outPtr] = baseIdx + lowIndex;
        nextWeights[outPtr] = baseW * w0;
        outPtr++;
        nextIndices[outPtr] = baseIdx + highIndex;
        nextWeights[outPtr] = baseW * w1;
        outPtr++;
      }
      indices = nextIndices;
      weights = nextWeights;
    }
  }

  return { brackets, dims, indices, weights };
}

/**
 * Evaluates C1-extended cubic Bernstein weights into 4 scalar slots:
 * - Exact cubic Bernstein basis on [0, 1]
 * - C1-continuous linear tangent extrapolation for t < 0 and t > 1
 *   (sum of weights is identically 1 everywhere)
 */
function evalCubicWeights1D(t: number, out: Float64Array, offset: number): void {
  if (t < 0) {
    const t3 = 3 * t;
    out[offset] = 1 - t3;
    out[offset + 1] = t3;
    out[offset + 2] = 0;
    out[offset + 3] = 0;
  } else if (t > 1) {
    const e3 = 3 * (t - 1);
    out[offset] = 0;
    out[offset + 1] = 0;
    out[offset + 2] = -e3;
    out[offset + 3] = 1 + e3;
  } else {
    const s = 1 - t;
    const s2 = s * s;
    const t2 = t * t;
    out[offset] = s2 * s;
    out[offset + 1] = 3 * s2 * t;
    out[offset + 2] = 3 * s * t2;
    out[offset + 3] = t2 * t;
  }
}

const SCRATCH_BERNSTEIN = new Float64Array(8);
const SCRATCH_DISP = new Float64Array(2);
const SCRATCH_PT = new Float64Array(2);
const SCRATCH_SKIN_CUR = new Float64Array(2);
const SCRATCH_SKIN_XP = new Float64Array(2);
const SCRATCH_SKIN_XM = new Float64Array(2);
const SCRATCH_SKIN_YP = new Float64Array(2);
const SCRATCH_SKIN_YM = new Float64Array(2);

/**
 * Internal allocation-free warp displacement evaluator writing `[dx, dy]` into `out[0..1]`.
 */
function evalWarpDisplacementInto(
  u: number,
  v: number,
  cols: number,
  rows: number,
  dx: ArrayLike<number>,
  dy: ArrayLike<number>,
  interp: 'bilinear' | 'cubicBezier',
  out: Float64Array
): void {
  if (cols < 1 || rows < 1) {
    out[0] = dx.length > 0 ? dx[0] : 0;
    out[1] = dy.length > 0 ? dy[0] : 0;
    return;
  }

  if (interp === 'cubicBezier' && cols === 3 && rows === 3 && dx.length >= 16 && dy.length >= 16) {
    evalCubicWeights1D(u, SCRATCH_BERNSTEIN, 0);
    evalCubicWeights1D(v, SCRATCH_BERNSTEIN, 4);
    const bu0 = SCRATCH_BERNSTEIN[0];
    const bu1 = SCRATCH_BERNSTEIN[1];
    const bu2 = SCRATCH_BERNSTEIN[2];
    const bu3 = SCRATCH_BERNSTEIN[3];

    let accX = 0;
    let accY = 0;
    for (let j = 0; j < 4; j++) {
      const bv = SCRATCH_BERNSTEIN[4 + j];
      if (bv === 0) continue;
      const row = j * 4;
      const rx =
        bu0 * dx[row] + bu1 * dx[row + 1] + bu2 * dx[row + 2] + bu3 * dx[row + 3];
      const ry =
        bu0 * dy[row] + bu1 * dy[row + 1] + bu2 * dy[row + 2] + bu3 * dy[row + 3];
      accX += bv * rx;
      accY += bv * ry;
    }
    out[0] = accX;
    out[1] = accY;
    return;
  }

  // Piecewise bilinear grid cell interpolation with smooth linear boundary extension outside [0, 1]
  const stride = cols + 1;
  const su = u * cols;
  const sv = v * rows;
  const c0 = Math.max(0, Math.min(cols - 1, Math.floor(su)));
  const r0 = Math.max(0, Math.min(rows - 1, Math.floor(sv)));
  const fu = su - c0;
  const fv = sv - r0;

  const i00 = r0 * stride + c0;
  const i10 = i00 + 1;
  const i01 = i00 + stride;
  const i11 = i01 + 1;

  const omFu = 1 - fu;
  const omFv = 1 - fv;
  const w00 = omFu * omFv;
  const w10 = fu * omFv;
  const w01 = omFu * fv;
  const w11 = fu * fv;

  out[0] =
    w00 * (dx[i00] ?? 0) +
    w10 * (dx[i10] ?? 0) +
    w01 * (dx[i01] ?? 0) +
    w11 * (dx[i11] ?? 0);
  out[1] =
    w00 * (dy[i00] ?? 0) +
    w10 * (dy[i10] ?? 0) +
    w01 * (dy[i01] ?? 0) +
    w11 * (dy[i11] ?? 0);
}

/**
 * Evaluates a warp deformer displacement `(dx, dy)` at normalized coordinates `(u, v)`.
 * - `cubicBezier` with `cols === 3 && rows === 3`: exact bicubic Bezier patch inside `[0, 1]`,
 *   with C1-continuous linear tangent extrapolation outside `[0, 1]`.
 * - `bilinear` (or non-3x3 grids): piecewise bilinear interpolation with linear boundary extension.
 */
export function evalWarpDisplacement(
  u: number,
  v: number,
  cols: number,
  rows: number,
  dx: ArrayLike<number>,
  dy: ArrayLike<number>,
  interp: 'bilinear' | 'cubicBezier'
): [number, number] {
  evalWarpDisplacementInto(u, v, cols, rows, dx, dy, interp, SCRATCH_DISP);
  return [SCRATCH_DISP[0], SCRATCH_DISP[1]];
}

/**
 * Builds the cycle-safe bottom-up ancestor chain (parent -> grandparent -> ... -> root)
 * for a given deformer node, excluding the node itself.
 */
function buildAncestorChain(
  node: DeformerNode,
  nodeMap: Map<string, DeformerNode>
): string[] {
  const chain: string[] = [];
  const visited = new Set<string>([node.id]);
  let curId = node.parentId;
  while (curId !== null && !visited.has(curId)) {
    const parent = nodeMap.get(curId);
    if (!parent) break;
    visited.add(curId);
    chain.push(curId);
    curId = parent.parentId;
  }
  return chain;
}

function evaluateRotationDeformer(
  node: RotationDeformer,
  params: Partial<ParamValues>,
  parentChain: string[],
  override?: BoneOverride
): EvaluatedRotationState {
  let tx = 0;
  let ty = 0;
  let angleDeg = 0;
  let scaleX = 1;
  let scaleY = 1;
  let opacity = 1;

  for (let b = 0; b < node.bindings.length; b++) {
    const binding = node.bindings[b];
    if (binding.keyforms.length === 0) continue;

    const { indices, weights } = evalNDimWeights(binding.paramIds, binding.keyValues, params);
    let bTx = 0;
    let bTy = 0;
    let bAngleDeg = 0;
    let bScaleX = 0;
    let bScaleY = 0;
    let bOpacity = 0;

    for (let k = 0; k < indices.length; k++) {
      const w = weights[k];
      if (w === 0) continue;
      const kf = binding.keyforms[indices[k]];
      if (!kf) {
        bScaleX += w;
        bScaleY += w;
        bOpacity += w;
        continue;
      }
      bTx += w * kf.tx;
      bTy += w * kf.ty;
      bAngleDeg += w * kf.angleDeg;
      bScaleX += w * kf.scaleX;
      bScaleY += w * kf.scaleY;
      bOpacity += w * (kf.opacity ?? 1);
    }

    tx += bTx;
    ty += bTy;
    angleDeg += bAngleDeg;
    scaleX *= bScaleX;
    scaleY *= bScaleY;
    opacity *= bOpacity;
  }

  if (override) {
    if (override.mode === 'override') {
      if (override.tx !== undefined && Number.isFinite(override.tx)) tx = override.tx;
      if (override.ty !== undefined && Number.isFinite(override.ty)) ty = override.ty;
      if (override.angleDeg !== undefined && Number.isFinite(override.angleDeg)) {
        angleDeg = override.angleDeg;
      }
      if (override.scaleX !== undefined && Number.isFinite(override.scaleX)) {
        scaleX = override.scaleX;
      }
      if (override.scaleY !== undefined && Number.isFinite(override.scaleY)) {
        scaleY = override.scaleY;
      }
      if (override.opacity !== undefined && Number.isFinite(override.opacity)) {
        opacity = override.opacity;
      }
    } else {
      if (override.tx !== undefined && Number.isFinite(override.tx)) tx += override.tx;
      if (override.ty !== undefined && Number.isFinite(override.ty)) ty += override.ty;
      if (override.angleDeg !== undefined && Number.isFinite(override.angleDeg)) {
        angleDeg += override.angleDeg;
      }
      if (override.scaleX !== undefined && Number.isFinite(override.scaleX)) {
        scaleX *= override.scaleX;
      }
      if (override.scaleY !== undefined && Number.isFinite(override.scaleY)) {
        scaleY *= override.scaleY;
      }
      if (override.opacity !== undefined && Number.isFinite(override.opacity)) {
        opacity *= override.opacity;
      }
    }
  }

  const angleRad = angleDeg * DEG_TO_RAD;
  return {
    type: 'rotation',
    id: node.id,
    tx,
    ty,
    angleDeg,
    angleRad,
    cos: Math.cos(angleRad),
    sin: Math.sin(angleRad),
    scaleX,
    scaleY,
    opacity: clamp01(opacity),
    parentChain,
  };
}

function evaluateWarpDeformer(
  node: WarpDeformer,
  params: Partial<ParamValues>,
  parentChain: string[]
): EvaluatedWarpState {
  const cpCount = (node.cols + 1) * (node.rows + 1);
  const dx = new Float32Array(cpCount);
  const dy = new Float32Array(cpCount);
  let opacity = 1;

  for (let b = 0; b < node.bindings.length; b++) {
    const binding = node.bindings[b];
    if (binding.keyforms.length === 0) continue;

    const { indices, weights } = evalNDimWeights(binding.paramIds, binding.keyValues, params);
    let bOpacity = 0;

    for (let k = 0; k < indices.length; k++) {
      const w = weights[k];
      if (w === 0) continue;
      const kf = binding.keyforms[indices[k]];
      if (!kf) {
        bOpacity += w;
        continue;
      }
      bOpacity += w * (kf.opacity ?? 1);
      const len = Math.min(cpCount, kf.dx.length, kf.dy.length);
      for (let c = 0; c < len; c++) {
        dx[c] += w * kf.dx[c];
        dy[c] += w * kf.dy[c];
      }
    }

    opacity *= bOpacity;
  }

  return {
    type: 'warp',
    id: node.id,
    cols: node.cols,
    rows: node.rows,
    dx,
    dy,
    opacity: clamp01(opacity),
    parentChain,
  };
}

/**
 * Evaluates all deformers in the tree ONCE per frame, returning each deformer's active
 * combined TRS or warp grid state, a fast node lookup map, and cycle-safe ancestor chains.
 * Optional `boneOverrides` apply direct per-RotationDeformer additive or override TRS/opacity
 * transforms on top of evaluated keyform poses.
 */
export function evaluateDeformerStates(
  tree: DeformerTree,
  params: Partial<ParamValues>,
  boneOverrides?: BoneOverrideMap
): EvaluatedDeformerTree {
  const nodeMap = new Map<string, DeformerNode>();
  for (let i = 0; i < tree.deformers.length; i++) {
    const d = tree.deformers[i];
    nodeMap.set(d.id, d);
  }

  const states = new Map<string, EvaluatedDeformerState>();
  for (let i = 0; i < tree.deformers.length; i++) {
    const node = tree.deformers[i];
    const parentChain = buildAncestorChain(node, nodeMap);
    if (node.type === 'rotation') {
      states.set(
        node.id,
        evaluateRotationDeformer(node, params, parentChain, boneOverrides?.[node.id])
      );
    } else {
      states.set(node.id, evaluateWarpDeformer(node, params, parentChain));
    }
  }

  return { states, nodeMap };
}

/**
 * Transforms a single point `(x, y)` bottom-up through a list of deformer IDs,
 * also accumulating multiplicative inherited opacity.
 */
export function transformPointThroughChain(
  x: number,
  y: number,
  chain: readonly string[],
  states: Map<string, EvaluatedDeformerState>,
  nodeMap: Map<string, DeformerNode>
): TransformedPoint {
  let px = x;
  let py = y;
  let opacity = 1;

  for (let i = 0; i < chain.length; i++) {
    const id = chain[i];
    const node = nodeMap.get(id);
    const state = states.get(id);
    if (!node || !state) continue;

    if (state.type === 'rotation' && node.type === 'rotation') {
      const ox = node.origin[0];
      const oy = node.origin[1];
      const lx = (px - ox) * state.scaleX;
      const ly = (py - oy) * state.scaleY;
      px = ox + (lx * state.cos - ly * state.sin) + state.tx;
      py = oy + (lx * state.sin + ly * state.cos) + state.ty;
      opacity *= state.opacity;
    } else if (state.type === 'warp' && node.type === 'warp') {
      const b = node.bounds;
      const u = b.w !== 0 ? (px - b.x) / b.w : 0;
      const v = b.h !== 0 ? (py - b.y) / b.h : 0;
      evalWarpDisplacementInto(u, v, node.cols, node.rows, state.dx, state.dy, node.interp, SCRATCH_DISP);
      px += SCRATCH_DISP[0];
      py += SCRATCH_DISP[1];
      opacity *= state.opacity;
    }
  }

  return { x: px, y: py, opacity: clamp01(opacity) };
}

/**
 * Resolves the full bottom-up deformer chain starting at `parentDeformerId` (inclusive).
 */
function resolveArtMeshChain(
  parentDeformerId: string | null,
  states: Map<string, EvaluatedDeformerState>,
  nodeMap: Map<string, DeformerNode>
): ResolvedChainStep[] {
  if (parentDeformerId === null) return [];
  const parentNode = nodeMap.get(parentDeformerId);
  const parentState = states.get(parentDeformerId);
  if (!parentNode || !parentState) return [];

  const steps: ResolvedChainStep[] = [{ node: parentNode, state: parentState }];
  const ancestors = parentState.parentChain;
  for (let i = 0; i < ancestors.length; i++) {
    const id = ancestors[i];
    const n = nodeMap.get(id);
    const s = states.get(id);
    if (n && s) {
      steps.push({ node: n, state: s });
    }
  }
  return steps;
}

/**
 * Allocation-free float64 evaluation of a pre-resolved deformer chain, writing `[x, y]` into `out`.
 */
function applyResolvedChainInto(
  x: number,
  y: number,
  steps: readonly ResolvedChainStep[],
  out: Float64Array
): void {
  let px = x;
  let py = y;
  for (let s = 0; s < steps.length; s++) {
    const step = steps[s];
    const node = step.node;
    const st = step.state;
    if (st.type === 'rotation' && node.type === 'rotation') {
      const ox = node.origin[0];
      const oy = node.origin[1];
      const lx = (px - ox) * st.scaleX;
      const ly = (py - oy) * st.scaleY;
      px = ox + (lx * st.cos - ly * st.sin) + st.tx;
      py = oy + (lx * st.sin + ly * st.cos) + st.ty;
    } else if (st.type === 'warp' && node.type === 'warp') {
      const b = node.bounds;
      const u = b.w !== 0 ? (px - b.x) / b.w : 0;
      const vv = b.h !== 0 ? (py - b.y) / b.h : 0;
      evalWarpDisplacementInto(u, vv, node.cols, node.rows, st.dx, st.dy, node.interp, SCRATCH_DISP);
      px += SCRATCH_DISP[0];
      py += SCRATCH_DISP[1];
    }
  }
  out[0] = px;
  out[1] = py;
}

interface ResolvedSkinningContext {
  boneChains: ResolvedChainStep[][];
  boneOpacities: number[];
  preSkinSteps: ResolvedChainStep[];
  preSkinOpacity: number;
}

/**
 * Pre-resolves bone ancestor chains and any local pre-skinning deformer steps
 * (such as `D_body_inner` / `D_jacket` sitting under a shared ancestor like `D_body_sway`
 * without double-applying shared ancestors already included in each bone chain).
 */
function resolveSkinningContext(
  meshNode: ArtMeshNode,
  chainSteps: readonly ResolvedChainStep[],
  states: Map<string, EvaluatedDeformerState>,
  nodeMap: Map<string, DeformerNode>
): ResolvedSkinningContext | null {
  const skinning = meshNode.skinning;
  if (!skinning || skinning.boneIds.length === 0 || skinning.influencesPerVertex <= 0) {
    return null;
  }

  const boneCount = skinning.boneIds.length;
  const boneChains: ResolvedChainStep[][] = new Array(boneCount);
  const boneOpacities: number[] = new Array(boneCount);
  const boneNodeSet = new Set<string>();

  for (let b = 0; b < boneCount; b++) {
    const bChain = resolveArtMeshChain(skinning.boneIds[b], states, nodeMap);
    boneChains[b] = bChain;
    let op = 1;
    for (let s = 0; s < bChain.length; s++) {
      boneNodeSet.add(bChain[s].node.id);
      op *= bChain[s].state.opacity;
    }
    boneOpacities[b] = op;
  }

  const preSkinSteps: ResolvedChainStep[] = [];
  let preSkinOpacity = 1;
  for (let s = 0; s < chainSteps.length; s++) {
    const step = chainSteps[s];
    if (boneNodeSet.has(step.node.id)) break;
    preSkinSteps.push(step);
    preSkinOpacity *= step.state.opacity;
  }

  return { boneChains, boneOpacities, preSkinSteps, preSkinOpacity };
}

/**
 * Evaluates an ArtMesh node:
 * 1. Combines all `meshNode.bindings` (per-vertex deltas, coarse-grid warp deltas, local TRS,
 *    opacity, drawOrderOffset, cheekBlush, sparkleBoost).
 * 2. Transforms every vertex in float64 through `meshNode.parentDeformerId`'s ancestor chain
 *    (or multi-bone Linear Blend Skinning when `meshNode.skinning` is present).
 * 3. Adds `explodeOffset` and writes the final vertex positions into `outPositions`.
 */
export function evaluateArtMesh(
  meshNode: ArtMeshNode,
  partMeta: Live2DPartMeta,
  basePositions: Float32Array,
  uvs: Float32Array,
  outPositions: Float32Array,
  states: Map<string, EvaluatedDeformerState>,
  nodeMap: Map<string, DeformerNode>,
  params: Partial<ParamValues>,
  explodeOffset: readonly [number, number] = [0, 0],
  canvasSize?: readonly [number, number]
): EvaluatedArtMeshResult {
  const coordCount = Math.min(basePositions.length, outPositions.length);
  const vertCount = coordCount >> 1;

  // Evaluate all ArtMesh parameter bindings
  let localTx = 0;
  let localTy = 0;
  let localAngleDeg = 0;
  let localScaleX = 1;
  let localScaleY = 1;
  let localOpacity = 1;
  let drawOrder = meshNode.baseDrawOrder;
  let cheekBlush = 0;
  let sparkleBoost = 0;

  let perVertexDelta: Float64Array | null = null;
  let coarseGrids: ActiveCoarseGrid[] | null = null;

  for (let b = 0; b < meshNode.bindings.length; b++) {
    const binding = meshNode.bindings[b];
    if (binding.keyforms.length === 0) continue;

    const { indices, weights } = evalNDimWeights(binding.paramIds, binding.keyValues, params);
    let bTx = 0;
    let bTy = 0;
    let bAngleDeg = 0;
    let bScaleX = 0;
    let bScaleY = 0;
    let bOpacity = 0;
    let bDrawOrderOffset = 0;
    let bCheekBlush = 0;
    let bSparkleBoost = 0;

    const isCoarseGrid = binding.gridCols !== undefined && binding.gridRows !== undefined;
    let gridDx: Float32Array | null = null;
    let gridDy: Float32Array | null = null;
    const gridCpCount = isCoarseGrid ? (binding.gridCols! + 1) * (binding.gridRows! + 1) : 0;

    for (let k = 0; k < indices.length; k++) {
      const w = weights[k];
      if (w === 0) continue;
      const kf = binding.keyforms[indices[k]];
      if (!kf) {
        bScaleX += w;
        bScaleY += w;
        bOpacity += w;
        continue;
      }

      bTx += w * (kf.tx ?? 0);
      bTy += w * (kf.ty ?? 0);
      bAngleDeg += w * (kf.angleDeg ?? 0);
      bScaleX += w * (kf.scaleX ?? 1);
      bScaleY += w * (kf.scaleY ?? 1);
      bOpacity += w * (kf.opacity ?? 1);
      bDrawOrderOffset += w * (kf.drawOrderOffset ?? 0);
      bCheekBlush += w * (kf.cheekBlush ?? 0);
      bSparkleBoost += w * (kf.sparkleBoost ?? 0);

      if (kf.dx !== undefined || kf.dy !== undefined) {
        const kfDx = kf.dx;
        const kfDy = kf.dy;
        if (isCoarseGrid) {
          if (gridDx === null) {
            gridDx = new Float32Array(gridCpCount);
            gridDy = new Float32Array(gridCpCount);
          }
          if (kfDx) {
            const len = Math.min(gridCpCount, kfDx.length);
            for (let c = 0; c < len; c++) gridDx[c] += w * kfDx[c];
          }
          if (kfDy) {
            const len = Math.min(gridCpCount, kfDy.length);
            for (let c = 0; c < len; c++) gridDy![c] += w * kfDy[c];
          }
        } else {
          if (perVertexDelta === null) {
            perVertexDelta = new Float64Array(vertCount * 2);
          }
          if (kfDx) {
            const len = Math.min(vertCount, kfDx.length);
            for (let v = 0; v < len; v++) perVertexDelta[v * 2] += w * kfDx[v];
          }
          if (kfDy) {
            const len = Math.min(vertCount, kfDy.length);
            for (let v = 0; v < len; v++) perVertexDelta[v * 2 + 1] += w * kfDy[v];
          }
        }
      }
    }

    if (isCoarseGrid && gridDx !== null && gridDy !== null) {
      if (coarseGrids === null) coarseGrids = [];
      coarseGrids.push({
        cols: binding.gridCols!,
        rows: binding.gridRows!,
        interp: binding.interp ?? 'bilinear',
        dx: gridDx,
        dy: gridDy,
      });
    }

    localTx += bTx;
    localTy += bTy;
    localAngleDeg += bAngleDeg;
    localScaleX *= bScaleX;
    localScaleY *= bScaleY;
    localOpacity *= bOpacity;
    drawOrder += bDrawOrderOffset;
    cheekBlush += bCheekBlush;
    sparkleBoost += bSparkleBoost;
  }

  // Local transform pivot in canvas px
  let pivotX: number;
  let pivotY: number;
  if (meshNode.pivot !== undefined) {
    pivotX = meshNode.pivot[0];
    pivotY = meshNode.pivot[1];
  } else if (canvasSize !== undefined) {
    pivotX = partMeta.pivot[0] * canvasSize[0];
    pivotY = partMeta.pivot[1] * canvasSize[1];
  } else {
    pivotX = partMeta.bounds.x + partMeta.bounds.w * 0.5;
    pivotY = partMeta.bounds.y + partMeta.bounds.h * 0.5;
  }

  const hasLocalTRS =
    localTx !== 0 ||
    localTy !== 0 ||
    localAngleDeg !== 0 ||
    localScaleX !== 1 ||
    localScaleY !== 1;
  const localRad = localAngleDeg * DEG_TO_RAD;
  const localCos = hasLocalTRS ? Math.cos(localRad) : 1;
  const localSin = hasLocalTRS ? Math.sin(localRad) : 0;

  // Pre-resolve deformer ancestor chain once for this ArtMesh
  const chainSteps = resolveArtMeshChain(meshNode.parentDeformerId, states, nodeMap);
  const skinCtx = resolveSkinningContext(meshNode, chainSteps, states, nodeMap);
  const skinning = skinCtx !== null ? meshNode.skinning! : null;

  let chainOpacity = 1;
  if (skinCtx === null) {
    for (let s = 0; s < chainSteps.length; s++) {
      chainOpacity *= chainSteps[s].state.opacity;
    }
  }

  const boneWeightTotals = skinCtx !== null ? new Float64Array(skinCtx.boneChains.length) : null;
  const expX = explodeOffset[0];
  const expY = explodeOffset[1];
  const stepCount = chainSteps.length;

  for (let v = 0; v < vertCount; v++) {
    const idx = v * 2;
    let x = basePositions[idx];
    let y = basePositions[idx + 1];

    // 1. Local per-vertex mesh deltas
    if (perVertexDelta !== null) {
      x += perVertexDelta[idx];
      y += perVertexDelta[idx + 1];
    }

    // 2. Local coarse-grid warp deltas sampled at vertex UV
    if (coarseGrids !== null) {
      const u = uvs[idx];
      const vv = uvs[idx + 1];
      for (let g = 0; g < coarseGrids.length; g++) {
        const grid = coarseGrids[g];
        evalWarpDisplacementInto(u, vv, grid.cols, grid.rows, grid.dx, grid.dy, grid.interp, SCRATCH_DISP);
        x += SCRATCH_DISP[0];
        y += SCRATCH_DISP[1];
      }
    }

    // 3. Local TRS around ArtMesh pivot
    if (hasLocalTRS) {
      const lx = (x - pivotX) * localScaleX;
      const ly = (y - pivotY) * localScaleY;
      x = pivotX + (lx * localCos - ly * localSin) + localTx;
      y = pivotY + (lx * localSin + ly * localCos) + localTy;
    }

    // 4. Multi-bone LBS skinning OR single parent deformer chain (bottom-up in float64)
    if (skinCtx !== null && skinning !== null) {
      const inf = skinning.influencesPerVertex;
      const sBase = v * inf;
      if (sBase + inf <= skinning.boneIndices.length && sBase + inf <= skinning.boneWeights.length) {
        if (skinCtx.preSkinSteps.length > 0) {
          applyResolvedChainInto(x, y, skinCtx.preSkinSteps, SCRATCH_PT);
          x = SCRATCH_PT[0];
          y = SCRATCH_PT[1];
        }
        let sumX = 0;
        let sumY = 0;
        let wSum = 0;
        for (let k = 0; k < inf; k++) {
          const w = skinning.boneWeights[sBase + k];
          if (!Number.isFinite(w) || w === 0) continue;
          const bIdx = skinning.boneIndices[sBase + k];
          const bChain = skinCtx.boneChains[bIdx];
          if (bChain && bChain.length > 0) {
            applyResolvedChainInto(x, y, bChain, SCRATCH_PT);
            sumX += w * SCRATCH_PT[0];
            sumY += w * SCRATCH_PT[1];
          } else {
            sumX += w * x;
            sumY += w * y;
          }
          wSum += w;
          if (boneWeightTotals !== null && bIdx >= 0 && bIdx < boneWeightTotals.length) {
            boneWeightTotals[bIdx] += w;
          }
        }
        if (wSum > 1e-9) {
          const invW = 1 / wSum;
          x = sumX * invW;
          y = sumY * invW;
        }
      } else if (stepCount > 0) {
        applyResolvedChainInto(x, y, chainSteps, SCRATCH_PT);
        x = SCRATCH_PT[0];
        y = SCRATCH_PT[1];
      }
    } else if (stepCount > 0) {
      for (let s = 0; s < stepCount; s++) {
        const step = chainSteps[s];
        const node = step.node;
        const st = step.state;
        if (st.type === 'rotation' && node.type === 'rotation') {
          const ox = node.origin[0];
          const oy = node.origin[1];
          const lx = (x - ox) * st.scaleX;
          const ly = (y - oy) * st.scaleY;
          x = ox + (lx * st.cos - ly * st.sin) + st.tx;
          y = oy + (lx * st.sin + ly * st.cos) + st.ty;
        } else if (st.type === 'warp' && node.type === 'warp') {
          const b = node.bounds;
          const u = b.w !== 0 ? (x - b.x) / b.w : 0;
          const vv = b.h !== 0 ? (y - b.y) / b.h : 0;
          evalWarpDisplacementInto(u, vv, node.cols, node.rows, st.dx, st.dy, node.interp, SCRATCH_DISP);
          x += SCRATCH_DISP[0];
          y += SCRATCH_DISP[1];
        }
      }
    }

    // 5. Explode offset
    outPositions[idx] = x + expX;
    outPositions[idx + 1] = y + expY;
  }

  if (skinCtx !== null && boneWeightTotals !== null) {
    let totalW = 0;
    let weightedOp = 0;
    for (let b = 0; b < boneWeightTotals.length; b++) {
      const tw = boneWeightTotals[b];
      if (tw > 0) {
        totalW += tw;
        weightedOp += tw * skinCtx.boneOpacities[b];
      }
    }
    const skinOpacity = totalW > 1e-9 ? weightedOp / totalW : 1;
    chainOpacity = skinCtx.preSkinOpacity * skinOpacity;
  }

  return {
    partId: meshNode.partId,
    opacity: clamp01(partMeta.opacity * localOpacity * chainOpacity),
    drawOrder,
    cheekBlush: Math.max(0, cheekBlush),
    sparkleBoost: Math.max(0, sparkleBoost),
  };
}

function findDeformerNode(
  deformerId: string,
  tree: DeformerTree,
  nodeMap: Map<string, DeformerNode>
): DeformerNode | undefined {
  const fromMap = nodeMap.get(deformerId);
  if (fromMap) return fromMap;
  for (let i = 0; i < tree.deformers.length; i++) {
    if (tree.deformers[i].id === deformerId) return tree.deformers[i];
  }
  return undefined;
}

/**
 * UI overlay utility: computes the live world-space control cage of a `WarpDeformer`
 * (transformed by itself AND all its ancestors) or the live world-space origin & rotated
 * local axes of a `RotationDeformer`.
 */
export function computeDeformerWorldCage(
  deformerId: string,
  tree: DeformerTree,
  states: Map<string, EvaluatedDeformerState>,
  nodeMap: Map<string, DeformerNode>
): DeformerWorldCage | null {
  const node = findDeformerNode(deformerId, tree, nodeMap);
  const state = states.get(deformerId);
  if (!node || !state) return null;

  if (node.type === 'warp' && state.type === 'warp') {
    const cols = node.cols;
    const rows = node.rows;
    const cpCount = (cols + 1) * (rows + 1);
    const points: [number, number][] = new Array(cpCount);
    const restPoints: [number, number][] = new Array(cpCount);

    let chainOpacity = 1;
    let idx = 0;
    for (let r = 0; r <= rows; r++) {
      const v = rows > 0 ? r / rows : 0;
      const ry = node.bounds.y + v * node.bounds.h;
      for (let c = 0; c <= cols; c++) {
        const u = cols > 0 ? c / cols : 0;
        const rx = node.bounds.x + u * node.bounds.w;
        restPoints[idx] = [rx, ry];

        const lx = rx + (state.dx[idx] ?? 0);
        const ly = ry + (state.dy[idx] ?? 0);
        const world = transformPointThroughChain(lx, ly, state.parentChain, states, nodeMap);
        points[idx] = [world.x, world.y];
        chainOpacity = world.opacity;
        idx++;
      }
    }

    return {
      type: 'warp',
      deformerId,
      cols,
      rows,
      points,
      restPoints,
      opacity: clamp01(state.opacity * chainOpacity),
    };
  }

  if (node.type === 'rotation' && state.type === 'rotation') {
    const ox = node.origin[0];
    const oy = node.origin[1];
    const fullChain = [node.id, ...state.parentChain];
    const originWorld = transformPointThroughChain(ox, oy, fullChain, states, nodeMap);

    const eps = 1e-3;
    const inv2Eps = 0.5 / eps;

    const xp = transformPointThroughChain(ox + eps, oy, fullChain, states, nodeMap);
    const xm = transformPointThroughChain(ox - eps, oy, fullChain, states, nodeMap);
    let axX = (xp.x - xm.x) * inv2Eps;
    let axY = (xp.y - xm.y) * inv2Eps;

    const yp = transformPointThroughChain(ox, oy + eps, fullChain, states, nodeMap);
    const ym = transformPointThroughChain(ox, oy - eps, fullChain, states, nodeMap);
    let ayX = (yp.x - ym.x) * inv2Eps;
    let ayY = (yp.y - ym.y) * inv2Eps;

    // Fallback direction if local scale collapsed an axis to 0
    if (Math.hypot(axX, axY) < 1e-9) {
      const px = ox + state.tx;
      const py = oy + state.ty;
      const pPlus = transformPointThroughChain(
        px + state.cos * eps,
        py + state.sin * eps,
        state.parentChain,
        states,
        nodeMap
      );
      const pMinus = transformPointThroughChain(
        px - state.cos * eps,
        py - state.sin * eps,
        state.parentChain,
        states,
        nodeMap
      );
      axX = (pPlus.x - pMinus.x) * inv2Eps;
      axY = (pPlus.y - pMinus.y) * inv2Eps;
    }

    if (Math.hypot(ayX, ayY) < 1e-9) {
      const px = ox + state.tx;
      const py = oy + state.ty;
      const pPlus = transformPointThroughChain(
        px - state.sin * eps,
        py + state.cos * eps,
        state.parentChain,
        states,
        nodeMap
      );
      const pMinus = transformPointThroughChain(
        px + state.sin * eps,
        py - state.cos * eps,
        state.parentChain,
        states,
        nodeMap
      );
      ayX = (pPlus.x - pMinus.x) * inv2Eps;
      ayY = (pPlus.y - pMinus.y) * inv2Eps;
    }

    return {
      type: 'rotation',
      deformerId,
      origin: [originWorld.x, originWorld.y],
      axisX: [axX, axY],
      axisY: [ayX, ayY],
      worldAngleRad: Math.atan2(axY, axX),
      opacity: originWorld.opacity,
    };
  }

  return null;
}

/**
 * Converts a live world-space drag delta `(worldDx, worldDy)` on a deformer control point
 * into the exact local-space `(localDx, localDy)` to add to the active Keyform.
 *
 * Uses a 2x2 central-difference inverse Jacobian of the ancestor chain at the control point,
 * refined with Newton-Raphson iterations so both affine (rotation/scale) and nonlinear
 * (nested warp) ancestor chains invert cleanly to sub-pixel precision (< 1e-6 px).
 */
export function worldDeltaToDeformerLocalDelta(
  deformerId: string,
  cpIndex: number,
  worldDx: number,
  worldDy: number,
  tree: DeformerTree,
  states: Map<string, EvaluatedDeformerState>,
  nodeMap: Map<string, DeformerNode>
): [number, number] {
  if (worldDx === 0 && worldDy === 0) return [0, 0];

  const node = findDeformerNode(deformerId, tree, nodeMap);
  const state = states.get(deformerId);
  if (!node || !state) return [worldDx, worldDy];

  const ancestors = state.parentChain;
  if (ancestors.length === 0) {
    return [worldDx, worldDy];
  }

  // Locate pre-ancestor local coordinates of the dragged handle
  let lx0: number;
  let ly0: number;
  if (node.type === 'warp' && state.type === 'warp') {
    const stride = node.cols + 1;
    const cpCount = stride * (node.rows + 1);
    const safeIdx = Math.max(0, Math.min(cpCount - 1, cpIndex));
    const r = Math.floor(safeIdx / stride);
    const c = safeIdx - r * stride;
    const u = node.cols > 0 ? c / node.cols : 0;
    const v = node.rows > 0 ? r / node.rows : 0;
    lx0 = node.bounds.x + u * node.bounds.w + (state.dx[safeIdx] ?? 0);
    ly0 = node.bounds.y + v * node.bounds.h + (state.dy[safeIdx] ?? 0);
  } else if (node.type === 'rotation' && state.type === 'rotation') {
    lx0 = node.origin[0] + state.tx;
    ly0 = node.origin[1] + state.ty;
  } else {
    return [worldDx, worldDy];
  }

  const w0 = transformPointThroughChain(lx0, ly0, ancestors, states, nodeMap);
  const targetX = w0.x + worldDx;
  const targetY = w0.y + worldDy;

  const eps = 1e-3;
  const inv2Eps = 0.5 / eps;
  const maxIter = 8;

  let dlx = 0;
  let dly = 0;

  for (let iter = 0; iter < maxIter; iter++) {
    const curX = lx0 + dlx;
    const curY = ly0 + dly;
    const curW = iter === 0 ? w0 : transformPointThroughChain(curX, curY, ancestors, states, nodeMap);
    const ex = targetX - curW.x;
    const ey = targetY - curW.y;
    if (Math.hypot(ex, ey) < 1e-8) {
      break;
    }

    const fxp = transformPointThroughChain(curX + eps, curY, ancestors, states, nodeMap);
    const fxm = transformPointThroughChain(curX - eps, curY, ancestors, states, nodeMap);
    const fyp = transformPointThroughChain(curX, curY + eps, ancestors, states, nodeMap);
    const fym = transformPointThroughChain(curX, curY - eps, ancestors, states, nodeMap);

    const j00 = (fxp.x - fxm.x) * inv2Eps;
    const j10 = (fxp.y - fxm.y) * inv2Eps;
    const j01 = (fyp.x - fym.x) * inv2Eps;
    const j11 = (fyp.y - fym.y) * inv2Eps;

    const det = j00 * j11 - j01 * j10;
    if (Math.abs(det) < 1e-10) {
      if (iter === 0) return [worldDx, worldDy];
      break;
    }

    const invDet = 1 / det;
    dlx += (j11 * ex - j01 * ey) * invDet;
    dly += (-j10 * ex + j00 * ey) * invDet;
  }

  return [dlx, dly];
}

/**
 * Resolves normalized `(boneIndex, weight)` influences for a skinned ArtMesh point.
 * Uses exact per-vertex weights when `vertexIndex` is provided, and falls back to
 * uniform-weight detection or smooth bone-origin interpolation when omitted.
 */
function resolveSkinningInfluencesAtPoint(
  meshNode: ArtMeshNode,
  localBaseX: number,
  localBaseY: number,
  nodeMap: Map<string, DeformerNode>,
  vertexIndex?: number
): { boneIndices: number[]; boneWeights: number[] } {
  const skinning = meshNode.skinning!;
  const inf = skinning.influencesPerVertex;

  const extractVertex = (vIdx: number): { boneIndices: number[]; boneWeights: number[] } => {
    const base = vIdx * inf;
    const bIds: number[] = [];
    const bWts: number[] = [];
    let wSum = 0;
    for (let k = 0; k < inf; k++) {
      const w = skinning.boneWeights[base + k];
      if (!Number.isFinite(w) || w === 0) continue;
      bIds.push(skinning.boneIndices[base + k]);
      bWts.push(w);
      wSum += w;
    }
    if (wSum > 1e-9) {
      for (let k = 0; k < bWts.length; k++) bWts[k] /= wSum;
    }
    return { boneIndices: bIds, boneWeights: bWts };
  };

  if (
    vertexIndex !== undefined &&
    vertexIndex >= 0 &&
    (vertexIndex + 1) * inf <= skinning.boneIndices.length &&
    (vertexIndex + 1) * inf <= skinning.boneWeights.length
  ) {
    return extractVertex(vertexIndex);
  }

  // Check if all vertices share uniform weights (or only 1 vertex is defined)
  const totalVerts = Math.floor(
    Math.min(skinning.boneIndices.length, skinning.boneWeights.length) / inf
  );
  if (totalVerts >= 1) {
    let uniform = true;
    for (let v = 1; v < totalVerts; v++) {
      const base = v * inf;
      for (let k = 0; k < inf; k++) {
        if (
          skinning.boneIndices[base + k] !== skinning.boneIndices[k] ||
          Math.abs(skinning.boneWeights[base + k] - skinning.boneWeights[k]) > 1e-6
        ) {
          uniform = false;
          break;
        }
      }
      if (!uniform) break;
    }
    if (uniform) {
      return extractVertex(0);
    }
  }

  // Spatially varying weights without vertexIndex: interpolate smoothly along RotationDeformer origins
  const origins: { idx: number; x: number; y: number }[] = [];
  for (let b = 0; b < skinning.boneIds.length; b++) {
    const bn = nodeMap.get(skinning.boneIds[b]);
    if (bn && bn.type === 'rotation') {
      origins.push({ idx: b, x: bn.origin[0], y: bn.origin[1] });
    }
  }

  if (origins.length >= 2) {
    // Sort by vertical Y ascending (top-to-bottom in canvas space, e.g. chest -> waist -> pelvis)
    origins.sort((a, b) => a.y - b.y);
    const spanY = origins[origins.length - 1].y - origins[0].y;
    if (spanY > 1e-3) {
      // Match joint-anchored vertical segment blending for 3-bone spine chains
      if (origins.length === 3) {
        const chest = origins[0];
        const waist = origins[1];
        const pelvis = origins[2];
        const chestTopY = chest.y - Math.max(24, (waist.y - chest.y) * 0.85);
        if (localBaseY <= chestTopY) {
          return { boneIndices: [chest.idx], boneWeights: [1] };
        }
        if (localBaseY < chest.y) {
          const tRaw = (chest.y - localBaseY) / Math.max(1e-6, chest.y - chestTopY);
          const t = tRaw * tRaw * (3 - 2 * tRaw);
          return { boneIndices: [chest.idx, waist.idx], boneWeights: [t, 1 - t] };
        }
        if (localBaseY < waist.y) {
          const tRaw = (waist.y - localBaseY) / Math.max(1e-6, waist.y - chest.y);
          const t = tRaw * tRaw * (3 - 2 * tRaw);
          return { boneIndices: [waist.idx, pelvis.idx], boneWeights: [t, 1 - t] };
        }
        return { boneIndices: [pelvis.idx], boneWeights: [1] };
      }

      if (localBaseY <= origins[0].y) {
        return { boneIndices: [origins[0].idx], boneWeights: [1] };
      }
      const last = origins[origins.length - 1];
      if (localBaseY >= last.y) {
        return { boneIndices: [last.idx], boneWeights: [1] };
      }
      for (let i = 0; i < origins.length - 1; i++) {
        const a = origins[i];
        const b = origins[i + 1];
        if (localBaseY <= b.y) {
          const tRaw = (localBaseY - a.y) / Math.max(1e-6, b.y - a.y);
          const t = tRaw * tRaw * (3 - 2 * tRaw);
          return { boneIndices: [a.idx, b.idx], boneWeights: [1 - t, t] };
        }
      }
    } else {
      // Fallback: inverse-distance weights in 2D
      const bIds: number[] = [];
      const bWts: number[] = [];
      let wSum = 0;
      for (const o of origins) {
        const d = Math.hypot(localBaseX - o.x, localBaseY - o.y);
        if (d < 1e-6) return { boneIndices: [o.idx], boneWeights: [1] };
        const w = 1 / d;
        bIds.push(o.idx);
        bWts.push(w);
        wSum += w;
      }
      for (let k = 0; k < bWts.length; k++) bWts[k] /= wSum;
      return { boneIndices: bIds, boneWeights: bWts };
    }
  }

  if (totalVerts >= 1) {
    return extractVertex(0);
  }
  return { boneIndices: [0], boneWeights: [1] };
}

/**
 * Converts a canvas world-space brush delta `(worldDx, worldDy)` applied near an ArtMesh vertex's
 * pre-deformer local coordinate `(localBaseX, localBaseY)` into the ArtMesh's local Keyform delta
 * `(localDx, localDy)`.
 *
 * Uses a 2x2 central-difference inverse Jacobian of `transformPointThroughChain` through
 * `meshNode.parentDeformerId`'s full ancestor chain (or the blended multi-bone LBS Jacobian
 * when `meshNode.skinning` is present), refined with Newton-Raphson iterations so both affine
 * and nonlinear warp ancestor chains invert accurately (< 1e-6 px).
 */
export function worldDeltaToMeshLocalDelta(
  partId: string,
  localBaseX: number,
  localBaseY: number,
  worldDx: number,
  worldDy: number,
  tree: DeformerTree,
  evalTree: EvaluatedDeformerTree,
  vertexIndex?: number
): [number, number] {
  if (worldDx === 0 && worldDy === 0) return [0, 0];

  const meshNode = tree.artMeshes.find((m) => m.partId === partId);
  if (!meshNode) {
    return [worldDx, worldDy];
  }

  const { states, nodeMap } = evalTree;

  // Multi-bone LBS skinning inverse Jacobian
  if (
    meshNode.skinning &&
    meshNode.skinning.boneIds.length > 0 &&
    meshNode.skinning.influencesPerVertex > 0
  ) {
    const chainSteps = resolveArtMeshChain(meshNode.parentDeformerId, states, nodeMap);
    const skinCtx = resolveSkinningContext(meshNode, chainSteps, states, nodeMap);
    if (skinCtx !== null) {
      const { boneIndices, boneWeights } = resolveSkinningInfluencesAtPoint(
        meshNode,
        localBaseX,
        localBaseY,
        nodeMap,
        vertexIndex
      );

      const evalSkinnedForward = (lx: number, ly: number, out: Float64Array): void => {
        let px = lx;
        let py = ly;
        if (skinCtx.preSkinSteps.length > 0) {
          applyResolvedChainInto(px, py, skinCtx.preSkinSteps, SCRATCH_PT);
          px = SCRATCH_PT[0];
          py = SCRATCH_PT[1];
        }
        let sumX = 0;
        let sumY = 0;
        let wSum = 0;
        for (let k = 0; k < boneIndices.length; k++) {
          const w = boneWeights[k];
          if (w === 0) continue;
          const bChain = skinCtx.boneChains[boneIndices[k]];
          if (bChain && bChain.length > 0) {
            applyResolvedChainInto(px, py, bChain, SCRATCH_PT);
            sumX += w * SCRATCH_PT[0];
            sumY += w * SCRATCH_PT[1];
          } else {
            sumX += w * px;
            sumY += w * py;
          }
          wSum += w;
        }
        if (wSum > 1e-9) {
          out[0] = sumX / wSum;
          out[1] = sumY / wSum;
        } else {
          out[0] = px;
          out[1] = py;
        }
      };

      evalSkinnedForward(localBaseX, localBaseY, SCRATCH_SKIN_CUR);
      const targetX = SCRATCH_SKIN_CUR[0] + worldDx;
      const targetY = SCRATCH_SKIN_CUR[1] + worldDy;

      const eps = 1e-3;
      const inv2Eps = 0.5 / eps;
      const maxIter = 8;

      let dlx = 0;
      let dly = 0;

      for (let iter = 0; iter < maxIter; iter++) {
        const curX = localBaseX + dlx;
        const curY = localBaseY + dly;
        if (iter > 0) {
          evalSkinnedForward(curX, curY, SCRATCH_SKIN_CUR);
        }
        const ex = targetX - SCRATCH_SKIN_CUR[0];
        const ey = targetY - SCRATCH_SKIN_CUR[1];
        if (Math.hypot(ex, ey) < 1e-8) {
          break;
        }

        evalSkinnedForward(curX + eps, curY, SCRATCH_SKIN_XP);
        evalSkinnedForward(curX - eps, curY, SCRATCH_SKIN_XM);
        evalSkinnedForward(curX, curY + eps, SCRATCH_SKIN_YP);
        evalSkinnedForward(curX, curY - eps, SCRATCH_SKIN_YM);

        const j00 = (SCRATCH_SKIN_XP[0] - SCRATCH_SKIN_XM[0]) * inv2Eps;
        const j10 = (SCRATCH_SKIN_XP[1] - SCRATCH_SKIN_XM[1]) * inv2Eps;
        const j01 = (SCRATCH_SKIN_YP[0] - SCRATCH_SKIN_YM[0]) * inv2Eps;
        const j11 = (SCRATCH_SKIN_YP[1] - SCRATCH_SKIN_YM[1]) * inv2Eps;

        const det = j00 * j11 - j01 * j10;
        if (Math.abs(det) < 1e-10) {
          if (iter === 0) return [worldDx, worldDy];
          break;
        }

        const invDet = 1 / det;
        dlx += (j11 * ex - j01 * ey) * invDet;
        dly += (-j10 * ex + j00 * ey) * invDet;
      }

      return [dlx, dly];
    }
  }

  if (meshNode.parentDeformerId === null) {
    return [worldDx, worldDy];
  }

  const parentState = states.get(meshNode.parentDeformerId);
  if (!parentState) {
    return [worldDx, worldDy];
  }

  const chain: string[] = [meshNode.parentDeformerId, ...parentState.parentChain];

  const w0 = transformPointThroughChain(localBaseX, localBaseY, chain, states, nodeMap);
  const targetX = w0.x + worldDx;
  const targetY = w0.y + worldDy;

  const eps = 1e-3;
  const inv2Eps = 0.5 / eps;
  const maxIter = 8;

  let dlx = 0;
  let dly = 0;

  for (let iter = 0; iter < maxIter; iter++) {
    const curX = localBaseX + dlx;
    const curY = localBaseY + dly;
    const curW = iter === 0 ? w0 : transformPointThroughChain(curX, curY, chain, states, nodeMap);
    const ex = targetX - curW.x;
    const ey = targetY - curW.y;
    if (Math.hypot(ex, ey) < 1e-8) {
      break;
    }

    const fxp = transformPointThroughChain(curX + eps, curY, chain, states, nodeMap);
    const fxm = transformPointThroughChain(curX - eps, curY, chain, states, nodeMap);
    const fyp = transformPointThroughChain(curX, curY + eps, chain, states, nodeMap);
    const fym = transformPointThroughChain(curX, curY - eps, chain, states, nodeMap);

    const j00 = (fxp.x - fxm.x) * inv2Eps;
    const j10 = (fxp.y - fxm.y) * inv2Eps;
    const j01 = (fyp.x - fym.x) * inv2Eps;
    const j11 = (fyp.y - fym.y) * inv2Eps;

    const det = j00 * j11 - j01 * j10;
    if (Math.abs(det) < 1e-10) {
      if (iter === 0) return [worldDx, worldDy];
      break;
    }

    const invDet = 1 / det;
    dlx += (j11 * ex - j01 * ey) * invDet;
    dly += (-j10 * ex + j00 * ey) * invDet;
  }

  return [dlx, dly];
}

/**
 * Applies Cubism-style Glue vertex seam bindings in place across evaluated world-space
 * ArtMesh vertex buffers so connected boundaries stay seamlessly welded.
 *
 * For each enabled glue with `intensity > 0`, each paired vertex `(vertexA, vertexB)`
 * moves toward its weighted target `T = A * weightA + B * (1 - weightA)` by factor
 * `k = clamp(intensity, 0, 1)`. At `k = 1`, both vertices land at exact `T` (0.00 px gap).
 */
export function applyGlueBindings(
  worldPositionsByPart: Map<string, Float32Array>,
  glues: readonly GlueBinding[] | undefined,
  enabled = true
): void {
  if (!enabled || !glues || glues.length === 0) return;

  for (let g = 0; g < glues.length; g++) {
    const glue = glues[g];
    if (glue.enabled === false) continue;
    if (!Number.isFinite(glue.intensity) || glue.intensity <= 0) continue;

    const posA = worldPositionsByPart.get(glue.partA);
    const posB = worldPositionsByPart.get(glue.partB);
    if (!posA || !posB) continue;

    const k = clamp01(glue.intensity);
    if (k <= 0) continue;

    const pairs = glue.pairs;
    for (let p = 0; p < pairs.length; p++) {
      const pair = pairs[p];
      const ia = pair.vertexA * 2;
      const ib = pair.vertexB * 2;
      if (ia < 0 || ib < 0 || ia + 1 >= posA.length || ib + 1 >= posB.length) {
        continue;
      }

      const wA = Number.isFinite(pair.weightA) ? clamp01(pair.weightA) : 0.5;
      const wB = 1 - wA;

      const ax = posA[ia];
      const ay = posA[ia + 1];
      const bx = posB[ib];
      const by = posB[ib + 1];

      const tx = ax * wA + bx * wB;
      const ty = ay * wA + by * wB;

      posA[ia] = ax + (tx - ax) * k;
      posA[ia + 1] = ay + (ty - ay) * k;
      posB[ib] = bx + (tx - bx) * k;
      posB[ib + 1] = by + (ty - by) * k;
    }
  }
}
