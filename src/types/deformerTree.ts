import type { ParamId, PartRect } from './live2d';

/**
 * Serializable Live2D Cubism-style Deformer Tree & N-Dimensional Keyform Schema.
 *
 * Hierarchy & Composition Rules:
 * - Deformers form a forest/tree via `parentId` (`null` for roots).
 * - Multiple independent parameter bindings on the same deformer combine:
 *   - RotationDeformer: additive on `(tx, ty, angleDeg)`, multiplicative on `(scaleX, scaleY, opacity)`.
 *   - WarpDeformer: additive on `(dx, dy)` per control point, multiplicative on `opacity`.
 *   - ArtMeshNode: additive on local `(dx, dy, tx, ty, angleDeg, drawOrderOffset, cheekBlush, sparkleBoost)`,
 *     multiplicative on `(scaleX, scaleY, opacity)`.
 * - N-dimensional keyform tables are stored in flat row-major order with length `prod(keyValues[i].length)`.
 */

export interface RotationKeyform {
  tx: number;
  ty: number;
  angleDeg: number;
  scaleX: number;
  scaleY: number;
  opacity?: number;
}

export interface RotationParamBinding {
  id: string;
  /** 0, 1, 2, or 3+ bound parameters */
  paramIds: ParamId[];
  /** Sorted key ticks per parameter (e.g. [[-30, 0, 30]]) */
  keyValues: number[][];
  /** Row-major N-dim table, length = prod(keyValues[i].length) */
  keyforms: RotationKeyform[];
}

export interface RotationDeformer {
  id: string;
  type: 'rotation';
  name: string;
  nameZh?: string;
  parentId: string | null;
  /** Rest-space pivot in canvas px */
  origin: [number, number];
  /** Independent bindings combine additively (tx, ty, angleDeg) & multiplicatively (scaleX, scaleY, opacity) */
  bindings: RotationParamBinding[];
}

export interface WarpKeyform {
  /** Control-point X displacements in rest canvas px, length = (cols + 1) * (rows + 1) */
  dx: number[];
  /** Control-point Y displacements in rest canvas px, length = (cols + 1) * (rows + 1) */
  dy: number[];
  opacity?: number;
}

export interface WarpParamBinding {
  id: string;
  paramIds: ParamId[];
  keyValues: number[][];
  keyforms: WarpKeyform[];
}

export interface WarpDeformer {
  id: string;
  type: 'warp';
  name: string;
  nameZh?: string;
  parentId: string | null;
  /** Rest-space cage rectangle in canvas px */
  bounds: PartRect;
  /** Number of grid columns (e.g. 2 or 3; 3x3 => 16 control points) */
  cols: number;
  /** Number of grid rows */
  rows: number;
  /** 'cubicBezier' for 3x3 (4x4 CPs), 'bilinear' for any cols x rows */
  interp: 'bilinear' | 'cubicBezier';
  /** Independent bindings combine additively on (dx, dy) & multiplicatively on opacity */
  bindings: WarpParamBinding[];
}

export type DeformerNode = RotationDeformer | WarpDeformer;

export interface MeshKeyform {
  /** Optional local grid deltas on (meshCols+1)*(meshRows+1) or coarse (gridCols+1)*(gridRows+1) */
  dx?: number[];
  dy?: number[];
  /** Optional local translation offset in canvas px */
  tx?: number;
  ty?: number;
  /** Optional local scale around ArtMesh pivot (default 1) */
  scaleX?: number;
  scaleY?: number;
  /** Optional local rotation in degrees around ArtMesh pivot (default 0) */
  angleDeg?: number;
  /** Multiplies part opacity (default 1) */
  opacity?: number;
  /** Adds to baseDrawOrder (default 0) */
  drawOrderOffset?: number;
  /** Adds to shader cheekBlush uniform (default 0) */
  cheekBlush?: number;
  /** Adds to shader sparkleBoost uniform (default 0) */
  sparkleBoost?: number;
}

export interface MeshParamBinding {
  id: string;
  paramIds: ParamId[];
  keyValues: number[][];
  keyforms: MeshKeyform[];
  /** If dx/dy are given on a coarse grid (e.g. 3x3), sampled at mesh (u, v) */
  gridCols?: number;
  gridRows?: number;
  interp?: 'bilinear' | 'cubicBezier';
}

export interface BoneOverride {
  tx?: number;
  ty?: number;
  angleDeg?: number;
  scaleX?: number;
  scaleY?: number;
  opacity?: number;
  /** Default 'add' composes on top of keyform pose; 'override' replaces defined TRS/opacity fields */
  mode?: 'add' | 'override';
}

export type BoneOverrideMap = Record<string, BoneOverride>;

export interface ArtMeshSkinning {
  /** IDs of RotationDeformers acting as skinning bones */
  boneIds: string[];
  /** Number of bone influences per vertex (e.g. 2 or 4) */
  influencesPerVertex: number;
  /** Flat array of length vertCount * influencesPerVertex (index into boneIds) */
  boneIndices: number[];
  /** Flat array of length vertCount * influencesPerVertex (normalized sum = 1 per vertex) */
  boneWeights: number[];
}

/** Cubism 4.2 Multiply / Screen color tint (normalized 0..1 RGBA; alpha = blend strength). */
export interface PartColorTint {
  /** Multiply color RGB (default [1, 1, 1] = identity) + blend strength A (0..1) */
  multiplyColor?: [number, number, number, number];
  /** Screen color RGB (default [0, 0, 0] = identity) + blend strength A (0..1) */
  screenColor?: [number, number, number, number];
}

/** Paired boundary vertex binding between two ArtMeshes (Cubism Glue). */
export interface GlueVertexPair {
  /** Flat vertex index in partA's mesh grid */
  vertexA: number;
  /** Flat vertex index in partB's mesh grid */
  vertexB: number;
  /** Weight for partA in [0, 1]; partB uses (1 - weightA). 0.5 = midpoint, 0 = lock A to B, 1 = lock B to A */
  weightA: number;
}

/** Seam-locking Glue binding connecting adjacent ArtMeshes so joints/necklines never split. */
export interface GlueBinding {
  id: string;
  name: string;
  nameZh?: string;
  partA: string;
  partB: string;
  /** Seam binding intensity in [0, 1] (0 = off, 1 = full lock) */
  intensity: number;
  enabled?: boolean;
  pairs: GlueVertexPair[];
}

export interface ArtMeshNode {
  partId: string;
  parentDeformerId: string | null;
  baseDrawOrder: number;
  /** Optional local transform pivot in canvas px (defaults to part.pivot * canvas) */
  pivot?: [number, number];
  /** Optional multi-bone Linear Blend Skinning (LBS) weights referencing RotationDeformers */
  skinning?: ArtMeshSkinning;
  /** Optional Cubism 4.2 per-part Multiply color [r,g,b,strength] (default identity [1,1,1,1]) */
  multiplyColor?: [number, number, number, number];
  /** Optional Cubism 4.2 per-part Screen color [r,g,b,strength] (default identity [0,0,0,1]) */
  screenColor?: [number, number, number, number];
  bindings: MeshParamBinding[];
}

export interface DeformerTree {
  version: '2.0';
  deformers: DeformerNode[];
  artMeshes: ArtMeshNode[];
  /** Optional Cubism-style Glue seam bindings between adjacent ArtMeshes */
  glues?: GlueBinding[];
}
