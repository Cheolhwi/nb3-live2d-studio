import type {
  ArtMeshNode,
  DeformerNode,
  DeformerTree,
  GlueBinding,
  GlueVertexPair,
  MeshKeyform,
  MeshParamBinding,
  PartColorTint,
  RotationDeformer,
  RotationKeyform,
  RotationParamBinding,
  WarpDeformer,
  WarpKeyform,
  WarpParamBinding,
} from '../types/deformerTree';
import {
  PARAM_DEFINITIONS,
  type Live2DPartMeta,
  type ParamId,
  type PartRect,
} from '../types/live2d';
import { cloneDeformerTree } from './keyformHelpers';

const PARAM_DEF_MAP = new Map(PARAM_DEFINITIONS.map((d) => [d.id, d]));

function getDefaultTicksForParam(paramId: ParamId): number[] {
  const def = PARAM_DEF_MAP.get(paramId);
  if (!def) return [-1, 0, 1];
  const raw = [def.min, def.defaultValue, def.max].sort((a, b) => a - b);
  const out: number[] = [];
  for (let i = 0; i < raw.length; i++) {
    if (out.length === 0 || Math.abs(raw[i] - out[out.length - 1]) > 1e-6) {
      out.push(raw[i]);
    }
  }
  return out;
}

function createIdentityRotationKeyform(): RotationKeyform {
  return {
    tx: 0,
    ty: 0,
    angleDeg: 0,
    scaleX: 1,
    scaleY: 1,
    opacity: 1,
  };
}

function createIdentityWarpKeyform(cols: number, rows: number): WarpKeyform {
  const cpCount = (cols + 1) * (rows + 1);
  return {
    dx: new Array<number>(cpCount).fill(0),
    dy: new Array<number>(cpCount).fill(0),
    opacity: 1,
  };
}

function createZeroMeshKeyform(vertCount: number): MeshKeyform {
  return {
    dx: new Array<number>(vertCount).fill(0),
    dy: new Array<number>(vertCount).fill(0),
  };
}

function generateUniqueBindingId(existingIds: readonly string[], baseId: string): string {
  const set = new Set(existingIds);
  if (!set.has(baseId)) return baseId;
  let idx = 2;
  while (set.has(`${baseId}_${idx}`)) {
    idx++;
  }
  return `${baseId}_${idx}`;
}

/**
 * Returns `true` if `candidateId` is a strict descendant of `ancestorId` in `tree.deformers`.
 * Safe against cycles in malformed trees.
 */
export function isDescendantDeformer(
  tree: DeformerTree,
  candidateId: string | null,
  ancestorId: string
): boolean {
  if (candidateId === null || candidateId === ancestorId) return false;
  const nodeMap = new Map<string, DeformerNode>();
  for (let i = 0; i < tree.deformers.length; i++) {
    nodeMap.set(tree.deformers[i].id, tree.deformers[i]);
  }
  const visited = new Set<string>([candidateId]);
  let cur = nodeMap.get(candidateId)?.parentId ?? null;
  while (cur !== null) {
    if (cur === ancestorId) return true;
    if (visited.has(cur)) break;
    visited.add(cur);
    cur = nodeMap.get(cur)?.parentId ?? null;
  }
  return false;
}

/**
 * Generates a unique deformer ID with the given prefix that does not collide with any
 * existing deformer in `tree.deformers`.
 */
export function generateUniqueDeformerId(tree: DeformerTree, prefix: string): string {
  const base = prefix.trim() || 'deformer';
  const existing = new Set<string>();
  for (let i = 0; i < tree.deformers.length; i++) {
    existing.add(tree.deformers[i].id);
  }
  let counter = 1;
  while (existing.has(`${base}_${counter}`)) {
    counter++;
  }
  return `${base}_${counter}`;
}

export interface CreateDeformerNodeOptions {
  type: 'rotation' | 'warp';
  parentId: string | null;
  nameZh?: string;
  bounds?: PartRect;
  origin?: [number, number];
  cols?: number;
  rows?: number;
  paramId?: ParamId;
}

/**
 * Creates and inserts a new Rotation or Warp deformer node into a cloned `DeformerTree`.
 * If `paramId` is supplied, creates a 1D identity binding along that parameter's default ticks;
 * otherwise creates a 0D (`paramIds: []`) identity binding so it is immediately editable.
 */
export function createDeformerNode(
  tree: DeformerTree,
  opts: CreateDeformerNodeOptions
): { tree: DeformerTree; createdId: string } {
  const nextTree = cloneDeformerTree(tree);
  const validParentId =
    opts.parentId !== null && nextTree.deformers.some((d) => d.id === opts.parentId)
      ? opts.parentId
      : null;

  const prefix = opts.type === 'rotation' ? 'rot_custom' : 'warp_custom';
  const createdId = generateUniqueDeformerId(nextTree, prefix);

  const paramIds: ParamId[] = opts.paramId ? [opts.paramId] : [];
  const keyValues: number[][] = opts.paramId ? [getDefaultTicksForParam(opts.paramId)] : [];
  const keyformCount = keyValues.reduce((acc, ticks) => acc * Math.max(1, ticks.length), 1);

  if (opts.type === 'rotation') {
    const origin: [number, number] = opts.origin
      ? [opts.origin[0], opts.origin[1]]
      : opts.bounds
        ? [opts.bounds.x + opts.bounds.w * 0.5, opts.bounds.y + opts.bounds.h * 0.5]
        : [438, 584];

    const binding: RotationParamBinding = {
      id: `${createdId}_${opts.paramId ?? 'default'}`,
      paramIds,
      keyValues,
      keyforms: Array.from({ length: keyformCount }, () => createIdentityRotationKeyform()),
    };

    const node: RotationDeformer = {
      id: createdId,
      type: 'rotation',
      name: createdId,
      nameZh: opts.nameZh ?? '自定义旋转变形器',
      parentId: validParentId,
      origin,
      bindings: [binding],
    };
    nextTree.deformers.push(node);
  } else {
    const cols = Math.max(1, Math.round(opts.cols ?? 3));
    const rows = Math.max(1, Math.round(opts.rows ?? 3));
    const bounds: PartRect = opts.bounds
      ? { x: opts.bounds.x, y: opts.bounds.y, w: opts.bounds.w, h: opts.bounds.h }
      : { x: 240, y: 200, w: 396, h: 420 };

    const binding: WarpParamBinding = {
      id: `${createdId}_${opts.paramId ?? 'default'}`,
      paramIds,
      keyValues,
      keyforms: Array.from({ length: keyformCount }, () => createIdentityWarpKeyform(cols, rows)),
    };

    const node: WarpDeformer = {
      id: createdId,
      type: 'warp',
      name: createdId,
      nameZh: opts.nameZh ?? '自定义弯曲变形器',
      parentId: validParentId,
      bounds,
      cols,
      rows,
      interp: cols === 3 && rows === 3 ? 'cubicBezier' : 'bilinear',
      bindings: [binding],
    };
    nextTree.deformers.push(node);
  }

  return { tree: nextTree, createdId };
}

/**
 * Deletes a deformer node and promotes all direct child deformers and ArtMeshes
 * to the deleted node's `parentId` so nothing is orphaned or lost.
 */
export function deleteDeformerNode(tree: DeformerTree, deformerId: string): DeformerTree {
  const nextTree = cloneDeformerTree(tree);
  const idx = nextTree.deformers.findIndex((d) => d.id === deformerId);
  if (idx < 0) return nextTree;

  const promotedParentId = nextTree.deformers[idx].parentId;
  nextTree.deformers.splice(idx, 1);

  for (let i = 0; i < nextTree.deformers.length; i++) {
    if (nextTree.deformers[i].parentId === deformerId) {
      nextTree.deformers[i].parentId = promotedParentId;
    }
  }
  for (let i = 0; i < nextTree.artMeshes.length; i++) {
    if (nextTree.artMeshes[i].parentDeformerId === deformerId) {
      nextTree.artMeshes[i].parentDeformerId = promotedParentId;
    }
  }

  return nextTree;
}

/**
 * Reparents a deformer node to `newParentId` (or `null` for root).
 * Returns `null` if the operation is invalid (missing node, same parent, self-parent,
 * missing new parent, or would create a parent cycle).
 */
export function reparentDeformerNode(
  tree: DeformerTree,
  deformerId: string,
  newParentId: string | null
): DeformerTree | null {
  const target = tree.deformers.find((d) => d.id === deformerId);
  if (!target) return null;
  if (target.parentId === newParentId) return null;
  if (newParentId === deformerId) return null;
  if (newParentId !== null) {
    const parentExists = tree.deformers.some((d) => d.id === newParentId);
    if (!parentExists) return null;
    if (isDescendantDeformer(tree, newParentId, deformerId)) return null;
  }

  const nextTree = cloneDeformerTree(tree);
  const clonedTarget = nextTree.deformers.find((d) => d.id === deformerId);
  if (!clonedTarget) return null;
  clonedTarget.parentId = newParentId;
  return nextTree;
}

/**
 * Reparents an ArtMesh node to `newParentDeformerId` (or `null` for root).
 * Validates `newParentDeformerId === null` or exists in `tree.deformers`.
 */
export function reparentArtMeshNode(
  tree: DeformerTree,
  partId: string,
  newParentDeformerId: string | null
): DeformerTree | null {
  const target = tree.artMeshes.find((m) => m.partId === partId);
  if (!target) return null;
  if (newParentDeformerId !== null) {
    const parentExists = tree.deformers.some((d) => d.id === newParentDeformerId);
    if (!parentExists) return null;
  }

  const nextTree = cloneDeformerTree(tree);
  const clonedMesh = nextTree.artMeshes.find((m) => m.partId === partId);
  if (!clonedMesh) return null;
  clonedMesh.parentDeformerId = newParentDeformerId;
  return nextTree;
}

/**
 * Appends an N-dimensional identity parameter binding (Cartesian product of default ticks
 * for `paramIds`) to the specified deformer node.
 */
export function addParamBindingToDeformer(
  tree: DeformerTree,
  deformerId: string,
  paramIds: ParamId[]
): { tree: DeformerTree; bindingIndex: number } {
  const nextTree = cloneDeformerTree(tree);
  const node = nextTree.deformers.find((d) => d.id === deformerId);
  if (!node) {
    return { tree: nextTree, bindingIndex: -1 };
  }

  const uniqueParamIds = Array.from(new Set(paramIds));
  const keyValues = uniqueParamIds.map(getDefaultTicksForParam);
  const total = keyValues.reduce((acc, ticks) => acc * Math.max(1, ticks.length), 1);
  const baseId = `${deformerId}_${uniqueParamIds.length > 0 ? uniqueParamIds.join('_') : 'default'}`;
  const bindingId = generateUniqueBindingId(
    node.bindings.map((b) => b.id),
    baseId
  );

  if (node.type === 'rotation') {
    const binding: RotationParamBinding = {
      id: bindingId,
      paramIds: uniqueParamIds,
      keyValues,
      keyforms: Array.from({ length: total }, () => createIdentityRotationKeyform()),
    };
    node.bindings.push(binding);
  } else {
    const binding: WarpParamBinding = {
      id: bindingId,
      paramIds: uniqueParamIds,
      keyValues,
      keyforms: Array.from({ length: total }, () => createIdentityWarpKeyform(node.cols, node.rows)),
    };
    node.bindings.push(binding);
  }

  return { tree: nextTree, bindingIndex: node.bindings.length - 1 };
}

/**
 * Removes the parameter binding at `bindingIndex` from the specified deformer node.
 */
export function removeParamBindingFromDeformer(
  tree: DeformerTree,
  deformerId: string,
  bindingIndex: number
): DeformerTree {
  const nextTree = cloneDeformerTree(tree);
  const node = nextTree.deformers.find((d) => d.id === deformerId);
  if (!node) return nextTree;
  if (bindingIndex >= 0 && bindingIndex < node.bindings.length) {
    node.bindings.splice(bindingIndex, 1);
  }
  return nextTree;
}

/**
 * Finds an existing full-mesh vertex-sculpt `MeshParamBinding` matching `paramIds` and full
 * mesh vertex count `(cols + 1) * (rows + 1)`, or creates and appends a zero-initialized one.
 */
export function ensureArtMeshSculptBinding(
  tree: DeformerTree,
  partMeta: Live2DPartMeta,
  paramIds: ParamId[]
): { tree: DeformerTree; bindingIndex: number } {
  const nextTree = cloneDeformerTree(tree);
  const cols = Math.max(2, partMeta.meshCols);
  const rows = Math.max(2, partMeta.meshRows);
  const vertCount = (cols + 1) * (rows + 1);
  const uniqueParamIds = Array.from(new Set(paramIds));

  let meshNode: ArtMeshNode | undefined = nextTree.artMeshes.find((m) => m.partId === partMeta.id);
  if (!meshNode) {
    meshNode = {
      partId: partMeta.id,
      parentDeformerId: null,
      baseDrawOrder: partMeta.zIndex,
      bindings: [],
    };
    nextTree.artMeshes.push(meshNode);
  }

  for (let i = 0; i < meshNode.bindings.length; i++) {
    const b = meshNode.bindings[i];
    if (b.gridCols !== undefined || b.gridRows !== undefined) continue;
    if (b.paramIds.length !== uniqueParamIds.length) continue;
    let paramsMatch = true;
    for (let p = 0; p < uniqueParamIds.length; p++) {
      if (b.paramIds[p] !== uniqueParamIds[p]) {
        paramsMatch = false;
        break;
      }
    }
    if (!paramsMatch) continue;
    if (
      b.keyforms.length > 0 &&
      b.keyforms.every(
        (kf) =>
          Array.isArray(kf.dx) &&
          kf.dx.length === vertCount &&
          Array.isArray(kf.dy) &&
          kf.dy.length === vertCount
      )
    ) {
      return { tree: nextTree, bindingIndex: i };
    }
  }

  const keyValues = uniqueParamIds.map(getDefaultTicksForParam);
  const total = keyValues.reduce((acc, ticks) => acc * Math.max(1, ticks.length), 1);
  const baseId = `sculpt_${partMeta.id}_${uniqueParamIds.length > 0 ? uniqueParamIds.join('_') : 'default'}`;
  const bindingId = generateUniqueBindingId(
    meshNode.bindings.map((b) => b.id),
    baseId
  );

  const binding: MeshParamBinding = {
    id: bindingId,
    paramIds: uniqueParamIds,
    keyValues,
    keyforms: Array.from({ length: total }, () => createZeroMeshKeyform(vertCount)),
  };
  meshNode.bindings.push(binding);

  return { tree: nextTree, bindingIndex: meshNode.bindings.length - 1 };
}

/**
 * Applies a soft radial ArtMesh sculpting brush stroke directly onto a Keyform's
 * per-vertex `(dx, dy)` buffers in place.
 *
 * Modes:
 * - `push`: radial falloff `w = (1 - (dist/R)^2)^2 * strength`, maps `(worldDx * w, worldDy * w)`
 *   through `toLocalDelta` into local vertex deltas.
 * - `erase`: decays `dx[v], dy[v]` toward `0` by `1 - w * 0.45`.
 * - `smooth`: gently averages `dx[v], dy[v]` with its 4 grid neighbors weighted by `w * 0.35`.
 *
 * Returns `true` if at least one vertex was modified.
 */
export function applyArtMeshBrushStrokeInPlace(
  binding: MeshParamBinding,
  keyformIndex: number,
  liveWorldVerts: Float32Array,
  cols: number,
  rows: number,
  brushCenterWorldX: number,
  brushCenterWorldY: number,
  brushRadiusWorld: number,
  worldDx: number,
  worldDy: number,
  strength: number,
  mode: 'push' | 'smooth' | 'erase',
  toLocalDelta: (wx: number, wy: number, wdx: number, wdy: number) => [number, number]
): boolean {
  const kf = binding.keyforms[keyformIndex];
  if (!kf) return false;
  if (!(brushRadiusWorld > 1e-6) || !(strength > 0)) return false;

  const stride = cols + 1;
  const vertCount = stride * (rows + 1);
  if (liveWorldVerts.length < vertCount * 2) return false;

  if (!Array.isArray(kf.dx) || kf.dx.length < vertCount) {
    const nextDx = new Array<number>(vertCount).fill(0);
    if (Array.isArray(kf.dx)) {
      for (let i = 0; i < kf.dx.length; i++) nextDx[i] = kf.dx[i];
    }
    kf.dx = nextDx;
  }
  if (!Array.isArray(kf.dy) || kf.dy.length < vertCount) {
    const nextDy = new Array<number>(vertCount).fill(0);
    if (Array.isArray(kf.dy)) {
      for (let i = 0; i < kf.dy.length; i++) nextDy[i] = kf.dy[i];
    }
    kf.dy = nextDy;
  }

  const dxArr = kf.dx;
  const dyArr = kf.dy;
  const rSq = brushRadiusWorld * brushRadiusWorld;
  let changed = false;

  if (mode === 'push') {
    if (worldDx === 0 && worldDy === 0) return false;
    for (let v = 0; v < vertCount; v++) {
      const wx = liveWorldVerts[v * 2];
      const wy = liveWorldVerts[v * 2 + 1];
      const distX = wx - brushCenterWorldX;
      const distY = wy - brushCenterWorldY;
      const distSq = distX * distX + distY * distY;
      if (distSq >= rSq) continue;

      const oneMinusNormSq = 1 - distSq / rSq;
      const w = oneMinusNormSq * oneMinusNormSq * strength;
      if (w <= 1e-9) continue;

      const [ldx, ldy] = toLocalDelta(wx, wy, worldDx * w, worldDy * w);
      if (Math.abs(ldx) > 1e-12 || Math.abs(ldy) > 1e-12) {
        dxArr[v] += ldx;
        dyArr[v] += ldy;
        changed = true;
      }
    }
    return changed;
  }

  if (mode === 'erase') {
    for (let v = 0; v < vertCount; v++) {
      const wx = liveWorldVerts[v * 2];
      const wy = liveWorldVerts[v * 2 + 1];
      const distX = wx - brushCenterWorldX;
      const distY = wy - brushCenterWorldY;
      const distSq = distX * distX + distY * distY;
      if (distSq >= rSq) continue;

      const oneMinusNormSq = 1 - distSq / rSq;
      const w = oneMinusNormSq * oneMinusNormSq * strength;
      if (w <= 1e-9) continue;

      const prevX = dxArr[v];
      const prevY = dyArr[v];
      if (Math.abs(prevX) <= 1e-12 && Math.abs(prevY) <= 1e-12) continue;

      const keep = Math.max(0, 1 - w * 0.45);
      const nextX = prevX * keep;
      const nextY = prevY * keep;
      dxArr[v] = Math.abs(nextX) < 1e-9 ? 0 : nextX;
      dyArr[v] = Math.abs(nextY) < 1e-9 ? 0 : nextY;
      changed = true;
    }
    return changed;
  }

  // mode === 'smooth' (Jacobi snapshot of 4-connected grid neighbors)
  const srcDx = new Float64Array(vertCount);
  const srcDy = new Float64Array(vertCount);
  for (let v = 0; v < vertCount; v++) {
    srcDx[v] = dxArr[v];
    srcDy[v] = dyArr[v];
  }

  for (let r = 0; r <= rows; r++) {
    for (let c = 0; c <= cols; c++) {
      const v = r * stride + c;
      const wx = liveWorldVerts[v * 2];
      const wy = liveWorldVerts[v * 2 + 1];
      const distX = wx - brushCenterWorldX;
      const distY = wy - brushCenterWorldY;
      const distSq = distX * distX + distY * distY;
      if (distSq >= rSq) continue;

      const oneMinusNormSq = 1 - distSq / rSq;
      const w = oneMinusNormSq * oneMinusNormSq * strength;
      if (w <= 1e-9) continue;

      let sumX = 0;
      let sumY = 0;
      let count = 0;
      if (c > 0) {
        sumX += srcDx[v - 1];
        sumY += srcDy[v - 1];
        count++;
      }
      if (c < cols) {
        sumX += srcDx[v + 1];
        sumY += srcDy[v + 1];
        count++;
      }
      if (r > 0) {
        sumX += srcDx[v - stride];
        sumY += srcDy[v - stride];
        count++;
      }
      if (r < rows) {
        sumX += srcDx[v + stride];
        sumY += srcDy[v + stride];
        count++;
      }
      if (count === 0) continue;

      const blend = Math.min(1, w * 0.35);
      const avgX = sumX / count;
      const avgY = sumY / count;
      const nextX = srcDx[v] + (avgX - srcDx[v]) * blend;
      const nextY = srcDy[v] + (avgY - srcDy[v]) * blend;
      if (Math.abs(nextX - srcDx[v]) > 1e-12 || Math.abs(nextY - srcDy[v]) > 1e-12) {
        dxArr[v] = nextX;
        dyArr[v] = nextY;
        changed = true;
      }
    }
  }

  return changed;
}

/**
 * Returns a lookup map of live `baseDrawOrder` per partId (falling back to `part.zIndex`).
 */
export function getPartDrawOrderMap(
  tree: DeformerTree | null,
  parts: readonly Live2DPartMeta[]
): Map<string, number> {
  const map = new Map<string, number>();
  for (const p of parts) {
    map.set(p.id, p.zIndex);
  }
  if (tree) {
    for (const m of tree.artMeshes) {
      if (Number.isFinite(m.baseDrawOrder)) {
        map.set(m.partId, m.baseDrawOrder);
      }
    }
  }
  return map;
}

/**
 * Returns `parts` sorted in back-to-front draw order (ascending `baseDrawOrder`, stable tie-break).
 */
export function sortPartsBackToFront(
  tree: DeformerTree | null,
  parts: readonly Live2DPartMeta[]
): Live2DPartMeta[] {
  const orderMap = getPartDrawOrderMap(tree, parts);
  return parts
    .map((part, idx) => ({ part, idx, order: orderMap.get(part.id) ?? part.zIndex }))
    .sort((a, b) => (a.order !== b.order ? a.order - b.order : a.idx - b.idx))
    .map((entry) => entry.part);
}

function ensureArtMeshEntry(tree: DeformerTree, part: Live2DPartMeta): ArtMeshNode {
  let mesh = tree.artMeshes.find((m) => m.partId === part.id);
  if (!mesh) {
    mesh = {
      partId: part.id,
      parentDeformerId: null,
      baseDrawOrder: part.zIndex,
      bindings: [],
    };
    tree.artMeshes.push(mesh);
  }
  return mesh;
}

function assignSequentialDrawOrders(
  tree: DeformerTree,
  orderedBackToFront: readonly Live2DPartMeta[]
): void {
  for (let i = 0; i < orderedBackToFront.length; i++) {
    const mesh = ensureArtMeshEntry(tree, orderedBackToFront[i]);
    mesh.baseDrawOrder = i;
  }
}

/**
 * Sets an explicit numeric `baseDrawOrder` for `partId` immutably.
 */
export function setPartDrawOrder(
  tree: DeformerTree,
  parts: readonly Live2DPartMeta[],
  partId: string,
  newOrder: number
): DeformerTree | null {
  if (!Number.isFinite(newOrder)) return null;
  const part = parts.find((p) => p.id === partId);
  if (!part) return null;
  const clamped = Math.round(Math.max(-999, Math.min(999, newOrder)));
  const current = tree.artMeshes.find((m) => m.partId === partId)?.baseDrawOrder ?? part.zIndex;
  if (current === clamped) return null;

  const nextTree = cloneDeformerTree(tree);
  const mesh = ensureArtMeshEntry(nextTree, part);
  mesh.baseDrawOrder = clamped;
  return nextTree;
}

/**
 * Moves a part up (toward front / higher drawOrder), down (toward back / lower drawOrder),
 * to very front (`top`), or to very back (`bottom`), normalizing drawOrders sequentially
 * so every single step immediately produces a visible stacking change with zero ties.
 */
export function movePartDrawOrder(
  tree: DeformerTree,
  parts: readonly Live2DPartMeta[],
  partId: string,
  direction: 'up' | 'down' | 'top' | 'bottom'
): DeformerTree | null {
  const ordered = sortPartsBackToFront(tree, parts);
  const idx = ordered.findIndex((p) => p.id === partId);
  if (idx < 0) return null;

  let targetIdx = idx;
  if (direction === 'up') targetIdx = Math.min(ordered.length - 1, idx + 1);
  else if (direction === 'down') targetIdx = Math.max(0, idx - 1);
  else if (direction === 'top') targetIdx = ordered.length - 1;
  else if (direction === 'bottom') targetIdx = 0;

  if (targetIdx === idx) return null;

  const [moved] = ordered.splice(idx, 1);
  ordered.splice(targetIdx, 0, moved);

  const nextTree = cloneDeformerTree(tree);
  assignSequentialDrawOrders(nextTree, ordered);
  return nextTree;
}

/**
 * Reorders `sourcePartId` relative to `targetPartId` in the front-to-back visual layer list:
 * - `place === 'above'`: draw IN FRONT OF `targetPartId` (higher drawOrder)
 * - `place === 'below'`: draw BEHIND `targetPartId` (lower drawOrder)
 */
export function reorderPartRelativeToTarget(
  tree: DeformerTree,
  parts: readonly Live2DPartMeta[],
  sourcePartId: string,
  targetPartId: string,
  place: 'above' | 'below'
): DeformerTree | null {
  if (sourcePartId === targetPartId) return null;
  const ordered = sortPartsBackToFront(tree, parts);
  const srcIdx = ordered.findIndex((p) => p.id === sourcePartId);
  const dstIdx = ordered.findIndex((p) => p.id === targetPartId);
  if (srcIdx < 0 || dstIdx < 0) return null;

  const [moved] = ordered.splice(srcIdx, 1);
  const newDstIdx = ordered.findIndex((p) => p.id === targetPartId);
  const insertIdx = place === 'above' ? newDstIdx + 1 : newDstIdx;
  if (insertIdx === srcIdx) return null;

  ordered.splice(insertIdx, 0, moved);
  const nextTree = cloneDeformerTree(tree);
  assignSequentialDrawOrders(nextTree, ordered);
  return nextTree;
}

/**
 * Restores every ArtMesh's `baseDrawOrder` back to the pristine rig's original order
 * without discarding other deformer or keyform edits.
 */
export function resetAllDrawOrders(
  tree: DeformerTree,
  pristineTree: DeformerTree | null,
  parts: readonly Live2DPartMeta[]
): DeformerTree | null {
  const pristineMap = getPartDrawOrderMap(pristineTree, parts);
  const currentMap = getPartDrawOrderMap(tree, parts);
  let changed = false;
  for (const p of parts) {
    if ((currentMap.get(p.id) ?? p.zIndex) !== (pristineMap.get(p.id) ?? p.zIndex)) {
      changed = true;
      break;
    }
  }
  if (!changed) return null;

  const nextTree = cloneDeformerTree(tree);
  for (const p of parts) {
    const mesh = ensureArtMeshEntry(nextTree, p);
    mesh.baseDrawOrder = pristineMap.get(p.id) ?? p.zIndex;
  }
  return nextTree;
}

function clamp01(v: number): number {
  return v <= 0 ? 0 : v >= 1 ? 1 : v;
}

function findNeutralTickIndex(ticks: readonly number[]): number {
  for (let i = 0; i < ticks.length; i++) {
    if (Math.abs(ticks[i]) <= 1e-6) {
      return i;
    }
  }
  return Math.floor(ticks.length / 2);
}

/**
 * Synthesizes diagonal (non-cardinal) keyforms on a 2D `WarpDeformer` or `RotationDeformer`
 * parameter binding from its neutral keyform `C = (centerX, centerY)` and cardinal keyforms
 * `X = (ix, centerY)` and `Y = (centerX, iy)`.
 *
 * - WarpKeyform: additive `(dx, dy) = X + Y - C`, multiplicative `opacity = clamp(X * Y / max(1e-4, C), 0, 1)`.
 * - RotationKeyform: additive `(tx, ty, angleDeg) = X + Y - C`, multiplicative `(scaleX, scaleY, opacity) = X * Y / max(1e-4, C)`.
 *
 * Pure immutable update (never mutates the caller's tree).
 */
export function synthesize4CornersOnDeformerBinding(
  tree: DeformerTree,
  deformerId: string,
  bindingIndex: number
): { tree: DeformerTree; updatedCorners: number } {
  const nextTree = cloneDeformerTree(tree);
  const node = nextTree.deformers.find((d) => d.id === deformerId);
  if (!node || bindingIndex < 0 || bindingIndex >= node.bindings.length) {
    return { tree: nextTree, updatedCorners: 0 };
  }

  const binding = node.bindings[bindingIndex];
  if (binding.paramIds.length !== 2 || binding.keyValues.length !== 2) {
    return { tree: nextTree, updatedCorners: 0 };
  }

  const keysX = binding.keyValues[0];
  const keysY = binding.keyValues[1];
  const nx = keysX.length;
  const ny = keysY.length;
  if (nx < 3 || ny < 3 || binding.keyforms.length < nx * ny) {
    return { tree: nextTree, updatedCorners: 0 };
  }

  const centerX = findNeutralTickIndex(keysX);
  const centerY = findNeutralTickIndex(keysY);
  let updatedCorners = 0;

  if (node.type === 'warp') {
    const warpBinding = node.bindings[bindingIndex];
    const center = warpBinding.keyforms[centerX * ny + centerY];
    if (!center) return { tree: nextTree, updatedCorners: 0 };

    const baseCpCount = (node.cols + 1) * (node.rows + 1);
    const cOp = Math.max(1e-4, center.opacity ?? 1);

    for (let ix = 0; ix < nx; ix++) {
      if (ix === centerX) continue;
      const kfX = warpBinding.keyforms[ix * ny + centerY];
      if (!kfX) continue;

      for (let iy = 0; iy < ny; iy++) {
        if (iy === centerY) continue;
        const kfY = warpBinding.keyforms[centerX * ny + iy];
        if (!kfY) continue;

        const cpCount = Math.max(
          baseCpCount,
          center.dx.length,
          center.dy.length,
          kfX.dx.length,
          kfX.dy.length,
          kfY.dx.length,
          kfY.dy.length
        );
        const dx = new Array<number>(cpCount);
        const dy = new Array<number>(cpCount);
        for (let k = 0; k < cpCount; k++) {
          dx[k] = (kfX.dx[k] ?? 0) + (kfY.dx[k] ?? 0) - (center.dx[k] ?? 0);
          dy[k] = (kfX.dy[k] ?? 0) + (kfY.dy[k] ?? 0) - (center.dy[k] ?? 0);
        }
        const opacity = clamp01(((kfX.opacity ?? 1) * (kfY.opacity ?? 1)) / cOp);
        warpBinding.keyforms[ix * ny + iy] = { dx, dy, opacity };
        updatedCorners++;
      }
    }
  } else {
    const rotBinding = node.bindings[bindingIndex];
    const center = rotBinding.keyforms[centerX * ny + centerY];
    if (!center) return { tree: nextTree, updatedCorners: 0 };

    const cScaleX = Math.max(1e-4, center.scaleX);
    const cScaleY = Math.max(1e-4, center.scaleY);
    const cOp = Math.max(1e-4, center.opacity ?? 1);

    for (let ix = 0; ix < nx; ix++) {
      if (ix === centerX) continue;
      const kfX = rotBinding.keyforms[ix * ny + centerY];
      if (!kfX) continue;

      for (let iy = 0; iy < ny; iy++) {
        if (iy === centerY) continue;
        const kfY = rotBinding.keyforms[centerX * ny + iy];
        if (!kfY) continue;

        rotBinding.keyforms[ix * ny + iy] = {
          tx: kfX.tx + kfY.tx - center.tx,
          ty: kfX.ty + kfY.ty - center.ty,
          angleDeg: kfX.angleDeg + kfY.angleDeg - center.angleDeg,
          scaleX: (kfX.scaleX * kfY.scaleX) / cScaleX,
          scaleY: (kfX.scaleY * kfY.scaleY) / cScaleY,
          opacity: clamp01(((kfX.opacity ?? 1) * (kfY.opacity ?? 1)) / cOp),
        };
        updatedCorners++;
      }
    }
  }

  return { tree: nextTree, updatedCorners };
}

/**
 * Synthesizes diagonal (non-cardinal) keyforms on a 2D `ArtMeshNode` parameter binding
 * using additive synthesis (`X + Y - C`) on `dx/dy/tx/ty/angleDeg/drawOrderOffset`
 * (and `cheekBlush`/`sparkleBoost` if present) and multiplicative synthesis
 * (`X * Y / max(1e-4, C)`) on `scaleX/scaleY/opacity`.
 *
 * Pure immutable update (never mutates the caller's tree).
 */
export function synthesize4CornersOnMeshBinding(
  tree: DeformerTree,
  partId: string,
  bindingIndex: number
): { tree: DeformerTree; updatedCorners: number } {
  const nextTree = cloneDeformerTree(tree);
  const meshNode = nextTree.artMeshes.find((m) => m.partId === partId);
  if (!meshNode || bindingIndex < 0 || bindingIndex >= meshNode.bindings.length) {
    return { tree: nextTree, updatedCorners: 0 };
  }

  const binding = meshNode.bindings[bindingIndex];
  if (binding.paramIds.length !== 2 || binding.keyValues.length !== 2) {
    return { tree: nextTree, updatedCorners: 0 };
  }

  const keysX = binding.keyValues[0];
  const keysY = binding.keyValues[1];
  const nx = keysX.length;
  const ny = keysY.length;
  if (nx < 3 || ny < 3 || binding.keyforms.length < nx * ny) {
    return { tree: nextTree, updatedCorners: 0 };
  }

  const centerX = findNeutralTickIndex(keysX);
  const centerY = findNeutralTickIndex(keysY);
  const center = binding.keyforms[centerX * ny + centerY];
  if (!center) return { tree: nextTree, updatedCorners: 0 };

  const cScaleX = Math.max(1e-4, center.scaleX ?? 1);
  const cScaleY = Math.max(1e-4, center.scaleY ?? 1);
  const cOp = Math.max(1e-4, center.opacity ?? 1);
  let updatedCorners = 0;

  for (let ix = 0; ix < nx; ix++) {
    if (ix === centerX) continue;
    const kfX = binding.keyforms[ix * ny + centerY];
    if (!kfX) continue;

    for (let iy = 0; iy < ny; iy++) {
      if (iy === centerY) continue;
      const kfY = binding.keyforms[centerX * ny + iy];
      if (!kfY) continue;

      const flatIdx = ix * ny + iy;
      const existing = binding.keyforms[flatIdx];
      const nextKf: MeshKeyform = {};

      if (
        center.dx !== undefined ||
        kfX.dx !== undefined ||
        kfY.dx !== undefined ||
        existing?.dx !== undefined
      ) {
        const len = Math.max(
          center.dx?.length ?? 0,
          kfX.dx?.length ?? 0,
          kfY.dx?.length ?? 0,
          existing?.dx?.length ?? 0
        );
        const dx = new Array<number>(len);
        for (let k = 0; k < len; k++) {
          dx[k] = (kfX.dx?.[k] ?? 0) + (kfY.dx?.[k] ?? 0) - (center.dx?.[k] ?? 0);
        }
        nextKf.dx = dx;
      }

      if (
        center.dy !== undefined ||
        kfX.dy !== undefined ||
        kfY.dy !== undefined ||
        existing?.dy !== undefined
      ) {
        const len = Math.max(
          center.dy?.length ?? 0,
          kfX.dy?.length ?? 0,
          kfY.dy?.length ?? 0,
          existing?.dy?.length ?? 0
        );
        const dy = new Array<number>(len);
        for (let k = 0; k < len; k++) {
          dy[k] = (kfX.dy?.[k] ?? 0) + (kfY.dy?.[k] ?? 0) - (center.dy?.[k] ?? 0);
        }
        nextKf.dy = dy;
      }

      if (
        center.tx !== undefined ||
        kfX.tx !== undefined ||
        kfY.tx !== undefined ||
        existing?.tx !== undefined
      ) {
        nextKf.tx = (kfX.tx ?? 0) + (kfY.tx ?? 0) - (center.tx ?? 0);
      }

      if (
        center.ty !== undefined ||
        kfX.ty !== undefined ||
        kfY.ty !== undefined ||
        existing?.ty !== undefined
      ) {
        nextKf.ty = (kfX.ty ?? 0) + (kfY.ty ?? 0) - (center.ty ?? 0);
      }

      if (
        center.angleDeg !== undefined ||
        kfX.angleDeg !== undefined ||
        kfY.angleDeg !== undefined ||
        existing?.angleDeg !== undefined
      ) {
        nextKf.angleDeg = (kfX.angleDeg ?? 0) + (kfY.angleDeg ?? 0) - (center.angleDeg ?? 0);
      }

      if (
        center.drawOrderOffset !== undefined ||
        kfX.drawOrderOffset !== undefined ||
        kfY.drawOrderOffset !== undefined ||
        existing?.drawOrderOffset !== undefined
      ) {
        nextKf.drawOrderOffset =
          (kfX.drawOrderOffset ?? 0) + (kfY.drawOrderOffset ?? 0) - (center.drawOrderOffset ?? 0);
      }

      if (
        center.cheekBlush !== undefined ||
        kfX.cheekBlush !== undefined ||
        kfY.cheekBlush !== undefined ||
        existing?.cheekBlush !== undefined
      ) {
        nextKf.cheekBlush =
          (kfX.cheekBlush ?? 0) + (kfY.cheekBlush ?? 0) - (center.cheekBlush ?? 0);
      }

      if (
        center.sparkleBoost !== undefined ||
        kfX.sparkleBoost !== undefined ||
        kfY.sparkleBoost !== undefined ||
        existing?.sparkleBoost !== undefined
      ) {
        nextKf.sparkleBoost =
          (kfX.sparkleBoost ?? 0) + (kfY.sparkleBoost ?? 0) - (center.sparkleBoost ?? 0);
      }

      if (
        center.scaleX !== undefined ||
        kfX.scaleX !== undefined ||
        kfY.scaleX !== undefined ||
        existing?.scaleX !== undefined
      ) {
        nextKf.scaleX = ((kfX.scaleX ?? 1) * (kfY.scaleX ?? 1)) / cScaleX;
      }

      if (
        center.scaleY !== undefined ||
        kfX.scaleY !== undefined ||
        kfY.scaleY !== undefined ||
        existing?.scaleY !== undefined
      ) {
        nextKf.scaleY = ((kfX.scaleY ?? 1) * (kfY.scaleY ?? 1)) / cScaleY;
      }

      if (
        center.opacity !== undefined ||
        kfX.opacity !== undefined ||
        kfY.opacity !== undefined ||
        existing?.opacity !== undefined
      ) {
        nextKf.opacity = clamp01(((kfX.opacity ?? 1) * (kfY.opacity ?? 1)) / cOp);
      }

      binding.keyforms[flatIdx] = nextKf;
      updatedCorners++;
    }
  }

  return { tree: nextTree, updatedCorners };
}

function sanitizeRgba4(
  rgba: readonly [number, number, number, number],
  fallbackRgb: number
): [number, number, number, number] {
  return [
    Number.isFinite(rgba[0]) ? clamp01(rgba[0]) : fallbackRgb,
    Number.isFinite(rgba[1]) ? clamp01(rgba[1]) : fallbackRgb,
    Number.isFinite(rgba[2]) ? clamp01(rgba[2]) : fallbackRgb,
    Number.isFinite(rgba[3]) ? clamp01(rgba[3]) : 1,
  ];
}

/**
 * Immutably sets or clears `multiplyColor` / `screenColor` on the target `ArtMeshNode`.
 * - Providing a color tuple clamps channels to `[0, 1]` and sets it.
 * - Explicitly passing `undefined` for a channel (or passing `{}`) clears the tint channel(s).
 */
export function setArtMeshColorTint(
  tree: DeformerTree,
  partId: string,
  tint: PartColorTint
): DeformerTree {
  const nextTree = cloneDeformerTree(tree);
  const mesh = nextTree.artMeshes.find((m) => m.partId === partId);
  if (!mesh) return nextTree;

  const hasMultiplyKey = 'multiplyColor' in tint;
  const hasScreenKey = 'screenColor' in tint;

  if (!hasMultiplyKey && !hasScreenKey) {
    delete mesh.multiplyColor;
    delete mesh.screenColor;
    return nextTree;
  }

  if (hasMultiplyKey) {
    if (tint.multiplyColor) {
      mesh.multiplyColor = sanitizeRgba4(tint.multiplyColor, 1);
    } else {
      delete mesh.multiplyColor;
    }
  }

  if (hasScreenKey) {
    if (tint.screenColor) {
      mesh.screenColor = sanitizeRgba4(tint.screenColor, 0);
    } else {
      delete mesh.screenColor;
    }
  }

  return nextTree;
}

/**
 * Immutably clears `multiplyColor` and `screenColor` across all `ArtMeshNode`s in `tree`.
 */
export function resetAllArtMeshColorTints(tree: DeformerTree): DeformerTree {
  const nextTree = cloneDeformerTree(tree);
  for (let i = 0; i < nextTree.artMeshes.length; i++) {
    delete nextTree.artMeshes[i].multiplyColor;
    delete nextTree.artMeshes[i].screenColor;
  }
  return nextTree;
}

export interface AutoBuildGlueOptions {
  id?: string;
  name?: string;
  nameZh?: string;
  maxDistPx?: number;
  weightA?: number;
  intensity?: number;
  maxPairs?: number;
}

function buildRestMeshGridVertices(part: Live2DPartMeta): Float64Array {
  const cols = Math.max(2, part.meshCols);
  const rows = Math.max(2, part.meshRows);
  const vertCount = (cols + 1) * (rows + 1);
  const verts = new Float64Array(vertCount * 2);
  let ptr = 0;
  for (let r = 0; r <= rows; r++) {
    const v = r / rows;
    const y = part.bounds.y + v * part.bounds.h;
    for (let c = 0; c <= cols; c++) {
      const u = c / cols;
      const x = part.bounds.x + u * part.bounds.w;
      verts[ptr] = x;
      verts[ptr + 1] = y;
      ptr += 2;
    }
  }
  return verts;
}

/**
 * Automatically builds a Cubism-style `GlueBinding` between two adjacent/overlapping ArtMeshes
 * by pairing 1-to-1 nearest rest mesh grid vertices within `maxDistPx` (default 28 px),
 * sorted greedily by ascending distance up to `maxPairs` (default 48).
 *
 * Returns `null` if no vertex pairs fall within `maxDistPx` (or if `partA.id === partB.id`).
 */
export function autoBuildGlueBinding(
  partA: Live2DPartMeta,
  partB: Live2DPartMeta,
  options?: AutoBuildGlueOptions
): GlueBinding | null {
  if (partA.id === partB.id) return null;

  const maxDistPx = options?.maxDistPx ?? 28;
  if (!Number.isFinite(maxDistPx) || maxDistPx < 0) return null;

  // Fast AABB rejection before enumerating vertex pairs
  const bA = partA.bounds;
  const bB = partB.bounds;
  if (
    bA.x + bA.w + maxDistPx < bB.x ||
    bB.x + bB.w + maxDistPx < bA.x ||
    bA.y + bA.h + maxDistPx < bB.y ||
    bB.y + bB.h + maxDistPx < bA.y
  ) {
    return null;
  }

  const maxDistSq = maxDistPx * maxDistPx + 1e-9;
  const weightA = clamp01(
    typeof options?.weightA === 'number' && Number.isFinite(options.weightA) ? options.weightA : 0.5
  );
  const intensity = clamp01(
    typeof options?.intensity === 'number' && Number.isFinite(options.intensity)
      ? options.intensity
      : 1
  );
  const maxPairs = Math.max(
    1,
    Math.floor(
      typeof options?.maxPairs === 'number' && Number.isFinite(options.maxPairs)
        ? options.maxPairs
        : 48
    )
  );

  const vertsA = buildRestMeshGridVertices(partA);
  const vertsB = buildRestMeshGridVertices(partB);
  const countA = vertsA.length >> 1;
  const countB = vertsB.length >> 1;

  const candidates: { vertexA: number; vertexB: number; distSq: number }[] = [];
  for (let va = 0; va < countA; va++) {
    const ax = vertsA[va * 2];
    const ay = vertsA[va * 2 + 1];
    for (let vb = 0; vb < countB; vb++) {
      const dx = ax - vertsB[vb * 2];
      const dy = ay - vertsB[vb * 2 + 1];
      const distSq = dx * dx + dy * dy;
      if (distSq <= maxDistSq) {
        candidates.push({ vertexA: va, vertexB: vb, distSq });
      }
    }
  }

  if (candidates.length === 0) return null;

  candidates.sort(
    (a, b) => a.distSq - b.distSq || a.vertexA - b.vertexA || a.vertexB - b.vertexB
  );

  const usedA = new Set<number>();
  const usedB = new Set<number>();
  const pairs: GlueVertexPair[] = [];

  for (let i = 0; i < candidates.length; i++) {
    const c = candidates[i];
    if (usedA.has(c.vertexA) || usedB.has(c.vertexB)) continue;
    usedA.add(c.vertexA);
    usedB.add(c.vertexB);
    pairs.push({
      vertexA: c.vertexA,
      vertexB: c.vertexB,
      weightA,
    });
    if (pairs.length >= maxPairs) break;
  }

  if (pairs.length === 0) return null;

  return {
    id: options?.id ?? `glue_${partA.id}_${partB.id}`,
    name: options?.name ?? `${partA.name} <-> ${partB.name}`,
    nameZh: options?.nameZh ?? `${partA.nameZh} ↔ ${partB.nameZh}`,
    partA: partA.id,
    partB: partB.id,
    intensity,
    enabled: true,
    pairs,
  };
}

/**
 * Immutably toggles (or explicitly sets) `enabled` on the matching `GlueBinding`.
 */
export function toggleGlueBinding(
  tree: DeformerTree,
  glueId: string,
  enabled?: boolean
): DeformerTree {
  const nextTree = cloneDeformerTree(tree);
  const glue = nextTree.glues?.find((g) => g.id === glueId);
  if (glue) {
    glue.enabled = enabled !== undefined ? enabled : !(glue.enabled !== false);
  }
  return nextTree;
}

/**
 * Immutably updates `intensity` (clamped to `[0, 1]`) on the matching `GlueBinding`.
 */
export function setGlueIntensity(
  tree: DeformerTree,
  glueId: string,
  intensity: number
): DeformerTree {
  const nextTree = cloneDeformerTree(tree);
  if (!Number.isFinite(intensity)) return nextTree;
  const glue = nextTree.glues?.find((g) => g.id === glueId);
  if (glue) {
    glue.intensity = clamp01(intensity);
  }
  return nextTree;
}

/**
 * Immutably adds a new `GlueBinding` or replaces an existing one with the same `id`.
 */
export function addOrReplaceGlueBinding(tree: DeformerTree, glue: GlueBinding): DeformerTree {
  const nextTree = cloneDeformerTree(tree);
  if (!nextTree.glues) {
    nextTree.glues = [];
  }
  const clonedGlue: GlueBinding = {
    ...glue,
    intensity: Number.isFinite(glue.intensity) ? clamp01(glue.intensity) : 1,
    pairs: glue.pairs.map((p) => ({
      vertexA: p.vertexA,
      vertexB: p.vertexB,
      weightA: Number.isFinite(p.weightA) ? clamp01(p.weightA) : 0.5,
    })),
  };
  const existingIdx = nextTree.glues.findIndex((g) => g.id === clonedGlue.id);
  if (existingIdx >= 0) {
    nextTree.glues[existingIdx] = clonedGlue;
  } else {
    nextTree.glues.push(clonedGlue);
  }
  return nextTree;
}

/**
 * Immutably removes the `GlueBinding` matching `glueId` from `tree.glues`.
 */
export function removeGlueBinding(tree: DeformerTree, glueId: string): DeformerTree {
  const nextTree = cloneDeformerTree(tree);
  if (nextTree.glues) {
    nextTree.glues = nextTree.glues.filter((g) => g.id !== glueId);
  }
  return nextTree;
}
