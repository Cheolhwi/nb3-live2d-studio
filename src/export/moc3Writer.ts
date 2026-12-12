import {
  DEFAULT_ARM_PART_IDS_L,
  DEFAULT_ARM_PART_IDS_R,
  PARAM_DEFINITIONS,
  type ArtMeshNode,
  type DeformerNode,
  type DeformerTree,
  type GlueBinding,
  type Live2DPartMeta,
  type MeshParamBinding,
  type ParamId,
  type ParamValues,
  type PartColorTint,
  type PartTintScope,
  type RigManifest,
  type RotationDeformer,
  type RotationParamBinding,
  type WarpDeformer,
  type WarpParamBinding,
} from '../types/live2d';
import {
  evalWarpDisplacement,
  evaluateArtMesh,
  evaluateDeformerStates,
} from '../engine/deformerEvaluator';
import {
  mapPartUvToCubismAtlasUv,
  SYNTHETIC_CHEEK_BLUSH_PART_ID,
  type AtlasLayout,
} from './textureAtlas';

/**
 * Cubism `.moc3` Binary Compiler (V4.00 & V4.02)
 *
 * Compiles NB3 Live2D Studio's `RigManifest` + `DeformerTree` + packed `AtlasLayout`
 * into a spec-compliant Little-Endian `.moc3` binary compatible with official
 * `Live2DCubismCore` (`csmHasMocConsistency`), VTube Studio, and Live2DViewerEX.
 */

export type Moc3TargetVersion = '4.0' | '4.2';

export const PARAM_HIDE_ARM_L = 'ParamHideArmL';
export const PARAM_HIDE_ARM_R = 'ParamHideArmR';

export function getHandSwapExportParamId(indexZeroBased: number): string {
  return `ParamHandSwap${indexZeroBased + 1}`;
}

interface ExportParamSpec {
  id: string;
  min: number;
  max: number;
  defaultValue: number;
}

const DEFAULT_ARM_L_SET = new Set<string>(DEFAULT_ARM_PART_IDS_L);
const DEFAULT_ARM_R_SET = new Set<string>(DEFAULT_ARM_PART_IDS_R);

export interface Moc3CompileOptions {
  /** '4.0' (MocVersion 3, broadest VTS/Live2DViewerEX support) or '4.2' (MocVersion 4, adds Multiply/Screen tint) */
  version?: Moc3TargetVersion;
  /** Optional part visibility / opacity overrides from LayersPanel */
  partStates?: Record<string, { visible: boolean; opacity: number }>;
  /** Optional global / per-group Multiply & Screen color tints from LayersPanel (composed into v4.2 colors) */
  groupTints?: Partial<Record<PartTintScope, PartColorTint>>;
  /** Include Glue seam bindings (default true) */
  includeGlues?: boolean;
  /** Emit WebGL-parity visual detail overlays (bangs forehead shadow, translucent brows/lashes over bangs, ParamCheek blush) (default true) */
  includeVisualOverlays?: boolean;
}

export interface Moc3CompileStats {
  version: Moc3TargetVersion;
  byteLength: number;
  parts: number;
  deformers: number;
  warpDeformers: number;
  rotationDeformers: number;
  artMeshes: number;
  parameters: number;
  glues: number;
  bakedSkinnedMeshes: number;
}

export interface Moc3CompileResult {
  bytes: Uint8Array;
  stats: Moc3CompileStats;
}

const MOC3_MAGIC = [0x4d, 0x4f, 0x43, 0x33]; // "MOC3"
const HEADER_SIZE = 64;
const SOT_COUNT = 160;
const DEFAULT_BODY_OFFSET = 1984; // 0x7C0 (after Header[64] + SOT[640] + RuntimeAddressMap[1152] + pad)
const COUNT_INFO_SIZE = 128; // 32 x u32 for V3..V4.2
const CANVAS_INFO_SIZE = 64;
const ALIGN = 64;
const RUNTIME_UNIT_BYTES = 8;

const MOC_VERSION_V4_00 = 3;
const MOC_VERSION_V4_02 = 4;

// Cubism DrawableFlags bits (blendMode: 0=Normal, 1=Additive, 2=Multiply; bit 2 = DoubleSided)
const DRAWABLE_FLAG_MULTIPLY = 1 << 1; // 0x02
const DRAWABLE_FLAG_DOUBLE_SIDED = 1 << 2; // 0x04

class LittleEndianWriter {
  private buf: Uint8Array;
  private view: DataView;
  private len = 0;

  constructor(initialCapacity = 65536) {
    this.buf = new Uint8Array(initialCapacity);
    this.view = new DataView(this.buf.buffer);
  }

  public get pos(): number {
    return this.len;
  }

  private ensure(extra: number): void {
    const needed = this.len + extra;
    if (needed <= this.buf.length) return;
    let nextCap = this.buf.length * 2;
    while (nextCap < needed) nextCap *= 2;
    const next = new Uint8Array(nextCap);
    next.set(this.buf.subarray(0, this.len));
    this.buf = next;
    this.view = new DataView(this.buf.buffer);
  }

  public padTo(alignment: number): void {
    if (alignment <= 1) return;
    const rem = this.len % alignment;
    if (rem !== 0) {
      this.fillZeros(alignment - rem);
    }
  }

  public fillZeros(count: number): void {
    if (count <= 0) return;
    this.ensure(count);
    this.buf.fill(0, this.len, this.len + count);
    this.len += count;
  }

  public writeU8(v: number): void {
    this.ensure(1);
    this.buf[this.len++] = v & 0xff;
  }

  public writeU8Array(vals: ArrayLike<number>): void {
    this.ensure(vals.length);
    for (let i = 0; i < vals.length; i++) {
      this.buf[this.len++] = vals[i] & 0xff;
    }
  }

  public writeI16Array(vals: ArrayLike<number>): void {
    this.ensure(vals.length * 2);
    for (let i = 0; i < vals.length; i++) {
      this.view.setInt16(this.len, vals[i], true);
      this.len += 2;
    }
  }

  public writeI32(v: number): void {
    this.ensure(4);
    this.view.setInt32(this.len, v | 0, true);
    this.len += 4;
  }

  public writeU32(v: number): void {
    this.ensure(4);
    this.view.setUint32(this.len, v >>> 0, true);
    this.len += 4;
  }

  public writeI32Array(vals: ArrayLike<number>): void {
    this.ensure(vals.length * 4);
    for (let i = 0; i < vals.length; i++) {
      this.view.setInt32(this.len, vals[i] | 0, true);
      this.len += 4;
    }
  }

  public writeU32Array(vals: ArrayLike<number>): void {
    this.ensure(vals.length * 4);
    for (let i = 0; i < vals.length; i++) {
      this.view.setUint32(this.len, vals[i] >>> 0, true);
      this.len += 4;
    }
  }

  public writeF32(v: number): void {
    this.ensure(4);
    this.view.setFloat32(this.len, Number.isFinite(v) ? v : 0, true);
    this.len += 4;
  }

  public writeF32Array(vals: ArrayLike<number>): void {
    this.ensure(vals.length * 4);
    for (let i = 0; i < vals.length; i++) {
      const v = vals[i];
      this.view.setFloat32(this.len, Number.isFinite(v) ? v : 0, true);
      this.len += 4;
    }
  }

  public writeBoolArray(vals: ArrayLike<boolean>): void {
    this.ensure(vals.length * 4);
    for (let i = 0; i < vals.length; i++) {
      this.view.setInt32(this.len, vals[i] ? 1 : 0, true);
      this.len += 4;
    }
  }

  public writeStr64Array(vals: readonly string[]): void {
    const encoder = new TextEncoder();
    this.ensure(vals.length * 64);
    for (let i = 0; i < vals.length; i++) {
      const encoded = encoder.encode(vals[i]);
      const copyLen = Math.min(63, encoded.length);
      this.buf.fill(0, this.len, this.len + 64);
      this.buf.set(encoded.subarray(0, copyLen), this.len);
      this.len += 64;
    }
  }

  public writeBytes(data: Uint8Array): void {
    this.ensure(data.length);
    this.buf.set(data, this.len);
    this.len += data.length;
  }

  public toUint8Array(): Uint8Array {
    return this.buf.slice(0, this.len);
  }
}

/**
 * Helper managing Cubism's 4-level Keyform Binding Tables:
 *   Parameter -> ParameterBinding (keys) -> ParameterBindingIndices -> KeyformBindingBand
 *
 * Notice Cubism's exact binding rule:
 * - Every `ParameterBinding` belongs to ONE `Parameter`, and stores a contiguous
 *   slice of `keys` (sorted float ticks).
 * - A `KeyformBindingBand` (pointed to by a Deformer/ArtMesh/Part/Glue) references
 *   0 or more `ParameterBinding` indices via `ParameterBindingIndices`.
 * - For `bandIndex = -1`, the object has 1 constant keyform (0 bound parameters).
 * - For a band with parameter bindings `[pb_0, pb_1, ...]`, Cubism expects
 *   `prod(pb_k.keys.length)` keyforms in **column-major** (first parameter varies
 *   fastest!) order!
 */
class BindingTableBuilder {
  private readonly paramCount: number;
  private readonly paramBindingsByParam: Array<Array<{ keys: number[]; pbIndex: number }>>;
  private readonly paramBindingParamIdx: number[] = [];
  private readonly paramBindingKeys: number[][] = [];

  // KeyformBindingBands (each band is a list of paramBinding indices)
  private readonly bandPbIndices: number[][] = [];

  constructor(paramCount: number) {
    this.paramCount = paramCount;
    this.paramBindingsByParam = Array.from({ length: paramCount }, () => []);
    // Band 0 is ALWAYS the canonical empty band (0 bound parameters -> 1 constant keyform)
    // because Cubism Core requires 0 <= binding_idx < cnt.bindings (never -1).
    this.bandPbIndices.push([]);
  }

  /**
   * Registers (or reuses) a ParameterBinding for `(paramIndex, sortedKeys)`.
   * Returns a temporary handle index (remapped in `finalize()` once grouped by parameter).
   */
  public internParameterBinding(paramIndex: number, rawKeys: readonly number[]): number {
    const keys = rawKeys.length > 0 ? rawKeys.map((k) => (Number.isFinite(k) ? k : 0)) : [0];
    const bucket = this.paramBindingsByParam[paramIndex];
    for (let i = 0; i < bucket.length; i++) {
      const existing = bucket[i].keys;
      if (existing.length === keys.length) {
        let same = true;
        for (let k = 0; k < keys.length; k++) {
          if (Math.abs(existing[k] - keys[k]) > 1e-6) {
            same = false;
            break;
          }
        }
        if (same) return bucket[i].pbIndex;
      }
    }
    const pbIndex = this.paramBindingKeys.length;
    this.paramBindingParamIdx.push(paramIndex);
    this.paramBindingKeys.push(keys);
    bucket.push({ keys, pbIndex });
    return pbIndex;
  }

  /**
   * Adds a KeyformBindingBand for a list of `(paramIndex, keys)` axes.
   * Returns `bandIndex` (`0` = canonical empty band when `axes` is empty).
   */
  public addBand(axes: ReadonlyArray<{ paramIndex: number; keys: readonly number[] }>): number {
    if (axes.length === 0) return 0;
    const pbs: number[] = [];
    for (let i = 0; i < axes.length; i++) {
      pbs.push(this.internParameterBinding(axes[i].paramIndex, axes[i].keys));
    }
    const bandIndex = this.bandPbIndices.length;
    this.bandPbIndices.push(pbs);
    return bandIndex;
  }

  /**
   * Groups `ParameterBindings` contiguously by `paramIndex` as required by Cubism's
   * `parameter.keyformBindingBeginIndices` / `counts`, and produces the final flat SoA tables.
   */
  public finalize(): {
    paramBindingBegin: number[];
    paramBindingCount: number[];
    paramExtKeyBegin: number[];
    paramExtKeyCount: number[];
    pbKeyBegin: number[];
    pbKeyCount: number[];
    keysValues: number[];
    bandBegin: number[];
    bandCount: number[];
    pbIndexList: number[];
  } {
    const oldToNewPb = new Int32Array(this.paramBindingKeys.length);
    const paramBindingBegin: number[] = new Array(this.paramCount).fill(0);
    const paramBindingCount: number[] = new Array(this.paramCount).fill(0);
    const paramExtKeyBegin: number[] = new Array(this.paramCount).fill(0);
    const paramExtKeyCount: number[] = new Array(this.paramCount).fill(0);

    const pbKeyBegin: number[] = [];
    const pbKeyCount: number[] = [];
    const keysValues: number[] = [];

    for (let p = 0; p < this.paramCount; p++) {
      const bucket = this.paramBindingsByParam[p];
      paramBindingBegin[p] = pbKeyBegin.length;
      paramBindingCount[p] = bucket.length;

      // Also collect unique sorted keys for V4.2 ParameterExtensions
      const uniqueKeys = new Set<number>();
      for (let i = 0; i < bucket.length; i++) {
        const entry = bucket[i];
        const newIdx = pbKeyBegin.length;
        oldToNewPb[entry.pbIndex] = newIdx;
        pbKeyBegin.push(keysValues.length);
        pbKeyCount.push(entry.keys.length);
        for (let k = 0; k < entry.keys.length; k++) {
          keysValues.push(entry.keys[k]);
          uniqueKeys.add(entry.keys[k]);
        }
      }

      if (uniqueKeys.size > 0) {
        const sortedUnique = Array.from(uniqueKeys).sort((a, b) => a - b);
        paramExtKeyBegin[p] = keysValues.length;
        paramExtKeyCount[p] = sortedUnique.length;
        for (let k = 0; k < sortedUnique.length; k++) {
          keysValues.push(sortedUnique[k]);
        }
      } else {
        paramExtKeyBegin[p] = 0;
        paramExtKeyCount[p] = 0;
      }
    }

    const bandBegin: number[] = [];
    const bandCount: number[] = [];
    const pbIndexList: number[] = [];

    for (let b = 0; b < this.bandPbIndices.length; b++) {
      const pbs = this.bandPbIndices[b];
      bandBegin.push(pbIndexList.length);
      bandCount.push(pbs.length);
      for (let i = 0; i < pbs.length; i++) {
        pbIndexList.push(oldToNewPb[pbs[i]]);
      }
    }

    return {
      paramBindingBegin,
      paramBindingCount,
      paramExtKeyBegin,
      paramExtKeyCount,
      pbKeyBegin,
      pbKeyCount,
      keysValues,
      bandBegin,
      bandCount,
      pbIndexList,
    };
  }
}

/**
 * Converts a Cubism column-major keyform index `kfIdx` (axis 0 varies fastest)
 * to our DeformerTree row-major flat index (last axis varies fastest).
 */
function cubismColMajorToRowMajor(kfIdx: number, dims: readonly number[]): number {
  const n = dims.length;
  if (n <= 1) return kfIdx;
  const coords = new Array<number>(n);
  let rem = kfIdx;
  for (let d = 0; d < n; d++) {
    coords[d] = rem % dims[d];
    rem = Math.floor(rem / dims[d]);
  }
  let rowMajor = 0;
  for (let d = 0; d < n; d++) {
    rowMajor = rowMajor * dims[d] + coords[d];
  }
  return rowMajor;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function makeDefaultParams(): ParamValues {
  const out = {} as ParamValues;
  for (const def of PARAM_DEFINITIONS) {
    out[def.id] = def.defaultValue;
  }
  return out;
}

function sanitizeCubismId(raw: string, prefix: string, used: Set<string>): string {
  let base = raw.replace(/[^A-Za-z0-9_]/g, '_');
  if (!base || /^[0-9]/.test(base)) base = `${prefix}_${base}`;
  if (base.length > 56) base = base.slice(0, 56);
  let candidate = base;
  let n = 1;
  while (used.has(candidate)) {
    candidate = `${base}_${n++}`;
  }
  used.add(candidate);
  return candidate;
}

/**
 * Evaluates a single `MeshParamBinding` at its keyform index `rowIdx` onto the
 * ArtMesh's `(cols+1)*(rows+1)` rest vertices, adding local `(dx, dy, tx, ty, scale, angle)`.
 */
function applyMeshKeyformToVertices(
  part: Live2DPartMeta,
  pivotX: number,
  pivotY: number,
  binding: MeshParamBinding,
  rowIdx: number,
  inOutX: Float64Array,
  inOutY: Float64Array
): { opacity: number; drawOrderOffset: number } {
  const kf = binding.keyforms[rowIdx];
  if (!kf) return { opacity: 1, drawOrderOffset: 0 };

  const cols = Math.max(2, part.meshCols);
  const rows = Math.max(2, part.meshRows);
  const vertCount = (cols + 1) * (rows + 1);

  const tx = kf.tx ?? 0;
  const ty = kf.ty ?? 0;
  const sx = kf.scaleX ?? 1;
  const sy = kf.scaleY ?? 1;
  const angleRad = ((kf.angleDeg ?? 0) * Math.PI) / 180;
  const cos = Math.cos(angleRad);
  const sin = Math.sin(angleRad);

  const hasFineGrid = Boolean(kf.dx && kf.dy && kf.dx.length === vertCount && kf.dy.length === vertCount);
  const gCols = binding.gridCols ?? 3;
  const gRows = binding.gridRows ?? 3;
  const gCount = (gCols + 1) * (gRows + 1);
  const hasCoarseGrid =
    !hasFineGrid && Boolean(kf.dx && kf.dy && kf.dx.length === gCount && kf.dy.length === gCount);
  const interp = binding.interp ?? (gCols === 3 && gRows === 3 ? 'cubicBezier' : 'bilinear');

  let ptr = 0;
  for (let r = 0; r <= rows; r++) {
    const v = r / rows;
    for (let c = 0; c <= cols; c++) {
      const u = c / cols;
      let px = inOutX[ptr];
      let py = inOutY[ptr];

      // Local scale + rotation + translation around ArtMesh pivot
      if (sx !== 1 || sy !== 1 || angleRad !== 0 || tx !== 0 || ty !== 0) {
        const lx = (px - pivotX) * sx;
        const ly = (py - pivotY) * sy;
        px = pivotX + lx * cos - ly * sin + tx;
        py = pivotY + lx * sin + ly * cos + ty;
      }

      // Grid displacement
      if (hasFineGrid) {
        px += kf.dx![ptr] ?? 0;
        py += kf.dy![ptr] ?? 0;
      } else if (hasCoarseGrid) {
        const [ddx, ddy] = evalWarpDisplacement(u, v, gCols, gRows, kf.dx!, kf.dy!, interp);
        px += ddx;
        py += ddy;
      }

      inOutX[ptr] = px;
      inOutY[ptr] = py;
      ptr++;
    }
  }

  return {
    opacity: kf.opacity ?? 1,
    drawOrderOffset: kf.drawOrderOffset ?? 0,
  };
}

interface InternalPart {
  id: string;
  parentPartIndex: number;
  drawOrder: number;
}

interface InternalDeformer {
  id: string;
  type: 0 | 1; // 0 = WARP, 1 = ROTATION
  parentPartIndex: number;
  parentDeformerIndex: number;
  specificIndex: number;
  bandIndex: number;
}

interface InternalWarp {
  bandIndex: number;
  rows: number;
  cols: number;
  vertexCount: number;
  isQuadSource: boolean;
  /** Rest-space bounding box in canvas px (used to map immediate children into [0..1] local cage UV) */
  restBoundsPx: { x: number; y: number; w: number; h: number };
  /** Keyforms: each has opacity + flat XY positions in immediate parent's local space */
  keyforms: Array<{ opacity: number; xys: number[] }>;
}

interface InternalRotation {
  bandIndex: number;
  baseAngle: number;
  /** Rest-space origin in canvas px (used to map immediate children into RotationDeformer local units) */
  restOriginPxX: number;
  restOriginPxY: number;
  keyforms: Array<{
    opacity: number;
    angle: number;
    originX: number;
    originY: number;
    scale: number;
    reflectX: boolean;
    reflectY: boolean;
  }>;
}

interface InternalArtMesh {
  id: string;
  partId: string;
  parentPartIndex: number;
  parentDeformerIndex: number;
  textureIndex: number;
  drawableFlags: number;
  visible: boolean;
  vertexCount: number;
  uvs: number[]; // flat [u0, v0, u1, v1, ...]
  indices: number[]; // triangle indices (i16)
  maskPartIds: string[];
  bandIndex: number;
  multiplyColor: [number, number, number];
  screenColor: [number, number, number];
  keyforms: Array<{
    opacity: number;
    drawOrder: number;
    xys: number[]; // flat [x0, y0, ...] in parent-local / Cubism coordinates
  }>;
}

/**
 * Compiles a full `RigManifest` + `DeformerTree` + `AtlasLayout` into a binary `.moc3` buffer.
 */
export function compileRigToMoc3(
  manifest: RigManifest,
  tree: DeformerTree,
  atlasLayout: AtlasLayout,
  options: Moc3CompileOptions = {}
): Moc3CompileResult {
  const targetVersion: Moc3TargetVersion = options.version ?? '4.0';
  const mocVersionByte = targetVersion === '4.2' ? MOC_VERSION_V4_02 : MOC_VERSION_V4_00;
  const includeGlues = options.includeGlues ?? true;
  const includeVisualOverlays = options.includeVisualOverlays ?? true;

  const canvasW = Math.max(1, manifest.canvasWidth);
  const canvasH = Math.max(1, manifest.canvasHeight);
  const ppu = Math.max(canvasW, canvasH) / 2;
  const originX = canvasW / 2;
  const originY = canvasH / 2;

  const pxToCubismX = (px: number) => (px - originX) / ppu;
  // Cubism .moc3 internal coordinates are Y-down (same as canvas px); Cubism Core
  // flips Y to Y-up automatically on drawable output when canvasFlags.reverseYCoordinate === 0.
  const pxToCubismY = (py: number) => (py - originY) / ppu;

  // 1. Parameters table (exact Cubism standard PARAM_DEFINITIONS order + optional AI hand-swap toggle params)
  const handSwapParts = manifest.parts.filter((p) => Boolean(p.handSwap));
  const handSwapParamByPartId = new Map<string, string>();
  const paramDefs: ExportParamSpec[] = PARAM_DEFINITIONS.map((d) => ({
    id: d.id,
    min: d.min,
    max: d.max,
    defaultValue: d.defaultValue,
  }));
  if (handSwapParts.length > 0) {
    paramDefs.push(
      { id: PARAM_HIDE_ARM_L, min: 0, max: 1, defaultValue: 0 },
      { id: PARAM_HIDE_ARM_R, min: 0, max: 1, defaultValue: 0 }
    );
    for (let i = 0; i < handSwapParts.length; i++) {
      const pid = getHandSwapExportParamId(i);
      handSwapParamByPartId.set(handSwapParts[i].id, pid);
      paramDefs.push({ id: pid, min: 0, max: 1, defaultValue: 0 });
    }
  }
  const paramIndexMap = new Map<string, number>();
  for (let i = 0; i < paramDefs.length; i++) {
    paramIndexMap.set(paramDefs[i].id, i);
  }
  const bindingsBuilder = new BindingTableBuilder(paramDefs.length);

  // 2. Cubism Parts (5 semantic groups)
  const groupKeys: Live2DPartMeta['group'][] = ['body', 'head', 'face', 'hair', 'accessory'];
  const groupToPartIdx = new Map<Live2DPartMeta['group'], number>();
  const parts: InternalPart[] = [];
  for (let i = 0; i < groupKeys.length; i++) {
    groupToPartIdx.set(groupKeys[i], i);
    parts.push({
      id: `Part_${groupKeys[i]}`,
      parentPartIndex: -1,
      drawOrder: (i + 1) * 100,
    });
  }

  // 3. Topologically sort DeformerTree deformers (parent always before child)
  const deformerById = new Map<string, DeformerNode>();
  for (const d of tree.deformers) deformerById.set(d.id, d);

  const sortedDeformers: DeformerNode[] = [];
  const visitedDef = new Set<string>();
  const visitingDef = new Set<string>();
  const visitDef = (node: DeformerNode) => {
    if (visitedDef.has(node.id) || visitingDef.has(node.id)) return;
    visitingDef.add(node.id);
    if (node.parentId) {
      const p = deformerById.get(node.parentId);
      if (p) visitDef(p);
    }
    visitingDef.delete(node.id);
    visitedDef.add(node.id);
    sortedDeformers.push(node);
  };
  for (const d of tree.deformers) visitDef(d);

  // Deformer arrays
  const usedDefIds = new Set<string>();
  const deformers: InternalDeformer[] = [];
  const warps: InternalWarp[] = [];
  const rotations: InternalRotation[] = [];

  // Map original DeformerTree deformer.id -> leaf Cubism deformer index (after splitting multi-binding chains)
  const treeDefToLeafIdx = new Map<string, number>();

  /**
   * Maps a canvas-pixel point `(px, py)` (top-left origin, Y-down) into the exact
   * internal local coordinate system expected by Cubism Core for a child of `parentDefIdx`:
   *  - `parentDefIdx === -1` (root): Cubism internal Y-down units `((px - originX)/ppu, (py - originY)/ppu)`
   *  - `parent is RotationDeformer`: Cubism internal Y-down units relative to parent's rest origin `((px - ox)/ppu, (py - oy)/ppu)`
   *  - `parent is WarpDeformer`: normalized `[0..1, 0..1]` cage UV `((px - bx)/bw, (py - by)/bh)`
   */
  const canvasPxToParentLocal = (
    px: number,
    py: number,
    parentDefIdx: number
  ): [number, number] => {
    if (parentDefIdx < 0) {
      return [pxToCubismX(px), pxToCubismY(py)];
    }
    const pDef = deformers[parentDefIdx];
    if (pDef.type === 1) {
      const pRot = rotations[pDef.specificIndex];
      return [(px - pRot.restOriginPxX) / ppu, (py - pRot.restOriginPxY) / ppu];
    }
    const pWarp = warps[pDef.specificIndex];
    const b = pWarp.restBoundsPx;
    const invW = b.w > 1e-6 ? 1 / b.w : 1;
    const invH = b.h > 1e-6 ? 1 / b.h : 1;
    return [(px - b.x) * invW, (py - b.y) * invH];
  };

  /** Helper to create a single Cubism RotationDeformer from one RotationParamBinding (or rest-only). */
  const emitRotationDeformer = (
    rawId: string,
    parentDefIdx: number,
    restOriginPx: [number, number],
    binding: RotationParamBinding | null
  ): number => {
    const id = sanitizeCubismId(rawId, 'D_Rot', usedDefIds);
    const [restOx, restOy] = restOriginPx;
    const [baseLocalX, baseLocalY] = canvasPxToParentLocal(restOx, restOy, parentDefIdx);

    let bandIndex = 0;
    const keyforms: InternalRotation['keyforms'] = [];

    if (!binding || binding.paramIds.length === 0 || binding.keyforms.length === 0) {
      keyforms.push({
        opacity: 1,
        angle: 0,
        originX: baseLocalX,
        originY: baseLocalY,
        scale: 1,
        reflectX: false,
        reflectY: false,
      });
    } else {
      const axes: Array<{ paramIndex: number; keys: number[] }> = [];
      const dims: number[] = [];
      for (let a = 0; a < binding.paramIds.length; a++) {
        const pIdx = paramIndexMap.get(binding.paramIds[a]);
        const keys = binding.keyValues[a] ?? [0];
        if (pIdx !== undefined) {
          axes.push({ paramIndex: pIdx, keys });
          dims.push(Math.max(1, keys.length));
        }
      }

      if (axes.length === 0) {
        keyforms.push({
          opacity: 1,
          angle: 0,
          originX: baseLocalX,
          originY: baseLocalY,
          scale: 1,
          reflectX: false,
          reflectY: false,
        });
      } else {
        bandIndex = bindingsBuilder.addBand(axes);
        const totalKfs = dims.reduce((acc, d) => acc * d, 1);
        for (let colIdx = 0; colIdx < totalKfs; colIdx++) {
          const rowIdx = cubismColMajorToRowMajor(colIdx, dims);
          const kf = binding.keyforms[rowIdx];
          if (!kf) {
            keyforms.push({
              opacity: 1,
              angle: 0,
              originX: baseLocalX,
              originY: baseLocalY,
              scale: 1,
              reflectX: false,
              reflectY: false,
            });
          } else {
            // Internal .moc3 space is Y-down (same handedness as canvas px), so +angleDeg is exact!
            const [localOx, localOy] = canvasPxToParentLocal(
              restOx + kf.tx,
              restOy + kf.ty,
              parentDefIdx
            );
            const avgScale = clamp((kf.scaleX + kf.scaleY) * 0.5, 0.05, 5.0);
            keyforms.push({
              opacity: clamp(kf.opacity ?? 1, 0, 1),
              angle: Number.isFinite(kf.angleDeg) ? kf.angleDeg : 0,
              originX: localOx,
              originY: localOy,
              scale: avgScale,
              reflectX: false,
              reflectY: false,
            });
          }
        }
      }
    }

    const specificIndex = rotations.length;
    rotations.push({
      bandIndex,
      baseAngle: 0,
      restOriginPxX: restOx,
      restOriginPxY: restOy,
      keyforms,
    });

    const defIndex = deformers.length;
    deformers.push({
      id,
      type: 1,
      parentPartIndex: 0,
      parentDeformerIndex: parentDefIdx,
      specificIndex,
      bandIndex,
    });
    return defIndex;
  };

  /**
   * Helper to emit a single Cubism WarpDeformer from one WarpParamBinding (or rest-only).
   * Uses `isQuadSource = true` (bilinear quad interpolation across all Cubism 3.3–5.0 runtimes).
   * When our source warp uses `cubicBezier` (3x3 Bezier patch), we resample it cleanly onto
   * a 6x6 bilinear Cubism grid via `evalWarpDisplacement` so Cubism reproduces the exact
   * curved Bezier silhouette to sub-pixel accuracy!
   */
  const emitWarpDeformer = (
    rawId: string,
    parentDefIdx: number,
    bounds: { x: number; y: number; w: number; h: number },
    cols: number,
    rows: number,
    interp: 'bilinear' | 'cubicBezier',
    binding: WarpParamBinding | null
  ): number => {
    const id = sanitizeCubismId(rawId, 'D_Warp', usedDefIds);
    const srcCols = Math.max(1, Math.round(cols));
    const srcRows = Math.max(1, Math.round(rows));
    const resampleBezier = interp === 'cubicBezier' && srcCols === 3 && srcRows === 3;
    const safeCols = resampleBezier ? 6 : srcCols;
    const safeRows = resampleBezier ? 6 : srcRows;
    const vertexCount = (safeCols + 1) * (safeRows + 1);

    const buildGridXys = (dx?: readonly number[], dy?: readonly number[]): number[] => {
      const xys = new Array<number>(vertexCount * 2);
      let ptr = 0;
      const hasDisp = Boolean(dx && dy && dx.length === (srcCols + 1) * (srcRows + 1));
      // Internal .moc3 space is Y-down: row 0 = top edge (v=0), row safeRows = bottom edge (v=1)
      for (let r = 0; r <= safeRows; r++) {
        const v = r / safeRows;
        for (let c = 0; c <= safeCols; c++) {
          const u = c / safeCols;
          let ddx = 0;
          let ddy = 0;
          if (hasDisp) {
            if (resampleBezier) {
              const disp = evalWarpDisplacement(u, v, srcCols, srcRows, dx!, dy!, 'cubicBezier');
              ddx = disp[0];
              ddy = disp[1];
            } else {
              const srcIdx = r * (srcCols + 1) + c;
              ddx = dx![srcIdx] ?? 0;
              ddy = dy![srcIdx] ?? 0;
            }
          }
          const px = bounds.x + u * bounds.w + ddx;
          const py = bounds.y + v * bounds.h + ddy;
          const [lx, ly] = canvasPxToParentLocal(px, py, parentDefIdx);
          xys[ptr++] = lx;
          xys[ptr++] = ly;
        }
      }
      return xys;
    };

    let bandIndex = 0;
    const keyforms: InternalWarp['keyforms'] = [];

    if (!binding || binding.paramIds.length === 0 || binding.keyforms.length === 0) {
      keyforms.push({ opacity: 1, xys: buildGridXys() });
    } else {
      const axes: Array<{ paramIndex: number; keys: number[] }> = [];
      const dims: number[] = [];
      for (let a = 0; a < binding.paramIds.length; a++) {
        const pIdx = paramIndexMap.get(binding.paramIds[a]);
        const keys = binding.keyValues[a] ?? [0];
        if (pIdx !== undefined) {
          axes.push({ paramIndex: pIdx, keys });
          dims.push(Math.max(1, keys.length));
        }
      }

      if (axes.length === 0) {
        keyforms.push({ opacity: 1, xys: buildGridXys() });
      } else {
        bandIndex = bindingsBuilder.addBand(axes);
        const totalKfs = dims.reduce((acc, d) => acc * d, 1);
        for (let colIdx = 0; colIdx < totalKfs; colIdx++) {
          const rowIdx = cubismColMajorToRowMajor(colIdx, dims);
          const kf = binding.keyforms[rowIdx];
          keyforms.push({
            opacity: clamp(kf?.opacity ?? 1, 0, 1),
            xys: buildGridXys(kf?.dx, kf?.dy),
          });
        }
      }
    }

    const specificIndex = warps.length;
    warps.push({
      bandIndex,
      rows: safeRows,
      cols: safeCols,
      vertexCount,
      isQuadSource: true,
      restBoundsPx: { x: bounds.x, y: bounds.y, w: bounds.w, h: bounds.h },
      keyforms,
    });

    const defIndex = deformers.length;
    deformers.push({
      id,
      type: 0,
      parentPartIndex: 0,
      parentDeformerIndex: parentDefIdx,
      specificIndex,
      bandIndex,
    });
    return defIndex;
  };

  // Emit all DeformerTree deformers (splitting multi-binding nodes into nested chains)
  for (const node of sortedDeformers) {
    let curParent = node.parentId ? (treeDefToLeafIdx.get(node.parentId) ?? -1) : -1;

    if (node.type === 'rotation') {
      const rotNode = node as RotationDeformer;
      const activeBindings = rotNode.bindings.filter((b) => b.keyforms.length > 0);
      if (activeBindings.length === 0) {
        curParent = emitRotationDeformer(rotNode.id, curParent, rotNode.origin, null);
      } else {
        for (let b = 0; b < activeBindings.length; b++) {
          const id = b === 0 ? rotNode.id : `${rotNode.id}_b${b}`;
          curParent = emitRotationDeformer(id, curParent, rotNode.origin, activeBindings[b]);
        }
      }
    } else {
      const warpNode = node as WarpDeformer;
      const activeBindings = warpNode.bindings.filter((b) => b.keyforms.length > 0);
      if (activeBindings.length === 0) {
        curParent = emitWarpDeformer(
          warpNode.id,
          curParent,
          warpNode.bounds,
          warpNode.cols,
          warpNode.rows,
          warpNode.interp,
          null
        );
      } else {
        for (let b = 0; b < activeBindings.length; b++) {
          const id = b === 0 ? warpNode.id : `${warpNode.id}_b${b}`;
          curParent = emitWarpDeformer(
            id,
            curParent,
            warpNode.bounds,
            warpNode.cols,
            warpNode.rows,
            warpNode.interp,
            activeBindings[b]
          );
        }
      }
    }

    treeDefToLeafIdx.set(node.id, curParent);
  }

  // 4. Emit ArtMeshes
  const partMetaById = new Map<string, Live2DPartMeta>();
  for (const p of manifest.parts) partMetaById.set(p.id, p);

  const artMeshNodeById = new Map<string, ArtMeshNode>();
  for (const am of tree.artMeshes) artMeshNodeById.set(am.partId, am);

  // Normalize drawOrder cleanly into Cubism standard [0..1000]
  const rawDrawOrders = manifest.parts.map((p) => {
    const am = artMeshNodeById.get(p.id);
    return am ? am.baseDrawOrder : p.zIndex * 10;
  });
  const minRawOrder = rawDrawOrders.reduce((m, v) => Math.min(m, v), 0);
  const maxRawOrder = rawDrawOrders.reduce((m, v) => Math.max(m, v), 100);
  const orderSpan = Math.max(1, maxRawOrder - minRawOrder);
  const normalizeDrawOrder = (raw: number) =>
    clamp(50 + ((raw - minRawOrder) / orderSpan) * 850, 0, 1000);

  const usedMeshIds = new Set<string>();
  const artMeshes: InternalArtMesh[] = [];
  const partIdToArtMeshIdx = new Map<string, number>();
  let bakedSkinnedMeshes = 0;

  for (let pIdx = 0; pIdx < manifest.parts.length; pIdx++) {
    const part = manifest.parts[pIdx];
    const placement = atlasLayout.byPartId[part.id];
    if (!placement) continue;
    const page = atlasLayout.pages[placement.pageIndex];
    if (!page) continue;

    const amNode = artMeshNodeById.get(part.id);
    const cols = Math.max(2, part.meshCols);
    const rows = Math.max(2, part.meshRows);
    const vertCount = (cols + 1) * (rows + 1);

    // Build rest grid positions (canvas px) & Cubism atlas UVs
    const restX = new Float64Array(vertCount);
    const restY = new Float64Array(vertCount);
    const uvs = new Array<number>(vertCount * 2);
    let ptr = 0;
    let uvPtr = 0;
    for (let r = 0; r <= rows; r++) {
      const v = r / rows;
      const py = part.bounds.y + v * part.bounds.h;
      for (let c = 0; c <= cols; c++) {
        const u = c / cols;
        const px = part.bounds.x + u * part.bounds.w;
        restX[ptr] = px;
        restY[ptr] = py;
        const [uA, vA] = mapPartUvToCubismAtlasUv(u, v, placement, page.width, page.height);
        uvs[uvPtr++] = uA;
        uvs[uvPtr++] = vA;
        ptr++;
      }
    }

    // Build triangle indices (CCW in Y-up Cubism coordinates)
    const indices: number[] = [];
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const tl = r * (cols + 1) + c;
        const tr = tl + 1;
        const bl = tl + (cols + 1);
        const br = bl + 1;
        indices.push(tl, bl, tr, tr, bl, br);
      }
    }

    const override = options.partStates?.[part.id];
    const handSwapParamId = handSwapParamByPartId.get(part.id);
    // AI hand-swap overlays are always compiled as enabled ArtMeshes whose opacity [0 -> 1] is driven
    // by `ParamHandSwapN`, so VTube Studio .exp3.json hotkeys can toggle them cleanly on/off.
    const visible = handSwapParamId ? true : (override ? override.visible : part.visible);
    const rawOpacity = clamp(
      handSwapParamId ? (part.opacity > 0 ? part.opacity : 1) : (override ? override.opacity : part.opacity),
      0,
      1
    );
    // Guarantee hidden layers render invisible in every Cubism runtime (VTS, Live2DViewerEX, Web/Native SDK)
    const baseOpacity = visible ? rawOpacity : 0;
    const baseRawOrder = amNode ? amNode.baseDrawOrder : part.zIndex * 10;
    const pivotX = amNode?.pivot ? amNode.pivot[0] : part.pivot[0] * canvasW;
    const pivotY = amNode?.pivot ? amNode.pivot[1] : part.pivot[1] * canvasH;

    let parentDefIdx = amNode?.parentDeformerId
      ? (treeDefToLeafIdx.get(amNode.parentDeformerId) ?? -1)
      : -1;

    // Resolve Multiply / Screen color tints (for V4.2): compose global -> group -> per-part tint
    const resolveEffectiveColor = (
      baseMul: [number, number, number],
      baseScr: [number, number, number],
      tint?: PartColorTint
    ): void => {
      if (tint?.multiplyColor) {
        const [r, g, b, a] = tint.multiplyColor;
        baseMul[0] *= clamp(1 + (r - 1) * a, 0, 1);
        baseMul[1] *= clamp(1 + (g - 1) * a, 0, 1);
        baseMul[2] *= clamp(1 + (b - 1) * a, 0, 1);
      }
      if (tint?.screenColor) {
        const [r, g, b, a] = tint.screenColor;
        const sr = clamp(r * a, 0, 1);
        const sg = clamp(g * a, 0, 1);
        const sb = clamp(b * a, 0, 1);
        baseScr[0] = baseScr[0] + sr - baseScr[0] * sr;
        baseScr[1] = baseScr[1] + sg - baseScr[1] * sg;
        baseScr[2] = baseScr[2] + sb - baseScr[2] * sb;
      }
    };
    const multiplyColor: [number, number, number] = [1, 1, 1];
    const screenColor: [number, number, number] = [0, 0, 0];
    resolveEffectiveColor(multiplyColor, screenColor, options.groupTints?.all);
    resolveEffectiveColor(multiplyColor, screenColor, options.groupTints?.[part.group]);
    if (amNode?.multiplyColor || amNode?.screenColor) {
      resolveEffectiveColor(multiplyColor, screenColor, {
        multiplyColor: amNode.multiplyColor,
        screenColor: amNode.screenColor,
      });
    }
    // Glossy eye highlights & starry specular boost (matches webglRenderer.ts u_sparkleBoost)
    if (
      includeVisualOverlays &&
      (part.id.includes('highlight_main') ||
        part.id.includes('highlight_sub') ||
        part.id.includes('starry'))
    ) {
      resolveEffectiveColor(multiplyColor, screenColor, {
        screenColor: [0.24, 0.24, 0.28, 1.0],
      });
    }

    // Special Case: Multi-bone LBS Skinning (`amNode.skinning`) -> bake into a clean
    // 3x3 (ParamBodyAngleX x ParamBodyAngleZ) ArtMesh keyform table detached from spine parent
    // so VTube Studio & Live2DViewerEX get the exact same smooth multi-bone torso bending!
    let bandIndex = 0;
    const keyforms: InternalArtMesh['keyforms'] = [];

    if (amNode?.skinning && amNode.skinning.boneIds.length > 0) {
      bakedSkinnedMeshes++;
      // Detach from spine rotation deformer since LBS evaluates full world spine bend
      parentDefIdx = -1;
      const bodyXIdx = paramIndexMap.get('ParamBodyAngleX')!;
      const bodyZIdx = paramIndexMap.get('ParamBodyAngleZ')!;
      const bxTicks = [-15, 0, 15];
      const bzTicks = [-12, 0, 12];
      bandIndex = bindingsBuilder.addBand([
        { paramIndex: bodyXIdx, keys: bxTicks },
        { paramIndex: bodyZIdx, keys: bzTicks },
      ]);

      const basePosF32 = new Float32Array(vertCount * 2);
      const localUvsF32 = new Float32Array(vertCount * 2);
      const outPosF32 = new Float32Array(vertCount * 2);
      let uvIdx = 0;
      for (let r = 0; r <= rows; r++) {
        const v = r / rows;
        for (let c = 0; c <= cols; c++) {
          const u = c / cols;
          const idx = r * (cols + 1) + c;
          basePosF32[idx * 2] = restX[idx];
          basePosF32[idx * 2 + 1] = restY[idx];
          localUvsF32[uvIdx++] = u;
          localUvsF32[uvIdx++] = v;
        }
      }

      // Column-major order: axis 0 (bodyX) varies fastest
      const total = bxTicks.length * bzTicks.length;
      for (let colIdx = 0; colIdx < total; colIdx++) {
        const ix = colIdx % bxTicks.length;
        const iz = Math.floor(colIdx / bxTicks.length);
        const pVals = makeDefaultParams();
        pVals.ParamBodyAngleX = bxTicks[ix];
        pVals.ParamBodyAngleZ = bzTicks[iz];

        const evalTree = evaluateDeformerStates(tree, pVals);
        const res = evaluateArtMesh(
          amNode,
          part,
          basePosF32,
          localUvsF32,
          outPosF32,
          evalTree.states,
          evalTree.nodeMap,
          pVals,
          [0, 0],
          [canvasW, canvasH]
        );

        const xys = new Array<number>(vertCount * 2);
        for (let i = 0; i < vertCount; i++) {
          xys[i * 2] = pxToCubismX(outPosF32[i * 2]);
          xys[i * 2 + 1] = pxToCubismY(outPosF32[i * 2 + 1]);
        }
        keyforms.push({
          opacity: clamp(baseOpacity * res.opacity, 0, 1),
          drawOrder: normalizeDrawOrder(res.drawOrder),
          xys,
        });
      }
    } else {
      // Standard ArtMesh: handle 0, 1, or multiple MeshParamBindings cleanly!
      const activeBindings: MeshParamBinding[] = (amNode?.bindings ?? []).filter(
        (b) => b.keyforms.length > 0 && b.paramIds.length > 0
      );

      // Inject dynamic opacity toggle bindings for AI hand-swap overlays (`ParamHandSwapN`: 0 -> 1)
      // and default arm suppression (`ParamHideArmL` / `ParamHideArmR`: 1 -> 0, VTB-LIVE-2401 pattern).
      if (handSwapParamId) {
        activeBindings.push({
          id: `${part.id}_hand_swap_toggle`,
          paramIds: [handSwapParamId as ParamId],
          keyValues: [[0, 1]],
          keyforms: [{ opacity: 0 }, { opacity: 1 }],
        });
      } else if (handSwapParts.length > 0 && visible) {
        if (DEFAULT_ARM_L_SET.has(part.id)) {
          activeBindings.push({
            id: `${part.id}_hide_arm_L`,
            paramIds: [PARAM_HIDE_ARM_L as ParamId],
            keyValues: [[0, 1]],
            keyforms: [{ opacity: 1 }, { opacity: 0 }],
          });
        } else if (DEFAULT_ARM_R_SET.has(part.id)) {
          activeBindings.push({
            id: `${part.id}_hide_arm_R`,
            paramIds: [PARAM_HIDE_ARM_R as ParamId],
            keyValues: [[0, 1]],
            keyforms: [{ opacity: 1 }, { opacity: 0 }],
          });
        }
      }

      // Deduplicate & gather all unique bound parameter axes across bindings.
      // If combined Cartesian product <= 27 (e.g. 3x3 or 3x3x3), merge directly into one exact
      // ArtMesh keyform table; otherwise keep the highest-impact bindings (opacity/drawOrder/first)
      // on the ArtMesh and peel excess displacement-only bindings into a thin wrapper WarpDeformer.
      const mergedBindings: MeshParamBinding[] = [];
      const peeledBindings: MeshParamBinding[] = [];
      const axisKeyMap = new Map<ParamId, Set<number>>();

      const estimateProduct = (extra?: MeshParamBinding): number => {
        const tmp = new Map<ParamId, number>();
        for (const [k, s] of axisKeyMap) tmp.set(k, s.size);
        if (extra) {
          for (let a = 0; a < extra.paramIds.length; a++) {
            const pid = extra.paramIds[a];
            const set = new Set(axisKeyMap.get(pid) ?? []);
            for (const kv of extra.keyValues[a] ?? [0]) set.add(kv);
            tmp.set(pid, set.size);
          }
        }
        let prod = 1;
        for (const sz of tmp.values()) prod *= Math.max(1, sz);
        return prod;
      };

      // Prioritize bindings that affect opacity or drawOrder first so they always live on the ArtMesh
      const orderedBindings = [...activeBindings].sort((a, b) => {
        const aHasMeta = a.keyforms.some(
          (k) => (k.opacity !== undefined && k.opacity !== 1) || (k.drawOrderOffset ?? 0) !== 0
        );
        const bHasMeta = b.keyforms.some(
          (k) => (k.opacity !== undefined && k.opacity !== 1) || (k.drawOrderOffset ?? 0) !== 0
        );
        return Number(bHasMeta) - Number(aHasMeta);
      });

      for (const b of orderedBindings) {
        if (estimateProduct(b) <= 36) {
          mergedBindings.push(b);
          for (let a = 0; a < b.paramIds.length; a++) {
            const pid = b.paramIds[a];
            let set = axisKeyMap.get(pid);
            if (!set) {
              set = new Set<number>();
              axisKeyMap.set(pid, set);
            }
            for (const kv of b.keyValues[a] ?? [0]) set.add(kv);
          }
        } else {
          peeledBindings.push(b);
        }
      }

      // Emit thin wrapper WarpDeformers for any peeled excess bindings so no motion or grid dx/dy is lost
      for (let pb = 0; pb < peeledBindings.length; pb++) {
        const b = peeledBindings[pb];
        const wCols = Math.max(2, b.gridCols ?? 2);
        const wRows = Math.max(2, b.gridRows ?? 2);
        const wVerts = (wCols + 1) * (wRows + 1);
        const srcGCols = b.gridCols ?? 3;
        const srcGRows = b.gridRows ?? 3;
        const srcGCount = (srcGCols + 1) * (srcGRows + 1);
        const bInterp = b.interp ?? (srcGCols === 3 && srcGRows === 3 ? 'cubicBezier' : 'bilinear');
        const warpKfs = b.keyforms.map((kf) => {
          const dx = new Array<number>(wVerts).fill(0);
          const dy = new Array<number>(wVerts).fill(0);
          const tx = kf.tx ?? 0;
          const ty = kf.ty ?? 0;
          const sx = kf.scaleX ?? 1;
          const sy = kf.scaleY ?? 1;
          const rad = ((kf.angleDeg ?? 0) * Math.PI) / 180;
          const cos = Math.cos(rad);
          const sin = Math.sin(rad);
          const hasCoarse = Boolean(kf.dx && kf.dy && kf.dx.length === srcGCount && kf.dy.length === srcGCount);
          const hasFine = Boolean(kf.dx && kf.dy && kf.dx.length === vertCount && kf.dy.length === vertCount);
          let wp = 0;
          for (let r = 0; r <= wRows; r++) {
            const v = r / wRows;
            const py = part.bounds.y + v * part.bounds.h;
            for (let c = 0; c <= wCols; c++) {
              const u = c / wCols;
              const px = part.bounds.x + u * part.bounds.w;
              const lx = (px - pivotX) * sx;
              const ly = (py - pivotY) * sy;
              let nx = pivotX + lx * cos - ly * sin + tx;
              let ny = pivotY + lx * sin + ly * cos + ty;
              if (hasCoarse) {
                const disp = evalWarpDisplacement(u, v, srcGCols, srcGRows, kf.dx!, kf.dy!, bInterp);
                nx += disp[0];
                ny += disp[1];
              } else if (hasFine) {
                const disp = evalWarpDisplacement(u, v, cols, rows, kf.dx!, kf.dy!, 'bilinear');
                nx += disp[0];
                ny += disp[1];
              }
              dx[wp] = nx - px;
              dy[wp] = ny - py;
              wp++;
            }
          }
          return { dx, dy, opacity: kf.opacity };
        });
        parentDefIdx = emitWarpDeformer(
          `${part.id}_wrap_${pb}`,
          parentDefIdx,
          part.bounds,
          wCols,
          wRows,
          'bilinear',
          {
            id: `${part.id}_wrap_b_${pb}`,
            paramIds: b.paramIds,
            keyValues: b.keyValues,
            keyforms: warpKfs,
          }
        );
      }

      if (mergedBindings.length === 0) {
        const xys = new Array<number>(vertCount * 2);
        for (let i = 0; i < vertCount; i++) {
          const [lx, ly] = canvasPxToParentLocal(restX[i], restY[i], parentDefIdx);
          xys[i * 2] = lx;
          xys[i * 2 + 1] = ly;
        }
        keyforms.push({
          opacity: baseOpacity,
          drawOrder: normalizeDrawOrder(baseRawOrder),
          xys,
        });
      } else {
        const axes: Array<{ paramId: ParamId; paramIndex: number; keys: number[] }> = [];
        const dims: number[] = [];
        for (const [pid, keySet] of axisKeyMap.entries()) {
          const pIdx = paramIndexMap.get(pid);
          if (pIdx === undefined) continue;
          const keys = Array.from(keySet).sort((a, b) => a - b);
          axes.push({ paramId: pid, paramIndex: pIdx, keys });
          dims.push(keys.length);
        }

        bandIndex = bindingsBuilder.addBand(
          axes.map((a) => ({ paramIndex: a.paramIndex, keys: a.keys }))
        );
        const totalKfs = dims.reduce((acc, d) => acc * d, 1);

        const curX = new Float64Array(vertCount);
        const curY = new Float64Array(vertCount);

        for (let colIdx = 0; colIdx < totalKfs; colIdx++) {
          // Decode parameter values for this keyform combination (Cubism column-major)
          const paramCombo = new Map<ParamId, number>();
          let rem = colIdx;
          for (let d = 0; d < axes.length; d++) {
            const coord = rem % dims[d];
            rem = Math.floor(rem / dims[d]);
            paramCombo.set(axes[d].paramId, axes[d].keys[coord]);
          }

          curX.set(restX);
          curY.set(restY);
          let combinedOpacity = baseOpacity;
          let combinedDrawOrderOffset = 0;

          // Evaluate each merged binding at `paramCombo` (exact multilinear blend if a binding
          // only uses a subset of ticks)
          for (const b of mergedBindings) {
            // Find exact matching keyform if all ticks exist, or interpolate
            const bDims = b.keyValues.map((kv) => Math.max(1, kv.length));
            // Compute exact weights per axis of binding `b`
            let idxs = [0];
            let wts = [1];
            for (let a = 0; a < b.paramIds.length; a++) {
              const val = paramCombo.get(b.paramIds[a]) ?? 0;
              const ticks = b.keyValues[a] ?? [0];
              const dim = bDims[a];
              let lo = 0;
              let hi = 0;
              let t = 0;
              if (dim > 1) {
                if (val <= ticks[0]) {
                  lo = 0;
                  hi = 0;
                } else if (val >= ticks[dim - 1]) {
                  lo = dim - 1;
                  hi = dim - 1;
                } else {
                  for (let k = 0; k < dim - 1; k++) {
                    if (val >= ticks[k] && val <= ticks[k + 1]) {
                      lo = k;
                      hi = k + 1;
                      const span = ticks[hi] - ticks[lo];
                      t = span > 1e-8 ? (val - ticks[lo]) / span : 0;
                      break;
                    }
                  }
                }
              }
              const nextIdxs: number[] = [];
              const nextWts: number[] = [];
              for (let m = 0; m < idxs.length; m++) {
                if (lo === hi || t <= 1e-6) {
                  nextIdxs.push(idxs[m] * dim + lo);
                  nextWts.push(wts[m]);
                } else if (t >= 1 - 1e-6) {
                  nextIdxs.push(idxs[m] * dim + hi);
                  nextWts.push(wts[m]);
                } else {
                  nextIdxs.push(idxs[m] * dim + lo);
                  nextWts.push(wts[m] * (1 - t));
                  nextIdxs.push(idxs[m] * dim + hi);
                  nextWts.push(wts[m] * t);
                }
              }
              idxs = nextIdxs;
              wts = nextWts;
            }

            if (idxs.length === 1) {
              const meta = applyMeshKeyformToVertices(
                part,
                pivotX,
                pivotY,
                b,
                idxs[0],
                curX,
                curY
              );
              combinedOpacity *= meta.opacity;
              combinedDrawOrderOffset += meta.drawOrderOffset;
            } else {
              // Weighted blend across active corners
              const accDx = new Float64Array(vertCount);
              const accDy = new Float64Array(vertCount);
              let accOp = 0;
              let accOrder = 0;
              for (let c = 0; c < idxs.length; c++) {
                const w = wts[c];
                const tmpX = new Float64Array(curX);
                const tmpY = new Float64Array(curY);
                const meta = applyMeshKeyformToVertices(
                  part,
                  pivotX,
                  pivotY,
                  b,
                  idxs[c],
                  tmpX,
                  tmpY
                );
                for (let v = 0; v < vertCount; v++) {
                  accDx[v] += w * (tmpX[v] - curX[v]);
                  accDy[v] += w * (tmpY[v] - curY[v]);
                }
                accOp += w * meta.opacity;
                accOrder += w * meta.drawOrderOffset;
              }
              for (let v = 0; v < vertCount; v++) {
                curX[v] += accDx[v];
                curY[v] += accDy[v];
              }
              combinedOpacity *= accOp;
              combinedDrawOrderOffset += accOrder;
            }
          }

          const xys = new Array<number>(vertCount * 2);
          for (let i = 0; i < vertCount; i++) {
            const [lx, ly] = canvasPxToParentLocal(curX[i], curY[i], parentDefIdx);
            xys[i * 2] = lx;
            xys[i * 2 + 1] = ly;
          }
          keyforms.push({
            opacity: clamp(combinedOpacity, 0, 1),
            drawOrder: normalizeDrawOrder(baseRawOrder + combinedDrawOrderOffset),
            xys,
          });
        }
      }
    }

    const meshId = sanitizeCubismId(`ArtMesh_${part.id}`, 'ArtMesh', usedMeshIds);
    const parentPartIndex = groupToPartIdx.get(part.group) ?? 0;
    const amIdx = artMeshes.length;
    partIdToArtMeshIdx.set(part.id, amIdx);

    artMeshes.push({
      id: meshId,
      partId: part.id,
      parentPartIndex,
      parentDeformerIndex: parentDefIdx,
      textureIndex: placement.pageIndex,
      drawableFlags: DRAWABLE_FLAG_DOUBLE_SIDED,
      visible,
      vertexCount: vertCount,
      uvs,
      indices,
      maskPartIds: part.clipBy ? [part.clipBy] : [],
      bandIndex,
      multiplyColor,
      screenColor,
      keyforms,
    });
  }

  // 4B. WebGL-Parity Visual Detail Overlays (native Cubism ArtMeshes + Clipping Masks):
  //   1) Dynamic forehead cast shadow from hair_bangs clipped onto face_base
  //   2) Dynamic rosy cheek blush driven by ParamCheek clipped onto face_base
  //   3) Translucent brows & upper lashes / closed eyes showing softly through hair_bangs
  if (includeVisualOverlays) {
    const faceIdx = partIdToArtMeshIdx.get('face_base');
    const facePart = partMetaById.get('face_base');
    const faceMesh = faceIdx !== undefined ? artMeshes[faceIdx] : undefined;
    const bangsIdx = partIdToArtMeshIdx.get('hair_bangs');
    const bangsPart = partMetaById.get('hair_bangs');
    const bangsMesh = bangsIdx !== undefined ? artMeshes[bangsIdx] : undefined;

    // Pass 1: Dynamic Forehead Cast Shadow from Bangs (Multiply blend, clipped by face_base)
    if (faceMesh && faceMesh.visible && bangsMesh && bangsMesh.visible && bangsPart) {
      const faceBaseOrder = faceMesh.keyforms[0]?.drawOrder ?? 400;
      const angleXIdx = paramIndexMap.get('ParamAngleX');
      const cols = Math.max(2, bangsPart.meshCols);
      const rows = Math.max(2, bangsPart.meshRows);
      const vc = (cols + 1) * (rows + 1);
      const restShadowX = new Float64Array(vc);
      const restShadowY = new Float64Array(vc);
      let sPtr = 0;
      for (let r = 0; r <= rows; r++) {
        const py = bangsPart.bounds.y + (r / rows) * bangsPart.bounds.h;
        for (let c = 0; c <= cols; c++) {
          const px = bangsPart.bounds.x + (c / cols) * bangsPart.bounds.w;
          restShadowX[sPtr] = px;
          restShadowY[sPtr] = py;
          sPtr++;
        }
      }
      const shadowTicks = [-30, 0, 30];
      const shadowBand =
        angleXIdx !== undefined
          ? bindingsBuilder.addBand([{ paramIndex: angleXIdx, keys: shadowTicks }])
          : 0;
      const shadowKeyforms: InternalArtMesh['keyforms'] = (
        angleXIdx !== undefined ? shadowTicks : [0]
      ).map((axDeg) => {
        const axNorm = axDeg / 30;
        const offX = -axNorm * 4.5;
        const offY = 9.0;
        const xys = new Array<number>(vc * 2);
        for (let v = 0; v < vc; v++) {
          const [lx, ly] = canvasPxToParentLocal(
            restShadowX[v] + offX,
            restShadowY[v] + offY,
            bangsMesh.parentDeformerIndex
          );
          xys[v * 2] = lx;
          xys[v * 2 + 1] = ly;
        }
        return {
          opacity: 0.16,
          drawOrder: clamp(faceBaseOrder + 1, 0, 1000),
          xys,
        };
      });
      artMeshes.push({
        id: sanitizeCubismId('ArtMesh_bangs_cast_shadow', 'ArtMesh', usedMeshIds),
        partId: '__bangs_cast_shadow__',
        parentPartIndex: faceMesh.parentPartIndex,
        parentDeformerIndex: bangsMesh.parentDeformerIndex,
        textureIndex: bangsMesh.textureIndex,
        drawableFlags: DRAWABLE_FLAG_MULTIPLY | DRAWABLE_FLAG_DOUBLE_SIDED,
        visible: true,
        vertexCount: vc,
        uvs: bangsMesh.uvs.slice(),
        indices: bangsMesh.indices.slice(),
        maskPartIds: ['face_base'],
        bandIndex: shadowBand,
        multiplyColor: [0.28, 0.24, 0.36],
        screenColor: [0, 0, 0],
        keyforms: shadowKeyforms,
      });
    }

    // Pass 2: Dynamic Rosy Cheek Blush driven by ParamCheek (clipped by face_base)
    const blushPlacement = atlasLayout.byPartId[SYNTHETIC_CHEEK_BLUSH_PART_ID];
    const blushPage = blushPlacement ? atlasLayout.pages[blushPlacement.pageIndex] : undefined;
    const cheekParamIdx = paramIndexMap.get('ParamCheek');
    if (
      faceMesh &&
      faceMesh.visible &&
      facePart &&
      blushPlacement &&
      blushPage &&
      cheekParamIdx !== undefined
    ) {
      const faceBaseOrder = faceMesh.keyforms[0]?.drawOrder ?? 400;
      const bCols = 2;
      const bRows = 2;
      const bVc = (bCols + 1) * (bRows + 1);
      const bUvs = new Array<number>(bVc * 2);
      const bXys = new Array<number>(bVc * 2);
      const bIndices: number[] = [];
      let ptr = 0;
      for (let r = 0; r <= bRows; r++) {
        const v = r / bRows;
        const py = facePart.bounds.y + v * facePart.bounds.h;
        for (let c = 0; c <= bCols; c++) {
          const u = c / bCols;
          const px = facePart.bounds.x + u * facePart.bounds.w;
          const [uA, vA] = mapPartUvToCubismAtlasUv(
            u,
            v,
            blushPlacement,
            blushPage.width,
            blushPage.height
          );
          const [lx, ly] = canvasPxToParentLocal(px, py, faceMesh.parentDeformerIndex);
          bUvs[ptr * 2] = uA;
          bUvs[ptr * 2 + 1] = vA;
          bXys[ptr * 2] = lx;
          bXys[ptr * 2 + 1] = ly;
          ptr++;
        }
      }
      for (let r = 0; r < bRows; r++) {
        for (let c = 0; c < bCols; c++) {
          const tl = r * (bCols + 1) + c;
          const tr = tl + 1;
          const bl = tl + (bCols + 1);
          const br = bl + 1;
          bIndices.push(tl, bl, tr, tr, bl, br);
        }
      }
      const blushBand = bindingsBuilder.addBand([{ paramIndex: cheekParamIdx, keys: [0, 1] }]);
      artMeshes.push({
        id: sanitizeCubismId('ArtMesh_cheek_blush', 'ArtMesh', usedMeshIds),
        partId: SYNTHETIC_CHEEK_BLUSH_PART_ID,
        parentPartIndex: faceMesh.parentPartIndex,
        parentDeformerIndex: faceMesh.parentDeformerIndex,
        textureIndex: blushPlacement.pageIndex,
        drawableFlags: DRAWABLE_FLAG_DOUBLE_SIDED,
        visible: true,
        vertexCount: bVc,
        uvs: bUvs,
        indices: bIndices,
        maskPartIds: ['face_base'],
        bandIndex: blushBand,
        multiplyColor: [1, 1, 1],
        screenColor: [0, 0, 0],
        keyforms: [
          { opacity: 0.0, drawOrder: clamp(faceBaseOrder + 2, 0, 1000), xys: bXys },
          { opacity: 0.9, drawOrder: clamp(faceBaseOrder + 2, 0, 1000), xys: bXys },
        ],
      });
    }

    // Pass 3: Translucent Brows & Upper Lashes / Closed Eyes over Bangs (clipped by hair_bangs)
    if (bangsMesh && bangsMesh.visible) {
      const bangsBaseOrder = bangsMesh.keyforms[0]?.drawOrder ?? 850;
      const overlaySpecs: Array<{ srcPartId: string; alphaScale: number; orderDelta: number }> = [
        { srcPartId: 'eye_R_lashes_upper', alphaScale: 0.24, orderDelta: 2 },
        { srcPartId: 'eye_L_lashes_upper', alphaScale: 0.24, orderDelta: 3 },
        { srcPartId: 'eye_R_closed', alphaScale: 0.24, orderDelta: 4 },
        { srcPartId: 'eye_L_closed', alphaScale: 0.24, orderDelta: 5 },
        { srcPartId: 'brow_R', alphaScale: 0.66, orderDelta: 6 },
        { srcPartId: 'brow_L', alphaScale: 0.66, orderDelta: 7 },
      ];
      for (const spec of overlaySpecs) {
        const srcIdx = partIdToArtMeshIdx.get(spec.srcPartId);
        if (srcIdx === undefined) continue;
        const srcMesh = artMeshes[srcIdx];
        if (!srcMesh.visible) continue;
        artMeshes.push({
          id: sanitizeCubismId(`ArtMesh_${spec.srcPartId}_over_bangs`, 'ArtMesh', usedMeshIds),
          partId: `${spec.srcPartId}_over_bangs`,
          parentPartIndex: srcMesh.parentPartIndex,
          parentDeformerIndex: srcMesh.parentDeformerIndex,
          textureIndex: srcMesh.textureIndex,
          drawableFlags: srcMesh.drawableFlags,
          visible: true,
          vertexCount: srcMesh.vertexCount,
          uvs: srcMesh.uvs.slice(),
          indices: srcMesh.indices.slice(),
          maskPartIds: ['hair_bangs'],
          bandIndex: srcMesh.bandIndex,
          multiplyColor: [...srcMesh.multiplyColor] as [number, number, number],
          screenColor: [...srcMesh.screenColor] as [number, number, number],
          keyforms: srcMesh.keyforms.map((kf) => ({
            opacity: clamp(kf.opacity * spec.alphaScale, 0, 1),
            drawOrder: clamp(bangsBaseOrder + spec.orderDelta, 0, 1000),
            xys: kf.xys,
          })),
        });
      }
    }
  }

  // 5. Collect enabled Glue bindings
  const activeGlues: Array<{
    id: string;
    meshIdxA: number;
    meshIdxB: number;
    intensity: number;
    infos: Array<{ weight: number; positionIndex: number }>;
  }> = [];

  if (includeGlues && tree.glues && tree.glues.length > 0) {
    const usedGlueIds = new Set<string>();
    for (const g of tree.glues as GlueBinding[]) {
      if (g.enabled === false || g.intensity <= 0 || g.pairs.length === 0) continue;
      const idxA = partIdToArtMeshIdx.get(g.partA);
      const idxB = partIdToArtMeshIdx.get(g.partB);
      if (idxA === undefined || idxB === undefined || idxA === idxB) continue;
      const maxVertA = artMeshes[idxA].vertexCount;
      const maxVertB = artMeshes[idxB].vertexCount;
      // Cubism GlueInfo stores EVEN-LENGTH interleaved pairs:
      // [ (weightA, vertexA), (1 - weightA, vertexB), ... ]
      const infos: Array<{ weight: number; positionIndex: number }> = [];
      for (const pair of g.pairs) {
        if (
          pair.vertexA >= 0 &&
          pair.vertexA < maxVertA &&
          pair.vertexB >= 0 &&
          pair.vertexB < maxVertB
        ) {
          const wA = clamp(pair.weightA, 0, 1);
          infos.push({ weight: wA, positionIndex: pair.vertexA });
          infos.push({ weight: 1 - wA, positionIndex: pair.vertexB });
        }
      }
      if (infos.length > 0) {
        activeGlues.push({
          id: sanitizeCubismId(g.id, 'Glue', usedGlueIds),
          meshIdxA: idxA,
          meshIdxB: idxB,
          intensity: clamp(g.intensity, 0, 1),
          infos,
        });
      }
    }
  }

  // =========================================================================
  // 6. Flatten all sections into Cubism SoA arrays
  // =========================================================================
  const finalizedBindings = bindingsBuilder.finalize();

  // Part Keyforms (1 constant keyform per part)
  const partKeyformDrawOrders = parts.map((p) => p.drawOrder);

  // Flatten WarpDeformer Keyforms + KeyformPositions
  const keyformPositionXys: number[] = [];

  const warpKeyformBegin: number[] = [];
  const warpKeyformCount: number[] = [];
  const warpVertexCounts: number[] = [];
  const warpRows: number[] = [];
  const warpCols: number[] = [];
  const warpIsQuadSource: boolean[] = [];
  const warpKfOpacities: number[] = [];
  const warpKfPosBegin: number[] = [];

  for (const w of warps) {
    warpKeyformBegin.push(warpKfOpacities.length);
    warpKeyformCount.push(w.keyforms.length);
    warpVertexCounts.push(w.vertexCount);
    warpRows.push(w.rows);
    warpCols.push(w.cols);
    warpIsQuadSource.push(w.isQuadSource);
    for (const kf of w.keyforms) {
      warpKfOpacities.push(kf.opacity);
      warpKfPosBegin.push(keyformPositionXys.length);
      for (let i = 0; i < kf.xys.length; i++) keyformPositionXys.push(kf.xys[i]);
    }
  }

  // Flatten RotationDeformer Keyforms
  const rotKeyformBegin: number[] = [];
  const rotKeyformCount: number[] = [];
  const rotBaseAngles: number[] = [];
  const rotKfOpacities: number[] = [];
  const rotKfAngles: number[] = [];
  const rotKfOriginX: number[] = [];
  const rotKfOriginY: number[] = [];
  const rotKfScales: number[] = [];
  const rotKfReflectX: boolean[] = [];
  const rotKfReflectY: boolean[] = [];

  for (const r of rotations) {
    rotKeyformBegin.push(rotKfOpacities.length);
    rotKeyformCount.push(r.keyforms.length);
    rotBaseAngles.push(r.baseAngle);
    for (const kf of r.keyforms) {
      rotKfOpacities.push(kf.opacity);
      rotKfAngles.push(kf.angle);
      rotKfOriginX.push(kf.originX);
      rotKfOriginY.push(kf.originY);
      rotKfScales.push(kf.scale);
      rotKfReflectX.push(kf.reflectX);
      rotKfReflectY.push(kf.reflectY);
    }
  }

  // Flatten ArtMeshes, UVs, PositionIndices, DrawableMasks, and V4.2 Colors
  const amKfBegin: number[] = [];
  const amKfCount: number[] = [];
  const amUvBegin: number[] = [];
  const amIdxBegin: number[] = [];
  const amIdxCount: number[] = [];
  const amVertCount: number[] = [];
  const amMaskBegin: number[] = [];
  const amMaskCount: number[] = [];

  const amKfOpacities: number[] = [];
  const amKfDrawOrders: number[] = [];
  const amKfPosBegin: number[] = [];

  const flatUvs: number[] = [];
  const flatPosIndices: number[] = [];
  const flatMasks: number[] = [];

  // V4.2 Color arrays (1 color per ArtMesh, plus 1 default identity color if warps/rotations exist)
  const mulR: number[] = [];
  const mulG: number[] = [];
  const mulB: number[] = [];
  const scrR: number[] = [];
  const scrG: number[] = [];
  const scrB: number[] = [];
  const warpColorBegin: number[] = [];
  const rotColorBegin: number[] = [];
  const amColorBegin: number[] = [];

  if (targetVersion === '4.2') {
    // Cubism v4.2 requires key_color_off[i] + key_len[i] <= cnt.keyform_mul_colors
    // for every warp deformer, rotation deformer, and art mesh.
    for (const w of warps) {
      warpColorBegin.push(mulR.length);
      for (let k = 0; k < w.keyforms.length; k++) {
        mulR.push(1);
        mulG.push(1);
        mulB.push(1);
        scrR.push(0);
        scrG.push(0);
        scrB.push(0);
      }
    }
    for (const r of rotations) {
      rotColorBegin.push(mulR.length);
      for (let k = 0; k < r.keyforms.length; k++) {
        mulR.push(1);
        mulG.push(1);
        mulB.push(1);
        scrR.push(0);
        scrG.push(0);
        scrB.push(0);
      }
    }
  }

  for (const am of artMeshes) {
    amKfBegin.push(amKfOpacities.length);
    amKfCount.push(am.keyforms.length);
    amUvBegin.push(flatUvs.length);
    for (let i = 0; i < am.uvs.length; i++) flatUvs.push(am.uvs[i]);

    amIdxBegin.push(flatPosIndices.length);
    amIdxCount.push(am.indices.length);
    for (let i = 0; i < am.indices.length; i++) flatPosIndices.push(am.indices[i]);

    amVertCount.push(am.vertexCount);

    amMaskBegin.push(flatMasks.length);
    let mCount = 0;
    for (const mPartId of am.maskPartIds) {
      const mIdx = partIdToArtMeshIdx.get(mPartId);
      if (mIdx !== undefined && mIdx !== partIdToArtMeshIdx.get(am.partId)) {
        flatMasks.push(mIdx);
        mCount++;
      }
    }
    amMaskCount.push(mCount);

    for (const kf of am.keyforms) {
      amKfOpacities.push(kf.opacity);
      amKfDrawOrders.push(kf.drawOrder);
      amKfPosBegin.push(keyformPositionXys.length);
      for (let i = 0; i < kf.xys.length; i++) keyformPositionXys.push(kf.xys[i]);
    }

    if (targetVersion === '4.2') {
      amColorBegin.push(mulR.length);
      for (let k = 0; k < am.keyforms.length; k++) {
        mulR.push(am.multiplyColor[0]);
        mulG.push(am.multiplyColor[1]);
        mulB.push(am.multiplyColor[2]);
        scrR.push(am.screenColor[0]);
        scrG.push(am.screenColor[1]);
        scrB.push(am.screenColor[2]);
      }
    }
  }

  // DrawOrderGroup: 1 root group containing all ArtMeshes (type 0 = ART_MESH)
  const dogBegin = [0];
  const dogCount = [artMeshes.length];
  const dogTotalCount = [artMeshes.length];
  const dogMaxOrder = [1000];
  const dogMinOrder = [0];

  const dogObjTypes: number[] = [];
  const dogObjIndices: number[] = [];
  const dogObjSelfIndices: number[] = [];
  for (let i = 0; i < artMeshes.length; i++) {
    dogObjTypes.push(0); // ART_MESH
    dogObjIndices.push(i);
    dogObjSelfIndices.push(-1); // ART_MESH has no child group
  }

  // Glues flattened
  const glueIds: string[] = [];
  const glueBandIndices: number[] = [];
  const glueKfBegin: number[] = [];
  const glueKfCount: number[] = [];
  const glueMeshA: number[] = [];
  const glueMeshB: number[] = [];
  const glueInfoBegin: number[] = [];
  const glueInfoCount: number[] = [];
  const glueInfoWeights: number[] = [];
  const glueInfoPosIndices: number[] = [];
  const glueKfIntensities: number[] = [];

  for (const g of activeGlues) {
    glueIds.push(g.id);
    glueBandIndices.push(0); // empty band (1 constant keyform)
    glueKfBegin.push(glueKfIntensities.length);
    glueKfCount.push(1);
    glueMeshA.push(g.meshIdxA);
    glueMeshB.push(g.meshIdxB);
    glueInfoBegin.push(glueInfoWeights.length);
    glueInfoCount.push(g.infos.length);
    for (const info of g.infos) {
      glueInfoWeights.push(info.weight);
      glueInfoPosIndices.push(info.positionIndex);
    }
    glueKfIntensities.push(g.intensity);
  }

  // =========================================================================
  // 7. Serialize Binary Body + Section Offset Table (SOT)
  // =========================================================================
  const counts: number[] = new Array(targetVersion === '4.2' ? 32 : 23).fill(0);
  counts[0] = parts.length;
  counts[1] = deformers.length;
  counts[2] = warps.length;
  counts[3] = rotations.length;
  counts[4] = artMeshes.length;
  counts[5] = paramDefs.length;
  counts[6] = partKeyformDrawOrders.length;
  counts[7] = warpKfOpacities.length;
  counts[8] = rotKfOpacities.length;
  counts[9] = amKfOpacities.length;
  counts[10] = keyformPositionXys.length; // number of floats (XY * 2)
  counts[11] = finalizedBindings.pbIndexList.length;
  counts[12] = finalizedBindings.bandBegin.length;
  counts[13] = finalizedBindings.pbKeyBegin.length;
  counts[14] = finalizedBindings.keysValues.length;
  counts[15] = flatUvs.length; // number of floats (UV * 2)
  counts[16] = flatPosIndices.length;
  counts[17] = flatMasks.length;
  counts[18] = dogBegin.length;
  counts[19] = dogObjTypes.length;
  counts[20] = activeGlues.length;
  counts[21] = glueInfoWeights.length;
  counts[22] = glueKfIntensities.length;

  if (targetVersion === '4.2') {
    counts[23] = mulR.length; // keyformMultiplyColors
    counts[24] = scrR.length; // keyformScreenColors
    counts[25] = 0; // blendShapeParameterBindings
    counts[26] = 0; // blendShapeKeyformBindings
    counts[27] = 0; // blendShapesWarpDeformers
    counts[28] = 0; // blendShapesArtMeshes
    counts[29] = 0; // blendShapeConstraintIndices
    counts[30] = 0; // blendShapeConstraints
    counts[31] = 0; // blendShapeConstraintValues
  }

  const body = new LittleEndianWriter(131072);
  const sot: number[] = [];

  const writeSection = (align: number, fn: () => void) => {
    if (align > 0) body.padTo(align);
    sot.push(DEFAULT_BODY_OFFSET + body.pos);
    fn();
  };

  // SOT[0]: CountInfoTable (128 bytes)
  writeSection(0, () => {
    body.writeU32Array(counts);
    body.fillZeros(COUNT_INFO_SIZE - counts.length * 4);
  });

  // SOT[1]: CanvasInfo (64 bytes)
  writeSection(0, () => {
    const start = body.pos;
    body.writeF32(ppu);
    body.writeF32(originX);
    body.writeF32(originY);
    body.writeF32(canvasW);
    body.writeF32(canvasH);
    body.writeU8(0); // canvasFlags: reverseYCoordinate = 0
    body.fillZeros(CANVAS_INFO_SIZE - (body.pos - start));
  });

  // Parts (8 SOT entries)
  writeSection(ALIGN, () => body.fillZeros(parts.length * RUNTIME_UNIT_BYTES));
  writeSection(0, () => body.writeStr64Array(parts.map((p) => p.id)));
  writeSection(ALIGN, () => body.writeI32Array(parts.map(() => 0))); // empty band 0
  writeSection(ALIGN, () => body.writeI32Array(parts.map((_, i) => i)));
  writeSection(ALIGN, () => body.writeI32Array(parts.map(() => 1)));
  writeSection(ALIGN, () => body.writeBoolArray(parts.map(() => true)));
  writeSection(ALIGN, () => body.writeBoolArray(parts.map(() => true)));
  writeSection(ALIGN, () => body.writeI32Array(parts.map((p) => p.parentPartIndex)));

  // Deformers (9 SOT entries)
  writeSection(ALIGN, () => body.fillZeros(deformers.length * RUNTIME_UNIT_BYTES));
  writeSection(0, () => body.writeStr64Array(deformers.map((d) => d.id)));
  writeSection(ALIGN, () => body.writeI32Array(deformers.map((d) => d.bandIndex)));
  writeSection(ALIGN, () => body.writeBoolArray(deformers.map(() => true)));
  writeSection(ALIGN, () => body.writeBoolArray(deformers.map(() => true)));
  writeSection(ALIGN, () => body.writeI32Array(deformers.map((d) => d.parentPartIndex)));
  writeSection(ALIGN, () => body.writeI32Array(deformers.map((d) => d.parentDeformerIndex)));
  writeSection(ALIGN, () => body.writeI32Array(deformers.map((d) => d.type)));
  writeSection(ALIGN, () => body.writeI32Array(deformers.map((d) => d.specificIndex)));

  // WarpDeformers (6 SOT entries)
  writeSection(ALIGN, () => body.writeI32Array(warps.map((w) => w.bandIndex)));
  writeSection(ALIGN, () => body.writeI32Array(warpKeyformBegin));
  writeSection(ALIGN, () => body.writeI32Array(warpKeyformCount));
  writeSection(ALIGN, () => body.writeI32Array(warpVertexCounts));
  writeSection(ALIGN, () => body.writeI32Array(warpRows));
  writeSection(ALIGN, () => body.writeI32Array(warpCols));

  // RotationDeformers (4 SOT entries)
  writeSection(ALIGN, () => body.writeI32Array(rotations.map((r) => r.bandIndex)));
  writeSection(ALIGN, () => body.writeI32Array(rotKeyformBegin));
  writeSection(ALIGN, () => body.writeI32Array(rotKeyformCount));
  writeSection(ALIGN, () => body.writeF32Array(rotBaseAngles));

  // ArtMeshes (20 SOT entries — exact order from moc3.hexpat: vertexCounts -> uvBegin -> idxBegin -> idxCount)
  writeSection(ALIGN, () => body.fillZeros(artMeshes.length * RUNTIME_UNIT_BYTES));
  writeSection(ALIGN, () => body.fillZeros(artMeshes.length * RUNTIME_UNIT_BYTES));
  writeSection(ALIGN, () => body.fillZeros(artMeshes.length * RUNTIME_UNIT_BYTES));
  writeSection(ALIGN, () => body.fillZeros(artMeshes.length * RUNTIME_UNIT_BYTES));
  writeSection(0, () => body.writeStr64Array(artMeshes.map((a) => a.id)));
  writeSection(ALIGN, () => body.writeI32Array(artMeshes.map((a) => a.bandIndex)));
  writeSection(ALIGN, () => body.writeI32Array(amKfBegin));
  writeSection(ALIGN, () => body.writeI32Array(amKfCount));
  writeSection(ALIGN, () => body.writeBoolArray(artMeshes.map((a) => a.visible)));
  writeSection(ALIGN, () => body.writeBoolArray(artMeshes.map((a) => a.visible)));
  writeSection(ALIGN, () => body.writeI32Array(artMeshes.map((a) => a.parentPartIndex)));
  writeSection(ALIGN, () => body.writeI32Array(artMeshes.map((a) => a.parentDeformerIndex)));
  writeSection(ALIGN, () => body.writeI32Array(artMeshes.map((a) => a.textureIndex)));
  writeSection(ALIGN, () => body.writeU8Array(artMeshes.map((a) => a.drawableFlags)));
  writeSection(ALIGN, () => body.writeI32Array(amVertCount));
  writeSection(ALIGN, () => body.writeI32Array(amUvBegin));
  writeSection(ALIGN, () => body.writeI32Array(amIdxBegin));
  writeSection(ALIGN, () => body.writeI32Array(amIdxCount));
  writeSection(ALIGN, () => body.writeI32Array(amMaskBegin));
  writeSection(ALIGN, () => body.writeI32Array(amMaskCount));

  // Parameters (9 SOT entries)
  writeSection(ALIGN, () => body.fillZeros(paramDefs.length * RUNTIME_UNIT_BYTES));
  writeSection(0, () => body.writeStr64Array(paramDefs.map((p) => p.id)));
  writeSection(ALIGN, () => body.writeF32Array(paramDefs.map((p) => p.max)));
  writeSection(ALIGN, () => body.writeF32Array(paramDefs.map((p) => p.min)));
  writeSection(ALIGN, () => body.writeF32Array(paramDefs.map((p) => p.defaultValue)));
  writeSection(ALIGN, () => body.writeBoolArray(paramDefs.map(() => false)));
  writeSection(ALIGN, () => body.writeI32Array(paramDefs.map(() => 2)));
  writeSection(ALIGN, () => body.writeI32Array(finalizedBindings.paramBindingBegin));
  writeSection(ALIGN, () => body.writeI32Array(finalizedBindings.paramBindingCount));

  // PartKeyforms (1 SOT entry)
  writeSection(ALIGN, () => body.writeF32Array(partKeyformDrawOrders));

  // WarpDeformerKeyforms (2 SOT entries)
  writeSection(ALIGN, () => body.writeF32Array(warpKfOpacities));
  writeSection(ALIGN, () => body.writeI32Array(warpKfPosBegin));

  // RotationDeformerKeyforms (7 SOT entries)
  writeSection(ALIGN, () => body.writeF32Array(rotKfOpacities));
  writeSection(ALIGN, () => body.writeF32Array(rotKfAngles));
  writeSection(ALIGN, () => body.writeF32Array(rotKfOriginX));
  writeSection(ALIGN, () => body.writeF32Array(rotKfOriginY));
  writeSection(ALIGN, () => body.writeF32Array(rotKfScales));
  writeSection(ALIGN, () => body.writeBoolArray(rotKfReflectX));
  writeSection(ALIGN, () => body.writeBoolArray(rotKfReflectY));

  // ArtMeshKeyforms (3 SOT entries)
  writeSection(ALIGN, () => body.writeF32Array(amKfOpacities));
  writeSection(ALIGN, () => body.writeF32Array(amKfDrawOrders));
  writeSection(ALIGN, () => body.writeI32Array(amKfPosBegin));

  // KeyformPositions (1 SOT entry)
  writeSection(ALIGN, () => body.writeF32Array(keyformPositionXys));

  // ParameterBindingIndices (1 SOT entry)
  writeSection(ALIGN, () => body.writeI32Array(finalizedBindings.pbIndexList));

  // KeyformBindings / Bands (2 SOT entries)
  writeSection(ALIGN, () => body.writeI32Array(finalizedBindings.bandBegin));
  writeSection(ALIGN, () => body.writeI32Array(finalizedBindings.bandCount));

  // ParameterBindings (2 SOT entries)
  writeSection(ALIGN, () => body.writeI32Array(finalizedBindings.pbKeyBegin));
  writeSection(ALIGN, () => body.writeI32Array(finalizedBindings.pbKeyCount));

  // Keys (1 SOT entry)
  writeSection(ALIGN, () => body.writeF32Array(finalizedBindings.keysValues));

  // UVs (1 SOT entry)
  writeSection(ALIGN, () => body.writeF32Array(flatUvs));

  // PositionIndices (1 SOT entry)
  writeSection(ALIGN, () => body.writeI16Array(flatPosIndices));

  // DrawableMasks (1 SOT entry)
  writeSection(ALIGN, () => body.writeI32Array(flatMasks));

  // DrawOrderGroups (5 SOT entries)
  writeSection(ALIGN, () => body.writeI32Array(dogBegin));
  writeSection(ALIGN, () => body.writeI32Array(dogCount));
  writeSection(ALIGN, () => body.writeI32Array(dogTotalCount));
  writeSection(ALIGN, () => body.writeU32Array(dogMaxOrder));
  writeSection(ALIGN, () => body.writeU32Array(dogMinOrder));

  // DrawOrderGroupObjects (3 SOT entries)
  writeSection(ALIGN, () => body.writeI32Array(dogObjTypes));
  writeSection(ALIGN, () => body.writeI32Array(dogObjIndices));
  writeSection(ALIGN, () => body.writeI32Array(dogObjSelfIndices));

  // Glue (9 SOT entries)
  writeSection(ALIGN, () => body.fillZeros(activeGlues.length * RUNTIME_UNIT_BYTES));
  writeSection(0, () => body.writeStr64Array(glueIds));
  writeSection(ALIGN, () => body.writeI32Array(glueBandIndices));
  writeSection(ALIGN, () => body.writeI32Array(glueKfBegin));
  writeSection(ALIGN, () => body.writeI32Array(glueKfCount));
  writeSection(ALIGN, () => body.writeI32Array(glueMeshA));
  writeSection(ALIGN, () => body.writeI32Array(glueMeshB));
  writeSection(ALIGN, () => body.writeI32Array(glueInfoBegin));
  writeSection(ALIGN, () => body.writeI32Array(glueInfoCount));

  // GlueInfo (2 SOT entries)
  writeSection(ALIGN, () => body.writeF32Array(glueInfoWeights));
  writeSection(ALIGN, () => body.writeI16Array(glueInfoPosIndices));

  // GlueKeyforms (1 SOT entry)
  writeSection(ALIGN, () => body.writeF32Array(glueKfIntensities));

  // V3.03+ (also V4.00 & V4.02): WarpDeformer isQuadSource (1 SOT entry)
  writeSection(ALIGN, () => body.writeBoolArray(warpIsQuadSource));

  // V4.02+ sections (Multiply/Screen colors + ParameterExtensions + empty BlendShapes)
  if (targetVersion === '4.2') {
    // ParameterExtensionOffsets (3 SOT entries)
    writeSection(ALIGN, () => body.fillZeros(paramDefs.length * RUNTIME_UNIT_BYTES));
    writeSection(ALIGN, () => body.writeI32Array(finalizedBindings.paramExtKeyBegin));
    writeSection(ALIGN, () => body.writeI32Array(finalizedBindings.paramExtKeyCount));

    // KeyformColorSourcesBeginIndices for WarpDeformers, RotationDeformers, ArtMeshes (3 SOT entries)
    writeSection(ALIGN, () => body.writeI32Array(warpColorBegin));
    writeSection(ALIGN, () => body.writeI32Array(rotColorBegin));
    writeSection(ALIGN, () => body.writeI32Array(amColorBegin));

    // KeyformMultiplyColors R, G, B (3 SOT entries)
    writeSection(ALIGN, () => body.writeF32Array(mulR));
    writeSection(ALIGN, () => body.writeF32Array(mulG));
    writeSection(ALIGN, () => body.writeF32Array(mulB));

    // KeyformScreenColors R, G, B (3 SOT entries)
    writeSection(ALIGN, () => body.writeF32Array(scrR));
    writeSection(ALIGN, () => body.writeF32Array(scrG));
    writeSection(ALIGN, () => body.writeF32Array(scrB));

    // ParameterOffsetsV4_2 (3 SOT entries: types=NORMAL(0), bsBegin=0, bsCount=0)
    writeSection(ALIGN, () => body.writeI32Array(paramDefs.map(() => 0)));
    writeSection(ALIGN, () => body.writeI32Array(paramDefs.map(() => 0)));
    writeSection(ALIGN, () => body.writeI32Array(paramDefs.map(() => 0)));

    // Empty BlendShape sections (20 SOT entries, all pointing to aligned EOF/empty)
    for (let i = 0; i < 20; i++) {
      writeSection(ALIGN, () => {});
    }
  }

  // Final 64-byte alignment
  body.padTo(ALIGN);

  // Assemble Header (64B) + SOT (640B) + RuntimeAddressMap/Pad (to 1984B) + Body
  const out = new LittleEndianWriter(DEFAULT_BODY_OFFSET + body.pos);
  out.writeU8Array(MOC3_MAGIC);
  out.writeU8(mocVersionByte);
  out.writeU8(0); // little-endian
  out.fillZeros(HEADER_SIZE - 6);

  while (sot.length < SOT_COUNT) sot.push(0);
  out.writeU32Array(sot.slice(0, SOT_COUNT));

  // Pad to DEFAULT_BODY_OFFSET (includes 0x480 RuntimeAddressMap zeroed)
  out.fillZeros(DEFAULT_BODY_OFFSET - out.pos);
  out.writeBytes(body.toUint8Array());

  const bytes = out.toUint8Array();
  return {
    bytes,
    stats: {
      version: targetVersion,
      byteLength: bytes.byteLength,
      parts: parts.length,
      deformers: deformers.length,
      warpDeformers: warps.length,
      rotationDeformers: rotations.length,
      artMeshes: artMeshes.length,
      parameters: paramDefs.length,
      glues: activeGlues.length,
      bakedSkinnedMeshes,
    },
  };
}
