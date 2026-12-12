import type { ArtMeshNode, BoneOverrideMap, DeformerNode, DeformerTree, PartColorTint } from '../types/deformerTree';
import type { Live2DPartMeta, ParamValues, RenderOptions, RigManifest } from '../types/live2d';
import { compileAutoDeformerTree } from './autoRigCompiler';
import {
  applyGlueBindings,
  evaluateArtMesh,
  evaluateDeformerStates,
  type EvaluatedArtMeshResult,
  type EvaluatedDeformerTree,
} from './deformerEvaluator';

export interface EffectiveDrawOrderInfo {
  base: number;
  offset: number;
  effective: number;
}

export interface CanvasProjection {
  canvasWidth: number;
  canvasHeight: number;
  /** CSS viewport width in px */
  viewportWidth: number;
  /** CSS viewport height in px */
  viewportHeight: number;
  /** Aspect-fit letterbox X scale in NDC */
  scaleX: number;
  /** Aspect-fit letterbox Y scale in NDC */
  scaleY: number;
  /** Effective WebGL zoom (including explode pullback) */
  zoom: number;
  /** NDC pan X */
  panX: number;
  /** Effective NDC pan Y (including explode shift) */
  panY: number;
}

/**
 * Projects a world-space canvas coordinate `(wx, wy)` into CSS viewport pixels `(sx, sy)`
 * matching the WebGL2 vertex shader pixel-for-pixel.
 */
export function worldToScreen(
  wx: number,
  wy: number,
  proj: CanvasProjection
): [number, number] {
  const normX = (wx / proj.canvasWidth) * 2 - 1;
  const normY = -((wy / proj.canvasHeight) * 2 - 1);
  const ndcX = normX * proj.scaleX * proj.zoom + proj.panX;
  const ndcY = normY * proj.scaleY * proj.zoom + proj.panY;
  const sx = (ndcX * 0.5 + 0.5) * proj.viewportWidth;
  const sy = (0.5 - ndcY * 0.5) * proj.viewportHeight;
  return [sx, sy];
}

/**
 * Converts a CSS viewport pointer position `(sx, sy)` into exact world-space canvas coordinates `(wx, wy)`.
 */
export function screenToWorld(
  sx: number,
  sy: number,
  proj: CanvasProjection
): [number, number] {
  const denomX = proj.scaleX * proj.zoom;
  const denomY = proj.scaleY * proj.zoom;
  if (
    proj.viewportWidth < 1e-6 ||
    proj.viewportHeight < 1e-6 ||
    Math.abs(denomX) < 1e-9 ||
    Math.abs(denomY) < 1e-9
  ) {
    return [0, 0];
  }
  const ndcX = (sx / proj.viewportWidth) * 2 - 1;
  const ndcY = 1 - (sy / proj.viewportHeight) * 2;
  const normX = (ndcX - proj.panX) / denomX;
  const normY = (ndcY - proj.panY) / denomY;
  const wx = (normX + 1) * 0.5 * proj.canvasWidth;
  const wy = (1 - normY) * 0.5 * proj.canvasHeight;
  return [wx, wy];
}

/**
 * Converts a CSS viewport pointer delta `(dsx, dsy)` into exact world-space canvas px delta `(dwx, dwy)`.
 */
export function screenDeltaToWorldDelta(
  dsx: number,
  dsy: number,
  proj: CanvasProjection
): [number, number] {
  const denomX = proj.viewportWidth * proj.scaleX * proj.zoom;
  const denomY = proj.viewportHeight * proj.scaleY * proj.zoom;
  if (Math.abs(denomX) < 1e-9 || Math.abs(denomY) < 1e-9) return [0, 0];
  return [(dsx * proj.canvasWidth) / denomX, (dsy * proj.canvasHeight) / denomY];
}

interface LoadedPart {
  meta: Live2DPartMeta;
  texture: WebGLTexture;
  vertexBuffer: WebGLBuffer;
  uvBuffer: WebGLBuffer;
  indexBuffer: WebGLBuffer;
  wireIndexBuffer: WebGLBuffer;
  indexCount: number;
  wireIndexCount: number;
  cols: number;
  rows: number;
  basePositions: Float32Array;
  deformedPositions: Float32Array;
  uvs: Float32Array;
}

interface RenderDrawItem {
  part: LoadedPart;
  meshNode: ArtMeshNode;
  evalResult: EvaluatedArtMeshResult;
  effectiveDrawOrder: number;
  orderIdx: number;
}

const DEFAULT_MULTIPLY_COLOR: readonly [number, number, number, number] = [1, 1, 1, 1];
const DEFAULT_SCREEN_COLOR: readonly [number, number, number, number] = [0, 0, 0, 1];

function clamp01(v: number): number {
  return v <= 0 ? 0 : v >= 1 ? 1 : v;
}

function composePartColors(
  part: LoadedPart,
  meshNode: ArtMeshNode | undefined,
  options: RenderOptions
): {
  multiplyColor: [number, number, number, number];
  screenColor: [number, number, number, number];
} {
  let mulR = 1;
  let mulG = 1;
  let mulB = 1;
  let scrR = 0;
  let scrG = 0;
  let scrB = 0;

  const applyTint = (
    mc: readonly [number, number, number, number] | undefined,
    sc: readonly [number, number, number, number] | undefined
  ): void => {
    if (mc) {
      const a = clamp01(mc[3]);
      if (a > 0) {
        mulR *= 1 + (clamp01(mc[0]) - 1) * a;
        mulG *= 1 + (clamp01(mc[1]) - 1) * a;
        mulB *= 1 + (clamp01(mc[2]) - 1) * a;
      }
    }
    if (sc) {
      const a = clamp01(sc[3]);
      if (a > 0) {
        const sr = clamp01(sc[0]) * a;
        const sg = clamp01(sc[1]) * a;
        const sb = clamp01(sc[2]) * a;
        scrR = 1 - (1 - scrR) * (1 - sr);
        scrG = 1 - (1 - scrG) * (1 - sg);
        scrB = 1 - (1 - scrB) * (1 - sb);
      }
    }
  };

  const allTint: PartColorTint | undefined = options.groupTints?.all;
  if (allTint) {
    applyTint(allTint.multiplyColor, allTint.screenColor);
  }
  const groupTint: PartColorTint | undefined = options.groupTints?.[part.meta.group];
  if (groupTint) {
    applyTint(groupTint.multiplyColor, groupTint.screenColor);
  }
  if (meshNode && (meshNode.multiplyColor || meshNode.screenColor)) {
    applyTint(meshNode.multiplyColor, meshNode.screenColor);
  }

  return {
    multiplyColor: [clamp01(mulR), clamp01(mulG), clamp01(mulB), 1.0],
    screenColor: [clamp01(scrR), clamp01(scrG), clamp01(scrB), 1.0],
  };
}

const VERT_SRC = `#version 300 es
precision highp float;
layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec2 a_uv;

uniform vec2 u_canvasSize;
uniform vec2 u_viewportSize;
uniform float u_zoom;
uniform vec2 u_pan;
uniform vec2 u_offsetPx;

out vec2 v_uv;

void main() {
  v_uv = a_uv;
  float modelAspect = u_canvasSize.x / u_canvasSize.y;
  float viewAspect = u_viewportSize.x / u_viewportSize.y;

  float scaleX = 1.0;
  float scaleY = 1.0;
  if (viewAspect > modelAspect) {
    scaleX = modelAspect / viewAspect;
  } else {
    scaleY = viewAspect / modelAspect;
  }

  vec2 norm = ((a_pos + u_offsetPx) / u_canvasSize) * 2.0 - 1.0;
  norm.y = -norm.y;

  vec2 fitted = vec2(norm.x * scaleX, norm.y * scaleY) * u_zoom + u_pan;
  gl_Position = vec4(fitted, 0.0, 1.0);
}
`;

const FRAG_SRC = `#version 300 es
precision highp float;
in vec2 v_uv;

uniform sampler2D u_tex;
uniform float u_opacity;
uniform float u_alphaCutoff;
uniform float u_cheekBlush;
uniform float u_sparkleBoost;
uniform vec4 u_multiplyColor;
uniform vec4 u_screenColor;
uniform int u_mode; // 0 = normal, 1 = wireframe, 2 = stencil-mask, 3 = cast-shadow

out vec4 outColor;

void main() {
  if (u_mode == 1) {
    outColor = vec4(0.08, 0.09, 0.12, 0.28);
    return;
  }

  vec4 c = texture(u_tex, v_uv);
  if (u_mode == 2) {
    if (c.a < u_alphaCutoff) discard;
    outColor = vec4(1.0);
    return;
  }

  if (c.a <= 0.002) discard;

  // Dynamic anime bangs forehead cast shadow
  if (u_mode == 3) {
    float sa = c.a * u_opacity;
    vec3 shadowCol = vec3(0.28, 0.24, 0.36);
    outColor = vec4(shadowCol * sa, sa);
    return;
  }

  // Glossy eye highlights & starry specular boost
  if (u_sparkleBoost > 0.001) {
    c.rgb = min(vec3(1.0), c.rgb * (1.0 + u_sparkleBoost * 0.28));
  }

  // Dynamic rosy cheek blush on face_base
  if (u_cheekBlush > 0.001) {
    vec2 leftCheek = vec2(0.24, 0.71);
    vec2 rightCheek = vec2(0.76, 0.71);
    float dL = length((v_uv - leftCheek) * vec2(1.0, 1.55));
    float dR = length((v_uv - rightCheek) * vec2(1.0, 1.55));
    float blush = (smoothstep(0.24, 0.02, dL) + smoothstep(0.24, 0.02, dR)) * u_cheekBlush * 0.34;
    c.rgb = mix(c.rgb, vec3(1.0, 0.46, 0.56), clamp(blush, 0.0, 0.44));
  }

  vec3 mulRgb = mix(vec3(1.0), u_multiplyColor.rgb, clamp(u_multiplyColor.a, 0.0, 1.0));
  vec3 scrRgb = u_screenColor.rgb * clamp(u_screenColor.a, 0.0, 1.0);
  c.rgb = clamp(c.rgb * mulRgb, 0.0, 1.0);
  c.rgb = clamp(1.0 - (1.0 - c.rgb) * (1.0 - scrRgb), 0.0, 1.0);

  float finalA = c.a * u_opacity;
  outColor = vec4(c.rgb * finalA, finalA);
}
`;

function compileShader(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader {
  const sh = gl.createShader(type);
  if (!sh) throw new Error('Failed to create shader');
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(sh);
    gl.deleteShader(sh);
    throw new Error(`Shader compile error: ${log}`);
  }
  return sh;
}

function createProgram(gl: WebGL2RenderingContext): WebGLProgram {
  const vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SRC);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SRC);
  const prog = gl.createProgram();
  if (!prog) throw new Error('Failed to create program');
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    throw new Error(`Program link error: ${gl.getProgramInfoLog(prog)}`);
  }
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  return prog;
}

function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = (e) => reject(new Error(`Failed to load ${url}: ${String(e)}`));
    img.src = url;
  });
}

// Optional outward directions for the interactive Exploded Parts View (generic radial fallback for unknown IDs)
const EXPLODE_VECTORS: Record<string, [number, number]> = {
  tail: [165, 95],
  back_hair: [0, -155],
  arm_R: [-175, 10],
  arm_L: [175, 10],
  arm_R_raised: [-185, -75],
  arm_L_raised: [185, -75],
  arm_R_upper: [-125, -15],
  arm_R_forearm: [-205, 25],
  hand_R: [-275, 65],
  hand_R_open: [-300, 115],
  arm_L_upper: [125, -15],
  arm_L_forearm: [205, 25],
  hand_L: [275, 65],
  hand_L_open: [300, 115],
  body_inner: [0, 35],
  neck_shadow: [0, 35],
  jacket_torso: [0, -25],
  hip_bag_plush: [-185, 110],
  camera_strap: [170, 30],
  kemono_ear_R: [-125, -165],
  kemono_ear_L: [125, -165],
  ear_R: [-120, -45],
  ear_L: [120, -45],
  earring_R: [-165, -20],
  earring_L: [165, -20],
  hairpin_R: [-145, -135],
  hairpin_L: [145, -135],
  headgear_front: [0, -185],
  headgear_back: [0, -195],
  face_base: [0, -45],
  nose: [0, -40],
  hair_side_R: [-150, -90],
  hair_side_L: [150, -90],
  hair_bangs: [0, -135],
  brow_R: [-65, -105],
  brow_L: [65, -105],
};

export class Live2DWebGLRenderer {
  private canvas: HTMLCanvasElement;
  private gl: WebGL2RenderingContext;
  private program: WebGLProgram;
  private parts: LoadedPart[] = [];
  private partMap = new Map<string, LoadedPart>();
  private manifest: RigManifest | null = null;
  private deformerTree: DeformerTree | null = null;
  private artMeshMap = new Map<string, ArtMeshNode>();
  private latestEvalStates: EvaluatedDeformerTree | null = null;
  private latestProjection: CanvasProjection | null = null;
  private effectiveDrawOrders: Record<string, EffectiveDrawOrderInfo> = {};
  private disposed = false;

  private uCanvasSize: WebGLUniformLocation;
  private uViewportSize: WebGLUniformLocation;
  private uZoom: WebGLUniformLocation;
  private uPan: WebGLUniformLocation;
  private uOffsetPx: WebGLUniformLocation;
  private uTex: WebGLUniformLocation;
  private uOpacity: WebGLUniformLocation;
  private uAlphaCutoff: WebGLUniformLocation;
  private uCheekBlush: WebGLUniformLocation;
  private uSparkleBoost: WebGLUniformLocation;
  private uMultiplyColor: WebGLUniformLocation;
  private uScreenColor: WebGLUniformLocation;
  private uMode: WebGLUniformLocation;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', {
      alpha: true,
      antialias: true,
      stencil: true,
      premultipliedAlpha: true,
      preserveDrawingBuffer: true,
    });
    if (!gl) throw new Error('WebGL2 is required');
    this.gl = gl;
    this.program = createProgram(gl);

    this.uCanvasSize = gl.getUniformLocation(this.program, 'u_canvasSize')!;
    this.uViewportSize = gl.getUniformLocation(this.program, 'u_viewportSize')!;
    this.uZoom = gl.getUniformLocation(this.program, 'u_zoom')!;
    this.uPan = gl.getUniformLocation(this.program, 'u_pan')!;
    this.uOffsetPx = gl.getUniformLocation(this.program, 'u_offsetPx')!;
    this.uTex = gl.getUniformLocation(this.program, 'u_tex')!;
    this.uOpacity = gl.getUniformLocation(this.program, 'u_opacity')!;
    this.uAlphaCutoff = gl.getUniformLocation(this.program, 'u_alphaCutoff')!;
    this.uCheekBlush = gl.getUniformLocation(this.program, 'u_cheekBlush')!;
    this.uSparkleBoost = gl.getUniformLocation(this.program, 'u_sparkleBoost')!;
    this.uMultiplyColor = gl.getUniformLocation(this.program, 'u_multiplyColor')!;
    this.uScreenColor = gl.getUniformLocation(this.program, 'u_screenColor')!;
    this.uMode = gl.getUniformLocation(this.program, 'u_mode')!;
  }

  public async loadManifest(manifest: RigManifest): Promise<void> {
    this.manifest = manifest;
    const gl = this.gl;
    for (const p of this.parts) {
      gl.deleteTexture(p.texture);
      gl.deleteBuffer(p.vertexBuffer);
      gl.deleteBuffer(p.uvBuffer);
      gl.deleteBuffer(p.indexBuffer);
      gl.deleteBuffer(p.wireIndexBuffer);
    }
    this.parts = [];
    this.partMap.clear();
    this.latestEvalStates = null;
    this.effectiveDrawOrders = {};

    const resolvedTree = manifest.deformerTree ?? compileAutoDeformerTree(manifest);
    this.setDeformerTree(resolvedTree);

    const sorted = [...manifest.parts].sort((a, b) => a.zIndex - b.zIndex);
    const images = await Promise.all(sorted.map((p) => loadImage(p.src)));
    if (this.disposed) return;

    for (let idx = 0; idx < sorted.length; idx++) {
      const meta = sorted[idx];
      const img = images[idx];

      const tex = gl.createTexture()!;
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);

      const cols = Math.max(2, meta.meshCols);
      const rows = Math.max(2, meta.meshRows);
      const vertCount = (cols + 1) * (rows + 1);
      const basePositions = new Float32Array(vertCount * 2);
      const deformedPositions = new Float32Array(vertCount * 2);
      const uvs = new Float32Array(vertCount * 2);

      let ptr = 0;
      for (let r = 0; r <= rows; r++) {
        const v = r / rows;
        const y = meta.bounds.y + v * meta.bounds.h;
        for (let c = 0; c <= cols; c++) {
          const u = c / cols;
          const x = meta.bounds.x + u * meta.bounds.w;
          basePositions[ptr] = x;
          basePositions[ptr + 1] = y;
          deformedPositions[ptr] = x;
          deformedPositions[ptr + 1] = y;
          uvs[ptr] = u;
          uvs[ptr + 1] = v;
          ptr += 2;
        }
      }

      const indices: number[] = [];
      const wireIndices: number[] = [];
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const tl = r * (cols + 1) + c;
          const tr = tl + 1;
          const bl = tl + (cols + 1);
          const br = bl + 1;
          indices.push(tl, bl, tr, tr, bl, br);
          wireIndices.push(tl, tr, tr, br, br, bl, bl, tl, tl, br);
        }
      }

      const vertexBuffer = gl.createBuffer()!;
      gl.bindBuffer(gl.ARRAY_BUFFER, vertexBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, deformedPositions, gl.DYNAMIC_DRAW);

      const uvBuffer = gl.createBuffer()!;
      gl.bindBuffer(gl.ARRAY_BUFFER, uvBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, uvs, gl.STATIC_DRAW);

      const indexBuffer = gl.createBuffer()!;
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indexBuffer);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(indices), gl.STATIC_DRAW);

      const wireIndexBuffer = gl.createBuffer()!;
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, wireIndexBuffer);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(wireIndices), gl.STATIC_DRAW);

      const loaded: LoadedPart = {
        meta: { ...meta },
        texture: tex,
        vertexBuffer,
        uvBuffer,
        indexBuffer,
        wireIndexBuffer,
        indexCount: indices.length,
        wireIndexCount: wireIndices.length,
        cols,
        rows,
        basePositions,
        deformedPositions,
        uvs,
      };
      this.parts.push(loaded);
      this.partMap.set(meta.id, loaded);
    }
  }

  /**
   * Incrementally loads or replaces a single part (e.g. an AI-generated hand-swap overlay)
   * without tearing down existing GPU textures or flashing the stage blank.
   */
  public async upsertPart(
    meta: Live2DPartMeta,
    artMesh?: ArtMeshNode,
    deformer?: DeformerNode
  ): Promise<void> {
    if (this.disposed) return;
    const gl = this.gl;
    const img = await loadImage(meta.src);
    if (this.disposed) return;

    // Clean up previous GL resources if replacing an existing part with the same id
    const existingIdx = this.parts.findIndex((p) => p.meta.id === meta.id);
    if (existingIdx >= 0) {
      const old = this.parts[existingIdx];
      gl.deleteTexture(old.texture);
      gl.deleteBuffer(old.vertexBuffer);
      gl.deleteBuffer(old.uvBuffer);
      gl.deleteBuffer(old.indexBuffer);
      gl.deleteBuffer(old.wireIndexBuffer);
      this.parts.splice(existingIdx, 1);
      this.partMap.delete(meta.id);
    }

    const tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);

    const cols = Math.max(2, meta.meshCols);
    const rows = Math.max(2, meta.meshRows);
    const vertCount = (cols + 1) * (rows + 1);
    const basePositions = new Float32Array(vertCount * 2);
    const deformedPositions = new Float32Array(vertCount * 2);
    const uvs = new Float32Array(vertCount * 2);

    let ptr = 0;
    for (let r = 0; r <= rows; r++) {
      const v = r / rows;
      const y = meta.bounds.y + v * meta.bounds.h;
      for (let c = 0; c <= cols; c++) {
        const u = c / cols;
        const x = meta.bounds.x + u * meta.bounds.w;
        basePositions[ptr] = x;
        basePositions[ptr + 1] = y;
        deformedPositions[ptr] = x;
        deformedPositions[ptr + 1] = y;
        uvs[ptr] = u;
        uvs[ptr + 1] = v;
        ptr += 2;
      }
    }

    const indices: number[] = [];
    const wireIndices: number[] = [];
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const tl = r * (cols + 1) + c;
        const tr = tl + 1;
        const bl = tl + (cols + 1);
        const br = bl + 1;
        indices.push(tl, bl, tr, tr, bl, br);
        wireIndices.push(tl, tr, tr, br, br, bl, bl, tl, tl, br);
      }
    }

    const vertexBuffer = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, vertexBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, deformedPositions, gl.DYNAMIC_DRAW);

    const uvBuffer = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, uvBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, uvs, gl.STATIC_DRAW);

    const indexBuffer = gl.createBuffer()!;
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indexBuffer);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(indices), gl.STATIC_DRAW);

    const wireIndexBuffer = gl.createBuffer()!;
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, wireIndexBuffer);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(wireIndices), gl.STATIC_DRAW);

    const loaded: LoadedPart = {
      meta: { ...meta },
      texture: tex,
      vertexBuffer,
      uvBuffer,
      indexBuffer,
      wireIndexBuffer,
      indexCount: indices.length,
      wireIndexCount: wireIndices.length,
      cols,
      rows,
      basePositions,
      deformedPositions,
      uvs,
    };
    this.parts.push(loaded);
    this.parts.sort((a, b) => a.meta.zIndex - b.meta.zIndex);
    this.partMap.set(meta.id, loaded);

    if (this.manifest) {
      this.manifest = {
        ...this.manifest,
        parts: [...this.manifest.parts.filter((p) => p.id !== meta.id), { ...meta }],
      };
    }
    if (this.deformerTree && (artMesh || deformer)) {
      const nextDeformers = deformer
        ? [...this.deformerTree.deformers.filter((d) => d.id !== deformer.id), deformer]
        : this.deformerTree.deformers;
      const nextMeshes = artMesh
        ? [...this.deformerTree.artMeshes.filter((m) => m.partId !== meta.id), artMesh]
        : this.deformerTree.artMeshes;
      this.setDeformerTree({
        ...this.deformerTree,
        deformers: nextDeformers,
        artMeshes: nextMeshes,
      });
    }
  }

  /**
   * Incrementally removes a single part from the live WebGL renderer without reloading the model.
   */
  public removePart(partId: string, deformerId?: string): void {
    const idx = this.parts.findIndex((p) => p.meta.id === partId);
    if (idx >= 0) {
      const gl = this.gl;
      const old = this.parts[idx];
      gl.deleteTexture(old.texture);
      gl.deleteBuffer(old.vertexBuffer);
      gl.deleteBuffer(old.uvBuffer);
      gl.deleteBuffer(old.indexBuffer);
      gl.deleteBuffer(old.wireIndexBuffer);
      this.parts.splice(idx, 1);
      this.partMap.delete(partId);
    }
    if (this.manifest) {
      this.manifest = {
        ...this.manifest,
        parts: this.manifest.parts.filter((p) => p.id !== partId),
      };
    }
    if (this.deformerTree) {
      const dropDefId = deformerId || `D_swap_${partId}`;
      this.setDeformerTree({
        ...this.deformerTree,
        deformers: this.deformerTree.deformers.filter((d) => d.id !== dropDefId),
        artMeshes: this.deformerTree.artMeshes.filter((m) => m.partId !== partId),
      });
    }
  }

  /**
   * Swaps the active DeformerTree in place for live Keyform editing without reloading GPU textures.
   */
  public setDeformerTree(tree: DeformerTree): void {
    // Normalize any legacy/malformed rotation deformer missing `origin` (fallback to `pivot` or [0, 0])
    const normalizedDeformers = tree.deformers.map((d) => {
      if (d.type === 'rotation' && !Array.isArray(d.origin)) {
        const legacyPivot = (d as unknown as { pivot?: [number, number] }).pivot;
        return {
          ...d,
          origin: Array.isArray(legacyPivot) ? legacyPivot : ([0, 0] as [number, number]),
        };
      }
      return d;
    });
    this.deformerTree = { ...tree, deformers: normalizedDeformers };
    this.artMeshMap.clear();
    for (let i = 0; i < tree.artMeshes.length; i++) {
      const m = tree.artMeshes[i];
      this.artMeshMap.set(m.partId, m);
    }
  }

  public getDeformerTree(): DeformerTree | null {
    return this.deformerTree;
  }

  public getLatestEvalStates(): EvaluatedDeformerTree | null {
    return this.latestEvalStates;
  }

  public getCanvasProjection(): CanvasProjection | null {
    return this.latestProjection;
  }

  public getEffectiveDrawOrders(): Record<string, EffectiveDrawOrderInfo> {
    return this.effectiveDrawOrders;
  }

  public getPartLiveVertices(
    partId: string
  ): { positions: Float32Array; basePositions: Float32Array; cols: number; rows: number } | null {
    const part = this.partMap.get(partId);
    if (!part) return null;
    return {
      positions: part.deformedPositions,
      basePositions: part.basePositions,
      cols: part.cols,
      rows: part.rows,
    };
  }

  public updatePartState(partStates: Record<string, { visible: boolean; opacity: number }>): void {
    for (const p of this.parts) {
      const st = partStates[p.meta.id];
      if (st) {
        p.meta.visible = st.visible;
        p.meta.opacity = st.opacity;
      }
    }
  }

  private getExplodeOffset(
    part: LoadedPart,
    manifest: RigManifest,
    explode: number
  ): [number, number] {
    if (explode <= 0.001) return [0, 0];
    const smooth = explode * explode * (3 - 2 * explode);
    const id = part.meta.id;
    const preset = EXPLODE_VECTORS[id];
    if (preset) {
      return [preset[0] * smooth, preset[1] * smooth];
    }
    if (id.startsWith('eye_R_')) return [-55 * smooth, -55 * smooth];
    if (id.startsWith('eye_L_')) return [55 * smooth, -55 * smooth];
    if (id.startsWith('mouth_')) return [0, -18 * smooth];

    // Generic outward radial explode fallback for arbitrary external rigs
    const cx = part.meta.bounds.x + part.meta.bounds.w * 0.5;
    const cy = part.meta.bounds.y + part.meta.bounds.h * 0.5;
    const dx = cx - manifest.canvasWidth * 0.5;
    const dy = cy - manifest.canvasHeight * 0.48;
    const len = Math.hypot(dx, dy);
    if (len < 1e-3) return [0, -40 * smooth];
    return [(dx / len) * 110 * smooth, (dy / len) * 110 * smooth];
  }

  private drawPartMesh(
    part: LoadedPart,
    opacity: number,
    cheekBlush: number,
    sparkleBoost: number,
    mode: 0 | 1 | 2 | 3,
    offsetX = 0,
    offsetY = 0,
    multiplyColor: readonly [number, number, number, number] = DEFAULT_MULTIPLY_COLOR,
    screenColor: readonly [number, number, number, number] = DEFAULT_SCREEN_COLOR
  ): void {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, part.vertexBuffer);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, part.deformedPositions);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, part.uvBuffer);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 0, 0);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, part.texture);
    gl.uniform1i(this.uTex, 0);
    gl.uniform2f(this.uOffsetPx, offsetX, offsetY);
    gl.uniform1f(this.uOpacity, opacity);
    gl.uniform1f(this.uAlphaCutoff, 0.3);
    gl.uniform1f(this.uCheekBlush, cheekBlush);
    gl.uniform1f(this.uSparkleBoost, sparkleBoost);
    gl.uniform4f(
      this.uMultiplyColor,
      multiplyColor[0],
      multiplyColor[1],
      multiplyColor[2],
      multiplyColor[3]
    );
    gl.uniform4f(
      this.uScreenColor,
      screenColor[0],
      screenColor[1],
      screenColor[2],
      screenColor[3]
    );
    gl.uniform1i(this.uMode, mode);

    if (mode === 1) {
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, part.wireIndexBuffer);
      gl.drawElements(gl.LINES, part.wireIndexCount, gl.UNSIGNED_SHORT, 0);
    } else {
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, part.indexBuffer);
      gl.drawElements(gl.TRIANGLES, part.indexCount, gl.UNSIGNED_SHORT, 0);
    }
  }

  public render(
    params: ParamValues,
    options: RenderOptions,
    _timeSec = 0,
    boneOverrides?: BoneOverrideMap,
    drawOrderOverrides?: Record<string, number>,
    partOpacityOverrides?: Record<string, number>
  ): void {
    const gl = this.gl;
    const manifest = this.manifest;
    const tree = this.deformerTree;
    if (!manifest || !tree || this.parts.length === 0) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const clientW = Math.max(1, this.canvas.clientWidth);
    const clientH = Math.max(1, this.canvas.clientHeight);
    const displayW = Math.max(1, Math.floor(clientW * dpr));
    const displayH = Math.max(1, Math.floor(clientH * dpr));
    if (this.canvas.width !== displayW || this.canvas.height !== displayH) {
      this.canvas.width = displayW;
      this.canvas.height = displayH;
    }

    gl.viewport(0, 0, displayW, displayH);
    gl.clearStencil(0);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);

    const expZoom = options.zoom * (1 - options.explode * 0.22);
    const expPanY = options.panY - options.explode * 0.055;
    const modelAspect = manifest.canvasWidth / Math.max(1, manifest.canvasHeight);
    const viewAspect = displayW / Math.max(1, displayH);
    const scaleX = viewAspect > modelAspect ? modelAspect / viewAspect : 1.0;
    const scaleY = viewAspect > modelAspect ? 1.0 : viewAspect / modelAspect;

    this.latestProjection = {
      canvasWidth: manifest.canvasWidth,
      canvasHeight: manifest.canvasHeight,
      viewportWidth: clientW,
      viewportHeight: clientH,
      scaleX,
      scaleY,
      zoom: expZoom,
      panX: options.panX,
      panY: expPanY,
    };

    gl.useProgram(this.program);
    gl.uniform2f(this.uCanvasSize, manifest.canvasWidth, manifest.canvasHeight);
    gl.uniform2f(this.uViewportSize, displayW, displayH);
    gl.uniform1f(this.uZoom, expZoom);
    gl.uniform2f(this.uPan, options.panX, expPanY);

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    // 1. Evaluate all deformers in the tree ONCE per frame
    const evalTree = evaluateDeformerStates(tree, params, boneOverrides);
    this.latestEvalStates = evalTree;

    // 2. Evaluate EVERY ArtMesh BEFORE drawing (ensures all clipBy masks are ready)
    const canvasSize: readonly [number, number] = [manifest.canvasWidth, manifest.canvasHeight];
    const evalMap = new Map<string, EvaluatedArtMeshResult>();
    const drawItems: RenderDrawItem[] = new Array(this.parts.length);
    const effectiveDrawOrders: Record<string, EffectiveDrawOrderInfo> = {};

    for (let i = 0; i < this.parts.length; i++) {
      const part = this.parts[i];
      let meshNode = this.artMeshMap.get(part.meta.id);
      if (!meshNode) {
        meshNode = {
          partId: part.meta.id,
          parentDeformerId: null,
          baseDrawOrder: part.meta.zIndex,
          bindings: [],
        };
        this.artMeshMap.set(part.meta.id, meshNode);
      }

      const explodeOffset = this.getExplodeOffset(part, manifest, options.explode);
      const evalResult = evaluateArtMesh(
        meshNode,
        part.meta,
        part.basePositions,
        part.uvs,
        part.deformedPositions,
        evalTree.states,
        evalTree.nodeMap,
        params,
        explodeOffset,
        canvasSize
      );
      evalMap.set(part.meta.id, evalResult);

      const overrideOffsetRaw = drawOrderOverrides?.[part.meta.id];
      const overrideOffset =
        overrideOffsetRaw !== undefined && Number.isFinite(overrideOffsetRaw)
          ? overrideOffsetRaw
          : 0;
      const effectiveDrawOrder = evalResult.drawOrder + overrideOffset;
      effectiveDrawOrders[part.meta.id] = {
        base: meshNode.baseDrawOrder,
        offset: effectiveDrawOrder - meshNode.baseDrawOrder,
        effective: effectiveDrawOrder,
      };
      drawItems[i] = { part, meshNode, evalResult, effectiveDrawOrder, orderIdx: i };
    }
    this.effectiveDrawOrders = effectiveDrawOrders;

    // 2B. Apply Cubism-style Glue seam bindings in world space BEFORE uploading buffers to WebGL
    if (
      tree.glues &&
      tree.glues.length > 0 &&
      options.enableGlue !== false &&
      options.explode <= 0.001
    ) {
      const worldMap = new Map<string, Float32Array>();
      for (let i = 0; i < this.parts.length; i++) {
        const p = this.parts[i];
        worldMap.set(p.meta.id, p.deformedPositions);
      }
      applyGlueBindings(worldMap, tree.glues, true);
    }

    // 3. Dynamically sort parts by evaluated effectiveDrawOrder (stable tie-break by baseDrawOrder)
    drawItems.sort((a, b) => {
      const d = a.effectiveDrawOrder - b.effectiveDrawOrder;
      if (d !== 0) return d;
      const bd = a.meshNode.baseDrawOrder - b.meshNode.baseDrawOrder;
      if (bd !== 0) return bd;
      return a.orderIdx - b.orderIdx;
    });

    const axNorm = (params.ParamAngleX || 0) / 30;
    const bangsPart = this.partMap.get('hair_bangs');
    const bangsEval = bangsPart ? evalMap.get(bangsPart.meta.id) : undefined;
    const allowOverlays = options.explode < 0.08;

    // 4. Draw parts in dynamic drawOrder with Stencil clipping
    for (let i = 0; i < drawItems.length; i++) {
      const { part, meshNode, evalResult } = drawItems[i];
      const motionOp = partOpacityOverrides?.[part.meta.id];
      const effectiveOpacity =
        motionOp !== undefined ? evalResult.opacity * motionOp : evalResult.opacity;
      if (motionOp === undefined && !part.meta.visible) continue;
      if (effectiveOpacity <= 0.004) continue;

      const { multiplyColor, screenColor } = composePartColors(part, meshNode, options);

      if (part.meta.clipBy) {
        const maskPart = this.partMap.get(part.meta.clipBy);
        const maskEval = maskPart ? evalMap.get(maskPart.meta.id) : undefined;
        if (maskPart && maskPart.meta.visible && maskEval && maskEval.opacity > 0.01) {
          gl.enable(gl.STENCIL_TEST);
          gl.clear(gl.STENCIL_BUFFER_BIT);
          gl.colorMask(false, false, false, false);
          gl.stencilFunc(gl.ALWAYS, 1, 0xff);
          gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
          this.drawPartMesh(maskPart, 1, 0, 0, 2);

          gl.colorMask(true, true, true, true);
          gl.stencilFunc(gl.EQUAL, 1, 0xff);
          gl.stencilOp(gl.KEEP, gl.KEEP, gl.KEEP);
          this.drawPartMesh(
            part,
            effectiveOpacity,
            evalResult.cheekBlush,
            evalResult.sparkleBoost,
            0,
            0,
            0,
            multiplyColor,
            screenColor
          );
          gl.disable(gl.STENCIL_TEST);
        }
      } else {
        this.drawPartMesh(
          part,
          effectiveOpacity,
          evalResult.cheekBlush,
          evalResult.sparkleBoost,
          0,
          0,
          0,
          multiplyColor,
          screenColor
        );
      }

      // Optional Anime Composite Pass 1: Dynamic Forehead Cast Shadow from Bangs
      if (
        allowOverlays &&
        part.meta.id === 'face_base' &&
        bangsPart &&
        bangsPart.meta.visible &&
        bangsEval &&
        bangsEval.opacity > 0.01
      ) {
        gl.enable(gl.STENCIL_TEST);
        gl.clear(gl.STENCIL_BUFFER_BIT);
        gl.colorMask(false, false, false, false);
        gl.stencilFunc(gl.ALWAYS, 1, 0xff);
        gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
        this.drawPartMesh(part, 1, 0, 0, 2);

        gl.colorMask(true, true, true, true);
        gl.stencilFunc(gl.EQUAL, 1, 0xff);
        gl.stencilOp(gl.KEEP, gl.KEEP, gl.KEEP);
        this.drawPartMesh(bangsPart, 0.16 * bangsEval.opacity, 0, 0, 3, -axNorm * 4.5, 9);
        gl.disable(gl.STENCIL_TEST);
      }

      // Optional Anime Composite Pass 2: Translucent Brows & Upper Lashes over Bangs
      if (allowOverlays && part.meta.id === 'hair_bangs') {
        gl.enable(gl.STENCIL_TEST);
        gl.clear(gl.STENCIL_BUFFER_BIT);
        gl.colorMask(false, false, false, false);
        gl.stencilFunc(gl.ALWAYS, 1, 0xff);
        gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
        this.drawPartMesh(part, 1, 0, 0, 2);

        gl.colorMask(true, true, true, true);
        gl.stencilFunc(gl.EQUAL, 1, 0xff);
        gl.stencilOp(gl.KEEP, gl.KEEP, gl.KEEP);

        for (const tid of ['eye_R_lashes_upper', 'eye_L_lashes_upper', 'eye_R_closed', 'eye_L_closed']) {
          const tp = this.partMap.get(tid);
          const tst = tp ? evalMap.get(tid) : undefined;
          if (tp && tp.meta.visible && tst && tst.opacity > 0.02) {
            const tColors = composePartColors(tp, this.artMeshMap.get(tid), options);
            this.drawPartMesh(
              tp,
              tst.opacity * 0.24,
              0,
              0,
              0,
              0,
              0,
              tColors.multiplyColor,
              tColors.screenColor
            );
          }
        }
        for (const bid of ['brow_R', 'brow_L']) {
          const bp = this.partMap.get(bid);
          const bst = bp ? evalMap.get(bid) : undefined;
          if (bp && bp.meta.visible && bst && bst.opacity > 0.02) {
            const bColors = composePartColors(bp, this.artMeshMap.get(bid), options);
            this.drawPartMesh(
              bp,
              bst.opacity * 0.66,
              0,
              0,
              0,
              0,
              0,
              bColors.multiplyColor,
              bColors.screenColor
            );
          }
        }
        gl.disable(gl.STENCIL_TEST);
      }
    }

    if (options.showMeshWireframe) {
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      for (let i = 0; i < drawItems.length; i++) {
        const { part, evalResult } = drawItems[i];
        if (!part.meta.visible) continue;
        if (evalResult.opacity <= 0.05) continue;
        this.drawPartMesh(part, 0.45, 0, 0, 1);
      }
    }
  }

  public captureSnapshot(): string {
    return this.canvas.toDataURL('image/png');
  }

  public dispose(): void {
    this.disposed = true;
    const gl = this.gl;
    for (const p of this.parts) {
      gl.deleteTexture(p.texture);
      gl.deleteBuffer(p.vertexBuffer);
      gl.deleteBuffer(p.uvBuffer);
      gl.deleteBuffer(p.indexBuffer);
      gl.deleteBuffer(p.wireIndexBuffer);
    }
    gl.deleteProgram(this.program);
  }
}
