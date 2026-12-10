import type { ArmJointRig, Live2DPartMeta, ParamValues, RenderOptions, RigManifest } from '../types/live2d';
import { evalBezierPath1D, evalCubicWarpDelta } from './bezierWarp';

interface LoadedPart {
  meta: Live2DPartMeta;
  texture: WebGLTexture;
  vertexBuffer: WebGLBuffer;
  uvBuffer: WebGLBuffer;
  indexBuffer: WebGLBuffer;
  wireIndexBuffer: WebGLBuffer;
  indexCount: number;
  wireIndexCount: number;
  basePositions: Float32Array;
  deformedPositions: Float32Array;
  uvs: Float32Array;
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

function rotate2D(x: number, y: number, px: number, py: number, rad: number): [number, number] {
  const dx = x - px;
  const dy = y - py;
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  return [px + dx * c - dy * s, py + dx * s + dy * c];
}

// Anatomical outward directions for the interactive Exploded Parts View!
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
  private uMode: WebGLUniformLocation;

  private warpDx = new Float32Array(16);
  private warpDy = new Float32Array(16);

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
        basePositions,
        deformedPositions,
        uvs,
      };
      this.parts.push(loaded);
      this.partMap.set(meta.id, loaded);
    }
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

  private getExplodeOffset(id: string, explode: number): [number, number] {
    if (explode <= 0.001) return [0, 0];
    const smooth = explode * explode * (3 - 2 * explode);
    if (EXPLODE_VECTORS[id]) {
      return [EXPLODE_VECTORS[id][0] * smooth, EXPLODE_VECTORS[id][1] * smooth];
    }
    if (id.startsWith('eye_R_')) return [-55 * smooth, -55 * smooth];
    if (id.startsWith('eye_L_')) return [55 * smooth, -55 * smooth];
    if (id.startsWith('mouth_')) return [0, -18 * smooth];
    return [0, 0];
  }

  private deformPart(
    part: LoadedPart,
    p: ParamValues,
    manifest: RigManifest,
    timeSec: number,
    explode: number
  ): { opacity: number; cheekBlush: number; sparkleBoost: number } {
    const W = manifest.canvasWidth;
    const H = manifest.canvasHeight;
    const id = part.meta.id;

    const ax = p.ParamAngleX / 30;
    const ay = p.ParamAngleY / 30;
    const azRad = (p.ParamAngleZ * Math.PI) / 180;
    const bx = p.ParamBodyAngleX / 15;
    const by = p.ParamBodyAngleY / 10;
    const bzRad = (p.ParamBodyAngleZ * Math.PI) / 180;
    const breath = p.ParamBreath;
    const bodyOffsetY = Math.max(-1, Math.min(1, p.ParamBodyOffsetY || 0));

    const bodyPivotX = W * 0.5;
    const bodyPivotY = H * 0.88;
    const neckBase0X = manifest.neckPivot[0] * W;
    const neckBase0Y = manifest.neckPivot[1] * H;
    const headBase0X = manifest.headPivot[0] * W;
    const headBase0Y = manifest.headPivot[1] * H;

    const calcUpperW = (canvasY: number): number =>
      Math.max(0, Math.min(1.05, (bodyPivotY - canvasY) / (bodyPivotY - headBase0Y)));

    const evalBodyPoint = (
      xIn: number,
      yIn: number,
      depthParallax = 1.0,
      applyBreathLift = true
    ): [number, number] => {
      const uw = calcUpperW(yIn);
      let nx = xIn + bx * 16 * uw * depthParallax;
      let ny = yIn - by * 8.5 * uw * depthParallax - (applyBreathLift ? breath * 7.2 * uw : 0);
      const relX = nx - bodyPivotX;
      nx = bodyPivotX + relX * (1 - Math.abs(bx) * 0.05 * uw);
      const stretchY = 1 + bodyOffsetY * 0.024;
      const squashX = 1 - bodyOffsetY * 0.015;
      nx = bodyPivotX + (nx - bodyPivotX) * squashX;
      ny = bodyPivotY + (ny - bodyPivotY) * stretchY;
      const rollTheta = bzRad * 0.52 * Math.min(1, 0.32 + 0.68 * uw);
      const [rx, ry] = rotate2D(nx, ny, bodyPivotX, bodyPivotY, rollTheta);
      return [rx, ry - bodyOffsetY * 38];
    };

    const [liveNeckBaseX, liveNeckBaseY] = evalBodyPoint(neckBase0X, neckBase0Y, 1.0, true);
    const neckBaseUW = calcUpperW(neckBase0Y);
    const liveBodyRollAtNeck = bzRad * 0.52 * Math.min(1, 0.32 + 0.68 * neckBaseUW);

    // Unified Body -> Neck -> Head FK
    const neckRoll = azRad * 0.32;
    const neckFollowX = ax * 6.5;
    const neckLenScale = 1 + ay * 0.14;
    const neckVecX = headBase0X - neckBase0X + neckFollowX;
    const neckVecY = (headBase0Y - neckBase0Y) * neckLenScale;
    const [liveHeadPivotX, liveHeadPivotY] = rotate2D(
      liveNeckBaseX + neckVecX,
      liveNeckBaseY + neckVecY,
      liveNeckBaseX,
      liveNeckBaseY,
      liveBodyRollAtNeck + neckRoll
    );
    const totalHeadRoll = liveBodyRollAtNeck + azRad * 0.78;

    const base = part.basePositions;
    const dst = part.deformedPositions;
    const uvs = part.uvs;
    const b = part.meta.bounds;

    let opacity = part.meta.opacity;
    let cheekBlush = 0;
    let sparkleBoost = 0;

    const openL = Math.max(0, Math.min(1.25, p.ParamEyeLOpen));
    const openR = Math.max(0, Math.min(1.25, p.ParamEyeROpen));
    const smileL = Math.max(0, Math.min(1, p.ParamEyeLSmile));
    const smileR = Math.max(0, Math.min(1, p.ParamEyeRSmile));
    const starry = Math.max(0, Math.min(1, p.ParamEyeStarry));
    const mouthOpen = Math.max(0, Math.min(1, p.ParamMouthOpenY));
    const mouthForm = Math.max(-1, Math.min(1, p.ParamMouthForm));
    const mouthFunnel = Math.max(0, Math.min(1, p.ParamMouthFunnel));
    const mouthPucker = Math.max(0, Math.min(1, p.ParamMouthPucker));
    const mouthX = Math.max(-1, Math.min(1, p.ParamMouthX));
    const cheekPuff = Math.max(0, Math.min(1, p.ParamCheekPuff));

    const smoothstep = (e0: number, e1: number, x: number): number => {
      const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
      return t * t * (3 - 2 * t);
    };

    // Physical Live2D eyelid closure:
    // 1. Sclera & iris NEVER turn ghost-transparent while open — sclera physically squashes to 0px via Stencil!
    // 2. Lower lash fades cleanly before the final slit (0.10..0.24) so no double-line appears beneath closed eyes.
    // 3. Upper lash compresses vertically onto closeY and hands off cleanly to eye_closed in [0.04, 0.12].
    const closedVisL = 1 - smoothstep(0.04, 0.11, openL);
    const closedVisR = 1 - smoothstep(0.04, 0.11, openR);
    const upperLashVisL = smoothstep(0.05, 0.12, openL);
    const upperLashVisR = smoothstep(0.05, 0.12, openR);
    const lowerLashVisL = smoothstep(0.10, 0.24, openL);
    const lowerLashVisR = smoothstep(0.10, 0.24, openR);
    const eyeballVisL = smoothstep(0.02, 0.08, openL);
    const eyeballVisR = smoothstep(0.02, 0.08, openR);

    if (id === 'eye_L_closed') opacity *= closedVisL;
    if (id === 'eye_R_closed') opacity *= closedVisR;
    if (
      id === 'eye_L_sclera' || id === 'eye_L_iris' ||
      id === 'eye_L_highlight_main' || id === 'eye_L_highlight_sub'
    ) {
      opacity *= eyeballVisL;
    }
    if (
      id === 'eye_R_sclera' || id === 'eye_R_iris' ||
      id === 'eye_R_highlight_main' || id === 'eye_R_highlight_sub'
    ) {
      opacity *= eyeballVisR;
    }
    if (id === 'eye_L_lashes_upper') opacity *= upperLashVisL;
    if (id === 'eye_R_lashes_upper') opacity *= upperLashVisR;
    if (id === 'eye_L_lashes_lower') opacity *= lowerLashVisL;
    if (id === 'eye_R_lashes_lower') opacity *= lowerLashVisR;
    if (id === 'eye_L_starry') opacity *= starry * eyeballVisL;
    if (id === 'eye_R_starry') opacity *= starry * eyeballVisR;

    // Physical Live2D Mouth Articulation:
    // 1. Tight crisp slit-to-open swap only in [0.02, 0.09] to eliminate double-mouth ghosting.
    // 2. Clean pout crossfade after mouth_cavity has already narrowed via mouthScaleX.
    const closedMouthMeta = this.partMap.get('mouth_closed')?.meta;
    const cavityMouthMeta = this.partMap.get('mouth_cavity')?.meta;
    const mouthLineY = closedMouthMeta
      ? closedMouthMeta.bounds.y + closedMouthMeta.bounds.h * 0.52
      : manifest.mouthCenter[1] * H;
    const mouthCenterX = closedMouthMeta
      ? closedMouthMeta.bounds.x + closedMouthMeta.bounds.w * 0.5
      : manifest.mouthCenter[0] * W;

    const openVis = smoothstep(0.02, 0.09, mouthOpen);
    const closedVis = 1 - smoothstep(0.02, 0.08, mouthOpen);
    const poutDrive = Math.max(
      0,
      Math.min(1, Math.max((mouthPucker - 0.35) / 0.55, (mouthFunnel - 0.48) / 0.45))
    );
    const poutBlend = smoothstep(0.45, 0.72, poutDrive);

    if (id === 'mouth_closed') opacity *= closedVis;
    if (id === 'mouth_pout') opacity *= openVis * poutBlend;
    if (id === 'mouth_cavity' || id === 'mouth_lip_open' || id === 'mouth_tongue' || id === 'mouth_teeth') {
      opacity *= openVis * (1 - poutBlend);
    }
    if (id === 'mouth_teeth') {
      opacity *=
        smoothstep(0.14, 0.32, mouthOpen) *
        Math.max(0, 1 - mouthPucker * 0.85 - mouthFunnel * 0.55);
    }

    if (id === 'face_base') cheekBlush = Math.max(0, p.ParamCheek);
    if (id.includes('highlight_main') || id.includes('highlight_sub') || id.includes('starry')) {
      sparkleBoost = 0.65 + (smileL + smileR) * 0.32 + starry * 0.4;
    }
    if (id === 'neck_shadow') {
      opacity *= Math.max(0.35, Math.min(1.0, 0.72 - ay * 0.35));
    }

    // Swappable Raised-Arm Pose System (Live2D PartArmA <-> PartArmB CubismPose::DoFade style)
    const raisedRPart = this.partMap.get('arm_R_raised');
    const raisedLPart = this.partMap.get('arm_L_raised');
    const hasRaisedR = Boolean(raisedRPart && raisedRPart.meta.visible);
    const hasRaisedL = Boolean(raisedLPart && raisedLPart.meta.visible);

    const calcArmPoseFade = (armVal: number): { loweredVis: number; raisedVis: number } => {
      // Exact CubismPose::doFade (phi = 0.5, backOpacityThreshold = 0.15) across spatially-matched [0.36, 0.54] window:
      // keeps background bleed <= 15% (aOut = 0.70 at aIn = 0.50) across 3–7 frames at realistic arm-raise speeds
      const aIn = smoothstep(0.36, 0.54, armVal);
      if (aIn <= 0.001) return { loweredVis: 1, raisedVis: 0 };
      if (aIn >= 0.999) return { loweredVis: 0, raisedVis: 1 };
      let aOut = 1 - aIn;
      const backOpacity = (1 - aOut) * (1 - aIn);
      if (backOpacity > 0.15) {
        aOut = Math.min(1, 1 - 0.15 / (1 - aIn));
      }
      return { loweredVis: aOut, raisedVis: aIn };
    };

    if (id === 'arm_R' || id === 'arm_R_raised') {
      if (hasRaisedR) {
        const armRVal = Math.max(-1, Math.min(1, p.ParamArmR || 0));
        const { loweredVis, raisedVis } = calcArmPoseFade(armRVal);
        opacity *= id === 'arm_R_raised' ? raisedVis : loweredVis;
      } else if (id === 'arm_R_raised') {
        opacity = 0;
      }
    }
    if (id === 'arm_L' || id === 'arm_L_raised') {
      if (hasRaisedL) {
        const armLVal = Math.max(-1, Math.min(1, p.ParamArmL || 0));
        const { loweredVis, raisedVis } = calcArmPoseFade(armLVal);
        opacity *= id === 'arm_L_raised' ? raisedVis : loweredVis;
      } else if (id === 'arm_L_raised') {
        opacity = 0;
      }
    }

    // True 3-Joint Articulated Arm FK (arm_X_upper -> arm_X_forearm -> hand_X / hand_X_open)
    const is3SegArmPart =
      id === 'arm_R_upper' ||
      id === 'arm_R_forearm' ||
      id === 'hand_R' ||
      id === 'hand_R_open' ||
      id === 'arm_L_upper' ||
      id === 'arm_L_forearm' ||
      id === 'hand_L' ||
      id === 'hand_L_open';

    interface ArmFKState {
      isLeft: boolean;
      sideSign: number;
      joint: ArmJointRig;
      shX: number;
      shY: number;
      elX: number;
      elY: number;
      wrX: number;
      wrY: number;
      armParam: number;
      bendParam: number;
      shRoll: number;
      upperTheta: number;
      upperWorldRot: number;
      forearmWorldRot: number;
      handWorldRot: number;
      liveShX: number;
      liveShY: number;
      liveElX: number;
      liveElY: number;
      liveWrX: number;
      liveWrY: number;
      uUx: number;
      uUy: number;
      innerUx: number;
      innerUy: number;
      uFx: number;
      uFy: number;
      nFx: number;
      nFy: number;
      innerFx: number;
      innerFy: number;
      cosSpin: number;
      hasOpenHand: boolean;
      elbowR: number;
    }

    let armFK: ArmFKState | null = null;
    if (is3SegArmPart) {
      const isLeft = id.includes('_L');
      const side: 'R' | 'L' = isLeft ? 'L' : 'R';
      const joint = manifest.armJoints?.[side];
      if (joint) {
        const sideSign = isLeft ? -1 : 1;
        const shX = joint.shoulder[0] * W;
        const shY = joint.shoulder[1] * H;
        const elX = joint.elbow[0] * W;
        const elY = joint.elbow[1] * H;
        const wrX = joint.wrist[0] * W;
        const wrY = joint.wrist[1] * H;

        const armParam = Math.max(-1, Math.min(1, (isLeft ? p.ParamArmL : p.ParamArmR) || 0));
        const bendParam = Math.max(-1, Math.min(1, (isLeft ? p.ParamArmLBend : p.ParamArmRBend) || 0));

        const breathSwing = (breath - 0.5) * 0.042 * sideSign;
        const camSway = p.ParamCameraSway * 0.032 * (1 - Math.max(0, armParam) * 0.55);
        const armLift = (armParam >= 0 ? armParam * 1.12 : armParam * 0.45) * sideSign;
        const upperTheta = breathSwing + camSway + armLift;
        const elbowTheta = (bendParam >= 0 ? bendParam * 1.98 : bendParam * 0.35) * sideSign;

        const [liveShX, liveShY] = evalBodyPoint(shX, shY, 1.0, true);
        const shRoll = bzRad * 0.52 * Math.min(1, 0.32 + 0.68 * calcUpperW(shY));
        const upperWorldRot = shRoll + upperTheta;

        const [elRotX, elRotY] = rotate2D(elX - shX, elY - shY, 0, 0, upperWorldRot);
        const liveElX = liveShX + elRotX;
        const liveElY = liveShY + elRotY;
        const forearmWorldRot = upperWorldRot + elbowTheta;

        const [wrRotX, wrRotY] = rotate2D(wrX - elX, wrY - elY, 0, 0, forearmWorldRot);
        const liveWrX = liveElX + wrRotX;
        const liveWrY = liveElY + wrRotY;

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

        // 2.5D Wrist Palm Supination: activates only on genuine lifted + bent gestures (wave/cheer/shock)
        const highLiftAssist =
          smoothstep(0.62, 0.80, armParam) * smoothstep(0.38, 0.48, bendParam) * 0.28;
        const supinDrive =
          smoothstep(0.42, 0.76, bendParam + highLiftAssist) * smoothstep(0.18, 0.45, armParam);
        const spinAngle = supinDrive * Math.PI;
        const cosSpin = Math.cos(spinAngle);

        const openHandPart = this.partMap.get(isLeft ? 'hand_L_open' : 'hand_R_open');
        const hasOpenHand = Boolean(openHandPart && openHandPart.meta.visible);

        if (id === 'hand_R' || id === 'hand_L') {
          if (hasOpenHand) {
            opacity *= smoothstep(-0.02, 0.16, cosSpin);
          }
        } else if (id === 'hand_R_open' || id === 'hand_L_open') {
          opacity *= hasOpenHand ? smoothstep(-0.02, 0.16, -cosSpin) : 0;
        }

        const handSwing = isLeft ? p.ParamHandLSwing || 0 : p.ParamHandRSwing || 0;
        const waveExpress = supinDrive * (bendParam - 0.80) * 0.08 * sideSign;
        const wristLagRad = handSwing * 0.24 * sideSign + waveExpress;
        const handWorldRot = forearmWorldRot + wristLagRad;

        armFK = {
          isLeft,
          sideSign,
          joint,
          shX,
          shY,
          elX,
          elY,
          wrX,
          wrY,
          armParam,
          bendParam,
          shRoll,
          upperTheta,
          upperWorldRot,
          forearmWorldRot,
          handWorldRot,
          liveShX,
          liveShY,
          liveElX,
          liveElY,
          liveWrX,
          liveWrY,
          uUx,
          uUy,
          innerUx,
          innerUy,
          uFx,
          uFy,
          nFx,
          nFy,
          innerFx,
          innerFy,
          cosSpin,
          hasOpenHand,
          elbowR: Math.max(24, joint.elbowRadiusPx || 56),
        };
      } else if (id === 'hand_R_open' || id === 'hand_L_open') {
        opacity = 0;
      }
    }

    const applyHeadTransform = (
      x: number,
      y: number,
      depthParallaxX: number,
      depthParallaxY: number,
      perspScale = 0.055
    ): [number, number] => {
      let rx = x - headBase0X + ax * 14.5 * depthParallaxX;
      let ry = y - headBase0Y - ay * 10.5 * depthParallaxY;
      const shrinkX = 1 - Math.abs(ax) * perspScale;
      const symCurveY = -Math.pow(rx / 180, 2) * ay * 2.2 * depthParallaxX;
      rx *= shrinkX;
      ry += symCurveY;
      const [rotX, rotY] = rotate2D(rx, ry, 0, 0, totalHeadRoll);
      return [liveHeadPivotX + rotX, liveHeadPivotY + rotY];
    };

    const neckCollarY = neckBase0Y + 8;
    const applyNeckDeform = (xIn: number, yIn: number): [number, number] => {
      const neckSpan = Math.max(24, neckCollarY - headBase0Y);
      const neckT = Math.max(0, Math.min(1.45, (neckCollarY - yIn) / neckSpan));
      if (neckT <= 0.0001) return evalBodyPoint(xIn, yIn, 1.0, true);
      const clampedT = Math.min(1, neckT);
      const smoothW = clampedT * clampedT * (3 - 2 * clampedT);
      const overTab = Math.max(0, neckT - 1);

      let lx = xIn - neckBase0X;
      let ly = yIn - neckBase0Y;
      lx *= 1 - overTab * (0.14 + Math.abs(ax) * 0.16);
      ly *= 1 + ay * 0.14 * clampedT;
      lx += neckFollowX * smoothW;

      const localBend = neckRoll * smoothW + azRad * 0.36 * overTab;
      const [bxLocal, byLocal] = rotate2D(lx, ly, 0, 0, localBend);
      const [rootX, rootY] = evalBodyPoint(neckBase0X, neckBase0Y, 1.0, true);
      const [finalDx, finalDy] = rotate2D(bxLocal, byLocal, 0, 0, liveBodyRollAtNeck);
      return [rootX + finalDx, rootY + finalDy];
    };

    const backHairLenRatio =
      id === 'back_hair' ? Math.min(1.0, Math.max(0.0, (b.h - 180) / 420)) : 0;

    // Precompute 4x4 Cubic Bezier Grids
    if (id === 'face_base') {
      this.warpDx.fill(0);
      this.warpDy.fill(0);
      const puffX = cheekPuff * 12.0;
      const jawDrop = mouthOpen * 5.8;
      const turnCheek = ax * 6.2;
      this.warpDx[8] = -puffX + turnCheek * 0.65;
      this.warpDx[9] = -puffX * 0.3 + turnCheek;
      this.warpDx[10] = puffX * 0.3 + turnCheek;
      this.warpDx[11] = puffX + turnCheek * 0.65;
      this.warpDy[8] = cheekPuff * 2.5;
      this.warpDy[11] = cheekPuff * 2.5;
      this.warpDx[12] = -puffX * 0.4 + turnCheek * 0.22;
      this.warpDx[13] = turnCheek * 0.18;
      this.warpDx[14] = turnCheek * 0.18;
      this.warpDx[15] = puffX * 0.4 + turnCheek * 0.22;
      this.warpDy[13] = jawDrop;
      this.warpDy[14] = jawDrop;
    } else if (id === 'back_hair') {
      this.warpDx.fill(0);
      this.warpDy.fill(0);
      const s1 = Math.max(-1, Math.min(1, p.ParamHairBack1)) * 16;
      const s2 = Math.max(-1, Math.min(1, p.ParamHairBack2)) * 28;
      const breathSpread = breath * 5.0;
      for (let c = 0; c < 4; c++) {
        const side = (c - 1.5) / 1.5;
        // Row 0 (v=0) stays strictly 0 (crown locked); Row 1 stays locked behind ears/temple to prevent head-shake peel
        this.warpDx[4 + c] = s1 * 0.08;
        this.warpDx[8 + c] = s1 * 0.72 + side * breathSpread * 0.45;
        this.warpDx[12 + c] = s2 * (1.0 + backHairLenRatio * 0.35) + side * breathSpread;
        this.warpDy[8 + c] = -Math.abs(s1) * 0.10;
        this.warpDy[12 + c] = -Math.abs(s2) * 0.14;
      }
    } else if (id === 'tail') {
      // 4x4 Cubic Bezier Fluffy Wolf Tail S-wave!
      // Col 0 = hidden hip root (locked), Col 1..3 = progressively wagging lush tip!
      this.warpDx.fill(0);
      this.warpDy.fill(0);
      const wag1 = p.ParamTailWag1 * 24;
      const wag2 = p.ParamTailWag2 * 52;
      for (let r = 0; r < 4; r++) {
        const row = r * 4;
        this.warpDx[row + 1] = wag1 * 0.35;
        this.warpDx[row + 2] = wag1 * 0.85;
        this.warpDx[row + 3] = wag2 * 0.55;
        this.warpDy[row + 1] = -wag1 * 0.22;
        this.warpDy[row + 2] = -wag1 * 0.65;
        this.warpDy[row + 3] = -wag2 * 0.95;
      }
    }

    const mouthOpenCurve = Math.pow(mouthOpen, 0.88);
    // Shrinks physically down to a tiny 0.07 slit at mouthOpen=0 so there is ZERO snap at swap!
    const mouthScaleY = Math.max(0.05, 0.07 + mouthOpenCurve * 0.98 + mouthFunnel * 0.14 - mouthPucker * 0.12);
    const mouthScaleX = Math.max(0.44, 0.86 + mouthForm * 0.24 - mouthFunnel * 0.34 - mouthPucker * 0.40);
    const mouthShiftX = mouthX * 7.5;
    const cavTopY = cavityMouthMeta
      ? cavityMouthMeta.bounds.y + cavityMouthMeta.bounds.h * 0.16
      : b.y + b.h * 0.16;
    const alignShiftY = (mouthLineY - cavTopY) * (1 - mouthOpenCurve * 0.72) - 2.0 * mouthOpenCurve;
    const [expX, expY] = this.getExplodeOffset(id, explode);

    for (let i = 0; i < base.length; i += 2) {
      const bx0 = base[i];
      const by0 = base[i + 1];
      const u = uvs[i];
      const v = uvs[i + 1];
      let x = bx0;
      let y = by0;

      if (id === 'tail') {
        const rootX = part.meta.pivot[0] * W;
        const rootY = part.meta.pivot[1] * H;
        const [wdx, wdy] = evalCubicWarpDelta(u, v, this.warpDx, this.warpDy);
        x += wdx;
        y += wdy;
        [x, y] = rotate2D(x, y, rootX, rootY, p.ParamTailWag1 * 0.08);
        [x, y] = evalBodyPoint(x, y, 0.88, false);
      } else if (id === 'body_inner') {
        if (by0 < neckCollarY) {
          [x, y] = applyNeckDeform(x, y);
        } else {
          const chestBell = Math.sin(Math.min(1, Math.max(0, (by0 - neckCollarY) / 240)) * Math.PI);
          x += (u - 0.5) * chestBell * breath * 4.8;
          [x, y] = evalBodyPoint(x, y, 1.0, true);
        }
      } else if (id === 'neck_shadow') {
        [x, y] = applyNeckDeform(x + ax * 4.5, y - ay * 4.5);
      } else if (id === 'jacket_torso') {
        const lapelSpread = (u - 0.5) * (breath * 7.5 + Math.abs(bx) * 3.5) * (0.35 + v * 0.65);
        const hemFloat = p.ParamBagSway * 6.0 * Math.pow(v, 1.5);
        x += lapelSpread + hemFloat;
        [x, y] = evalBodyPoint(x, y, 1.1, true);
      } else if (id === 'arm_R' || id === 'arm_L') {
        const isLeft = id === 'arm_L';
        const hasRaised = isLeft ? hasRaisedL : hasRaisedR;
        const shoulderX = part.meta.pivot[0] * W;
        const shoulderY = part.meta.pivot[1] * H;
        const armParam = Math.max(-1, Math.min(1, (isLeft ? p.ParamArmL : p.ParamArmR) || 0));
        const bendParam = Math.max(-1, Math.min(1, (isLeft ? p.ParamArmLBend : p.ParamArmRBend) || 0));
        const breathSwing = (breath - 0.5) * 0.048 * (isLeft ? -1 : 1);
        const physicsSwing = p.ParamCameraSway * 0.055 + bzRad * 0.25;
        // When native raised arm pose is present, drive PartArmA decisively upward over [0, 0.55]
        // so it reaches ~0.72 rad (41 deg lift, ~64 deg from vertical, vel ~1.60 rad/unit) at armParam=0.45
        // to match PartArmB's mid-raise entrance trajectory; otherwise keep fallback lift moderate.
        const preLiftT = Math.min(1.06, armParam / 0.55);
        const shoulderLiftRad = hasRaised
          ? armParam >= 0
            ? preLiftT * 0.88
            : armParam * 0.30
          : armParam >= 0
            ? armParam * 0.56
            : armParam * 0.30;
        const manualSwing = shoulderLiftRad * (isLeft ? -1 : 1);
        const capW = 0.72 + 0.28 * smoothstep(0.0, 0.18, v);

        // Smooth wide elbow crease (0.30..0.58) -> rigid forearm & hand (1.0 for v>=0.58)
        // Add gentle pre-curl when hasRaised is active so forearm begins folding naturally toward PartArmB
        const wBend = smoothstep(0.30, 0.58, v);
        if (wBend > 0) {
          const elbowY = b.y + b.h * 0.46;
          const elbowX = Math.max(
            b.x + b.w * 0.18,
            Math.min(b.x + b.w * 0.82, shoulderX + (isLeft ? 1 : -1) * b.w * 0.30)
          );
          const preCurl = hasRaised && armParam > 0 ? Math.min(1, armParam / 0.55) * 0.16 : 0;
          const effBend = Math.max(-1, Math.min(1, bendParam + preCurl));
          const maxBendPos = hasRaised ? 1.15 : 1.45;
          const bendRad = effBend >= 0 ? effBend * maxBendPos : effBend * 0.42;
          const bendAngle = bendRad * (isLeft ? -1 : 1) * wBend;
          [x, y] = rotate2D(x, y, elbowX, elbowY, bendAngle);
          // Natural 3D foreshortening pull toward cheek/shoulder when forearm folds upward
          if (effBend > 0) {
            x += (isLeft ? -1 : 1) * effBend * (hasRaised ? 12 : 14) * wBend;
            y -= effBend * 6 * wBend;
          }
        }

        const raisedDamp = 1 - Math.max(0, armParam) * 0.7;
        const cuffWeight = Math.pow(Math.max(0, (v - 0.34) / 0.66), 1.4);
        x += p.ParamBagSway * 8.0 * cuffWeight * raisedDamp;

        [x, y] = rotate2D(x, y, shoulderX, shoulderY, (breathSwing + physicsSwing + manualSwing) * capW);
        const [liveShX, liveShY] = evalBodyPoint(shoulderX, shoulderY, 1.0, true);
        const shRoll = bzRad * 0.52 * Math.min(1, 0.32 + 0.68 * calcUpperW(shoulderY));
        const [rxArm, ryArm] = rotate2D(x - shoulderX, y - shoulderY, 0, 0, shRoll);
        x = liveShX + rxArm;
        y = liveShY + ryArm;
      } else if (id === 'arm_R_raised' || id === 'arm_L_raised') {
        const isLeft = id === 'arm_L_raised';
        const shoulderX = part.meta.pivot[0] * W;
        const shoulderY = part.meta.pivot[1] * H;
        const armParam = Math.max(-1, Math.min(1, (isLeft ? p.ParamArmL : p.ParamArmR) || 0));
        const bendParam = Math.max(-1, Math.min(1, (isLeft ? p.ParamArmLBend : p.ParamArmRBend) || 0));

        // 1. Waving forearm & palm-forward hand articulation around raised elbow anchor:
        //    Mask strictly to the outer forearm/hand side of the U-shaped raised arm so the inner shoulder cap stays 100% locked!
        const outerMask = isLeft ? smoothstep(0.28, 0.56, u) : smoothstep(0.72, 0.44, u);
        const waveW = smoothstep(0.84, 0.32, v) * outerMask;
        if (waveW > 0.001) {
          const wavePivotX = b.x + b.w * (isLeft ? 0.48 : 0.52);
          const wavePivotY = b.y + b.h * 0.78;
          const waveAngle = (bendParam - 0.68) * 0.44 * (isLeft ? -1 : 1) * waveW;
          [x, y] = rotate2D(x, y, wavePivotX, wavePivotY, waveAngle);
        }

        // 2. Trajectory- & velocity-matched downward entrance sweep around shoulder pivot:
        //    Enters rotated downward (-0.68 rad @ 0.36, -0.62 rad @ 0.40, -0.54 rad @ 0.45, vel ~1.54 rad/unit)
        //    to match PartArmA's mid-raise angle & speed, sweeping smoothly to 0.0 rad @ 0.89 and +0.06 rad @ 1.00.
        //    Inner-socket capMask damping keeps shoulder cap tucked behind jacket_torso across all 3 character rigs.
        const breathSwing = (breath - 0.5) * 0.032 * (isLeft ? -1 : 1);
        const physicsSwing = p.ParamCameraSway * 0.035;
        const liftT = Math.max(0, Math.min(1, (armParam - 0.36) / 0.64));
        const liftInRad = -0.68 + 0.74 * (1 - Math.pow(1 - liftT, 1.42));
        const liftIn = liftInRad * (isLeft ? -1 : 1);
        const capMask = isLeft ? smoothstep(0.20, 0.60, u) : smoothstep(0.80, 0.40, u);
        const shoulderCapW = 0.65 + 0.35 * capMask;
        [x, y] = rotate2D(x, y, shoulderX, shoulderY, (liftIn + breathSwing + physicsSwing) * shoulderCapW);

        // Subtle anime scale-pop on high energetic cheer/wave peaks while keeping shoulder pivot locked
        const cheerPop = Math.max(0, armParam - 0.84) * 0.12;
        if (cheerPop > 0.0005) {
          y = shoulderY + (y - shoulderY) * (1 + cheerPop);
        }

        // 3. Torso FK lock so raised shoulder stays 100% anchored during jumps, sways, and cheers
        const [liveShX, liveShY] = evalBodyPoint(shoulderX, shoulderY, 1.0, true);
        const shRoll = bzRad * 0.52 * Math.min(1, 0.32 + 0.68 * calcUpperW(shoulderY));
        const [rxArm, ryArm] = rotate2D(x - shoulderX, y - shoulderY, 0, 0, shRoll);
        x = liveShX + rxArm;
        y = liveShY + ryArm;
      } else if (id === 'arm_R_upper' || id === 'arm_L_upper') {
        if (armFK) {
          const R = armFK.elbowR;
          const dxS = bx0 - armFK.shX;
          const dyS = by0 - armFK.shY;
          const alongS = dxS * armFK.uUx + dyS * armFK.uUy;
          // Gentle shoulder-socket cap softening near top/inner shoulder; strictly rigid past 0.25 * R
          const capW = 0.68 + 0.32 * smoothstep(-R * 0.45, R * 0.25, alongS);

          let uxLocal = bx0;
          let uyLocal = by0;
          // Subtle inner-elbow sleeve tuck when elbow bends sharply so wide sleeves never bulge in the crook
          if (armFK.bendParam > 0.35) {
            const dxE = bx0 - armFK.elX;
            const dyE = by0 - armFK.elY;
            const distE = Math.hypot(dxE, dyE);
            const innerE = dxE * armFK.innerUx + dyE * armFK.innerUy;
            if (innerE > 0 && distE < R * 1.45) {
              const bendCrease = smoothstep(0.35, 1.0, armFK.bendParam);
              const proxE = 1 - smoothstep(R * 0.15, R * 1.45, distE);
              const innerW = smoothstep(0, R * 0.65, innerE);
              const tuckPx = bendCrease * proxE * innerW * R * 0.16;
              uxLocal -= armFK.innerUx * tuckPx;
              uyLocal -= armFK.innerUy * tuckPx;
            }
          }

          const rot = armFK.shRoll + armFK.upperTheta * capW;
          const [rxU, ryU] = rotate2D(uxLocal - armFK.shX, uyLocal - armFK.shY, 0, 0, rot);
          x = armFK.liveShX + rxU;
          y = armFK.liveShY + ryU;
        } else {
          [x, y] = evalBodyPoint(x, y, 1.0, true);
        }
      } else if (id === 'arm_R_forearm' || id === 'arm_L_forearm') {
        if (armFK) {
          const R = armFK.elbowR;
          let dxE = bx0 - armFK.elX;
          let dyE = by0 - armFK.elY;
          const distE = Math.hypot(dxE, dyE);
          if (armFK.bendParam > 0.15 && distE < R * 1.35) {
            const bendSoft = smoothstep(0.15, 1.0, armFK.bendParam);
            const proxE = 1 - smoothstep(R * 0.12, R * 1.35, distE);
            const alongF = dxE * armFK.uFx + dyE * armFK.uFy;
            const innerF = dxE * armFK.innerFx + dyE * armFK.innerFy;
            if (innerF > 0) {
              // Inner-elbow crease softening (inner side only)
              const inW = smoothstep(0, R * 0.65, innerF);
              const creaseTuck = bendSoft * proxE * inW * R * 0.14;
              dxE -= armFK.innerFx * creaseTuck;
              dyE -= armFK.innerFy * creaseTuck;
            } else {
              // Subtle outer-elbow roundness preservation for feathered dome glide
              const outW =
                smoothstep(0, R * 0.70, -innerF) * smoothstep(R * 0.85, -R * 0.15, alongF);
              const domePush = bendSoft * proxE * outW * R * 0.05;
              dxE -= armFK.innerFx * domePush;
              dyE -= armFK.innerFy * domePush;
            }
          }
          const [rxF, ryF] = rotate2D(dxE, dyE, 0, 0, armFK.forearmWorldRot);
          x = armFK.liveElX + rxF;
          y = armFK.liveElY + ryF;
        } else {
          [x, y] = evalBodyPoint(x, y, 1.0, true);
        }
      } else if (
        id === 'hand_R' ||
        id === 'hand_R_open' ||
        id === 'hand_L' ||
        id === 'hand_L_open'
      ) {
        if (armFK) {
          const isOpenHand = id === 'hand_R_open' || id === 'hand_L_open';
          const dxW = bx0 - armFK.wrX;
          const dyW = by0 - armFK.wrY;
          const along = dxW * armFK.uFx + dyW * armFK.uFy;
          let perp = dxW * armFK.nFx + dyW * armFK.nFy;

          if (armFK.hasOpenHand) {
            perp *= isOpenHand
              ? Math.max(0.08, -armFK.cosSpin)
              : Math.max(0.08, armFK.cosSpin);
          } else {
            perp *=
              armFK.cosSpin >= 0
                ? Math.max(0.08, armFK.cosSpin)
                : Math.min(-0.08, armFK.cosSpin);
          }

          const rxLocal = along * armFK.uFx + perp * armFK.nFx;
          const ryLocal = along * armFK.uFy + perp * armFK.nFy;
          const [rxH, ryH] = rotate2D(rxLocal, ryLocal, 0, 0, armFK.handWorldRot);
          x = armFK.liveWrX + rxH;
          y = armFK.liveWrY + ryH;
        } else {
          [x, y] = evalBodyPoint(x, y, 1.0, true);
        }
      } else if (id === 'hip_bag_plush') {
        const rootX = part.meta.pivot[0] * W;
        const rootY = part.meta.pivot[1] * H;
        const pouchWeight = Math.min(1, v / 0.52);
        const plushWhip = Math.pow(Math.max(0, (v - 0.45) / 0.55), 1.45);
        x += p.ParamBagSway * (14 * pouchWeight + 26 * plushWhip);
        y -= Math.abs(p.ParamBagSway) * 5.0 * plushWhip;
        [x, y] = rotate2D(x, y, rootX, rootY, p.ParamBagSway * 0.11);
        [x, y] = evalBodyPoint(x, y, 1.14, true);
      } else if (id === 'camera_strap') {
        const rootX = part.meta.pivot[0] * W;
        const rootY = part.meta.pivot[1] * H;
        const camWeight = Math.pow(v, 1.45);
        x += p.ParamCameraSway * 22 * camWeight;
        y -= Math.abs(p.ParamCameraSway) * 4.0 * camWeight;
        [x, y] = rotate2D(x, y, rootX, rootY, p.ParamCameraSway * 0.065);
        [x, y] = evalBodyPoint(x, y, 1.16, true);
      } else if (id === 'back_hair') {
        // Crown-synced, directionally tucked, gravity-hanging back_hair deformer (short bob through 995px knee-length hair):
        // - Top skull dome (crownW=1) matches hair_bangs top crown (+0.58 X / +0.54 Y) so zero crown shear occurs.
        // - Trailing/receding side compresses inward behind ear/cheek so back_hair NEVER peels out on AngleX turns/shakes.
        // - Lower drape (hangW=1) transitions to rear-depth parallax + gravity vertical hang.
        const [wdx, wdy] = evalCubicWarpDelta(u, v, this.warpDx, this.warpDy);
        x += wdx;
        y += wdy;

        const crownW = 1 - smoothstep(0.06, 0.42, v);
        const hangW = smoothstep(0.24, 0.72, v);

        const parallaxX = 0.58 * crownW - 0.24 * (1 - crownW);
        const parallaxY = 0.54 * crownW - 0.16 * (1 - crownW);
        const rollKeep = 1 - hangW * (0.65 + backHairLenRatio * 0.25);
        const effRoll = totalHeadRoll * rollKeep;

        let rx = x - headBase0X + ax * 14.5 * parallaxX;
        let ry = y - headBase0Y - ay * 10.5 * parallaxY;

        // Directional trailing-side tuck behind the receding ear/cheek + subtle opposite-side reveal
        const sideU = (u - 0.5) * 2;
        const axAbs = Math.abs(ax);
        const trailingSide = axAbs > 0.001 ? smoothstep(0.05, 0.85, sideU * (ax >= 0 ? 1 : -1)) : 0;
        const midBandW = Math.exp(-Math.pow((v - 0.32) / 0.24, 2));
        const dirScaleX =
          trailingSide > 0
            ? 1 - axAbs * (0.05 + (0.14 + 0.10 * midBandW) * trailingSide)
            : 1 + axAbs * 0.045 * (1 - crownW) - axAbs * 0.05 * crownW;
        rx *= dirScaleX;
        ry *= 1 - Math.abs(ay) * (0.04 * crownW);

        // Four-corner AngleX * AngleY diagonal compensation
        ry += ay * axAbs * 5.5 * (1 - crownW);
        if (ay < 0) rx *= 1 + -ay * 0.035 * crownW;

        // Subtle aerodynamic outward flare on lower drape during upward jump/shock float
        if (bodyOffsetY > 0.001 && hangW > 0.001) {
          rx += (bx0 - headBase0X) * bodyOffsetY * 0.028 * hangW * (0.35 + backHairLenRatio * 0.65);
        }

        const [rotX, rotY] = rotate2D(rx, ry, 0, 0, effRoll);
        x = liveHeadPivotX + rotX - Math.sin(totalHeadRoll) * 5.0 * hangW;
        y = liveHeadPivotY + rotY;
        y += bodyOffsetY * 10.0 * hangW * (0.4 + backHairLenRatio * 0.6);
      } else if (id === 'kemono_ear_L' || id === 'kemono_ear_R') {
        const isLeft = id === 'kemono_ear_L';
        const earPivotX = part.meta.pivot[0] * W;
        const earPivotY = part.meta.pivot[1] * H;
        const perk = ((smileL + smileR) * 0.5 * 0.14 + p.ParamKemonoEarBounce * 0.2) * (isLeft ? 1 : -1);
        const squash = (1 + p.ParamKemonoEarBounce * 0.06) * (1 - ay * 0.07);
        y = earPivotY + (y - earPivotY) * squash;
        [x, y] = rotate2D(x, y, earPivotX, earPivotY, perk);
        // Correct 3D spherical foreshortening: receding side (ax * sideFactor > 0) compresses inward
        const sideFactor = isLeft ? 1 : -1;
        x = earPivotX + (x - earPivotX) * (1 - ax * sideFactor * 0.14);
        [x, y] = applyHeadTransform(x, y, -0.08, 0.12, 0.05);
      } else if (id === 'ear_L' || id === 'ear_R') {
        const isLeft = id === 'ear_L';
        const sideSign = isLeft ? 1 : -1;
        const epX = part.meta.pivot[0] * W;
        // Correct 3D cylindrical foreshortening: receding ear compresses behind cheek
        x = epX + (x - epX) * Math.max(0.62, 1 - ax * sideSign * 0.20);
        [x, y] = applyHeadTransform(x, y, -0.32, -0.18, 0.04);
      } else if (id === 'earring_R' || id === 'earring_L') {
        const rootX = part.meta.pivot[0] * W;
        const rootY = part.meta.pivot[1] * H;
        [x, y] = rotate2D(x, y, rootX, rootY, p.ParamEarringSway * 0.34 - azRad * 0.4);
        [x, y] = applyHeadTransform(x, y, 0.55, 0.45, 0.05);
      } else if (id === 'hairpin_R' || id === 'hairpin_L') {
        const rootX = part.meta.pivot[0] * W;
        const rootY = part.meta.pivot[1] * H;
        [x, y] = rotate2D(x, y, rootX, rootY, p.ParamHairFront * 0.06);
        [x, y] = applyHeadTransform(x, y, 0.90, 0.84, 0.05);
      } else if (id === 'face_base') {
        const [wdx, wdy] = evalCubicWarpDelta(u, v, this.warpDx, this.warpDy);
        x += wdx;
        y += wdy;
        const chinLock = 1 - Math.pow(Math.max(0, (v - 0.58) / 0.42), 1.5) * 0.68;
        [x, y] = applyHeadTransform(x, y, 0.42 * chinLock, 0.36 * chinLock, 0.055);
      } else if (id === 'nose') {
        [x, y] = applyHeadTransform(x, y, 0.88, 0.78, 0.04);
      } else if (id === 'eye_L_sclera' || id === 'eye_R_sclera') {
        const isLeft = id === 'eye_L_sclera';
        const open = isLeft ? openL : openR;
        const smile = isLeft ? smileL : smileR;
        const closedMeta = this.partMap.get(isLeft ? 'eye_L_closed' : 'eye_R_closed')?.meta;
        const eyeCx = b.x + b.w * 0.5;
        // Exact shared eyelid meeting line matching eye_closed!
        const closeY = closedMeta ? closedMeta.bounds.y + closedMeta.bounds.h * 0.54 : b.y + b.h * 0.60;
        // Physically squeeze sclera aperture all the way to 0 as open -> 0 (Stencil clips iris cleanly!)
        const lidScaleY = Math.max(0.0, open);
        y = closeY + (y - closeY) * lidScaleY;
        if (smile > 0.01 && v > 0.50 && open > 0.08) {
          const arch = evalBezierPath1D(u, 0, 1.0, 1.0, 0);
          y -= smile * (b.h * 0.10) * arch * ((v - 0.50) / 0.50) * Math.min(1, open);
        }
        const sideSign = isLeft ? 1 : -1;
        x = eyeCx + (x - eyeCx) * (1 - Math.max(0, -ax * sideSign) * 0.10);
        [x, y] = applyHeadTransform(x, y, 0.72, 0.68, 0.05);
      } else if (id === 'eye_L_iris' || id === 'eye_R_iris') {
        const isLeft = id === 'eye_L_iris';
        const open = isLeft ? openL : openR;
        const eyeCx = b.x + b.w * 0.5;
        const eyeCy = b.y + b.h * 0.5;
        const gazeX = p.ParamEyeBallX * 9.0 + p.ParamEyeJellyX * 1.2;
        const gazeY = -p.ParamEyeBallY * 6.0 + p.ParamEyeJellyY * 1.0;
        const pupilScale = open > 1.02 ? 1 - (open - 1.02) * 0.18 : 1.0;
        const jellySquashX = 1 + p.ParamEyeJellyX * 0.038 - p.ParamEyeJellyY * 0.028;
        const jellySquashY = 1 - p.ParamEyeJellyX * 0.028 + p.ParamEyeJellyY * 0.042;
        x = eyeCx + (x - eyeCx) * pupilScale * jellySquashX + gazeX;
        y = eyeCy + (y - eyeCy) * pupilScale * jellySquashY + gazeY;
        const sideSign = isLeft ? 1 : -1;
        x = eyeCx + (x - eyeCx) * (1 - Math.max(0, -ax * sideSign) * 0.09);
        [x, y] = applyHeadTransform(x, y, 0.74, 0.69, 0.05);
      } else if (id === 'eye_L_highlight_main' || id === 'eye_R_highlight_main') {
        const isLeft = id === 'eye_L_highlight_main';
        const open = isLeft ? openL : openR;
        const eyeCx = b.x + b.w * 0.5;
        const eyeCy = b.y + b.h * 0.5;
        const gazeX = p.ParamEyeBallX * 9.5 + p.ParamEyeJellyX * 3.4;
        const gazeY = -p.ParamEyeBallY * 6.4 + p.ParamEyeJellyY * 2.8;
        const blinkSquishY = 0.7 + Math.min(1, open) * 0.3;
        const blinkSpreadX = 1 + (1 - Math.min(1, open)) * 0.16;
        x = eyeCx + (x - eyeCx) * blinkSpreadX + gazeX;
        y = eyeCy + (y - eyeCy) * blinkSquishY + gazeY;
        const sideSign = isLeft ? 1 : -1;
        x = eyeCx + (x - eyeCx) * (1 - Math.max(0, -ax * sideSign) * 0.09);
        [x, y] = applyHeadTransform(x, y, 0.76, 0.70, 0.05);
      } else if (id === 'eye_L_highlight_sub' || id === 'eye_R_highlight_sub') {
        const isLeft = id === 'eye_L_highlight_sub';
        const eyeCx = b.x + b.w * 0.5;
        x += p.ParamEyeBallX * 8.6 - p.ParamEyeJellyX * 1.6;
        y += -p.ParamEyeBallY * 5.6 + p.ParamEyeJellyY * 2.0;
        const sideSign = isLeft ? 1 : -1;
        x = eyeCx + (x - eyeCx) * (1 - Math.max(0, -ax * sideSign) * 0.09);
        [x, y] = applyHeadTransform(x, y, 0.75, 0.70, 0.05);
      } else if (id === 'eye_L_starry' || id === 'eye_R_starry') {
        const isLeft = id === 'eye_L_starry';
        const eyeCx = b.x + b.w * 0.5;
        const eyeCy = b.y + b.h * 0.5;
        const twinkle = 0.78 + 0.08 * Math.sin(timeSec * 5.2 + (isLeft ? 0.8 : 0));
        const starRot = Math.sin(timeSec * 2.4 + (isLeft ? 0.5 : 0)) * 0.08;
        const gazeX = p.ParamEyeBallX * 9.0 + p.ParamEyeJellyX * 2.8;
        const gazeY = -p.ParamEyeBallY * 6.0 + p.ParamEyeJellyY * 2.4;
        x = eyeCx + (x - eyeCx) * twinkle;
        y = eyeCy + (y - eyeCy) * twinkle;
        [x, y] = rotate2D(x, y, eyeCx, eyeCy, starRot);
        x += gazeX;
        y += gazeY;
        const sideSign = isLeft ? 1 : -1;
        x = eyeCx + (x - eyeCx) * (1 - Math.max(0, -ax * sideSign) * 0.09);
        [x, y] = applyHeadTransform(x, y, 0.76, 0.70, 0.05);
      } else if (id === 'eye_L_lashes_upper' || id === 'eye_R_lashes_upper') {
        const isLeft = id === 'eye_L_lashes_upper';
        const open = isLeft ? openL : openR;
        const smile = isLeft ? smileL : smileR;
        const eyeCx = b.x + b.w * 0.5;
        const scleraMeta = this.partMap.get(isLeft ? 'eye_L_sclera' : 'eye_R_sclera')?.meta;
        const closedMeta = this.partMap.get(isLeft ? 'eye_L_closed' : 'eye_R_closed')?.meta;
        const eyeH = scleraMeta ? scleraMeta.bounds.h : 40;
        const scleraTopY = scleraMeta ? scleraMeta.bounds.y + 4 : b.y + b.h * 0.35;
        const closeY = closedMeta ? closedMeta.bounds.y + closedMeta.bounds.h * 0.54 : scleraTopY + eyeH * 0.55;
        // Compress upper lash & eyelid crease smoothly onto closeY so it matches eye_closed with zero double-lash ghosting
        const travel = Math.max(4.0, closeY - scleraTopY);
        const clampedOpen = Math.min(1, open);
        const closeAmt = Math.max(0, 1 - open);
        const wideAmt = Math.max(0, open - 1);
        const dropCurve = evalBezierPath1D(u, 0.72, 1.0, 1.0, 0.72);
        const compressY = 0.44 + 0.56 * clampedOpen;
        y = closeY + (y - closeY) * compressY + closeAmt * travel * 0.48 * dropCurve - wideAmt * (eyeH * 0.09) * dropCurve;
        if (smile > 0.01) {
          const smileArc = evalBezierPath1D(u, 0.08, -0.55, -0.55, 0.08);
          y += smile * (eyeH * 0.07) * smileArc;
        }
        const wingWeight = isLeft ? Math.pow(u, 2.2) : Math.pow(1 - u, 2.2);
        y += p.ParamLashWiggle * 2.2 * wingWeight * clampedOpen;
        x += p.ParamLashWiggle * 0.8 * wingWeight * (isLeft ? 1 : -1) * clampedOpen;
        const sideSign = isLeft ? 1 : -1;
        x = eyeCx + (x - eyeCx) * (1 - Math.max(0, -ax * sideSign) * 0.10);
        [x, y] = applyHeadTransform(x, y, 0.73, 0.69, 0.05);
      } else if (id === 'eye_L_lashes_lower' || id === 'eye_R_lashes_lower') {
        const isLeft = id === 'eye_L_lashes_lower';
        const open = isLeft ? openL : openR;
        const smile = isLeft ? smileL : smileR;
        const eyeCx = b.x + b.w * 0.5;
        const scleraMeta = this.partMap.get(isLeft ? 'eye_L_sclera' : 'eye_R_sclera')?.meta;
        const closedMeta = this.partMap.get(isLeft ? 'eye_L_closed' : 'eye_R_closed')?.meta;
        const eyeH = scleraMeta ? scleraMeta.bounds.h : 40;
        const scleraBotY = scleraMeta ? scleraMeta.bounds.y + scleraMeta.bounds.h - 4 : b.y + b.h * 0.5;
        const closeY = closedMeta ? closedMeta.bounds.y + closedMeta.bounds.h * 0.54 : scleraBotY - eyeH * 0.35;
        // Rise smoothly to meet closeY as sclera closes
        const closeAmt = Math.max(0, 1 - open);
        y += closeAmt * (closeY - scleraBotY) * 0.85;
        const arch = evalBezierPath1D(u, 0.1, 1.0, 1.0, 0.1);
        y -= smile * (eyeH * 0.09) * arch * Math.min(1, open);
        const sideSign = isLeft ? 1 : -1;
        x = eyeCx + (x - eyeCx) * (1 - Math.max(0, -ax * sideSign) * 0.10);
        [x, y] = applyHeadTransform(x, y, 0.72, 0.68, 0.05);
      } else if (id === 'eye_L_closed' || id === 'eye_R_closed') {
        const isLeft = id === 'eye_L_closed';
        const smile = isLeft ? smileL : smileR;
        const eyeCx = b.x + b.w * 0.5;
        const scleraMeta = this.partMap.get(isLeft ? 'eye_L_sclera' : 'eye_R_sclera')?.meta;
        const eyeH = scleraMeta ? scleraMeta.bounds.h : 40;
        // Flatten into a calm neutral blink when smile=0; curve cheerfully upward when smile=1
        const arch = evalBezierPath1D(u, 0.05, 1.0, 1.0, 0.05);
        y += (0.68 - smile) * (eyeH * 0.085) * arch;
        const sideSign = isLeft ? 1 : -1;
        x = eyeCx + (x - eyeCx) * (1 - Math.max(0, -ax * sideSign) * 0.10);
        [x, y] = applyHeadTransform(x, y, 0.73, 0.69, 0.05);
      } else if (id === 'brow_L' || id === 'brow_R') {
        const isLeft = id === 'brow_L';
        const browY = isLeft ? p.ParamBrowLY : p.ParamBrowRY;
        const browAngle = isLeft ? p.ParamBrowLAngle : p.ParamBrowRAngle;
        const browForm = isLeft ? p.ParamBrowLForm : p.ParamBrowRForm;
        const cx = b.x + b.w * 0.5;
        const cy = b.y + b.h * 0.5;
        const archCurve = evalBezierPath1D(u, -0.3, 1.0, 1.0, -0.3);
        y -= browForm * 3.8 * archCurve;
        [x, y] = rotate2D(x, y, cx, cy, browAngle * 0.22 * (isLeft ? -1 : 1));
        y -= browY * 10.0;
        [x, y] = applyHeadTransform(x, y, 0.76, 0.74, 0.05);
      } else if (id === 'mouth_closed') {
        const cornerCurve = evalBezierPath1D(u, 1.0, -0.22, -0.22, 1.0);
        const closedScaleY = Math.max(0.55, 1 - openVis * 0.35);
        x = mouthCenterX + (x - mouthCenterX) * mouthScaleX + mouthShiftX;
        y = mouthLineY + (y - mouthLineY) * closedScaleY - mouthForm * 4.4 * cornerCurve;
        y -= mouthX * (u - 0.5) * 4.0;
        [x, y] = applyHeadTransform(x, y, 0.76, 0.70, 0.05);
      } else if (id === 'mouth_pout') {
        const cx = b.x + b.w * 0.5;
        const cy = b.y + b.h * 0.5;
        const poutScaleX = Math.max(0.38, 0.62 + mouthFunnel * 0.38 - mouthPucker * 0.22);
        const poutScaleY = Math.max(0.06, 0.16 + mouthOpenCurve * 0.92 + mouthFunnel * 0.16 - mouthPucker * 0.14);
        x = mouthCenterX + (x - cx) * poutScaleX + mouthShiftX * 0.85;
        y = mouthLineY + mouthOpenCurve * 4.0 + (y - cy) * poutScaleY;
        [x, y] = applyHeadTransform(x, y, 0.76, 0.70, 0.05);
      } else if (id === 'mouth_cavity' || id === 'mouth_lip_open') {
        const cornerLift = evalBezierPath1D(u, 1.0, -0.18, -0.18, 1.0) * (1 - v * 0.55);
        x = mouthCenterX + (x - mouthCenterX) * mouthScaleX + mouthShiftX;
        y = cavTopY + (y - cavTopY) * mouthScaleY + alignShiftY - mouthForm * 4.4 * cornerLift;
        y -= mouthX * (u - 0.5) * 4.0;
        [x, y] = applyHeadTransform(x, y, 0.76, 0.70, 0.05);
      } else if (id === 'mouth_teeth') {
        x = mouthCenterX + (x - mouthCenterX) * mouthScaleX + mouthShiftX;
        y =
          cavTopY +
          (y - cavTopY) * Math.min(1.0, 0.35 + mouthOpenCurve * 0.68) +
          alignShiftY -
          mouthForm * 1.8 * (1 - Math.abs(u - 0.5) * 1.4);
        y -= mouthX * (u - 0.5) * 4.0;
        [x, y] = applyHeadTransform(x, y, 0.76, 0.70, 0.05);
      } else if (id === 'mouth_tongue') {
        x = mouthCenterX + (x - mouthCenterX) * mouthScaleX + mouthShiftX;
        y = cavTopY + (y - cavTopY) * mouthScaleY + alignShiftY + mouthOpenCurve * 1.8;
        y -= mouthX * (u - 0.5) * 4.0;
        [x, y] = applyHeadTransform(x, y, 0.76, 0.70, 0.05);
      } else if (id === 'hair_side_R' || id === 'hair_side_L') {
        const isLeft = id === 'hair_side_L';
        const rootX = part.meta.pivot[0] * W;
        const rootY = part.meta.pivot[1] * H;
        const midW = Math.sin(v * Math.PI * 0.85);
        const tipW = Math.pow(v, 1.75);
        const asym = isLeft ? 1.05 : 0.95;
        x += (p.ParamHairSide1 * 14 * midW + p.ParamHairSide2 * 26 * tipW) * asym;
        y -= Math.abs(p.ParamHairSide2) * 5.2 * tipW;
        [x, y] = rotate2D(x, y, rootX, rootY, p.ParamHairSide1 * 0.07);
        // Correct 3D spherical wrap: trailing side (turnToward > 0) compresses & tucks along receding cheek
        const sideSign = isLeft ? 1 : -1;
        const turnToward = ax * sideSign;
        const sideScaleX = 1 - Math.max(0, turnToward) * 0.14 + Math.max(0, -turnToward) * 0.04;
        x = rootX + (x - rootX) * sideScaleX;
        [x, y] = applyHeadTransform(x, y, 0.70 - turnToward * 0.10, 0.72, 0.05);
      } else if (id === 'hair_bangs') {
        const tipW = Math.pow(Math.max(0, (v - 0.18) / 0.82), 1.65);
        x += p.ParamHairFront * 14 * tipW;
        y -= Math.abs(p.ParamHairFront) * 2.6 * tipW;
        // Pin top crown parallax (+0.58 X / +0.54 Y) 1:1 with back_hair crown; blend smoothly to +0.88/+0.82 at front fringe
        const bangsCrownW = 1 - smoothstep(0.06, 0.38, v);
        const bangsPX = 0.58 * bangsCrownW + 0.88 * (1 - bangsCrownW);
        const bangsPY = 0.54 * bangsCrownW + 0.82 * (1 - bangsCrownW);
        [x, y] = applyHeadTransform(x, y, bangsPX, bangsPY, 0.05);
      }

      dst[i] = x + expX;
      dst[i + 1] = y + expY;
    }

    return { opacity, cheekBlush, sparkleBoost };
  }

  private drawPartMesh(
    part: LoadedPart,
    opacity: number,
    cheekBlush: number,
    sparkleBoost: number,
    mode: 0 | 1 | 2 | 3,
    offsetX = 0,
    offsetY = 0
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
    gl.uniform1f(this.uAlphaCutoff, 0.30);
    gl.uniform1f(this.uCheekBlush, cheekBlush);
    gl.uniform1f(this.uSparkleBoost, sparkleBoost);
    gl.uniform1i(this.uMode, mode);

    if (mode === 1) {
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, part.wireIndexBuffer);
      gl.drawElements(gl.LINES, part.wireIndexCount, gl.UNSIGNED_SHORT, 0);
    } else {
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, part.indexBuffer);
      gl.drawElements(gl.TRIANGLES, part.indexCount, gl.UNSIGNED_SHORT, 0);
    }
  }

  public render(params: ParamValues, options: RenderOptions): void {
    const gl = this.gl;
    const manifest = this.manifest;
    if (!manifest || this.parts.length === 0) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const displayW = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const displayH = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== displayW || this.canvas.height !== displayH) {
      this.canvas.width = displayW;
      this.canvas.height = displayH;
    }

    gl.viewport(0, 0, displayW, displayH);
    gl.clearStencil(0);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);

    gl.useProgram(this.program);
    gl.uniform2f(this.uCanvasSize, manifest.canvasWidth, manifest.canvasHeight);
    gl.uniform2f(this.uViewportSize, displayW, displayH);
    const expZoom = options.zoom * (1 - options.explode * 0.22);
    const expPanY = options.panY - options.explode * 0.055;
    gl.uniform1f(this.uZoom, expZoom);
    gl.uniform2f(this.uPan, options.panX, expPanY);

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    const timeSec = performance.now() / 1000;
    const states = new Map<string, { opacity: number; cheekBlush: number; sparkleBoost: number }>();
    for (const part of this.parts) {
      states.set(part.meta.id, this.deformPart(part, params, manifest, timeSec, options.explode));
    }

    const axNorm = params.ParamAngleX / 30;
    const bangsPart = this.partMap.get('hair_bangs');
    const allowOverlays = options.explode < 0.08;

    for (const part of this.parts) {
      if (!part.meta.visible) continue;
      const st = states.get(part.meta.id)!;
      if (st.opacity <= 0.004) continue;

      if (part.meta.clipBy) {
        const maskPart = this.partMap.get(part.meta.clipBy);
        const maskState = maskPart ? states.get(maskPart.meta.id) : null;
        if (maskPart && maskPart.meta.visible && maskState && maskState.opacity > 0.01) {
          gl.enable(gl.STENCIL_TEST);
          gl.clear(gl.STENCIL_BUFFER_BIT);
          gl.colorMask(false, false, false, false);
          gl.stencilFunc(gl.ALWAYS, 1, 0xff);
          gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
          this.drawPartMesh(maskPart, 1, 0, 0, 2);

          gl.colorMask(true, true, true, true);
          gl.stencilFunc(gl.EQUAL, 1, 0xff);
          gl.stencilOp(gl.KEEP, gl.KEEP, gl.KEEP);
          this.drawPartMesh(part, st.opacity, st.cheekBlush, st.sparkleBoost, 0);
          gl.disable(gl.STENCIL_TEST);
        }
      } else {
        this.drawPartMesh(part, st.opacity, st.cheekBlush, st.sparkleBoost, 0);
      }

      // Anime Pass 1: Dynamic Forehead Cast Shadow from Bangs
      if (allowOverlays && part.meta.id === 'face_base' && bangsPart && bangsPart.meta.visible) {
        gl.enable(gl.STENCIL_TEST);
        gl.clear(gl.STENCIL_BUFFER_BIT);
        gl.colorMask(false, false, false, false);
        gl.stencilFunc(gl.ALWAYS, 1, 0xff);
        gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
        this.drawPartMesh(part, 1, 0, 0, 2);

        gl.colorMask(true, true, true, true);
        gl.stencilFunc(gl.EQUAL, 1, 0xff);
        gl.stencilOp(gl.KEEP, gl.KEEP, gl.KEEP);
        this.drawPartMesh(bangsPart, 0.16 * bangsPart.meta.opacity, 0, 0, 3, -axNorm * 4.5, 9);
        gl.disable(gl.STENCIL_TEST);
      }

      // Anime Pass 2: Translucent Brows (透眉) & Upper Lashes (透眼) over Bangs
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
          const tst = tp ? states.get(tid) : null;
          if (tp && tp.meta.visible && tst && tst.opacity > 0.02) {
            this.drawPartMesh(tp, tst.opacity * 0.24, 0, 0, 0);
          }
        }
        for (const bid of ['brow_R', 'brow_L']) {
          const bp = this.partMap.get(bid);
          const bst = bp ? states.get(bid) : null;
          if (bp && bp.meta.visible && bst && bst.opacity > 0.02) {
            this.drawPartMesh(bp, bst.opacity * 0.66, 0, 0, 0);
          }
        }
        gl.disable(gl.STENCIL_TEST);
      }
    }

    if (options.showMeshWireframe) {
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      for (const part of this.parts) {
        if (!part.meta.visible) continue;
        const st = states.get(part.meta.id)!;
        if (st.opacity <= 0.05) continue;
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
