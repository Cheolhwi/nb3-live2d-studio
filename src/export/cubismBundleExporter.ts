import { zipSync, type Zippable } from 'fflate';
import {
  EXPRESSION_PRESETS,
  type DeformerTree,
  type ExpressionPreset,
  type MotionClip,
  type PartColorTint,
  type PartTintScope,
  type PhysicsConfig,
  type RigManifest,
} from '../types/live2d';

export const DEFAULT_EXPORT_PHYSICS_CONFIG: PhysicsConfig = {
  enabled: true,
  hairStiffness: 1.0,
  hairDamping: 0.78,
  eyeJellyIntensity: 1.0,
  clothIntensity: 1.0,
  earBounce: 1.0,
  tailWagIntensity: 1.0,
  breathEnabled: true,
  breathSpeed: 1.0,
  breathAmp: 1.0,
  autoBlink: true,
  blinkInterval: 3.6,
};
import { compileAutoDeformerTree } from '../engine/autoRigCompiler';
import {
  compileRigToMoc3,
  getHandSwapExportParamId,
  PARAM_HIDE_ARM_L,
  PARAM_HIDE_ARM_R,
  type Moc3CompileStats,
  type Moc3TargetVersion,
} from './moc3Writer';
import {
  compileExp3Json,
  compileModel3Json,
  compileMotion3Json,
  compilePhysics3Json,
  compileVtubeJson,
  sanitizeFileBaseName,
} from './cubismJsonCompilers';
import {
  loadManifestPartImages,
  packTextureAtlasLayout,
  renderAtlasPagesToPng,
  SYNTHETIC_CHEEK_BLUSH_HEIGHT,
  SYNTHETIC_CHEEK_BLUSH_PART_ID,
  SYNTHETIC_CHEEK_BLUSH_WIDTH,
  type AtlasLayout,
} from './textureAtlas';
import {
  buildLayeredPsdBytes,
  extractPartPixelsFromImages,
} from './psdExporter';

export interface Cubism4ExportOptions {
  /** '4.0' (broadest VTube Studio & Live2DViewerEX compatibility) or '4.2' (includes Multiply/Screen tint) */
  version?: Moc3TargetVersion;
  /** Maximum power-of-2 texture atlas side length (default 2048) */
  maxAtlasSize?: number;
  /** Live DeformerTree (falls back to manifest.deformerTree or auto-compiled tree) */
  deformerTree?: DeformerTree | null;
  /** Live PhysicsConfig for `.physics3.json` */
  physicsConfig?: PhysicsConfig;
  /** Live part visibility / opacity overrides from LayersPanel */
  partStates?: Record<string, { visible: boolean; opacity: number }>;
  /** Live global / per-group Multiply & Screen color tints from LayersPanel */
  groupTints?: Partial<Record<PartTintScope, PartColorTint>>;
  /** Whether to include Glue seam bindings (default true) */
  includeGlues?: boolean;
  /** Expression presets to export as `.exp3.json` */
  expressions?: ExpressionPreset[];
  /** Motion clips to export as `.motion3.json` */
  motions?: MotionClip[];
  /** Include pre-baked `.vtube.json` (default false — lets VTube Studio run native Auto-Setup cleanly) */
  includeVtubeJson?: boolean;
  /** Optional progress callback */
  onProgress?: (stage: string) => void;
}

export interface Cubism4BundleResult {
  zipBytes: Uint8Array;
  zipFileName: string;
  folderName: string;
  fileList: string[];
  mocStats: Moc3CompileStats;
  atlasPageCount: number;
}

const UTF8 = new TextEncoder();

function encodeJson(obj: unknown): Uint8Array {
  return UTF8.encode(JSON.stringify(obj, null, 2));
}

/**
 * Pure bundler assembling a complete, drop-in Cubism 4 ZIP archive (`Uint8Array`)
 * from pre-rendered atlas PNG buffers and manifest/tree metadata.
 * Runs identically in both browser and Node.js unit tests!
 */
export function buildCubism4ZipBundle(
  manifest: RigManifest,
  atlasLayout: AtlasLayout,
  atlasPngs: ReadonlyArray<{ fileName: string; bytes: Uint8Array }>,
  options: Cubism4ExportOptions = {}
): Cubism4BundleResult {
  const version: Moc3TargetVersion = options.version ?? '4.0';
  const tree = options.deformerTree ?? manifest.deformerTree ?? compileAutoDeformerTree(manifest);
  const physicsConfig = options.physicsConfig ?? DEFAULT_EXPORT_PHYSICS_CONFIG;
  const expressions = options.expressions ?? EXPRESSION_PRESETS;
  const motions = options.motions ?? [];
  const includeVtubeJson = options.includeVtubeJson ?? false;

  const baseName = sanitizeFileBaseName(manifest.modelName || 'nb3_model');
  const folderName = baseName;
  const atlasDirName = `${baseName}.${atlasLayout.pages[0]?.width ?? 2048}`;
  const mocFileName = `${baseName}.moc3`;
  const model3FileName = `${baseName}.model3.json`;
  const physicsFileName = `${baseName}.physics3.json`;
  const vtubeFileName = `${baseName}.vtube.json`;

  // 1. Compile .moc3 binary
  const mocResult = compileRigToMoc3(manifest, tree, atlasLayout, {
    version,
    partStates: options.partStates,
    groupTints: options.groupTints,
    includeGlues: options.includeGlues ?? true,
  });

  // 2. Build ZIP entries (PNGs stored uncompressed level 0 for speed; JSON/MOC3 deflated level 6)
  const zipEntries: Zippable = {};
  const fileList: string[] = [];

  const addFile = (relPath: string, bytes: Uint8Array, compress = true) => {
    const fullPath = `${folderName}/${relPath}`;
    zipEntries[fullPath] = compress ? [bytes, { level: 6 }] : [bytes, { level: 0 }];
    fileList.push(fullPath);
  };

  addFile(mocFileName, mocResult.bytes, true);

  const texturePaths: string[] = [];
  for (const png of atlasPngs) {
    const relTex = `${atlasDirName}/${png.fileName}`;
    texturePaths.push(relTex);
    addFile(relTex, png.bytes, false);
  }

  // 3. Compile physics3.json
  const physicsJson = compilePhysics3Json(physicsConfig);
  addFile(physicsFileName, encodeJson(physicsJson), true);

  // 4. Compile expressions/*.exp3.json (skip 'default' neutral pose)
  const expEntries: Array<{ name: string; file: string }> = [];
  for (const expr of expressions) {
    if (expr.id === 'default' || Object.keys(expr.params).length === 0) continue;
    const expId = sanitizeFileBaseName(expr.id);
    const relExp = `expressions/${expId}.exp3.json`;
    addFile(relExp, encodeJson(compileExp3Json(expr)), true);
    expEntries.push({ name: expr.nameZh || expr.name || expr.id, file: relExp });
  }

  // 4B. Compile AI Handheld Prop toggles as .exp3.json hotkeys (VTB-LIVE-2401 handle/mic pattern)
  const handSwapParts = manifest.parts.filter((p) => Boolean(p.handSwap));
  for (let i = 0; i < handSwapParts.length; i++) {
    const swapPart = handSwapParts[i];
    const meta = swapPart.handSwap!;
    const swapParamId = getHandSwapExportParamId(i);
    const expParams: Array<{ Id: string; Value: number; Blend: 'Add' | 'Overwrite' }> = [
      { Id: swapParamId, Value: 1, Blend: 'Overwrite' },
    ];
    if (meta.side === 'left' || meta.side === 'both') {
      expParams.push({ Id: PARAM_HIDE_ARM_L, Value: 1, Blend: 'Overwrite' });
    }
    if (meta.side === 'right' || meta.side === 'both') {
      expParams.push({ Id: PARAM_HIDE_ARM_R, Value: 1, Blend: 'Overwrite' });
    }
    const swapExpJson = {
      Type: 'Live2D Expression',
      FadeInTime: 0.15,
      FadeOutTime: 0.15,
      Parameters: expParams,
    };
    const fileBase = sanitizeFileBaseName(swapPart.id);
    const relExp = `expressions/${fileBase}.exp3.json`;
    addFile(relExp, encodeJson(swapExpJson), true);
    expEntries.push({
      name: `道具·${meta.label || swapPart.nameZh || swapPart.name}`,
      file: relExp,
    });
  }

  // 5. Compile motions/*.motion3.json
  const motionEntries: Array<{ group: string; file: string; fadeIn: number; fadeOut: number }> = [];
  const usedMotionFiles = new Set<string>();
  for (const clip of motions) {
    if (!clip.tracks || clip.tracks.length === 0) continue;
    let fileBase = sanitizeFileBaseName(clip.id);
    let idx = 1;
    while (usedMotionFiles.has(fileBase)) {
      fileBase = `${sanitizeFileBaseName(clip.id)}_${idx++}`;
    }
    usedMotionFiles.add(fileBase);
    const relMot = `motions/${fileBase}.motion3.json`;
    addFile(relMot, encodeJson(compileMotion3Json(clip)), true);
    motionEntries.push({
      group: clip.id.includes('idle') ? 'Idle' : 'TapBody',
      file: relMot,
      fadeIn: clip.fadeIn ?? 0.25,
      fadeOut: clip.fadeOut ?? 0.3,
    });
  }

  // 6. Compile model3.json
  const model3Json = compileModel3Json({
    mocFileName,
    texturePaths,
    physicsFileName,
    expressions: expEntries,
    motions: motionEntries,
    manifest,
  });
  addFile(model3FileName, encodeJson(model3Json), true);

  // 7. Compile VTube Studio .vtube.json
  if (includeVtubeJson) {
    const vtubeJson = compileVtubeJson({
      modelName: manifest.modelName || baseName,
      modelFileBase: baseName,
      model3FileName,
      expressions: expEntries,
    });
    addFile(vtubeFileName, encodeJson(vtubeJson), true);
  }

  // 8. Include a short UTF-8 README_IMPORT.txt explaining VTube Studio & Live2DViewerEX drop-in path
  const readmeText = [
    `${manifest.modelName || baseName} — Live2D Cubism ${version} 导出包`,
    '',
    '1. 导入 VTube Studio：',
    '   解压此 ZIP，将整个文件夹复制到 VTube Studio 的 Live2DModels 目录（如曾导入过旧版，请先删除旧文件夹）：',
    '   - macOS: ~/Library/Application Support/Steam/steamapps/common/VTube Studio/VTube Studio.app/Contents/Resources/Data/StreamingAssets/Live2DModels/',
    '   - Windows: <Steam>/steamapps/common/VTube Studio/VTube Studio_Data/StreamingAssets/Live2DModels/',
    '   首次加载模型时点击 VTube Studio 弹窗中的「自动设置（Auto-Setup）」即可自动绑定面捕、眨眼与呼吸（已内置校准版 13 组 .physics3.json 物理含果冻眼/睫毛/兽耳/二段头发尾巴）。',
    '   提示：若希望静止不动时头发与尾巴也有轻柔微风感，可在 VTS 模型物理设置中将「风（Wind）」调至 10~20。',
    '',
    '2. 导入 Live2DViewerEX：',
    `   解压此 ZIP，在 Live2DViewerEX 中点击「导入模型」并选择文件夹内的 ${model3FileName}。`,
    '',
    `包含内容：${mocResult.stats.artMeshes} 部件网格、${mocResult.stats.deformers} 变形器、${mocResult.stats.parameters} 参数、${expEntries.length} 套表情、${motionEntries.length} 套动作。`,
  ].join('\n');
  addFile('README_IMPORT.txt', UTF8.encode(readmeText), true);

  const zipBytes = zipSync(zipEntries);
  return {
    zipBytes,
    zipFileName: `${baseName}_cubism${version.replace('.', '')}.zip`,
    folderName,
    fileList,
    mocStats: mocResult.stats,
    atlasPageCount: atlasPngs.length,
  };
}

function triggerBrowserDownload(bytes: Uint8Array, fileName: string, mimeType: string): void {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const blob = new Blob([copy.buffer], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = fileName;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  window.setTimeout(() => URL.revokeObjectURL(url), 10000);
}

/**
 * Browser end-to-end export: loads part PNGs, packs MaxRects texture atlas(es),
 * compiles `.moc3` + `.model3.json` + `.physics3.json` + `.exp3.json` + `.motion3.json`
 * + `.vtube.json`, packs into a single `.zip`, and triggers browser download.
 */
export async function exportCubism4ZipInBrowser(
  manifest: RigManifest,
  rigUrl: string,
  options: Cubism4ExportOptions = {}
): Promise<Cubism4BundleResult> {
  options.onProgress?.('加载部件贴图...');
  const images = await loadManifestPartImages(manifest, rigUrl);

  options.onProgress?.('2D 装箱打包贴图图集...');
  const atlasItems = manifest.parts.map((p) => {
    const loaded = images.get(p.id);
    return {
      partId: p.id,
      width: loaded ? loaded.width : Math.max(1, Math.round(p.bounds.w)),
      height: loaded ? loaded.height : Math.max(1, Math.round(p.bounds.h)),
    };
  });
  if (manifest.parts.some((p) => p.id === 'face_base')) {
    atlasItems.push({
      partId: SYNTHETIC_CHEEK_BLUSH_PART_ID,
      width: SYNTHETIC_CHEEK_BLUSH_WIDTH,
      height: SYNTHETIC_CHEEK_BLUSH_HEIGHT,
    });
  }
  const atlasLayout = packTextureAtlasLayout(atlasItems, {
    maxPageSize: options.maxAtlasSize ?? 2048,
    padding: 4,
  });
  const atlasPngs = await renderAtlasPagesToPng(atlasLayout, images);

  options.onProgress?.(`编译 Cubism ${options.version ?? '4.0'} .moc3 与工程配置...`);
  const result = buildCubism4ZipBundle(manifest, atlasLayout, atlasPngs, options);

  options.onProgress?.('开始下载 ZIP...');
  triggerBrowserDownload(result.zipBytes, result.zipFileName, 'application/zip');
  return result;
}

/**
 * Browser end-to-end export: loads part PNGs, builds an 8-bit RGBA layered `.psd`
 * preserving exact draw order, folder groups, opacity, visibility, and clipping masks
 * for Live2D Cubism Editor & Photoshop, and triggers browser download.
 */
export async function exportLayeredPsdInBrowser(
  manifest: RigManifest,
  rigUrl: string,
  options: {
    deformerTree?: DeformerTree | null;
    partStates?: Record<string, { visible: boolean; opacity: number }>;
    onProgress?: (stage: string) => void;
  } = {}
): Promise<{ fileName: string; byteLength: number; layerCount: number }> {
  options.onProgress?.('加载部件贴图...');
  const images = await loadManifestPartImages(manifest, rigUrl);

  options.onProgress?.('提取 RGBA 图层像素...');
  const pixels = extractPartPixelsFromImages(manifest, images);

  options.onProgress?.('编码分层 PSD 文件...');
  const psdBytes = buildLayeredPsdBytes(manifest, pixels, {
    deformerTree: options.deformerTree,
    partStates: options.partStates,
    groupContiguousFolders: true,
  });

  const fileName = `${sanitizeFileBaseName(manifest.modelName || 'nb3_model')}_layers.psd`;
  options.onProgress?.('开始下载 PSD...');
  triggerBrowserDownload(psdBytes, fileName, 'image/vnd.adobe.photoshop');
  return {
    fileName,
    byteLength: psdBytes.byteLength,
    layerCount: pixels.size,
  };
}
