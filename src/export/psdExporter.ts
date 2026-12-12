import { writePsd, type Layer, type PixelData, type Psd } from 'ag-psd';
import type { DeformerTree, Live2DPartMeta, RigManifest } from '../types/live2d';
import type { LoadedPartImage } from './textureAtlas';

export interface PsdPartPixels {
  partId: string;
  width: number;
  height: number;
  /** Tight RGBA8 buffer of length width * height * 4 */
  data: Uint8ClampedArray;
}

export interface PsdExportOptions {
  /** Group Z-contiguous regions into Photoshop / Live2D Cubism folders while strictly preserving draw order (default true) */
  groupContiguousFolders?: boolean;
  /** Optional live DeformerTree so baseDrawOrder edits from LayersPanel are respected */
  deformerTree?: DeformerTree | null;
  /** Optional part visibility / opacity overrides from LayersPanel */
  partStates?: Record<string, { visible: boolean; opacity: number }>;
}

const GROUP_LABELS_ZH: Record<Live2DPartMeta['group'], string> = {
  hair: '头发',
  head: '头部',
  face: '五官表情',
  accessory: '配饰',
  body: '身体与服饰',
};

function sanitizeLayerName(part: Live2DPartMeta): string {
  const zh = (part.nameZh || part.name || part.id).trim();
  return `${zh} [${part.id}]`;
}

/**
 * Alpha-over composites `src` onto `dst` canvas buffer at `(offsetX, offsetY)`
 * so the PSD root composite thumbnail renders accurately in macOS QuickLook,
 * Photoshop, and Live2D Cubism Editor.
 */
function compositeLayerOver(
  dst: Uint8ClampedArray,
  dstW: number,
  dstH: number,
  src: PsdPartPixels,
  offsetX: number,
  offsetY: number,
  opacity: number
): void {
  const sData = src.data;
  const sW = src.width;
  const sH = src.height;
  const x0 = Math.max(0, offsetX);
  const y0 = Math.max(0, offsetY);
  const x1 = Math.min(dstW, offsetX + sW);
  const y1 = Math.min(dstH, offsetY + sH);

  for (let y = y0; y < y1; y++) {
    const sy = y - offsetY;
    for (let x = x0; x < x1; x++) {
      const sx = x - offsetX;
      const si = (sy * sW + sx) * 4;
      const sa = (sData[si + 3] / 255) * opacity;
      if (sa <= 0) continue;

      const di = (y * dstW + x) * 4;
      const da = dst[di + 3] / 255;
      const outA = sa + da * (1 - sa);
      if (outA <= 1e-6) continue;

      const invOutA = 1 / outA;
      dst[di] = Math.round((sData[si] * sa + dst[di] * da * (1 - sa)) * invOutA);
      dst[di + 1] = Math.round((sData[si + 1] * sa + dst[di + 1] * da * (1 - sa)) * invOutA);
      dst[di + 2] = Math.round((sData[si + 2] * sa + dst[di + 2] * da * (1 - sa)) * invOutA);
      dst[di + 3] = Math.round(outA * 255);
    }
  }
}

/**
 * Extracts raw RGBA pixel buffers for each manifest part from loaded HTMLImageElements
 * at each part's exact `bounds.w x bounds.h` canvas dimensions.
 */
export function extractPartPixelsFromImages(
  manifest: RigManifest,
  images: Map<string, LoadedPartImage>
): Map<string, PsdPartPixels> {
  const out = new Map<string, PsdPartPixels>();
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) {
    throw new Error('无法创建 2D Canvas 上下文来提取 PSD 图层像素');
  }

  for (const part of manifest.parts) {
    const loaded = images.get(part.id);
    if (!loaded) continue;
    const w = Math.max(1, Math.round(part.bounds.w));
    const h = Math.max(1, Math.round(part.bounds.h));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    } else {
      ctx.clearRect(0, 0, w, h);
    }
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(loaded.image, 0, 0, w, h);
    const imgData = ctx.getImageData(0, 0, w, h);
    out.set(part.id, {
      partId: part.id,
      width: w,
      height: h,
      data: new Uint8ClampedArray(imgData.data),
    });
  }

  return out;
}

/**
 * Compiles a standard 8-bit RGBA layered Photoshop `.psd` buffer compatible with
 * Live2D Cubism Editor & Adobe Photoshop.
 *
 * Pure pixel-buffer API (works in both browser and Node.js tests without DOM).
 */
export function buildLayeredPsdBytes(
  manifest: RigManifest,
  partPixels: Map<string, PsdPartPixels>,
  options: PsdExportOptions = {}
): Uint8Array {
  const width = Math.max(1, Math.round(manifest.canvasWidth));
  const height = Math.max(1, Math.round(manifest.canvasHeight));
  const groupContiguous = options.groupContiguousFolders ?? true;

  // Resolve effective draw order from DeformerTree if present, otherwise zIndex
  const drawOrderByPart = new Map<string, number>();
  if (options.deformerTree) {
    for (const am of options.deformerTree.artMeshes) {
      drawOrderByPart.set(am.partId, am.baseDrawOrder);
    }
  }

  // Sort strictly bottom-to-top (Photoshop / ag-psd order: index 0 = bottom-most layer)
  const orderedParts = manifest.parts
    .map((part, idx) => ({
      part,
      order: drawOrderByPart.get(part.id) ?? part.zIndex * 10,
      idx,
    }))
    .sort((a, b) => a.order - b.order || a.idx - b.idx)
    .map((entry) => entry.part);

  const compositeBuf = new Uint8ClampedArray(width * height * 4);

  // Build flat layer list first, preserving exact global draw order
  const flatLayers: Array<{ part: Live2DPartMeta; layer: Layer }> = [];

  for (let i = 0; i < orderedParts.length; i++) {
    const part = orderedParts[i];
    const pix = partPixels.get(part.id);
    if (!pix) continue;

    const override = options.partStates?.[part.id];
    const visible = override ? override.visible : part.visible;
    const opacity = Math.max(0, Math.min(1, override ? override.opacity : part.opacity));
    const left = Math.round(part.bounds.x);
    const top = Math.round(part.bounds.y);

    // Only set Photoshop clipping mask flag if the layer directly below is the declared clipBy mask
    const prevPart = flatLayers.length > 0 ? flatLayers[flatLayers.length - 1].part : null;
    const canClipDirectly = Boolean(part.clipBy && prevPart && prevPart.id === part.clipBy);

    const imageData: PixelData = {
      width: pix.width,
      height: pix.height,
      data: pix.data,
    };

    const layer: Layer = {
      name: sanitizeLayerName(part),
      left,
      top,
      right: left + pix.width,
      bottom: top + pix.height,
      opacity,
      hidden: !visible,
      clipping: canClipDirectly,
      blendMode: 'normal',
      imageData,
    };

    flatLayers.push({ part, layer });

    if (visible && opacity > 0) {
      compositeLayerOver(compositeBuf, width, height, pix, left, top, opacity);
    }
  }

  // Optionally group strictly Z-contiguous runs of the same part.group into folders
  // so Cubism Editor shows tidy folders WITHOUT ever altering global draw order.
  let rootChildren: Layer[];
  if (!groupContiguous || flatLayers.length === 0) {
    rootChildren = flatLayers.map((x) => x.layer);
  } else {
    rootChildren = [];
    const seenGroupCount: Record<string, number> = {};
    let i = 0;
    while (i < flatLayers.length) {
      const grp = flatLayers[i].part.group;
      let j = i + 1;
      while (j < flatLayers.length && flatLayers[j].part.group === grp) {
        j++;
      }
      const run = flatLayers.slice(i, j);
      if (run.length === 1) {
        rootChildren.push(run[0].layer);
      } else {
        seenGroupCount[grp] = (seenGroupCount[grp] ?? 0) + 1;
        const suffix = seenGroupCount[grp] > 1 ? ` ${seenGroupCount[grp]}` : '';
        rootChildren.push({
          name: `${GROUP_LABELS_ZH[grp] ?? grp}${suffix}`,
          opened: true,
          children: run.map((x) => x.layer),
        });
      }
      i = j;
    }
  }

  const psd: Psd = {
    width,
    height,
    channels: 4,
    bitsPerChannel: 8,
    colorMode: 3, // RGB
    imageData: {
      width,
      height,
      data: compositeBuf,
    },
    children: rootChildren,
  };

  const ab = writePsd(psd, {
    generateThumbnail: false,
    trimImageData: false,
    noBackground: true,
  });
  return new Uint8Array(ab);
}
