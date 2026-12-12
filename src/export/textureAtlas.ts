import type { Live2DPartMeta, RigManifest } from '../types/live2d';

/** Synthetic soft rosy cheek-blush sprite packed into the atlas when `face_base` exists. */
export const SYNTHETIC_CHEEK_BLUSH_PART_ID = '__nb3_cheek_blush__';
export const SYNTHETIC_CHEEK_BLUSH_WIDTH = 96;
export const SYNTHETIC_CHEEK_BLUSH_HEIGHT = 96;

export interface AtlasPlacement {
  partId: string;
  pageIndex: number;
  /** Top-left X in atlas page pixels (excluding padding) */
  x: number;
  /** Top-left Y in atlas page pixels (excluding padding) */
  y: number;
  /** Drawn width in atlas page pixels */
  w: number;
  /** Drawn height in atlas page pixels */
  h: number;
  /** Source part pixel width */
  srcW: number;
  /** Source part pixel height */
  srcH: number;
}

export interface AtlasPageLayout {
  pageIndex: number;
  width: number;
  height: number;
  placements: AtlasPlacement[];
}

export interface AtlasLayout {
  pages: AtlasPageLayout[];
  byPartId: Record<string, AtlasPlacement>;
  maxPageSize: number;
  padding: number;
}

export interface AtlasPackInputItem {
  partId: string;
  width: number;
  height: number;
}

export interface AtlasPackOptions {
  /** Maximum square power-of-2 page dimension (default 2048; supports 1024/2048/4096) */
  maxPageSize?: number;
  /** Transparent gutter padding around each sprite in pixels to avoid bilinear bleed (default 4) */
  padding?: number;
}

interface FreeRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

function nextPowerOf2(n: number): number {
  let p = 256;
  while (p < n) p <<= 1;
  return p;
}

function intersects(a: FreeRect, b: FreeRect): boolean {
  return a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y;
}

function isContainedIn(a: FreeRect, b: FreeRect): boolean {
  return a.x >= b.x && a.y >= b.y && a.x + a.w <= b.x + b.w && a.y + a.h <= b.y + b.h;
}

/**
 * Deterministic MaxRects Best-Short-Side-Fit (BSSF) 2D bin-packer on a single
 * fixed-size page.
 */
class MaxRectsPagePacker {
  public readonly width: number;
  public readonly height: number;
  private freeRects: FreeRect[];

  constructor(width: number, height: number) {
    this.width = width;
    this.height = height;
    this.freeRects = [{ x: 0, y: 0, w: width, h: height }];
  }

  public insert(w: number, h: number): { x: number; y: number } | null {
    let bestShortSide = Number.POSITIVE_INFINITY;
    let bestLongSide = Number.POSITIVE_INFINITY;
    let bestX = -1;
    let bestY = -1;

    for (let i = 0; i < this.freeRects.length; i++) {
      const r = this.freeRects[i];
      if (r.w >= w && r.h >= h) {
        const leftoverH = Math.abs(r.w - w);
        const leftoverV = Math.abs(r.h - h);
        const shortSide = Math.min(leftoverH, leftoverV);
        const longSide = Math.max(leftoverH, leftoverV);
        if (
          shortSide < bestShortSide ||
          (shortSide === bestShortSide && longSide < bestLongSide)
        ) {
          bestShortSide = shortSide;
          bestLongSide = longSide;
          bestX = r.x;
          bestY = r.y;
        }
      }
    }

    if (bestX < 0) return null;

    const placed: FreeRect = { x: bestX, y: bestY, w, h };
    const nextFree: FreeRect[] = [];

    for (let i = 0; i < this.freeRects.length; i++) {
      const free = this.freeRects[i];
      if (!intersects(free, placed)) {
        nextFree.push(free);
        continue;
      }
      if (placed.x > free.x && placed.x < free.x + free.w) {
        nextFree.push({ x: free.x, y: free.y, w: placed.x - free.x, h: free.h });
      }
      if (placed.x + placed.w < free.x + free.w) {
        nextFree.push({
          x: placed.x + placed.w,
          y: free.y,
          w: free.x + free.w - (placed.x + placed.w),
          h: free.h,
        });
      }
      if (placed.y > free.y && placed.y < free.y + free.h) {
        nextFree.push({ x: free.x, y: free.y, w: free.w, h: placed.y - free.y });
      }
      if (placed.y + placed.h < free.y + free.h) {
        nextFree.push({
          x: free.x,
          y: placed.y + placed.h,
          w: free.w,
          h: free.y + free.h - (placed.y + placed.h),
        });
      }
    }

    // Prune redundant free rectangles contained within larger ones
    const pruned: FreeRect[] = [];
    for (let i = 0; i < nextFree.length; i++) {
      const a = nextFree[i];
      if (a.w <= 0 || a.h <= 0) continue;
      let redundant = false;
      for (let j = 0; j < nextFree.length; j++) {
        if (i === j) continue;
        const b = nextFree[j];
        if (isContainedIn(a, b)) {
          if (a.x !== b.x || a.y !== b.y || a.w !== b.w || a.h !== b.h || j < i) {
            redundant = true;
            break;
          }
        }
      }
      if (!redundant) pruned.push(a);
    }

    this.freeRects = pruned;
    return { x: bestX, y: bestY };
  }
}

function tryPackSinglePage(
  items: ReadonlyArray<{ partId: string; w: number; h: number; srcW: number; srcH: number }>,
  pageSize: number,
  padding: number,
  pageIndex: number
): AtlasPageLayout | null {
  const packer = new MaxRectsPagePacker(pageSize, pageSize);
  const placements: AtlasPlacement[] = [];
  for (let i = 0; i < items.length; i++) {
    const item = items[i];
    const pos = packer.insert(item.w + padding * 2, item.h + padding * 2);
    if (!pos) return null;
    placements.push({
      partId: item.partId,
      pageIndex,
      x: pos.x + padding,
      y: pos.y + padding,
      w: item.w,
      h: item.h,
      srcW: item.srcW,
      srcH: item.srcH,
    });
  }
  return {
    pageIndex,
    width: pageSize,
    height: pageSize,
    placements,
  };
}

/**
 * Packs all part textures into the smallest power-of-2 texture atlas pages
 * (capped at `maxPageSize`, default 2048x2048). Pure geometry layout — runs
 * identically in Node.js tests and browser runtime.
 */
export function packTextureAtlasLayout(
  items: ReadonlyArray<AtlasPackInputItem>,
  options: AtlasPackOptions = {}
): AtlasLayout {
  const maxPageSize = Math.max(512, nextPowerOf2(options.maxPageSize ?? 2048));
  const padding = Math.max(0, Math.floor(options.padding ?? 4));
  const usableMax = Math.max(64, maxPageSize - padding * 2);

  // Normalize sizes (downscale only if a single part exceeds max page capacity)
  const normalized = items.map((it) => {
    const srcW = Math.max(1, Math.round(it.width));
    const srcH = Math.max(1, Math.round(it.height));
    const scale = Math.min(1, usableMax / srcW, usableMax / srcH);
    const w = Math.max(1, Math.round(srcW * scale));
    const h = Math.max(1, Math.round(srcH * scale));
    return { partId: it.partId, w, h, srcW, srcH };
  });

  // Sort tallest/largest first for high packing density
  normalized.sort((a, b) => Math.max(b.w, b.h) - Math.max(a.w, a.h) || b.w * b.h - a.w * a.h);

  const pages: AtlasPageLayout[] = [];
  const byPartId: Record<string, AtlasPlacement> = {};

  // Fast path: try fitting everything onto a single smallest power-of-2 page
  const totalArea = normalized.reduce((acc, it) => acc + (it.w + padding * 2) * (it.h + padding * 2), 0);
  const minSide = Math.max(
    512,
    nextPowerOf2(Math.ceil(Math.sqrt(totalArea))),
    nextPowerOf2(
      normalized.reduce((m, it) => Math.max(m, it.w + padding * 2, it.h + padding * 2), 1)
    )
  );

  for (let size = Math.min(minSide, maxPageSize); size <= maxPageSize; size <<= 1) {
    const single = tryPackSinglePage(normalized, size, padding, 0);
    if (single) {
      pages.push(single);
      for (const p of single.placements) byPartId[p.partId] = p;
      return { pages, byPartId, maxPageSize, padding };
    }
    if (size === maxPageSize) break;
  }

  // Multi-page fallback at maxPageSize
  let remaining = normalized;
  while (remaining.length > 0) {
    const pageIndex = pages.length;
    const packer = new MaxRectsPagePacker(maxPageSize, maxPageSize);
    const placements: AtlasPlacement[] = [];
    const nextRemaining: typeof normalized = [];

    for (const item of remaining) {
      const pos = packer.insert(item.w + padding * 2, item.h + padding * 2);
      if (pos) {
        const placement: AtlasPlacement = {
          partId: item.partId,
          pageIndex,
          x: pos.x + padding,
          y: pos.y + padding,
          w: item.w,
          h: item.h,
          srcW: item.srcW,
          srcH: item.srcH,
        };
        placements.push(placement);
        byPartId[item.partId] = placement;
      } else {
        nextRemaining.push(item);
      }
    }

    if (placements.length === 0) {
      throw new Error(`Texture atlas packing failed for part ${remaining[0].partId}`);
    }

    // Shrink the final page to the smallest power-of-2 that fits its placements
    let pageSize = maxPageSize;
    if (nextRemaining.length === 0) {
      const subset = placements.map((p) => ({
        partId: p.partId,
        w: p.w,
        h: p.h,
        srcW: p.srcW,
        srcH: p.srcH,
      }));
      for (let s = 512; s < maxPageSize; s <<= 1) {
        const shrunk = tryPackSinglePage(subset, s, padding, pageIndex);
        if (shrunk) {
          pages.push(shrunk);
          for (const p of shrunk.placements) byPartId[p.partId] = p;
          pageSize = s;
          break;
        }
      }
    }

    if (pages.length === pageIndex) {
      pages.push({ pageIndex, width: pageSize, height: pageSize, placements });
    }
    remaining = nextRemaining;
  }

  return { pages, byPartId, maxPageSize, padding };
}

/**
 * Convenience helper packing a `RigManifest`'s parts directly from their declared `bounds`.
 */
export function packManifestAtlasLayout(
  manifest: RigManifest,
  options: AtlasPackOptions = {}
): AtlasLayout {
  const items: AtlasPackInputItem[] = manifest.parts.map((p: Live2DPartMeta) => ({
    partId: p.id,
    width: Math.max(1, Math.round(p.bounds.w)),
    height: Math.max(1, Math.round(p.bounds.h)),
  }));
  if (manifest.parts.some((p) => p.id === 'face_base')) {
    items.push({
      partId: SYNTHETIC_CHEEK_BLUSH_PART_ID,
      width: SYNTHETIC_CHEEK_BLUSH_WIDTH,
      height: SYNTHETIC_CHEEK_BLUSH_HEIGHT,
    });
  }
  return packTextureAtlasLayout(items, options);
}

/**
 * Maps a local part UV `(u, v)` with top-left origin (`u in [0,1]`, `v in [0,1]`,
 * `v=0` at top of PNG, `v=1` at bottom of PNG) into `.moc3` internal UV space.
 *
 * Note: Like `.moc3` internal positions (Y-down), `.moc3` stores UVs top-down
 * (`v=0` at top of PNG, `v=1` at bottom of PNG); `Live2DCubismCore` automatically
 * flips `v -> 1 - v` on output (`csmGetDrawableVertexUvs`) to match OpenGL/Unity
 * bottom-up texture coordinates used by VTube Studio and Live2DViewerEX.
 */
export function mapPartUvToCubismAtlasUv(
  uLocal: number,
  vLocalTopDown: number,
  placement: AtlasPlacement,
  pageWidth: number,
  pageHeight: number
): [number, number] {
  const uAtlas = (placement.x + uLocal * placement.w) / pageWidth;
  const vTopDown = (placement.y + vLocalTopDown * placement.h) / pageHeight;
  return [uAtlas, vTopDown];
}

export interface LoadedPartImage {
  partId: string;
  image: HTMLImageElement;
  width: number;
  height: number;
}

/**
 * Loads all part PNGs referenced by `manifest.parts` in parallel in the browser.
 */
export async function loadManifestPartImages(
  manifest: RigManifest,
  rigUrl: string
): Promise<Map<string, LoadedPartImage>> {
  const baseHref =
    typeof window !== 'undefined' && window.location?.href
      ? new URL(rigUrl, window.location.href).href
      : rigUrl;

  const entries = await Promise.all(
    manifest.parts.map(
      (part) =>
        new Promise<LoadedPartImage>((resolve, reject) => {
          const img = new Image();
          img.crossOrigin = 'anonymous';
          img.onload = () => {
            resolve({
              partId: part.id,
              image: img,
              width: img.naturalWidth || Math.max(1, Math.round(part.bounds.w)),
              height: img.naturalHeight || Math.max(1, Math.round(part.bounds.h)),
            });
          };
          img.onerror = () => {
            reject(new Error(`加载部件贴图失败: ${part.id} (${part.src})`));
          };
          // Relative paths like "./model/parts/tail.png" are relative to app root in this studio
          if (/^(https?:|data:|blob:|\/)/i.test(part.src)) {
            img.src = part.src;
          } else if (typeof window !== 'undefined' && window.location?.href) {
            img.src = new URL(part.src, window.location.href).href;
          } else {
            img.src = new URL(part.src, baseHref).href;
          }
        })
    )
  );

  const map = new Map<string, LoadedPartImage>();
  for (const e of entries) map.set(e.partId, e);
  return map;
}

/**
 * Renders packed texture atlas pages to PNG `Uint8Array` buffers in the browser.
 */
export async function renderAtlasPagesToPng(
  layout: AtlasLayout,
  images: Map<string, LoadedPartImage>
): Promise<Array<{ fileName: string; bytes: Uint8Array }>> {
  const results: Array<{ fileName: string; bytes: Uint8Array }> = [];

  for (const page of layout.pages) {
    const canvas = document.createElement('canvas');
    canvas.width = page.width;
    canvas.height = page.height;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      throw new Error('无法创建 2D Canvas 上下文来生成贴图图集');
    }
    ctx.clearRect(0, 0, page.width, page.height);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';

    for (const pl of page.placements) {
      if (pl.partId === SYNTHETIC_CHEEK_BLUSH_PART_ID) {
        // Synthesize soft dual-cheek rosy blush matching webglRenderer.ts (left=(0.24,0.71), right=(0.76,0.71))
        const drawCheek = (uCenter: number, vCenter: number) => {
          const cx = pl.x + uCenter * pl.w;
          const cy = pl.y + vCenter * pl.h;
          const rx = 0.24 * pl.w;
          const ry = (0.24 / 1.55) * pl.h;
          ctx.save();
          ctx.translate(cx, cy);
          ctx.scale(1, ry / Math.max(1, rx));
          const grad = ctx.createRadialGradient(0, 0, 0, 0, 0, rx);
          grad.addColorStop(0, 'rgba(255, 117, 143, 0.44)');
          grad.addColorStop(0.55, 'rgba(255, 117, 143, 0.22)');
          grad.addColorStop(1, 'rgba(255, 117, 143, 0.0)');
          ctx.fillStyle = grad;
          ctx.beginPath();
          ctx.arc(0, 0, rx, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();
        };
        drawCheek(0.24, 0.71);
        drawCheek(0.76, 0.71);
        continue;
      }
      const loaded = images.get(pl.partId);
      if (!loaded) continue;
      ctx.drawImage(loaded.image, pl.x, pl.y, pl.w, pl.h);
    }

    const blob = await new Promise<Blob>((resolve, reject) => {
      canvas.toBlob((b) => {
        if (b) resolve(b);
        else reject(new Error(`图集 texture_${String(page.pageIndex).padStart(2, '0')}.png 编码失败`));
      }, 'image/png');
    });

    const bytes = new Uint8Array(await blob.arrayBuffer());
    results.push({
      fileName: `texture_${String(page.pageIndex).padStart(2, '0')}.png`,
      bytes,
    });
  }

  return results;
}
