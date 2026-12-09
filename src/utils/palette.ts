/**
 * Samples 5 representative dominant hex color swatches from a model's master_front.png
 * (matching cheolhwi.space's "Palette sampled from the image" swatch strip).
 */

export async function samplePaletteFromImage(url: string, count = 5): Promise<string[]> {
  return new Promise((resolve) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      try {
        const w = 96;
        const h = Math.max(1, Math.round((img.height / Math.max(1, img.width)) * w));
        const canvas = document.createElement('canvas');
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext('2d');
        if (!ctx) return resolve([]);
        ctx.drawImage(img, 0, 0, w, h);
        const data = ctx.getImageData(0, 0, w, h).data;

        // Quantize opaque pixels into 24-step color buckets
        const buckets = new Map<string, { r: number; g: number; b: number; n: number }>();
        for (let i = 0; i < data.length; i += 4) {
          if (data[i + 3] < 200) continue;
          const r = data[i];
          const g = data[i + 1];
          const b = data[i + 2];
          // Skip near-pure white speculars to surface richer character palette hues
          if (r > 246 && g > 246 && b > 246) continue;
          const key = `${Math.floor(r / 24)}-${Math.floor(g / 24)}-${Math.floor(b / 24)}`;
          const entry = buckets.get(key);
          if (entry) {
            entry.r += r;
            entry.g += g;
            entry.b += b;
            entry.n += 1;
          } else {
            buckets.set(key, { r, g, b, n: 1 });
          }
        }

        const sorted = Array.from(buckets.values())
          .sort((a, b) => b.n - a.n)
          .map((c) => [Math.round(c.r / c.n), Math.round(c.g / c.n), Math.round(c.b / c.n)] as [number, number, number]);

        // Pick distinct swatches separated by minimum Euclidean RGB distance
        const picked: [number, number, number][] = [];
        for (const col of sorted) {
          if (picked.length >= count) break;
          const tooClose = picked.some(
            (p) => Math.hypot(p[0] - col[0], p[1] - col[1], p[2] - col[2]) < 52
          );
          if (!tooClose) picked.push(col);
        }

        const toHex = (c: [number, number, number]) =>
          c.map((v) => v.toString(16).padStart(2, '0')).join('').toUpperCase();
        resolve(picked.map(toHex));
      } catch {
        resolve([]);
      }
    };
    img.onerror = () => resolve([]);
    img.src = url;
  });
}
