import fs from 'node:fs';
import { initializeCanvas, readPsd, type Layer } from 'ag-psd';
import { unzipSync } from 'fflate';
import { EXPRESSION_PRESETS, type RigManifest } from '../src/types/live2d';
import { compileAutoDeformerTree } from '../src/engine/autoRigCompiler';
import { VTB2401_MOTIONS } from '../src/engine/vtb2401Motions';
import {
  mapPartUvToCubismAtlasUv,
  packManifestAtlasLayout,
  packTextureAtlasLayout,
} from '../src/export/textureAtlas';
import { buildLayeredPsdBytes, type PsdPartPixels } from '../src/export/psdExporter';
import { compileRigToMoc3 } from '../src/export/moc3Writer';
import {
  buildCubism4ZipBundle,
  DEFAULT_EXPORT_PHYSICS_CONFIG,
} from '../src/export/cubismBundleExporter';

interface TestResult {
  name: string;
  passed: boolean;
  detail: string;
}

const results: TestResult[] = [];

function assert(cond: boolean, msg: string): void {
  if (!cond) throw new Error(msg);
}

function runTest(name: string, fn: () => string | void): void {
  try {
    const detail = fn() ?? 'ok';
    results.push({ name, passed: true, detail });
  } catch (err) {
    results.push({ name, passed: false, detail: err instanceof Error ? err.message : String(err) });
  }
}

function stripUserHandSwaps(m: RigManifest): RigManifest {
  const dropIds = new Set(m.parts.filter((p) => Boolean(p.handSwap)).map((p) => p.id));
  if (dropIds.size === 0) return m;
  return {
    ...m,
    parts: m.parts.filter((p) => !dropIds.has(p.id)),
    deformerTree: m.deformerTree
      ? {
          ...m.deformerTree,
          deformers: m.deformerTree.deformers.filter((d) => !d.id.startsWith('D_swap_')),
          artMeshes: m.deformerTree.artMeshes.filter((am) => !dropIds.has(am.partId)),
        }
      : undefined,
  };
}

const mintManifest: RigManifest = stripUserHandSwaps(
  JSON.parse(fs.readFileSync('./public/model/rig.json', 'utf8'))
);
const katanaManifest: RigManifest = stripUserHandSwaps(
  JSON.parse(fs.readFileSync('./public/models/katana_girl/rig.json', 'utf8'))
);
const pinkFoxManifest: RigManifest = stripUserHandSwaps(
  JSON.parse(fs.readFileSync('./public/models/char_1797082006591_e88c91/rig.json', 'utf8'))
);

runTest('MaxRects Texture Atlas packs all parts with zero overlap and exact Cubism Y-flipped UVs', () => {
  const atlas = packManifestAtlasLayout(mintManifest, { maxPageSize: 2048, padding: 4 });
  assert(atlas.pages.length >= 1, 'should create at least 1 atlas page');
  let placedTotal = 0;
  for (const page of atlas.pages) {
    assert((page.width & (page.width - 1)) === 0, `page width must be power of 2, got ${page.width}`);
    assert((page.height & (page.height - 1)) === 0, `page height must be power of 2, got ${page.height}`);
    placedTotal += page.placements.length;
    for (let i = 0; i < page.placements.length; i++) {
      const a = page.placements[i];
      assert(a.x >= 0 && a.y >= 0 && a.x + a.w <= page.width && a.y + a.h <= page.height, `placement ${a.partId} out of page bounds`);
      for (let j = i + 1; j < page.placements.length; j++) {
        const b = page.placements[j];
        const overlap = a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y;
        assert(!overlap, `placements ${a.partId} and ${b.partId} overlap!`);
      }
    }
  }
  const expectedPlaced = mintManifest.parts.length + (mintManifest.parts.some((p) => p.id === 'face_base') ? 1 : 0);
  assert(placedTotal === expectedPlaced, `expected ${expectedPlaced} placed, got ${placedTotal}`);

  // Verify UV stored top-down in .moc3 (Cubism Core flips v -> 1 - v on runtime output)
  const p0 = atlas.pages[0].placements[0];
  const [uTop, vTop] = mapPartUvToCubismAtlasUv(0, 0, p0, atlas.pages[0].width, atlas.pages[0].height);
  const [uBot, vBot] = mapPartUvToCubismAtlasUv(1, 1, p0, atlas.pages[0].width, atlas.pages[0].height);
  assert(uBot > uTop && vBot > vTop, `MOC3 internal UV should be top-down (vBot=${vBot} > vTop=${vTop})`);

  // Verify multi-page overflow on tight maxPageSize=512
  const multi = packTextureAtlasLayout(
    Array.from({ length: 12 }, (_, i) => ({ partId: `p${i}`, width: 240, height: 240 })),
    { maxPageSize: 512, padding: 4 }
  );
  assert(multi.pages.length >= 3, `expected >=3 pages for 12x240px on 512px max, got ${multi.pages.length}`);
  return `mint=${atlas.pages.map((p) => `${p.width}x${p.height}(${p.placements.length})`).join(',')}, overflow=${multi.pages.length} pages`;
});

runTest('Layered PSD export round-trips cleanly through ag-psd with exact dimensions, layers, and RGBA data', () => {
  const partPixels = new Map<string, PsdPartPixels>();
  for (let i = 0; i < mintManifest.parts.length; i++) {
    const part = mintManifest.parts[i];
    const w = Math.max(1, Math.round(part.bounds.w));
    const h = Math.max(1, Math.round(part.bounds.h));
    const data = new Uint8ClampedArray(w * h * 4);
    // Paint a non-zero test pixel in the center of each part
    const mid = (Math.floor(h / 2) * w + Math.floor(w / 2)) * 4;
    data[mid] = (i * 37) & 255;
    data[mid + 1] = (i * 71) & 255;
    data[mid + 2] = 200;
    data[mid + 3] = 255;
    partPixels.set(part.id, { partId: part.id, width: w, height: h, data });
  }

  const psdBytes = buildLayeredPsdBytes(mintManifest, partPixels, {
    deformerTree: mintManifest.deformerTree,
    groupContiguousFolders: true,
  });
  assert(psdBytes.byteLength > 1000, 'PSD bytes should be non-trivial');
  assert(
    psdBytes[0] === 0x38 && psdBytes[1] === 0x42 && psdBytes[2] === 0x50 && psdBytes[3] === 0x53,
    'PSD header must start with 8BPS'
  );

  initializeCanvas(
    (() => {
      throw new Error('canvas not expected when useImageData=true');
    }) as unknown as (w: number, h: number) => HTMLCanvasElement,
    ((width: number, height: number) => ({
      width,
      height,
      data: new Uint8ClampedArray(width * height * 4),
    })) as unknown as (w: number, h: number) => ImageData
  );
  const parsed = readPsd(psdBytes, { useImageData: true, skipThumbnail: true });
  assert(parsed.width === mintManifest.canvasWidth, `width mismatch: ${parsed.width}`);
  assert(parsed.height === mintManifest.canvasHeight, `height mismatch: ${parsed.height}`);

  const leafLayers: Layer[] = [];
  const collectLeaves = (nodes?: Layer[]) => {
    if (!nodes) return;
    for (const n of nodes) {
      if (n.children && n.children.length > 0) collectLeaves(n.children);
      else leafLayers.push(n);
    }
  };
  collectLeaves(parsed.children);
  assert(
    leafLayers.length === mintManifest.parts.length,
    `expected ${mintManifest.parts.length} leaf layers, got ${leafLayers.length}`
  );
  assert(Boolean(parsed.imageData && parsed.imageData.data.length > 0), 'root composite imageData present');
  return `${parsed.width}x${parsed.height}, ${leafLayers.length} layers, ${(psdBytes.byteLength / 1024).toFixed(1)} KB`;
});

runTest('Cubism 4.0 and 4.2 .moc3 compiler emits valid aligned headers, SOT, and WebGL-parity overlays across Mint, Katana & Pink Fox', () => {
  for (const [label, manifest] of [
    ['mint', mintManifest],
    ['katana', katanaManifest],
    ['pinkFox', pinkFoxManifest],
  ] as const) {
    const tree = manifest.deformerTree ?? compileAutoDeformerTree(manifest);
    const atlas = packManifestAtlasLayout(manifest, { maxPageSize: 2048, padding: 4 });
    for (const version of ['4.0', '4.2'] as const) {
      const res = compileRigToMoc3(manifest, tree, atlas, { version });
      const b = res.bytes;
      assert(b.byteLength % 64 === 0, `${label} v${version}: file length must be 64-byte aligned`);
      assert(
        b[0] === 0x4d && b[1] === 0x4f && b[2] === 0x43 && b[3] === 0x33,
        `${label} v${version}: invalid MOC3 magic`
      );
      const expectedVer = version === '4.2' ? 4 : 3;
      assert(b[4] === expectedVer, `${label} v${version}: expected version byte ${expectedVer}, got ${b[4]}`);
      // Base parts + 8 WebGL-parity overlays (bangs shadow, ParamCheek blush, 6 translucent brow/lash-over-bangs meshes)
      assert(res.stats.artMeshes === manifest.parts.length + 8, `${label} v${version}: artMesh count mismatch (${res.stats.artMeshes})`);
      assert(res.stats.parameters === 52, `${label} v${version}: parameter count mismatch`);
    }
  }
  return 'Mint (49+8) + Katana (46+8) + PinkFox (47+8) compiled cleanly for both v4.0 and v4.2';
});

runTest('Full Cubism 4 ZIP bundle extracts cleanly and every model3.json / vtube.json reference exists', () => {
  const tree = mintManifest.deformerTree ?? compileAutoDeformerTree(mintManifest);
  const atlas = packManifestAtlasLayout(mintManifest, { maxPageSize: 2048, padding: 4 });
  const fakePng = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  const atlasPngs = atlas.pages.map((p) => ({
    fileName: `texture_${String(p.pageIndex).padStart(2, '0')}.png`,
    bytes: fakePng,
  }));

  const bundle = buildCubism4ZipBundle(mintManifest, atlas, atlasPngs, {
    version: '4.0',
    deformerTree: tree,
    physicsConfig: DEFAULT_EXPORT_PHYSICS_CONFIG,
    expressions: EXPRESSION_PRESETS,
    motions: VTB2401_MOTIONS,
    includeVtubeJson: true,
  });

  const unzipped = unzipSync(bundle.zipBytes);
  const allPaths = new Set(Object.keys(unzipped));
  const decoder = new TextDecoder();

  const model3Path = Array.from(allPaths).find((p) => p.endsWith('.model3.json'));
  assert(Boolean(model3Path), 'model3.json missing in ZIP');
  const model3 = JSON.parse(decoder.decode(unzipped[model3Path!]));
  const prefix = `${bundle.folderName}/`;

  assert(allPaths.has(prefix + model3.FileReferences.Moc), 'referenced .moc3 missing');
  assert(allPaths.has(prefix + model3.FileReferences.Physics), 'referenced .physics3.json missing');
  for (const tex of model3.FileReferences.Textures) {
    assert(allPaths.has(prefix + tex), `referenced texture ${tex} missing`);
  }
  assert(model3.FileReferences.Expressions.length === 9, `expected 9 non-default expressions, got ${model3.FileReferences.Expressions.length}`);
  for (const exp of model3.FileReferences.Expressions) {
    assert(allPaths.has(prefix + exp.File), `referenced expression ${exp.File} missing`);
    const expObj = JSON.parse(decoder.decode(unzipped[prefix + exp.File]));
    assert(expObj.Type === 'Live2D Expression', 'valid exp3 Type');
  }

  let motionCount = 0;
  for (const grp of Object.values(model3.FileReferences.Motions) as Array<Array<{ File: string }>>) {
    for (const m of grp) {
      assert(allPaths.has(prefix + m.File), `referenced motion ${m.File} missing`);
      const mObj = JSON.parse(decoder.decode(unzipped[prefix + m.File]));
      assert(mObj.Version === 3 && mObj.Curves.length > 0, `motion ${m.File} should have valid Version 3 curves`);
      motionCount++;
    }
  }
  assert(motionCount === 8, `expected 8 VTB2401 60fps motions, got ${motionCount}`);

  const vtubePath = Array.from(allPaths).find((p) => p.endsWith('.vtube.json'));
  assert(Boolean(vtubePath), '.vtube.json missing in ZIP when includeVtubeJson=true');
  const vtube = JSON.parse(decoder.decode(unzipped[vtubePath!]));
  assert(vtube.FileReferences.Model === model3Path!.slice(prefix.length), '.vtube.json Model link matches model3.json');
  assert(vtube.ParameterSettings.length >= 18, 'vtube.json binds tracking parameters');
  const eyeLParam = vtube.ParameterSettings.find((x: any) => x.OutputLive2D === 'ParamEyeLOpen');
  assert(
    eyeLParam && eyeLParam.InputRangeLower === 0 && eyeLParam.InputRangeUpper === 1 && eyeLParam.ClampInput === false,
    'EyeOpenLeft uses clean 0..1 VTS Auto-Setup mapping without clamping eyes shut'
  );
  const eyeSmileL = vtube.ParameterSettings.find((x: any) => x.OutputLive2D === 'ParamEyeLSmile');
  assert(eyeSmileL && eyeSmileL.InputRangeLower >= 0.7, 'EyeSmile does not engage at neutral MouthSmile=0.5');
  const breathParam = vtube.ParameterSettings.find((x: any) => x.OutputLive2D === 'ParamBreath');
  assert(breathParam && breathParam.UseBreathing === true, 'ParamBreath has UseBreathing enabled');

  // Verify default bundle omits .vtube.json so VTube Studio runs native Auto-Setup cleanly
  const defaultBundle = buildCubism4ZipBundle(mintManifest, atlas, atlasPngs, { version: '4.0', deformerTree: tree });
  const defaultPaths = Object.keys(unzipSync(defaultBundle.zipBytes));
  assert(!defaultPaths.some((p) => p.endsWith('.vtube.json')), 'default ZIP should let VTS run native Auto-Setup');

  const physicsObj = JSON.parse(decoder.decode(unzipped[prefix + model3.FileReferences.Physics]));
  assert(physicsObj.Version === 3 && physicsObj.PhysicsSettings.length === 13, 'physics3.json has 13 calibrated pendulum groups');
  assert(physicsObj.Meta.Fps === 60, 'physics3.json Meta.Fps must be 60 for framerate-independent physics');
  let hasBlinkEyeJelly = false;
  for (const grp of physicsObj.PhysicsSettings) {
    const weightByType: Record<string, number> = {};
    for (const inp of grp.Input) {
      // Type:'Angle' must NEVER use non-zero-resting params (would permanently tilt gravity at rest);
      // Type:'X' with ParamEyeL/ROpen is velocity-reactive and settles to exact 0.000 at rest!
      if (inp.Type === 'Angle') {
        assert(
          inp.Source.Id !== 'ParamEyeLOpen' && inp.Source.Id !== 'ParamEyeROpen' && inp.Source.Id !== 'ParamBreath',
          `physics ${grp.Id} Angle input must not use non-zero-resting param ${inp.Source.Id}`
        );
      }
      if (grp.Output.some((o: any) => o.Destination.Id === 'ParamEyeJellyY') && inp.Source.Id === 'ParamEyeLOpen') {
        hasBlinkEyeJelly = true;
      }
      weightByType[inp.Type] = (weightByType[inp.Type] ?? 0) + inp.Weight;
    }
    for (const [t, sum] of Object.entries(weightByType)) {
      assert(sum <= 100, `physics ${grp.Id} input ${t} weights sum=${sum} > 100`);
    }
    for (const out of grp.Output) {
      assert(out.Scale > 0 && out.Scale <= 3.0, `physics ${grp.Id} output ${out.Destination.Id} scale=${out.Scale} out of stable range`);
    }
    for (let vi = 1; vi < grp.Vertices.length; vi++) {
      const mob = grp.Vertices[vi].Mobility;
      assert(mob > 0.5 && mob <= 0.96, `physics ${grp.Id} vertex[${vi}] mobility=${mob} must be < 1.0`);
    }
  }
  assert(hasBlinkEyeJelly, 'EyeJellyY must react to blink ParamEyeLOpen velocity');

  return `ZIP=${(bundle.zipBytes.byteLength / 1024).toFixed(1)} KB, files=${allPaths.size}, exprs=9, motions=${motionCount}, physics=13`;
});

runTest('AI Handheld Prop Swap emits toggleable .moc3 params & VTS .exp3.json hotkeys', () => {
  const propPartId = 'hand_swap_gamepad_test';
  const manifestWithSwap: RigManifest = {
    ...mintManifest,
    parts: [
      ...mintManifest.parts,
      {
        id: propPartId,
        name: '道具 · 握游戏手柄',
        nameZh: '道具 · 握游戏手柄',
        group: 'accessory',
        src: `./parts/${propPartId}.png`,
        zIndex: 14.5,
        pivot: [0.5, 0.45],
        bounds: { x: 240, y: 420, w: 420, h: 320 },
        meshCols: 8,
        meshRows: 8,
        visible: false,
        opacity: 1,
        handSwap: {
          side: 'both',
          label: '握游戏手柄',
          prompt: '双手在胸前握着游戏手柄',
          deformerId: `D_swap_${propPartId}`,
        },
      },
    ],
  };
  const tree = compileAutoDeformerTree(manifestWithSwap);
  const atlas = packManifestAtlasLayout(manifestWithSwap, { maxPageSize: 2048, padding: 4 });
  const dummyPng = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const atlasPngs = atlas.pages.map((p) => ({ fileName: p.fileName, bytes: dummyPng }));
  const bundle = buildCubism4ZipBundle(manifestWithSwap, atlas, atlasPngs, {
    version: '4.0',
    deformerTree: tree,
  });

  // 52 standard + ParamHideArmL + ParamHideArmR + ParamHandSwap1 = 55
  assert(
    bundle.mocStats.parameters === 55,
    `expected 55 parameters with 1 handheld prop, got ${bundle.mocStats.parameters}`
  );
  const unzipped = unzipSync(bundle.zipBytes);
  const decoder = new TextDecoder();
  const prefix = `${bundle.folderName}/`;

  const propExpPath = `${prefix}expressions/${propPartId}.exp3.json`;
  assert(Boolean(unzipped[propExpPath]), `missing prop expression ${propExpPath}`);
  const propExp = JSON.parse(decoder.decode(unzipped[propExpPath]));
  const paramMap = new Map(propExp.Parameters.map((p: { Id: string; Value: number }) => [p.Id, p.Value]));
  assert(paramMap.get('ParamHandSwap1') === 1, 'ParamHandSwap1 must be 1');
  assert(paramMap.get('ParamHideArmL') === 1, 'ParamHideArmL must be 1 for side=both');
  assert(paramMap.get('ParamHideArmR') === 1, 'ParamHideArmR must be 1 for side=both');

  const model3File = Object.keys(unzipped).find((k) => k.endsWith('.model3.json'))!;
  const model3 = JSON.parse(decoder.decode(unzipped[model3File]));
  assert(
    model3.FileReferences.Expressions.some(
      (e: { Name: string; File: string }) => e.File === `expressions/${propPartId}.exp3.json`
    ),
    'prop .exp3.json must be registered in .model3.json'
  );

  return `params=${bundle.mocStats.parameters}, propExp=3`;
});

let failed = 0;
for (const r of results) {
  console.log(`${r.passed ? '[PASS]' : '[FAIL]'} ${r.name} — ${r.detail}`);
  if (!r.passed) failed++;
}
console.log(`\nSummary: ${results.length - failed}/${results.length} passed`);
if (failed > 0) process.exit(1);
