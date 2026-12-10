import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  createDefaultParams,
  EXPRESSION_PRESETS,
  PARAM_DEFINITIONS,
  VOWEL_PRESETS,
  type Live2DPartMeta,
  type ParamGroupId,
  type ParamId,
  type ParamValues,
  type PhysicsConfig,
  type RenderOptions,
  type RigManifest,
  type StudioMode,
} from './types/live2d';
import { Live2DPhysicsEngine } from './engine/physics';
import { Live2DWebGLRenderer } from './engine/webglRenderer';
import { PartsStripView } from './components/PartsStripView';
import { AutoDecomposeView } from './components/AutoDecomposeView';
import { SwissSlider } from './components/SwissSlider';
import { samplePaletteFromImage } from './utils/palette';

interface ModelEntry {
  id: string;
  name: string;
  rigUrl: string;
  partCount: number;
  isDemo?: boolean;
  zipUrl?: string;
}

const SAMPLE_MODELS: ModelEntry[] = [
  { id: 'default', name: 'Mint Kemono（示例）', rigUrl: './model/rig.json', partCount: 43, isDemo: true },
  { id: 'katana_girl', name: '黑白太刀少女（示例）', rigUrl: './models/katana_girl/rig.json', partCount: 40, isDemo: true },
];

const PARAM_GROUPS: { id: ParamGroupId; label: string }[] = [
  { id: 'head', label: '头部' },
  { id: 'eyes', label: '眼部' },
  { id: 'brows', label: '眉毛' },
  { id: 'mouth', label: '口型' },
  { id: 'body', label: '身体' },
  { id: 'physics', label: '物理' },
];

type AppView = 'stage' | 'parts' | 'decompose';

export default function App() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rendererRef = useRef<Live2DWebGLRenderer | null>(null);
  const physicsRef = useRef<Live2DPhysicsEngine>(new Live2DPhysicsEngine());

  const [models, setModels] = useState<ModelEntry[]>(SAMPLE_MODELS);
  const [activeRigUrl, setActiveRigUrl] = useState<string>('./model/rig.json');
  const [serverOnline, setServerOnline] = useState<boolean>(false);
  const [hasServerKey, setHasServerKey] = useState<boolean>(false);

  const [view, setView] = useState<AppView>('stage');
  const [inspectorOpen, setInspectorOpen] = useState<boolean>(true);
  const [inspectorTab, setInspectorTab] = useState<'mood' | 'params' | 'layers' | 'physics'>('mood');
  const [activeParamGroup, setActiveParamGroup] = useState<ParamGroupId>('head');

  // Layer search & Solo inspection
  const [layerQuery, setLayerQuery] = useState('');
  const [soloPartId, setSoloPartId] = useState<string | null>(null);
  const [copiedHex, setCopiedHex] = useState<string | null>(null);

  // Brief splash hairline on initial load (cheolhwi.space signature)
  const [splashScale, setSplashScale] = useState(0.2);
  const [splashDone, setSplashDone] = useState(false);

  const [manifest, setManifest] = useState<RigManifest | null>(null);
  const [palette, setPalette] = useState<string[]>([]);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [mode, setMode] = useState<StudioMode>('cursor');
  const [activeExpr, setActiveExpr] = useState<string>('default');
  const [activeVowel, setActiveVowel] = useState<string>('REST');
  const [fps, setFps] = useState(60);

  // Floating .peek hover preview in right Layers tab
  const [peekLayer, setPeekLayer] = useState<{ part: Live2DPartMeta | null; x: number; y: number }>({
    part: null,
    x: 0,
    y: 0,
  });

  const [params, setParams] = useState<ParamValues>(() => createDefaultParams());
  const paramsRef = useRef<ParamValues>(params);
  const targetExprRef = useRef<Partial<ParamValues> | null>(null);
  const liveParamsRef = useRef<ParamValues>(createDefaultParams());

  const [physicsConfig, setPhysicsConfig] = useState<PhysicsConfig>({
    enabled: true,
    hairStiffness: 1.0,
    hairDamping: 1.0,
    eyeJellyIntensity: 1.0,
    clothIntensity: 1.0,
    earBounce: 1.0,
    tailWagIntensity: 1.0,
    breathEnabled: true,
    breathSpeed: 1.0,
    breathAmp: 0.85,
    autoBlink: true,
    blinkInterval: 3.4,
  });
  const physicsConfigRef = useRef(physicsConfig);
  physicsConfigRef.current = physicsConfig;

  const [renderOptions, setRenderOptions] = useState<RenderOptions>({
    showMeshWireframe: false,
    backgroundStyle: 'paper',
    zoom: 0.94,
    panX: 0,
    panY: 0,
    explode: 0,
  });
  const renderOptionsRef = useRef(renderOptions);
  renderOptionsRef.current = renderOptions;

  const [partStates, setPartStates] = useState<Record<string, { visible: boolean; opacity: number }>>({});
  const modeRef = useRef(mode);
  modeRef.current = mode;

  const pointerNormRef = useRef({ x: 0, y: 0 });
  const dragRef = useRef<{ active: boolean; startX: number; startY: number; panX: number; panY: number }>({
    active: false,
    startX: 0,
    startY: 0,
    panX: 0,
    panY: 0,
  });

  // Discover local API server + all available models (built-in samples + user-uploaded models)
  useEffect(() => {
    let cancelled = false;
    async function discover() {
      try {
        const [hRes, mRes] = await Promise.all([fetch('/api/health'), fetch('/api/models')]);
        if (!cancelled && hRes.ok) {
          const h = await hRes.json();
          setServerOnline(Boolean(h.ok));
          setHasServerKey(Boolean(h.hasServerKey));
        }
        if (!cancelled && mRes.ok) {
          const m = await mRes.json();
          if (Array.isArray(m.models) && m.models.length > 0) {
            setModels(
              m.models.map((item: { id: string; name: string; rigUrl: string; partCount?: number; zipUrl?: string }) => ({
                id: item.id,
                name: item.id === 'default' ? 'Mint Kemono（示例）' : item.id === 'katana_girl' ? '黑白太刀少女（示例）' : item.name,
                rigUrl: item.rigUrl,
                partCount: item.partCount ?? 0,
                isDemo: item.id === 'default' || item.id === 'katana_girl',
                zipUrl: item.zipUrl,
              }))
            );
            return;
          }
        }
      } catch {
        setServerOnline(false);
      }

      const verified: ModelEntry[] = [];
      for (const cand of SAMPLE_MODELS) {
        try {
          const r = await fetch(cand.rigUrl, { method: 'HEAD' });
          if (r.ok) verified.push(cand);
        } catch {
          // skip
        }
      }
      if (!cancelled && verified.length > 0) setModels(verified);
    }
    discover();
    return () => {
      cancelled = true;
    };
  }, []);

  // Load selected rig.json into WebGL2 renderer & sample 5-swatch palette
  useEffect(() => {
    let cancelled = false;
    setLoadError(null);
    setSoloPartId(null);
    setSplashScale(0.45);

    async function init() {
      try {
        let res = await fetch(activeRigUrl, { cache: 'no-cache' });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        let ct = res.headers.get('content-type') || '';
        // Guard against Vite static publicFiles watcher lag returning index.html fallback
        if (ct.includes('text/html')) {
          await new Promise((r) => setTimeout(r, 450));
          res = await fetch(activeRigUrl, { cache: 'no-cache' });
          ct = res.headers.get('content-type') || '';
        }
        const rawText = await res.text();
        if (rawText.trimStart().startsWith('<')) {
          throw new Error(`模型清单尚未就绪（返回了 HTML 页面，请刷新或重选模型）: ${activeRigUrl}`);
        }
        const data = JSON.parse(rawText) as RigManifest;
        if (cancelled) return;
        setManifest(data);
        setSplashScale(0.75);

        const masterUrl = activeRigUrl.replace(/rig\.json$/, 'master_front.png');
        samplePaletteFromImage(masterUrl, 5).then((swatches) => {
          if (!cancelled && swatches.length > 0) setPalette(swatches);
        });

        const initialStates: Record<string, { visible: boolean; opacity: number }> = {};
        for (const p of data.parts) {
          initialStates[p.id] = { visible: p.visible, opacity: p.opacity };
        }
        setPartStates(initialStates);

        if (canvasRef.current) {
          if (!rendererRef.current) {
            rendererRef.current = new Live2DWebGLRenderer(canvasRef.current);
          }
          await rendererRef.current.loadManifest(data);
        }

        if (!cancelled) {
          setSplashScale(1);
          setTimeout(() => setSplashDone(true), 180);
        }
      } catch (err) {
        if (!cancelled) {
          setLoadError(err instanceof Error ? err.message : String(err));
          setSplashScale(1);
          setSplashDone(true);
        }
      }
    }
    init();
    return () => {
      cancelled = true;
    };
  }, [activeRigUrl]);

  useEffect(() => {
    return () => {
      rendererRef.current?.dispose();
      rendererRef.current = null;
    };
  }, []);

  // Apply Solo or individual layer visibility to renderer
  useEffect(() => {
    if (!manifest) return;
    if (soloPartId) {
      const soloMap: Record<string, { visible: boolean; opacity: number }> = {};
      const soloMeta = manifest.parts.find((p) => p.id === soloPartId);
      for (const p of manifest.parts) {
        const keep = p.id === soloPartId || (soloMeta?.clipBy && p.id === soloMeta.clipBy);
        soloMap[p.id] = { visible: Boolean(keep), opacity: 1 };
      }
      rendererRef.current?.updatePartState(soloMap);
    } else {
      rendererRef.current?.updatePartState(partStates);
    }
  }, [partStates, soloPartId, manifest]);

  // Global window pointer tracking so moving mouse to click expression buttons never snaps head back to center!
  useEffect(() => {
    const onPointerMove = (e: PointerEvent) => {
      if (e.pointerType === 'touch') return;
      const nx = (e.clientX / Math.max(1, window.innerWidth)) * 2 - 1;
      const ny = (e.clientY / Math.max(1, window.innerHeight)) * 2 - 1;
      pointerNormRef.current = {
        x: Math.max(-1, Math.min(1, nx)),
        y: Math.max(-1, Math.min(1, ny)),
      };
    };
    window.addEventListener('pointermove', onPointerMove);
    return () => window.removeEventListener('pointermove', onPointerMove);
  }, []);

  // Main 60fps animation & WebGL2 render loop
  useEffect(() => {
    let rafId = 0;
    let lastTime = performance.now();
    let frameCount = 0;
    let fpsAccum = 0;
    const cursorSmooth = { x: 0, y: 0 };

    const tick = (now: number) => {
      const dt = Math.min(0.05, Math.max(0.001, (now - lastTime) / 1000));
      lastTime = now;

      frameCount++;
      fpsAccum += dt;
      if (fpsAccum >= 0.5) {
        setFps(Math.round(frameCount / fpsAccum));
        frameCount = 0;
        fpsAccum = 0;
      }

      // True frame-rate-independent exponential expression smoothing (matches langcore-live2d-studio)
      if (targetExprRef.current) {
        const alpha = 1 - Math.exp(-12 * dt);
        let maxDiff = 0;
        for (const [k, v] of Object.entries(targetExprRef.current)) {
          const key = k as ParamId;
          const curVal = paramsRef.current[key];
          const nextVal = curVal + ((v as number) - curVal) * alpha;
          paramsRef.current[key] = nextVal;
          maxDiff = Math.max(maxDiff, Math.abs((v as number) - nextVal));
        }
        if (maxDiff < 0.003) {
          for (const [k, v] of Object.entries(targetExprRef.current)) {
            paramsRef.current[k as ParamId] = v as number;
          }
          targetExprRef.current = null;
        }
      }

      const working: ParamValues = { ...paramsRef.current };
      const t = now / 1000;

      if (modeRef.current === 'cursor') {
        const cAlpha = 1 - Math.exp(-8.5 * dt);
        cursorSmooth.x += (pointerNormRef.current.x - cursorSmooth.x) * cAlpha;
        cursorSmooth.y += (pointerNormRef.current.y - cursorSmooth.y) * cAlpha;
        working.ParamAngleX = cursorSmooth.x * 22;
        working.ParamAngleY = -cursorSmooth.y * 16;
        working.ParamAngleZ = -cursorSmooth.x * 7.5;
        working.ParamBodyAngleX = cursorSmooth.x * 9;
        working.ParamBodyAngleZ = -cursorSmooth.x * 4.5;
        working.ParamEyeBallX = cursorSmooth.x * 0.88;
        working.ParamEyeBallY = -cursorSmooth.y * 0.72;
      } else if (modeRef.current === 'demo') {
        working.ParamAngleX = Math.sin(t * 0.85) * 16 + Math.sin(t * 0.37) * 5;
        working.ParamAngleY = Math.sin(t * 0.62 + 0.5) * 10;
        working.ParamAngleZ = Math.sin(t * 0.72 + 1.1) * 9;
        working.ParamBodyAngleX = Math.sin(t * 0.85 - 0.35) * 8;
        working.ParamBodyAngleZ = Math.sin(t * 0.72 + 0.7) * 5;
        working.ParamEyeBallX = Math.sin(t * 1.15) * 0.65;
        working.ParamEyeBallY = Math.sin(t * 0.82) * 0.35;
      }

      const allowAutoBlink = modeRef.current !== 'manual';
      const solved = physicsRef.current.update(dt, working, physicsConfigRef.current, allowAutoBlink);
      liveParamsRef.current = solved;

      rendererRef.current?.render(solved, renderOptionsRef.current);
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, []);

  const applyExpression = useCallback((id: string) => {
    const preset = EXPRESSION_PRESETS.find((e) => e.id === id);
    if (!preset) return;
    setActiveExpr(id);
    setActiveVowel('REST');
    targetExprRef.current = preset.params;
    setParams((prev) => ({ ...prev, ...preset.params }));
  }, []);

  const applyVowel = useCallback((id: string, vowelParams: Partial<ParamValues>) => {
    setActiveVowel(id);
    targetExprRef.current = vowelParams;
    setParams((prev) => ({ ...prev, ...vowelParams }));
  }, []);

  const updateSingleParam = useCallback((id: ParamId, value: number) => {
    targetExprRef.current = null;
    paramsRef.current = { ...paramsRef.current, [id]: value };
    setParams((prev) => ({ ...prev, [id]: value }));
  }, []);

  const resetParamGroup = useCallback((group: ParamGroupId) => {
    const patch: Partial<ParamValues> = {};
    for (const d of PARAM_DEFINITIONS) {
      if (d.group === group && !d.readOnlyPhysics) {
        patch[d.id] = d.defaultValue;
      }
    }
    targetExprRef.current = null;
    paramsRef.current = { ...paramsRef.current, ...patch };
    setParams((prev) => ({ ...prev, ...patch }));
  }, []);

  const handleReset = useCallback(() => {
    const def = createDefaultParams();
    paramsRef.current = def;
    targetExprRef.current = null;
    setParams(def);
    setActiveExpr('default');
    setActiveVowel('REST');
    setSoloPartId(null);
    physicsRef.current.reset();
    setRenderOptions((o) => ({ ...o, zoom: 0.94, panX: 0, panY: 0, explode: 0 }));
    if (manifest) {
      const next: Record<string, { visible: boolean; opacity: number }> = {};
      for (const p of manifest.parts) next[p.id] = { visible: true, opacity: 1 };
      setPartStates(next);
    }
  }, [manifest]);

  const handleSnapshot = useCallback(() => {
    const url = rendererRef.current?.captureSnapshot();
    if (!url) return;
    const a = document.createElement('a');
    a.href = url;
    a.download = `nb3-live2d-${Date.now()}.png`;
    a.click();
  }, []);

  const copySwatch = (hex: string) => {
    navigator.clipboard?.writeText(`#${hex}`).catch(() => {});
    setCopiedHex(hex);
    setTimeout(() => setCopiedHex((prev) => (prev === hex ? null : prev)), 1200);
  };

  const activeModel = useMemo(
    () => models.find((m) => m.rigUrl === activeRigUrl) ?? models[0],
    [models, activeRigUrl]
  );

  const activeMasterThumb = useMemo(
    () => activeRigUrl.replace(/rig\.json$/, 'master_front.png'),
    [activeRigUrl]
  );

  const activeExprObj = useMemo(
    () => EXPRESSION_PRESETS.find((e) => e.id === activeExpr) ?? EXPRESSION_PRESETS[0],
    [activeExpr]
  );

  const bgClass = useMemo(() => {
    switch (renderOptions.backgroundStyle) {
      case 'soft':
        return 'bg-soft';
      case 'grid':
        return 'bg-checker-light';
      case 'dark':
        return 'bg-dark-gallery';
      default:
        return 'bg-paper';
    }
  }, [renderOptions.backgroundStyle]);

  const isDarkCanvas = renderOptions.backgroundStyle === 'dark';

  const visibleParams = useMemo(
    () => PARAM_DEFINITIONS.filter((d) => d.group === activeParamGroup),
    [activeParamGroup]
  );

  const filteredLayers = useMemo(() => {
    if (!manifest) return [];
    const q = layerQuery.trim().toLowerCase();
    return manifest.parts
      .slice()
      .reverse()
      .filter((p) => !q || p.nameZh.toLowerCase().includes(q) || p.id.toLowerCase().includes(q));
  }, [manifest, layerQuery]);

  return (
    <div className="flex w-screen h-screen overflow-hidden bg-paper text-[var(--ink)] select-none">
      {/* Brief Splash Hairline Intro */}
      <div className={`splash-overlay ${splashDone ? 'is-done' : ''}`}>
        <div className="splash-line" style={{ transform: `scaleY(${splashScale})` }} />
      </div>

      {/* LEFT SIDEBAR: Clear Hierarchy, Prominent Upload CTA & Scalable Model Library */}
      <aside className="w-[216px] shrink-0 h-full border-r border-[var(--line)] bg-paper flex flex-col justify-between z-20">
        <div className="flex flex-col min-h-0 overflow-y-auto">
          {/* Brand */}
          <div className="px-5 pt-5 pb-4 border-b border-[var(--line)]">
            <div className="text-[14px] font-bold tracking-[-0.01em] text-[var(--ink)]">NB3 / L2D</div>
            <div className="text-[11px] text-[var(--grey)] mt-0.5">Live2D 自动拆件工作台</div>
          </div>

          {/* Primary Action CTA: Upload ANY character */}
          <div className="p-4 border-b border-[var(--line)]">
            <button
              onClick={() => setView('decompose')}
              className={`w-full h-9 px-3 text-[12px] font-medium cursor-pointer transition-opacity flex items-center justify-center gap-1.5 ${
                view === 'decompose'
                  ? 'bg-[var(--soft)] text-[var(--ink)] border border-[var(--ink)]'
                  : 'bg-[var(--ink)] text-white hover:opacity-85'
              }`}
            >
              <span>+</span>
              <span>上传立绘自动拆件</span>
            </button>
          </div>

          {/* Primary Navigation */}
          <nav className="py-2 border-b border-[var(--line)]" aria-label="Views">
            {(
              [
                { id: 'stage', label: '实时舞台预览', badge: 'WebGL2' },
                { id: 'parts', label: '拆件部件图鉴', badge: String(manifest?.parts.length ?? 0) },
                { id: 'decompose', label: '自动拆件流水线', badge: 'NB3' },
              ] as const
            ).map((item) => {
              const active = view === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setView(item.id)}
                  className={`w-full h-9 px-5 flex items-center justify-between text-[13px] cursor-pointer transition-colors relative ${
                    active
                      ? 'bg-[var(--soft)] text-[var(--ink)] font-bold'
                      : 'text-[var(--grey)] hover:text-[var(--ink)] hover:bg-[var(--soft)]/60'
                  }`}
                >
                  {active && <span className="absolute left-0 top-0 bottom-0 w-[2px] bg-[var(--ink)]" />}
                  <span>{item.label}</span>
                  <span className="num text-[11px] font-normal text-[var(--grey)]">{item.badge}</span>
                </button>
              );
            })}
          </nav>

          {/* Scalable Model Library Selector (supports unlimited uploaded models) */}
          <div className="p-4 border-b border-[var(--line)] space-y-2.5">
            <div className="flex items-baseline justify-between text-[11px]">
              <span className="text-[var(--grey)]">当前角色模型</span>
              <span className="num text-[var(--muted)]">共 {models.length} 个</span>
            </div>

            <div className="flex items-center gap-2.5">
              <div className="w-9 h-11 shrink-0 bg-[var(--soft)] border border-[var(--line)] flex items-center justify-center overflow-hidden p-0.5">
                <img
                  src={activeMasterThumb}
                  alt={activeModel?.name ?? 'model'}
                  className="max-w-full max-h-full object-contain"
                />
              </div>
              <select
                value={activeRigUrl}
                onChange={(e) => {
                  setActiveRigUrl(e.target.value);
                  if (view === 'decompose') setView('stage');
                }}
                className="flex-1 min-w-0 h-9 px-2 bg-[var(--soft)] border border-[var(--line)] hover:border-[var(--ink)] focus:border-[var(--ink)] focus:outline-none text-[12px] text-[var(--ink)] cursor-pointer"
              >
                {models.map((m) => (
                  <option key={m.rigUrl} value={m.rigUrl}>
                    {m.name}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {/* Stage Quick Controls */}
          <div className="p-4 space-y-4">
            <div>
              <div className="text-[11px] text-[var(--grey)] mb-2">互动模式</div>
              <div className="grid grid-cols-3 border border-[var(--line)]">
                {(
                  [
                    { id: 'cursor', label: '跟随' },
                    { id: 'demo', label: '演示' },
                    { id: 'manual', label: '手动' },
                  ] as const
                ).map(({ id, label }, idx) => (
                  <button
                    key={id}
                    onClick={() => {
                      setMode(id);
                      if (view !== 'stage') setView('stage');
                    }}
                    className={`h-8 text-[12px] cursor-pointer transition-colors ${
                      idx > 0 ? 'border-l border-[var(--line)]' : ''
                    } ${
                      mode === id
                        ? 'bg-[var(--ink)] text-white font-medium'
                        : 'bg-paper text-[var(--grey)] hover:text-[var(--ink)] hover:bg-[var(--soft)]'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="text-[11px] text-[var(--grey)] mb-2">画布与导出</div>
              <div className="grid grid-cols-2 gap-1.5">
                <button
                  onClick={() => {
                    if (view !== 'stage') setView('stage');
                    setRenderOptions((o) => ({ ...o, explode: o.explode > 0.1 ? 0 : 0.72 }));
                  }}
                  className={`h-8 px-2 border text-[12px] cursor-pointer transition-colors ${
                    renderOptions.explode > 0.05
                      ? 'border-[var(--ink)] bg-[var(--ink)] text-white font-medium'
                      : 'border-[var(--line)] text-[var(--ink)] hover:border-[var(--ink)]'
                  }`}
                >
                  拆件展开
                </button>
                <button
                  onClick={() => {
                    if (view !== 'stage') setView('stage');
                    setRenderOptions((o) => ({ ...o, showMeshWireframe: !o.showMeshWireframe }));
                  }}
                  className={`h-8 px-2 border text-[12px] cursor-pointer transition-colors ${
                    renderOptions.showMeshWireframe
                      ? 'border-[var(--ink)] bg-[var(--ink)] text-white font-medium'
                      : 'border-[var(--line)] text-[var(--ink)] hover:border-[var(--ink)]'
                  }`}
                >
                  网格线框
                </button>
                <button
                  onClick={() => {
                    const order: RenderOptions['backgroundStyle'][] = ['paper', 'soft', 'grid', 'dark'];
                    setRenderOptions((o) => ({
                      ...o,
                      backgroundStyle: order[(order.indexOf(o.backgroundStyle) + 1) % order.length],
                    }));
                  }}
                  className="h-8 px-2 border border-[var(--line)] text-[12px] text-[var(--ink)] hover:border-[var(--ink)] cursor-pointer transition-colors"
                >
                  背景:{' '}
                  {renderOptions.backgroundStyle === 'paper'
                    ? '纯白'
                    : renderOptions.backgroundStyle === 'soft'
                      ? '浅灰'
                      : renderOptions.backgroundStyle === 'grid'
                        ? '透明'
                        : '暗色'}
                </button>
                <button
                  onClick={handleReset}
                  className="h-8 px-2 border border-[var(--line)] text-[12px] text-[var(--ink)] hover:border-[var(--ink)] cursor-pointer transition-colors"
                >
                  重置全部
                </button>
                <button
                  onClick={handleSnapshot}
                  className="h-8 px-2 border border-[var(--line)] text-[12px] text-[var(--ink)] hover:border-[var(--ink)] cursor-pointer transition-colors"
                >
                  导出快照
                </button>
                {activeModel?.zipUrl ? (
                  <a
                    href={activeModel.zipUrl}
                    className="h-8 px-2 border border-[var(--line)] text-[12px] text-[var(--ink)] hover:border-[var(--ink)] flex items-center justify-center transition-colors"
                  >
                    下载 ZIP
                  </a>
                ) : (
                  <button
                    onClick={() => setView('parts')}
                    className="h-8 px-2 border border-[var(--line)] text-[12px] text-[var(--ink)] hover:border-[var(--ink)] cursor-pointer transition-colors"
                  >
                    单件下载
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>

        {/* Footer status */}
        <div className="px-5 py-3 border-t border-[var(--line)] flex items-center justify-between text-[11px] text-[var(--grey)]">
          <span>NB3 / L2D</span>
          <span className="num">{fps} FPS</span>
        </div>
      </aside>

      {/* CENTER WORKSPACE (Flex-1 — Guaranteed zero overlap with left/right sidebars!) */}
      <main className="flex-1 min-w-0 h-full relative overflow-hidden">
        {/* Persistent WebGL2 Stage Canvas */}
        <div
          className={`absolute inset-0 ${bgClass} transition-opacity duration-300 ${
            view === 'stage' ? 'opacity-100 pointer-events-auto' : 'opacity-0 pointer-events-none'
          }`}
        >
          <canvas
            ref={canvasRef}
            className="w-full h-full block cursor-grab active:cursor-grabbing"
            onMouseMove={(e) => {
              if (!dragRef.current.active) return;
              const rect = e.currentTarget.getBoundingClientRect();
              const dx = ((e.clientX - dragRef.current.startX) / rect.width) * 2;
              const dy = -((e.clientY - dragRef.current.startY) / rect.height) * 2;
              setRenderOptions((o) => ({
                ...o,
                panX: dragRef.current.panX + dx,
                panY: dragRef.current.panY + dy,
              }));
            }}
            onMouseDown={(e) => {
              dragRef.current = {
                active: true,
                startX: e.clientX,
                startY: e.clientY,
                panX: renderOptions.panX,
                panY: renderOptions.panY,
              };
            }}
            onMouseUp={() => {
              dragRef.current.active = false;
            }}
            onMouseLeave={() => {
              dragRef.current.active = false;
            }}
            onDoubleClick={() => {
              setRenderOptions((o) => ({ ...o, zoom: 0.94, panX: 0, panY: 0, explode: 0 }));
            }}
            onWheel={(e) => {
              const delta = -e.deltaY * 0.0011;
              setRenderOptions((o) => ({
                ...o,
                zoom: Math.max(0.45, Math.min(2.6, o.zoom + delta)),
              }));
            }}
          />

          {/* Top-Left Minimal Sliding Title */}
          <div className="absolute top-5 left-6 z-10 pointer-events-none">
            <div className="title-clip">
              <p
                key={`name-${activeModel?.name}`}
                className="title-slide text-[14px] font-bold tracking-[-0.01em]"
                style={{ color: isDarkCanvas ? '#ffffff' : 'var(--ink)' }}
              >
                {activeModel?.name ?? 'NB3 / L2D'}
              </p>
            </div>
            <div className="title-clip">
              <p
                key={`expr-${activeExprObj.id}-${soloPartId}`}
                className="title-slide text-[11px] text-[var(--grey)] num"
              >
                {soloPartId
                  ? `独显部件: ${soloPartId}`
                  : `${activeExprObj.nameZh} · ${manifest?.parts.length ?? 0} 个部件`}
              </p>
            </div>
          </div>

          {/* Top-Right Inspector Toggle & Solo Exit */}
          <div className="absolute top-5 right-6 z-10 flex items-center gap-2">
            {soloPartId && (
              <button
                onClick={() => setSoloPartId(null)}
                className="h-8 px-3 bg-[var(--ink)] text-white text-[12px] cursor-pointer hover:opacity-85"
              >
                退出独显
              </button>
            )}
            <button
              onClick={() => setInspectorOpen((o) => !o)}
              className="h-8 px-3 bg-paper border border-[var(--line)] hover:border-[var(--ink)] text-[12px] text-[var(--ink)] cursor-pointer transition-colors"
            >
              {inspectorOpen ? '收起参数栏 →' : '← 展开参数栏'}
            </button>
          </div>

          {/* Bottom-Center Ergonomic Zoom & Canvas Hint Bar */}
          <div className="absolute bottom-5 left-1/2 -translate-x-1/2 z-10 flex items-center whitespace-nowrap bg-paper border border-[var(--line)] text-[12px] text-[var(--ink)]">
            <button
              onClick={() => setRenderOptions((o) => ({ ...o, zoom: Math.max(0.45, o.zoom - 0.12) }))}
              className="w-8 h-8 shrink-0 hover:bg-[var(--soft)] cursor-pointer border-r border-[var(--line)]"
              title="缩小"
            >
              −
            </button>
            <span className="px-3 num text-[11px] text-[var(--grey)] shrink-0">
              {Math.round(renderOptions.zoom * 100)}%
            </span>
            <button
              onClick={() => setRenderOptions((o) => ({ ...o, zoom: Math.min(2.6, o.zoom + 0.12) }))}
              className="w-8 h-8 shrink-0 hover:bg-[var(--soft)] cursor-pointer border-l border-[var(--line)]"
              title="放大"
            >
              +
            </button>
            <button
              onClick={() => setRenderOptions((o) => ({ ...o, zoom: 0.94, panX: 0, panY: 0 }))}
              className="px-3 h-8 shrink-0 hover:bg-[var(--soft)] cursor-pointer border-l border-[var(--line)] text-[11px] text-[var(--grey)] hover:text-[var(--ink)]"
            >
              适配视角
            </button>
            <span className="hidden xl:inline px-3 border-l border-[var(--line)] text-[11px] text-[var(--muted)]">
              拖拽平移 · 滚轮缩放 · 双击复原
            </span>
          </div>
        </div>

        {/* Parts Browser View (Grid / Accordion Strip / Index Table) */}
        {view === 'parts' && manifest && (
          <div className="absolute inset-0 z-10">
            <PartsStripView
              parts={manifest.parts}
              modelName={activeModel?.name ?? manifest.modelName}
              zipUrl={activeModel?.zipUrl}
              onBackToStage={() => setView('stage')}
            />
          </div>
        )}

        {/* Auto-Decompose View */}
        {view === 'decompose' && (
          <div className="absolute inset-0 z-10">
            <AutoDecomposeView
              serverOnline={serverOnline}
              hasServerKey={hasServerKey}
              onBackToStage={() => setView('stage')}
              onCompleted={(newModel) => {
                const entry: ModelEntry = {
                  id: newModel.id,
                  name: newModel.name,
                  rigUrl: newModel.rigUrl,
                  partCount: newModel.partCount,
                  isDemo: false,
                  zipUrl: newModel.zipUrl,
                };
                setModels((prev) => [entry, ...prev.filter((m) => m.rigUrl !== entry.rigUrl)]);
                setActiveRigUrl(entry.rigUrl);
              }}
            />
          </div>
        )}
      </main>

      {/* RIGHT INSPECTOR PANEL (Clean Flexbox pane — never clips character!) */}
      {view === 'stage' && inspectorOpen && (
        <aside className="hidden md:flex flex-col w-[308px] shrink-0 h-full border-l border-[var(--line)] bg-paper z-20">
          {/* 4 Clear Tabs */}
          <div className="grid grid-cols-4 border-b border-[var(--line)] shrink-0">
            {(
              [
                { id: 'mood', label: '表情' },
                { id: 'params', label: '参数' },
                { id: 'layers', label: '图层' },
                { id: 'physics', label: '物理' },
              ] as const
            ).map(({ id, label }) => {
              const active = inspectorTab === id;
              return (
                <button
                  key={id}
                  onClick={() => setInspectorTab(id)}
                  className={`h-11 text-[12px] cursor-pointer relative transition-colors ${
                    active
                      ? 'text-[var(--ink)] font-bold'
                      : 'text-[var(--grey)] hover:text-[var(--ink)] hover:bg-[var(--soft)]/60'
                  }`}
                >
                  {label}
                  {active && <span className="absolute bottom-0 left-0 right-0 h-[2px] bg-[var(--ink)]" />}
                </button>
              );
            })}
          </div>

          {/* TAB 1: MOOD (Sampled Palette + Expressions + AIUEO + Explode) */}
          {inspectorTab === 'mood' && (
            <div className="flex-1 overflow-y-auto p-5 space-y-6">
              {/* Sampled 5-Swatch Palette (click to copy hex!) */}
              {palette.length > 0 && (
                <div>
                  <div className="flex items-baseline justify-between mb-2.5 text-[11px]">
                    <span className="text-[var(--grey)]">角色采样色板</span>
                    <span className="text-[var(--muted)]">
                      {copiedHex ? `已复制 #${copiedHex}` : '点击复制色值'}
                    </span>
                  </div>
                  <div className="grid grid-cols-5 gap-2">
                    {palette.map((hex) => (
                      <button
                        key={hex}
                        onClick={() => copySwatch(hex)}
                        className="flex flex-col items-start gap-1.5 cursor-pointer group"
                        title={`点击复制 #${hex}`}
                      >
                        <div className="swatch-box group-hover:scale-105 transition-transform" style={{ backgroundColor: `#${hex}` }} />
                        <span className="num text-[10px] text-[var(--grey)] group-hover:text-[var(--ink)]">
                          {hex}
                        </span>
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {/* Expressions Grid */}
              <div>
                <div className="flex items-baseline justify-between mb-2.5 text-[11px]">
                  <span className="text-[var(--grey)]">表情预设</span>
                  <span className="num text-[var(--muted)]">{EXPRESSION_PRESETS.length} 套</span>
                </div>
                <div className="grid grid-cols-2 gap-1.5">
                  {EXPRESSION_PRESETS.map((expr) => {
                    const active = activeExpr === expr.id;
                    return (
                      <button
                        key={expr.id}
                        onClick={() => applyExpression(expr.id)}
                        className={`h-9 px-3 border text-left text-[12px] cursor-pointer transition-colors ${
                          active
                            ? 'border-[var(--ink)] bg-[var(--ink)] text-white font-medium'
                            : 'border-[var(--line)] bg-paper text-[var(--ink)] hover:border-[var(--ink)] hover:bg-[var(--soft)]'
                        }`}
                      >
                        {expr.nameZh}
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* AIUEO Mouth */}
              <div>
                <div className="text-[11px] text-[var(--grey)] mb-2.5">AIUEO 口型测试</div>
                <div className="grid grid-cols-6 border border-[var(--line)]">
                  {VOWEL_PRESETS.map((v, i) => {
                    const active = activeVowel === v.id;
                    return (
                      <button
                        key={v.id}
                        onClick={() => applyVowel(v.id, v.params)}
                        className={`py-2 flex flex-col items-center cursor-pointer transition-colors ${
                          i > 0 ? 'border-l border-[var(--line)]' : ''
                        } ${
                          active
                            ? 'bg-[var(--ink)] text-white'
                            : 'bg-paper text-[var(--ink)] hover:bg-[var(--soft)]'
                        }`}
                      >
                        <span className="text-[12px] font-medium">{v.label}</span>
                        <span className="text-[10px] opacity-70">{v.kana}</span>
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Exploded Parts Slider */}
              <div className="pt-2 border-t border-[var(--line)]">
                <div className="flex items-baseline justify-between mb-1.5 text-[12px]">
                  <span className="font-medium text-[var(--ink)]">拆件爆炸展开</span>
                  <span className="num text-[11px] text-[var(--grey)]">
                    {Math.round(renderOptions.explode * 100)}%
                  </span>
                </div>
                <SwissSlider
                  min={0}
                  max={1}
                  step={0.01}
                  value={renderOptions.explode}
                  onChange={(val) => setRenderOptions((o) => ({ ...o, explode: val }))}
                  onDoubleClick={() => setRenderOptions((o) => ({ ...o, explode: 0 }))}
                />
                <div className="grid grid-cols-3 gap-1.5 mt-1.5">
                  {[
                    ['合拢 0%', 0],
                    ['半展开', 0.5],
                    ['全展开', 1],
                  ].map(([label, val]) => (
                    <button
                      key={label as string}
                      onClick={() => setRenderOptions((o) => ({ ...o, explode: val as number }))}
                      className="h-7 border border-[var(--line)] hover:border-[var(--ink)] text-[11px] text-[var(--grey)] hover:text-[var(--ink)] cursor-pointer transition-colors"
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          )}

          {/* TAB 2: PARAMS */}
          {inspectorTab === 'params' && (
            <div className="flex-1 flex flex-col min-h-0">
              <div className="px-4 py-3 border-b border-[var(--line)] flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap gap-1">
                  {PARAM_GROUPS.map((g) => (
                    <button
                      key={g.id}
                      onClick={() => setActiveParamGroup(g.id)}
                      className={`px-2 py-1 text-[11px] border cursor-pointer transition-colors ${
                        activeParamGroup === g.id
                          ? 'border-[var(--ink)] bg-[var(--ink)] text-white'
                          : 'border-[var(--line)] text-[var(--grey)] hover:text-[var(--ink)]'
                      }`}
                    >
                      {g.label}
                    </button>
                  ))}
                </div>
                {activeParamGroup !== 'physics' && (
                  <button
                    onClick={() => resetParamGroup(activeParamGroup)}
                    className="text-[11px] text-[var(--grey)] hover:text-[var(--ink)] underline cursor-pointer"
                  >
                    重置本组
                  </button>
                )}
              </div>

              <div className="flex-1 overflow-y-auto p-5 space-y-4">
                {visibleParams.map((def) => {
                  const val = def.readOnlyPhysics ? liveParamsRef.current[def.id] : params[def.id];
                  return (
                    <div key={def.id}>
                      <div className="flex items-baseline justify-between text-[12px] mb-0.5">
                        <span className="text-[var(--ink)]">{def.labelZh}</span>
                        <div className="flex items-center gap-2">
                          <span className="num text-[11px] text-[var(--grey)]">
                            {val.toFixed(def.step >= 0.5 ? 1 : 2)}
                            {def.unit ?? ''}
                          </span>
                          {!def.readOnlyPhysics && Math.abs(val - def.defaultValue) > 0.005 && (
                            <button
                              onClick={() => updateSingleParam(def.id, def.defaultValue)}
                              className="text-[10px] text-[var(--grey)] hover:text-[var(--ink)] cursor-pointer"
                              title="重置此参数"
                            >
                              ↺
                            </button>
                          )}
                        </div>
                      </div>
                      <SwissSlider
                        min={def.min}
                        max={def.max}
                        step={def.step}
                        value={val}
                        disabled={def.readOnlyPhysics}
                        onDoubleClick={() => !def.readOnlyPhysics && updateSingleParam(def.id, def.defaultValue)}
                        onChange={(nextVal) => {
                          if (mode !== 'manual' && def.group === 'head') setMode('manual');
                          updateSingleParam(def.id, nextVal);
                        }}
                      />
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* TAB 3: LAYERS (Search + 24px Thumbnails + Solo + Show/Hide + Hover .peek) */}
          {inspectorTab === 'layers' && (
            <div
              className="flex-1 flex flex-col min-h-0"
              onMouseMove={(e) => {
                if (peekLayer.part) setPeekLayer((s) => ({ ...s, x: e.clientX, y: e.clientY }));
              }}
            >
              <div className="p-3.5 border-b border-[var(--line)] space-y-2">
                <input
                  type="text"
                  value={layerQuery}
                  onChange={(e) => setLayerQuery(e.target.value)}
                  placeholder="搜索图层名或 ID..."
                  className="w-full h-8 px-2.5 bg-[var(--soft)] border border-[var(--line)] focus:border-[var(--ink)] focus:bg-paper focus:outline-none text-[12px]"
                />
                <div className="flex items-center justify-between text-[11px]">
                  <span className="text-[var(--grey)] num">显示 {filteredLayers.length} 个部件</span>
                  <div className="flex items-center gap-3">
                    {soloPartId && (
                      <button
                        onClick={() => setSoloPartId(null)}
                        className="text-[var(--ink)] font-bold underline cursor-pointer"
                      >
                        退出独显
                      </button>
                    )}
                    <button
                      onClick={() => {
                        setSoloPartId(null);
                        if (!manifest) return;
                        const allOn: Record<string, { visible: boolean; opacity: number }> = {};
                        for (const p of manifest.parts) allOn[p.id] = { visible: true, opacity: 1 };
                        setPartStates(allOn);
                      }}
                      className="text-[var(--grey)] hover:text-[var(--ink)] underline cursor-pointer"
                    >
                      全部显示
                    </button>
                  </div>
                </div>
              </div>

              <div className="flex-1 overflow-y-auto divide-y divide-[var(--line)]">
                {filteredLayers.map((p) => {
                  const st = partStates[p.id] ?? { visible: true, opacity: 1 };
                  const isSolo = soloPartId === p.id;
                  return (
                    <div
                      key={p.id}
                      onMouseEnter={(e) => setPeekLayer({ part: p, x: e.clientX, y: e.clientY })}
                      onMouseLeave={() => setPeekLayer((s) => ({ ...s, part: null }))}
                      className={`flex items-center justify-between gap-2 px-3.5 py-2 hover:bg-[var(--soft)] transition-colors ${
                        isSolo ? 'bg-[var(--soft)]' : ''
                      }`}
                    >
                      <div className="flex items-center gap-2.5 min-w-0">
                        <div className="w-7 h-7 shrink-0 bg-checker-light border border-[var(--line)] flex items-center justify-center p-0.5">
                          <img src={p.src} alt="" loading="lazy" className="max-w-full max-h-full object-contain" />
                        </div>
                        <div className="min-w-0">
                          <div className={`text-[12px] truncate ${st.visible ? 'text-[var(--ink)]' : 'text-[var(--muted)] line-through'}`}>
                            {p.nameZh}
                          </div>
                          <div className="text-[10px] text-[var(--grey)] num truncate">
                            z{String(p.zIndex).padStart(2, '0')} · {p.id}
                          </div>
                        </div>
                      </div>

                      <div className="flex items-center gap-1 shrink-0">
                        <button
                          onClick={() => setSoloPartId(isSolo ? null : p.id)}
                          className={`px-2 h-6 border text-[10px] cursor-pointer transition-colors ${
                            isSolo
                              ? 'border-[var(--ink)] bg-[var(--ink)] text-white'
                              : 'border-[var(--line)] text-[var(--grey)] hover:border-[var(--ink)] hover:text-[var(--ink)]'
                          }`}
                          title="单独高亮查看该部件"
                        >
                          独显
                        </button>
                        <button
                          onClick={() => {
                            setSoloPartId(null);
                            setPartStates((prev) => ({
                              ...prev,
                              [p.id]: { ...st, visible: !st.visible },
                            }));
                          }}
                          className={`px-2 h-6 border text-[10px] cursor-pointer transition-colors ${
                            st.visible
                              ? 'border-[var(--line)] bg-paper text-[var(--ink)] hover:border-[var(--ink)]'
                              : 'border-[var(--line)] bg-[var(--soft)] text-[var(--muted)] hover:text-[var(--ink)]'
                          }`}
                        >
                          {st.visible ? '显' : '隐'}
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* TAB 4: PHYSICS */}
          {inspectorTab === 'physics' && (
            <div className="flex-1 overflow-y-auto p-5 space-y-5">
              <div className="border border-[var(--line)] divide-y divide-[var(--line)]">
                {(
                  [
                    { key: 'enabled', label: 'Physics3 多段摆锤物理' },
                    { key: 'breathEnabled', label: '自然呼吸循环' },
                    { key: 'autoBlink', label: '随机自动眨眼' },
                  ] as const
                ).map(({ key, label }) => (
                  <div key={key} className="flex items-center justify-between px-3 py-2.5 text-[12px]">
                    <span className="text-[var(--ink)]">{label}</span>
                    <button
                      onClick={() => setPhysicsConfig((c) => ({ ...c, [key]: !c[key] }))}
                      className={`px-2.5 h-6 border text-[11px] cursor-pointer transition-colors ${
                        physicsConfig[key]
                          ? 'border-[var(--ink)] bg-[var(--ink)] text-white'
                          : 'border-[var(--line)] bg-paper text-[var(--grey)]'
                      }`}
                    >
                      {physicsConfig[key] ? '已开启' : '已关闭'}
                    </button>
                  </div>
                ))}
              </div>

              <div className="space-y-4">
                {(
                  [
                    { key: 'tailWagIntensity', label: '后置尾巴/飘带摆幅', min: 0, max: 2, step: 0.05 },
                    { key: 'earBounce', label: '兽耳/头饰弹性', min: 0, max: 2, step: 0.05 },
                    { key: 'hairStiffness', label: '头发摆动刚度', min: 0.4, max: 2, step: 0.05 },
                    { key: 'hairDamping', label: '空气阻力阻尼', min: 0.4, max: 2, step: 0.05 },
                    { key: 'clothIntensity', label: '挂件与服饰惯性', min: 0, max: 2, step: 0.05 },
                    { key: 'eyeJellyIntensity', label: '果冻眼高光晃动', min: 0, max: 2, step: 0.05 },
                  ] as const
                ).map(({ key, label, min, max, step }) => (
                  <div key={key}>
                    <div className="flex items-baseline justify-between text-[12px] mb-0.5">
                      <span className="text-[var(--ink)]">{label}</span>
                      <span className="num text-[11px] text-[var(--grey)]">{physicsConfig[key].toFixed(2)}</span>
                    </div>
                    <SwissSlider
                      min={min}
                      max={max}
                      step={step}
                      value={physicsConfig[key]}
                      onChange={(nextVal) => setPhysicsConfig((c) => ({ ...c, [key]: nextVal }))}
                      onDoubleClick={() => setPhysicsConfig((c) => ({ ...c, [key]: 1.0 }))}
                    />
                  </div>
                ))}
              </div>
            </div>
          )}
        </aside>
      )}

      {/* Floating Hover .peek Preview for Right Layers Tab */}
      <div
        className={`ed-peek ${peekLayer.part ? 'is-visible' : ''}`}
        style={{
          transform: `translate3d(${Math.max(20, peekLayer.x - 190)}px, ${Math.min(
            window.innerHeight - 190,
            Math.max(20, peekLayer.y - 82)
          )}px, 0)`,
        }}
      >
        {peekLayer.part && (
          <>
            <div className="flex-1 bg-checker-light flex items-center justify-center p-3 overflow-hidden">
              <img src={peekLayer.part.src} alt="" className="max-w-full max-h-full object-contain" />
            </div>
            <div className="px-2 py-1 border-t border-[var(--line)] text-[10px] text-[var(--ink)] truncate">
              {peekLayer.part.nameZh} ({peekLayer.part.bounds.w}×{peekLayer.part.bounds.h})
            </div>
          </>
        )}
      </div>

      {loadError && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-white/90 p-6">
          <div className="max-w-md w-full bg-paper border border-[var(--ink)] p-5 space-y-3 text-[13px] text-[var(--ink)]">
            <div className="font-bold">加载模型失败</div>
            <div className="text-[12px] text-[var(--grey)] break-all">{loadError}</div>
            <div className="flex items-center justify-end gap-2 pt-2 border-t border-[var(--line)]">
              <button
                onClick={() => {
                  setLoadError(null);
                  setActiveRigUrl('./model/rig.json');
                }}
                className="h-8 px-3 border border-[var(--line)] text-[12px] hover:border-[var(--ink)] cursor-pointer"
              >
                切回默认模型
              </button>
              <button
                onClick={() => setLoadError(null)}
                className="h-8 px-3.5 bg-[var(--ink)] text-white text-[12px] hover:opacity-85 cursor-pointer"
              >
                关闭
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
