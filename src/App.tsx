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
import { samplePaletteFromImage } from './utils/palette';

interface ModelEntry {
  id: string;
  name: string;
  shortName: string;
  rigUrl: string;
  partCount: number;
  zipUrl?: string;
}

const BUILTIN_MODELS: ModelEntry[] = [
  { id: 'default', name: 'Mint Kemono', shortName: 'Mint Kemono', rigUrl: './model/rig.json', partCount: 43 },
  { id: 'katana_girl', name: 'Monochrome Katana', shortName: 'Katana Girl', rigUrl: './models/katana_girl/rig.json', partCount: 40 },
];

const PARAM_GROUPS: { id: ParamGroupId; label: string }[] = [
  { id: 'head', label: 'Head' },
  { id: 'eyes', label: 'Eyes' },
  { id: 'brows', label: 'Brows' },
  { id: 'mouth', label: 'Mouth' },
  { id: 'body', label: 'Body' },
  { id: 'physics', label: 'Physics' },
];

type AppView = 'stage' | 'parts' | 'decompose';

function HairlineArrow() {
  return (
    <svg width="30" height="7" viewBox="0 0 30 7" fill="none" aria-hidden="true" className="shrink-0">
      <line x1="0" y1="3.5" x2="29" y2="3.5" stroke="currentColor" strokeWidth="1" />
      <polyline points="26,0.5 29.2,3.5 26,6.5" stroke="currentColor" strokeWidth="1" fill="none" />
    </svg>
  );
}

export default function App() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rendererRef = useRef<Live2DWebGLRenderer | null>(null);
  const physicsRef = useRef<Live2DPhysicsEngine>(new Live2DPhysicsEngine());

  const [models, setModels] = useState<ModelEntry[]>(BUILTIN_MODELS);
  const [activeRigUrl, setActiveRigUrl] = useState<string>('./model/rig.json');
  const [hasServerKey, setHasServerKey] = useState<boolean>(false);

  const [view, setView] = useState<AppView>('stage');
  const [inspectorOpen, setInspectorOpen] = useState<boolean>(true);
  const [inspectorTab, setInspectorTab] = useState<'mood' | 'params' | 'layers' | 'physics'>('mood');
  const [activeParamGroup, setActiveParamGroup] = useState<ParamGroupId>('head');

  // Splash hairline progress (cheolhwi.space scaleY intro)
  const [splashScale, setSplashScale] = useState(0.15);
  const [splashDone, setSplashDone] = useState(false);

  const [manifest, setManifest] = useState<RigManifest | null>(null);
  const [palette, setPalette] = useState<string[]>([]);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [mode, setMode] = useState<StudioMode>('cursor');
  const [activeExpr, setActiveExpr] = useState<string>('default');
  const [fps, setFps] = useState(60);

  // Parts strip active indicator for top-right titles & bottom-right counter
  const [stripMeta, setStripMeta] = useState<{ idx: number; total: number; part: Live2DPartMeta | null }>({
    idx: 0,
    total: 0,
    part: null,
  });

  // Floating .peek hover preview in right Layers inspector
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
    panX: -0.04,
    panY: 0.01,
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

  // Discover built-in + server-generated models
  useEffect(() => {
    let cancelled = false;
    async function discover() {
      try {
        const [hRes, mRes] = await Promise.all([fetch('/api/health'), fetch('/api/models')]);
        if (!cancelled && hRes.ok) {
          const h = await hRes.json();
          setHasServerKey(Boolean(h.hasServerKey));
        }
        if (!cancelled && mRes.ok) {
          const m = await mRes.json();
          if (Array.isArray(m.models) && m.models.length > 0) {
            setModels(
              m.models.map((item: { id: string; name: string; rigUrl: string; partCount?: number; zipUrl?: string }) => ({
                id: item.id,
                name: item.name,
                shortName: item.id === 'default' ? 'Mint Kemono' : item.id === 'katana_girl' ? 'Katana Girl' : item.name.slice(0, 14),
                rigUrl: item.rigUrl,
                partCount: item.partCount ?? 0,
                zipUrl: item.zipUrl,
              }))
            );
            return;
          }
        }
      } catch {
        // Static hosting mode
      }
      const verified: ModelEntry[] = [];
      for (const cand of BUILTIN_MODELS) {
        try {
          const r = await fetch(cand.rigUrl, { method: 'HEAD' });
          if (r.ok) verified.push(cand);
        } catch {
          // ignore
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
    setSplashScale(0.35);

    async function init() {
      try {
        const res = await fetch(activeRigUrl);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = (await res.json()) as RigManifest;
        if (cancelled) return;
        setManifest(data);
        setSplashScale(0.7);

        // Sample 5-swatch palette from the model's master_front.png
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
          setTimeout(() => setSplashDone(true), 220);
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

  useEffect(() => {
    rendererRef.current?.updatePartState(partStates);
  }, [partStates]);

  // Main 60fps animation & WebGL2 loop
  useEffect(() => {
    let rafId = 0;
    let lastTime = performance.now();
    let frameCount = 0;
    let fpsAccum = 0;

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

      const cur = { ...paramsRef.current };
      const t = now / 1000;

      if (targetExprRef.current) {
        let done = true;
        for (const [k, v] of Object.entries(targetExprRef.current)) {
          const key = k as ParamId;
          const diff = (v as number) - cur[key];
          if (Math.abs(diff) > 0.004) {
            cur[key] += diff * Math.min(1, dt * 11);
            done = false;
          } else {
            cur[key] = v as number;
          }
        }
        if (done) targetExprRef.current = null;
        paramsRef.current = cur;
      }

      if (modeRef.current === 'cursor') {
        const px = pointerNormRef.current.x;
        const py = pointerNormRef.current.y;
        const lerp = Math.min(1, dt * 8.5);
        cur.ParamAngleX += (px * 22 - cur.ParamAngleX) * lerp;
        cur.ParamAngleY += (-py * 16 - cur.ParamAngleY) * lerp;
        cur.ParamAngleZ += (-px * 8 - cur.ParamAngleZ) * lerp;
        cur.ParamBodyAngleX += (px * 9 - cur.ParamBodyAngleX) * lerp;
        cur.ParamBodyAngleZ += (-px * 4.5 - cur.ParamBodyAngleZ) * lerp;
        cur.ParamEyeBallX += (px * 0.9 - cur.ParamEyeBallX) * Math.min(1, dt * 14);
        cur.ParamEyeBallY += (-py * 0.75 - cur.ParamEyeBallY) * Math.min(1, dt * 14);
        paramsRef.current = cur;
      } else if (modeRef.current === 'demo') {
        cur.ParamAngleX = Math.sin(t * 0.85) * 16 + Math.sin(t * 0.37) * 5;
        cur.ParamAngleY = Math.sin(t * 0.62 + 0.5) * 10;
        cur.ParamAngleZ = Math.sin(t * 0.72 + 1.1) * 9;
        cur.ParamBodyAngleX = Math.sin(t * 0.85 - 0.35) * 8;
        cur.ParamBodyAngleZ = Math.sin(t * 0.72 + 0.7) * 5;
        cur.ParamEyeBallX = Math.sin(t * 1.15) * 0.65;
        cur.ParamEyeBallY = Math.sin(t * 0.82) * 0.35;
        paramsRef.current = cur;
      }

      const allowAutoBlink = modeRef.current !== 'manual';
      const solved = physicsRef.current.update(dt, cur, physicsConfigRef.current, allowAutoBlink);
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
    targetExprRef.current = preset.params;
    setParams((prev) => ({ ...prev, ...preset.params }));
  }, []);

  const applyVowel = useCallback((vowelParams: Partial<ParamValues>) => {
    targetExprRef.current = vowelParams;
    setParams((prev) => ({ ...prev, ...vowelParams }));
  }, []);

  const updateSingleParam = useCallback((id: ParamId, value: number) => {
    targetExprRef.current = null;
    paramsRef.current = { ...paramsRef.current, [id]: value };
    setParams((prev) => ({ ...prev, [id]: value }));
  }, []);

  const handleReset = useCallback(() => {
    const def = createDefaultParams();
    paramsRef.current = def;
    targetExprRef.current = null;
    setParams(def);
    setActiveExpr('default');
    physicsRef.current.reset();
    setRenderOptions((o) => ({ ...o, zoom: 0.94, panX: inspectorOpen ? -0.04 : 0, panY: 0.01, explode: 0 }));
    if (manifest) {
      const next: Record<string, { visible: boolean; opacity: number }> = {};
      for (const p of manifest.parts) next[p.id] = { visible: true, opacity: 1 };
      setPartStates(next);
    }
  }, [manifest, inspectorOpen]);

  const handleSnapshot = useCallback(() => {
    const url = rendererRef.current?.captureSnapshot();
    if (!url) return;
    const a = document.createElement('a');
    a.href = url;
    a.download = `nb3-live2d-${Date.now()}.png`;
    a.click();
  }, []);

  const activeModel = useMemo(
    () => models.find((m) => m.rigUrl === activeRigUrl) ?? models[0],
    [models, activeRigUrl]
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

  const isDarkCanvas = view === 'stage' && renderOptions.backgroundStyle === 'dark';

  const visibleParams = useMemo(
    () => PARAM_DEFINITIONS.filter((d) => d.group === activeParamGroup),
    [activeParamGroup]
  );

  const handleStripActiveChange = useCallback((idx: number, total: number, part: Live2DPartMeta | null) => {
    setStripMeta({ idx, total, part });
  }, []);

  const titlePrimary =
    view === 'parts' && stripMeta.part
      ? stripMeta.part.nameZh
      : view === 'decompose'
        ? 'Auto-Decompose'
        : activeModel?.shortName ?? 'NB3 / L2D';

  const titleSecondary =
    view === 'parts' && stripMeta.part
      ? `${stripMeta.part.id} · ${stripMeta.part.group}`
      : view === 'decompose'
        ? 'Nano Banana 3 Pipeline'
        : `${activeExprObj.name} · ${manifest?.parts.length ?? 0} Parts`;

  return (
    <div className={`relative w-screen h-screen overflow-hidden select-none ${view === 'stage' ? bgClass : 'bg-paper'}`}>
      {/* Splash Hairline Intro (cheolhwi.space) */}
      <div className={`splash-overlay ${splashDone ? 'is-done' : ''}`}>
        <div className="splash-line" style={{ transform: `scaleY(${splashScale})` }} />
      </div>

      {/* Stage Center Vertical Hairline (.bar) */}
      {view === 'stage' && (
        <div
          className="center-bar"
          style={{ opacity: isDarkCanvas ? 0.14 : 0.75 }}
        />
      )}

      {/* Persistent Full-Bleed WebGL2 Stage Canvas */}
      <div className={`fixed inset-0 transition-opacity duration-500 ${view === 'stage' ? 'opacity-100 pointer-events-auto' : 'opacity-0 pointer-events-none'}`}>
        <canvas
          ref={canvasRef}
          className="w-full h-full block cursor-grab active:cursor-grabbing"
          onMouseMove={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            pointerNormRef.current = {
              x: ((e.clientX - rect.left) / rect.width) * 2 - 1,
              y: ((e.clientY - rect.top) / rect.height) * 2 - 1,
            };
            if (dragRef.current.active) {
              const dx = ((e.clientX - dragRef.current.startX) / rect.width) * 2;
              const dy = -((e.clientY - dragRef.current.startY) / rect.height) * 2;
              setRenderOptions((o) => ({
                ...o,
                panX: dragRef.current.panX + dx,
                panY: dragRef.current.panY + dy,
              }));
            }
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
            pointerNormRef.current = { x: 0, y: 0 };
          }}
          onDoubleClick={() => {
            setRenderOptions((o) => ({ ...o, zoom: 0.94, panX: inspectorOpen ? -0.04 : 0, panY: 0.01, explode: 0 }));
          }}
          onWheel={(e) => {
            const delta = -e.deltaY * 0.0011;
            setRenderOptions((o) => ({
              ...o,
              zoom: Math.max(0.45, Math.min(2.6, o.zoom + delta)),
            }));
          }}
        />
      </div>

      {/* Parts Accordion Strip & Index View */}
      {view === 'parts' && manifest && (
        <div className="fixed inset-0 z-10">
          <PartsStripView
            parts={manifest.parts}
            modelName={manifest.modelName}
            onActiveChange={handleStripActiveChange}
            onBackToStage={() => setView('stage')}
          />
        </div>
      )}

      {/* Auto-Decompose Editorial View */}
      {view === 'decompose' && (
        <div className="fixed inset-0 z-10">
          <AutoDecomposeView
            hasServerKey={hasServerKey}
            onBackToStage={() => setView('stage')}
            onCompleted={(newModel) => {
              const entry: ModelEntry = {
                id: newModel.id,
                name: newModel.name,
                shortName: newModel.name.slice(0, 14),
                rigUrl: newModel.rigUrl,
                partCount: newModel.partCount,
                zipUrl: newModel.zipUrl,
              };
              setModels((prev) => [entry, ...prev.filter((m) => m.rigUrl !== entry.rigUrl)]);
              setActiveRigUrl(entry.rigUrl);
            }}
          />
        </div>
      )}

      {/* FIXED LEFT NAVIGATION RAIL (exact cheolhwi.space nav.side) */}
      <nav
        aria-label="Primary"
        className="fixed z-40 flex flex-col justify-between"
        style={{
          top: 'var(--pad)',
          left: 'var(--pad)',
          width: 'var(--side)',
          height: 'calc(100dvh - var(--pad) * 2)',
          color: isDarkCanvas ? '#ffffff' : 'var(--ink)',
        }}
      >
        {/* Top section: Models + Views */}
        <div className="flex flex-col gap-3">
          {models.map((m) => {
            const active = m.rigUrl === activeRigUrl;
            return (
              <button
                key={m.rigUrl}
                onClick={() => {
                  setActiveRigUrl(m.rigUrl);
                  if (view === 'decompose') setView('stage');
                }}
                className={`nav-row ${active ? 'is-active' : ''}`}
                style={isDarkCanvas && active ? { color: '#ffffff' } : undefined}
              >
                <span className="truncate pr-2">{m.shortName}</span>
                <span className="num text-[11px]">{m.partCount || manifest?.parts.length || 0}</span>
              </button>
            );
          })}

          <div className="h-3" />

          <button
            onClick={() => setView('stage')}
            className={`nav-row ${view === 'stage' ? 'is-active' : ''}`}
            style={isDarkCanvas && view === 'stage' ? { color: '#ffffff' } : undefined}
          >
            <span>Stage</span>
            <span className="num text-[11px]">01</span>
          </button>

          <button
            onClick={() => setView('parts')}
            className={`nav-row ${view === 'parts' ? 'is-active' : ''}`}
          >
            <span>Parts</span>
            <span className="num text-[11px]">{manifest?.parts.length ?? 0}</span>
          </button>

          <button
            onClick={() => setView('decompose')}
            className={`nav-row ${view === 'decompose' ? 'is-active' : ''}`}
          >
            <span>Decompose</span>
            <span className="num text-[11px]">+</span>
          </button>

          {view === 'stage' && (
            <button
              onClick={() => setInspectorOpen((o) => !o)}
              className={`nav-row ${inspectorOpen ? 'is-active' : ''}`}
              style={isDarkCanvas && inspectorOpen ? { color: '#ffffff' } : undefined}
            >
              <span>Inspector</span>
              <span className="num text-[10px]">{inspectorOpen ? 'On' : 'Off'}</span>
            </button>
          )}
        </div>

        {/* Vertically Centered Brand Mark (exact cheolhwi.space HWI placement) */}
        <h1
          onClick={() => setView('stage')}
          className="fixed font-bold tracking-[-0.01em] cursor-pointer"
          style={{
            top: 'calc(50% - 6px)',
            left: 'var(--pad)',
            color: isDarkCanvas ? '#ffffff' : 'var(--ink)',
          }}
        >
          NB3 / L2D
        </h1>

        {/* Bottom section: Italic Mode & Utility Switches (exact Older / Newer style) */}
        <div className="flex flex-col gap-3.5">
          <div className="flex items-center gap-3">
            {(
              [
                { id: 'cursor', label: 'Follow' },
                { id: 'demo', label: 'Demo' },
                { id: 'manual', label: 'Manual' },
              ] as const
            ).map(({ id, label }) => (
              <button
                key={id}
                onClick={() => setMode(id)}
                className={`ed-toggle ${mode === id ? 'is-active' : ''}`}
                style={isDarkCanvas && mode === id ? { color: '#ffffff' } : undefined}
              >
                {label}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-3">
            <button
              onClick={() =>
                setRenderOptions((o) => ({ ...o, explode: o.explode > 0.1 ? 0 : 0.72 }))
              }
              className={`ed-toggle ${renderOptions.explode > 0.05 ? 'is-active' : ''}`}
              style={isDarkCanvas && renderOptions.explode > 0.05 ? { color: '#ffffff' } : undefined}
            >
              Explode
            </button>
            <button
              onClick={() =>
                setRenderOptions((o) => ({ ...o, showMeshWireframe: !o.showMeshWireframe }))
              }
              className={`ed-toggle ${renderOptions.showMeshWireframe ? 'is-active' : ''}`}
              style={isDarkCanvas && renderOptions.showMeshWireframe ? { color: '#ffffff' } : undefined}
            >
              Mesh
            </button>
            <button
              onClick={() => {
                const order: RenderOptions['backgroundStyle'][] = ['paper', 'soft', 'grid', 'dark'];
                setRenderOptions((o) => ({
                  ...o,
                  backgroundStyle: order[(order.indexOf(o.backgroundStyle) + 1) % order.length],
                }));
              }}
              className="ed-toggle"
            >
              {renderOptions.backgroundStyle === 'paper'
                ? 'Paper'
                : renderOptions.backgroundStyle === 'soft'
                  ? 'Soft'
                  : renderOptions.backgroundStyle === 'grid'
                    ? 'Grid'
                    : 'Dark'}
            </button>
          </div>

          <div className="flex items-center gap-3">
            <button onClick={handleSnapshot} className="ed-toggle">
              Snap
            </button>
            <button onClick={handleReset} className="ed-toggle">
              Reset
            </button>
            {activeModel?.zipUrl && (
              <a href={activeModel.zipUrl} className="ed-toggle">
                ZIP
              </a>
            )}
          </div>
        </div>
      </nav>

      {/* TOP-RIGHT ANIMATED SLIDING EDITORIAL TITLES (cheolhwi.space .titles) */}
      <div
        className={`fixed z-30 text-right pointer-events-none transition-all duration-500 ${
          view === 'stage' && inspectorOpen ? 'right-[var(--pad)] md:right-[304px]' : 'right-[var(--pad)]'
        }`}
        style={{
          top: 'var(--pad)',
          transitionTimingFunction: 'var(--ease)',
        }}
      >
        <div className="title-clip">
          <p
            key={`t1-${titlePrimary}`}
            className="title-slide tracking-[-0.01em]"
            style={{ color: isDarkCanvas ? '#ffffff' : 'var(--ink)' }}
          >
            {titlePrimary}
          </p>
        </div>
        <div className="title-clip">
          <p
            key={`t2-${titleSecondary}`}
            className="title-slide text-[var(--grey)] tracking-[-0.01em]"
          >
            {titleSecondary}
          </p>
        </div>
      </div>

      {/* BOTTOM-RIGHT COUNTER & HAIRLINE ARROW (cheolhwi.space .count — shown on Stage & Parts) */}
      {view !== 'decompose' && (
        <div
          className={`fixed z-30 flex items-center gap-3 pointer-events-none transition-all duration-500 ${
            view === 'stage' && inspectorOpen ? 'right-[var(--pad)] md:right-[304px]' : 'right-[var(--pad)]'
          }`}
          style={{
            bottom: 'var(--pad)',
            color: isDarkCanvas ? '#ffffff' : 'var(--ink)',
            transitionTimingFunction: 'var(--ease)',
          }}
        >
          <span className="num text-[11px] text-[var(--grey)]">
            {view === 'stage' ? `${Math.round(renderOptions.zoom * 100)}% · ${fps}fps` : 'Scroll / Drag'}
          </span>
          <HairlineArrow />
          <span className="num font-bold">
            {view === 'parts'
              ? `${String(stripMeta.idx + 1).padStart(2, '0')}/${String(stripMeta.total).padStart(2, '0')}`
              : `01/${String(manifest?.parts.length ?? 0).padStart(2, '0')}`}
          </span>
        </div>
      )}

      {/* RIGHT EDITORIAL INSPECTOR RAIL (pure white paper, 1px hairline border, 0px radius) */}
      {view === 'stage' && (
        <aside
          className="hidden md:flex flex-col fixed top-0 right-0 bottom-0 z-30 w-[268px] bg-paper border-l border-[var(--line)] transition-transform duration-500"
          style={{
            transform: inspectorOpen ? 'translateX(0)' : 'translateX(100%)',
            transitionTimingFunction: 'var(--ease)',
          }}
        >
          {/* Text-only Swiss tab header */}
          <div
            className="flex items-baseline justify-between px-6 border-b border-[var(--line)]"
            style={{ paddingTop: 'var(--pad)', paddingBottom: '16px' }}
          >
            {(
              [
                { id: 'mood', label: 'Mood' },
                { id: 'params', label: 'Params' },
                { id: 'layers', label: 'Layers' },
                { id: 'physics', label: 'Physics' },
              ] as const
            ).map(({ id, label }) => (
              <button
                key={id}
                onClick={() => setInspectorTab(id)}
                className={`ed-toggle ${
                  inspectorTab === id ? 'text-[var(--ink)] font-bold not-italic' : ''
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          {/* MOOD TAB: Sampled Palette + Expressions 2-col Table + AIUEO + Explode */}
          {inspectorTab === 'mood' && (
            <div className="flex-1 overflow-y-auto px-6 py-6 space-y-8">
              {/* Sampled 5-Swatch Palette (cheolhwi.space signature detail) */}
              {palette.length > 0 && (
                <div>
                  <div className="text-[var(--grey)] mb-3">Palette sampled from character</div>
                  <div className="flex items-start justify-between gap-1.5">
                    {palette.map((hex) => (
                      <div key={hex} className="flex flex-col items-start gap-1.5">
                        <div className="swatch-box" style={{ backgroundColor: `#${hex}` }} />
                        <span className="num text-[10px] tracking-[0.02em] text-[var(--grey)]">
                          {hex}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Expressions 2-col hairline table */}
              <div>
                <div className="flex items-baseline justify-between mb-3">
                  <span className="text-[var(--grey)]">Expression</span>
                  <span className="num text-[10px] text-[var(--grey)]">{EXPRESSION_PRESETS.length}</span>
                </div>
                <div className="grid grid-cols-2 border-t border-[var(--line)]">
                  {EXPRESSION_PRESETS.map((expr, i) => {
                    const active = activeExpr === expr.id;
                    return (
                      <button
                        key={expr.id}
                        onClick={() => applyExpression(expr.id)}
                        className={`py-2.5 px-2 text-left text-[11px] border-b border-[var(--line)] transition-colors duration-200 cursor-pointer ${
                          i % 2 === 0 ? 'border-r border-[var(--line)]' : ''
                        } ${
                          active
                            ? 'text-[var(--ink)] font-bold'
                            : 'text-[var(--grey)] hover:text-[var(--ink)]'
                        }`}
                      >
                        {expr.nameZh}
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* AIUEO Lip-Sync */}
              <div>
                <div className="text-[var(--grey)] mb-3">AIUEO Mouth</div>
                <div className="grid grid-cols-6 border-t border-b border-[var(--line)]">
                  {VOWEL_PRESETS.map((v, i) => (
                    <button
                      key={v.id}
                      onClick={() => applyVowel(v.params)}
                      className={`py-2.5 flex flex-col items-center gap-1 text-[var(--grey)] hover:text-[var(--ink)] transition-colors cursor-pointer ${
                        i < 5 ? 'border-r border-[var(--line)]' : ''
                      }`}
                    >
                      <span className="text-[11px]">{v.label}</span>
                      <span className="text-[10px] opacity-65">{v.kana}</span>
                    </button>
                  ))}
                </div>
              </div>

              {/* Exploded Parts Slider */}
              <div>
                <div className="flex items-baseline justify-between mb-2">
                  <span className="text-[var(--grey)]">Explode Parts</span>
                  <span className="num text-[11px] text-[var(--ink)]">
                    {Math.round(renderOptions.explode * 100)}%
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.01}
                  value={renderOptions.explode}
                  onChange={(e) =>
                    setRenderOptions((o) => ({ ...o, explode: parseFloat(e.target.value) }))
                  }
                  className="hairline-range"
                />
              </div>
            </div>
          )}

          {/* PARAMS TAB */}
          {inspectorTab === 'params' && (
            <div className="flex-1 flex flex-col overflow-hidden">
              <div className="flex flex-wrap gap-x-4 gap-y-2 px-6 py-3.5 border-b border-[var(--line)]">
                {PARAM_GROUPS.map((g) => (
                  <button
                    key={g.id}
                    onClick={() => setActiveParamGroup(g.id)}
                    className={`ed-toggle text-[11px] ${
                      activeParamGroup === g.id ? 'is-active' : ''
                    }`}
                  >
                    {g.label}
                  </button>
                ))}
              </div>
              <div className="flex-1 overflow-y-auto px-6 py-5 space-y-5">
                {visibleParams.map((def) => {
                  const val = def.readOnlyPhysics ? liveParamsRef.current[def.id] : params[def.id];
                  return (
                    <div key={def.id}>
                      <div className="flex items-baseline justify-between mb-1.5 text-[11px]">
                        <span className="text-[var(--grey)]">{def.labelZh}</span>
                        <span className="num text-[var(--ink)]">
                          {val.toFixed(def.step >= 0.5 ? 1 : 2)}
                          {def.unit ?? ''}
                        </span>
                      </div>
                      <input
                        type="range"
                        min={def.min}
                        max={def.max}
                        step={def.step}
                        value={val}
                        disabled={def.readOnlyPhysics}
                        onChange={(e) => {
                          if (mode !== 'manual' && def.group === 'head') setMode('manual');
                          updateSingleParam(def.id, parseFloat(e.target.value));
                        }}
                        className="hairline-range"
                      />
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* LAYERS TAB (with pointer-following .peek preview!) */}
          {inspectorTab === 'layers' && (
            <div
              className="flex-1 overflow-y-auto px-6 py-4"
              onMouseMove={(e) => {
                if (peekLayer.part) {
                  setPeekLayer((s) => ({ ...s, x: e.clientX, y: e.clientY }));
                }
              }}
            >
              <div className="border-t border-[var(--line)]">
                {manifest?.parts
                  .slice()
                  .reverse()
                  .map((p) => {
                    const st = partStates[p.id] ?? { visible: true, opacity: 1 };
                    return (
                      <div
                        key={p.id}
                        onMouseEnter={(e) => setPeekLayer({ part: p, x: e.clientX, y: e.clientY })}
                        onMouseLeave={() => setPeekLayer((s) => ({ ...s, part: null }))}
                        className="flex items-baseline justify-between py-2.5 border-b border-[var(--line)] text-[11px]"
                      >
                        <span className="flex items-baseline gap-2.5 min-w-0 pr-2">
                          <span className="num text-[10px] text-[var(--grey)] w-4 shrink-0">
                            {String(p.zIndex).padStart(2, '0')}
                          </span>
                          <span className={`truncate ${st.visible ? 'text-[var(--ink)]' : 'text-[var(--grey)] line-through'}`}>
                            {p.nameZh}
                          </span>
                        </span>
                        <button
                          onClick={() =>
                            setPartStates((prev) => ({
                              ...prev,
                              [p.id]: { ...st, visible: !st.visible },
                            }))
                          }
                          className={`ed-toggle text-[10px] shrink-0 ${st.visible ? 'is-active' : ''}`}
                        >
                          {st.visible ? 'On' : 'Off'}
                        </button>
                      </div>
                    );
                  })}
              </div>
            </div>
          )}

          {/* PHYSICS TAB */}
          {inspectorTab === 'physics' && (
            <div className="flex-1 overflow-y-auto px-6 py-6 space-y-6">
              <div className="border-t border-[var(--line)]">
                {(
                  [
                    { key: 'enabled', label: 'Physics3 Pendulums' },
                    { key: 'breathEnabled', label: 'Breath Cycle' },
                    { key: 'autoBlink', label: 'Auto Blink' },
                  ] as const
                ).map(({ key, label }) => (
                  <div
                    key={key}
                    className="flex items-baseline justify-between py-2.5 border-b border-[var(--line)] text-[11px]"
                  >
                    <span className="text-[var(--grey)]">{label}</span>
                    <button
                      onClick={() => setPhysicsConfig((c) => ({ ...c, [key]: !c[key] }))}
                      className={`ed-toggle ${physicsConfig[key] ? 'is-active' : ''}`}
                    >
                      {physicsConfig[key] ? 'On' : 'Off'}
                    </button>
                  </div>
                ))}
              </div>

              <div className="space-y-5">
                {(
                  [
                    { key: 'tailWagIntensity', label: 'Tail / Rear Prop', min: 0, max: 2, step: 0.05 },
                    { key: 'earBounce', label: 'Ears / Headgear', min: 0, max: 2, step: 0.05 },
                    { key: 'hairStiffness', label: 'Hair Stiffness', min: 0.4, max: 2, step: 0.05 },
                    { key: 'hairDamping', label: 'Air Damping', min: 0.4, max: 2, step: 0.05 },
                    { key: 'clothIntensity', label: 'Bags / Straps', min: 0, max: 2, step: 0.05 },
                    { key: 'eyeJellyIntensity', label: 'Eye Jelly', min: 0, max: 2, step: 0.05 },
                  ] as const
                ).map(({ key, label, min, max, step }) => (
                  <div key={key}>
                    <div className="flex items-baseline justify-between mb-1.5 text-[11px]">
                      <span className="text-[var(--grey)]">{label}</span>
                      <span className="num text-[var(--ink)]">{physicsConfig[key].toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min={min}
                      max={max}
                      step={step}
                      value={physicsConfig[key]}
                      onChange={(e) =>
                        setPhysicsConfig((c) => ({ ...c, [key]: parseFloat(e.target.value) }))
                      }
                      className="hairline-range"
                    />
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Editorial footer inside right rail */}
          <div
            className="px-6 border-t border-[var(--line)] flex items-baseline justify-between text-[10px] text-[var(--grey)]"
            style={{ paddingTop: '14px', paddingBottom: 'var(--pad)' }}
          >
            <span>© 2026 NB3 / L2D</span>
            <button onClick={() => setView('parts')} className="ed-toggle text-[10px]">
              Inspect Parts →
            </button>
          </div>
        </aside>
      )}

      {/* Floating Hover Preview (.peek) for Right Layers Inspector */}
      <div
        className={`ed-peek ${peekLayer.part ? 'is-visible' : ''}`}
        style={{
          transform: `translate3d(${Math.max(20, peekLayer.x - 184)}px, ${Math.min(
            window.innerHeight - 180,
            Math.max(20, peekLayer.y - 78)
          )}px, 0)`,
        }}
      >
        {peekLayer.part && (
          <img
            src={peekLayer.part.src}
            alt={peekLayer.part.nameZh}
            className="max-w-full max-h-full object-contain"
          />
        )}
      </div>

      {loadError && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-paper/95 text-[var(--ink)]">
          Failed to load model: {loadError}
        </div>
      )}
    </div>
  );
}
