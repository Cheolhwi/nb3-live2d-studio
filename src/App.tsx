import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Camera,
  Eye,
  EyeOff,
  Grid3X3,
  Layers,
  MousePointer2,
  Play,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
  Upload,
  Wind,
} from 'lucide-react';
import {
  createDefaultParams,
  EXPRESSION_PRESETS,
  PARAM_DEFINITIONS,
  VOWEL_PRESETS,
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
import { PartsGalleryModal } from './components/PartsGalleryModal';
import { AutoDecomposeModal } from './components/AutoDecomposeModal';

interface ModelEntry {
  id: string;
  name: string;
  rigUrl: string;
  partCount?: number;
  zipUrl?: string;
}

const BUILTIN_MODELS: ModelEntry[] = [
  { id: 'default', name: 'Mint Kemono (薄荷兽耳 · 43部件)', rigUrl: './model/rig.json' },
  { id: 'katana_girl', name: 'Monochrome Katana (黑白太刀 · 40部件)', rigUrl: './models/katana_girl/rig.json' },
];

const PARAM_GROUPS: { id: ParamGroupId; label: string }[] = [
  { id: 'head', label: '头部' },
  { id: 'eyes', label: '眼部' },
  { id: 'brows', label: '眉毛' },
  { id: 'mouth', label: '口型' },
  { id: 'body', label: '身体' },
  { id: 'physics', label: '物理输出' },
];

export default function App() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rendererRef = useRef<Live2DWebGLRenderer | null>(null);
  const physicsRef = useRef<Live2DPhysicsEngine>(new Live2DPhysicsEngine());

  const [models, setModels] = useState<ModelEntry[]>(BUILTIN_MODELS);
  const [activeRigUrl, setActiveRigUrl] = useState<string>('./model/rig.json');
  const [hasServerKey, setHasServerKey] = useState<boolean>(false);

  const [manifest, setManifest] = useState<RigManifest | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [mode, setMode] = useState<StudioMode>('cursor');
  const [activeExpr, setActiveExpr] = useState<string>('default');
  const [activeTab, setActiveTab] = useState<'params' | 'parts' | 'physics'>('params');
  const [activeParamGroup, setActiveParamGroup] = useState<ParamGroupId>('head');
  const [showGallery, setShowGallery] = useState(false);
  const [showDecompose, setShowDecompose] = useState(false);
  const [fps, setFps] = useState(60);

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
    backgroundStyle: 'studio',
    zoom: 0.96,
    panX: 0,
    panY: 0.02,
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

  // Discover available built-in + server-generated models
  useEffect(() => {
    let cancelled = false;
    async function discover() {
      // Check optional local API backend
      try {
        const [hRes, mRes] = await Promise.all([fetch('/api/health'), fetch('/api/models')]);
        if (!cancelled && hRes.ok) {
          const h = await hRes.json();
          setHasServerKey(Boolean(h.hasServerKey));
        }
        if (!cancelled && mRes.ok) {
          const m = await mRes.json();
          if (Array.isArray(m.models) && m.models.length > 0) {
            setModels(m.models);
            return;
          }
        }
      } catch {
        // Static hosting mode — probe built-in models quietly
      }

      const verified: ModelEntry[] = [];
      for (const cand of BUILTIN_MODELS) {
        try {
          const r = await fetch(cand.rigUrl, { method: 'HEAD' });
          if (r.ok) verified.push(cand);
        } catch {
          // skip unavailable sample
        }
      }
      if (!cancelled && verified.length > 0) setModels(verified);
    }
    discover();
    return () => {
      cancelled = true;
    };
  }, []);

  // Load selected rig.json into WebGL2 renderer
  useEffect(() => {
    let cancelled = false;
    setLoadError(null);

    async function init() {
      try {
        const res = await fetch(activeRigUrl);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = (await res.json()) as RigManifest;
        if (cancelled) return;
        setManifest(data);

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
      } catch (err) {
        if (!cancelled) setLoadError(err instanceof Error ? err.message : String(err));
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

  // Main 60fps animation & WebGL2 render loop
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
    setRenderOptions((o) => ({ ...o, zoom: 0.96, panX: 0, panY: 0.02, explode: 0 }));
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

  const bgClass = useMemo(() => {
    switch (renderOptions.backgroundStyle) {
      case 'dark':
        return 'bg-slate-950';
      case 'transparent':
        return 'checker-bg';
      case 'chroma':
        return 'bg-[#00ff00]';
      default:
        return 'studio-bg';
    }
  }, [renderOptions.backgroundStyle]);

  const visibleParams = useMemo(
    () => PARAM_DEFINITIONS.filter((d) => d.group === activeParamGroup),
    [activeParamGroup]
  );

  return (
    <div className={`relative w-screen h-screen overflow-hidden select-none ${bgClass}`}>
      {/* Full-bleed WebGL2 Canvas */}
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
          setRenderOptions((o) => ({ ...o, zoom: 0.96, panX: 0, panY: 0.02, explode: 0 }));
        }}
        onWheel={(e) => {
          const delta = -e.deltaY * 0.0012;
          setRenderOptions((o) => ({
            ...o,
            zoom: Math.max(0.45, Math.min(2.6, o.zoom + delta)),
          }));
        }}
      />

      {loadError && (
        <div className="absolute inset-0 flex items-center justify-center bg-slate-950/80 text-rose-300 text-sm">
          加载模型失败: {loadError}
        </div>
      )}

      {/* Top Floating Toolbar */}
      <div className="absolute top-3 left-1/2 -translate-x-1/2 z-20 flex items-center gap-1.5 px-2.5 py-1.5 rounded-2xl border border-white/10 bg-slate-900/78 backdrop-blur-xl shadow-xl max-w-[96vw] overflow-x-auto">
        {models.length > 1 && (
          <select
            value={activeRigUrl}
            onChange={(e) => setActiveRigUrl(e.target.value)}
            className="px-2.5 py-1.5 rounded-xl bg-white/10 text-xs font-medium text-slate-100 border border-white/10 focus:outline-none cursor-pointer"
          >
            {models.map((m) => (
              <option key={m.rigUrl} value={m.rigUrl} className="bg-slate-900 text-slate-100">
                {m.name}
              </option>
            ))}
          </select>
        )}

        <button
          onClick={() => setShowDecompose(true)}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-semibold text-slate-950 bg-emerald-400 hover:bg-emerald-300 transition-colors cursor-pointer shrink-0"
        >
          <Upload className="w-3.5 h-3.5" />
          上传立绘自动拆件
        </button>

        <div className="w-px h-5 bg-white/10 mx-0.5 shrink-0" />

        {(
          [
            { id: 'cursor', label: '跟随', icon: MousePointer2 },
            { id: 'demo', label: '演示', icon: Play },
            { id: 'manual', label: '手动', icon: SlidersHorizontal },
          ] as const
        ).map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            onClick={() => setMode(id)}
            className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl text-xs font-medium transition-colors cursor-pointer shrink-0 ${
              mode === id
                ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-400/40'
                : 'text-slate-300 hover:bg-white/10 border border-transparent'
            }`}
          >
            <Icon className="w-3.5 h-3.5" />
            {label}
          </button>
        ))}

        <div className="w-px h-5 bg-white/10 mx-0.5 shrink-0" />

        <button
          onClick={() => setShowGallery(true)}
          className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl text-xs font-medium text-emerald-200 bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-400/30 transition-colors cursor-pointer shrink-0"
        >
          <Layers className="w-3.5 h-3.5" />
          拆件图鉴 ({manifest?.parts.length ?? 0})
        </button>

        <button
          onClick={() =>
            setRenderOptions((o) => ({ ...o, explode: o.explode > 0.1 ? 0 : 0.72 }))
          }
          className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl text-xs font-medium transition-colors cursor-pointer shrink-0 ${
            renderOptions.explode > 0.05
              ? 'bg-amber-400/20 text-amber-200 border border-amber-400/40'
              : 'text-slate-300 hover:bg-white/10 border border-transparent'
          }`}
        >
          <Sparkles className="w-3.5 h-3.5" />
          展开
        </button>

        <button
          onClick={() =>
            setRenderOptions((o) => ({ ...o, showMeshWireframe: !o.showMeshWireframe }))
          }
          className={`p-1.5 rounded-xl transition-colors cursor-pointer shrink-0 ${
            renderOptions.showMeshWireframe
              ? 'bg-emerald-500/20 text-emerald-300'
              : 'text-slate-300 hover:bg-white/10'
          }`}
          title="显示 ArtMesh 网格"
        >
          <Grid3X3 className="w-4 h-4" />
        </button>

        <button
          onClick={() => {
            const order: RenderOptions['backgroundStyle'][] = ['studio', 'dark', 'transparent', 'chroma'];
            setRenderOptions((o) => ({
              ...o,
              backgroundStyle: order[(order.indexOf(o.backgroundStyle) + 1) % order.length],
            }));
          }}
          className="px-2 py-1.5 rounded-xl text-xs text-slate-300 hover:bg-white/10 transition-colors cursor-pointer shrink-0"
          title="切换画布背景"
        >
          {renderOptions.backgroundStyle === 'studio'
            ? '柔光'
            : renderOptions.backgroundStyle === 'dark'
              ? '暗色'
              : renderOptions.backgroundStyle === 'transparent'
                ? '网格'
                : '绿幕'}
        </button>

        <button
          onClick={handleSnapshot}
          className="p-1.5 rounded-xl text-slate-300 hover:bg-white/10 transition-colors cursor-pointer shrink-0"
          title="导出 PNG 快照"
        >
          <Camera className="w-4 h-4" />
        </button>

        <button
          onClick={handleReset}
          className="p-1.5 rounded-xl text-slate-300 hover:bg-white/10 transition-colors cursor-pointer shrink-0"
          title="重置全部参数与视角"
        >
          <RotateCcw className="w-4 h-4" />
        </button>
      </div>

      {/* Left Expression & AIUEO Dock */}
      <div className="hidden md:flex flex-col gap-3 absolute left-4 top-20 z-20 w-52">
        <div className="rounded-2xl border border-white/10 bg-slate-900/72 backdrop-blur-xl p-3 shadow-xl">
          <div className="text-[11px] font-medium text-slate-400 mb-2 px-1">表情预设</div>
          <div className="grid grid-cols-2 gap-1.5">
            {EXPRESSION_PRESETS.map((expr) => (
              <button
                key={expr.id}
                onClick={() => applyExpression(expr.id)}
                className={`px-2.5 py-1.5 rounded-xl text-xs font-medium text-left transition-colors cursor-pointer ${
                  activeExpr === expr.id
                    ? 'bg-emerald-500/20 text-emerald-200 border border-emerald-400/40'
                    : 'bg-white/5 text-slate-300 hover:bg-white/10 border border-transparent'
                }`}
              >
                {expr.nameZh}
              </button>
            ))}
          </div>
        </div>

        <div className="rounded-2xl border border-white/10 bg-slate-900/72 backdrop-blur-xl p-3 shadow-xl">
          <div className="text-[11px] font-medium text-slate-400 mb-2 px-1">AIUEO 口型</div>
          <div className="grid grid-cols-3 gap-1.5">
            {VOWEL_PRESETS.map((v) => (
              <button
                key={v.id}
                onClick={() => applyVowel(v.params)}
                className="flex flex-col items-center py-1.5 rounded-xl bg-white/5 hover:bg-emerald-500/20 hover:text-emerald-200 text-slate-200 text-xs font-medium transition-colors cursor-pointer"
              >
                <span>{v.label}</span>
                <span className="text-[10px] text-slate-400">{v.kana}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="rounded-2xl border border-white/10 bg-slate-900/72 backdrop-blur-xl p-3 shadow-xl">
          <div className="flex items-center justify-between text-[11px] text-slate-300 mb-1.5">
            <span>拆件爆炸展开</span>
            <span className="font-mono text-emerald-300">{Math.round(renderOptions.explode * 100)}%</span>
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
            className="w-full accent-emerald-400 cursor-pointer"
          />
        </div>
      </div>

      {/* Right Inspector Panel */}
      <div className="hidden lg:flex flex-col absolute right-4 top-20 bottom-6 z-20 w-72 rounded-2xl border border-white/10 bg-slate-900/75 backdrop-blur-xl shadow-2xl overflow-hidden">
        <div className="grid grid-cols-3 p-1.5 border-b border-white/10 bg-slate-950/40">
          {(
            [
              { id: 'params', label: '参数', icon: SlidersHorizontal },
              { id: 'parts', label: '图层', icon: Layers },
              { id: 'physics', label: '物理', icon: Wind },
            ] as const
          ).map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              onClick={() => setActiveTab(id)}
              className={`inline-flex items-center justify-center gap-1 py-1.5 rounded-xl text-xs font-medium transition-colors cursor-pointer ${
                activeTab === id
                  ? 'bg-emerald-500/20 text-emerald-200'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Icon className="w-3.5 h-3.5" />
              {label}
            </button>
          ))}
        </div>

        {activeTab === 'params' && (
          <div className="flex-1 flex flex-col overflow-hidden">
            <div className="flex flex-wrap gap-1 p-2.5 border-b border-white/5">
              {PARAM_GROUPS.map((g) => (
                <button
                  key={g.id}
                  onClick={() => setActiveParamGroup(g.id)}
                  className={`px-2 py-1 rounded-lg text-[11px] font-medium transition-colors cursor-pointer ${
                    activeParamGroup === g.id
                      ? 'bg-white/15 text-white'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {g.label}
                </button>
              ))}
            </div>
            <div className="flex-1 overflow-y-auto p-3 space-y-3">
              {visibleParams.map((def) => {
                const val = def.readOnlyPhysics ? liveParamsRef.current[def.id] : params[def.id];
                return (
                  <div key={def.id}>
                    <div className="flex justify-between text-[11px] mb-1">
                      <span className="text-slate-300">{def.labelZh}</span>
                      <span className="font-mono text-slate-400">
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
                      className="w-full accent-emerald-400 cursor-pointer disabled:opacity-60"
                    />
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {activeTab === 'parts' && (
          <div className="flex-1 overflow-y-auto p-2.5 space-y-1">
            {manifest?.parts
              .slice()
              .reverse()
              .map((p) => {
                const st = partStates[p.id] ?? { visible: true, opacity: 1 };
                return (
                  <div
                    key={p.id}
                    className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-xl bg-white/[0.03] hover:bg-white/[0.07] transition-colors"
                  >
                    <div className="min-w-0">
                      <div className="text-xs text-slate-200 truncate">{p.nameZh}</div>
                      <div className="text-[10px] font-mono text-slate-500 truncate">
                        z:{p.zIndex} · {p.id}
                      </div>
                    </div>
                    <button
                      onClick={() =>
                        setPartStates((prev) => ({
                          ...prev,
                          [p.id]: { ...st, visible: !st.visible },
                        }))
                      }
                      className={`p-1 rounded-lg transition-colors cursor-pointer ${
                        st.visible ? 'text-emerald-300 hover:bg-white/10' : 'text-slate-600 hover:bg-white/10'
                      }`}
                    >
                      {st.visible ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
                    </button>
                  </div>
                );
              })}
          </div>
        )}

        {activeTab === 'physics' && (
          <div className="flex-1 overflow-y-auto p-3.5 space-y-3.5 text-xs">
            {(
              [
                { key: 'enabled', label: '启用 Physics3 摆锤物理' },
                { key: 'breathEnabled', label: '自动呼吸循环' },
                { key: 'autoBlink', label: '自动眨眼' },
              ] as const
            ).map(({ key, label }) => (
              <label key={key} className="flex items-center justify-between text-slate-200 cursor-pointer">
                <span>{label}</span>
                <input
                  type="checkbox"
                  checked={physicsConfig[key]}
                  onChange={(e) =>
                    setPhysicsConfig((c) => ({ ...c, [key]: e.target.checked }))
                  }
                  className="accent-emerald-400 w-4 h-4"
                />
              </label>
            ))}

            {(
              [
                { key: 'tailWagIntensity', label: '后置尾巴摆动幅度', min: 0, max: 2, step: 0.05 },
                { key: 'earBounce', label: '头饰/兽耳弹簧弹性', min: 0, max: 2, step: 0.05 },
                { key: 'hairStiffness', label: '头发刚度', min: 0.4, max: 2, step: 0.05 },
                { key: 'hairDamping', label: '空气阻尼', min: 0.4, max: 2, step: 0.05 },
                { key: 'clothIntensity', label: '挂件与配饰摆幅', min: 0, max: 2, step: 0.05 },
                { key: 'eyeJellyIntensity', label: '果冻眼高光晃动', min: 0, max: 2, step: 0.05 },
              ] as const
            ).map(({ key, label, min, max, step }) => (
              <div key={key}>
                <div className="flex justify-between text-[11px] mb-1">
                  <span className="text-slate-300">{label}</span>
                  <span className="font-mono text-slate-400">{physicsConfig[key].toFixed(2)}</span>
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
                  className="w-full accent-emerald-400 cursor-pointer"
                />
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Bottom Status Pill */}
      <div className="absolute bottom-4 left-1/2 -translate-x-1/2 z-20 flex items-center gap-3 px-3.5 py-1.5 rounded-full border border-white/10 bg-slate-900/70 backdrop-blur-xl text-[11px] font-mono text-slate-300">
        <span>{Math.round(renderOptions.zoom * 100)}%</span>
        <span className="text-white/20">|</span>
        <span className="text-emerald-300">{fps} FPS</span>
        <span className="text-white/20">|</span>
        <span>{manifest?.parts.length ?? 0} Parts</span>
      </div>

      {showGallery && manifest && (
        <PartsGalleryModal parts={manifest.parts} onClose={() => setShowGallery(false)} />
      )}

      {showDecompose && (
        <AutoDecomposeModal
          hasServerKey={hasServerKey}
          onClose={() => setShowDecompose(false)}
          onCompleted={(newModel) => {
            setModels((prev) => [newModel, ...prev.filter((m) => m.rigUrl !== newModel.rigUrl)]);
            setActiveRigUrl(newModel.rigUrl);
          }}
        />
      )}
    </div>
  );
}
